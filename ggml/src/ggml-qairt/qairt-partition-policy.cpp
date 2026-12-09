#include "qairt-partition-policy.h"
#include "qairt-lowering.h"
#include "qairt-lm-head.h"
#include "ggml-impl.h"
#include <algorithm>

namespace ggml::qairt {
namespace {
size_t tensor_cost(const ggml_tensor * tensor, size_t limit) {
    // Each decomposed head needs two slices with range tensors and a matmul output.
    if (tensor->op == GGML_OP_MUL_MAT) {
        const auto * input = tensor->src[1];
        const size_t heads = size_t(input->ne[2]), batches = size_t(input->ne[3]);
        if (!batches || heads > (limit - 16) / 5 / batches) { return limit + 1; }
        return 16 + 5 * heads * batches;
    }
    if (tensor->op == GGML_OP_FLASH_ATTN_EXT) { return 32 + 10 * size_t(tensor->src[0]->ne[2]); }
    // Include external inputs, view transformations and operation parameter tensors.
    if (tensor->op == GGML_OP_ROPE || tensor->op == GGML_OP_RMS_NORM || tensor->op == GGML_OP_NORM ||
        tensor->op == GGML_OP_SET_ROWS || tensor->op == GGML_OP_GET_ROWS) { return 16; }
    return 8;
}
}

size_t partition_planner::workspace(const ggml_tensor * tensor) {
    size_t bytes = dense_bytes(tensor) * 3;
    for (const auto * source : {tensor->src[0], tensor->src[1],
            (tensor->op == GGML_OP_ROPE || tensor->op == GGML_OP_FLASH_ATTN_EXT || tensor->op == GGML_OP_SET_ROWS) ? tensor->src[2] : nullptr,
            tensor->op == GGML_OP_FLASH_ATTN_EXT ? tensor->src[3] : nullptr}) {
        if (source) { bytes += dense_bytes(source) * 4; }
    }
    return bytes;
}

result<partition_plan> partition_planner::next(const ggml_cgraph * graph, int begin) const {
    using output = result<partition_plan>;
    auto failure = [] { return output::failure(host_error(error_stage::numerical_check, "partition planning", "Cannot form a supported partition")); };
    if (!graph || begin < 0 || begin >= graph->n_nodes) { return failure(); }
    partition_plan plan; plan.begin = plan.end = begin;
    size_t budget = 0, peak_workspace = 0, tensors = 0;
    while (plan.end < graph->n_nodes && plan.nodes.size() < limits_.nodes) {
        auto * candidate = graph->nodes[plan.end];
        if (config_.lm_head_fp16 && fp16_head_supported(candidate)) { break; }
        if (!(candidate->flags & GGML_TENSOR_FLAG_COMPUTE)) { ++plan.end; continue; }
        bool host_dependency = false;
        if (candidate->op == GGML_OP_ROPE && candidate->src[2]) {
            const auto * frequency = candidate->src[2];
            for (size_t depth = 0; frequency && depth < 32; ++depth) {
                for (const auto * previous : plan.nodes) { host_dependency |= previous == frequency; }
                frequency = frequency->view_src;
            }
        }
        if (host_dependency) { break; }
        if (!metadata_op(candidate->op)) {
            if (!config_.single_graph) {
                const size_t cost = tensor_cost(candidate, limits_.tensors);
                if (cost > limits_.tensors - tensors) { break; }
                const size_t next_workspace = std::max(peak_workspace, workspace(candidate));
                const size_t bytes = dense_bytes(candidate);
                if (next_workspace > limits_.staging_bytes || bytes > limits_.staging_bytes - next_workspace ||
                    budget > limits_.staging_bytes - next_workspace - bytes) { break; }
                peak_workspace = next_workspace; budget += bytes; tensors += cost;
            }
            ++plan.operations;
        }
        plan.nodes.push_back(candidate);
        ++plan.end;
    }
    if (plan.nodes.empty()) { return failure(); }
    return output::success(std::move(plan));
}

}
