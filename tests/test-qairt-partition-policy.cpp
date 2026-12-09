#include "qairt-partition-policy.h"
#include "qairt-lowering.h"
#include "ggml-impl.h"
#include <cstdio>
#include <memory>
#include <stdexcept>

using namespace ggml::qairt;
static void require(bool value, const char * message) { if (!value) { throw std::runtime_error(message); } }
using context_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
static context_ptr context(size_t nodes) {
    const size_t bytes = ggml_tensor_overhead() * (nodes + 32) + ggml_graph_overhead_custom(nodes + 128, false) + 1024 * 1024;
    context_ptr result(ggml_init({bytes, nullptr, true}), ggml_free);
    require(bool(result), "GGML test context allocation"); return result;
}
static ggml_tensor * add(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * a, ggml_tensor * b) {
    auto * result = ggml_add(ctx, a, b); result->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_build_forward_expand(graph, result); return result;
}
static void decoder_sizes() {
    for (size_t blocks : {1u, 16u, 28u, 32u, 80u, 257u}) {
        auto ctx = context(blocks * 33);
        auto * graph = ggml_new_graph_custom(ctx.get(), blocks * 33 + 128, false);
        auto * value = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 32);
        auto * increment = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 32);
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t op = 0; op < 32; ++op) { value = add(ctx.get(), graph, value, increment); }
            value = ggml_view_1d(ctx.get(), value, 32, 0); value->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_build_forward_expand(graph, value);
        }
        runtime_config config;
        for (uint32_t inactive_factor : {0u, 1u, 16u, UINT32_MAX}) {
            config.graph_size_factor = inactive_factor;
            auto plan = partition_planner(config).next(graph, 0);
            require(plan.ok(), "Single decoder graph planned");
            require(plan.value().begin == 0 && plan.value().end == graph->n_nodes && plan.value().nodes.size() == size_t(graph->n_nodes),
                    "All decoder blocks and metadata in one graph regardless of factor or block count");
            require(plan.value().operations == blocks * 32, "Metadata does not count as an arithmetic operation");
        }
        std::printf("PARTITION_POLICY blocks=%zu operations=%zu graphs=1\n", blocks, blocks * 32);
    }
}
static void bounded_and_abi_limits() {
    auto ctx = context(300); auto * graph = ggml_new_graph_custom(ctx.get(), 428, false);
    auto * value = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 32);
    auto * increment = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 32);
    for (size_t op = 0; op < 260; ++op) { value = add(ctx.get(), graph, value, increment); }
    runtime_config config; config.single_graph = false;
    require(!config.cache_supported(), "Persistent cache requires single mode");
    for (uint32_t factor : {1u, 2u, 3u, 17u}) {
        config.graph_size_factor = factor; partition_planner planner(config);
        int begin = 0; size_t count = 0, operations = 0;
        while (begin < graph->n_nodes) {
            auto plan = planner.next(graph, begin); require(plan.ok(), "Bounded partition planned");
            require(plan.value().end > begin && plan.value().nodes.size() <= config.partition_limits().nodes, "Partition progresses within its budget");
            operations += plan.value().operations; begin = plan.value().end; ++count;
        }
        require(operations == 260 && count == (260 + 128 * factor - 1) / (128 * factor), "Partition factor scales resource limits");
    }
    config.graph_size_factor = UINT32_MAX;
    const auto huge = config.partition_limits();
    require(huge.nodes == UINT32_MAX - 1 && huge.tensors == UINT32_MAX - 1 && huge.inputs == UINT32_MAX - 1 && huge.outputs == UINT32_MAX - 1,
            "Factor arithmetic saturates at QNN count limits");
    require(huge.staging_bytes >= size_t(256) * 1024 * 1024, "Staging multiplication does not wrap");
    config.single_graph = true; const auto single = config.partition_limits();
    require(single.nodes > 2048 && single.tensors > 16384 && single.inputs > 4096 && single.outputs > 2048,
            "Single graph has no old factor-16 limits");
    require(config.cache_supported(), "Single graph supports persistent caching independently of factor");
    require(!partition_planner(config).next(nullptr, 0).ok() && !partition_planner(config).next(graph, -1).ok() &&
            !partition_planner(config).next(graph, graph->n_nodes).ok(), "Invalid ranges rejected");
}
static void semantic_boundaries() {
    auto ctx = context(100); auto * graph = ggml_new_graph_custom(ctx.get(), 228, false);
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 256);
    auto * increment = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 256);
    auto * value = add(ctx.get(), graph, input, increment);
    value = add(ctx.get(), graph, value, increment);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q6_K, 256, 8192);
    auto * head = ggml_mul_mat(ctx.get(), weights, value); head->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_build_forward_expand(graph, head);
    runtime_config config; auto plan = partition_planner(config).next(graph, 0);
    require(plan.ok() && plan.value().end == graph->n_nodes - 1 && plan.value().operations == 2, "LM head remains separate");
    require(!partition_planner(config).next(graph, plan.value().end).ok(), "LM head handled by its own execution path");

    graph = ggml_new_graph_custom(ctx.get(), 228, false);
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
    auto * frequencies = add(ctx.get(), graph, a, b);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 32, 1, 1);
    auto * positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * rope = ggml_rope_ext(ctx.get(), x, positions, frequencies, 32, GGML_ROPE_TYPE_NEOX, 1024, 10000, 1, 0, 1, 32, 1);
    rope->flags |= GGML_TENSOR_FLAG_COMPUTE; ggml_build_forward_expand(graph, rope);
    plan = partition_planner(config).next(graph, 0);
    require(plan.ok() && plan.value().end == graph->n_nodes - 1, "Host-produced RoPE frequencies remain a boundary");
    auto next = partition_planner(config).next(graph, plan.value().end);
    require(next.ok() && next.value().end == graph->n_nodes, "Planning resumes after host dependency");
}
int main() {
    try { decoder_sizes(); bounded_and_abi_limits(); semantic_boundaries(); std::puts("QAIRT partition policy tests passed"); return 0; }
    catch (const std::exception & error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
}
