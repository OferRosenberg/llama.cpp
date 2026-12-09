#include "qairt-graph.h"

#include <algorithm>
#include <limits>
#include <chrono>

namespace ggml::qairt {

result<std::vector<uint8_t>> context_owner::export_binary() const {
    using output = result<std::vector<uint8_t>>;
    if (!handle() || !enable_export_ || imported() || unfinished_graphs_ || active_bindings_ || !active_graphs_) {
        return output::failure(host_error(error_stage::binary_restore, "contextGetBinary", "Context is not a complete mutable family"));
    }
    return runtime_->domain()->call([&](const auto & api) -> output {
        if (!api.contextGetBinarySize || !api.contextGetBinary) {
            return output::failure(host_error(error_stage::binary_restore, "contextGetBinary", "Binary export API unavailable"));
        }
        Qnn_ContextBinarySize_t capacity = 0, written = 0;
        auto code = api.contextGetBinarySize(handle(), &capacity);
        if (code != QNN_SUCCESS) { return output::failure(sdk_error(error_stage::binary_restore, "contextGetBinarySize", code)); }
        if (!capacity || capacity > uint64_t(4) * 1024 * 1024 * 1024 || capacity > std::numeric_limits<size_t>::max()) {
            return output::failure(host_error(error_stage::binary_restore, "contextGetBinarySize", "Binary capacity exceeds limit"));
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(capacity));
        code = api.contextGetBinary(handle(), bytes.data(), capacity, &written);
        if (code != QNN_SUCCESS) { return output::failure(sdk_error(error_stage::binary_restore, "contextGetBinary", code)); }
        if (!written || written > capacity) {
            return output::failure(host_error(error_stage::binary_restore, "contextGetBinary", "Invalid written binary size"));
        }
        bytes.resize(static_cast<size_t>(written));
        return output::success(std::move(bytes));
    });
}

result<std::shared_ptr<context_owner>> context_owner::restore(std::shared_ptr<runtime_owner> runtime,
        std::shared_ptr<const std::vector<uint8_t>> binary, uint64_t * api_time_us) {
    using output = result<std::shared_ptr<context_owner>>;
    if (!runtime || runtime->closed() || !binary || binary->empty() || binary->size() > uint64_t(4) * 1024 * 1024 * 1024) {
        return output::failure(host_error(error_stage::binary_restore, "contextCreateFromBinary", "Invalid runtime or binary storage"));
    }
    auto owner = std::shared_ptr<context_owner>(new context_owner(), context_owner::dispose);
    owner->runtime_ = runtime;
    owner->binary_ = std::move(binary);
    auto domain = runtime->domain();
    Qnn_ContextHandle_t context = nullptr;
    auto code = domain->call([&](const auto & api) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = api.contextCreateFromBinary ? api.contextCreateFromBinary(runtime->backend(), runtime->device(),
            runtime->context_configs(), owner->binary_->data(), owner->binary_->size(), &context, runtime->profile()) : QNN_COMMON_ERROR_NOT_SUPPORTED;
        if (api_time_us) { *api_time_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count()); }
        return result;
    });
    if (context) {
        owner->context_.adopt_into_empty(context, domain, {runtime->profile()});
        ++runtime->active_contexts_;
        owner->admitted_ = true;
    }
    if (code != QNN_SUCCESS) { return output::failure(sdk_error(error_stage::binary_restore, "contextCreateFromBinary", code)); }
    if (!context) { return output::failure(host_error(error_stage::binary_restore, "contextCreateFromBinary", "Provider returned no context")); }
    return output::success(std::move(owner));
}

result<std::shared_ptr<graph_owner>> graph_owner::restore(std::shared_ptr<context_owner> context, const restored_graph & metadata) {
    using output = result<std::shared_ptr<graph_owner>>;
    if (!context || !context->handle() || !context->imported() || metadata.name.empty() || metadata.name.size() > 128 ||
        metadata.name.find('\0') != std::string::npos || metadata.inputs.empty() || metadata.outputs.empty() ||
        metadata.inputs.size() > context->runtime()->config().partition_limits().inputs ||
        metadata.outputs.size() > context->runtime()->config().partition_limits().outputs ||
        metadata.inputs.size() > context->runtime()->config().partition_limits().tensors - metadata.outputs.size()) {
        return output::failure(host_error(error_stage::binary_restore, "graphRetrieve", "Invalid restored graph contract"));
    }
    auto graph = std::shared_ptr<graph_owner>(new graph_owner());
    graph->name_ = metadata.name;
    for (bool input : {true, false}) {
        for (const auto & tensor : input ? metadata.inputs : metadata.outputs) {
            const auto role = input ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
            auto bytes = tensor_record::checked_bytes(tensor.spec);
            if (!bytes.ok() || tensor.spec.role != role || tensor.id.value == null_tensor_id.value || graph->find_tensor(tensor.id)) {
                return output::failure(host_error(error_stage::binary_restore, "graphRetrieve", "Invalid restored tensor"));
            }
            for (const auto & existing : graph->tensors_) {
                if (existing->spec().name == tensor.spec.name) {
                    return output::failure(host_error(error_stage::binary_restore, "graphRetrieve", "Duplicate restored tensor name"));
                }
            }
            auto record = std::unique_ptr<tensor_record>(new tensor_record(tensor.spec));
            record->id_ = tensor.id;
            (input ? graph->input_ids_ : graph->output_ids_).push_back(tensor.id);
            graph->tensors_.push_back(std::move(record));
        }
    }
    auto prepared = graph->prepare_bindings();
    if (!prepared.ok()) { return output::failure(prepared.error()); }
    auto code = context->runtime()->domain()->call([&](const auto & api) {
        return api.graphRetrieve ? api.graphRetrieve(context->handle(), graph->name_.c_str(), &graph->graph_) : QNN_COMMON_ERROR_NOT_SUPPORTED;
    });
    if (code != QNN_SUCCESS) { return output::failure(sdk_error(error_stage::binary_restore, "graphRetrieve", code)); }
    if (!graph->graph_) { return output::failure(host_error(error_stage::binary_restore, "graphRetrieve", "Provider returned no graph")); }
    graph->context_ = std::move(context);
    ++graph->context_->active_graphs_;
    graph->state_ = graph_state::finalized;
    return output::success(std::move(graph));
}

}
