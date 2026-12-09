#include "qairt-system.h"

#include <cstring>

namespace ggml::qairt {
namespace {

template<class T> result<T> invalid(const char * message) {
    return result<T>::failure(host_error(error_stage::binary_restore, "systemMetadata", message));
}

result<std::string> copied_name(const char * text, size_t limit) {
    if (!text) { return invalid<std::string>("Missing metadata string"); }
    const size_t length = strnlen(text, limit + 1);
    if (!length || length > limit) { return invalid<std::string>("Metadata string exceeds limit"); }
    return result<std::string>::success(std::string(text, length));
}

template<class T> result<restored_tensor> copy_tensor(const T & tensor, Qnn_TensorType_t role) {
    auto name = copied_name(tensor.name, 128);
    if (!name.ok()) { return result<restored_tensor>::failure(name.error()); }
    if (tensor.type != role || tensor.id == null_tensor_id.value || !tensor.rank || tensor.rank > 4 || !tensor.dimensions ||
        tensor.dataFormat != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER || tensor.quantizeParams.encodingDefinition != QNN_DEFINITION_UNDEFINED) {
        return invalid<restored_tensor>("Unsupported external tensor metadata");
    }
    tensor_spec spec {std::move(name).value(), role, tensor.dataType,
        std::vector<uint32_t>(tensor.dimensions, tensor.dimensions + tensor.rank), {}};
    auto bytes = tensor_record::checked_bytes(spec);
    if (!bytes.ok()) { return result<restored_tensor>::failure(bytes.error()); }
    return result<restored_tensor>::success({std::move(spec), {tensor.id}});
}

result<restored_tensor> copy_tensor(const Qnn_Tensor_t & tensor, Qnn_TensorType_t role) {
    if (tensor.version == QNN_TENSOR_VERSION_1) { return copy_tensor(tensor.v1, role); }
    if (tensor.version == QNN_TENSOR_VERSION_2) {
        if (tensor.v2.rank > 4) { return invalid<restored_tensor>("Tensor rank exceeds limit"); }
        if (tensor.v2.isDynamicDimensions) {
            for (uint32_t i = 0; i < tensor.v2.rank; ++i) {
                if (tensor.v2.isDynamicDimensions[i]) { return invalid<restored_tensor>("Dynamic tensor dimension unsupported"); }
            }
        }
        return copy_tensor(tensor.v2, role);
    }
    return invalid<restored_tensor>("Unknown tensor metadata version");
}

template<class T> result<restored_graph> copy_graph(const T & graph) {
    auto name = copied_name(graph.graphName, 128);
    if (!name.ok()) { return result<restored_graph>::failure(name.error()); }
    if (!graph.numGraphInputs || !graph.numGraphOutputs ||
        uint64_t(graph.numGraphInputs) + graph.numGraphOutputs > UINT32_MAX - 1 ||
        !graph.graphInputs || !graph.graphOutputs) { return invalid<restored_graph>("Invalid graph I/O inventory"); }
    restored_graph result {std::move(name).value(), {}, {}};
    for (bool input : {true, false}) {
        const uint32_t count = input ? graph.numGraphInputs : graph.numGraphOutputs;
        const auto * tensors = input ? graph.graphInputs : graph.graphOutputs;
        auto & destination = input ? result.inputs : result.outputs;
        for (uint32_t i = 0; i < count; ++i) {
            auto tensor = copy_tensor(tensors[i], input ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ);
            if (!tensor.ok()) { return ggml::qairt::result<restored_graph>::failure(tensor.error()); }
            for (const auto * list : {&result.inputs, &result.outputs}) {
                for (const auto & existing : *list) {
                    if (existing.id.value == tensor.value().id.value || existing.spec.name == tensor.value().spec.name) {
                        return invalid<restored_graph>("Duplicate graph tensor metadata");
                    }
                }
            }
            destination.push_back(std::move(tensor).value());
        }
    }
    return ggml::qairt::result<restored_graph>::success(std::move(result));
}

template<class T> result<owned_binary_metadata> copy_binary(const T & binary) {
    if (!binary.numGraphs || binary.numGraphs > 512 || !binary.graphs) { return invalid<owned_binary_metadata>("Invalid graph count"); }
    auto build = copied_name(binary.buildId, 1024);
    if (!build.ok()) { return result<owned_binary_metadata>::failure(build.error()); }
    owned_binary_metadata metadata;
    metadata.backend_id = binary.backendId;
    metadata.core_version = binary.coreApiVersion; metadata.backend_version = binary.backendApiVersion;
    metadata.build_id = std::move(build).value();
    for (uint32_t i = 0; i < binary.numGraphs; ++i) {
        const auto & graph = binary.graphs[i];
        result<restored_graph> copied = invalid<restored_graph>("Unknown graph metadata version");
        switch (graph.version) {
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: copied = copy_graph(graph.graphInfoV1); break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2:
                if (graph.graphInfoV2.numUpdateableTensors) { return invalid<owned_binary_metadata>("Updateable graphs require separate qualification"); }
                copied = copy_graph(graph.graphInfoV2); break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3:
                if (graph.graphInfoV3.numUpdateableTensors) { return invalid<owned_binary_metadata>("Updateable graphs require separate qualification"); }
                copied = copy_graph(graph.graphInfoV3); break;
            default: break;
        }
        if (!copied.ok()) { return result<owned_binary_metadata>::failure(copied.error()); }
        for (const auto & existing : metadata.graphs) {
            if (existing.name == copied.value().name) { return invalid<owned_binary_metadata>("Duplicate graph name"); }
        }
        metadata.graphs.push_back(std::move(copied).value());
    }
    return result<owned_binary_metadata>::success(std::move(metadata));
}

}

result<owned_binary_metadata> system_runtime_owner::copy_metadata(const QnnSystemContext_BinaryInfo_t & metadata) {
    switch (metadata.version) {
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: return copy_binary(metadata.contextBinaryInfoV1);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: return copy_binary(metadata.contextBinaryInfoV2);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: return copy_binary(metadata.contextBinaryInfoV3);
        default: return invalid<owned_binary_metadata>("Unknown binary metadata version");
    }
}

result<std::shared_ptr<system_runtime_owner>> system_runtime_owner::create(const std::filesystem::path & directory) {
    using output = result<std::shared_ptr<system_runtime_owner>>;
    auto module = dll_module::load(directory / "QnnSystem.dll");
    if (!module.ok()) { return output::failure(module.error()); }
    auto providers = module.value()->resolve<decltype(&QnnSystemInterface_getProviders)>("QnnSystemInterface_getProviders");
    if (!providers.ok()) { return output::failure(providers.error()); }
    const QnnSystemInterface_t ** list = nullptr; uint32_t count = 0;
    auto code = providers.value()(&list, &count);
    if (code != QNN_SUCCESS) { return output::failure(sdk_error(error_stage::binary_restore, "QnnSystemInterface_getProviders", code)); }
    if (!list || !count || count > 1024) { return invalid<std::shared_ptr<system_runtime_owner>>("Invalid System provider inventory"); }
    for (uint32_t i = 0; i < count; ++i) {
        if (!list[i] || list[i]->systemApiVersion.major != QNN_SYSTEM_API_VERSION_MAJOR || list[i]->systemApiVersion.minor < QNN_SYSTEM_API_VERSION_MINOR) { continue; }
        const auto & api = list[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
        if (!api.systemContextCreate || !api.systemContextGetMetaData || !api.systemContextFree) { continue; }
        auto owner = std::make_shared<system_runtime_owner>(); owner->module_ = std::move(module).value(); owner->api_ = api;
        return output::success(std::move(owner));
    }
    return invalid<std::shared_ptr<system_runtime_owner>>("Compatible System provider unavailable");
}

result<owned_binary_metadata> system_runtime_owner::inspect(buffer_view_const binary) {
    if(!binary.data || !binary.bytes || binary.bytes>uint64_t(4)*1024*1024*1024){return invalid<owned_binary_metadata>("Invalid binary extent");}
    const auto * first=static_cast<const uint8_t *>(binary.data);
    return inspect(std::make_shared<const std::vector<uint8_t>>(first,first+binary.bytes));
}
result<owned_binary_metadata> system_runtime_owner::inspect(std::shared_ptr<const std::vector<uint8_t>> storage) {
    if(!storage){return invalid<owned_binary_metadata>("Missing binary ownership");}
    const buffer_view_const binary {storage->data(),storage->size()};
    if (!binary.data || !binary.bytes || binary.bytes > uint64_t(4) * 1024 * 1024 * 1024) { return invalid<owned_binary_metadata>("Invalid binary extent"); }
    std::lock_guard<std::mutex> lock(mutex_);
    struct retained_system {std::shared_ptr<dll_module> module;std::shared_ptr<const std::vector<uint8_t>> binary;};
    auto retention = std::make_unique<retained_system>(retained_system{module_,std::move(storage)});
    QnnSystemContext_Handle_t context = nullptr;
    auto code = api_.systemContextCreate(&context);
    if (code != QNN_SUCCESS) {
        if(context && api_.systemContextFree(context)!=QNN_SUCCESS){(void)retention.release();}
        return result<owned_binary_metadata>::failure(sdk_error(error_stage::binary_restore, "systemContextCreate", code));
    }
    if (!context) { return invalid<owned_binary_metadata>("System returned no context"); }
    const QnnSystemContext_BinaryInfo_t * metadata = nullptr;
    result<owned_binary_metadata> copied = invalid<owned_binary_metadata>("Missing System metadata");
    try {
        code = api_.systemContextGetMetaData(context, binary.data, binary.bytes, &metadata);
        if (code != QNN_SUCCESS) { copied = result<owned_binary_metadata>::failure(sdk_error(error_stage::binary_restore, "systemContextGetMetaData", code)); }
        else if (metadata) { copied = copy_metadata(*metadata); }
    } catch (...) {
        if (api_.systemContextFree(context) != QNN_SUCCESS) { (void) retention.release(); }
        throw;
    }
    code = api_.systemContextFree(context);
    if (code != QNN_SUCCESS) {
        (void) retention.release();
        return result<owned_binary_metadata>::failure(sdk_error(error_stage::cleanup, "systemContextFree", code));
    }
    return copied;
}

}
