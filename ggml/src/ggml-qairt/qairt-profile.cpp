#include "qairt-profile.h"
#include "qairt-timing.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <unordered_set>
#include <chrono>
#include <list>
#include <System/QnnSystemInterface.h>
#include <HTP/QnnHtpGraph.h>

namespace ggml::qairt {


bool optrace_profile_enabled() noexcept {
    const char * value = std::getenv("GGML_QAIRT_PROFILE_OPTRACE");
    return value && std::strcmp(value, "1") == 0;
}

bool optrace_profile_graph(const std::string & name) {
    if (!optrace_profile_enabled()) { return false; }
    const char * filter = std::getenv("GGML_QAIRT_OPTRACE_GRAPHS");
    if (!filter || !*filter) { return true; }
    const std::string values = std::string(",") + filter + ',';
    return values.find(',' + name + ',') != std::string::npos;
}

static std::atomic<uint64_t> optrace_sequence {0};

static status enable_optrace(const std::shared_ptr<runtime_owner> & runtime, Qnn_ProfileHandle_t handle) {
    const auto code = runtime->domain()->call([&](const auto & api) -> Qnn_ErrorHandle_t {
        if (!api.profileSetConfig || !api.profileGetExtendedEventData || !api.profileGetEvents || !api.profileGetSubEvents || !api.profileGetEventData) { return QNN_COMMON_ERROR_NOT_SUPPORTED; }
        QnnProfile_Config_t config = QNN_PROFILE_CONFIG_INIT;
        config.option = QNN_PROFILE_CONFIG_OPTION_ENABLE_OPTRACE;
        config.enableOptrace = 1;
        const QnnProfile_Config_t * configs[] = { &config, nullptr };
        return api.profileSetConfig(handle, configs);
    });
    return check_qnn(code, error_stage::profile_create, "profileSetConfig.optrace");
}

static result<std::filesystem::path> optrace_directory() {
    const wchar_t * text = _wgetenv(L"GGML_QAIRT_OPTRACE_DIR");
    const std::filesystem::path path = text ? text : L"";
    if (path.empty() || !path.is_absolute()) {
        return result<std::filesystem::path>::failure(host_error(error_stage::configuration, "GGML_QAIRT_OPTRACE_DIR", "An absolute output directory is required"));
    }
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) { return result<std::filesystem::path>::failure(host_error(error_stage::configuration, "GGML_QAIRT_OPTRACE_DIR", error.message().c_str())); }
    return result<std::filesystem::path>::success(path);
}

static uint64_t profile_timestamp() {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

static status serialize_optrace(const std::shared_ptr<runtime_owner> & runtime, Qnn_ProfileHandle_t profile,
                               const std::string & name, const char * phase, uint64_t sequence,
                               uint64_t start, uint64_t stop) {
    auto directory = optrace_directory();
    if (!directory.ok()) { return status::failure(directory.error()); }
    auto module = dll_module::load(runtime->config().library_directory / "QnnSystem.dll");
    if (!module.ok()) { return status::failure(module.error()); }
    auto providers_function = module.value()->resolve<decltype(&QnnSystemInterface_getProviders)>("QnnSystemInterface_getProviders");
    if (!providers_function.ok()) { return status::failure(providers_function.error()); }
    const QnnSystemInterface_t ** providers = nullptr;
    uint32_t provider_count = 0;
    auto code = providers_function.value()(&providers, &provider_count);
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::profile_create, "QnnSystemInterface_getProviders"); }
    const QNN_SYSTEM_INTERFACE_VER_TYPE * system = nullptr;
    if (!providers || provider_count > 64) { return check_qnn(QNN_COMMON_ERROR_INVALID_ARGUMENT, error_stage::profile_create, "QnnSystemInterface.providers"); }
    for (uint32_t i = 0; i < provider_count; ++i) {
        if (providers[i] && providers[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR &&
            providers[i]->systemApiVersion.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
            system = &providers[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
            break;
        }
    }
    if (!system || !system->systemProfileCreateSerializationTarget || !system->systemProfileSerializeEventData || !system->systemProfileFreeSerializationTarget) {
        return check_qnn(QNN_COMMON_ERROR_NOT_SUPPORTED, error_stage::profile_create, "QnnSystemProfile.functions");
    }
    const std::string file = name + "_" + phase + "_" + std::to_string(sequence) + ".log";
    const std::string output = directory.value().u8string();
    QnnSystemProfile_SerializationTarget_t target {};
    target.type = QNN_SYSTEM_PROFILE_SERIALIZATION_TARGET_FILE;
    target.file = { file.c_str(), output.c_str() };
    QnnSystemProfile_SerializationTargetConfig_t config {};
    config.type = QNN_SYSTEM_PROFILE_SERIALIZATION_TARGET_CONFIG_SERIALIZATION_HEADER;
    const auto & version = runtime->domain()->identity().version.backendApiVersion;
    const std::string backend_version = std::to_string(version.major) + '.' + std::to_string(version.minor) + '.' + std::to_string(version.patch);
    config.serializationHeader = { "ggml-qairt", "optrace-v1", backend_version.c_str() };
    QnnSystemProfile_SerializationTargetHandle_t handle = nullptr;
    code = system->systemProfileCreateSerializationTarget(target, &config, 1, &handle);
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::profile_create, "systemProfileCreateSerializationTarget"); }
    struct serialization_guard {
        QnnSystemProfile_SerializationTargetHandle_t handle;
        QnnSystemProfile_freeSerializationTargetFn_t free;
        ~serialization_guard() { if (handle) { free(handle); } }
    } guard {handle, system->systemProfileFreeSerializationTarget};
    size_t event_count = 0, object_count = 0;
    code = runtime->domain()->call([&](const auto & api) -> Qnn_ErrorHandle_t {
        const QnnProfile_EventId_t * roots = nullptr;
        uint32_t count = 0;
        auto result = api.profileGetEvents(profile, &roots, &count);
        if (result != QNN_SUCCESS) { return result; }
        if (count > 131072 || (count && !roots)) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
        std::list<std::vector<QnnSystemProfile_ProfileEventV1_t>> storage;
        std::unordered_set<QnnProfile_EventId_t> seen;
        std::function<Qnn_ErrorHandle_t(const QnnProfile_EventId_t *, uint32_t, uint32_t, std::vector<QnnSystemProfile_ProfileEventV1_t> *&)> visit =
            [&](const QnnProfile_EventId_t * ids, uint32_t n, uint32_t depth, std::vector<QnnSystemProfile_ProfileEventV1_t> *& values) -> Qnn_ErrorHandle_t {
            if (depth > 32 || n > 131072 || (n && !ids) || seen.size() + n > 131072) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
            storage.emplace_back(n);
            values = &storage.back();
            for (uint32_t i = 0; i < n; ++i) {
                if (!seen.insert(ids[i]).second) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
                auto & event = (*values)[i];
                event = QNN_SYSTEM_PROFILE_EVENT_V1_INIT;
                event.type = QNN_SYSTEM_PROFILE_EXTENDED_EVENT_DATA;
                event.extendedEventData = QNN_PROFILE_EXTENDED_EVENT_DATA_INIT;
                auto result = api.profileGetExtendedEventData(ids[i], &event.extendedEventData);
                if (result == QNN_PROFILE_ERROR_INCOMPATIBLE_EVENT) {
                    event.type = QNN_SYSTEM_PROFILE_EVENT_DATA;
                    result = api.profileGetEventData(ids[i], &event.eventData);
                }
                if (result != QNN_SUCCESS) { return result; }
                if (event.type == QNN_SYSTEM_PROFILE_EXTENDED_EVENT_DATA) {
                    if (event.extendedEventData.version != QNN_PROFILE_DATA_VERSION_1) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
                    const auto & data = event.extendedEventData.v1;
                    if (data.unit == QNN_PROFILE_EVENTUNIT_OBJECT) {
                        const auto & object = data.backendOpaqueObject.opaqueObject;
                        if (object.len > uint64_t(512) * 1024 * 1024 || (object.len && !object.data)) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
                        ++object_count;
                        profile_record("QAIRT_PROFILE_OBJECT {\"graph\":" + profile_quote(name) + ",\"phase\":" + profile_quote(phase) +
                            ",\"sequence\":" + std::to_string(sequence) + ",\"type\":" + std::to_string(data.type) + ",\"bytes\":" + std::to_string(object.len) +
                            ",\"file\":" + profile_quote(data.backendOpaqueObject.fileName ? data.backendOpaqueObject.fileName : "") +
                            ",\"identifier\":" + profile_quote(data.identifier ? data.identifier : "") + "}");
                    }
                }
                ++event_count;
                const QnnProfile_EventId_t * children = nullptr;
                uint32_t children_count = 0;
                result = api.profileGetSubEvents(ids[i], &children, &children_count);
                if (result != QNN_SUCCESS) { return result; }
                std::vector<QnnSystemProfile_ProfileEventV1_t> * child_values = nullptr;
                result = visit(children, children_count, depth + 1, child_values);
                if (result != QNN_SUCCESS) { return result; }
                event.profileSubEventData = child_values->data();
                event.numSubEvents = children_count;
            }
            return QNN_SUCCESS;
        };
        std::vector<QnnSystemProfile_ProfileEventV1_t> * events = nullptr;
        result = visit(roots, count, 0, events);
        if (result != QNN_SUCCESS) { return result; }
        QnnSystemProfile_ProfileData_t data = QNN_SYSTEM_PROFILE_DATA_INIT;
        data.version = QNN_SYSTEM_PROFILE_DATA_VERSION_1;
        data.v1.header.startTime = start;
        data.v1.header.stopTime = stop;
        data.v1.header.graphName = name.c_str();
        data.v1.header.methodType = std::strcmp(phase, "finalize") == 0 ? QNN_SYSTEM_PROFILE_METHOD_TYPE_BACKEND_FINALIZE : QNN_SYSTEM_PROFILE_METHOD_TYPE_BACKEND_EXECUTE;
        data.v1.profilingEvents = events->data();
        data.v1.numProfilingEvents = count;
        const QnnSystemProfile_ProfileData_t * pointer = &data;
        return system->systemProfileSerializeEventData(handle, &pointer, 1);
    });
    const auto free_code = system->systemProfileFreeSerializationTarget(handle);
    guard.handle = nullptr;
    profile_record("QAIRT_PROFILE_SERIALIZED {\"graph\":" + profile_quote(name) + ",\"phase\":" + profile_quote(phase) +
        ",\"sequence\":" + std::to_string(sequence) + ",\"file\":" + profile_quote((directory.value() / file).u8string()) +
        ",\"events\":" + std::to_string(event_count) + ",\"objects\":" + std::to_string(object_count) + ",\"code\":" + std::to_string(code) +
        ",\"free_code\":" + std::to_string(free_code) + "}");
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::profile_create, "systemProfileSerializeEventData"); }
    return check_qnn(free_code, error_stage::cleanup, "systemProfileFreeSerializationTarget");
}

status finalize_profiled(const std::shared_ptr<runtime_owner> & runtime, Qnn_GraphHandle_t graph, const std::string & name) {
    auto directory = optrace_directory();
    if (!directory.ok()) { return status::failure(directory.error()); }
    const std::string output = directory.value().u8string();
    auto code = runtime->domain()->call([&](const auto & api) -> Qnn_ErrorHandle_t {
        if (!api.graphSetConfig) { return QNN_COMMON_ERROR_NOT_SUPPORTED; }
        QnnHtpGraph_CustomConfig_t custom = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
        custom.option = QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG;
        custom.finalizeConfig.key = "optrace_output_dir";
        custom.finalizeConfig.value.dataType = QNN_DATATYPE_STRING;
        custom.finalizeConfig.value.stringValue = output.c_str();
        QnnGraph_Config_t config = QNN_GRAPH_CONFIG_INIT;
        config.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        config.customConfig = &custom;
        const QnnGraph_Config_t * configs[] = { &config, nullptr };
        return api.graphSetConfig(graph, configs);
    });
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::graph_finalize, "graphSetConfig.optrace_output_dir"); }
    Qnn_ProfileHandle_t handle = nullptr;
    code = runtime->domain()->call([&](const auto & api) { return api.profileCreate(runtime->backend(), QNN_PROFILE_LEVEL_DETAILED, &handle); });
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::profile_create, "profileCreate.optrace_finalize"); }
    unique_qnn_handle<profile_tag> profile;
    profile.adopt_into_empty(handle, runtime->domain());
    auto configured = enable_optrace(runtime, handle);
    if (!configured.ok()) { return configured; }
    const uint64_t sequence = ++optrace_sequence, start = profile_timestamp();
    code = runtime->domain()->call([&](const auto & api) { qnn_timing_scope timing(true); return api.graphFinalize(graph, handle, nullptr); });
    const uint64_t stop = profile_timestamp();
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::graph_finalize, "graphFinalize.optrace"); }
    auto serialized = serialize_optrace(runtime, handle, name, "finalize", sequence, start, stop);
    if (!serialized.ok()) { return serialized; }
    return check_qnn(profile.close_raw(), error_stage::cleanup, "profileFree.optrace_finalize");
}

bool tensor_audit_enabled() noexcept {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_QAIRT_TENSOR_AUDIT");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool profile_metadata_enabled() noexcept { return detailed_profile_enabled() || tensor_audit_enabled(); }

void profile_tensor(const std::string & graph, const tensor_record & tensor) {
    if (!tensor_audit_enabled()) { return; }
    const auto & spec = tensor.spec();
    const auto bytes = tensor.required_bytes();
    std::string text = "QAIRT_PROFILE_TENSOR {\"graph\":" + profile_quote(graph) + ",\"scope\":\"graph\",\"registration\":\"tensorCreateGraphTensor\",\"id\":" +
        std::to_string(tensor.id().value) + ",\"name\":" + profile_quote(spec.name) + ",\"role\":" + std::to_string(spec.role) +
        ",\"dtype\":" + std::to_string(spec.dtype) + ",\"bytes\":" + (bytes.ok() ? std::to_string(bytes.value()) : "null") + ",\"dims\":[";
    for (size_t i = 0; i < spec.dimensions.size(); ++i) { if (i) { text += ','; } text += std::to_string(spec.dimensions[i]); }
    profile_record(text + "]}");
}

bool detailed_profile_enabled() noexcept {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_QAIRT_PROFILE_DETAILED");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled || optrace_profile_enabled();
}

bool detailed_profile_capture() noexcept {
    if (!detailed_profile_enabled()) { return false; }
    const char * trigger = std::getenv("GGML_QAIRT_PROFILE_CAPTURE_TRIGGER");
    if (!trigger) { return true; }
    std::error_code error;
    return std::filesystem::is_regular_file(trigger, error) && !error;
}

std::string profile_quote(const std::string & text) {
    std::string result = "\"";
    static const char hex[] = "0123456789abcdef";
    for (unsigned char value : text) {
        if (value == '"' || value == '\\') { result += '\\'; result += char(value); }
        else if (value < 32) { result += "\\u00"; result += hex[value >> 4]; result += hex[value & 15]; }
        else { result += char(value); }
    }
    return result + '"';
}

void profile_record(const std::string & text) {
    if (!profile_metadata_enabled()) { return; }
    std::fprintf(stderr, "%s\n", text.c_str());
}

void profile_node(const graph_owner & graph, const std::string & name, const op_spec & spec, const Qnn_OpConfig_t & config) {
    if (!profile_metadata_enabled()) { return; }
    std::string text = "QAIRT_PROFILE_NODE {\"graph\":" + profile_quote(name) + ",\"name\":" + profile_quote(spec.name) +
        ",\"op\":" + profile_quote(spec.type_name) + ",\"package\":" + profile_quote(spec.package_name);
    for (const auto & part : {std::make_pair("inputs", &spec.inputs), std::make_pair("outputs", &spec.outputs)}) {
        text += ",\"" + std::string(part.first) + "\":[";
        for (size_t i = 0; i < part.second->size(); ++i) {
            if (i) { text += ','; }
            const auto * tensor = graph.find_tensor((*part.second)[i]);
            if (!tensor) { text += "null"; continue; }
            const auto & item = tensor->spec();
            text += "{\"id\":" + std::to_string(tensor->id().value) + ",\"name\":" + profile_quote(item.name) +
                ",\"role\":" + std::to_string(item.role) + ",\"dtype\":" + std::to_string(item.dtype) + ",\"dims\":[";
            for (size_t j = 0; j < item.dimensions.size(); ++j) { if (j) { text += ','; } text += std::to_string(item.dimensions[j]); }
            text += "]}";
        }
        text += ']';
    }
    text += ",\"parameter_tensors\":[";
    bool first = true;
    for (uint32_t i = 0; i < config.v1.numOfParams; ++i) {
        const auto & parameter = config.v1.params[i];
        if (parameter.paramType != QNN_PARAMTYPE_TENSOR) { continue; }
        if (!first) { text += ','; }
        first = false;
        text += "{\"name\":" + profile_quote(parameter.name ? parameter.name : "") + ",\"id\":" + std::to_string(parameter.tensorParam.v1.id) + "}";
    }
    profile_record(text + "]}");
}

status execute_profiled(const std::shared_ptr<runtime_owner> & runtime, Qnn_GraphHandle_t graph,
                        const std::string & name, Qnn_Tensor_t * inputs, uint32_t input_count,
                        Qnn_Tensor_t * outputs, uint32_t output_count) {
    auto domain = runtime->domain();
    Qnn_ProfileHandle_t handle = nullptr;
    auto code = domain->call([&](const auto & api) {
        if (!api.profileCreate || !api.profileFree || !api.profileGetEvents || !api.profileGetSubEvents || !api.profileGetEventData) {
            return Qnn_ErrorHandle_t(QNN_COMMON_ERROR_NOT_SUPPORTED);
        }
        return api.profileCreate(runtime->backend(), QNN_PROFILE_LEVEL_DETAILED, &handle);
    });
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::profile_create, "profileCreate.detailed"); }
    unique_qnn_handle<profile_tag> profile;
    profile.adopt_into_empty(handle, domain);
    if (optrace_profile_graph(name)) {
        auto configured = enable_optrace(runtime, handle);
        if (!configured.ok()) { return configured; }
    }
    static std::atomic<uint64_t> next_execution {0};
    const uint64_t execution = ++next_execution;
    profile_record("QAIRT_PROFILE_BEGIN {\"graph\":" + profile_quote(name) + ",\"execution\":" + std::to_string(execution) + "}");
    const uint64_t optrace_start = optrace_profile_graph(name) ? profile_timestamp() : 0;
    code = domain->call([&](const auto & api) {
        qnn_timing_scope timing;
        return api.graphExecute(graph, inputs, input_count, outputs, output_count, profile.get(), nullptr);
    });
    if (code != QNN_SUCCESS) { return check_qnn(code, error_stage::graph_execute, "graphExecute.profiled"); }
    if (optrace_profile_graph(name)) {
        auto serialized = serialize_optrace(runtime, handle, name, "execute", ++optrace_sequence, optrace_start, profile_timestamp());
        if (!serialized.ok()) { return serialized; }
        profile_record("QAIRT_PROFILE_END {\"graph\":" + profile_quote(name) + ",\"execution\":" + std::to_string(execution) + ",\"optrace\":true,\"extraction_code\":0}");
        return check_qnn(profile.close_raw(), error_stage::cleanup, "profileFree.optrace_execute");
    }
    size_t event_count = 0;
    auto extracted = domain->call([&](const auto & api) -> Qnn_ErrorHandle_t {
        const QnnProfile_EventId_t * roots = nullptr;
        uint32_t count = 0;
        auto result = api.profileGetEvents(profile.get(), &roots, &count);
        if (result != QNN_SUCCESS) { return result; }
        if (count > 131072 || (count && !roots)) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
        std::unordered_set<QnnProfile_EventId_t> seen;
        std::function<Qnn_ErrorHandle_t(QnnProfile_EventId_t, uint64_t, uint32_t)> visit =
            [&](QnnProfile_EventId_t id, uint64_t parent, uint32_t depth) -> Qnn_ErrorHandle_t {
            if (depth > 32 || seen.size() >= 131072 || !seen.insert(id).second) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
            QnnProfile_EventData_t data {};
            auto result = api.profileGetEventData(id, &data);
            if (result != QNN_SUCCESS) { return result; }
            profile_record("QAIRT_PROFILE_EVENT {\"graph\":" + profile_quote(name) + ",\"execution\":" + std::to_string(execution) +
                ",\"id\":" + std::to_string(id) + ",\"parent\":" + std::to_string(parent) + ",\"depth\":" + std::to_string(depth) +
                ",\"type\":" + std::to_string(data.type) + ",\"unit\":" + std::to_string(data.unit) +
                ",\"value\":" + std::to_string(data.value) + ",\"identifier\":" + profile_quote(data.identifier ? data.identifier : "") + "}");
            ++event_count;
            const QnnProfile_EventId_t * children = nullptr;
            uint32_t child_count = 0;
            result = api.profileGetSubEvents(id, &children, &child_count);
            if (result != QNN_SUCCESS) { return result; }
            if (child_count > 131072 || (child_count && !children)) { return QNN_COMMON_ERROR_INVALID_ARGUMENT; }
            for (uint32_t i = 0; i < child_count; ++i) {
                result = visit(children[i], id, depth + 1);
                if (result != QNN_SUCCESS) { return result; }
            }
            return QNN_SUCCESS;
        };
        for (uint32_t i = 0; i < count; ++i) {
            result = visit(roots[i], 0, 0);
            if (result != QNN_SUCCESS) { return result; }
        }
        return QNN_SUCCESS;
    });
    profile_record("QAIRT_PROFILE_END {\"graph\":" + profile_quote(name) + ",\"execution\":" + std::to_string(execution) +
        ",\"events\":" + std::to_string(event_count) + ",\"extraction_code\":" + std::to_string(extracted) + "}");
    if (extracted != QNN_SUCCESS) { return check_qnn(extracted, error_stage::profile_create, "profileGetEvents.detailed"); }
    return check_qnn(profile.close_raw(), error_stage::cleanup, "profileFree.detailed");
}

}
