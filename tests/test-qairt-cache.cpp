#include "qairt-graph.h"
#include "qairt-system.h"

#include <cstdio>
#include <cstring>
#include <type_traits>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

using namespace ggml::qairt;

static int failures = 0;
#define CHECK(value) do { if (!(value)) { ++failures; std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #value); } } while (0)

template<class T, class = void> struct has_binary_api : std::false_type {};
template<class T> struct has_binary_api<T, std::void_t<decltype(&T::export_binary), decltype(&T::restore)>> : std::true_type {};

namespace ggml::qairt {
struct runtime_test_access {
    static std::shared_ptr<runtime_owner> create(QNN_INTERFACE_VER_TYPE table, bool single_graph = false) {
        QnnInterface_t provider = QNN_INTERFACE_INIT;
        provider.providerName = "cache-test"; provider.QNN_INTERFACE_VER_NAME = table;
        const QnnInterface_t * providers[] = {&provider};
        auto selected = qnn_api::from_providers(providers, 1);
        auto domain = std::shared_ptr<api_domain>(new api_domain({}, std::move(selected).value()));
        runtime_config config; config.library_directory = "C:\\QNN";
        config.single_graph = single_graph;
        config.graph_size_factor = 1;
        config.residual_sum = false;
        config.lm_head_fp16 = false;
        config.persistent_cache = cache_mode::off;
        return std::move(runtime_factory::create(std::make_shared<const runtime_config>(config), domain)).value();
    }
};
}

template<class T> T require(result<T> value) {
    if (!value.ok()) { throw std::runtime_error(value.error().operation + ": " + value.error().message +
        (value.error().qnn_error ? " code=" + std::to_string(*value.error().qnn_error) : "")); }
    return std::move(value).value();
}
static void require(status value) {
    if (!value.ok()) { throw std::runtime_error(value.error().operation + ": " + value.error().message +
        (value.error().qnn_error ? " code=" + std::to_string(*value.error().qnn_error) : "")); }
}

static int handles[4], creates, finalizes, retrieves, imports;
static bool bad_written = false;
static QNN_INTERFACE_VER_TYPE fake_table() {
    QNN_INTERFACE_VER_TYPE api = QNN_INTERFACE_VER_TYPE_INIT;
    api.logCreate = [](QnnLog_Callback_t, QnnLog_Level_t, Qnn_LogHandle_t * h) { *h = &handles[0]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.backendCreate = [](Qnn_LogHandle_t, const QnnBackend_Config_t **, Qnn_BackendHandle_t * h) { *h = &handles[1]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.deviceCreate = [](Qnn_LogHandle_t, const QnnDevice_Config_t **, Qnn_DeviceHandle_t * h) { *h = &handles[2]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    // Mirror the runtime-owned burst/RPC client used by the native backend.
    api.deviceGetInfrastructure = [](const QnnDevice_Infrastructure_t * out) {
        static QnnHtpDevice_Infrastructure_t infrastructure {};
        infrastructure.infraType = QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF;
        infrastructure.perfInfra.createPowerConfigId = [](uint32_t device, uint32_t core, uint32_t * id) {
            CHECK(device == 0 && core == 0); *id = 123; return Qnn_ErrorHandle_t(QNN_SUCCESS);
        };
        infrastructure.perfInfra.setPowerConfig = [](uint32_t id, const QnnHtpPerfInfrastructure_PowerConfig_t ** configs) {
            CHECK(id == 123 && configs && configs[0] && configs[1] && configs[2] && !configs[3]);
            if (configs && configs[0] && configs[1] && configs[2]) {
                CHECK(configs[0]->option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3);
                CHECK(configs[0]->dcvsV3Config.contextId == id && !configs[0]->dcvsV3Config.dcvsEnable);
                CHECK(configs[1]->option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY && configs[1]->rpcControlLatencyConfig == 100);
                CHECK(configs[2]->option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME && configs[2]->rpcPollingTimeConfig == 9999);
            }
            return Qnn_ErrorHandle_t(QNN_SUCCESS);
        };
        infrastructure.perfInfra.destroyPowerConfigId = [](uint32_t id) {
            CHECK(id == 123); return Qnn_ErrorHandle_t(QNN_SUCCESS);
        };
        *const_cast<QnnDevice_Infrastructure_t *>(out) = &infrastructure;
        return Qnn_ErrorHandle_t(QNN_SUCCESS);
    };
    api.logFree = [](Qnn_LogHandle_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.backendFree = [](Qnn_BackendHandle_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.deviceFree = [](Qnn_DeviceHandle_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.contextCreate = [](Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const QnnContext_Config_t **, Qnn_ContextHandle_t * h) { ++creates; *h = &handles[3]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.contextFree = [](Qnn_ContextHandle_t, Qnn_ProfileHandle_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.graphCreate = [](Qnn_ContextHandle_t, const char *, const QnnGraph_Config_t **, Qnn_GraphHandle_t * h) { *h = &handles[3]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.backendValidateOpConfig = [](Qnn_BackendHandle_t, Qnn_OpConfig_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t * t) { static uint32_t id = 0; t->v1.id = id++; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.graphFinalize = [](Qnn_GraphHandle_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) { ++finalizes; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.graphExecute = [](Qnn_GraphHandle_t, const Qnn_Tensor_t *, uint32_t, Qnn_Tensor_t *, uint32_t, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) { return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.contextGetBinarySize = [](Qnn_ContextHandle_t, Qnn_ContextBinarySize_t * n) { *n = 8; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.contextGetBinary = [](Qnn_ContextHandle_t, void * data, Qnn_ContextBinarySize_t n, Qnn_ContextBinarySize_t * written) { std::memcpy(data, "QNN!", 4); *written = bad_written ? n + 1 : 4; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    api.contextCreateFromBinary = [](Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const QnnContext_Config_t **, const void * data, Qnn_ContextBinarySize_t n, Qnn_ContextHandle_t * h, Qnn_ProfileHandle_t) {
        CHECK(n == 4 && std::memcmp(data, "QNN!", 4) == 0); ++imports; *h = &handles[3]; return Qnn_ErrorHandle_t(QNN_SUCCESS);
    };
    api.graphRetrieve = [](Qnn_ContextHandle_t, const char *, Qnn_GraphHandle_t * h) { ++retrieves; *h = &handles[3]; return Qnn_ErrorHandle_t(QNN_SUCCESS); };
    return api;
}

static void large_graph_contract() {
    // Exceed the previous factor-16 binding and metadata limits without allocating tensor payloads.
    std::vector<std::string> names; names.reserve(6146);
    std::vector<Qnn_Tensor_t> inputs(4097, QNN_TENSOR_INIT), outputs(2049, QNN_TENSOR_INIT);
    uint32_t dimensions[] = {1};
    uint32_t id = 0;
    for (auto * list : {&inputs, &outputs}) {
        for (auto & tensor : *list) {
            names.push_back("external_" + std::to_string(id));
            tensor.v1.name = names.back().c_str(); tensor.v1.id = id++;
            tensor.v1.type = list == &inputs ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
            tensor.v1.dataType = QNN_DATATYPE_FLOAT_16; tensor.v1.rank = 1; tensor.v1.dimensions = dimensions;
        }
    }
    QnnSystemContext_GraphInfo_t info = QNN_SYSTEM_CONTEXT_GRAPH_INFO_INIT;
    info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
    info.graphInfoV1 = {"large_decoder", uint32_t(inputs.size()), inputs.data(), uint32_t(outputs.size()), outputs.data()};
    QnnSystemContext_BinaryInfo_t binary {}; binary.version = QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
    binary.contextBinaryInfoV1.buildId = "fixture"; binary.contextBinaryInfoV1.numGraphs = 1; binary.contextBinaryInfoV1.graphs = &info;
    const auto metadata = require(system_runtime_owner::copy_metadata(binary));
    CHECK(metadata.graphs[0].inputs.size() == 4097 && metadata.graphs[0].outputs.size() == 2049);
    auto runtime = runtime_test_access::create(fake_table(), true);
    auto storage = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{'Q','N','N','!'});
    auto context = require(context_owner::restore(runtime, storage));
    {
        auto graph = require(graph_owner::restore(context, metadata.graphs[0]));
        auto binding = require(execution_binding::create(graph));
        CHECK(!binding->validate_complete().ok());
    }
    require(context->close()); context.reset(); require(runtime->close());
}

static void host_tests() {
    CHECK(has_binary_api<context_owner>::value);
    auto runtime = runtime_test_access::create(fake_table());
    auto context = require(context_owner::create(runtime, true));
    auto graph = require(graph_owner::create(context, "matmul"));
    CHECK(!context->export_binary().ok());
    const auto a = require(graph->register_tensor({"a", QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_16, {2,4}, {}}));
    std::array<fp16_bits,12> weights {};
    const auto w = require(graph->register_tensor({"w", QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_16, {3,4}, {}}, {weights.data(),sizeof(weights)}));
    const auto y = require(graph->register_tensor({"y", QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_16, {2,3}, {}}));
    require(graph->add_node(op_spec::matmul(a,w,y))); require(graph->finalize());
    auto bytes = require(context->export_binary()); CHECK(bytes.size() == 4);
    {
        auto binding = require(execution_binding::create(graph));
        CHECK(!context->export_binary().ok());
    }
    bad_written = true; CHECK(!context->export_binary().ok()); bad_written = false;
    graph.reset(); require(context->close()); context.reset();
    auto storage = std::make_shared<const std::vector<uint8_t>>(bytes);
    std::weak_ptr<const std::vector<uint8_t>> retained = storage;
    auto restored = require(context_owner::restore(runtime,storage)); storage.reset();
    CHECK(!retained.expired()); CHECK(restored->imported());
    CHECK(!restored->export_binary().ok()); CHECK(!graph_owner::create(restored,"forbidden").ok());
    restored_graph metadata {"matmul", {{{"a",QNN_TENSOR_TYPE_APP_WRITE,QNN_DATATYPE_FLOAT_16,{2,4},{}},{0}}},
        {{{"y",QNN_TENSOR_TYPE_APP_READ,QNN_DATATYPE_FLOAT_16,{2,3},{}},{7}}}};
    auto retrieved = require(graph_owner::restore(restored,metadata));
    CHECK(retrieved->state() == graph_state::finalized); CHECK(creates == 1 && finalizes == 1 && imports == 1 && retrieves == 1);
    CHECK(!restored->close().ok());
    CHECK(!retrieved->finalize().ok()); CHECK(!retrieved->register_tensor(metadata.inputs[0].spec).ok());
    auto bad = metadata; bad.outputs[0].id = {0}; CHECK(!graph_owner::restore(restored,bad).ok());
    retrieved.reset(); require(restored->close()); restored.reset(); CHECK(retained.expired()); require(runtime->close());
    auto missing = fake_table(); missing.contextCreateFromBinary = nullptr;
    runtime = runtime_test_access::create(missing);
    CHECK(!context_owner::restore(runtime,std::make_shared<const std::vector<uint8_t>>(bytes)).ok()); require(runtime->close());
    runtime = runtime_test_access::create(fake_table());
    context = require(context_owner::create(runtime));
    CHECK(!context->export_binary().ok()); require(context->close()); context.reset(); require(runtime->close());

    uint32_t dimensions[] = {2,4}; char input_name[] = "input";
    Qnn_Tensor_t input = QNN_TENSOR_INIT, output = QNN_TENSOR_INIT;
    input.v1.name = input_name; input.v1.id = 0; input.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
    input.v1.dataType = QNN_DATATYPE_FLOAT_16; input.v1.rank = 2; input.v1.dimensions = dimensions;
    output = input; output.v1.name = "output"; output.v1.id = 7; output.v1.type = QNN_TENSOR_TYPE_APP_READ;
    QnnSystemContext_GraphInfo_t info = QNN_SYSTEM_CONTEXT_GRAPH_INFO_INIT;
    info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1;
    info.graphInfoV1 = {"matmul",1,&input,1,&output};
    QnnSystemContext_BinaryInfo_t binary {};
    binary.version = QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1;
    binary.contextBinaryInfoV1.buildId = "fixture"; binary.contextBinaryInfoV1.numGraphs = 1; binary.contextBinaryInfoV1.graphs = &info;
    auto copied = require(system_runtime_owner::copy_metadata(binary));
    dimensions[0] = 99; input_name[0] = 'X';
    CHECK(copied.graphs[0].inputs[0].spec.dimensions[0] == 2 && copied.graphs[0].inputs[0].spec.name == "input");
    dimensions[0] = 0; CHECK(!system_runtime_owner::copy_metadata(binary).ok()); dimensions[0] = 2;
    binary.contextBinaryInfoV1.numGraphs = 513; CHECK(!system_runtime_owner::copy_metadata(binary).ok()); binary.contextBinaryInfoV1.numGraphs = 1;
    output.v1.id = 0; CHECK(!system_runtime_owner::copy_metadata(binary).ok()); output.v1.id = 7;
    for (int version : {1,2,3}) {
        binary = {};
        binary.version = static_cast<QnnSystemContext_BinaryInfoVersion_t>(version);
        if (version == 1) { binary.contextBinaryInfoV1.buildId="fixture"; binary.contextBinaryInfoV1.numGraphs=1; binary.contextBinaryInfoV1.graphs=&info; }
        if (version == 2) { binary.contextBinaryInfoV2.buildId="fixture"; binary.contextBinaryInfoV2.numGraphs=1; binary.contextBinaryInfoV2.graphs=&info; }
        if (version == 3) { binary.contextBinaryInfoV3.buildId="fixture"; binary.contextBinaryInfoV3.numGraphs=1; binary.contextBinaryInfoV3.graphs=&info; }
        CHECK(system_runtime_owner::copy_metadata(binary).ok());
    }
    info = {}; info.version = QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2;
    info.graphInfoV2 = {"matmul",1,&input,1,&output,0,nullptr};
    CHECK(system_runtime_owner::copy_metadata(binary).ok());
    info.graphInfoV2.numUpdateableTensors=1; CHECK(!system_runtime_owner::copy_metadata(binary).ok());
    info = {}; info.version=QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3;
    info.graphInfoV3.graphName="matmul"; info.graphInfoV3.numGraphInputs=info.graphInfoV3.numGraphOutputs=1;
    info.graphInfoV3.graphInputs=&input; info.graphInfoV3.graphOutputs=&output;
    CHECK(system_runtime_owner::copy_metadata(binary).ok());
    Qnn_Tensor_t input_v2=QNN_TENSOR_INIT;
    input_v2.version=QNN_TENSOR_VERSION_2; input_v2.v2={};
    input_v2.v2.name="input"; input_v2.v2.id=0; input_v2.v2.type=QNN_TENSOR_TYPE_APP_WRITE;
    input_v2.v2.dataType=QNN_DATATYPE_FLOAT_16; input_v2.v2.rank=2; input_v2.v2.dimensions=dimensions;
    input_v2.v2.quantizeParams=QNN_QUANTIZE_PARAMS_INIT;
    info.graphInfoV3.graphInputs=&input_v2;
    CHECK(system_runtime_owner::copy_metadata(binary).ok());
    uint8_t dynamic[]={1,0}; input_v2.v2.isDynamicDimensions=dynamic;
    CHECK(!system_runtime_owner::copy_metadata(binary).ok()); input_v2.v2.isDynamicDimensions=nullptr;
    info.version = static_cast<QnnSystemContext_GraphInfoVersion_t>(99); CHECK(!system_runtime_owner::copy_metadata(binary).ok());
    large_graph_contract();

    auto failing_import=fake_table();
    failing_import.contextCreateFromBinary=[](Qnn_BackendHandle_t,Qnn_DeviceHandle_t,const QnnContext_Config_t **,const void *,Qnn_ContextBinarySize_t,Qnn_ContextHandle_t * h,Qnn_ProfileHandle_t) {
        *h=&handles[3]; return Qnn_ErrorHandle_t(QNN_COMMON_ERROR_GENERAL);
    };
    runtime=runtime_test_access::create(failing_import);
    CHECK(!context_owner::restore(runtime,std::make_shared<const std::vector<uint8_t>>(bytes)).ok());
    require(runtime->close());

    auto failing_free=fake_table();
    failing_free.contextFree=[](Qnn_ContextHandle_t,Qnn_ProfileHandle_t) { return Qnn_ErrorHandle_t(QNN_COMMON_ERROR_GENERAL); };
    runtime=runtime_test_access::create(failing_free);
    storage=std::make_shared<const std::vector<uint8_t>>(bytes); retained=storage;
    restored=require(context_owner::restore(runtime,storage)); storage.reset();
    CHECK(!restored->close().ok()); restored.reset();
    CHECK(!retained.expired()); CHECK(!runtime->close().ok()); runtime.reset();
}

static double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

static void hardware_test(bool producer, const char * path) {
    const auto config = std::make_shared<const runtime_config>(require(config_parser::from_environment()));
    auto runtime = require(runtime_factory::create(config));
    std::shared_ptr<context_owner> context;
    std::shared_ptr<graph_owner> graph;
    tensor_id a, y;
    double prepare_ms = 0, export_ms = 0, save_ms = 0, import_ms = 0;
    const std::array<float,12> source {1,0,1,0, 0,1,0,1, 1,-1,0,0};
    std::array<fp16_bits,12> weights;
    for (size_t i=0;i<weights.size();++i) { weights[i].bits=ggml_fp32_to_fp16(source[i]); }
    if (producer) {
        const auto begin=std::chrono::steady_clock::now();
        context=require(context_owner::create(runtime,true)); graph=require(graph_owner::create(context,"m3_matmul"));
        a=require(graph->register_tensor({"a",QNN_TENSOR_TYPE_APP_WRITE,QNN_DATATYPE_FLOAT_16,{2,4},{}}));
        auto w=require(graph->register_tensor({"w",QNN_TENSOR_TYPE_STATIC,QNN_DATATYPE_FLOAT_16,{3,4},{}},{weights.data(),sizeof(weights)}));
        y=require(graph->register_tensor({"y",QNN_TENSOR_TYPE_APP_READ,QNN_DATATYPE_FLOAT_16,{2,3},{}}));
        require(graph->add_node(op_spec::matmul(a,w,y))); require(graph->finalize()); prepare_ms=elapsed(begin);
        const auto exported=std::chrono::steady_clock::now(); auto bytes=require(context->export_binary()); export_ms=elapsed(exported);
        const auto saved=std::chrono::steady_clock::now(); std::ofstream file(path,std::ios::binary|std::ios::trunc);
        file.write(reinterpret_cast<const char *>(bytes.data()),bytes.size()); file.close();
        if (!file) { throw std::runtime_error("Binary save failed"); } save_ms=elapsed(saved);
    } else {
        std::ifstream file(path,std::ios::binary|std::ios::ate); if (!file) { throw std::runtime_error("Binary read failed"); }
        const auto size=file.tellg(); if(size<=0 || uint64_t(size)>uint64_t(4)*1024*1024*1024) { throw std::runtime_error("Binary extent invalid"); }
        auto bytes=std::make_shared<std::vector<uint8_t>>(size_t(size)); file.seekg(0); file.read(reinterpret_cast<char *>(bytes->data()),size);
        if(!file) { throw std::runtime_error("Truncated binary"); }
        auto system=require(system_runtime_owner::create(config->library_directory));
        auto metadata=require(system->inspect({bytes->data(),bytes->size()})); CHECK(metadata.graphs.size()==1);
        const auto imported=std::chrono::steady_clock::now(); context=require(context_owner::restore(runtime,bytes)); import_ms=elapsed(imported);
        graph=require(graph_owner::restore(context,metadata.graphs.at(0))); a=metadata.graphs[0].inputs.at(0).id; y=metadata.graphs[0].outputs.at(0).id;
        bytes.reset(); system.reset();
    }
    for(float scale : {1.0f,2.0f,1.0f}) {
        std::array<fp16_bits,8> inputs; std::array<fp16_bits,6> outputs;
        for(size_t i=0;i<inputs.size();++i) { inputs[i].bits=ggml_fp32_to_fp16(float(i+1)*scale); }
        auto binding=require(execution_binding::create(graph));
        require(binding->bind_input(a,{inputs.data(),sizeof(inputs)})); require(binding->bind_output(y,{outputs.data(),sizeof(outputs)})); require(graph->execute(*binding));
        const float expected[]={4,6,-1,12,14,-1};
        for(size_t i=0;i<outputs.size();++i) { CHECK(std::abs(ggml_fp16_to_fp32(outputs[i].bits)-expected[i]*scale)<0.001f); }
    }
    graph.reset(); require(context->close()); context.reset(); require(runtime->close());
    if (producer) {
        std::printf("{\"producer\":true,\"context_graph_prepare_ms\":%.3f,\"context_binary_export_ms\":%.3f,\"context_binary_save_ms\":%.3f,\"context_from_binary_ms\":null}\n",prepare_ms,export_ms,save_ms);
    } else {
        std::printf("{\"producer\":false,\"context_graph_prepare_ms\":null,\"context_binary_export_ms\":null,\"context_binary_save_ms\":null,\"context_from_binary_ms\":%.3f}\n",import_ms);
    }
}

int main(int argc, char ** argv) {
    try {
        if(argc==3 && (!std::strcmp(argv[1],"--produce") || !std::strcmp(argv[1],"--consume"))) { hardware_test(!std::strcmp(argv[1],"--produce"),argv[2]); }
        else if(argc==1) { host_tests(); }
        else { throw std::runtime_error("Usage: test-qairt-cache [--produce|--consume BINARY]"); }
    } catch(const std::exception & e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); ++failures; }
    std::printf("QAIRT context binary tests: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
