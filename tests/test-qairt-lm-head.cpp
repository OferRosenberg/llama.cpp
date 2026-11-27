#include "llama-model.h"
#include "ggml-impl.h"
#include "ggml-qairt.h"
#include "qairt-graph.h"
#include <QnnOpDef.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace ggml::qairt;
using clock_type = std::chrono::steady_clock;
static double ms(clock_type::time_point start) { return std::chrono::duration<double,std::milli>(clock_type::now()-start).count(); }
static void check(status s) {
    if (!s.ok()) { throw std::runtime_error(s.error().operation+": "+s.error().message+" code="+std::to_string(s.error().qnn_error.value_or(0))); }
}
template<class T> static T take(result<T> r) {
    if (!r.ok()) { throw std::runtime_error(r.error().operation+": "+r.error().message+" code="+std::to_string(r.error().qnn_error.value_or(0))); }
    return std::move(r.value());
}
int main(int argc, char ** argv) {
    try {
        const char * model_path=nullptr; bool fc=false,backend_test=false; uint32_t tile=0,m=1,runs=10;
        for (int i=1;i<argc;++i) {
            if (i+1>=argc) { throw std::runtime_error("Expected argument value"); }
            const char * key=argv[i++]; const char * value=argv[i];
            if (!std::strcmp(key,"--backend")) { backend_test=std::strcmp(value,"0")!=0; }
            else if (!std::strcmp(key,"--model")) { model_path=value; }
            else if (!std::strcmp(key,"--op")) {
                if(std::strcmp(value,"fc") && std::strcmp(value,"matmul")){throw std::runtime_error("Expected fc or matmul");}
                fc=!std::strcmp(value,"fc");
            }
            else if (!std::strcmp(key,"--tile")) { tile=uint32_t(std::stoul(value)); }
            else if (!std::strcmp(key,"--m")) { m=uint32_t(std::stoul(value)); }
            else if (!std::strcmp(key,"--runs")) { runs=uint32_t(std::stoul(value)); }
            else { throw std::runtime_error("Unknown argument"); }
        }
        if (!model_path || !m || m>128 || !runs || runs>100) { throw std::runtime_error("Invalid model/batch/runs"); }
        ggml_backend_load_all();
        auto params=llama_model_default_params(); ggml_backend_dev_t devices[]={nullptr};
        params.devices=devices;params.n_gpu_layers=0;params.use_extra_bufts=false;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(model_path,params),llama_model_free);
        if (!model || !model->output) { throw std::runtime_error("Cannot load output weights"); }
        auto * w=model->output; const uint32_t k=uint32_t(w->ne[0]),n=uint32_t(w->ne[1]);
        if (!ggml_is_quantized(w->type) || !ggml_is_contiguous(w) || w->ne[2]!=1 || w->ne[3]!=1 ||
            k>8192 || uint64_t(k)*n>512*1024*1024/2) { throw std::runtime_error("Unsupported weight shape"); }
        auto conversion=clock_type::now();
        std::vector<uint8_t> raw(ggml_nbytes(w));ggml_backend_tensor_get(w,raw.data(),0,raw.size());
        const auto * traits=ggml_get_type_traits(w->type);if (!traits->to_float) { throw std::runtime_error("Missing decoder"); }
        std::vector<uint16_t> weights(size_t(k)*n);std::vector<float> row(k);
        for (uint32_t r=0;r<n;++r) {
            traits->to_float(raw.data()+size_t(r)*w->nb[1],row.data(),k);
            for (uint32_t c=0;c<k;++c) {
                if (!std::isfinite(row[c]) || std::fabs(row[c])>65504) { throw std::runtime_error("Invalid FP16 weight"); }
                weights[size_t(r)*k+c]=ggml_fp32_to_fp16(row[c]);
            }
        }
        std::printf("WEIGHTS name=%s type=%s K=%u N=%u source_bytes=%zu fp16_bytes=%zu conversion_ms=%.3f\n",
            ggml_get_name(w),ggml_type_name(w->type),k,n,raw.size(),weights.size()*2,ms(conversion));

        std::vector<float> backend_output;
        if (backend_test) {
            std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_init_by_name("QAIRT0",nullptr),ggml_backend_free);
            if(!backend){throw std::runtime_error("Cannot initialize QAIRT backend");}
            std::unique_ptr<ggml_context,decltype(&ggml_free)> wc(ggml_init({2*1024*1024,nullptr,true}),ggml_free);
            std::unique_ptr<ggml_context,decltype(&ggml_free)> ac(ggml_init({2*1024*1024,nullptr,true}),ggml_free);
            auto * weight=ggml_new_tensor_2d(wc.get(),w->type,k,n);ggml_set_name(weight,"output.weight");
            auto * x=ggml_new_tensor_2d(ac.get(),GGML_TYPE_F32,k,m);ggml_set_input(x);
            auto * y=ggml_mul_mat(ac.get(),weight,x);ggml_set_name(y,"result_output");ggml_set_output(y);
            if(!ggml_backend_supports_op(backend.get(),weight)){throw std::runtime_error("QAIRT backend rejects LM-head weight leaf");}
            if(!ggml_backend_supports_op(backend.get(),y)){throw std::runtime_error("QAIRT backend rejects Q6_K LM-head projection");}
            std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> wb(ggml_backend_alloc_ctx_tensors(wc.get(),backend.get()),ggml_backend_buffer_free);
            if(!wb){throw std::runtime_error("Cannot allocate backend weights");}
            ggml_backend_buffer_set_usage(wb.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            const size_t split=raw.size()/2;
            ggml_backend_tensor_set(weight,raw.data(),0,split);
            ggml_backend_tensor_set(weight,raw.data()+split,split,raw.size()-split);
            std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> io(ggml_backend_alloc_ctx_tensors(ac.get(),backend.get()),ggml_backend_buffer_free);
            if(!io){throw std::runtime_error("Cannot allocate backend IO");}
            std::vector<float> input(size_t(m)*k);
            for(size_t i=0;i<input.size();++i){input[i]=ggml_fp16_to_fp32(ggml_fp32_to_fp16(0.5f*std::sin(float(i%4001)*0.043f)));}
            ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
            auto * graph=ggml_new_graph(ac.get());ggml_build_forward_expand(graph,y);
            for(int run=0;run<2;++run){if(ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS){throw std::runtime_error("Backend projection failed");}}
            backend_output.resize(size_t(m)*n);ggml_backend_tensor_get(y,backend_output.data(),0,backend_output.size()*4);
            const auto read_stats=reinterpret_cast<ggml_backend_qairt_get_stats_t>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get())),"ggml_backend_qairt_get_stats"));
            ggml_backend_qairt_stats stats{};
            if(!read_stats || !read_stats(backend.get(),&stats) || stats.preparations!=1 || stats.cache_hits!=1 || stats.executions!=2){throw std::runtime_error("Backend projection cache was not reused");}
            std::printf("BACKEND preparations=%llu hits=%llu executions=%llu finalize_ms=%.3f\n",
                (unsigned long long)stats.preparations,(unsigned long long)stats.cache_hits,(unsigned long long)stats.executions,stats.finalization_time_us/1000.0);
        }
        raw.clear();raw.shrink_to_fit(); model.reset();
        std::vector<uint16_t> input(size_t(m)*k),output(size_t(m)*n);
        for (size_t i=0;i<input.size();++i) { input[i]=ggml_fp32_to_fp16(0.5f*std::sin(float(i%4001)*0.043f)); }
        auto config=take(config_parser::from_environment());auto runtime=take(runtime_factory::create(std::make_shared<const runtime_config>(config)));
        auto context=take(context_owner::create(runtime));auto domain=runtime->domain();Qnn_GraphHandle_t graph=nullptr;
        auto call=[&](const char * name,auto && fn) { auto code=domain->call(fn);if(code!=QNN_SUCCESS){throw std::runtime_error(std::string(name)+" code="+std::to_string(code));} };
        auto preparation=clock_type::now();
        call("graphCreate",[&](const auto & api){return api.graphCreate(context->handle(),"lm_head_fp16",runtime->graph_configs(),&graph);});
        if (!tile) { tile=n; } const uint32_t tiles=uint32_t((uint64_t(n)+tile-1)/tile);
        if(tiles>128){throw std::runtime_error("At most 128 output tiles supported");}
        std::vector<Qnn_Tensor_t> outputs;std::vector<std::vector<uint32_t>> shapes;shapes.reserve(tiles*2+1);
        shapes.push_back({m,k});
        auto tensor=[](const char * name,Qnn_TensorType_t role,std::vector<uint32_t> & dims,void * data,size_t bytes) {
            Qnn_Tensor_t t=QNN_TENSOR_INIT;t.v1.name=name;t.v1.type=role;t.v1.dataType=QNN_DATATYPE_FLOAT_16;
            t.v1.rank=uint32_t(dims.size());t.v1.dimensions=dims.data();t.v1.memType=QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf={data,uint32_t(bytes)};return t;
        };
        auto x=tensor("hidden",QNN_TENSOR_TYPE_APP_WRITE,shapes[0],nullptr,0);
        call("tensorCreateGraphTensor(input)",[&](const auto & api){return api.tensorCreateGraphTensor(graph,&x);});
        std::vector<std::string> names;names.reserve(tiles*3);
        std::vector<std::vector<uint16_t>> tile_outputs;tile_outputs.reserve(tiles);
        for (uint32_t first=0;first<n;first+=tile) {
            const uint32_t width=std::min(tile,n-first);
            names.push_back("weight_"+std::to_string(first));shapes.push_back({width,k});
            auto weight=tensor(names.back().c_str(),QNN_TENSOR_TYPE_STATIC,shapes.back(),weights.data()+size_t(first)*k,size_t(width)*k*2);
            call("tensorCreateGraphTensor(weight)",[&](const auto & api){return api.tensorCreateGraphTensor(graph,&weight);});
            names.push_back("logits_"+std::to_string(first));shapes.push_back({m,width});
            auto y=tensor(names.back().c_str(),QNN_TENSOR_TYPE_APP_READ,shapes.back(),nullptr,0);
            call("tensorCreateGraphTensor(output)",[&](const auto & api){return api.tensorCreateGraphTensor(graph,&y);});
            Qnn_Tensor_t inputs[]={x,weight};Qnn_Param_t parameters[2]={QNN_PARAM_INIT,QNN_PARAM_INIT};
            for (int p=0;p<2;++p) { parameters[p].paramType=QNN_PARAMTYPE_SCALAR;parameters[p].name=p ? QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1 : QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0;
                parameters[p].scalarParam.dataType=QNN_DATATYPE_BOOL_8;parameters[p].scalarParam.bool8Value=bool(p); }
            names.push_back("projection_"+std::to_string(first));Qnn_OpConfig_t op=QNN_OPCONFIG_INIT;
            op.v1.name=names.back().c_str();op.v1.packageName="qti.aisw";op.v1.typeName=fc ? QNN_OP_FULLY_CONNECTED : QNN_OP_MAT_MUL;
            op.v1.numOfInputs=2;op.v1.inputTensors=inputs;op.v1.numOfOutputs=1;op.v1.outputTensors=&y;
            op.v1.numOfParams=fc ? 0 : 2;op.v1.params=fc ? nullptr : parameters;
            call("backendValidateOpConfig",[&](const auto & api){return api.backendValidateOpConfig(runtime->backend(),op);});
            call("graphAddNode",[&](const auto & api){return api.graphAddNode(graph,op);});
            tile_outputs.emplace_back(size_t(m)*width);y.v1.clientBuf={tile_outputs.back().data(),uint32_t(size_t(m)*width*2)};outputs.push_back(y);
        }
        const double construct_ms=ms(preparation);auto finalize=clock_type::now();
        call("graphFinalize",[&](const auto & api){return api.graphFinalize(graph,runtime->profile(),nullptr);});
        const double finalize_ms=ms(finalize);x.v1.clientBuf={input.data(),uint32_t(input.size()*2)};
        double execute_ms=0;
        for (uint32_t run=0;run<=runs;++run) {
            auto begin=clock_type::now();call("graphExecute",[&](const auto & api){return api.graphExecute(graph,&x,1,outputs.data(),uint32_t(outputs.size()),runtime->profile(),nullptr);});
            if(run) { execute_ms+=ms(begin); }
        }
        for(uint32_t t=0;t<tiles;++t){const uint32_t first=t*tile,width=std::min(tile,n-first);
            for(uint32_t r=0;r<m;++r){std::copy_n(tile_outputs[t].data()+size_t(r)*width,width,output.data()+size_t(r)*n+first);} }
        double error2=0,reference2=0,max_error=0;size_t nonfinite=0;uint32_t argmax_ref=0,argmax_qnn=0;
        float ref_max=-INFINITY,qnn_max=-INFINITY;
        for(uint32_t r=0;r<m;++r){for(uint32_t j=0;j<n;++j){
            double sum=0;for(uint32_t c=0;c<k;++c){sum+=double(ggml_fp16_to_fp32(input[size_t(r)*k+c]))*ggml_fp16_to_fp32(weights[size_t(j)*k+c]);}
            const float ref=ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(sum))),actual=ggml_fp16_to_fp32(output[size_t(r)*n+j]);
            if(!std::isfinite(actual)||!std::isfinite(ref)){++nonfinite;continue;}const double e=double(actual)-ref;error2+=e*e;reference2+=double(ref)*ref;max_error=std::max(max_error,std::fabs(e));
            if(r==0){if(ref>ref_max){ref_max=ref;argmax_ref=j;}if(actual>qnn_max){qnn_max=actual;argmax_qnn=j;}}
        }}
        if(!backend_output.empty()){
            for(size_t i=0;i<output.size();++i){if(backend_output[i]!=ggml_fp16_to_fp32(output[i])){throw std::runtime_error("Backend logits differ from direct QNN graph");}}
        }
        const double nmse=error2/std::max(reference2,1e-30);
        std::printf("RESULT op=%s M=%u tiles=%u construct_ms=%.3f finalize_ms=%.3f execute_ms=%.3f nmse=%.9g max_abs=%.9g nonfinite=%zu argmax_ref=%u argmax_qnn=%u\n",
            fc?"fc":"matmul",m,tiles,construct_ms,finalize_ms,execute_ms/runs,nmse,max_error,nonfinite,argmax_ref,argmax_qnn);
        check(context->close());context.reset();domain.reset();check(runtime->close());runtime.reset();
        return nonfinite || nmse>1e-5 ? 1 : 0;
    } catch(const std::exception & e){std::fprintf(stderr,"LM_HEAD_FAILURE %s\n",e.what());return 1;}
}
