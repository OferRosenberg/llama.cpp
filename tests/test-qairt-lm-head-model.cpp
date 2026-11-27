#include "llama-model.h"
#include "ggml-impl.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static void logger(ggml_log_level level,const char * text,void *) {
    if(level==GGML_LOG_LEVEL_ERROR){std::fputs(text,stderr);}
}
struct observation { std::vector<float> hidden; };
static bool capture(ggml_tensor * t,bool ask,void * user) {
    const bool chosen=t->op==GGML_OP_MUL_MAT && std::strcmp(ggml_get_name(t),"result_output")==0;
    if (ask) { return chosen; }
    if (chosen) {
        auto & state=*static_cast<observation *>(user);const auto * x=t->src[1];
        if(x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x)){throw std::runtime_error("Unsupported hidden-state layout");}
        state.hidden.resize(size_t(ggml_nelements(x)));ggml_backend_tensor_get(x,state.hidden.data(),0,state.hidden.size()*4);
    }
    return true;
}
static int decode(llama_context * ctx,const std::vector<llama_token> & tokens,int position) {
    auto batch=llama_batch_init(int32_t(tokens.size()),0,1);batch.n_tokens=int32_t(tokens.size());
    for(int i=0;i<batch.n_tokens;++i){batch.token[i]=tokens[size_t(i)];batch.pos[i]=position+i;
        batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=i==batch.n_tokens-1;}
    const int result=llama_decode(ctx,batch);llama_batch_free(batch);return result;
}
int main(int argc,char ** argv) {
    try {
        if(argc!=2){throw std::runtime_error("Usage: test-qairt-lm-head-model model.gguf");}
        llama_log_set(logger,nullptr);ggml_log_set(logger,nullptr);
        ggml_backend_load_all();auto * device=ggml_backend_dev_by_name("QAIRT0");if(!device){throw std::runtime_error("QAIRT unavailable");}
        ggml_backend_dev_t devices[]={device,nullptr};auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=29;mp.use_extra_bufts=false;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model || !model->output){throw std::runtime_error("Model unavailable");}auto * w=model->output;
        const size_t k=size_t(w->ne[0]),n=size_t(w->ne[1]);
        if(k>8192 || n>200000 || w->type!=GGML_TYPE_Q6_K){throw std::runtime_error("Unexpected head format");}
        std::vector<uint8_t> raw(ggml_nbytes(w));ggml_backend_tensor_get(w,raw.data(),0,raw.size());
        std::vector<float> weights(k*n),row(k);const auto dequantize=ggml_get_type_traits(w->type)->to_float;
        for(size_t j=0;j<n;++j){dequantize(raw.data()+j*w->nb[1],row.data(),int64_t(k));
            for(size_t c=0;c<k;++c){weights[j*k+c]=ggml_fp16_to_fp32(ggml_fp32_to_fp16(row[c]));}}
        raw.clear();raw.shrink_to_fit();
        observation seen;auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=cp.n_ubatch=128;
        cp.n_seq_max=1;cp.n_threads=cp.n_threads_batch=8;cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.offload_kqv=true;cp.op_offload=true;cp.cb_eval=capture;cp.cb_eval_user_data=&seen;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);if(!ctx){throw std::runtime_error("Context unavailable");}
        const char * prompt="<|im_start|>user\nExplain in two short sentences why the sky looks blue during the day.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto * vocab=llama_model_get_vocab(model.get());int count=llama_tokenize(vocab,prompt,int32_t(std::strlen(prompt)),nullptr,0,true,true);
        if(count>=0){throw std::runtime_error("Tokenizer failed");}std::vector<llama_token> tokens(size_t(-count));
        count=llama_tokenize(vocab,prompt,int32_t(std::strlen(prompt)),tokens.data(),int32_t(tokens.size()),true,true);tokens.resize(size_t(count));
        int position=0;double worst=0;std::vector<llama_token> generated;
        for(int step=0;step<21;++step){
            seen.hidden.clear();if(decode(ctx.get(),tokens,position)){throw std::runtime_error("Decode failed");}position+=int(tokens.size());
            if(seen.hidden.size()!=k){throw std::runtime_error("Missing model LM-head input");}
            for(auto & value:seen.hidden){value=ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));}
            const auto * logits=llama_get_logits_ith(ctx.get(),-1);double e2=0,r2=0,max_abs=0;size_t nonfinite=0;uint32_t best_ref=0,best_qnn=0;
            float ref_max=-INFINITY,qnn_max=-INFINITY;
            for(size_t j=0;j<n;++j){double sum=0;const auto * weight=weights.data()+j*k;
                for(size_t c=0;c<k;++c){sum+=double(seen.hidden[c])*weight[c];}
                const float ref=ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(sum))),actual=logits[j];
                if(!std::isfinite(actual) || !std::isfinite(ref)){++nonfinite;continue;}
                const double e=double(actual)-ref;e2+=e*e;r2+=double(ref)*ref;max_abs=std::max(max_abs,std::fabs(e));
                if(ref>ref_max){ref_max=ref;best_ref=uint32_t(j);}if(actual>qnn_max){qnn_max=actual;best_qnn=uint32_t(j);}}
            const double nmse=e2/std::max(r2,1e-30);worst=std::max(worst,nmse);
            std::printf("MODEL_HEAD step=%d nmse=%.9g max_abs=%.9g nonfinite=%zu argmax_ref=%u argmax_actual=%u\n",step,nmse,max_abs,nonfinite,best_ref,best_qnn);
            if(nonfinite || nmse>1e-5 || best_ref!=best_qnn){throw std::runtime_error("LM-head FP16 model reference failed");}
            if(step<20){generated.push_back(llama_token(best_qnn));tokens={llama_token(best_qnn)};}
        }
        std::printf("MODEL_HEAD_PASS steps=21 worst_nmse=%.9g tokens=",worst);
        for(auto token:generated){std::printf("%d,",int(token));}std::printf("\n");return 0;
    }catch(const std::exception & e){std::fprintf(stderr,"MODEL_HEAD_FAILURE %s\n",e.what());return 1;}
}
