#include "llama.h"
#include "llama-context.h"
#include "ggml-qairt.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
unsigned log_errors = 0;
void require(bool value,const char * message) { if (!value) { throw std::runtime_error(message); } }
void logger(ggml_log_level level,const char * text,void *) {
    if (level==GGML_LOG_LEVEL_ERROR) { ++log_errors; }
    if (level==GGML_LOG_LEVEL_ERROR || std::strstr(text,"qairt cache:")) { std::fputs(text,stderr); }
}
int decode(llama_context * ctx,const std::vector<llama_token> & tokens,int position,int output_row=-1) {
    auto batch=llama_batch_init(int32_t(tokens.size()),0,1);batch.n_tokens=int32_t(tokens.size());
    for (int i=0;i<batch.n_tokens;++i) { batch.token[i]=tokens[size_t(i)];batch.pos[i]=position+i;
        batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=i==(output_row<0 ? batch.n_tokens-1 : output_row); }
    const int result=llama_decode(ctx,batch);llama_batch_free(batch);return result;
}
std::vector<float> logits(llama_context * ctx,int vocabulary) {
    llama_synchronize(ctx);auto * values=llama_get_logits_ith(ctx,-1);require(values,"Missing logits");
    std::vector<float> result(values,values+vocabulary);
    require(std::all_of(result.begin(),result.end(),[](float x) { return std::isfinite(x); }),"Nonfinite logits");return result;
}
double nmse(const std::vector<float> & a,const std::vector<float> & b) {
    require(a.size()==b.size(),"Logit shape mismatch");double error=0,energy=0;
    for (size_t i=0;i<a.size();++i) { const double d=double(a[i])-b[i];error+=d*d;energy+=double(a[i])*a[i]; }
    return error/std::max(energy,1e-12);
}
ggml_backend_qairt_stats stats(llama_context * ctx) {
    auto * scheduler=llama_internal_get_sched(ctx);
    for (int i=0;i<ggml_backend_sched_get_n_backends(scheduler);++i) {
        auto * backend=ggml_backend_sched_get_backend(scheduler,i);auto * device=ggml_backend_get_device(backend);
        auto * reg=device ? ggml_backend_dev_backend_reg(device) : nullptr;
        auto get=reg ? reinterpret_cast<ggml_backend_qairt_get_stats_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_qairt_get_stats")) : nullptr;
        ggml_backend_qairt_stats result {};if (get && get(backend,&result)) { return result; }
    }
    throw std::runtime_error("QAIRT stats unavailable");
}
std::vector<float> run(llama_context * ctx,const std::vector<llama_token> & tokens,int vocabulary,uint32_t batch_size) {
    for (size_t offset=0;offset<tokens.size();offset+=batch_size) {
        const auto end=std::min(tokens.size(),offset+batch_size);
        require(decode(ctx,{tokens.begin()+offset,tokens.begin()+end},int(offset))==0,"Prompt execution failed");
        require(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==int(end)-1,"Padding advanced the logical KV position");
    }
    return logits(ctx,vocabulary);
}
}
int main(int argc,char ** argv) {
    try {
        require(argc==2 || (argc==3 && std::strcmp(argv[2],"--dry-run")==0),"Usage: test-qairt-profile-model MODEL [--dry-run]");
        const bool dry_run=argc==3;llama_log_set(logger,nullptr);ggml_log_set(logger,nullptr);ggml_backend_load_all();
        auto * device=ggml_backend_dev_by_name("QAIRT0");require(device,"QAIRT unavailable");
        ggml_backend_dev_t devices[]={device,nullptr};auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=-1;mp.use_extra_bufts=false;mp.no_alloc=dry_run;
        if (dry_run) { mp.load_mode=LLAMA_LOAD_MODE_NONE; }
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);require(bool(model),"Model load failed");
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=cp.n_ubatch=128;cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=8;cp.type_k=cp.type_v=GGML_TYPE_F16;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);require(bool(ctx),"Context creation failed");
        require(llama_qairt_prefill_capacity(ctx.get())==64,"Wrong prefill capacity");
        if (dry_run) {
            require(llama_prepare_qairt(ctx.get(),64,1,1)==0,"Dry-run preparation must be a no-op");
            const auto dry_stats=stats(ctx.get());
            require(dry_stats.preparations==0 && dry_stats.graph_retrievals==0 && dry_stats.executions==0 &&
                dry_stats.source_hash_bytes==0 && dry_stats.persistent_writes==0 && dry_stats.context_import_calls==0,
                "Memory fitting performed QAIRT execution, compilation or disk-cache work");
            std::puts("FIXED_PROFILE dry_run_no_preparation PASS");return 0;
        }
        auto before=stats(ctx.get());require(before.preparations+before.graph_retrievals==3,"Expected three prepared/retrieved graphs");
        const auto * vocab=llama_model_get_vocab(model.get());const int vocabulary=llama_vocab_n_tokens(vocab);
        const char * text="The sky is blue because air scatters sunlight. Explain why in simple terms. ";
        int count=llama_tokenize(vocab,text,int(std::strlen(text)),nullptr,0,true,true);require(count<0,"Tokenization failed");
        std::vector<llama_token> seed(size_t(-count));count=llama_tokenize(vocab,text,int(std::strlen(text)),seed.data(),int(seed.size()),true,true);require(count>0,"Tokenization failed");
        std::vector<llama_token> tokens(512);for (size_t i=0;i<tokens.size();++i) { tokens[i]=seed[i%size_t(count)]; }
        for (uint32_t size : {1u,2u,63u,64u,65u,129u,257u,511u,512u}) {
            llama_memory_clear(llama_get_memory(ctx.get()),true);
            run(ctx.get(),{tokens.begin(),tokens.begin()+size},vocabulary,128);
            std::printf("FIXED_PROFILE size=%u logical_position=%d PASS\n",size,llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0));std::fflush(stdout);
        }
        // Compare padded chunks with one-token execution using the same precision/backend.
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        const std::vector<llama_token> comparison(tokens.begin(),tokens.begin()+65);
        const auto chunked=run(ctx.get(),comparison,vocabulary,128);
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        const auto sequential=run(ctx.get(),comparison,vocabulary,1);
        const auto error=nmse(sequential,chunked);std::printf("FIXED_PROFILE prefill_vs_token_decode_nmse=%.9g (different execution shapes)\n",error);
        // A causal extra token cannot affect the preceding token. Both executions use
        // exactly the same 64-row graph, isolating padding from prefill/decode kernel differences.
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        const std::vector<llama_token> real(tokens.begin(),tokens.begin()+63);
        require(decode(ctx.get(),real,0)==0,"Padded prefix execution failed");const auto padded=logits(ctx.get(),vocabulary);
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        auto exact=real;exact.push_back(0);
        require(decode(ctx.get(),exact,0,62)==0,"Exact-capacity prefix execution failed");const auto unpadded=logits(ctx.get(),vocabulary);
        const auto padding_error=nmse(unpadded,padded);std::printf("FIXED_PROFILE padding_only_nmse=%.9g\n",padding_error);
        require(padding_error<=1e-5,"Padding changed causal prefix accuracy");
        // Scratch rows must not appear in serialized sequence state, including transposed V.
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        run(ctx.get(),{tokens.begin(),tokens.begin()+19},vocabulary,128);
        std::vector<uint8_t> state(llama_state_get_size(ctx.get()));state.resize(llama_state_get_data(ctx.get(),state.data(),state.size()));require(!state.empty(),"State export failed");
        const std::vector<llama_token> tail(tokens.begin()+19,tokens.begin()+26);
        require(decode(ctx.get(),tail,19)==0,"Continuation failed");const auto expected=logits(ctx.get(),vocabulary);
        require(llama_state_set_data(ctx.get(),state.data(),state.size())==state.size(),"State restore failed");
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==18,"State contains padded cells");
        require(decode(ctx.get(),tail,19)==0,"Restored continuation failed");const auto replay=logits(ctx.get(),vocabulary);
        require(expected==replay,"State roundtrip changed logits");std::printf("FIXED_PROFILE state_roundtrip_bytes=%zu PASS\n",state.size());
        const auto errors_before_shift = log_errors;
        // Context shifts must rotate logical KV rows without reading padding scratch rows.
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        run(ctx.get(),{tokens.begin(),tokens.begin()+19},vocabulary,128);
        require(llama_memory_seq_rm(llama_get_memory(ctx.get()),0,0,1),"Prefix removal failed");
        llama_memory_seq_add(llama_get_memory(ctx.get()),0,1,-1,-1);
        require(decode(ctx.get(),{tokens[19]},18)==0,"Shifted continuation failed");
        logits(ctx.get(),vocabulary);
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==18,"Shifted logical position is wrong");
        require(log_errors==errors_before_shift,"KV shift logged a computation error");
        std::puts("FIXED_PROFILE context_shift PASS");
        const auto after=stats(ctx.get());require(after.preparations==before.preparations && after.context_import_calls==before.context_import_calls &&
            after.persistent_writes==before.persistent_writes && after.source_hash_bytes==before.source_hash_bytes,"Cache work occurred during inference");
        std::printf("FIXED_PROFILE no_inference_preparation PASS executions=%llu\n",(unsigned long long)(after.executions-before.executions));
        return 0;
    } catch (const std::exception & error) { std::fprintf(stderr,"FIXED_PROFILE_FAILURE %s\n",error.what());return 1; }
}
