#include "qairt-lm-head.h"
#include "qairt-target.h"
#include "ggml-impl.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

using namespace ggml::qairt;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { ++failures; std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); } } while (0)
int main() {
    const int64_t k = 256,n = 8192;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({2*1024*1024,nullptr,true}),ggml_free);
    CHECK(bool(ctx)); if (!ctx) { return 1; }
    auto * w = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q6_K,k,n);
    std::vector<float> original(size_t(k*n));
    for (size_t i=0;i<original.size();++i) { original[i]=0.01f*std::sin(float(i%4001)*0.031f); }
    std::vector<uint8_t> raw(ggml_nbytes(w));
    CHECK(ggml_quantize_chunk(w->type,original.data(),raw.data(),0,n,k,nullptr)==raw.size()); w->data=raw.data();
    CHECK(fp16_head_weight_layout(w));
    auto * x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,1);
    auto * y=ggml_mul_mat(ctx.get(),w,x); CHECK(fp16_head_supported(y));
    const auto old_stride=w->nb[1]; w->nb[1]+=1; CHECK(!fp16_head_weight_layout(w)); w->nb[1]=old_stride;
    fp16_head_upload upload;const size_t half=raw.size()/2;
    CHECK(upload.update(w,half,raw.size()-half).ok()); CHECK(!upload.get());
    CHECK(upload.update(w,half,raw.size()-half).ok()); CHECK(!upload.get());
    CHECK(upload.update(w,0,half).ok()); CHECK(bool(upload.get())); CHECK(upload.preparations()==1);
    CHECK(!upload.update(w,raw.size(),1).ok());
    if (const auto values=upload.get()) {
        std::vector<float> row(size_t(k),0.0f); const auto decode=ggml_get_type_traits(w->type)->to_float;
        for (int64_t r=0;r<n;++r) {
            decode(raw.data()+size_t(r)*w->nb[1],row.data(),k);
            for (int64_t c=0;c<k;++c) { CHECK((*values)[size_t(r*k+c)].bits==ggml_fp32_to_fp16(row[size_t(c)])); }
        }
    }
    const size_t delta=ggml_type_size(w->type)-2;uint16_t saved;std::memcpy(&saved,raw.data()+delta,2);
    const uint16_t nan=0x7e00;std::memcpy(raw.data()+delta,&nan,2);
    CHECK(!upload.update(w,0,ggml_type_size(w->type)).ok());CHECK(!upload.get());CHECK(upload.preparations()==1);
    std::memcpy(raw.data()+delta,&saved,2);CHECK(upload.update(w,0,ggml_type_size(w->type)).ok());CHECK(upload.preparations()==2);
    _putenv_s("GGML_QAIRT_LIBRARY_DIR","C:\\SDK");_putenv_s("GGML_QAIRT_DEVICE","HTP");
    _putenv_s("GGML_QAIRT_LM_HEAD_FP16","0");auto config=config_parser::from_environment();CHECK(config.ok() && !config.value().lm_head_fp16);
    _putenv_s("GGML_QAIRT_LM_HEAD_FP16","1");config=config_parser::from_environment();CHECK(config.ok() && config.value().lm_head_fp16);
    _putenv_s("GGML_QAIRT_LM_HEAD_FP16","true");CHECK(!config_parser::from_environment().ok());
    _putenv_s("GGML_QAIRT_LM_HEAD_FP16","1");_putenv_s("GGML_QAIRT_DEVICE","GPU");CHECK(!config_parser::from_environment().ok());
    std::printf("FP16 LM-head host tests: %d failures\n",failures);return failures ? 1 : 0;
}
