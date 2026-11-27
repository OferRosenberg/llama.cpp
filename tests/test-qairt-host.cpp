#include "qairt-host.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace ggml::qairt;
static int failures=0;
static size_t compared_elements=0;
#define CHECK(x) do { if(!(x)){++failures;if(failures<12){std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);}} } while(0)
static void scalar_into(const void * source,ggml_type from,ggml_type to,size_t n,uint8_t * output) {
    const auto * p=static_cast<const uint8_t *>(source);
    for(size_t i=0;i<n;++i){float value;
        if(from==GGML_TYPE_F32){std::memcpy(&value,p+i*4,4);}
        else if(from==GGML_TYPE_F16){uint16_t bits;std::memcpy(&bits,p+i*2,2);value=ggml_fp16_to_fp32(bits);}
        else{ggml_bf16_t bits;std::memcpy(&bits,p+i*2,2);value=ggml_bf16_to_fp32(bits);}
        if(to==GGML_TYPE_F32){std::memcpy(output+i*4,&value,4);}
        else{const auto bits=ggml_fp32_to_fp16(value);std::memcpy(output+i*2,&bits,2);}}
}
static std::vector<uint8_t> scalar(const void * source,ggml_type from,ggml_type to,size_t n) {
    std::vector<uint8_t> out(n*(to==GGML_TYPE_F32?4:2));
    scalar_into(source,from,to,n,out.data());
    return out;
}
static void exact(const void * source,ggml_type from,ggml_type to,size_t n,bool validate=false) {
    const size_t element=to==GGML_TYPE_F32?4:2;const auto expected=scalar(source,from,to,n);
    std::vector<uint8_t> output(n*element+16,0xa5);
    CHECK(convert_host_floats(source,from,output.data()+3,to,n,validate));
    CHECK(std::memcmp(output.data()+3,expected.data(),expected.size())==0);
    CHECK(output[0]==0xa5 && output[2]==0xa5 && output[3+expected.size()]==0xa5);
    compared_elements += n;
}
static void correctness() {
    std::vector<uint16_t> encodings(65536);for(size_t i=0;i<encodings.size();++i){encodings[i]=uint16_t(i);}
    exact(encodings.data(),GGML_TYPE_F16,GGML_TYPE_F32,encodings.size());
    exact(encodings.data(),GGML_TYPE_F16,GGML_TYPE_F16,encodings.size());
    exact(encodings.data(),GGML_TYPE_BF16,GGML_TYPE_F32,encodings.size());
    exact(encodings.data(),GGML_TYPE_BF16,GGML_TYPE_F16,encodings.size());
    std::vector<float> values;uint32_t state=12345;
    for(size_t i=0;i<65536;++i){state=state*1664525u+1013904223u;float value;std::memcpy(&value,&state,4);values.push_back(value);}
    for(uint16_t h=0;h<0x7bff;++h){const float a=ggml_fp16_to_fp32(h),b=ggml_fp16_to_fp32(uint16_t(h+1));
        const float mid=float((double(a)+b)*0.5);
        for(float value:{std::nextafter(mid,-INFINITY),mid,std::nextafter(mid,INFINITY)}){values.push_back(value);values.push_back(-value);}}
    exact(values.data(),GGML_TYPE_F32,GGML_TYPE_F16,values.size());
    exact(values.data(),GGML_TYPE_F32,GGML_TYPE_F32,values.size());
    for(size_t n:{size_t(0),size_t(1),size_t(3),size_t(7),size_t(8),size_t(9),size_t(15),size_t(31),size_t(33)}){
        std::vector<uint8_t> unaligned(values.size()*4+1);std::memcpy(unaligned.data()+1,values.data(),values.size()*4);
        exact(unaligned.data()+1,GGML_TYPE_F32,GGML_TYPE_F16,n);
        std::vector<uint8_t> half(encodings.size()*2+1);std::memcpy(half.data()+1,encodings.data(),encodings.size()*2);
        exact(half.data()+1,GGML_TYPE_F16,GGML_TYPE_F32,n);
    }
    std::vector<float> finite(33,0.25f);std::vector<uint16_t> out(33),half(33,0x3400);
    CHECK(convert_host_floats(finite.data(),GGML_TYPE_F32,out.data(),GGML_TYPE_F16,finite.size(),true));CHECK(finite_host_fp16(half.data(),half.size()));
    for(size_t at:{size_t(0),size_t(7),size_t(8),size_t(32)}){
        for(float value:{65505.0f,-65505.0f,INFINITY,-INFINITY,std::numeric_limits<float>::quiet_NaN()}){
            finite[at]=value;CHECK(!convert_host_floats(finite.data(),GGML_TYPE_F32,out.data(),GGML_TYPE_F16,finite.size(),true));finite[at]=0.25f;}
        half[at]=0x7c00;CHECK(!finite_host_fp16(half.data(),half.size()));half[at]=0x3400;
    }
    for (ggml_type from : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        const size_t element = from == GGML_TYPE_F32 ? 4 : 2;
        std::vector<uint8_t> input(33 * element + 16);
        std::vector<uint8_t> output(33 * 4);
        for (size_t offset = 0; offset < 16; ++offset) {
            for (size_t i = 0; i < 33; ++i) {
                const float value = (float(i) - 16.0f) * 0.25f;
                if (from == GGML_TYPE_F32) { std::memcpy(input.data()+offset+i*4,&value,4); }
                else if (from == GGML_TYPE_F16) { const auto bits=ggml_fp32_to_fp16(value); std::memcpy(input.data()+offset+i*2,&bits,2); }
                else { const auto bits=ggml_fp32_to_bf16(value); std::memcpy(input.data()+offset+i*2,&bits,2); }
            }
            exact(input.data()+offset,from,GGML_TYPE_F16,33,true);
            exact(input.data()+offset,from,GGML_TYPE_F32,33,true);
        }
        for (size_t at : {size_t(0),size_t(7),size_t(8),size_t(32)}) {
            std::fill(input.begin(), input.end(), 0);
            if (from == GGML_TYPE_F32) { const float value=INFINITY; std::memcpy(input.data()+at*4,&value,4); }
            else { const uint16_t bits=from==GGML_TYPE_F16 ? 0xfc00 : 0xff80; std::memcpy(input.data()+at*2,&bits,2); }
            CHECK(!convert_host_floats(input.data(),from,output.data(),GGML_TYPE_F32,33,true));
            CHECK(!convert_host_floats(input.data(),from,output.data(),GGML_TYPE_F16,33,true));
        }
    }
    for (size_t offset=0;offset<16;++offset) {
        std::vector<uint8_t> input(33*2+16,0);
        CHECK(finite_host_fp16(input.data()+offset,33));
        const uint16_t nan=0x7e01; std::memcpy(input.data()+offset+32*2,&nan,2);
        CHECK(!finite_host_fp16(input.data()+offset,33));
    }
    CHECK(!convert_host_floats(finite.data(),GGML_TYPE_I32,out.data(),GGML_TYPE_F16,1,false));
    CHECK(!convert_host_floats(finite.data(),GGML_TYPE_F32,out.data(),GGML_TYPE_BF16,1,false));
#if defined(__aarch64__) || defined(_M_ARM64)
    CHECK(host_neon_enabled());
#endif
    std::printf("HOST_CONVERSION_TEST neon=%d comparisons=%zu failures=%d\n",host_neon_enabled(),compared_elements,failures);
}
static void benchmark(ggml_type from,ggml_type to) {
    constexpr size_t n=151936;std::vector<float> floats(n);std::vector<uint16_t> halves(n);
    for(size_t i=0;i<n;++i){floats[i]=0.25f*std::sin(float(i%4001)*0.043f);halves[i]=ggml_fp32_to_fp16(floats[i]);}
    const void * source=from==GGML_TYPE_F32?static_cast<const void *>(floats.data()):static_cast<const void *>(halves.data());
    std::vector<uint8_t> target(n*(to==GGML_TYPE_F32?4:2));std::vector<double> reference,times;
    for(int sample=0;sample<5;++sample){
        auto begin=std::chrono::steady_clock::now();for(int run=0;run<50;++run){scalar_into(source,from,to,n,target.data());}
        reference.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/50);
        begin=std::chrono::steady_clock::now();for(int run=0;run<50;++run){CHECK(convert_host_floats(source,from,target.data(),to,n,false));}
        times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()/50);
    }
    std::sort(reference.begin(),reference.end());std::sort(times.begin(),times.end());
    std::printf("HOST_BENCH %s_to_%s elements=%zu scalar_us=%.3f neon_us=%.3f speedup=%.2f checksum=%u\n",
        ggml_type_name(from),ggml_type_name(to),n,reference[2],times[2],reference[2]/times[2],unsigned(target.back()));
}
int main(int argc,char ** argv) {
    correctness();if(argc>1 && !std::strcmp(argv[1],"--bench")){benchmark(GGML_TYPE_F16,GGML_TYPE_F32);benchmark(GGML_TYPE_F32,GGML_TYPE_F16);}
    return failures?1:0;
}
