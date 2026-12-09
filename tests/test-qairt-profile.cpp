#include "../src/llama-qairt-profile.h"

#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(value) do { if (!(value)) { std::fprintf(stderr,"CHECK failed: %s, line %d\n",#value,__LINE__); std::abort(); } } while (0)

static void check_batch(uint32_t real, bool output) {
    std::array<llama_token,64> tokens {};
    std::array<llama_pos,64> positions {};
    std::array<int32_t,64> counts {};
    std::array<llama_seq_id *,64> sequences {};
    std::array<int8_t,64> outputs {};
    llama_seq_id sequence=0;
    for (uint32_t i=0;i<real;++i) { tokens[i]=llama_token(i+10);positions[i]=llama_pos(512-real+i);counts[i]=1;sequences[i]=&sequence; }
    outputs[real-1]=output;
    llama_ubatch batch {};
    batch.n_tokens=real;batch.n_seq_tokens=real;batch.n_seqs=real;batch.n_seqs_unq=1;batch.n_pos=1;
    batch.token=tokens.data();batch.pos=positions.data();batch.n_seq_id=counts.data();batch.seq_id=sequences.data();batch.output=outputs.data();
    const auto padded=llama_qairt_pad_batch(batch,64);
    CHECK(batch.n_tokens==real);
    CHECK(padded.n_seqs==1 && padded.equal_seqs());
    CHECK(padded.n_tokens==(real==1 ? 1u : 64u));
    uint32_t selected=0;
    for (uint32_t i=0;i<padded.n_tokens;++i) {
        if (i<real) { CHECK(padded.token[i]==tokens[i]);CHECK(padded.pos[i]==positions[i]); }
        else { CHECK(padded.token[i]==0);CHECK(padded.pos[i]==511);CHECK(!padded.output[i]); }
        selected+=padded.output[i]!=0;
        CHECK(padded.n_seq_id[i]==1 && padded.seq_id[i][0]==0);
    }
    CHECK(selected==1 && padded.output[real-1]);
    CHECK(outputs[real-1]==output);
}

int main() {
    for (auto size : {1u,2u,31u,63u,64u}) { check_batch(size,false);check_batch(size,true); }
    bool rejected=false;
    try { llama_qairt_pad_batch(llama_ubatch {},64); } catch (const std::invalid_argument &) { rejected=true; }
    CHECK(rejected);
    std::puts("QAIRT computational padding: PASS");
}
