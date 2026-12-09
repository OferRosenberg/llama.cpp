#pragma once

#include "llama-batch.h"

#include <algorithm>
#include <stdexcept>

// Build only the computational inputs. The memory context keeps the original batch,
// so padding cannot allocate sequence cells or advance the real positions.
inline llama_ubatch llama_qairt_pad_batch(const llama_ubatch & source, uint32_t prefill_capacity) {
    if (!source.n_tokens || source.n_tokens > prefill_capacity || !source.token || source.is_mixed() ||
        source.embd || source.embd_state || source.embd_row || source.n_pos != 1 ||
        source.n_seqs_unq != 1 || !source.output) {
        throw std::invalid_argument("fixed QAIRT profiles require one token-only sequence within the prefill capacity");
    }
    const uint32_t capacity = source.n_tokens == 1 ? 1 : prefill_capacity;
    const bool has_output = std::any_of(source.output,source.output+source.n_tokens,[](int8_t value) { return value != 0; });
    auto batch = source;
    batch.b_equal_seqs=true;
    batch.n_seqs=1;
    batch.n_seq_tokens=capacity;
    if (capacity == source.n_tokens && has_output) { return batch; }
    auto data = std::make_shared<llama_ubatch::data_t>();
    data->token.assign(capacity,0);
    std::copy_n(source.token,source.n_tokens,data->token.begin());
    // Padding uses a valid existing position. Its KV writes go to private scratch rows.
    data->pos.assign(capacity,source.pos[source.n_tokens-1]);
    std::copy_n(source.pos,source.n_tokens,data->pos.begin());
    if (source.data && source.data->batch_idxs.size()==source.n_tokens) {
        data->batch_idxs.assign(capacity,source.data->batch_idxs.back());
        std::copy_n(source.data->batch_idxs.begin(),source.n_tokens,data->batch_idxs.begin());
    }
    data->n_seq_id.assign(capacity,1);
    data->seq_id.assign(capacity,source.seq_id[0]);
    data->output.assign(capacity,0);
    std::copy_n(source.output,source.n_tokens,data->output.begin());
    // Intermediate chunks still use the same single-output executable; the caller
    // discards this row when the logical batch did not request an output.
    if (!has_output) { data->output[source.n_tokens-1]=1; }
    if (source.decision_order) {
        data->decision_order.assign(capacity,source.decision_order[source.n_tokens-1]);
        std::copy_n(source.decision_order,source.n_tokens,data->decision_order.begin());
        batch.decision_order=data->decision_order.data();
    }
    batch.n_tokens=capacity;
    batch.n_seq_tokens=capacity;
    batch.token=data->token.data();
    batch.pos=data->pos.data();
    batch.n_seq_id=data->n_seq_id.data();
    batch.seq_id=data->seq_id.data();
    batch.output=data->output.data();
    batch.data=std::move(data);
    return batch;
}
