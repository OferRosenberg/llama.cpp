#pragma once

#include "qairt-weights.h"

namespace ggml::qairt {

bool fp16_head_weight_layout(const ggml_tensor * tensor) noexcept;
bool fp16_head_supported(const ggml_tensor * tensor) noexcept;

class fp16_head_upload final {
public:
    status update(const ggml_tensor * tensor, size_t offset, size_t bytes);
    std::shared_ptr<const std::vector<fp16_bits>> get() const noexcept { return payload_; }
    size_t source_bytes() const noexcept { return source_bytes_; }
    uint64_t preparations() const noexcept { return preparations_; }
private:
    size_t source_bytes_ = 0;
    bool loaded_ = false;
    uint64_t preparations_ = 0;
    std::vector<std::pair<size_t,size_t>> ranges_;
    std::shared_ptr<const std::vector<fp16_bits>> payload_;
};

}
