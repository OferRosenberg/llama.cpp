#include "qairt-host.h"
#include "qairt-lm-head.h"
#include "qairt-lowering.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>

namespace ggml::qairt {
namespace {
constexpr size_t head_weight_limit = size_t(512) * 1024 * 1024;
constexpr size_t head_io_limit = size_t(256) * 1024 * 1024;
status invalid(const char * text) { return status::failure(host_error(error_stage::numerical_check,"FP16 LM-head preparation",text)); }
}

bool fp16_head_weight_layout(const ggml_tensor * t) noexcept {
    return t && t->type == GGML_TYPE_Q6_K && t->ne[0] > 0 && t->ne[0] <= 8192 &&
        t->ne[0] % ggml_blck_size(t->type) == 0 && t->ne[1] >= 8192 &&
        uint64_t(t->ne[1]) <= head_weight_limit / 2 / uint64_t(t->ne[0]) &&
        t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
}
bool fp16_head_supported(const ggml_tensor * t) noexcept {
    if (!t || t->op != GGML_OP_MUL_MAT || !fp16_head_weight_layout(t->src[0]) ||
        !float_layout(t,false) || !float_layout(t->src[1],false)) { return false; }
    const auto * w = t->src[0]; const auto * x = t->src[1];
    for (size_t i = 2; i < GGML_MAX_SRC; ++i) { if (t->src[i]) { return false; } }
    return (ggml_prec_get_acc(t) == GGML_PREC_DEFAULT || ggml_prec_get_acc(t) == GGML_PREC_F32) &&
        ggml_prec_get_src(t,1) == GGML_PREC_DEFAULT && x->ne[0] == w->ne[0] &&
        t->ne[0] == w->ne[1] && t->ne[1] == x->ne[1] && x->ne[1] <= 512 &&
        uint64_t(t->ne[0]) * uint64_t(t->ne[1]) <= head_io_limit / 2;
}

status fp16_head_upload::update(const ggml_tensor * t, size_t offset, size_t bytes) {
    if (!fp16_head_weight_layout(t) || !t->data || offset > ggml_nbytes(t) || bytes > ggml_nbytes(t) - offset) {
        return invalid("Invalid Q6_K shape or upload span");
    }
    if (!bytes) { return status::success(); }
    source_bytes_ = ggml_nbytes(t);
    payload_.reset();
    if (!loaded_) {
        ranges_.push_back({offset,offset + bytes}); std::sort(ranges_.begin(),ranges_.end());
        std::vector<std::pair<size_t,size_t>> merged;
        for (const auto & range : ranges_) {
            if (!merged.empty() && range.first <= merged.back().second) { merged.back().second = std::max(merged.back().second,range.second); }
            else { merged.push_back(range); }
        }
        ranges_ = std::move(merged);
        if (ranges_.size() > 128) { return invalid("Fragmented LM-head upload"); }
        loaded_ = ranges_.size() == 1 && ranges_[0].first == 0 && ranges_[0].second == ggml_nbytes(t);
    }
    if (!loaded_) { return status::success(); }
    auto output = std::make_shared<std::vector<fp16_bits>>(size_t(ggml_nelements(t)));
    std::vector<float> row(size_t(t->ne[0])); const auto decode = ggml_get_type_traits(t->type)->to_float;
    for (size_t r = 0; r < size_t(t->ne[1]); ++r) {
        decode(static_cast<const uint8_t *>(t->data) + r * t->nb[1],row.data(),t->ne[0]);
        if (!convert_host_floats(row.data(), GGML_TYPE_F32, output->data() + r * row.size(),
                                 GGML_TYPE_F16, row.size(), true)) {
            return invalid("Nonfinite or overflowing LM-head weight");
        }
    }
    payload_ = std::move(output); ranges_.clear(); ++preparations_;
    return status::success();
}

}
