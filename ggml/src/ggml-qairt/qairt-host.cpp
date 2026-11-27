#include "qairt-host.h"

#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define QAIRT_HOST_NEON 1
#endif

namespace ggml::qairt {
namespace {

float scalar_value(const uint8_t * input, ggml_type type) noexcept {
    if (type == GGML_TYPE_F32) {
        float value; std::memcpy(&value, input, sizeof(value)); return value;
    }
    if (type == GGML_TYPE_BF16) {
        ggml_bf16_t value; std::memcpy(&value, input, sizeof(value)); return ggml_bf16_to_fp32(value);
    }
    ggml_fp16_t value; std::memcpy(&value, input, sizeof(value)); return ggml_fp16_to_fp32(value);
}

#if QAIRT_HOST_NEON
bool all_lanes(uint32x4_t mask) noexcept {
    return vgetq_lane_u32(mask, 0) && vgetq_lane_u32(mask, 1) &&
           vgetq_lane_u32(mask, 2) && vgetq_lane_u32(mask, 3);
}

void load_floats(const uint8_t * input, ggml_type type, float32x4_t & low, float32x4_t & high) noexcept {
    // memcpy permits unaligned byte buffers without type-punning through float pointers.
    if (type == GGML_TYPE_F32) {
        std::memcpy(&low, input, 16); std::memcpy(&high, input + 16, 16);
    } else {
        uint16x8_t bits; std::memcpy(&bits, input, 16);
        if (type == GGML_TYPE_BF16) {
            low = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(bits)), 16));
            high = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(bits)), 16));
        } else {
            const float16x8_t halves = vreinterpretq_f16_u16(bits);
            low = vcvt_f32_f16(vget_low_f16(halves)); high = vcvt_f32_f16(vget_high_f16(halves));
        }
    }
}
#endif

} // namespace

bool host_neon_enabled() noexcept {
#if QAIRT_HOST_NEON
    return true;
#else
    return false;
#endif
}

bool convert_host_floats(const void * source, ggml_type source_type, void * target,
                         ggml_type target_type, size_t count, bool validate) noexcept {
    if ((source_type != GGML_TYPE_F16 && source_type != GGML_TYPE_F32 && source_type != GGML_TYPE_BF16) ||
        (target_type != GGML_TYPE_F16 && target_type != GGML_TYPE_F32)) { return false; }
    const auto * input = static_cast<const uint8_t *>(source);
    auto * output = static_cast<uint8_t *>(target);
    const size_t source_element = source_type == GGML_TYPE_F32 ? 4 : 2;
    const size_t target_element = target_type == GGML_TYPE_F32 ? 4 : 2;
    size_t i = 0;
#if QAIRT_HOST_NEON
    const float32x4_t limit = vdupq_n_f32(target_type == GGML_TYPE_F16 ? 65504.0f : std::numeric_limits<float>::max());
    for (; count - i >= 8; i += 8) {
        float32x4_t low, high; load_floats(input + i * source_element, source_type, low, high);
        if (validate && (!all_lanes(vcleq_f32(vabsq_f32(low), limit)) ||
                         !all_lanes(vcleq_f32(vabsq_f32(high), limit)))) { return false; }
        // Hardware and GGML differ in NaN payload/canonicalization. Preserve the scalar
        // contract for these rare chunks, including signaling NaNs and signed NaNs.
        if (!all_lanes(vceqq_f32(low, low)) || !all_lanes(vceqq_f32(high, high))) {
            for (size_t lane = 0; lane < 8; ++lane) {
                const float value = scalar_value(input + (i + lane) * source_element, source_type);
                if (target_type == GGML_TYPE_F32) { std::memcpy(output + (i + lane) * 4, &value, 4); }
                else { const auto half = ggml_fp32_to_fp16(value); std::memcpy(output + (i + lane) * 2, &half, 2); }
            }
            continue;
        }
        if (target_type == GGML_TYPE_F32) {
            std::memcpy(output + i * 4, &low, 16); std::memcpy(output + i * 4 + 16, &high, 16);
        } else {
            const uint16x8_t bits = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(low), vcvt_f16_f32(high)));
            std::memcpy(output + i * 2, &bits, 16);
        }
    }
#endif
    for (; i < count; ++i) {
        const float value = scalar_value(input + i * source_element, source_type);
        if (validate && (!std::isfinite(value) || (target_type == GGML_TYPE_F16 && std::fabs(value) > 65504.0f))) { return false; }
        if (target_type == GGML_TYPE_F32) { std::memcpy(output + i * target_element, &value, 4); }
        else { const auto half = ggml_fp32_to_fp16(value); std::memcpy(output + i * target_element, &half, 2); }
    }
    return true;
}

bool finite_host_fp16(const void * source, size_t count) noexcept {
    const auto * input = static_cast<const uint8_t *>(source);
    size_t i = 0;
#if QAIRT_HOST_NEON
    const uint16x8_t exponent = vdupq_n_u16(0x7c00);
    for (; count - i >= 8; i += 8) {
        uint16x8_t bits; std::memcpy(&bits, input + i * 2, 16);
        const uint64x2_t invalid = vreinterpretq_u64_u16(vceqq_u16(vandq_u16(bits, exponent), exponent));
        if (vgetq_lane_u64(invalid, 0) || vgetq_lane_u64(invalid, 1)) { return false; }
    }
#endif
    for (; i < count; ++i) {
        uint16_t bits; std::memcpy(&bits, input + i * 2, 2);
        if ((bits & 0x7c00) == 0x7c00) { return false; }
    }
    return true;
}

} // namespace ggml::qairt
