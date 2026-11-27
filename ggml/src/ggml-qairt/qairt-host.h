#pragma once

#include "ggml.h"

#include <cstddef>

namespace ggml::qairt {

bool host_neon_enabled() noexcept;

// Convert non-overlapping, possibly unaligned buffers. Supported sources: F32, F16,
// BF16; supported targets: F32, F16. Results preserve GGML scalar conversion bits.
// Validation rejects nonfinite inputs and values outside the finite FP16 range.
// A failed conversion may have written part of the target; callers must discard it.
bool convert_host_floats(const void * source, ggml_type source_type, void * target,
                         ggml_type target_type, size_t count, bool validate) noexcept;
bool finite_host_fp16(const void * source, size_t count) noexcept;

} // namespace ggml::qairt
