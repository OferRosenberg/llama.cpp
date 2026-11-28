#pragma once

#include "ggml.h"

#include <cstddef>
#include <functional>
#include <memory>

namespace ggml::qairt {

// Owned by a backend, with persistent workers started on the first large job.
// The caller participates. Nested jobs run serially; callbacks finish before return.
class host_executor final {
public:
    explicit host_executor(unsigned threads = 4);
    ~host_executor();
    host_executor(const host_executor &) = delete;
    host_executor & operator=(const host_executor &) = delete;
    void for_ranges(size_t count, size_t minimum_chunk,
                    const std::function<void(size_t, size_t)> & function);
private:
    struct implementation;
    std::unique_ptr<implementation> state_;
};

class host_execution_scope final {
public:
    explicit host_execution_scope(host_executor & executor) noexcept;
    ~host_execution_scope();
    host_execution_scope(const host_execution_scope &) = delete;
    host_execution_scope & operator=(const host_execution_scope &) = delete;
private:
    host_executor * previous_;
};

// Preserve memmove semantics. Only large disjoint copies use the active backend's workers.
void host_memmove(void * target, const void * source, size_t bytes) noexcept;
bool host_neon_enabled() noexcept;

// Convert non-overlapping, possibly unaligned buffers. Supported sources: F32, F16,
// BF16; supported targets: F32, F16. Results preserve GGML scalar conversion bits.
// Validation rejects nonfinite inputs and values outside the finite FP16 range.
// A failed conversion may have written part of the target; callers must discard it.
bool convert_host_floats(const void * source, ggml_type source_type, void * target,
                         ggml_type target_type, size_t count, bool validate) noexcept;
bool finite_host_fp16(const void * source, size_t count) noexcept;

} // namespace ggml::qairt
