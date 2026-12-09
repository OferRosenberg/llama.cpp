#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_backend_qairt_cache_action {
    GGML_QAIRT_CACHE_QUERY,
    GGML_QAIRT_CACHE_PROBE,
    GGML_QAIRT_CACHE_DESCRIBE,
    GGML_QAIRT_CACHE_RESOLVE,
    GGML_QAIRT_CACHE_FINISH,
    GGML_QAIRT_CACHE_ABORT,
    GGML_QAIRT_CACHE_END_PROBE,
    GGML_QAIRT_CACHE_READY,
};

struct ggml_backend_qairt_profile {
    uint32_t prefill_tokens;
    uint32_t kv_tokens;
};

typedef bool (*ggml_backend_qairt_get_profile_t)(ggml_backend_t, struct ggml_backend_qairt_profile *);

struct ggml_backend_qairt_stats {
    uint64_t preparations;
    uint64_t cache_hits;
    uint64_t executions;
    uint64_t w4_preparations;
    uint64_t w4_executions;
    uint64_t preparation_time_us;
    uint64_t finalization_time_us;
    uint64_t finalization_failures;
    uint64_t exported_tensors;
    uint64_t fp16_handoffs;
    uint64_t materialized_outputs;
    uint64_t persistent_hits;
    uint64_t persistent_misses;
    uint64_t persistent_writes;
    uint64_t persistent_errors;
    uint64_t source_hash_bytes;
    uint64_t context_graph_prepare_us;
    uint64_t context_binary_export_us;
    uint64_t context_binary_save_us;
    uint64_t context_binary_export_save_us;
    uint64_t context_from_binary_us;
    uint64_t context_import_calls;
    uint64_t graph_retrievals;
};

typedef bool (*ggml_backend_qairt_get_stats_t)(ggml_backend_t backend, struct ggml_backend_qairt_stats * stats);

GGML_BACKEND_API ggml_backend_t ggml_backend_qairt_init(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_qairt_reg(void);

#ifdef __cplusplus
}
#endif
