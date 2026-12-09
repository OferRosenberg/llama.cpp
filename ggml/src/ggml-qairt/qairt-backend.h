#pragma once

#include "qairt-graph.h"
#include "qairt-host.h"
#include "qairt-lowering.h"
#include "qairt-weights.h"
#include "qairt-lm-head.h"
#include "ggml-qairt.h"
#include "qairt-cache.h"
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ggml::qairt {

struct buffer_weight {
    size_t bytes = 0;
    w4_weight_upload upload;
};
struct buffer_context {
    void * storage = nullptr;
    size_t size = 0;
    uint64_t identity = 0;
    uint64_t generation = 0;
    bool w4fp16 = false;
    bool diagnostics = false;
    bool lm_head_fp16 = false;
    bool defer_sidecars = false;
    mutable std::mutex weights_mutex;
    std::unordered_map<size_t,buffer_weight> weights;
    std::unordered_map<size_t,fp16_head_upload> fp16_heads;
    void touch() noexcept;
};

bool qairt_buffer(ggml_backend_buffer_t buffer) noexcept;
bool readable_tensor(const ggml_tensor * tensor) noexcept;
void prepare_weight_sidecar(const ggml_tensor * tensor);

struct pending_output {
    ggml_tensor * tensor;
    std::shared_ptr<std::vector<fp16_bits>> values;
};
bool pending_alias(const ggml_tensor * tensor, const std::vector<pending_output> & pending);
const fp16_bits * retained_fp16(const ggml_tensor * tensor, const std::vector<pending_output> & pending);
struct boundary_input {
    size_t node;
    size_t source;
    tensor_id id;
};
struct rope_tables {
    std::vector<fp16_bits> cosine, sine;
    size_t rows = 0;
    tensor_id cosine_input, sine_input;
};
enum class partition_input_kind { numerical, indices, scatter_indices, mask, cosine, sine };
struct partition_input {
    size_t slot;
    tensor_id id;
    partition_input_kind kind;
    size_t node = 0;
};
struct partition_rope {
    size_t node;
    rope_tables table;
    std::vector<float> factors;
};
struct partition_span { size_t node, first_op, count; };
struct partition_data {
    std::vector<partition_input> inputs;
    std::vector<size_t> output_nodes;
    std::vector<partition_rope> ropes;
    std::vector<partition_span> spans;
    std::vector<std::vector<uint8_t>> input_buffers;
    std::vector<std::shared_ptr<std::vector<fp16_bits>>> output_buffers;
    size_t qnn_nodes = 0;
    size_t w4_matmuls = 0;
};
struct prepared_run {
    std::vector<uint64_t> key;
    std::shared_ptr<graph_owner> graph;
    std::vector<boundary_input> inputs;
    std::vector<tensor_id> outputs;
    size_t static_bytes = 0;
    std::unique_ptr<partition_data> partition;
    cache_digest durable_key {};
    size_t contract_nodes = 0, contract_slots = 0;
};

struct cache_session {
    struct source_digest { std::vector<uint64_t> key; cache_digest digest; ggml_tensor tensor; };
    std::vector<source_digest> sources;
    std::vector<cache_digest> requested;
    cache_digest family {};
    ggml_backend_qairt_stats setup_stats {};
    uint64_t prepare_start_us = 0, prepare_end_us = 0;
    bool publish_needed = false;
    std::string provider_build;
    std::vector<std::pair<const buffer_context *,uint64_t>> generations;
};

class backend_context final {
public:
    explicit backend_context(std::shared_ptr<runtime_owner> runtime) : runtime_(std::move(runtime)) {}
    ~backend_context();
    backend_context(const backend_context &) = delete;
    backend_context & operator=(const backend_context &) = delete;
    ggml_status compute(ggml_cgraph * graph);
    bool persistent_cache_enabled() const noexcept { return runtime_->config().cache_supported(); }
    bool cache_control(int action);
    void invalidate() noexcept { cache_.clear(); shared_context_.reset(); }
    ggml_backend_qairt_stats stats() const noexcept {
        auto stats=stats_;stats.context_binary_export_save_us=stats.context_binary_export_us+stats.context_binary_save_us;return stats;
    }
private:
    result<std::vector<fp16_bits>> pack(const ggml_tensor * tensor, const std::vector<pending_output> & pending) const;
    result<std::vector<uint8_t>> numerical_bytes(const ggml_tensor * tensor, const std::vector<pending_output> & pending) const;
    result<std::vector<uint8_t>> mask_bytes(const ggml_tensor * tensor, const std::vector<pending_output> & pending) const;
    result<std::vector<float>> float_parameters(const ggml_tensor * tensor, const std::vector<pending_output> & pending) const;
    status run_partition(const std::vector<ggml_tensor *> & nodes, const std::vector<bool> & exports, const std::vector<uint32_t> & export_reasons, std::vector<pending_output> & pending);
    bool reserve_cache(size_t additional, const prepared_run * keep = nullptr);
    status run_fp16_head(ggml_tensor * tensor, std::vector<pending_output> & pending);
    cache_digest profile_identity(const std::vector<uint64_t> & structure, const std::vector<const ggml_tensor *> & constants);
    prepared_run * restored_profile(const cache_digest & key, std::vector<uint64_t> local_key);
    int cache_phase_ = 0; // 1 probe, 2 describe, 3 prepare; zero is execution.
    std::unique_ptr<cache_session> persistent_;
    ggml_backend_t cpu_backend_ = nullptr;
    std::shared_ptr<runtime_owner> runtime_;
    host_executor host_workers_;
    // Reuse F32 export storage across synchronous executions.
    std::vector<uint8_t> output_staging_;
    std::shared_ptr<context_owner> shared_context_;
    uint64_t next_graph_name_ = 0;
    std::vector<std::unique_ptr<prepared_run>> cache_;
    ggml_backend_qairt_stats stats_ {};
};

}
