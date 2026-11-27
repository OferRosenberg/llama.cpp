#include "qairt-host.h"
#include "qairt-backend.h"
#include "ggml-backend-impl.h"

#include <chrono>
#include <cmath>
#include <cstring>

namespace ggml::qairt {

status backend_context::run_fp16_head(ggml_tensor * t, std::vector<pending_output> & pending) {
    const auto * w = t->src[0]; auto b = w->view_src ? w->view_src->buffer : w->buffer;
    if (!qairt_buffer(b)) { return status::failure(host_error(error_stage::io_binding,"LM head","Weights must be initialized in a QAIRT buffer")); }
    const auto * allocation = static_cast<const buffer_context *>(b->context);
    const size_t offset = reinterpret_cast<uintptr_t>(w->data) - reinterpret_cast<uintptr_t>(allocation->storage);
    std::shared_ptr<const std::vector<fp16_bits>> weights;
    {
        std::lock_guard<std::mutex> lock(allocation->weights_mutex);
        const auto found = allocation->fp16_heads.find(offset);
        if (found != allocation->fp16_heads.end()) { weights = found->second.get(); }
    }
    if (!weights || weights->size() != size_t(ggml_nelements(w))) {
        return status::failure(host_error(error_stage::numerical_check,"LM head","Missing initialization-time FP16 weights"));
    }
    std::vector<uint64_t> key {0x4c4d48454144ULL,1,allocation->identity,allocation->generation,offset,
        uint64_t(w->ne[0]),uint64_t(w->ne[1]),uint64_t(t->ne[1]),uint64_t(t->type),uint64_t(t->src[1]->type)};
    prepared_run * entry = nullptr;
    for (const auto & candidate : cache_) { if (candidate->key == key) { entry = candidate.get(); break; } }
    if (!entry) {
        const size_t bytes = weights->size() * sizeof(fp16_bits);
        if (!reserve_cache(bytes)) { return status::failure(host_error(error_stage::graph_create,"LM head","Graph cache budget exceeded")); }
        auto fresh = std::make_unique<prepared_run>(); fresh->key = std::move(key); fresh->static_bytes = bytes;
        auto start = std::chrono::steady_clock::now();
        std::shared_ptr<context_owner> context;
        if (runtime_->config().shared_context) {
            if (!shared_context_) {
                auto created = context_owner::create(runtime_); if (!created.ok()) { return status::failure(created.error()); }
                shared_context_ = std::move(created).value();
            }
            context = shared_context_;
        } else {
            auto created = context_owner::create(runtime_); if (!created.ok()) { return status::failure(created.error()); }
            context = std::move(created).value();
        }
        auto graph = graph_owner::create(std::move(context),"fp16_lm_head_" + std::to_string(++next_graph_name_));
        if (!graph.ok()) { return status::failure(graph.error()); } fresh->graph = std::move(graph).value();
        const uint32_t k = uint32_t(w->ne[0]),n = uint32_t(w->ne[1]),m = uint32_t(t->ne[1]);
        auto x = fresh->graph->register_tensor({"hidden",QNN_TENSOR_TYPE_APP_WRITE,QNN_DATATYPE_FLOAT_16,{m,k}});
        if (!x.ok()) { return status::failure(x.error()); }
        auto weight = fresh->graph->register_tensor({"weight",QNN_TENSOR_TYPE_STATIC,QNN_DATATYPE_FLOAT_16,{n,k}},
            {weights->data(),bytes});
        if (!weight.ok()) { return status::failure(weight.error()); }
        auto y = fresh->graph->register_tensor({"logits",QNN_TENSOR_TYPE_APP_READ,QNN_DATATYPE_FLOAT_16,{m,n}});
        if (!y.ok()) { return status::failure(y.error()); }
        auto added = fresh->graph->add_node(op_spec::matmul(x.value(),weight.value(),y.value()));
        if (!added.ok()) { return added; }
        auto finalize = std::chrono::steady_clock::now(); auto finalized = fresh->graph->finalize();
        auto end = std::chrono::steady_clock::now();
        stats_.preparation_time_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(end-start).count());
        stats_.finalization_time_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(end-finalize).count());
        stats_.finalization_failures += !finalized.ok(); if (!finalized.ok()) { return finalized; }
        fresh->inputs.push_back({0,1,x.value()}); fresh->outputs.push_back(y.value());
        cache_.push_back(std::move(fresh)); entry = cache_.back().get(); ++stats_.preparations;
    } else { ++stats_.cache_hits; }
    auto input = pack(t->src[1],pending); if (!input.ok()) { return status::failure(input.error()); }
    auto output = std::make_shared<std::vector<fp16_bits>>(size_t(ggml_nelements(t)));
    auto binding = execution_binding::create(entry->graph); if (!binding.ok()) { return status::failure(binding.error()); }
    auto bound = binding.value()->bind_input(entry->inputs[0].id,{input.value().data(),input.value().size()*2});
    if (!bound.ok()) { return bound; }
    bound = binding.value()->bind_output(entry->outputs[0],{output->data(),output->size()*2});
    if (!bound.ok()) { return bound; }
    auto executed = entry->graph->execute(*binding.value()); if (!executed.ok()) { return executed; }
    if (runtime_->config().validate_numerics && !finite_host_fp16(output->data(), output->size())) {
        return status::failure(host_error(error_stage::numerical_check,"LM head","Nonfinite FP16 output"));
    }
    ++stats_.executions; ++stats_.exported_tensors; pending.push_back({t,std::move(output)});
    return status::success();
}

}
