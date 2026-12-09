#include "qairt-backend.h"
#include "qairt-system.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace ggml::qairt {
namespace {
uint64_t now_us() { return uint64_t(ggml_time_us()); }
void require(bool value,const char * message){if(!value){throw std::runtime_error(message);}}
template<class T> T checked(result<T> value) {
    if(!value.ok()){throw value.error();}return std::move(value).value();
}
void write_id(cache_writer & writer,const prepared_run & run,tensor_id id) {
    const auto * tensor=run.graph->find_tensor(id);require(tensor,"Recipe references missing tensor");
    const auto & spec=tensor->spec();require(!spec.quantization,"Quantized external recipe unsupported");
    writer.integer(id.value);writer.string(spec.name);writer.integer(spec.role);writer.integer(spec.dtype);
    writer.integer(spec.dimensions.size());for(auto dimension:spec.dimensions){writer.integer(dimension);}
}
tensor_id read_id(cache_reader & reader,const restored_graph & graph,std::unordered_set<uint32_t> & ids,bool output) {
    reader.count(UINT32_MAX);const auto name=reader.string(128);
    const auto role=reader.integer(),dtype=reader.integer();const auto rank=reader.count(8);
    std::vector<uint32_t> shape;for(size_t i=0;i<rank;++i){shape.push_back(uint32_t(reader.count(UINT32_MAX)));}
    const auto & list=output?graph.outputs:graph.inputs;
    const auto found=std::find_if(list.begin(),list.end(),[&](const auto & t){return t.spec.name==name;});
    require(found!=list.end() && found->spec.role==role && found->spec.dtype==dtype && found->spec.dimensions==shape,"Restored I/O contract mismatch");
    require(ids.insert(found->id.value).second,"Duplicate remapped recipe tensor");
    return found->id;
}
void write_run(cache_writer & writer,const prepared_run & run) {
    writer.bytes({run.durable_key.data(),run.durable_key.size()});writer.string(run.graph->name());
    writer.integer(run.static_bytes);writer.integer(run.contract_nodes);writer.integer(run.contract_slots);
    writer.integer(run.partition?1:0);
    if(run.partition) {
        const auto & p=*run.partition;
        writer.integer(p.qnn_nodes);writer.integer(p.w4_matmuls);writer.integer(p.inputs.size());
        for(const auto & input:p.inputs){writer.integer(input.slot);writer.integer(uint64_t(input.kind));writer.integer(input.node);write_id(writer,run,input.id);}
        writer.integer(p.output_nodes.size());for(auto node:p.output_nodes){writer.integer(node);}
        writer.integer(p.ropes.size());for(const auto & rope:p.ropes){writer.integer(rope.node);}
        writer.integer(p.spans.size());for(const auto & span:p.spans){writer.integer(span.node);writer.integer(span.first_op);writer.integer(span.count);}
    } else {
        writer.integer(run.inputs.size());for(const auto & input:run.inputs){writer.integer(input.node);writer.integer(input.source);write_id(writer,run,input.id);}
    }
    writer.integer(run.outputs.size());for(auto id:run.outputs){write_id(writer,run,id);}
}
std::unique_ptr<prepared_run> read_run(cache_reader & reader,const owned_binary_metadata & metadata,restored_graph & contract,const graph_partition_limits & limits) {
    auto run=std::make_unique<prepared_run>();const auto digest=reader.bytes(32);require(digest.size()==32,"Invalid profile digest");
    std::copy(digest.begin(),digest.end(),run->durable_key.begin());const auto name=reader.string(128);
    const auto graph=std::find_if(metadata.graphs.begin(),metadata.graphs.end(),[&](const auto & g){return g.name==name;});
    require(graph!=metadata.graphs.end(),"Missing graph in binary");contract=*graph;
    run->static_bytes=reader.count(size_t(uint64_t(4)*1024*1024*1024));run->contract_nodes=reader.count(limits.nodes);run->contract_slots=reader.count(limits.tensors);
    require(run->contract_nodes,"Empty graph recipe");std::unordered_set<uint32_t> inputs,outputs;
    if(reader.count(1)) {
        run->partition=std::make_unique<partition_data>();auto & p=*run->partition;
        p.qnn_nodes=reader.count(limits.tensors);p.w4_matmuls=reader.count(run->contract_nodes);
        const auto count=reader.count(contract.inputs.size(), 8);
        for(size_t i=0;i<count;++i) {
            partition_input input {};input.slot=reader.count(run->contract_slots?run->contract_slots-1:0);
            input.kind=partition_input_kind(reader.count(uint64_t(partition_input_kind::sine)));input.node=reader.count(run->contract_nodes-1);
            input.id=read_id(reader,contract,inputs,false);p.inputs.push_back(input);
        }
        const auto output_count=reader.count(contract.outputs.size(), 8);
        for(size_t i=0;i<output_count;++i){p.output_nodes.push_back(reader.count(run->contract_nodes-1));}
        const auto ropes=reader.count(run->contract_nodes, 8);
        for(size_t i=0;i<ropes;++i) {
            partition_rope rope {};rope.node=reader.count(run->contract_nodes-1);
            bool cosine=false,sine=false;
            for(const auto & input:p.inputs){if(input.node!=rope.node){continue;}
                if(input.kind==partition_input_kind::cosine){rope.table.cosine_input=input.id;cosine=true;}
                if(input.kind==partition_input_kind::sine){rope.table.sine_input=input.id;sine=true;}
            }
            require(cosine && sine,"Missing RoPE inputs");p.ropes.push_back(std::move(rope));
        }
        const auto spans=reader.count(run->contract_nodes, 24);
        for(size_t i=0;i<spans;++i) {
            partition_span span {};span.node=reader.count(run->contract_nodes-1);span.first_op=reader.count(p.qnn_nodes);span.count=reader.count(p.qnn_nodes-span.first_op);p.spans.push_back(span);
        }
    } else {
        require(run->contract_nodes==1,"Invalid head recipe");const auto count=reader.count(1);require(count==1,"Missing head input");
        boundary_input input {};input.node=reader.count(0);input.source=reader.count(1);require(input.source==1,"Invalid head source");
        input.id=read_id(reader,contract,inputs,false);run->inputs.push_back(input);
    }
    const auto count=reader.count(contract.outputs.size(), 8);
    for(size_t i=0;i<count;++i){run->outputs.push_back(read_id(reader,contract,outputs,true));}
    require(inputs.size()==contract.inputs.size() && outputs.size()==contract.outputs.size(),"Incomplete external recipe");
    require(run->partition?run->partition->output_nodes.size()==run->outputs.size():run->outputs.size()==1,"Output recipe mismatch");
    return run;
}
}
cache_digest backend_context::profile_identity(const std::vector<uint64_t> & structure,const std::vector<const ggml_tensor *> & constants) {
    require(persistent_ && (cache_phase_==2 || cache_phase_==3),"Identity outside preparation");
    cache_writer description;description.integer(2);description.integer(structure.size());for(auto value:structure){description.integer(value);}
    const auto & provider=runtime_->domain()->identity();description.integer(provider.backend_id);
    for(const auto & version:{provider.version.coreApiVersion,provider.version.backendApiVersion}) {
        description.integer(version.major);description.integer(version.minor);description.integer(version.patch);
    }
    description.string(provider.provider_name);description.string(persistent_->provider_build);description.integer(runtime_->platform().htp_architecture.value_or(0));
    description.integer(runtime_->platform().soc_model.value_or(0));
    const auto & config = runtime_->config();
    description.integer(config.single_graph);description.integer(config.single_graph ? 0 : config.graph_size_factor);
    description.integer(config.residual_sum);description.integer(config.enable_w4fp16);
    description.integer(config.lm_head_fp16);description.integer(config.shared_context);
    // Source bytes are hashed once per immutable upload generation, never during graph execution.
    for(const auto * tensor:constants) {
        auto buffer=tensor->view_src?tensor->view_src->buffer:tensor->buffer;
        require(qairt_buffer(buffer) && readable_tensor(tensor),"Unsupported constant identity buffer");
        const auto * allocation=static_cast<const buffer_context *>(buffer->context);
        const auto offset=reinterpret_cast<uintptr_t>(tensor->data)-reinterpret_cast<uintptr_t>(allocation->storage);
        std::vector<uint64_t> key {allocation->identity,allocation->generation,offset,ggml_nbytes(tensor),uint64_t(tensor->type)};
        const auto found=std::find_if(persistent_->sources.begin(),persistent_->sources.end(),[&](const auto & entry){return entry.key==key;});
        cache_digest digest;
        if(found!=persistent_->sources.end()){digest=found->digest;}
        else if (!persistent_cache_enabled()) {
            // Runtime-only preparation tracks upload generations without reading weight bytes.
            cache_writer identity; for (auto value : key) { identity.integer(value); }
            digest = digest_bytes({identity.data.data(),identity.data.size()});
        }
        else {
            require(ggml_is_contiguous(tensor),"Strided constant identity unsupported");
            digest=digest_bytes({tensor->data,ggml_nbytes(tensor)});stats_.source_hash_bytes+=ggml_nbytes(tensor);
            auto copy=*tensor;copy.buffer=buffer;copy.view_src=nullptr;
            persistent_->sources.push_back({std::move(key),digest,copy});
        }
        const auto generation=std::find_if(persistent_->generations.begin(),persistent_->generations.end(),[&](const auto & entry){return entry.first==allocation;});
        if(generation==persistent_->generations.end()){persistent_->generations.emplace_back(allocation,allocation->generation);}
        else {generation->second=allocation->generation;}
        description.bytes({digest.data(),digest.size()});
    }
    const auto digest=digest_bytes({description.data.data(),description.data.size()});
    if(cache_phase_==2 && std::find(persistent_->requested.begin(),persistent_->requested.end(),digest)==persistent_->requested.end()) {
        require(persistent_->requested.size()<512,"Too many profiles");persistent_->requested.push_back(digest);
    }
    return digest;
}
prepared_run * backend_context::restored_profile(const cache_digest & key,std::vector<uint64_t> local_key) {
    for(const auto & run:cache_){if(run->durable_key==key){run->key=std::move(local_key);return run.get();}}return nullptr;
}
bool backend_context::cache_control(int action) {
    if(!runtime_->config().fixed_profile_supported()){return false;}
    try {
        if(action==GGML_QAIRT_CACHE_QUERY){return persistent_cache_enabled();}
        if(action==GGML_QAIRT_CACHE_READY){return persistent_ && !cache_.empty() && std::all_of(persistent_->generations.begin(),persistent_->generations.end(),[](const auto & g){return g.first->generation==g.second;});}
        if(action==GGML_QAIRT_CACHE_PROBE){cache_phase_=1;return true;}
        if(action==GGML_QAIRT_CACHE_END_PROBE){cache_phase_=0;return true;}
        if(action==GGML_QAIRT_CACHE_ABORT){cache_phase_=0;invalidate();return true;}
        if(action==GGML_QAIRT_CACHE_DESCRIBE) {
            if(!persistent_) {
                persistent_=std::make_unique<cache_session>();
                const auto code=persistent_cache_enabled() ? runtime_->domain()->call([&](const auto & api) -> Qnn_ErrorHandle_t {
                    const char * build=nullptr;
                    if(!api.backendGetBuildId){return QNN_COMMON_ERROR_NOT_SUPPORTED;}
                    const auto code=api.backendGetBuildId(&build);
                    if(code==QNN_SUCCESS && build && strnlen(build,1025)<=1024){persistent_->provider_build=build;}
                    return code;
                }) : QNN_SUCCESS;
                if (!persistent_cache_enabled()) { persistent_->provider_build = "runtime"; }
                require(code==QNN_SUCCESS && !persistent_->provider_build.empty(),"Backend build identity unavailable");
            }
            persistent_->requested.clear();persistent_->generations.clear();cache_phase_=2;return true;
        }
        if(action==GGML_QAIRT_CACHE_RESOLVE) {
            require(persistent_ && !persistent_->requested.empty(),"No selected profiles");
            cache_writer identity;identity.integer(1);identity.integer(persistent_->requested.size());
            for(const auto & digest:persistent_->requested){identity.bytes({digest.data(),digest.size()});}
            persistent_->family=digest_bytes({identity.data.data(),identity.data.size()});
            cache_phase_=3;persistent_->publish_needed=false;
            persistent_->setup_stats=stats_;
            const bool all_local=std::all_of(persistent_->requested.begin(),persistent_->requested.end(),[&](const auto & key){
                return std::any_of(cache_.begin(),cache_.end(),[&](const auto & entry){return entry->durable_key==key;});});
            if(all_local){
                GGML_LOG_INFO("qairt cache: HIT (memory), reusing %zu prepared graphs; no compilation or binary load\n", persistent_->requested.size());
                return true;
            }
            if (!persistent_cache_enabled()) { return true; }
            cache_store store(runtime_->config().cache_directory,runtime_->config().cache_disk_budget);
            const auto load_start=now_us();
            auto artifact=store.load(persistent_->family);
            if(artifact.ok()) {
                auto system=checked(system_runtime_owner::create(runtime_->config().library_directory));
                auto metadata=checked(system->inspect(artifact.value().binary));
                const auto & provider=runtime_->domain()->identity();
                auto same_version=[](const Qnn_Version_t & a,const Qnn_Version_t & b){return a.major==b.major && a.minor==b.minor && a.patch==b.patch;};
                require(metadata.backend_id==provider.backend_id && same_version(metadata.core_version,provider.version.coreApiVersion) &&
                    same_version(metadata.backend_version,provider.version.backendApiVersion) && metadata.build_id==persistent_->provider_build,"Binary runtime identity mismatch");
                cache_reader reader({artifact.value().recipes.data(),artifact.value().recipes.size()});
                require(reader.integer()==1,"Unsupported recipe version");const auto count=reader.count(512);
                require(count==persistent_->requested.size() && count==metadata.graphs.size(),"Incomplete context family");
                std::vector<std::unique_ptr<prepared_run>> restored;std::vector<restored_graph> contracts;
                for(size_t i=0;i<count;++i) {
                    restored_graph contract;auto run=read_run(reader,metadata,contract,runtime_->config().partition_limits());
                    require(run->durable_key==persistent_->requested[i],"Selected profile mismatch");
                    require(std::none_of(contracts.begin(),contracts.end(),[&](const auto & c){return c.name==contract.name;}),"Duplicate graph recipe");
                    restored.push_back(std::move(run));contracts.push_back(std::move(contract));
                }
                reader.end();
                GGML_LOG_INFO("qairt cache: HIT family=%s, loading context binary (%.2f MiB)\n",
                    digest_name(persistent_->family).c_str(), artifact.value().binary->size() / (1024.0 * 1024.0));
                invalidate();
                uint64_t api_us=0;auto context=context_owner::restore(runtime_,artifact.value().binary,&api_us);
                stats_.context_from_binary_us+=api_us;++stats_.context_import_calls;
                if(!context.ok()){throw context.error();}
                auto owner=std::move(context).value();
                for(size_t i=0;i<count;++i){restored[i]->graph=checked(graph_owner::restore(owner,contracts[i]));++stats_.graph_retrievals;}
                cache_=std::move(restored);shared_context_=std::move(owner);++stats_.persistent_hits;
                GGML_LOG_INFO("qairt cache: context binary loaded: total=%.3f ms, QnnContext_createFromBinary=%.3f ms, graphs=%zu\n",
                    (now_us()-load_start)/1000.0, api_us/1000.0, cache_.size());
                return true;
            }
            ++stats_.persistent_misses;invalidate();persistent_->publish_needed=true;
            GGML_LOG_INFO("qairt cache: MISS family=%s, creating and finalizing %zu graphs\n",
                digest_name(persistent_->family).c_str(), persistent_->requested.size());
            for(const auto & source:persistent_->sources){
                const auto * allocation=static_cast<const buffer_context *>(source.tensor.buffer->context);
                if(allocation->generation==source.key[1]){prepare_weight_sidecar(&source.tensor);}
            }
            return true;
        }
        if(action==GGML_QAIRT_CACHE_FINISH) {
            require(persistent_ && shared_context_,"Missing prepared context");
            for(const auto & key:persistent_->requested){require(std::any_of(cache_.begin(),cache_.end(),[&](const auto & r){return r->durable_key==key && !r->key.empty();}),"Unprepared profile");}
            if(persistent_->prepare_start_us){stats_.context_graph_prepare_us+=persistent_->prepare_end_us-persistent_->prepare_start_us;persistent_->prepare_start_us=0;}
            if(stats_.preparations>persistent_->setup_stats.preparations) {
                GGML_LOG_INFO("qairt cache: context/graph preparation completed: graphs=%llu, total=%.3f ms, finalize=%.3f ms\n",
                    (unsigned long long)(stats_.preparations-persistent_->setup_stats.preparations),
                    (stats_.context_graph_prepare_us-persistent_->setup_stats.context_graph_prepare_us)/1000.0,
                    (stats_.finalization_time_us-persistent_->setup_stats.finalization_time_us)/1000.0);
            }
            if(persistent_->publish_needed && runtime_->config().persistent_cache==cache_mode::readwrite && !shared_context_->imported()) {
                cache_writer recipes;recipes.integer(1);recipes.integer(persistent_->requested.size());
                for(const auto & key:persistent_->requested) {
                    const auto run=std::find_if(cache_.begin(),cache_.end(),[&](const auto & r){return r->durable_key==key;});write_run(recipes,**run);
                }
                const auto begin=now_us();auto binary=shared_context_->export_binary();const auto export_us=now_us()-begin;
                stats_.context_binary_export_us+=export_us;
                if(binary.ok()) {
                    GGML_LOG_INFO("qairt cache: context binary exported: %.2f MiB, %.3f ms\n",
                        binary.value().size()/(1024.0*1024.0), export_us/1000.0);
                    cache_store store(runtime_->config().cache_directory,runtime_->config().cache_disk_budget);
                    const auto save=now_us();auto saved=store.publish(persistent_->family,{binary.value().data(),binary.value().size()},{recipes.data.data(),recipes.data.size()});
                    const auto save_us=now_us()-save;stats_.context_binary_save_us+=save_us;
                    if(saved.ok()){
                        ++stats_.persistent_writes;
                        GGML_LOG_INFO("qairt cache: context binary saved: %.3f ms, directory=%s\n",
                            save_us/1000.0, runtime_->config().cache_directory.u8string().c_str());
                    }else{
                        ++stats_.persistent_errors;
                        GGML_LOG_WARN("qairt cache: context binary save failed: %s; using prepared graphs\n", saved.error().message.c_str());
                    }
                } else {
                    ++stats_.persistent_errors;
                    GGML_LOG_WARN("qairt cache: context binary export failed: %s; using prepared graphs\n", binary.error().message.c_str());
                }
            }
            if(persistent_->publish_needed && runtime_->config().persistent_cache==cache_mode::readonly) {
                GGML_LOG_INFO("qairt cache: readonly mode, prepared graphs retained without saving a context binary\n");
            }
            if(runtime_->config().verbose_diagnostics) {
                GGML_LOG_INFO("qairt: persistent cache ready: hits=%llu misses=%llu writes=%llu imports=%llu graphs=%zu prepare_ms=%.3f export_ms=%.3f save_ms=%.3f import_ms=%.3f\n",
                    (unsigned long long)stats_.persistent_hits,(unsigned long long)stats_.persistent_misses,
                    (unsigned long long)stats_.persistent_writes,(unsigned long long)stats_.context_import_calls,cache_.size(),
                    stats_.context_graph_prepare_us/1000.0,stats_.context_binary_export_us/1000.0,
                    stats_.context_binary_save_us/1000.0,stats_.context_from_binary_us/1000.0);
            }
            cache_phase_=0;return true;
        }
        return false;
    } catch(const qairt_error & error) {
        ++stats_.persistent_errors;
        if(action==GGML_QAIRT_CACHE_RESOLVE && !error.qnn_error && error.stage!=error_stage::cleanup) {
            GGML_LOG_INFO("qairt cache: MISS (unusable cached context: %s), creating and finalizing %zu graphs\n",
                error.message.c_str(), persistent_->requested.size());
            ++stats_.persistent_misses;invalidate();cache_phase_=3;persistent_->publish_needed=true;
            for(const auto & source:persistent_->sources){const auto * allocation=static_cast<const buffer_context *>(source.tensor.buffer->context);
                if(allocation->generation==source.key[1]){prepare_weight_sidecar(&source.tensor);}}
            return true;
        }
        cache_phase_=0;invalidate();
        GGML_LOG_ERROR("qairt: cache preparation %s: %s (QNN %llu)\n",error.operation.c_str(),error.message.c_str(),(unsigned long long)error.qnn_error.value_or(0));return false;
    } catch(const std::exception & error) {
        ++stats_.persistent_errors;
        // Invalid metadata is a cold miss before execution; transport failures above propagate.
        if(action==GGML_QAIRT_CACHE_RESOLVE){
            GGML_LOG_INFO("qairt cache: MISS (unusable cached context: %s), creating and finalizing %zu graphs\n",
                error.what(), persistent_->requested.size());
            ++stats_.persistent_misses;invalidate();cache_phase_=3;persistent_->publish_needed=true;
            for(const auto & source:persistent_->sources){const auto * allocation=static_cast<const buffer_context *>(source.tensor.buffer->context);
                if(allocation->generation==source.key[1]){prepare_weight_sidecar(&source.tensor);}}
            return true;
        }
        cache_phase_=0;invalidate();GGML_LOG_ERROR("qairt: cache preparation: %s\n",error.what());return false;
    }
}
}
