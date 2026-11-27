#pragma once

#include "qairt-graph.h"

namespace ggml::qairt {

bool optrace_profile_enabled() noexcept;
bool optrace_profile_graph(const std::string & name);
status finalize_profiled(const std::shared_ptr<runtime_owner> & runtime, Qnn_GraphHandle_t graph, const std::string & name);

bool tensor_audit_enabled() noexcept;
bool profile_metadata_enabled() noexcept;
void profile_tensor(const std::string & graph, const tensor_record & tensor);
bool detailed_profile_enabled() noexcept;
bool detailed_profile_capture() noexcept;
std::string profile_quote(const std::string & text);
void profile_record(const std::string & text);
void profile_node(const graph_owner & graph, const std::string & name, const op_spec & spec, const Qnn_OpConfig_t & config);
status execute_profiled(const std::shared_ptr<runtime_owner> & runtime, Qnn_GraphHandle_t graph,
                        const std::string & name, Qnn_Tensor_t * inputs, uint32_t input_count,
                        Qnn_Tensor_t * outputs, uint32_t output_count);

}
