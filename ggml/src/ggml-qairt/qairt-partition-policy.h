#pragma once

#include "qairt-target.h"
#include "ggml.h"
#include <vector>

namespace ggml::qairt {

struct partition_plan {
    int begin = 0;
    int end = 0;
    size_t operations = 0;
    std::vector<ggml_tensor *> nodes;
};

// Plan from the scheduler's supported graph; layer names and model block counts are not required.
class partition_planner final {
public:
    explicit partition_planner(const runtime_config & config) : config_(config), limits_(config.partition_limits()) {}
    result<partition_plan> next(const ggml_cgraph * graph, int begin) const;
    static size_t workspace(const ggml_tensor * tensor);
private:
    const runtime_config & config_;
    graph_partition_limits limits_;
};

}
