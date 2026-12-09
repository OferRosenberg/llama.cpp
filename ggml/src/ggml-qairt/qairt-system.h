#pragma once

#include "qairt-graph.h"
#include <System/QnnSystemInterface.h>

namespace ggml::qairt {

struct owned_binary_metadata {
    uint32_t backend_id = 0;
    Qnn_Version_t core_version {}, backend_version {};
    std::string build_id;
    std::vector<restored_graph> graphs;
};

class system_runtime_owner final {
public:
    static result<std::shared_ptr<system_runtime_owner>> create(const std::filesystem::path & directory);
    static result<owned_binary_metadata> copy_metadata(const QnnSystemContext_BinaryInfo_t & metadata);
    result<owned_binary_metadata> inspect(buffer_view_const binary);
    result<owned_binary_metadata> inspect(std::shared_ptr<const std::vector<uint8_t>> binary);
private:
    std::shared_ptr<dll_module> module_;
    QNN_SYSTEM_INTERFACE_VER_TYPE api_ = QNN_SYSTEM_INTERFACE_VER_TYPE_INIT;
    std::mutex mutex_;
};

}
