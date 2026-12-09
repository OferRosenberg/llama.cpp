#pragma once

#include "qairt-status.h"

#include <filesystem>
#include <limits>
#include <memory>
#include <string_view>

namespace ggml::qairt {

enum class cache_mode { off, readonly, readwrite };

struct graph_partition_limits {
    size_t nodes;
    size_t tensors;
    size_t inputs;
    size_t outputs;
    size_t staging_bytes;
};

struct runtime_config {
    target_kind target = target_kind::htp;
    std::filesystem::path library_directory;
    bool enable_w4fp16 = true;
    bool residual_sum = true;
    bool shared_context = true;
    bool validate_numerics = false;
    bool enable_profile = false;
    bool lm_head_fp16 = true;
    bool verbose_diagnostics = false;
    bool single_graph = true;
    uint32_t graph_size_factor = 16;
    cache_mode persistent_cache = cache_mode::readwrite;
    std::filesystem::path cache_directory;
    uint64_t cache_disk_budget = uint64_t(8192) * 1024 * 1024;
    graph_partition_limits partition_limits() const noexcept {
        // Single mode has no partition heuristics; QNN counts and host address space still bound it.
        constexpr size_t count_limit = UINT32_MAX - 1;
        constexpr size_t byte_limit = std::numeric_limits<size_t>::max();
        if (single_graph) { return {count_limit, count_limit, count_limit, count_limit, byte_limit}; }
        const auto scale = [this](size_t base, size_t limit) {
            return graph_size_factor > limit / base ? limit : base * graph_size_factor;
        };
        return {scale(128, count_limit), scale(1024, count_limit), scale(256, count_limit),
                scale(128, count_limit), scale(size_t(256) * 1024 * 1024, byte_limit)};
    }
    bool fixed_profile_supported() const noexcept {
        return target == target_kind::htp && shared_context &&
            single_graph && residual_sum && enable_w4fp16 && lm_head_fp16;
    }
    bool cache_supported() const noexcept {
        return persistent_cache != cache_mode::off && fixed_profile_supported();
    }
};

struct target_descriptor {
    target_kind kind;
    std::string display_name;
    std::string provider_filename;
    bool adapter_enabled;
    uint32_t policy_version = 1;
};

struct matmul_spec {
    uint32_t m = 2;
    uint32_t k = 4;
    uint32_t n = 3;
    bool transpose_input0 = false;
    bool transpose_input1 = true;
    Qnn_DataType_t dtype = QNN_DATATYPE_FLOAT_16;
};

struct platform_snapshot {
    std::optional<uint32_t> device_id;
    std::optional<uint32_t> core_id;
    std::optional<uint32_t> soc_model;
    std::optional<uint32_t> htp_architecture;
};

class target_config_storage {
public:
    virtual ~target_config_storage() = default;
    virtual const QnnBackend_Config_t ** backend() noexcept { return nullptr; }
    virtual const QnnDevice_Config_t ** device() noexcept { return nullptr; }
    virtual const QnnContext_Config_t ** context() noexcept { return nullptr; }
    virtual const QnnGraph_Config_t ** graph() noexcept = 0;
};

class config_parser final {
public:
    static result<runtime_config> from_environment();
    static result<target_kind> parse_target(std::string_view value);
    static status validate(const runtime_config & config);
};

class process_config final {
public:
    static result<std::shared_ptr<const runtime_config>> capture_once();
};

class target_policy {
public:
    virtual ~target_policy() = default;
    virtual const target_descriptor & descriptor() const noexcept = 0;
    virtual status admit_matmul(const matmul_spec & spec) const = 0;
    virtual result<std::unique_ptr<target_config_storage>> build_configs() const = 0;
    virtual result<platform_snapshot> read_platform(const QnnDevice_PlatformInfo_t & info) const = 0;
};

class htp_target_policy final : public target_policy {
public:
    const target_descriptor & descriptor() const noexcept override;
    status admit_matmul(const matmul_spec & spec) const override;
    result<std::unique_ptr<target_config_storage>> build_configs() const override;
    result<platform_snapshot> read_platform(const QnnDevice_PlatformInfo_t & info) const override;
private:
    target_descriptor descriptor_ { target_kind::htp, "QNN HTP", "QnnHtp.dll", true };
};

class target_catalog final {
public:
    static target_descriptor describe(target_kind target);
    static result<std::unique_ptr<target_policy>> create_policy(target_kind target);
};

}
