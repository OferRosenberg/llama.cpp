#pragma once

#include "qairt-tensor.h"
#include <array>
#include <filesystem>

namespace ggml::qairt {

using cache_digest = std::array<uint8_t, 32>;
class sha256 final {
public:
    sha256();
    ~sha256();
    sha256(const sha256 &) = delete;
    sha256 & operator=(const sha256 &) = delete;
    void update(buffer_view_const bytes);
    cache_digest finish();
private:
    struct state;
    std::unique_ptr<state> state_;
};
std::string digest_name(const cache_digest & digest);
cache_digest digest_bytes(buffer_view_const bytes);

// Explicit little-endian fields; never persist native structs or pointers.
class cache_writer final {
public:
    void integer(uint64_t value);
    void bytes(buffer_view_const value);
    void string(const std::string & value);
    std::vector<uint8_t> data;
};
class cache_reader final {
public:
    explicit cache_reader(buffer_view_const bytes);
    uint64_t integer();
    size_t count(size_t limit, size_t minimum_item_bytes = 0);
    std::vector<uint8_t> bytes(size_t limit);
    std::string string(size_t limit);
    void end() const;
private:
    const uint8_t * data_;
    size_t size_, cursor_ = 0;
};
struct cache_artifact {
    std::shared_ptr<const std::vector<uint8_t>> binary;
    std::vector<uint8_t> recipes;
};
class cache_store final {
public:
    cache_store(std::filesystem::path root, uint64_t budget) : root_(std::move(root)), budget_(budget) {}
    result<cache_artifact> load(const cache_digest & family) const;
    status publish(const cache_digest & family, buffer_view_const binary, buffer_view_const recipes) const;
private:
    std::filesystem::path root_;
    uint64_t budget_;
};

}
