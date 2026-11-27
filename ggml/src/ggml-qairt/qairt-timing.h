#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ggml::qairt {

enum class timing_point_kind {
    decode_begin, decode_end, graph_begin, graph_end, finalize_begin, finalize_end
};

struct timing_point {
    timing_point_kind kind;
    uint32_t graph;
    int64_t timestamp_us;
};

struct inference_timing_summary {
    bool complete = true;
    int64_t total_us = 0;
    int64_t qnn_us = 0;
    int64_t preface_us = 0;
    int64_t between_us = 0;
    int64_t post_us = 0;
    int64_t finalize_us = 0;
    uint32_t graphs = 0;
    uint32_t finalizations = 0;
};

class inference_timeline {
public:
    static constexpr size_t max_points = 4096;

    void begin(int64_t now) noexcept;
    void mark(timing_point_kind kind, int64_t now) noexcept;
    void finish(int64_t now) noexcept;
    inference_timing_summary summarize() const noexcept;

    const timing_point * points() const noexcept { return points_.data(); }
    size_t point_count() const noexcept { return count_; }
    size_t dropped_points() const noexcept { return dropped_; }
    int64_t start_us() const noexcept { return start_us_; }
    int64_t end_us() const noexcept { return end_us_; }
private:
    std::array<timing_point, max_points> points_ {};
    size_t count_ = 0;
    size_t dropped_ = 0;
    uint32_t graph_index_ = 0;
    uint32_t finalize_index_ = 0;
    int64_t start_us_ = 0;
    int64_t end_us_ = 0;
};

// Registry hooks: begin(uint32_t batch_tokens), end().
void inference_timing_begin(uint32_t tokens) noexcept;
void inference_timing_end() noexcept;

class qnn_timing_scope {
public:
    explicit qnn_timing_scope(bool finalize = false) noexcept;
    ~qnn_timing_scope();
    qnn_timing_scope(const qnn_timing_scope &) = delete;
    qnn_timing_scope & operator=(const qnn_timing_scope &) = delete;
private:
    bool active_;
    bool finalize_;
};

}
