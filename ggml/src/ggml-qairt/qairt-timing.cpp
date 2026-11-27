#include "qairt-timing.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <utility>

namespace ggml::qairt {

void inference_timeline::begin(int64_t now) noexcept {
    count_ = dropped_ = 0;
    graph_index_ = finalize_index_ = 0;
    start_us_ = end_us_ = now;
    mark(timing_point_kind::decode_begin, now);
}
void inference_timeline::mark(timing_point_kind kind, int64_t now) noexcept {
    uint32_t graph = 0;
    switch (kind) {
        case timing_point_kind::graph_begin: graph = ++graph_index_; break;
        case timing_point_kind::graph_end: graph = graph_index_; break;
        case timing_point_kind::finalize_begin: graph = ++finalize_index_; break;
        case timing_point_kind::finalize_end: graph = finalize_index_; break;
        default: break;
    }
    if (count_ == max_points) { ++dropped_; return; }
    points_[count_++] = {kind, graph, now};
}
void inference_timeline::finish(int64_t now) noexcept {
    end_us_ = now;
    mark(timing_point_kind::decode_end, now);
}

inference_timing_summary inference_timeline::summarize() const noexcept {
    inference_timing_summary result;
    result.total_us = end_us_ - start_us_;
    auto invalid = [&] {
        inference_timing_summary incomplete;
        incomplete.complete = false;
        incomplete.total_us = result.total_us;
        return incomplete;
    };
    if (dropped_ || count_ < 2 || end_us_ < start_us_ ||
        points_[0].kind != timing_point_kind::decode_begin || points_[0].timestamp_us != start_us_ ||
        points_[count_ - 1].kind != timing_point_kind::decode_end || points_[count_ - 1].timestamp_us != end_us_) {
        return invalid();
    }
    bool executing = false, finalizing = false;
    int64_t graph_begin = 0, finalize_begin = 0, last_graph_end = start_us_;
    int64_t previous = start_us_;
    for (size_t i = 1; i + 1 < count_; ++i) {
        const auto & point = points_[i];
        const int64_t now = point.timestamp_us;
        if (now < previous || now > end_us_) { return invalid(); }
        previous = now;
        switch (point.kind) {
            case timing_point_kind::graph_begin:
                if (executing || finalizing || point.graph != result.graphs + 1) { return invalid(); }
                executing = true;
                graph_begin = now;
                if (result.graphs == 0) { result.preface_us = now - start_us_; }
                else { result.between_us += now - last_graph_end; }
                break;
            case timing_point_kind::graph_end:
                if (!executing || point.graph != result.graphs + 1) { return invalid(); }
                executing = false;
                result.qnn_us += now - graph_begin;
                last_graph_end = now;
                ++result.graphs;
                break;
            case timing_point_kind::finalize_begin:
                if (executing || finalizing || point.graph != result.finalizations + 1) { return invalid(); }
                finalizing = true;
                finalize_begin = now;
                break;
            case timing_point_kind::finalize_end:
                if (!finalizing || point.graph != result.finalizations + 1) { return invalid(); }
                finalizing = false;
                result.finalize_us += now - finalize_begin;
                ++result.finalizations;
                break;
            default: return invalid();
        }
    }
    if (executing || finalizing) { return invalid(); }
    if (result.graphs == 0) { result.preface_us = result.total_us; }
    else { result.post_us = end_us_ - last_graph_end; }
    return result;
}

namespace {
thread_local inference_timeline timeline;
thread_local uint32_t depth = 0;
thread_local uint32_t batch_tokens = 0;
int64_t now_us() noexcept {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
const char * point_name(timing_point_kind kind) noexcept {
    switch (kind) {
        case timing_point_kind::decode_begin: return "decode_begin";
        case timing_point_kind::decode_end: return "decode_end";
        case timing_point_kind::graph_begin: return "graph_begin";
        case timing_point_kind::graph_end: return "graph_end";
        case timing_point_kind::finalize_begin: return "finalize_begin";
        case timing_point_kind::finalize_end: return "finalize_end";
    }
    return "unknown";
}
}

void inference_timing_begin(uint32_t tokens) noexcept {
    if (depth++ == 0) {
        batch_tokens = tokens;
        timeline.begin(now_us());
    }
}
void inference_timing_end() noexcept {
    if (depth == 0 || --depth != 0) { return; }
    timeline.finish(now_us());
    // Derive totals and serialize only after recording decoder exit.
    const auto summary = timeline.summarize();
    try {
        std::string record;
        record.reserve(512 + timeline.point_count() * 96);
        record = "QAIRT_TIMING {\"schema_version\":2,\"clock\":\"steady_microseconds\",\"complete\":";
        record += summary.complete ? "true" : "false";
        auto number = [&](const char * name, int64_t value) {
            record += ",\"";
            record += name;
            record += "\":";
            record += std::to_string(value);
        };
        number("tokens", batch_tokens);
        number("start_us", timeline.start_us());
        number("end_us", timeline.end_us());
        number("dropped_points", static_cast<int64_t>(timeline.dropped_points()));
        for (const auto & item : {
            std::make_pair("total_us", summary.total_us), std::make_pair("qnn_us", summary.qnn_us),
            std::make_pair("preface_us", summary.preface_us), std::make_pair("between_us", summary.between_us),
            std::make_pair("post_us", summary.post_us), std::make_pair("finalize_us", summary.finalize_us) }) {
            number(item.first, item.second);
        }
        number("graphs", summary.graphs);
        number("finalizations", summary.finalizations);
        record += ",\"points\":[";
        for (size_t i = 0; i < timeline.point_count(); ++i) {
            const auto & point = timeline.points()[i];
            if (i) { record += ","; }
            record += "{\"kind\":\"";
            record += point_name(point.kind);
            record += "\",\"timestamp_us\":";
            record += std::to_string(point.timestamp_us);
            record += ",\"graph\":";
            record += std::to_string(point.graph);
            record += "}";
        }
        record += "]}\n";
        // One stream write prevents records from different caller threads interleaving.
        std::fputs(record.c_str(), stderr);
    } catch (...) {
        std::fputs("QAIRT_TIMING {\"schema_version\":2,\"complete\":false,\"error\":\"trace_serialization_failed\"}\n", stderr);
    }
}
qnn_timing_scope::qnn_timing_scope(bool finalize) noexcept :
    active_(depth != 0), finalize_(finalize) {
    if (active_) { timeline.mark(finalize_ ? timing_point_kind::finalize_begin : timing_point_kind::graph_begin, now_us()); }
}
qnn_timing_scope::~qnn_timing_scope() {
    if (active_) { timeline.mark(finalize_ ? timing_point_kind::finalize_end : timing_point_kind::graph_end, now_us()); }
}

}
