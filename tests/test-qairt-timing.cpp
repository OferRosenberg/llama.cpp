#include "qairt-timing.h"

#include <cstdio>

using namespace ggml::qairt;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

static void conserved(const inference_timing_summary & t) {
    CHECK(t.complete);
    CHECK(t.total_us == t.qnn_us + t.preface_us + t.between_us + t.post_us);
}
static void graph(inference_timeline & t, int64_t begin, int64_t end) {
    t.mark(timing_point_kind::graph_begin, begin);
    t.mark(timing_point_kind::graph_end, end);
}

int main() {
    inference_timeline t;
    t.begin(100);
    graph(t, 120, 170);
    graph(t, 185, 205);
    CHECK(t.point_count() == 5);
    CHECK(!t.summarize().complete); // No completed interval before decoder exit.
    CHECK(t.points()[1].timestamp_us == 120 && t.points()[1].graph == 1);
    CHECK(t.points()[4].timestamp_us == 205 && t.points()[4].graph == 2);
    t.finish(230);
    auto s = t.summarize();
    CHECK(t.point_count() == 6 && t.points()[5].kind == timing_point_kind::decode_end);
    CHECK(s.total_us == 130 && s.qnn_us == 70 && s.graphs == 2);
    CHECK(s.preface_us == 20 && s.between_us == 15 && s.post_us == 25);
    conserved(s);

    t.begin(100);
    t.mark(timing_point_kind::finalize_begin, 110);
    t.mark(timing_point_kind::finalize_end, 130);
    graph(t, 140, 160);
    t.finish(180);
    s = t.summarize();
    CHECK(s.finalizations == 1 && s.finalize_us == 20);
    CHECK(s.preface_us == 40 && s.between_us == 0 && s.post_us == 20);
    conserved(s);

    t.begin(500);
    t.finish(550);
    s = t.summarize();
    CHECK(t.point_count() == 2 && t.dropped_points() == 0);
    CHECK(s.graphs == 0 && s.qnn_us == 0 && s.preface_us == 50);
    CHECK(s.finalizations == 0 && s.finalize_us == 0);
    conserved(s);

    t.begin(10);
    graph(t, 10, 10);
    graph(t, 10, 10);
    t.finish(10);
    s = t.summarize();
    CHECK(s.graphs == 2 && s.total_us == 0);
    conserved(s);

    t.begin(100);
    graph(t, 120, 119);
    t.finish(130);
    CHECK(!t.summarize().complete);

    t.begin(100);
    t.mark(timing_point_kind::graph_begin, 120);
    t.finish(130);
    CHECK(!t.summarize().complete);

    t.begin(0);
    for (size_t i = 0; i < inference_timeline::max_points; ++i) { graph(t, int64_t(i), int64_t(i)); }
    t.finish(int64_t(inference_timeline::max_points));
    CHECK(t.point_count() == inference_timeline::max_points);
    CHECK(t.dropped_points() > 0);
    CHECK(!t.summarize().complete);

    t.begin(100);
    graph(t, 110, 120);
    t.finish(130);
    CHECK(t.dropped_points() == 0 && t.point_count() == 4);
    conserved(t.summarize());
    return failures ? 1 : 0;
}
