#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;
static void check(bool condition, const char * message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); ++failures; }
}

int main() {
    ggml_init_params params = {4 * 1024 * 1024, nullptr, false};
    auto * ctx = ggml_init(params);
    if (!ctx) { return 1; }
    auto * destination = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    auto * source = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 2);
    float initial[32];
    for (int i = 0; i < 32; ++i) { initial[i] = float(i); }
    std::memcpy(destination->data, initial, sizeof(initial));
    for (int i = 0; i < 16; ++i) { static_cast<float *>(source->data)[i] = 100.0f + float(i); }
    static_cast<int64_t *>(indices->data)[0] = 1;
    static_cast<int64_t *>(indices->data)[1] = 3;
    auto * scatter = ggml_set_rows(ctx, destination, source, indices);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, scatter);

    auto active = ggml_graph_plan(graph, 8, nullptr);
    check(active.n_threads == 8, "active SET_ROWS retains the requested worker count");
    scatter->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    auto inactive = ggml_graph_plan(graph, 8, nullptr);
    check(inactive.n_threads == 1, "inactive SET_ROWS must not require an eight-worker barrier");
    check(inactive.work_size == 0, "inactive SET_ROWS needs no workspace");
    check(ggml_graph_compute(graph, &inactive) == GGML_STATUS_SUCCESS, "inactive graph execution succeeds");
    check(std::memcmp(destination->data, initial, sizeof(initial)) == 0, "inactive scatter leaves destination unchanged");
    scatter->flags |= GGML_TENSOR_FLAG_COMPUTE;
    check(ggml_graph_compute(graph, &active) == GGML_STATUS_SUCCESS, "active scatter execution succeeds");
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 8; ++col) {
            const float expected = row == 1 ? 100.0f + col : row == 3 ? 108.0f + col : initial[row * 8 + col];
            check(static_cast<float *>(destination->data)[row * 8 + col] == expected, "active scatter writes only selected rows");
        }
    }

    auto * floats = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
    auto * quantized = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 8);
    auto * copy = ggml_cpy(ctx, floats, quantized);
    auto * copy_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(copy_graph, copy);
    check(ggml_graph_plan(copy_graph, 8, nullptr).work_size > 0, "active quantized copy requires conversion workspace");
    copy->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    auto unused = ggml_graph_plan(copy_graph, 8, nullptr);
    check(unused.work_size == 0, "inactive quantized copy must not allocate conversion workspace");
    check(unused.n_threads == 1, "inactive quantized copy requires only one task");
    ggml_build_forward_expand(copy_graph, scatter);
    check(ggml_graph_plan(copy_graph, 8, nullptr).n_threads == 8, "mixed graph retains workers for active scatter");

    ggml_free(ctx);
    if (!failures) { std::puts("CPU planner active/inactive regressions passed"); }
    return failures ? 1 : 0;
}
