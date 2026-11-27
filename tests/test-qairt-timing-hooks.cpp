#include "ggml-backend.h"
#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto reg = ggml_backend_reg_by_name("QAIRT");
    if (!reg || ggml_backend_reg_dev_count(reg) != 1) { return 2; }
    const bool enabled = argc > 1 && std::strcmp(argv[1], "--enabled") == 0;
    const bool begin = ggml_backend_reg_get_proc_address(reg, "ggml_backend_inference_timing_begin") != nullptr;
    const bool end = ggml_backend_reg_get_proc_address(reg, "ggml_backend_inference_timing_end") != nullptr;
    if (begin != enabled || end != enabled) {
        std::fprintf(stderr, "timing hooks: enabled=%d begin=%d end=%d\n", enabled, begin, end);
        return 1;
    }
    return 0;
}
