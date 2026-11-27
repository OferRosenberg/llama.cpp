#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr uint64_t replay_magic = 0x5141495254525031ULL;
constexpr uint32_t frames = 21;
constexpr double nmse_limit = 1e-5;

void logger(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) { std::fputs(text, stderr); }
}
template<typename T> void write(std::ostream & stream, const T & value) {
    stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
    if (!stream) { throw std::runtime_error("Replay write failed"); }
}
template<typename T> T read(std::istream & stream) {
    T value {};
    stream.read(reinterpret_cast<char *>(&value), sizeof(value));
    if (!stream) { throw std::runtime_error("Replay read failed"); }
    return value;
}
int decode(llama_context * ctx, const std::vector<llama_token> & tokens, int position) {
    auto batch = llama_batch_init(int32_t(tokens.size()), 0, 1);
    batch.n_tokens = int32_t(tokens.size());
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[size_t(i)]; batch.pos[i] = position + i;
        batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = i == batch.n_tokens - 1;
    }
    const int status = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return status;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc != 4 || (std::strcmp(argv[2], "--record") && std::strcmp(argv[2], "--compare"))) {
            throw std::runtime_error("Usage: test-qairt-graph-size MODEL --record|--compare REPLAY");
        }
        const bool record = std::strcmp(argv[2], "--record") == 0;
        llama_log_set(logger, nullptr); ggml_log_set(logger, nullptr);
        ggml_backend_load_all();
        auto * device = ggml_backend_dev_by_name("QAIRT0");
        if (!device) { throw std::runtime_error("QAIRT unavailable"); }
        ggml_backend_dev_t devices[] = {device, nullptr};
        auto mp = llama_model_default_params(); mp.devices = devices; mp.n_gpu_layers = 29; mp.use_extra_bufts = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) { throw std::runtime_error("Model load failed"); }
        const auto * vocab = llama_model_get_vocab(model.get());
        const int vocabulary = llama_vocab_n_tokens(vocab);
        if (vocabulary <= 0 || vocabulary > 200000) { throw std::runtime_error("Unsupported replay vocabulary"); }
        const char * prompt = "<|im_start|>user\nExplain in two short sentences why the sky looks blue during the day.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int count = llama_tokenize(vocab, prompt, int32_t(std::strlen(prompt)), nullptr, 0, true, true);
        if (count >= 0 || count < -128) { throw std::runtime_error("Unsupported prompt"); }
        std::vector<llama_token> tokens(size_t(-count));
        count = llama_tokenize(vocab, prompt, int32_t(std::strlen(prompt)), tokens.data(), int32_t(tokens.size()), true, true);
        if (count <= 0) { throw std::runtime_error("Tokenization failed"); }
        tokens.resize(size_t(count));
        auto cp = llama_context_default_params();
        cp.n_ctx = 1024; cp.n_batch = cp.n_ubatch = 128; cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 8; cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.offload_kqv = cp.op_offload = true;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) { throw std::runtime_error("Context creation failed"); }
        std::ofstream output;
        std::ifstream input;
        const auto model_bytes = uint64_t(std::filesystem::file_size(argv[1]));
        if (record) {
            output.open(argv[3], std::ios::binary | std::ios::trunc);
            write(output, replay_magic); write(output, uint32_t(vocabulary)); write(output, frames);
            write(output, model_bytes); write(output, uint32_t(tokens.size()));
            for (auto token : tokens) { write(output, token); }
        } else {
            input.open(argv[3], std::ios::binary);
            if (read<uint64_t>(input) != replay_magic || read<uint32_t>(input) != uint32_t(vocabulary) ||
                read<uint32_t>(input) != frames || read<uint64_t>(input) != model_bytes ||
                read<uint32_t>(input) != tokens.size()) { throw std::runtime_error("Replay header mismatch"); }
            for (auto token : tokens) {
                if (read<llama_token>(input) != token) { throw std::runtime_error("Replay prompt mismatch"); }
            }
        }
        int position = 0, failures = 0, disagreements = 0;
        double worst_nmse = 0, worst_absolute = 0;
        std::vector<float> reference(size_t(vocabulary), 0.0f);
        for (uint32_t step = 0; step < frames; ++step) {
            if (decode(ctx.get(), tokens, position)) { throw std::runtime_error("Model decode failed"); }
            position += int(tokens.size());
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits) { throw std::runtime_error("Missing logits"); }
            const auto choice = llama_token(std::max_element(logits, logits + vocabulary) - logits);
            llama_token expected_choice = choice;
            if (record) {
                output.write(reinterpret_cast<const char *>(logits), size_t(vocabulary) * sizeof(float));
                write(output, choice);
                std::copy_n(logits, vocabulary, reference.data());
            } else {
                input.read(reinterpret_cast<char *>(reference.data()), reference.size() * sizeof(float));
                expected_choice = read<llama_token>(input);
                if (expected_choice < 0 || expected_choice >= vocabulary) { throw std::runtime_error("Invalid replay token"); }
            }
            double error2 = 0, reference2 = 0, maximum = 0;
            size_t nonfinite = 0;
            for (int i = 0; i < vocabulary; ++i) {
                if (!std::isfinite(logits[i]) || !std::isfinite(reference[size_t(i)])) { ++nonfinite; continue; }
                const double error = double(logits[i]) - reference[size_t(i)];
                error2 += error * error; reference2 += double(reference[size_t(i)]) * reference[size_t(i)];
                maximum = std::max(maximum, std::fabs(error));
            }
            const double nmse = error2 / std::max(reference2, 1e-30);
            worst_nmse = std::max(worst_nmse, nmse); worst_absolute = std::max(worst_absolute, maximum);
            const bool passed = nonfinite == 0 && nmse <= nmse_limit && choice == expected_choice;
            failures += !passed; disagreements += choice != expected_choice;
            std::printf("GRAPH_SIZE_FRAME step=%u nmse=%.9g max_abs=%.9g nonfinite=%zu greedy=%d/%d passed=%d\n",
                step, nmse, maximum, nonfinite, int(expected_choice), int(choice), int(passed));
            std::fflush(stdout);
            tokens = {expected_choice};
        }
        if (!record && input.peek() != std::char_traits<char>::eof()) { throw std::runtime_error("Trailing replay data"); }
        std::printf("GRAPH_SIZE_RESULT mode=%s frames=%u worst_nmse=%.9g max_abs=%.9g disagreements=%d failures=%d\n",
            record ? "record" : "compare", frames, worst_nmse, worst_absolute, disagreements, failures);
        return failures ? 1 : 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "GRAPH_SIZE_FAILURE %s\n", error.what()); return 1;
    }
}
