// Compare the selector-only path to the same graph with logits requested for every token.
#include "llama.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

constexpr int width = 64;
constexpr int topk = 4;
constexpr int vocab_size = 128;

static std::vector<float> decode(llama_context * ctx, int seqs, int length, int mode) {
    llama_memory_clear(llama_get_memory(ctx), true);
    auto * batch = llama_batch_ext_init(ctx);
    for (int s = 0; s < seqs; ++s) {
        for (llama_pos pos = 0; pos < length; ++pos) {
            const int i = llama_batch_ext_add_token(batch, s, pos ? 73 : 17 + 3*s);
            assert(i >= 0);
            assert(llama_batch_ext_set_pos(batch, i, &pos));
            assert(llama_batch_ext_set_output_logits(batch, i, mode == 1 || (mode == 2 && pos == 0)));
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    assert(rc == 0);
    const auto * lattice = llama_get_embeddings_nextn(ctx);
    assert(lattice);
    std::vector<float> result(lattice, lattice + seqs*length*width);
    for (int s = 0; s < seqs; ++s) {
        for (int p = 0; p < length; ++p) {
            for (int j = 0; j < width; ++j) {
                float val = result[(s*length + p)*width + j];
                assert(std::isfinite(val));
                if (!p || j >= topk*(topk + 1)) {
                    assert(val == 0);
                } else if (j < topk) {
                    assert(val >= 0 && val < vocab_size && std::floor(val) == val);
                }
            }
        }
        if (mode > 0) {
            auto * logits = llama_get_logits_ith(ctx, s*length);
            assert(logits && std::isfinite(*std::max_element(logits, logits + vocab_size)));
        }
    }
    llama_batch_ext_free(batch);
    return result;
}

int main(int argc, char ** argv) {
    assert(argc >= 2);
    llama_backend_init();
    int cases = 0;
    for (int m = 1; m < argc; ++m) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        auto * model = llama_model_load_from_file(argv[m], mp);
        if (!model) return 1;
        for (int seqs : {1, 2, 4}) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 512;
            cp.n_batch = cp.n_ubatch = 64;
            cp.n_seq_max = seqs;
            cp.n_threads = cp.n_threads_batch = 1;
            cp.kv_unified = false;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            auto * ctx = llama_init_from_model(model, cp);
            if (!ctx) return 2;
            llama_set_embeddings_nextn(ctx, true, false);
            for (int length : {1, 2, 3, 4, 5, 6, 7, 8}) {
                auto reference = decode(ctx, seqs, length, 1);
                for (int mode : {0, 2, 0}) {
                    auto got = decode(ctx, seqs, length, mode);
                    float max_err = 0.0f;
                    for (int i = 0; i < (int)got.size(); ++i) {
                        if (i%width < topk && reference[i] != got[i]) {
                            std::fprintf(stderr, "ID mismatch at %d: %.0f vs %.0f\n", i, reference[i], got[i]);
                            return 3;
                        }
                        max_err = std::max(max_err, std::abs(got[i] - reference[i]));
                    }
                    std::printf("model=%s sequences=%d block=%d mode=%d max_error=%.9g\n", argv[m], seqs, length, mode, max_err);
                    std::fflush(stdout);
                    if (max_err > 1e-5f) return 4;
                    ++cases;
                }
            }
            llama_free(ctx);
        }
        llama_model_free(model);
    }
    llama_backend_free();
    std::printf("PASS %d comparisons\n", cases);
}
