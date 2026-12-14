// Isolate DFlash2 decode, including the selector and reading the output lattice.
// Use fixed noise blocks and changing anchors without any target prefill.
#include "llama.h"
#include "ggml-backend.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 7) {
        std::fprintf(stderr,"usage: %s <runtime> <draft.gguf> <lattices.bin> <gpu 0|1> <repetitions> <sequences>\n", argv[0]);
        return 2;
    }
    const bool gpu = std::atoi(argv[4]) != 0;
    const int count = std::atoi(argv[5]);
    const int nseq = std::atoi(argv[6]);
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    auto * model = llama_model_load_from_file(argv[2], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_seq_max = nseq;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.kv_unified = false;
    cp.flash_attn_type = gpu ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    llama_set_embeddings_nextn(ctx, true, false);
    llama_set_causal_attn(ctx, true);
    auto * batch = llama_batch_ext_init(ctx);
    auto * output = std::fopen(argv[3], "wb");
    if (!output) return 5;
    const int d = llama_model_n_embd(model);
    for (int length : {2,3,4,5,6,8}) {
        for (int i = -(gpu ? 12 : 2); i < count; ++i) {
            llama_memory_clear(llama_get_memory(ctx), false);
            llama_batch_ext_clear(batch);
            for (int s = 0; s < nseq; ++s) {
                for (llama_pos position = 0; position < length; ++position) {
                    const int token = position == 0 ? (20000 + 17*s + i*239) % 240000 : 248077;
                    int ix = llama_batch_ext_add_token(batch, s, token);
                    assert(ix >= 0);
                    assert(llama_batch_ext_set_pos(batch, ix, &position));
                    assert(llama_batch_ext_set_output_logits(batch, ix, false));
                }
            }
            const auto start = std::chrono::steady_clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 6;
            const auto * lattice = llama_get_embeddings_nextn(ctx);
            if (!lattice) return 7;
            const auto end = std::chrono::steady_clock::now();
            if (i < 0) continue;
            const double us = std::chrono::duration<double, std::micro>(end - start).count();
            std::printf("%d %d %d %.3f\n", nseq, length, i, us);
            if (i < 16) {
                const size_t n = d * length * nseq;
                if (std::fwrite(lattice, sizeof(float), n, output) != n) return 8;
            }
        }
        std::fflush(stdout);
    }
    std::fclose(output);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
