#include "../src/llama-quant-yaqa.h"
#include "../src/llama-ext.h"
#include "gguf.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void write_tiny_gguf(const char * path, int64_t n_embd, int64_t n_vocab) {
    struct ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(p);
    struct gguf_context * gguf = gguf_init_empty();

    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_u32(gguf, "llama.context_length", 16);
    gguf_set_val_u32(gguf, "llama.embedding_length", (uint32_t) n_embd);
    gguf_set_val_u32(gguf, "llama.block_count", 1);
    gguf_set_val_u32(gguf, "llama.feed_forward_length", (uint32_t) (n_embd * 2));
    gguf_set_val_u32(gguf, "llama.attention.head_count", 2);
    gguf_set_val_u32(gguf, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
    std::vector<std::string> tokens(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    for (int64_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tokens[i].c_str();
    }
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(), (size_t) n_vocab);

    auto add_f32_2d = [&](const char * name, int64_t ne0, int64_t ne1, float phase) {
        struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ne0 * ne1; ++i) {
            data[i] = 0.25f * std::sin(0.11f * (float) i + phase) + 0.05f * std::cos(0.37f * (float) i);
        }
        gguf_add_tensor(gguf, t);
    };
    auto add_f32_1d = [&](const char * name, int64_t ne0) {
        struct ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ne0; ++i) { data[i] = 1.0f; }
        gguf_add_tensor(gguf, t);
    };

    add_f32_2d("token_embd.weight", n_embd, n_vocab, 0.1f);
    add_f32_1d("blk.0.attn_norm.weight", n_embd);
    add_f32_2d("blk.0.attn_q.weight", n_embd, n_embd, 0.2f);
    add_f32_2d("blk.0.attn_k.weight", n_embd, n_embd, 0.3f);
    add_f32_2d("blk.0.attn_v.weight", n_embd, n_embd, 0.4f);
    add_f32_2d("blk.0.attn_output.weight", n_embd, n_embd, 0.5f);
    add_f32_1d("blk.0.ffn_norm.weight", n_embd);
    add_f32_2d("blk.0.ffn_gate.weight", n_embd, n_embd * 2, 0.6f);
    add_f32_2d("blk.0.ffn_up.weight", n_embd, n_embd * 2, 0.7f);
    add_f32_2d("blk.0.ffn_down.weight", n_embd * 2, n_embd, 0.8f);
    add_f32_1d("output_norm.weight", n_embd);
    add_f32_2d("output.weight", n_embd, n_vocab, 0.9f);

    gguf_write_to_file(gguf, path, false);
    gguf_free(gguf);
    ggml_free(ctx);
}

static std::vector<uint8_t> read_file_bytes(const char * path) {
    FILE * f = std::fopen(path, "rb");
    assert(f != nullptr);
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t) sz);
    const size_t n = std::fread(buf.data(), 1, (size_t) sz, f);
    if (n != (size_t) sz) {
        std::fclose(f);
        std::abort();
    }
    std::fclose(f);
    return buf;
}

int main() {
    const int64_t nrows = 8;
    const int64_t n_per_row = 64;
    const int64_t r = 2;
    const ggml_type type = GGML_TYPE_Q4_0;

    std::vector<float> w(nrows * n_per_row);
    for (int64_t i = 0; i < nrows * n_per_row; ++i) {
        w[i] = 0.5f * std::sin(0.13f * (float) i) + 0.1f * std::cos(0.71f * (float) i);
    }

    std::vector<float> h(n_per_row);
    std::vector<float> mu(n_per_row);
    for (int64_t j = 0; j < n_per_row; ++j) {
        mu[j] = 0.1f * std::sin(0.2f * (float) j);
        h[j] = 1.0f + 0.5f * std::abs(std::cos(0.1f * (float) j));
    }

    std::vector<float> d(nrows, 0.5f);
    std::vector<float> u(nrows * r);
    for (int64_t i = 0; i < nrows; ++i) {
        u[i + 0 * nrows] = (i % 2 == 0) ? 0.8f : -0.8f;
        u[i + 1 * nrows] = 0.4f * std::sin(0.5f * (float) i);
    }

    llama_yaqa_sketch_view sketch;
    sketch.d = d.data();
    sketch.u = u.data();
    sketch.m = nrows;
    sketch.r = r;

    const size_t total_bytes = ggml_row_size(type, n_per_row) * nrows;
    std::vector<uint8_t> buf_base(total_bytes);
    std::vector<uint8_t> buf_s0(total_bytes);
    std::vector<uint8_t> buf_s1(total_bytes);

    ggml_quantize_chunk(type, w.data(), buf_base.data(), 0, nrows, n_per_row, h.data());

    // strength == 0 must produce bit-exact baseline bytes
    llama_yaqa_quant_stats st0;
    llama_yaqa_quantize_matrix(type, w.data(), buf_s0.data(), nrows, n_per_row, h.data(), mu.data(), sketch, 0.0f, &st0);
    assert(std::memcmp(buf_base.data(), buf_s0.data(), total_bytes) == 0);

    // strength == 1.0 must produce non-increasing finite surrogate loss
    llama_yaqa_quant_stats st1;
    llama_yaqa_quantize_matrix(type, w.data(), buf_s1.data(), nrows, n_per_row, h.data(), mu.data(), sketch, 1.0f, &st1);
    assert(std::isfinite(st1.loss_before));
    assert(std::isfinite(st1.loss_after));
    assert(st1.loss_after <= st1.loss_before + 1e-9);

    printf("test-quantize-yaqa: OK (loss %.6f -> %.6f, improved %lld/%lld rows)\n",
           st1.loss_before, st1.loss_after, (long long) st1.rows_improved, (long long) st1.rows_total);

    // End-to-end test: llama_model_quantize_yaqa on a tiny synthetic GGUF model
    {
        const int64_t m_embd = 64;
        const int64_t n_voc  = 32;
        const char * f_inp  = "test-yaqa-tiny-in.gguf";
        const char * f_base = "test-yaqa-tiny-base.gguf";
        const char * f_s0   = "test-yaqa-tiny-s0.gguf";
        const char * f_s1   = "test-yaqa-tiny-s1.gguf";

        write_tiny_gguf(f_inp, m_embd, n_voc);

        llama_model_quantize_params qparams = llama_model_quantize_default_params();
        qparams.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
        qparams.pure  = true;

        std::vector<float> sd((size_t) m_embd, 0.5f);
        std::vector<float> su((size_t) m_embd * 2, 0.0f);
        std::vector<int64_t> sn(1, 16);
        for (int64_t i = 0; i < m_embd; ++i) {
            su[(size_t) i] = (i % 2 == 0) ? 0.8f : -0.8f;
            su[(size_t) (i + m_embd)] = 0.3f * std::sin(0.25f * (float) i);
        }
        llama_model_yaqa_sketch_data sketches[2] = {
            { "blk.0.attn_q.weight", sd.data(), su.data(), sn.data(), m_embd, 2, 1 },
            {}
        };

        if (llama_model_quantize(f_inp, f_base, &qparams) != 0) { return 1; }

        llama_model_yaqa_params yp0 = { sketches, 0.0f };
        if (llama_model_quantize_yaqa(f_inp, f_s0, &qparams, &yp0) != 0) { return 1; }

        // strength=0 must be bit-exact with baseline llama_model_quantize
        const auto bytes_base = read_file_bytes(f_base);
        const auto bytes_s0   = read_file_bytes(f_s0);
        if (bytes_base != bytes_s0) {
            fprintf(stderr, "test-quantize-yaqa: strength=0 output differs from baseline\n");
            return 1;
        }

        llama_model_yaqa_params yp1 = { sketches, 1.0f };
        if (llama_model_quantize_yaqa(f_inp, f_s1, &qparams, &yp1) != 0) { return 1; }

        // Output GGUF must be valid and reloadable
        struct ggml_context * gctx = nullptr;
        struct gguf_init_params gp = { false, &gctx };
        struct gguf_context * ctx_chk = gguf_init_from_file(f_s1, gp);
        if (!ctx_chk || gguf_find_tensor(ctx_chk, "blk.0.attn_q.weight") == -1) {
            fprintf(stderr, "test-quantize-yaqa: strength=1 output GGUF invalid\n");
            if (ctx_chk) { gguf_free(ctx_chk); }
            if (gctx) { ggml_free(gctx); }
            return 1;
        }
        gguf_free(ctx_chk);
        ggml_free(gctx);

        std::remove(f_inp);
        std::remove(f_base);
        std::remove(f_s0);
        std::remove(f_s1);
        printf("test-quantize-yaqa (e2e GGUF): OK\n");
    }
    return 0;
}
