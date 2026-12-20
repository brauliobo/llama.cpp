#include "imatrix-loader.h"
#include "gguf.h"
#include "ggml.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void write_test_imatrix(const std::string & path, bool with_yaqa, bool corrupt_out_d) {
    struct gguf_context * ctx_gguf = gguf_init_empty();
    struct ggml_init_params params = { 4 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(params);

    const int64_t n = 4;
    const int64_t m = 8;
    const int64_t r = 2;
    const int64_t e = 1;

    auto * in_sum2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_name(in_sum2, "blk.0.ffn_down.weight.in_sum2");
    for (int64_t i = 0; i < n; ++i) {
        ((float *) in_sum2->data)[i] = 1.0f + (float) i;
    }
    gguf_add_tensor(ctx_gguf, in_sum2);

    auto * counts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_name(counts, "blk.0.ffn_down.weight.counts");
    for (int64_t i = 0; i < n; ++i) {
        ((float *) counts->data)[i] = 4.0f;
    }
    gguf_add_tensor(ctx_gguf, counts);

    if (with_yaqa) {
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_YAQA_VERSION, LLM_IMATRIX_YAQA_VERSION);
        gguf_set_val_str(ctx_gguf, LLM_KV_IMATRIX_YAQA_METHOD, LLM_IMATRIX_YAQA_METHOD);
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_YAQA_RANK, (uint32_t) r);
        gguf_set_val_f32(ctx_gguf, LLM_KV_IMATRIX_YAQA_EPSILON, 0.01f);
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_YAQA_CHUNK_COUNT, 2);
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_YAQA_CHUNK_SIZE, 32);

        auto * out_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, e);
        ggml_set_name(out_d, "blk.0.ffn_down.weight.out_d");
        for (int64_t i = 0; i < m * e; ++i) {
            ((float *) out_d->data)[i] = corrupt_out_d ? -1.0f : 0.25f;
        }
        gguf_add_tensor(ctx_gguf, out_d);

        auto * out_u = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, m, r, e);
        ggml_set_name(out_u, "blk.0.ffn_down.weight.out_u");
        for (int64_t i = 0; i < m * r * e; ++i) {
            ((float *) out_u->data)[i] = 0.05f * (float) i;
        }
        gguf_add_tensor(ctx_gguf, out_u);

        auto * out_n = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, e);
        ggml_set_name(out_n, "blk.0.ffn_down.weight.out_n");
        ((int64_t *) out_n->data)[0] = 64;
        gguf_add_tensor(ctx_gguf, out_n);
    }

    gguf_write_to_file(ctx_gguf, path.c_str(), false);
    gguf_free(ctx_gguf);
    ggml_free(ctx);
}

int main() {
    const std::string p_plain = "test-imatrix-plain.gguf";
    const std::string p_yaqa  = "test-imatrix-yaqa.gguf";
    const std::string p_bad   = "test-imatrix-yaqa-bad.gguf";

    write_test_imatrix(p_plain, false, false);
    common_imatrix im_plain;
    assert(common_imatrix_load(p_plain, im_plain));
    assert(im_plain.yaqa_version == 0);
    assert(im_plain.entries.count("blk.0.ffn_down.weight") == 1);
    assert(im_plain.entries["blk.0.ffn_down.weight"].yaqa.m == 0);

    write_test_imatrix(p_yaqa, true, false);
    common_imatrix im_yaqa;
    assert(common_imatrix_load(p_yaqa, im_yaqa));
    assert(im_yaqa.yaqa_version == LLM_IMATRIX_YAQA_VERSION);
    assert(im_yaqa.yaqa_method == LLM_IMATRIX_YAQA_METHOD);
    assert(im_yaqa.yaqa_rank == 2);
    const auto & y = im_yaqa.entries["blk.0.ffn_down.weight"].yaqa;
    assert(y.m == 8 && y.r == 2 && y.e == 1);
    assert(y.n[0] == 64);
    assert(std::abs(y.d[0] - 0.25f) < 1e-6f);

    write_test_imatrix(p_bad, true, true);
    common_imatrix im_bad;
    assert(!common_imatrix_load(p_bad, im_bad));

    std::remove(p_plain.c_str());
    std::remove(p_yaqa.c_str());
    std::remove(p_bad.c_str());
    printf("test-imatrix-yaqa: OK\n");
    return 0;
}
