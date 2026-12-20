#include "../src/llama-quant-yaqa.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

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
    return 0;
}
