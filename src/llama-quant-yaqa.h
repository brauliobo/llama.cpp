#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

struct llama_yaqa_sketch_view {
    const float * d = nullptr; // [m]
    const float * u = nullptr; // [m * r], column-major by rank k (u[i + k * m])
    int64_t m = 0;
    int64_t r = 0;
};

struct llama_yaqa_quant_stats {
    double loss_before = 0.0;
    double loss_after  = 0.0;
    int64_t rows_improved = 0;
    int64_t rows_total    = 0;
};

// Compute surrogate loss L(Q) = tr(B E A E^T) where:
//   E = Q - W (m x n row-major)
//   A = diag(max(h - mu^2, 0)) + mu mu^T
//   B = D + U U^T
double llama_yaqa_surrogate_loss(
        const float * w,
        const float * q,
        int64_t m,
        int64_t n,
        const float * imatrix_h,
        const float * imatrix_mu,
        const llama_yaqa_sketch_view & sketch);

// Adaptive rounding around ggml_quantize_chunk using Kronecker-factored objective.
// When strength <= 0.0f, produces bit-exact baseline ggml_quantize_chunk bytes.
size_t llama_yaqa_quantize_matrix(
        ggml_type type,
        const float * src,
        void * dst,
        int64_t nrows,
        int64_t n_per_row,
        const float * imatrix_h,
        const float * imatrix_mu,
        const llama_yaqa_sketch_view & sketch,
        float strength,
        llama_yaqa_quant_stats * stats_out = nullptr);
