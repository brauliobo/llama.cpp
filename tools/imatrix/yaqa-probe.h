#pragma once

#include "imatrix-loader.h"

#include <cstdint>
#include <string>
#include <vector>

struct yaqa_fisher_result {
    std::vector<float> d; // [m]
    std::vector<float> u; // [m * r], column-major by rank k (u[i + k * m])
    int64_t m = 0;
    int64_t r = 0;
    double lambda = 0.0;
};

// Build an orthonormal m x r basis from deterministic randomized projections.
// samples: n_samples x m row-major float array.
// Returns column-major m x r matrix P (P[i + k * m]).
std::vector<float> yaqa_build_orthonormal_basis(
        const float * samples,
        int64_t n_samples,
        int64_t m,
        int64_t r,
        uint64_t seed);

// Accumulate projected softmax Fisher G_{kl} in FP64 from paired logit perturbations.
// logits_base: [n_tokens, n_vocab]
// j_plus_minus: [n_tokens, r, n_vocab] where J = (z+ - z-) / (2 * eps)
// Returns symmetric r x r Fisher matrix G in row-major FP64.
std::vector<double> yaqa_accumulate_projected_fisher(
        const float * logits_base,
        const float * jac,
        int64_t n_tokens,
        int64_t n_vocab,
        int64_t r);

// Cholesky factorization of symmetric positive semi-definite r x r matrix G (row-major).
// Computes lower-triangular L (row-major) such that G + jitter * I ~= L L^T.
bool yaqa_cholesky_psd(
        const std::vector<double> & g,
        int64_t r,
        std::vector<double> & l_out);

// Factor G = L L^T, set U = P L, and compute residual diagonal D_i = lambda * (1 - sum_k P_{ik}^2).
yaqa_fisher_result yaqa_factor_sketch(
        const std::vector<float> & p_basis,
        int64_t m,
        int64_t r,
        const std::vector<double> & g,
        double lambda_resid);
