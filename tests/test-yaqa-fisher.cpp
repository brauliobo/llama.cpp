#include "../tools/imatrix/yaqa-probe.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void test_orthonormal_basis() {
    const int64_t m = 16;
    const int64_t r = 4;
    const int64_t n_samples = 8;
    std::vector<float> samples(n_samples * m);
    for (int64_t i = 0; i < n_samples * m; ++i) {
        samples[i] = std::sin(0.17f * (float) i) + 0.3f * std::cos(0.41f * (float) i);
    }

    auto p = yaqa_build_orthonormal_basis(samples.data(), n_samples, m, r, 42);
    assert((int64_t) p.size() == m * r);

    for (int64_t k = 0; k < r; ++k) {
        for (int64_t l = 0; l < r; ++l) {
            double dot = 0.0;
            for (int64_t i = 0; i < m; ++i) {
                dot += (double) p[i + k * m] * (double) p[i + l * m];
            }
            const double expected = (k == l) ? 1.0 : 0.0;
            assert(std::abs(dot - expected) < 1e-4);
        }
    }
}

static void test_fisher_and_factor() {
    const int64_t n_tokens = 4;
    const int64_t n_vocab = 6;
    const int64_t r = 2;
    const int64_t m = 8;

    std::vector<float> logits(n_tokens * n_vocab);
    std::vector<float> jac(n_tokens * r * n_vocab);
    for (int64_t i = 0; i < (int64_t) logits.size(); ++i) {
        logits[i] = 0.5f * std::sin(0.3f * (float) i);
    }
    for (int64_t i = 0; i < (int64_t) jac.size(); ++i) {
        jac[i] = std::cos(0.2f * (float) i);
    }

    auto g = yaqa_accumulate_projected_fisher(logits.data(), jac.data(), n_tokens, n_vocab, r);
    assert((int64_t) g.size() == r * r);
    // symmetric and PSD diagonal
    assert(std::abs(g[1] - g[2]) < 1e-12);
    assert(g[0] >= 0.0 && g[3] >= 0.0);

    auto p = yaqa_build_orthonormal_basis(nullptr, 0, m, r, 123);
    auto res = yaqa_factor_sketch(p, m, r, g, 0.25);
    assert((int64_t) res.d.size() == m);
    assert((int64_t) res.u.size() == m * r);

    for (int64_t i = 0; i < m; ++i) {
        assert(std::isfinite(res.d[i]) && res.d[i] >= 0.0f);
        for (int64_t k = 0; k < r; ++k) {
            assert(std::isfinite(res.u[i + k * m]));
        }
    }
}

int main() {
    test_orthonormal_basis();
    test_fisher_and_factor();
    printf("test-yaqa-fisher: OK\n");
    return 0;
}
