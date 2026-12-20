#include "yaqa-probe.h"

#include <algorithm>
#include <cmath>
#include <random>

static double dot_f64(const double * a, const double * b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

std::vector<float> yaqa_build_orthonormal_basis(
        const float * samples,
        int64_t n_samples,
        int64_t m,
        int64_t r,
        uint64_t seed) {
    if (m <= 0 || r <= 0) {
        return {};
    }
    const int64_t r_eff = std::min(r, m);
    std::vector<double> p(m * r_eff, 0.0);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);

    if (samples != nullptr && n_samples > 0) {
        for (int64_t k = 0; k < r_eff; ++k) {
            for (int64_t t = 0; t < n_samples; ++t) {
                const double w = nd(rng);
                const float * row = samples + t * m;
                for (int64_t i = 0; i < m; ++i) {
                    p[i + k * m] += w * (double) row[i];
                }
            }
        }
    } else {
        for (int64_t k = 0; k < r_eff; ++k) {
            for (int64_t i = 0; i < m; ++i) {
                p[i + k * m] = nd(rng);
            }
        }
    }

    // modified Gram-Schmidt with random fallback for degenerate columns
    for (int64_t k = 0; k < r_eff; ++k) {
        double * col = p.data() + k * m;
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t j = 0; j < k; ++j) {
                const double * prev = p.data() + j * m;
                const double proj = dot_f64(col, prev, m);
                for (int64_t i = 0; i < m; ++i) {
                    col[i] -= proj * prev[i];
                }
            }
        }

        double norm = std::sqrt(dot_f64(col, col, m));
        if (!(norm > 1e-12)) {
            for (int64_t i = 0; i < m; ++i) {
                col[i] = nd(rng);
            }
            for (int64_t j = 0; j < k; ++j) {
                const double * prev = p.data() + j * m;
                const double proj = dot_f64(col, prev, m);
                for (int64_t i = 0; i < m; ++i) {
                    col[i] -= proj * prev[i];
                }
            }
            norm = std::sqrt(dot_f64(col, col, m));
        }

        const double inv = norm > 1e-12 ? 1.0 / norm : 0.0;
        for (int64_t i = 0; i < m; ++i) {
            col[i] *= inv;
        }
    }

    std::vector<float> out(m * r, 0.0f);
    for (int64_t k = 0; k < r_eff; ++k) {
        for (int64_t i = 0; i < m; ++i) {
            out[i + k * m] = (float) p[i + k * m];
        }
    }
    return out;
}

std::vector<double> yaqa_accumulate_projected_fisher(
        const float * logits_base,
        const float * jac,
        int64_t n_tokens,
        int64_t n_vocab,
        int64_t r) {
    std::vector<double> g(r * r, 0.0);
    if (n_tokens <= 0 || n_vocab <= 0 || r <= 0 || !logits_base || !jac) {
        return g;
    }

    std::vector<double> probs(n_vocab);
    std::vector<double> ej(r);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * z = logits_base + t * n_vocab;
        double max_z = (double) z[0];
        for (int64_t v = 1; v < n_vocab; ++v) {
            max_z = std::max(max_z, (double) z[v]);
        }

        double sum_exp = 0.0;
        for (int64_t v = 0; v < n_vocab; ++v) {
            const double ev = std::exp((double) z[v] - max_z);
            probs[v] = ev;
            sum_exp += ev;
        }
        const double inv_sum = sum_exp > 0.0 ? 1.0 / sum_exp : 0.0;
        for (int64_t v = 0; v < n_vocab; ++v) {
            probs[v] *= inv_sum;
        }

        // E_p[J_{t,k}]
        for (int64_t k = 0; k < r; ++k) {
            const float * jk = jac + (t * r + k) * n_vocab;
            double mu = 0.0;
            for (int64_t v = 0; v < n_vocab; ++v) {
                mu += probs[v] * (double) jk[v];
            }
            ej[k] = mu;
        }

        // Cov_p(J_{t,k}, J_{t,l})
        for (int64_t k = 0; k < r; ++k) {
            const float * jk = jac + (t * r + k) * n_vocab;
            for (int64_t l = k; l < r; ++l) {
                const float * jl = jac + (t * r + l) * n_vocab;
                double acc = 0.0;
                for (int64_t v = 0; v < n_vocab; ++v) {
                    acc += probs[v] * ((double) jk[v] - ej[k]) * ((double) jl[v] - ej[l]);
                }
                g[k * r + l] += acc;
            }
        }
    }

    const double scale = 1.0 / (double) n_tokens;
    for (int64_t k = 0; k < r; ++k) {
        for (int64_t l = k; l < r; ++l) {
            const double val = g[k * r + l] * scale;
            g[k * r + l] = val;
            g[l * r + k] = val;
        }
    }
    return g;
}

bool yaqa_cholesky_psd(
        const std::vector<double> & g,
        int64_t r,
        std::vector<double> & l_out) {
    l_out.assign(r * r, 0.0);
    if (r <= 0 || (int64_t) g.size() != r * r) {
        return false;
    }

    double trace = 0.0;
    for (int64_t i = 0; i < r; ++i) {
        trace += std::max(0.0, g[i * r + i]);
    }
    const double jitter = std::max(1e-12, trace * 1e-8 / (double) r);

    for (int64_t i = 0; i < r; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            double s = g[i * r + j];
            if (i == j) {
                s += jitter;
            }
            for (int64_t k = 0; k < j; ++k) {
                s -= l_out[i * r + k] * l_out[j * r + k];
            }
            if (i == j) {
                l_out[i * r + j] = s > 0.0 ? std::sqrt(s) : 0.0;
            } else {
                const double denom = l_out[j * r + j];
                l_out[i * r + j] = denom > 0.0 ? s / denom : 0.0;
            }
        }
    }
    return true;
}

yaqa_fisher_result yaqa_factor_sketch(
        const std::vector<float> & p_basis,
        int64_t m,
        int64_t r,
        const std::vector<double> & g,
        double lambda_resid) {
    yaqa_fisher_result res;
    res.m = m;
    res.r = r;
    res.lambda = std::max(0.0, lambda_resid);
    res.d.assign(m, 0.0f);
    res.u.assign(m * r, 0.0f);

    if (m <= 0 || r <= 0 || (int64_t) p_basis.size() != m * r) {
        return res;
    }

    std::vector<double> l_mat;
    if (!yaqa_cholesky_psd(g, r, l_mat)) {
        return res;
    }

    // U = P * L, stored column-major by rank k
    for (int64_t i = 0; i < m; ++i) {
        double p_sq_sum = 0.0;
        for (int64_t k = 0; k < r; ++k) {
            const double pik = (double) p_basis[i + k * m];
            p_sq_sum += pik * pik;

            double uik = 0.0;
            for (int64_t j = k; j < r; ++j) {
                uik += (double) p_basis[i + j * m] * l_mat[j * r + k];
            }
            res.u[i + k * m] = (float) uik;
        }
        const double resid = std::max(0.0, 1.0 - p_sq_sum);
        res.d[i] = (float) (res.lambda * resid);
    }

    return res;
}
