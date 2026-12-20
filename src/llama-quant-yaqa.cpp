#include "llama-quant-yaqa.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static void build_input_hessian_diag(
        int64_t n,
        const float * h,
        const float * mu,
        std::vector<double> & diag_out,
        std::vector<double> & mu_out,
        double & damping_out) {
    diag_out.resize(n);
    mu_out.resize(n);

    double sum_d = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double hj = h ? (double) h[j] : 1.0;
        const double mj = mu ? (double) mu[j] : 0.0;
        const double dj = std::max(0.0, hj - mj * mj);
        diag_out[j] = dj;
        mu_out[j] = mj;
        sum_d += dj;
    }

    const double mean_d = n > 0 ? sum_d / (double) n : 1.0;
    damping_out = std::max(1e-8, 1e-4 * mean_d);
}

// Compute out = v * A where A = diag(d) + mu * mu^T
static void matvec_a(
        const std::vector<double> & v,
        const std::vector<double> & diag,
        const std::vector<double> & mu,
        std::vector<double> & out) {
    const int64_t n = (int64_t) v.size();
    double v_mu = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        v_mu += v[j] * mu[j];
    }
    out.resize(n);
    for (int64_t j = 0; j < n; ++j) {
        out[j] = diag[j] * v[j] + v_mu * mu[j];
    }
}

// Compute v^T A v
static double quad_a(
        const std::vector<double> & v,
        const std::vector<double> & diag,
        const std::vector<double> & mu) {
    const int64_t n = (int64_t) v.size();
    double d_part = 0.0;
    double v_mu = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        d_part += diag[j] * v[j] * v[j];
        v_mu += v[j] * mu[j];
    }
    return d_part + v_mu * v_mu;
}

double llama_yaqa_surrogate_loss(
        const float * w,
        const float * q,
        int64_t m,
        int64_t n,
        const float * imatrix_h,
        const float * imatrix_mu,
        const llama_yaqa_sketch_view & sketch) {
    if (!w || !q || m <= 0 || n <= 0) {
        return 0.0;
    }

    std::vector<double> diag, mu;
    double damping = 0.0;
    build_input_hessian_diag(n, imatrix_h, imatrix_mu, diag, mu, damping);

    const int64_t r = sketch.u ? sketch.r : 0;
    std::vector<double> e_row(n);
    std::vector<double> s(r * n, 0.0);

    double loss = 0.0;
    for (int64_t i = 0; i < m; ++i) {
        const float * wi = w + i * n;
        const float * qi = q + i * n;
        for (int64_t j = 0; j < n; ++j) {
            e_row[j] = (double) qi[j] - (double) wi[j];
        }
        const double di = sketch.d ? (double) sketch.d[i] : 1.0;
        if (di > 0.0) {
            loss += di * quad_a(e_row, diag, mu);
        }
        for (int64_t k = 0; k < r; ++k) {
            const double uik = (double) sketch.u[i + k * m];
            double * sk = s.data() + k * n;
            for (int64_t j = 0; j < n; ++j) {
                sk[j] += uik * e_row[j];
            }
        }
    }

    std::vector<double> sk_vec(n);
    for (int64_t k = 0; k < r; ++k) {
        std::memcpy(sk_vec.data(), s.data() + k * n, n * sizeof(double));
        loss += quad_a(sk_vec, diag, mu);
    }

    return loss;
}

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
        llama_yaqa_quant_stats * stats_out) {
    const size_t total_bytes = ggml_quantize_chunk(
        type, src, dst, 0, nrows, n_per_row, imatrix_h);

    if (stats_out) {
        stats_out->loss_before = 0.0;
        stats_out->loss_after = 0.0;
        stats_out->rows_improved = 0;
        stats_out->rows_total = nrows;
    }

    if (strength <= 0.0f || nrows <= 0 || n_per_row <= 0 || !src || !dst) {
        return total_bytes;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        return total_bytes;
    }

    const size_t row_bytes = ggml_row_size(type, n_per_row);
    const int64_t r = (sketch.u && sketch.m == nrows) ? sketch.r : 0;

    std::vector<double> diag, mu;
    double damping = 0.0;
    build_input_hessian_diag(n_per_row, imatrix_h, imatrix_mu, diag, mu, damping);

    // Precompute damped inverse diagonal and Sherman-Morrison denominator:
    // (D_d + mu * mu^T)^{-1} = D_d^{-1} - (D_d^{-1} mu)(D_d^{-1} mu)^T / (1 + mu^T D_d^{-1} mu)
    std::vector<double> inv_d(n_per_row);
    std::vector<double> inv_d_mu(n_per_row);
    double sm_denom = 1.0;
    for (int64_t j = 0; j < n_per_row; ++j) {
        const double id = 1.0 / (diag[j] + damping);
        inv_d[j] = id;
        inv_d_mu[j] = id * mu[j];
        sm_denom += mu[j] * inv_d_mu[j];
    }

    // Dequantize baseline into FP32 buffer and accumulate S = U^T E
    std::vector<float> q_base(nrows * n_per_row);
    for (int64_t i = 0; i < nrows; ++i) {
        const uint8_t * row_ptr = (const uint8_t *) dst + i * row_bytes;
        traits->to_float(row_ptr, q_base.data() + i * n_per_row, n_per_row);
    }

    if (stats_out) {
        stats_out->loss_before = llama_yaqa_surrogate_loss(
            src, q_base.data(), nrows, n_per_row, imatrix_h, imatrix_mu, sketch);
    }

    std::vector<double> s(r * n_per_row, 0.0);
    std::vector<double> e_i(n_per_row);
    for (int64_t i = 0; i < nrows; ++i) {
        const float * wi = src + i * n_per_row;
        const float * qi = q_base.data() + i * n_per_row;
        for (int64_t k = 0; k < r; ++k) {
            const double uik = (double) sketch.u[i + k * nrows];
            double * sk = s.data() + k * n_per_row;
            for (int64_t j = 0; j < n_per_row; ++j) {
                sk[j] += uik * ((double) qi[j] - (double) wi[j]);
            }
        }
    }

    static constexpr float k_scale_multipliers[] = { 0.97f, 0.985f, 1.0f, 1.015f, 1.03f };
    const double clamped_strength = (double) std::min(1.0f, std::max(0.0f, strength));

    std::vector<double> z_i(n_per_row);
    std::vector<double> za(n_per_row);
    std::vector<double> delta_star(n_per_row);
    std::vector<float> cand_in(n_per_row);
    std::vector<uint8_t> cand_bytes(row_bytes);
    std::vector<float> cand_deq(n_per_row);
    std::vector<double> delta(n_per_row);
    std::vector<uint8_t> best_bytes(row_bytes);
    std::vector<double> best_delta(n_per_row);

    for (int64_t i = 0; i < nrows; ++i) {
        const float * wi = src + i * n_per_row;
        const float * qi = q_base.data() + i * n_per_row;
        const double di = (sketch.d && sketch.m == nrows) ? (double) sketch.d[i] : 1.0;

        double bi = di;
        for (int64_t k = 0; k < r; ++k) {
            const double uik = (double) sketch.u[i + k * nrows];
            bi += uik * uik;
        }
        if (!(bi > 0.0) || !std::isfinite(bi)) {
            continue;
        }

        // z_i = D_i * E_i + U_i * S
        for (int64_t j = 0; j < n_per_row; ++j) {
            e_i[j] = (double) qi[j] - (double) wi[j];
            z_i[j] = di * e_i[j];
        }
        for (int64_t k = 0; k < r; ++k) {
            const double uik = (double) sketch.u[i + k * nrows];
            const double * sk = s.data() + k * n_per_row;
            for (int64_t j = 0; j < n_per_row; ++j) {
                z_i[j] += uik * sk[j];
            }
        }

        // za = z_i * A
        matvec_a(z_i, diag, mu, za);

        // delta* = -(1 / b_i) * A^{-1} * za^T via Sherman-Morrison
        double dot_sm = 0.0;
        for (int64_t j = 0; j < n_per_row; ++j) {
            dot_sm += inv_d_mu[j] * za[j];
        }
        const double coeff = dot_sm / sm_denom;
        const double inv_bi = -1.0 / bi;
        for (int64_t j = 0; j < n_per_row; ++j) {
            delta_star[j] = inv_bi * (inv_d[j] * za[j] - inv_d_mu[j] * coeff);
        }

        double best_dl = 0.0;
        bool improved = false;

        for (float mult : k_scale_multipliers) {
            const double scale = clamped_strength * (double) mult;
            for (int64_t j = 0; j < n_per_row; ++j) {
                cand_in[j] = wi[j] + (float) (scale * delta_star[j]);
            }

            ggml_quantize_chunk(type, cand_in.data(), cand_bytes.data(), 0, 1, n_per_row, imatrix_h);
            traits->to_float(cand_bytes.data(), cand_deq.data(), n_per_row);

            bool all_finite = true;
            double lin = 0.0;
            for (int64_t j = 0; j < n_per_row; ++j) {
                const double dj = (double) cand_deq[j] - (double) qi[j];
                if (!std::isfinite(dj)) {
                    all_finite = false;
                    break;
                }
                delta[j] = dj;
                lin += dj * za[j];
            }
            if (!all_finite) {
                continue;
            }

            const double dl = 2.0 * lin + bi * quad_a(delta, diag, mu);
            if (std::isfinite(dl) && dl < best_dl) {
                best_dl = dl;
                improved = true;
                std::memcpy(best_bytes.data(), cand_bytes.data(), row_bytes);
                std::memcpy(best_delta.data(), delta.data(), n_per_row * sizeof(double));
            }
        }

        if (improved) {
            uint8_t * dst_row = (uint8_t *) dst + i * row_bytes;
            std::memcpy(dst_row, best_bytes.data(), row_bytes);
            for (int64_t k = 0; k < r; ++k) {
                const double uik = (double) sketch.u[i + k * nrows];
                double * sk = s.data() + k * n_per_row;
                for (int64_t j = 0; j < n_per_row; ++j) {
                    sk[j] += uik * best_delta[j];
                }
            }
            for (int64_t j = 0; j < n_per_row; ++j) {
                q_base[i * n_per_row + j] += (float) best_delta[j];
            }
            if (stats_out) {
                stats_out->rows_improved++;
            }
        }
    }

    if (stats_out) {
        stats_out->loss_after = llama_yaqa_surrogate_loss(
            src, q_base.data(), nrows, n_per_row, imatrix_h, imatrix_mu, sketch);
    }

    return total_bytes;
}
