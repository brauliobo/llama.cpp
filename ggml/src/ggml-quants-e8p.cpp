#include "ggml-common.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static inline int e8p_perm_index(int i) {
    return (i >> 1) + 4 * (i & 1);
}

static inline void e8p_unpack_base(uint8_t idx, int8_t a[8]) {
    const uint32_t packed = cb_e8p[idx];
    for (int i = 0; i < 8; i++) {
        const int j = e8p_perm_index(i);
        a[i] = (int8_t) ((int) ((packed >> (4 * j)) & 15) - 8);
    }
}

struct e8p_base_table {
    int8_t a[256][8];
    float  af[256][8];
    float  af_abs[256][8];
    float  norm2_half[256]; // 0.25 * sum(a[i]^2)

    e8p_base_table() {
        for (int idx = 0; idx < 256; idx++) {
            e8p_unpack_base((uint8_t) idx, a[idx]);
            float n2 = 0.0f;
            for (int i = 0; i < 8; i++) {
                const float v = (float) a[idx][i];
                af[idx][i] = v;
                af_abs[idx][i] = std::fabs(v);
                n2 += v * v;
            }
            norm2_half[idx] = 0.25f * n2;
        }
    }
};

static const e8p_base_table & get_e8p_base() {
    static const e8p_base_table tbl;
    return tbl;
}

static inline float e8p_fp16_to_fp32(uint16_t h) {
    ggml_half gh;
    std::memcpy(&gh, &h, sizeof(gh));
    return ggml_fp16_to_fp32(gh);
}

static inline uint16_t e8p_fp32_to_fp16_bits(float f) {
    ggml_half gh = ggml_fp32_to_fp16(f);
    uint16_t bits;
    std::memcpy(&bits, &gh, sizeof(bits));
    return bits;
}

static inline uint16_t e8p_quantize_vec8(const float x[8], const float * w, float d, double * out_sse, double * out_A, double * out_B) {
    const e8p_base_table & tbl = get_e8p_base();
    const float inv_d = 1.0f / d;
    float y[8];
    float wf[8];
    for (int i = 0; i < 8; i++) {
        y[i] = x[i] * inv_d;
        wf[i] = w ? w[i] : 1.0f;
    }

    float best_score = std::numeric_limits<float>::infinity();
    int best_idx = 0;
    int best_u = 1;
    uint8_t best_bmask = 0;

    if (w == nullptr) {
        for (int s_idx = 0; s_idx < 2; s_idx++) {
            const int u = (s_idx == 0) ? 1 : -1;
            const float shift = 0.25f * (float) u;
            float z[8];
            float az[8];
            uint8_t z_neg = 0;
            float z_norm2 = 0.0f;
            for (int i = 0; i < 8; i++) {
                const float zi = y[i] - shift;
                z[i] = zi;
                az[i] = std::fabs(zi);
                if (zi < 0.0f) {
                    z_neg |= (uint8_t) (1u << i);
                }
                z_norm2 += zi * zi;
            }

            for (int idx = 0; idx < 256; idx++) {
                const float * af = tbl.af[idx];
                const float * afa = tbl.af_abs[idx];
                float dot = 0.0f;
                float min_c = std::numeric_limits<float>::infinity();
                int min_i = 0;
                int neg_count = 0;
                uint8_t bmask = 0;

                for (int i = 0; i < 8; i++) {
                    const float c = az[i] * afa[i];
                    dot += c;
                    if (c < min_c) {
                        min_c = c;
                        min_i = i;
                    }
                    const bool is_neg = (z[i] * af[i]) < 0.0f;
                    if (is_neg) {
                        neg_count++;
                        bmask |= (uint8_t) (1u << i);
                    }
                }
                if (neg_count & 1) {
                    dot -= 2.0f * min_c;
                    bmask ^= (uint8_t) (1u << min_i);
                }

                // ||z - 0.5*(b*a)||^2 = ||z||^2 + 0.25*||a||^2 - dot
                const float score = z_norm2 + tbl.norm2_half[idx] - dot;
                if (score < best_score) {
                    best_score = score;
                    best_idx = idx;
                    best_u = u;
                    best_bmask = bmask;
                }
            }
        }
    } else {
        for (int s_idx = 0; s_idx < 2; s_idx++) {
            const int u = (s_idx == 0) ? 1 : -1;
            const float shift = 0.25f * (float) u;
            float z[8];
            float wz[8];
            float awz[8];
            float wz_norm2 = 0.0f;
            for (int i = 0; i < 8; i++) {
                const float zi = y[i] - shift;
                z[i] = zi;
                wz[i] = wf[i] * zi;
                awz[i] = std::fabs(wz[i]);
                wz_norm2 += wf[i] * zi * zi;
            }

            for (int idx = 0; idx < 256; idx++) {
                const float * af = tbl.af[idx];
                const float * afa = tbl.af_abs[idx];
                float dot = 0.0f;
                float q_norm2 = 0.0f;
                float min_c = std::numeric_limits<float>::infinity();
                int min_i = 0;
                int neg_count = 0;
                uint8_t bmask = 0;

                for (int i = 0; i < 8; i++) {
                    const float c = awz[i] * afa[i];
                    dot += c;
                    q_norm2 += wf[i] * (0.25f * afa[i] * afa[i]);
                    if (c < min_c) {
                        min_c = c;
                        min_i = i;
                    }
                    if ((z[i] * af[i]) < 0.0f) {
                        neg_count++;
                        bmask |= (uint8_t) (1u << i);
                    }
                }
                if (neg_count & 1) {
                    dot -= 2.0f * min_c;
                    bmask ^= (uint8_t) (1u << min_i);
                }

                const float score = wz_norm2 + q_norm2 - dot;
                if (score < best_score) {
                    best_score = score;
                    best_idx = idx;
                    best_u = u;
                    best_bmask = bmask;
                }
            }
        }
    }

    // Compute exact winning code, SSE, A, B once.
    uint8_t signs = 0;
    double best_sse = 0.0;
    double best_A = 0.0;
    double best_B = 0.0;
    const int8_t * a = tbl.a[best_idx];
    for (int i = 0; i < 8; i++) {
        const int bi = ((best_bmask >> i) & 1u) ? -1 : 1;
        if (bi < 0) {
            signs |= (uint8_t) (1u << e8p_perm_index(i));
        }
        const double q = 0.5 * (double) (bi * a[i]) + 0.25 * (double) best_u;
        const double wi = w ? (double) w[i] : 1.0;
        const double xi = (double) x[i];
        const double diff = xi - (double) d * q;
        best_sse += wi * diff * diff;
        best_A += wi * xi * q;
        best_B += wi * q * q;
    }
    const uint8_t raw = (uint8_t) (signs ^ (uint8_t) (best_u == -1));
    const uint16_t best_code = (uint16_t) (((uint16_t) best_idx << 8) | raw);

    if (out_sse) {
        *out_sse = best_sse;
    }
    if (out_A) {
        *out_A = best_A;
    }
    if (out_B) {
        *out_B = best_B;
    }
    return best_code;
}

static double e8p_eval_scale(const float * x, const float * w, float d, uint16_t codes[16], double * out_sum_A, double * out_sum_B) {
    double total_sse = 0.0;
    double sum_A = 0.0;
    double sum_B = 0.0;
    for (int g = 0; g < 16; g++) {
        double sse = 0.0;
        double A = 0.0;
        double B = 0.0;
        codes[g] = e8p_quantize_vec8(x + g * 8, w ? w + g * 8 : nullptr, d, &sse, &A, &B);
        total_sse += sse;
        sum_A += A;
        sum_B += B;
    }
    if (out_sum_A) {
        *out_sum_A = sum_A;
    }
    if (out_sum_B) {
        *out_sum_B = sum_B;
    }
    return total_sse;
}

static void e8p_quantize_block(const float x[QK_E8P], const float * w_in, block_e8p_2 * dst) {
    float w_norm[QK_E8P];
    const float * w = nullptr;
    if (w_in != nullptr) {
        float wmax = 0.0f;
        for (int i = 0; i < QK_E8P; i++) {
            const float wi = std::max(0.0f, w_in[i]);
            w_norm[i] = wi;
            if (wi > wmax) {
                wmax = wi;
            }
        }
        if (wmax > 0.0f) {
            const float inv = 1.0f / wmax;
            for (int i = 0; i < QK_E8P; i++) {
                w_norm[i] *= inv;
            }
            w = w_norm;
        }
    }

    double energy = 0.0;
    double sum_w = 0.0;
    for (int i = 0; i < QK_E8P; i++) {
        const double wi = w ? (double) w[i] : 1.0;
        if (wi > 0.0) {
            sum_w += wi;
            energy += wi * (double) x[i] * (double) x[i];
        }
    }

    if (energy <= 0.0 || sum_w <= 0.0) {
        dst->d = ggml_fp32_to_fp16(0.0f);
        std::memset(dst->qs, 0, sizeof(dst->qs));
        return;
    }

    const float rms = (float) std::sqrt(energy / sum_w);
    const float start_mults[2] = { 0.95f, 1.15f };

    double best_sse = std::numeric_limits<double>::infinity();
    uint16_t best_bits = 0;
    uint16_t best_codes[16] = {};

    for (float m : start_mults) {
        float d = rms * m;
        for (int iter = 0; iter < 3; iter++) {
            uint16_t bits = e8p_fp32_to_fp16_bits(d);
            if (bits == 0 || bits >= 0x7c00) {
                break;
            }
            float d16 = e8p_fp16_to_fp32(bits);
            if (!(d16 > 0.0f)) {
                break;
            }
            uint16_t codes[16];
            double sum_A = 0.0;
            double sum_B = 0.0;
            const double sse = e8p_eval_scale(x, w, d16, codes, &sum_A, &sum_B);
            if (sse < best_sse) {
                best_sse = sse;
                best_bits = bits;
                std::memcpy(best_codes, codes, sizeof(best_codes));
            }
            if (sum_B <= 0.0 || sum_A <= 0.0) {
                break;
            }
            const float d_next = (float) (sum_A / sum_B);
            if (std::fabs(d_next - d16) <= 1e-4f * d16) {
                break;
            }
            d = d_next;
        }
    }

    std::memcpy(&dst->d, &best_bits, sizeof(dst->d));
    std::memcpy(dst->qs, best_codes, sizeof(dst->qs));
}

} // namespace

extern "C" {

void quantize_row_e8p_2_ref(const float * GGML_RESTRICT x, block_e8p_2 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_E8P == 0);
    const int64_t nb = k / QK_E8P;
    for (int64_t i = 0; i < nb; i++) {
        e8p_quantize_block(x + i * QK_E8P, nullptr, &y[i]);
    }
}

size_t quantize_e8p_2(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    assert(n_per_row % QK_E8P == 0);
    const int64_t nb = n_per_row / QK_E8P;
    block_e8p_2 * y = (block_e8p_2 *) dst;

    for (int64_t r = 0; r < nrows; r++) {
        const float * row = src + r * n_per_row;
        for (int64_t b = 0; b < nb; b++) {
            const float * w = imatrix ? imatrix + b * QK_E8P : nullptr;
            e8p_quantize_block(row + b * QK_E8P, w, &y[r * nb + b]);
        }
    }

    return (size_t) nrows * (size_t) nb * sizeof(block_e8p_2);
}

} // extern "C"
