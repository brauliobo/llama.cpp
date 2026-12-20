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
    int8_t a_abs[256][8];
    uint8_t neg_mask[256];

    e8p_base_table() {
        for (int idx = 0; idx < 256; idx++) {
            e8p_unpack_base((uint8_t) idx, a[idx]);
            uint8_t nm = 0;
            for (int i = 0; i < 8; i++) {
                if (a[idx][i] < 0) {
                    a_abs[idx][i] = (int8_t) -a[idx][i];
                    nm |= (uint8_t) (1u << i);
                } else {
                    a_abs[idx][i] = a[idx][i];
                }
            }
            neg_mask[idx] = nm;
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
    double best_sse = std::numeric_limits<double>::infinity();
    uint16_t best_code = 0;
    double best_A = 0.0;
    double best_B = 0.0;

    for (int s_idx = 0; s_idx < 2; s_idx++) {
        const int u = (s_idx == 0) ? 1 : -1;
        const float shift = d * (float) u * 0.25f;
        float z[8];
        for (int i = 0; i < 8; i++) {
            z[i] = x[i] - shift;
        }

        for (int idx = 0; idx < 256; idx++) {
            const int8_t * a = tbl.a[idx];
            int8_t b[8];
            int neg_count = 0;
            int min_i = 0;
            double min_cost = std::numeric_limits<double>::infinity();

            for (int i = 0; i < 8; i++) {
                const float za = z[i] * (float) a[i];
                if (za < 0.0f) {
                    b[i] = -1;
                    neg_count++;
                } else {
                    b[i] = 1;
                }
                const double wi = w ? (double) w[i] : 1.0;
                const double cost = wi * std::fabs((double) za);
                if (cost < min_cost) {
                    min_cost = cost;
                    min_i = i;
                }
            }

            if (neg_count & 1) {
                b[min_i] = (int8_t) -b[min_i];
            }

            double sse = 0.0;
            double A = 0.0;
            double B = 0.0;
            for (int i = 0; i < 8; i++) {
                const double q = 0.5 * (double) (b[i] * a[i]) + 0.25 * (double) u;
                const double wi = w ? (double) w[i] : 1.0;
                const double xi = (double) x[i];
                const double diff = xi - (double) d * q;
                sse += wi * diff * diff;
                A += wi * xi * q;
                B += wi * q * q;
            }

            if (sse < best_sse) {
                best_sse = sse;
                best_A = A;
                best_B = B;
                uint8_t signs = 0;
                for (int i = 0; i < 8; i++) {
                    if (b[i] < 0) {
                        signs |= (uint8_t) (1u << e8p_perm_index(i));
                    }
                }
                const uint8_t raw = (uint8_t) (signs ^ (uint8_t) (u == -1));
                best_code = (uint16_t) (((uint16_t) idx << 8) | raw);
            }
        }
    }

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

static void e8p_quantize_block(const float x[QK_E8P], const float * w, block_e8p_2 * dst) {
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
    const float start_mults[4] = { 0.85f, 1.00f, 1.15f, 1.30f };

    double best_sse = std::numeric_limits<double>::infinity();
    uint16_t best_bits = 0;
    uint16_t best_codes[16] = {};

    auto try_fp16_bits = [&](uint16_t bits) {
        if (bits == 0 || bits >= 0x7c00) {
            return;
        }
        const float d = e8p_fp16_to_fp32(bits);
        if (!(d > 0.0f)) {
            return;
        }
        uint16_t codes[16];
        const double sse = e8p_eval_scale(x, w, d, codes, nullptr, nullptr);
        if (sse < best_sse) {
            best_sse = sse;
            best_bits = bits;
            std::memcpy(best_codes, codes, sizeof(best_codes));
        }
    };

    for (float m : start_mults) {
        float d = rms * m;
        for (int iter = 0; iter < 6; iter++) {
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
            if (std::fabs(d_next - d16) <= 1e-6f * d16) {
                break;
            }
            d = d_next;
        }
    }

    if (best_bits > 0) {
        try_fp16_bits((uint16_t) (best_bits - 1));
        if (best_bits + 1 < 0x7c00) {
            try_fp16_bits((uint16_t) (best_bits + 1));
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
