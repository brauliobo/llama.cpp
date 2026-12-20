#include "ggml-impl.h"
#include "ggml-tcq.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

constexpr int64_t kInf = (int64_t) 1 << 60;
constexpr int kStates = 4096;

template <int B>
struct tcq_traits;

template <>
struct tcq_traits<3> {
    static constexpr int b = 3;
    static constexpr int v = 2;
    static constexpr int t = 64;
    static constexpr int r = 8;
    static constexpr int m = 512;
    static constexpr int words = 12;
    static constexpr int qbytes = 24;
    static constexpr double init_scale = 0.93;
    using block_t = block_tcq1_5;

    static void decode_state(uint32_t s, float * out) {
        ggml_tcq_hyb_pair(s, &out[0], &out[1]);
    }
};

template <>
struct tcq_traits<2> {
    static constexpr int b = 2;
    static constexpr int v = 1;
    static constexpr int t = 128;
    static constexpr int r = 4;
    static constexpr int m = 1024;
    static constexpr int words = 16;
    static constexpr int qbytes = 32;
    static constexpr double init_scale = 0.96;
    using block_t = block_tcq2_0;

    static void decode_state(uint32_t s, float * out) {
        out[0] = ggml_tcq_1mad(s);
    }
};

template <int B>
struct tcq_codebook {
    float c[kStates][tcq_traits<B>::v];

    tcq_codebook() {
        for (int s = 0; s < kStates; ++s) {
            tcq_traits<B>::decode_state((uint32_t) s, c[s]);
        }
    }
};

template <int B>
const tcq_codebook<B> & get_codebook() {
    static const tcq_codebook<B> cb;
    return cb;
}

template <int B>
struct tcq_workspace {
    static constexpr int T = tcq_traits<B>::t;
    static constexpr int M = tcq_traits<B>::m;

    int64_t E[T][kStates];
    int64_t D[M];
    int64_t Dnext[M];
    int64_t h[M];
    uint8_t bp[T][M];
    uint8_t best_r[T];
    uint8_t cur_r[T];
    uint32_t states[T];
    uint64_t allowed[(M + 63) / 64];
    int64_t best_cost;

    bool is_allowed(int v) const {
        return (allowed[v >> 6] >> (v & 63)) & 1u;
    }

    void set_allowed(int v, bool on) {
        const uint64_t mask = (uint64_t) 1 << (v & 63);
        if (on) {
            allowed[v >> 6] |= mask;
        } else {
            allowed[v >> 6] &= ~mask;
        }
    }
};

template <int B>
static int64_t run_lap(tcq_workspace<B> & ws, const int64_t h_in[tcq_traits<B>::m]) {
    constexpr int T = tcq_traits<B>::t;
    constexpr int M = tcq_traits<B>::m;
    constexpr int R = tcq_traits<B>::r;

    for (int v = 0; v < M; ++v) {
        ws.D[v] = ws.is_allowed(v) ? h_in[v] : kInf;
    }

    for (int t = 0; t < T; ++t) {
        const int64_t * Et = ws.E[t];
        uint8_t * bpt = ws.bp[t];

        for (int v = 0; v < M; ++v) {
            int64_t best = kInf;
            uint8_t best_r = 0;
            for (int r = 0; r < R; ++r) {
                const int s = r * M + v;
                const int src = s >> B;
                const int64_t dsrc = ws.D[src];
                if (dsrc >= kInf) {
                    continue;
                }
                const int64_t cand = dsrc + Et[s];
                if (cand < best) {
                    best = cand;
                    best_r = (uint8_t) r;
                }
            }
            ws.Dnext[v] = best;
            bpt[v] = best_r;
        }
        std::memcpy(ws.D, ws.Dnext, sizeof(ws.D));
    }

    int64_t lb = kInf;
    for (int v = 0; v < M; ++v) {
        if (ws.is_allowed(v) && ws.D[v] < kInf) {
            const int64_t val = ws.D[v] - h_in[v];
            if (val < lb) {
                lb = val;
            }
        }
    }
    return lb;
}

template <int B>
static int trace_path(const tcq_workspace<B> & ws, int end_v, uint8_t out_r[tcq_traits<B>::t]) {
    constexpr int T = tcq_traits<B>::t;
    constexpr int M = tcq_traits<B>::m;

    int v = end_v;
    for (int t = T - 1; t >= 0; --t) {
        const uint8_t r = ws.bp[t][v];
        out_r[t] = r;
        const int s = (int) r * M + v;
        v = s >> B;
    }
    return v;
}

template <int B>
static void solve_branch(
        tcq_workspace<B> & ws,
        const int64_t h_in[tcq_traits<B>::m],
        const uint64_t allowed_in[(tcq_traits<B>::m + 63) / 64]) {
    constexpr int M = tcq_traits<B>::m;
    constexpr int NW = (M + 63) / 64;

    std::memcpy(ws.allowed, allowed_in, sizeof(ws.allowed));
    const int64_t lb = run_lap<B>(ws, h_in);
    if (lb >= ws.best_cost) {
        return;
    }

    int first_end = -1;
    int first_start = -1;
    for (int v = 0; v < M; ++v) {
        if (!ws.is_allowed(v) || ws.D[v] >= kInf) {
            continue;
        }
        if (ws.D[v] - h_in[v] != lb) {
            continue;
        }
        const int st = trace_path<B>(ws, v, ws.cur_r);
        if (st == v) {
            ws.best_cost = lb;
            std::memcpy(ws.best_r, ws.cur_r, sizeof(ws.best_r));
            return;
        }
        if (first_end < 0) {
            first_end = v;
            first_start = st;
        }
    }

    assert(first_end >= 0);
    const unsigned diff = (unsigned) (first_start ^ first_end);
    assert(diff != 0);
    unsigned bit = 0;
    while (((diff >> bit) & 1u) == 0u) {
        ++bit;
    }
    const unsigned bmask = 1u << bit;

    uint64_t sub0[NW] = {};
    uint64_t sub1[NW] = {};
    for (int v = 0; v < M; ++v) {
        if (!ws.is_allowed(v)) {
            continue;
        }
        if (((unsigned) v & bmask) == 0u) {
            sub0[v >> 6] |= (uint64_t) 1 << (v & 63);
        } else {
            sub1[v >> 6] |= (uint64_t) 1 << (v & 63);
        }
    }

    int64_t h_next[M];
    int64_t dmin = kInf;
    for (int v = 0; v < M; ++v) {
        if (ws.D[v] < dmin) {
            dmin = ws.D[v];
        }
    }
    for (int v = 0; v < M; ++v) {
        h_next[v] = (ws.D[v] < kInf) ? (ws.D[v] - dmin) : kInf;
    }

    solve_branch<B>(ws, h_next, sub0);
    solve_branch<B>(ws, h_next, sub1);
}

template <int B>
static void pack_bits(const uint8_t r_seq[tcq_traits<B>::t], uint8_t qs[tcq_traits<B>::qbytes]) {
    constexpr int T = tcq_traits<B>::t;
    constexpr int W = tcq_traits<B>::words;
    uint16_t words[W] = {};

    for (int t = 0; t < T; ++t) {
        const uint32_t r = r_seq[t] & ((1u << B) - 1u);
        for (int k = 0; k < B; ++k) {
            const int bitpos = t * B + k;
            const int wi = bitpos / 16;
            const int bi = 15 - (bitpos % 16);
            if ((r >> (B - 1 - k)) & 1u) {
                words[wi] |= (uint16_t) (1u << bi);
            }
        }
    }

    for (int i = 0; i < W; ++i) {
        qs[2 * i]     = (uint8_t) (words[i] & 0xffu);
        qs[2 * i + 1] = (uint8_t) (words[i] >> 8);
    }
}

template <int B>
static void quantize_block_tcq(
        const float * x,
        const float * w_in,
        typename tcq_traits<B>::block_t * out,
        tcq_workspace<B> & ws) {
    constexpr int T = tcq_traits<B>::t;
    constexpr int V = tcq_traits<B>::v;
    constexpr int M = tcq_traits<B>::m;
    constexpr int NW = (M + 63) / 64;

    double w[QK_TCQ];
    double wmax = 0.0;
    if (w_in != nullptr) {
        for (int i = 0; i < QK_TCQ; ++i) {
            const double wi = std::max(0.0, (double) w_in[i]);
            w[i] = wi;
            if (wi > wmax) {
                wmax = wi;
            }
        }
    }
    if (wmax > 0.0) {
        const double inv = 1.0 / wmax;
        for (int i = 0; i < QK_TCQ; ++i) {
            w[i] *= inv;
        }
    } else {
        for (int i = 0; i < QK_TCQ; ++i) {
            w[i] = 1.0;
        }
    }

    double sum_w = 0.0;
    double sum_wx2 = 0.0;
    float xmax = 0.0f;
    for (int i = 0; i < QK_TCQ; ++i) {
        const double xi = (double) x[i];
        sum_w += w[i];
        sum_wx2 += w[i] * xi * xi;
        const float ax = std::fabs(x[i]);
        if (ax > xmax) {
            xmax = ax;
        }
    }

    if (xmax == 0.0f || sum_wx2 == 0.0 || sum_w == 0.0) {
        out->d = GGML_FP32_TO_FP16(0.0f);
        std::memset(out->qs, 0, sizeof(out->qs));
        return;
    }

    const float d0_f = (float) (tcq_traits<B>::init_scale * std::sqrt(sum_wx2 / sum_w));
    const ggml_half d0_h = GGML_FP32_TO_FP16(d0_f);
    const float d0 = GGML_FP16_TO_FP32(d0_h);

    int exp2 = 0;
    std::frexp(xmax, &exp2);
    const float inv_norm = std::ldexp(1.0f, -exp2);
    const float d0_n = d0 * inv_norm;
    const float scale_int = 4294967296.0f;

    float x_n[QK_TCQ];
    float w_f[QK_TCQ];
    for (int i = 0; i < QK_TCQ; ++i) {
        x_n[i] = x[i] * inv_norm;
        w_f[i] = (float) w[i];
    }

    const auto & cb = get_codebook<B>();
    for (int t = 0; t < T; ++t) {
        int64_t * Et = ws.E[t];
        const int base = t * V;
        for (int s = 0; s < kStates; ++s) {
            float err = 0.0f;
            for (int j = 0; j < V; ++j) {
                const float diff = x_n[base + j] - d0_n * cb.c[s][j];
                err += w_f[base + j] * (diff * diff);
            }
            Et[s] = std::llrint((double) err * (double) scale_int);
        }
    }

    std::memset(ws.h, 0, sizeof(ws.h));
    for (int k = 0; k < NW; ++k) {
        ws.allowed[k] = ~uint64_t(0);
    }

    ws.best_cost = kInf;
    bool solved = false;
    for (int lap = 0; lap < 3; ++lap) {
        const int64_t lb = run_lap<B>(ws, ws.h);
        for (int v = 0; v < M; ++v) {
            if (ws.D[v] - ws.h[v] == lb) {
                const int st = trace_path<B>(ws, v, ws.cur_r);
                if (st == v) {
                    ws.best_cost = lb;
                    std::memcpy(ws.best_r, ws.cur_r, sizeof(ws.best_r));
                    solved = true;
                    break;
                }
            }
        }
        if (solved) {
            break;
        }
        int64_t dmin = kInf;
        for (int v = 0; v < M; ++v) {
            if (ws.D[v] < dmin) {
                dmin = ws.D[v];
            }
        }
        for (int v = 0; v < M; ++v) {
            ws.h[v] = ws.D[v] - dmin;
        }
    }

    if (!solved) {
        uint64_t all[NW];
        for (int k = 0; k < NW; ++k) {
            all[k] = ~uint64_t(0);
        }
        solve_branch<B>(ws, ws.h, all);
    }

    pack_bits<B>(ws.best_r, out->qs);

    double num = 0.0;
    double den = 0.0;
    for (int t = 0; t < T; ++t) {
        const uint32_t s = ggml_tcq_state(out->qs, tcq_traits<B>::words, (unsigned) (t * B));
        for (int j = 0; j < V; ++j) {
            const int idx = t * V + j;
            const double ci = (double) cb.c[s][j];
            num += w[idx] * (double) x[idx] * ci;
            den += w[idx] * ci * ci;
        }
    }

    const float d_final = (den > 0.0) ? (float) (num / den) : d0;
    out->d = GGML_FP32_TO_FP16(d_final);
}

template <int B>
static void quantize_row_impl(const float * x, typename tcq_traits<B>::block_t * y, int64_t k) {
    assert(k % QK_TCQ == 0);
    const int64_t nb = k / QK_TCQ;
    auto ws = std::make_unique<tcq_workspace<B>>();
    for (int64_t i = 0; i < nb; ++i) {
        quantize_block_tcq<B>(x + i * QK_TCQ, nullptr, &y[i], *ws);
    }
}

template <int B>
struct tcq_fast_workspace {
    static constexpr int T = tcq_traits<B>::t;
    static constexpr int M = tcq_traits<B>::m;
    float E[T][kStates];
    float D[M];
    float Dnext[M];
    uint8_t bp[T][M];
    uint8_t r_seq[T];
};

template <int B>
static void quantize_block_tcq_fast(
        const float * x,
        const float * w_in,
        typename tcq_traits<B>::block_t * out,
        tcq_fast_workspace<B> & ws) {
    constexpr int T = tcq_traits<B>::t;
    constexpr int V = tcq_traits<B>::v;
    constexpr int M = tcq_traits<B>::m;
    constexpr int R = tcq_traits<B>::r;

    float w[QK_TCQ];
    float wmax = 0.0f;
    if (w_in != nullptr) {
        for (int i = 0; i < QK_TCQ; ++i) {
            const float wi = std::max(0.0f, w_in[i]);
            w[i] = wi;
            if (wi > wmax) {
                wmax = wi;
            }
        }
    }
    if (wmax > 0.0f) {
        const float inv = 1.0f / wmax;
        for (int i = 0; i < QK_TCQ; ++i) {
            w[i] *= inv;
        }
    } else {
        for (int i = 0; i < QK_TCQ; ++i) {
            w[i] = 1.0f;
        }
    }

    double sum_w = 0.0;
    double sum_wx2 = 0.0;
    float xmax = 0.0f;
    for (int i = 0; i < QK_TCQ; ++i) {
        const double xi = (double) x[i];
        sum_w += (double) w[i];
        sum_wx2 += (double) w[i] * xi * xi;
        const float ax = std::fabs(x[i]);
        if (ax > xmax) {
            xmax = ax;
        }
    }

    if (xmax == 0.0f || sum_wx2 == 0.0 || sum_w == 0.0) {
        out->d = GGML_FP32_TO_FP16(0.0f);
        std::memset(out->qs, 0, sizeof(out->qs));
        return;
    }

    const float d0_f = (float) (tcq_traits<B>::init_scale * std::sqrt(sum_wx2 / sum_w));
    const ggml_half d0_h = GGML_FP32_TO_FP16(d0_f);
    const float d0 = GGML_FP16_TO_FP32(d0_h);
    const float inv_d0 = 1.0f / d0;

    float xn[QK_TCQ];
    for (int i = 0; i < QK_TCQ; ++i) {
        xn[i] = x[i] * inv_d0;
    }

    const auto & cb = get_codebook<B>();
    for (int t = 0; t < T; ++t) {
        float * Et = ws.E[t];
        const int base = t * V;
        if constexpr (V == 1) {
            const float x0 = xn[base];
            const float w0 = w[base];
            for (int s = 0; s < kStates; ++s) {
                const float d = x0 - cb.c[s][0];
                Et[s] = w0 * d * d;
            }
        } else {
            const float x0 = xn[base];
            const float x1 = xn[base + 1];
            const float w0 = w[base];
            const float w1 = w[base + 1];
            for (int s = 0; s < kStates; ++s) {
                const float d0c = x0 - cb.c[s][0];
                const float d1c = x1 - cb.c[s][1];
                Et[s] = w0 * d0c * d0c + w1 * d1c * d1c;
            }
        }
    }

    // Two-lap circular Viterbi (fast tail-biting solver, O(2 * T * M * R) in float32).
    std::memset(ws.D, 0, sizeof(ws.D));
    for (int lap = 0; lap < 2; ++lap) {
        for (int t = 0; t < T; ++t) {
            const float * Et = ws.E[t];
            uint8_t * bpt = ws.bp[t];
            for (int v = 0; v < M; ++v) {
                float best = 1e30f;
                uint8_t best_r = 0;
                for (int r = 0; r < R; ++r) {
                    const int s = r * M + v;
                    const float cand = ws.D[s >> B] + Et[s];
                    if (cand < best) {
                        best = cand;
                        best_r = (uint8_t) r;
                    }
                }
                ws.Dnext[v] = best;
                bpt[v] = best_r;
            }
            std::memcpy(ws.D, ws.Dnext, sizeof(ws.D));
        }
        if (lap == 0) {
            float dmin = ws.D[0];
            for (int v = 1; v < M; ++v) {
                if (ws.D[v] < dmin) {
                    dmin = ws.D[v];
                }
            }
            for (int v = 0; v < M; ++v) {
                ws.D[v] -= dmin;
            }
        }
    }

    // Pick best closed cycle if one exists, otherwise clamp start to best_v and run 1 final lap.
    int best_v = 0;
    float best_val = ws.D[0];
    int best_closed_v = -1;
    float best_closed_val = 1e30f;
    for (int v = 0; v < M; ++v) {
        if (ws.D[v] < best_val) {
            best_val = ws.D[v];
            best_v = v;
        }
        int cur = v;
        for (int t = T - 1; t >= 0; --t) {
            cur = ((int) ws.bp[t][cur] * M + cur) >> B;
        }
        if (cur == v && ws.D[v] < best_closed_val) {
            best_closed_val = ws.D[v];
            best_closed_v = v;
        }
    }

    int end_v = best_closed_v;
    if (end_v < 0) {
        for (int v = 0; v < M; ++v) {
            ws.D[v] = 1e30f;
        }
        ws.D[best_v] = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float * Et = ws.E[t];
            uint8_t * bpt = ws.bp[t];
            for (int v = 0; v < M; ++v) {
                float best = 1e30f;
                uint8_t best_r = 0;
                for (int r = 0; r < R; ++r) {
                    const int s = r * M + v;
                    const float cand = ws.D[s >> B] + Et[s];
                    if (cand < best) {
                        best = cand;
                        best_r = (uint8_t) r;
                    }
                }
                ws.Dnext[v] = best;
                bpt[v] = best_r;
            }
            std::memcpy(ws.D, ws.Dnext, sizeof(ws.D));
        }
        end_v = best_v;
    }

    int cur = end_v;
    for (int t = T - 1; t >= 0; --t) {
        const uint8_t r = ws.bp[t][cur];
        ws.r_seq[t] = r;
        cur = ((int) r * M + cur) >> B;
    }

    pack_bits<B>(ws.r_seq, out->qs);

    double num = 0.0;
    double den = 0.0;
    for (int t = 0; t < T; ++t) {
        const uint32_t s = ggml_tcq_state(out->qs, tcq_traits<B>::words, (unsigned) (t * B));
        for (int j = 0; j < V; ++j) {
            const int idx = t * V + j;
            const double ci = (double) cb.c[s][j];
            num += (double) w[idx] * (double) x[idx] * ci;
            den += (double) w[idx] * ci * ci;
        }
    }

    const float d_final = (den > 0.0) ? (float) (num / den) : d0;
    out->d = GGML_FP32_TO_FP16(d_final);
}

template <int B>
static size_t quantize_impl(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    assert(n_per_row % QK_TCQ == 0);
    const int64_t nb = n_per_row / QK_TCQ;
    auto * y = (typename tcq_traits<B>::block_t *) dst;
    auto ws = std::make_unique<tcq_fast_workspace<B>>();
    for (int64_t row = 0; row < nrows; ++row) {
        const float * xrow = src + row * n_per_row;
        for (int64_t i = 0; i < nb; ++i) {
            const float * wptr = imatrix ? (imatrix + i * QK_TCQ) : nullptr;
            quantize_block_tcq_fast<B>(xrow + i * QK_TCQ, wptr, y + row * nb + i, *ws);
        }
    }
    return (size_t) nrows * (size_t) nb * sizeof(typename tcq_traits<B>::block_t);
}

} // namespace

extern "C" {

void quantize_row_tcq1_5_ref(const float * GGML_RESTRICT x, block_tcq1_5 * GGML_RESTRICT y, int64_t k) {
    quantize_row_impl<3>(x, y, k);
}

void quantize_row_tcq2_0_ref(const float * GGML_RESTRICT x, block_tcq2_0 * GGML_RESTRICT y, int64_t k) {
    quantize_row_impl<2>(x, y, k);
}

void dequantize_row_tcq1_5(const block_tcq1_5 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TCQ == 0);
    const int64_t nb = k / QK_TCQ;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        float * yi = y + i * QK_TCQ;
        for (int t = 0; t < 64; ++t) {
            const uint32_t s = ggml_tcq_state(x[i].qs, 12u, (unsigned) (3 * t));
            float a, b;
            ggml_tcq_hyb_pair(s, &a, &b);
            yi[2 * t]     = d * a;
            yi[2 * t + 1] = d * b;
        }
    }
}

void dequantize_row_tcq2_0(const block_tcq2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TCQ == 0);
    const int64_t nb = k / QK_TCQ;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        float * yi = y + i * QK_TCQ;
        for (int t = 0; t < 128; ++t) {
            const uint32_t s = ggml_tcq_state(x[i].qs, 16u, (unsigned) (2 * t));
            yi[t] = d * ggml_tcq_1mad(s);
        }
    }
}

size_t quantize_tcq1_5(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    return quantize_impl<3>(src, dst, nrows, n_per_row, imatrix);
}

size_t quantize_tcq2_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    return quantize_impl<2>(src, dst, nrows, n_per_row, imatrix);
}

} // extern "C"
