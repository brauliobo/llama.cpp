#pragma once

#include "common.cuh"
#include "common-math.cuh"

#include <cstdint>

static constexpr int QK128_LOWBIT_QK       = 128;
static constexpr int QK128_LOWBIT_QI       = 4;
static constexpr int QK128_LOWBIT_QR       = 1;
static constexpr int QK128_LOWBIT_VDR_MMVQ = 1;

enum class qk128_decoder_mode : uint8_t {
    INT_DP4A       = 0,
    FLOAT_CODEBOOK = 1,
};

// Compile-time contract for 128-weight packed low-bit CUDA decoders.
// Specializations must define:
//   static constexpr bool supported = true;
//   static constexpr qk128_decoder_mode mode = ...;
//   using block_t = block_<type>;
//   static __device__ __forceinline__ float scale(const block_t * blk);
//   static __device__ __forceinline__ void decode_4(const block_t * blk, int iq, float (&vals)[4]);
// INT_DP4A specializations must also define:
//   static __device__ __forceinline__ int load_packed_i8x4(const block_t * blk, int iqs, int j);
template <ggml_type T>
struct qk128_decoder_traits {
    static constexpr bool supported = false;
};

template <ggml_type T>
static __device__ __forceinline__ float vec_dot_qk128_dp4a_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    using traits = qk128_decoder_traits<T>;
    static_assert(traits::supported && traits::mode == qk128_decoder_mode::INT_DP4A,
        "vec_dot_qk128_dp4a_q8_1 requires an INT_DP4A qk128_decoder_traits specialization");

    const typename traits::block_t * blk = (const typename traits::block_t *) vbq + kbx;
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int v = traits::load_packed_i8x4(blk, iqs, j);
        const int u = get_int_b4(bq8_1_chunk->qs, j);
        sumi = ggml_cuda_dp4a(v, u, sumi);
    }

    const float d  = traits::scale(blk);
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d * d8 * sumi;
}

template <ggml_type T>
static __device__ __forceinline__ float vec_dot_qk128_float_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    using traits = qk128_decoder_traits<T>;
    static_assert(traits::supported && traits::mode == qk128_decoder_mode::FLOAT_CODEBOOK,
        "vec_dot_qk128_float_q8_1 requires a FLOAT_CODEBOOK qk128_decoder_traits specialization");

    const typename traits::block_t * blk = (const typename traits::block_t *) vbq + kbx;
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vals[4];
        traits::decode_4(blk, iqs * 8 + j, vals);
        const int8_t * qs = bq8_1_chunk->qs + j * 4;
        sumf += vals[0] * float(qs[0]) + vals[1] * float(qs[1]) + vals[2] * float(qs[2]) + vals[3] * float(qs[3]);
    }

    const float d  = traits::scale(blk);
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d * d8 * sumf;
}

template <ggml_type T>
static __device__ __forceinline__ float vec_dot_qk128_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    using traits = qk128_decoder_traits<T>;
    static_assert(traits::supported, "vec_dot_qk128_q8_1 requires a qk128_decoder_traits specialization");

    if constexpr (traits::mode == qk128_decoder_mode::INT_DP4A) {
        return vec_dot_qk128_dp4a_q8_1<T>(vbq, bq8_1, kbx, iqs);
    } else {
        return vec_dot_qk128_float_q8_1<T>(vbq, bq8_1, kbx, iqs);
    }
}

template <ggml_type T>
static __device__ __forceinline__ void dequantize_qk128_pair(
    const void * vx, const int64_t ib, const int iqs, float2 & v) {
    using traits = qk128_decoder_traits<T>;
    static_assert(traits::supported, "dequantize_qk128_pair requires a qk128_decoder_traits specialization");

    const typename traits::block_t * blk = (const typename traits::block_t *) vx + ib;
    const float d = traits::scale(blk);
    float vals[4];
    traits::decode_4(blk, iqs / 2, vals);
    const int base = (iqs & 1) * 2;
    v.x = d * vals[base + 0];
    v.y = d * vals[base + 1];
}

template <ggml_type T, typename dst_t>
static __device__ __forceinline__ void dequantize_qk128_row(
    const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k) {
    using traits = qk128_decoder_traits<T>;
    static_assert(traits::supported, "dequantize_qk128_row requires a qk128_decoder_traits specialization");

    const int64_t nb = k / QK128_LOWBIT_QK;
    const typename traits::block_t * blk = (const typename traits::block_t *) vx;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = traits::scale(blk + i);
#pragma unroll
        for (int iq = 0; iq < QK128_LOWBIT_QK / 4; ++iq) {
            float vals[4];
            traits::decode_4(blk + i, iq, vals);
            dst_t * out = y + i * QK128_LOWBIT_QK + iq * 4;
            out[0] = (dst_t) (d * vals[0]);
            out[1] = (dst_t) (d * vals[1]);
            out[2] = (dst_t) (d * vals[2]);
            out[3] = (dst_t) (d * vals[3]);
        }
    }
}

// Reference specialization for GGML_TYPE_Q1_0 (QK=128, 1 bit/weight, 1 FP16 scale).
template <>
struct qk128_decoder_traits<GGML_TYPE_Q1_0> {
    static constexpr bool supported = true;
    static constexpr qk128_decoder_mode mode = qk128_decoder_mode::INT_DP4A;
    using block_t = block_q1_0;

    static __device__ __forceinline__ float scale(const block_t * blk) {
        return __half2float(blk->d);
    }

    static __device__ __forceinline__ int load_packed_i8x4(const block_t * blk, int iqs, int j) {
        const int byte_idx = iqs * 4 + (j >> 1);
        const int shift = (j & 1) * 4;
        const int q = (blk->qs[byte_idx] >> shift) & 0xF;
#if defined(GGML_USE_HIP)
        const uint32_t q_bits = (uint32_t) q;
        const uint32_t idx = (q_bits & 0x01) | ((q_bits & 0x02) << 7) | ((q_bits & 0x04) << 14) | ((q_bits & 0x08) << 21);
        return ggml_hip_perm(0x000001FF, 0x000001FF, idx);
#else
        const int n = __byte_perm(0x11100100, 0x11100100, q);
        return __byte_perm(0x01FF, 0x01FF, n);
#endif
    }

    static __device__ __forceinline__ void decode_4(const block_t * blk, int iq, float (&vals)[4]) {
        const int byte_idx = iq >> 1;
        const int shift = (iq & 1) * 4;
        const int q = (blk->qs[byte_idx] >> shift) & 0xF;
        vals[0] = (q & 0x1) ? 1.0f : -1.0f;
        vals[1] = (q & 0x2) ? 1.0f : -1.0f;
        vals[2] = (q & 0x4) ? 1.0f : -1.0f;
        vals[3] = (q & 0x8) ? 1.0f : -1.0f;
    }
};

// Registration helpers for plugging new QK=128 packed codecs into CUDA ops.
#define GGML_CUDA_LOWBIT_QK128_CONVERT_CONT_CASE(GGML_TYPE_ENUM) \
    case GGML_TYPE_ENUM: \
        return dequantize_block_cont_cuda<QK128_LOWBIT_QK, QK128_LOWBIT_QR, dequantize_qk128_pair<GGML_TYPE_ENUM>>

#define GGML_CUDA_LOWBIT_QK128_CONVERT_CASE(GGML_TYPE_ENUM) \
    case GGML_TYPE_ENUM: \
        return dequantize_block_cuda<QK128_LOWBIT_QK, QK128_LOWBIT_QR, dequantize_qk128_pair<GGML_TYPE_ENUM>>

#define GGML_CUDA_LOWBIT_QK128_GETROWS_CASE(GGML_TYPE_ENUM) \
    case GGML_TYPE_ENUM: \
        get_rows_cuda_q<QK128_LOWBIT_QK, QK128_LOWBIT_QR, dequantize_qk128_pair<GGML_TYPE_ENUM>>( \
            src0_d, src1_d, dst_d, ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream); \
        break

#define GGML_CUDA_LOWBIT_QK128_MMVQ_VEC_DOT_CASE(GGML_TYPE_ENUM) \
    case GGML_TYPE_ENUM: return vec_dot_qk128_q8_1<GGML_TYPE_ENUM>

#define GGML_CUDA_LOWBIT_QK128_MMVQ_VDR_CASE(GGML_TYPE_ENUM) \
    case GGML_TYPE_ENUM: return QK128_LOWBIT_VDR_MMVQ
