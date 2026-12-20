#pragma once

#include "ggml-common.h"
#include "ggml-tcq-table.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t ggml_tcq_state(
        const uint8_t * qs, unsigned words, unsigned bit) {
    const unsigned i = bit / 16u;
    const unsigned j = (i + 1u) % words;

    const uint32_t hi = (uint32_t) qs[2u*i] | ((uint32_t) qs[2u*i + 1u] << 8);
    const uint32_t lo = (uint32_t) qs[2u*j] | ((uint32_t) qs[2u*j + 1u] << 8);

    return (((hi << 16) | lo) >> (20u - (bit % 16u))) & 4095u;
}

static inline float ggml_tcq_1mad(uint32_t s) {
    const uint32_t h = s * 34038481u + 76625530u;
    const int sum = (int) (h & 255u) + (int) ((h >> 8) & 255u)
                  + (int) ((h >> 16) & 255u) + (int) (h >> 24);

    return (float) (sum - 510) / 147.800537109375f;
}

static inline void ggml_tcq_hyb_pair(uint32_t s, float * a, float * b) {
    const uint32_t h = s * (s + 1u);
    const uint32_t idx = (h >> 6) & 511u;

#if defined(GGML_CPU_FP16_TO_FP32)
    const float v0 = GGML_CPU_FP16_TO_FP32(ggml_tcq1_5_hyb_table[idx][0]);
    const float v1 = GGML_CPU_FP16_TO_FP32(ggml_tcq1_5_hyb_table[idx][1]);
#else
    const float v0 = GGML_FP16_TO_FP32(ggml_tcq1_5_hyb_table[idx][0]);
    const float v1 = GGML_FP16_TO_FP32(ggml_tcq1_5_hyb_table[idx][1]);
#endif

    *a = (h & 0x8000u) ? -v0 : v0;
    *b = v1;
}

#ifdef __cplusplus
}
#endif
