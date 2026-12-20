#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool cond, const char * msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void fill_deterministic(std::vector<float> & v, float scale) {
    uint64_t s = 0x123456789abcdef0ULL;
    for (float & x : v) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        x = scale * ((float) (int32_t) (s & 0xFFFF) / 32768.0f - 1.0f);
    }
}

static void test_type_capabilities() {
    require(llama_quant_type_supports_expert_tier(GGML_TYPE_F32, 256), "F32 256");
    require(llama_quant_type_supports_expert_tier(GGML_TYPE_F16, 256), "F16 256");
    require(llama_quant_type_supports_expert_tier(GGML_TYPE_Q8_0, 256), "Q8_0 256");
    require(llama_quant_type_supports_expert_tier(GGML_TYPE_Q4_K, 256), "Q4_K 256");
    require(llama_quant_type_supports_expert_tier(GGML_TYPE_IQ2_XXS, 256), "IQ2_XXS 256");
    require(!llama_quant_type_supports_expert_tier(GGML_TYPE_Q4_K, 100), "Q4_K misaligned rejected");
    require(!llama_quant_type_supports_expert_tier((ggml_type) -1, 256), "negative type rejected");
    require(!llama_quant_type_supports_expert_tier(GGML_TYPE_COUNT, 256), "COUNT rejected");
}

static void test_budget_solver() {
    // feasible 2-item, 2-tier problem
    std::vector<llama_quant_expert_item> items = {
        {0, 0, {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_K}, {100, 200}, {10.0, 2.0}, true},
        {0, 1, {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_K}, {100, 200}, {5.0,  4.0}, true},
    };
    auto sel = llama_quant_solve_expert_budget(items, 300);
    require(sel[0] == 1 && sel[1] == 0, "upgrade higher error-reduction expert");

    // unobserved expert stays at cheapest tier even with extra budget
    items[0].observed = false;
    sel = llama_quant_solve_expert_budget(items, 400);
    require(sel[0] == 0 && sel[1] == 1, "unobserved stays cheapest");

    // infeasible budget throws
    bool threw = false;
    try {
        (void) llama_quant_solve_expert_budget(items, 150);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "infeasible budget throws");
}

static void test_masked_tier_parity(int64_t n_tokens) {
    const int64_t D = 64;
    const int64_t F = 32;
    const int64_t E = 8;
    const int64_t K = 4;

    // partition: t0={0,2,3,5,6}, t1={1,4}, t2={7} (singleton tier)
    const std::vector<std::vector<int32_t>> tier_experts = {
        {0, 2, 3, 5, 6},
        {1, 4},
        {7},
    };

    std::vector<float> w_up_full(D * F * E);
    std::vector<float> w_gate_full(D * F * E);
    std::vector<float> w_down_full(F * D * E);
    std::vector<float> x_full(D * n_tokens);
    fill_deterministic(w_up_full, 0.25f);
    fill_deterministic(w_gate_full, 0.25f);
    fill_deterministic(w_down_full, 0.25f);
    fill_deterministic(x_full, 1.0f);

    std::vector<int32_t> sel_ids(K * n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < K; ++k) {
            sel_ids[t * K + k] = (int32_t) ((t * 3 + k * 2) % E);
        }
    }

    const size_t ctx_size = 64 * 1024 * 1024;
    struct ggml_init_params p = {ctx_size, nullptr, false};
    struct ggml_context * ctx = ggml_init(p);

    auto * w_up   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, F, E);
    auto * w_gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, F, E);
    auto * w_down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, F, D, E);
    auto * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, n_tokens);
    auto * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, n_tokens);

    std::memcpy(w_up->data,   w_up_full.data(),   w_up_full.size() * sizeof(float));
    std::memcpy(w_gate->data, w_gate_full.data(), w_gate_full.size() * sizeof(float));
    std::memcpy(w_down->data, w_down_full.data(), w_down_full.size() * sizeof(float));
    std::memcpy(x->data,      x_full.data(),      x_full.size() * sizeof(float));
    std::memcpy(ids->data,    sel_ids.data(),     sel_ids.size() * sizeof(int32_t));

    // uniform reference
    auto * ref_up   = ggml_mul_mat_id(ctx, w_up,   x, ids);
    auto * ref_gate = ggml_mul_mat_id(ctx, w_gate, x, ids);
    auto * ref_h    = ggml_swiglu_split(ctx, ref_gate, ref_up);
    auto * ref_out  = ggml_mul_mat_id(ctx, w_down, ref_h, ids);

    // tiered masked execution
    auto * flat_ids = ggml_reshape_1d(ctx, ids, K * n_tokens);
    ggml_tensor * tier_sum = nullptr;
    for (const auto & members : tier_experts) {
        const int64_t ne_t = (int64_t) members.size();
        auto * t_up   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, F, ne_t);
        auto * t_gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, F, ne_t);
        auto * t_down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, F, D, ne_t);
        auto * t_map  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, E);

        std::vector<int32_t> map_data(E, -1);
        for (int64_t s = 0; s < ne_t; ++s) {
            const int32_t e = members[s];
            map_data[e] = (int32_t) s;
            std::memcpy((float *) t_up->data   + s * D * F, w_up_full.data()   + e * D * F, D * F * sizeof(float));
            std::memcpy((float *) t_gate->data + s * D * F, w_gate_full.data() + e * D * F, D * F * sizeof(float));
            std::memcpy((float *) t_down->data + s * F * D, w_down_full.data() + e * F * D, F * D * sizeof(float));
        }
        std::memcpy(t_map->data, map_data.data(), E * sizeof(int32_t));

        auto * ids_t  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, t_map, flat_ids), K, n_tokens);
        auto * up_t   = ggml_mul_mat_id(ctx, t_up,   x, ids_t);
        auto * gate_t = ggml_mul_mat_id(ctx, t_gate, x, ids_t);
        auto * h_t    = ggml_swiglu_split(ctx, gate_t, up_t);
        auto * y_t    = ggml_mul_mat_id(ctx, t_down, h_t, ids_t);
        tier_sum = tier_sum == nullptr ? y_t : ggml_add(ctx, tier_sum, y_t);
    }

    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref_out);
    ggml_build_forward_expand(gf, tier_sum);

    ggml_graph_compute_with_ctx(ctx, gf, 1);

    const float * a = (const float *) ref_out->data;
    const float * b = (const float *) tier_sum->data;
    const int64_t n = ggml_nelements(ref_out);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    require(max_diff < 1e-5f, "masked tier parity mismatch");

    ggml_free(ctx);
}

int main() {
    test_type_capabilities();
    test_budget_solver();
    for (int64_t n_tokens : {1, 8, 33, 128}) {
        test_masked_tier_parity(n_tokens);
    }
    printf("test-moe-mixed: all tests passed\n");
    return 0;
}
