#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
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

static void add_f32_tensor(
        struct gguf_context * gguf,
        struct ggml_context * ggml_ctx,
        const char * name,
        int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1,
        float scale = 0.05f) {
    struct ggml_tensor * t = nullptr;
    if (ne2 > 1) {
        t = ggml_new_tensor_3d(ggml_ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    } else if (ne1 > 1) {
        t = ggml_new_tensor_2d(ggml_ctx, GGML_TYPE_F32, ne0, ne1);
    } else {
        t = ggml_new_tensor_1d(ggml_ctx, GGML_TYPE_F32, ne0);
    }
    ggml_set_name(t, name);
    std::vector<float> buf((size_t) ggml_nelements(t));
    if (ne1 == 1 && ne2 == 1 && std::string(name).find("norm") != std::string::npos) {
        std::fill(buf.begin(), buf.end(), 1.0f);
    } else {
        fill_deterministic(buf, scale);
    }
    std::memcpy(t->data, buf.data(), buf.size() * sizeof(float));
    gguf_add_tensor(gguf, t);
}

static void test_end_to_end_quantize_and_decode() {
    const std::string inp_path = "/tmp/test-moe-mixed-src.gguf";
    const std::string out_path = "/tmp/test-moe-mixed-q.gguf";

    const uint32_t n_vocab = 32;
    const uint32_t n_embd = 64;
    const uint32_t n_ff = 64;
    const uint32_t n_layer = 1;
    const uint32_t n_head = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t head_dim = 16;
    const uint32_t n_expert = 4;
    const uint32_t n_expert_used = 2;

    // 1. Write synthetic F32 qwen3moe GGUF fixture.
    {
        struct gguf_context * gguf = gguf_init_empty();
        struct ggml_init_params gp = { 32 * 1024 * 1024, nullptr, false };
        struct ggml_context * ctx = ggml_init(gp);

        gguf_set_val_str(gguf, "general.architecture", "qwen3moe");
        gguf_set_val_u32(gguf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_u32(gguf, "qwen3moe.context_length", 64);
        gguf_set_val_u32(gguf, "qwen3moe.embedding_length", n_embd);
        gguf_set_val_u32(gguf, "qwen3moe.block_count", n_layer);
        gguf_set_val_u32(gguf, "qwen3moe.feed_forward_length", n_ff);
        gguf_set_val_u32(gguf, "qwen3moe.expert_feed_forward_length", n_ff);
        gguf_set_val_u32(gguf, "qwen3moe.expert_count", n_expert);
        gguf_set_val_u32(gguf, "qwen3moe.expert_used_count", n_expert_used);
        gguf_set_val_u32(gguf, "qwen3moe.attention.head_count", n_head);
        gguf_set_val_u32(gguf, "qwen3moe.attention.head_count_kv", n_head_kv);
        gguf_set_val_u32(gguf, "qwen3moe.attention.key_length", head_dim);
        gguf_set_val_u32(gguf, "qwen3moe.attention.value_length", head_dim);
        gguf_set_val_f32(gguf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_f32(gguf, "qwen3moe.rope.freq_base", 10000.0f);

        // Minimal tokenizer metadata so llama_model_load_from_file succeeds.
        std::vector<std::string> tokens(n_vocab);
        std::vector<const char *> tok_ptrs(n_vocab);
        std::vector<int32_t> tok_types(n_vocab, 1);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            tokens[i] = "t" + std::to_string(i);
            tok_ptrs[i] = tokens[i].c_str();
        }
        gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
        gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
        gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
        const char * empty_merge = "t0 t1";
        gguf_set_arr_str(gguf, "tokenizer.ggml.merges", &empty_merge, 1);
        gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 0);
        gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 1);

        // Tensors
        add_f32_tensor(gguf, ctx, "token_embd.weight", n_embd, n_vocab);
        add_f32_tensor(gguf, ctx, "output_norm.weight", n_embd);
        add_f32_tensor(gguf, ctx, "output.weight", n_embd, n_vocab);

        add_f32_tensor(gguf, ctx, "blk.0.attn_norm.weight", n_embd);
        add_f32_tensor(gguf, ctx, "blk.0.attn_q.weight", n_embd, n_head * head_dim);
        add_f32_tensor(gguf, ctx, "blk.0.attn_k.weight", n_embd, n_head_kv * head_dim);
        add_f32_tensor(gguf, ctx, "blk.0.attn_v.weight", n_embd, n_head_kv * head_dim);
        add_f32_tensor(gguf, ctx, "blk.0.attn_output.weight", n_head * head_dim, n_embd);
        add_f32_tensor(gguf, ctx, "blk.0.attn_q_norm.weight", head_dim);
        add_f32_tensor(gguf, ctx, "blk.0.attn_k_norm.weight", head_dim);
        add_f32_tensor(gguf, ctx, "blk.0.ffn_norm.weight", n_embd);
        add_f32_tensor(gguf, ctx, "blk.0.ffn_gate_inp.weight", n_embd, n_expert);
        add_f32_tensor(gguf, ctx, "blk.0.ffn_gate_exps.weight", n_embd, n_ff, n_expert);
        add_f32_tensor(gguf, ctx, "blk.0.ffn_up_exps.weight", n_embd, n_ff, n_expert);
        add_f32_tensor(gguf, ctx, "blk.0.ffn_down_exps.weight", n_ff, n_embd, n_expert);

        require(gguf_write_to_file(gguf, inp_path.c_str(), false), "write synthetic qwen3moe GGUF");
        gguf_free(gguf);
        ggml_free(ctx);
    }

    // 2. Quantize with two tiers (Q4_0 and Q8_0) so experts split across tiers.
    const size_t q4_exp_bytes = 3 * n_ff * ggml_row_size(GGML_TYPE_Q4_0, n_embd);
    const size_t q8_exp_bytes = 3 * n_ff * ggml_row_size(GGML_TYPE_Q8_0, n_embd);
    const int64_t budget_bytes = (int64_t) (2 * q4_exp_bytes + 2 * q8_exp_bytes);

    std::vector<float> imat_embd(n_embd * n_expert, 1.0f);
    std::vector<float> imat_ff(n_ff * n_expert, 1.0f);
    // Give experts 0 and 2 high importance, experts 1 and 3 low importance.
    std::vector<float> counts = { 100.0f, 1.0f, 100.0f, 1.0f };

    std::vector<llama_model_imatrix_data> imat_data = {
        { "blk.0.ffn_gate_exps.weight", imat_embd.data(), imat_embd.size() },
        { "blk.0.ffn_up_exps.weight",   imat_embd.data(), imat_embd.size() },
        { "blk.0.ffn_down_exps.weight", imat_ff.data(),   imat_ff.size()   },
        { nullptr, nullptr, 0 },
    };

    llama_model_quantize_params qparams = llama_model_quantize_default_params();
    qparams.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
    qparams.nthread = 1;
    qparams.imatrix = imat_data.data();

    llama_moe_expert_mixed_options moe_opts;
    moe_opts.budget_bytes = budget_bytes;
    moe_opts.tiers = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
    moe_opts.scope = LLAMA_MOE_EXPERT_SCOPE_GLOBAL;
    moe_opts.imatrix_counts["blk.0.ffn_gate_exps.weight"] = counts;
    moe_opts.imatrix_counts["blk.0.ffn_up_exps.weight"]   = counts;
    moe_opts.imatrix_counts["blk.0.ffn_down_exps.weight"] = counts;

    const uint32_t qerr = llama_model_quantize_moe_mixed(inp_path.c_str(), out_path.c_str(), &qparams, &moe_opts);
    require(qerr == 0, "llama_model_quantize_moe_mixed succeeded");

    // 3. Verify emitted metadata and mixed-tier tensors in output GGUF.
    {
        struct gguf_init_params gip = { true, nullptr };
        struct gguf_context * g = gguf_init_from_file(out_path.c_str(), gip);
        require(g != nullptr, "open quantized GGUF");
        const int64_t ver_id = gguf_find_key(g, "qwen3moe.expert_tier_version");
        require(ver_id >= 0 && gguf_get_val_u32(g, ver_id) == 1, "expert_tier_version == 1");
        const int64_t cnt_id = gguf_find_key(g, "qwen3moe.expert_tier_count");
        require(cnt_id >= 0 && gguf_get_arr_n(g, cnt_id) == n_layer, "expert_tier_count length");
        const uint32_t * cnts = (const uint32_t *) gguf_get_arr_data(g, cnt_id);
        require(cnts[0] == 2, "layer 0 has 2 tiers");
        require(gguf_find_tensor(g, "blk.0.ffn_down_exps.t0.weight") >= 0, "tier 0 down tensor exists");
        require(gguf_find_tensor(g, "blk.0.ffn_down_exps.t1.weight") >= 0, "tier 1 down tensor exists");
        require(gguf_find_tensor(g, "blk.0.ffn_exps_tier_map.t0") >= 0, "tier 0 map exists");
        require(gguf_find_tensor(g, "blk.0.ffn_exps_tier_map.t1") >= 0, "tier 1 map exists");
        gguf_free(g);
    }

    // 4. Reload with llama_model_load_from_file and run llama_decode.
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(out_path.c_str(), mparams);
    require(model != nullptr, "reload mixed-tier model");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 32;
    cparams.n_batch = 8;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context * lctx = llama_init_from_model(model, cparams);
    require(lctx != nullptr, "create context for mixed-tier model");

    llama_token tok = 0;
    llama_batch batch = llama_batch_get_one(&tok, 1);
    const int rc = llama_decode(lctx, batch);
    require(rc == 0, "llama_decode succeeded on mixed-tier model");

    const float * logits = llama_get_logits_ith(lctx, 0);
    require(logits != nullptr, "logits present");
    for (uint32_t i = 0; i < n_vocab; ++i) {
        require(std::isfinite(logits[i]), "logit is finite");
    }

    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();

    std::remove(inp_path.c_str());
    std::remove(out_path.c_str());
}

int main() {
    test_type_capabilities();
    test_budget_solver();
    for (int64_t n_tokens : {1, 8, 33, 128}) {
        test_masked_tier_parity(n_tokens);
    }
    test_end_to_end_quantize_and_decode();
    printf("test-moe-mixed: all tests passed\n");
    return 0;
}
