// Adapted from llama.cpp PR #35028 (9eceb9727), MIT license. See LICENSE.
#include "models.h"
#include "../../ggml/src/ggml-metal/ggml-metal-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-tensor-loader.h"

#include <algorithm>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff_exp_arr, hparams.n_layer);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        hparams.recurrent_layer_arr[i] = hparams.n_head_kv(i) == 0;
        if (!hparams.is_recurrent(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (n_ff_exp_arr[i] == 0) {
            continue;
        }
        if (hparams.n_expert_used == 0 || hparams.n_expert_used > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                n_ff_exp_arr[i] > max_width ||
                n_ff_exp_arr[i] > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    llama_moe_tensor_loader routed(*this, ml);
    if (moe_slot_bank_enabled()) {
        if (moe_slot_bank_size() < n_expert) {
            throw std::runtime_error(format("NemoChonk requires moe-prefill-bank >= %d", (int) n_expert));
        }
        ml.use_mmap = false;
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
        l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (hparams.is_recurrent(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !n_ff_exp_arr[i]) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
        l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (!n_ff_exp_arr[i]) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = n_ff_exp_arr[i];

            l.hc_moe_read      = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {n_stream}, 0);
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = routed.create(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = routed.create(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            if (!l.ffn_up_exps || !l.ffn_down_exps) {
                throw std::runtime_error(format("missing NemoChonk expert tensors in layer %d", i));
            }
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
    routed.finish();
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x   = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_repeat_4d(ctx0,
            ggml_reshape_1d(ctx0, x, n_embd*n_tokens), n_embd*n_tokens, n_stream, 1, 1)));
    auto mix_streams = [&](ggml_tensor * w, ggml_tensor * input) {
        auto * res = build_lora_mm(w, input);
        if (res->op == GGML_OP_MUL_MAT) res->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_HC;
        return res;
    };
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = mix_streams(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        if (moe_slots && loras->empty() && (n_tokens >= 64 || moe_decode_phase) && n_stream == 3 && n_embd == 3072 &&
            (mix->type == GGML_TYPE_F16 || mix->type == GGML_TYPE_F32) && weights->type == GGML_TYPE_F32 && update->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(streams) && ggml_is_contiguous(mix) && ggml_is_contiguous(weights) && ggml_is_contiguous(update)) {
            ggml_tensor * inputs[] = {streams, mix, weights, update};
            streams = ggml_custom_4d(ctx0, GGML_TYPE_F32, 3, n_embd*n_tokens, 1, 1, inputs, 4,
                    [](ggml_tensor * dst, int, int, void *) {
                        const auto * a = (const float *) dst->src[0]->data;
                        const auto * m = dst->src[1];
                        const auto * w = (const float *) dst->src[2]->data;
                        const auto * u = (const float *) dst->src[3]->data;
                        for (int64_t i = 0; i < dst->ne[1]; ++i) {
                            for (int j = 0; j < 3; ++j) {
                                float y = 0;
                                for (int k = 0; k < 3; ++k) y += a[i*3+k]*ggml_get_f32_1d(m, j*3+k);
                                ((float *) dst->data)[i*3+j] = y + w[j]*u[i];
                            }
                        }
                    }, 1, nullptr);
            streams->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_WRITE;
            return;
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, mix_streams(mix, streams), mix_streams(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        const bool early_route = shortcut && moe_slots && moe_decode_phase && n_tokens == 1;
        if (early_route) ggml_build_forward_expand(gf, shortcut);
        const int attn_begin = ggml_graph_n_nodes(gf);
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recurrent(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head_k, n_head, n_tokens);
            auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
            auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
            auto * mask = build_indexer_mask(inp, cur, il);
            cur = build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            auto * shared = build_ffn(cur,
                    shortcut ? l.ffn_up_shexp : l.ffn_up, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    shortcut ? l.ffn_down_shexp : l.ffn_down, nullptr, nullptr,
                    nullptr, LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            if (shortcut) {
                const int attn_end = ggml_graph_n_nodes(gf);
                build_moe_lookahead(shortcut, il + 1 < n_layer ? &model.layers[il + 1] : nullptr, il);
                if (moe_decode_phase) {
                    les_parallel_ffn = shared;
                }
                auto * logits = build_lora_mm(l.ffn_gate_inp, shortcut);
                auto * latent = build_lora_mm(l.ffn_latent_down, shortcut);
                latent = build_moe_ffn(latent,
                        l.ffn_gate_inp,
                        moe_decode_phase && l.ffn_up_exps_dec ? l.ffn_up_exps_dec : l.ffn_up_exps,
                        nullptr,
                        moe_decode_phase && l.ffn_down_exps_dec ? l.ffn_down_exps_dec : l.ffn_down_exps,
                        l.ffn_exp_probs_b,
                        hparams.n_expert, hparams.n_expert_used,
                        LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                        hparams.expert_weights_scale,
                        (llama_expert_gating_func_type) hparams.expert_gating_func,
                        il, logits);
                // Routing only reads the incoming streams. Start SSD reads before attention.
                if (early_route) {
                    auto ** nodes = ggml_graph_nodes(gf);
                    auto ** end = nodes + ggml_graph_n_nodes(gf);
                    auto ** slots = std::find_if(nodes + attn_end, end, [](const ggml_tensor * t) {
                        return t->op == GGML_OP_MAP_CUSTOM1 || t->op == GGML_OP_MAP_CUSTOM2;
                    });
                    GGML_ASSERT(slots != end);
                    std::rotate(nodes + attn_begin, nodes + attn_end, slots + 1);
                }
                latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);

                cur = ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
            } else {
                cur = shared;
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    x = read(model.hc_head_read, model.output_norm, -1);
    if (ids) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->get_kq_mask();
    auto * scores = ggml_mul_mat(ctx0, ggml_permute(ctx0, keys, 0, 2, 1, 3), ggml_permute(ctx0, q, 0, 2, 1, 3));
    const bool fused = moe_slots && heads == 4 && streams == 1 && tokens >= 64 && scores->ne[0] % 256 == 0 &&
        ggml_is_contiguous(scores) && ggml_is_contiguous(weights) && mask->type == GGML_TYPE_F16 &&
        ggml_is_contiguous(mask) && mask->ne[0] == scores->ne[0] && ggml_nrows(mask) == tokens;
    if (fused) {
        // Consume the four score planes and the mask directly, avoiding two transposes
        // of the attention matrix and an F32 copy of the mask.
        ggml_tensor * inputs[] = {scores, weights, mask};
        scores = ggml_custom_4d(ctx0, GGML_TYPE_F32, scores->ne[0], tokens, 1, 1, inputs, 3,
                [](ggml_tensor * dst, int, int, void *) {
                    const auto * a = (const float *) dst->src[0]->data;
                    const auto * w = (const float *) dst->src[1]->data;
                    const auto * m = (const ggml_fp16_t *) dst->src[2]->data;
                    const int64_t n = ggml_nelements(dst);
                    for (int64_t i = 0; i < n; ++i) {
                        float sum = 0;
                        for (int h = 0; h < 4; ++h) sum += std::max(0.0f, a[i + n*h])*w[4*(i/dst->ne[0]) + h];
                        ((float *) dst->data)[i] = sum + ggml_fp16_to_fp32(m[i]);
                    }
                }, 1, nullptr);
        scores->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_INDEX4;
    } else {
        scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 2, 1, 0, 3));
        scores = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, scores), weights));
        scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 2, 1, 0, 3));
        scores = ggml_add(ctx0, scores, mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
    }
    cb(scores, "indexer_score", il);
    auto * top = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    if (moe_slots && tokens >= 64) top->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_QSA4;
    cb(top, "indexer_top_k", il);
    return build_top_k_mask(mask, top);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * q_proj = build_lora_mm(l.wq, x);
    auto * k_proj = build_lora_mm(l.wk, x);
    auto * v_proj = build_lora_mm(l.wv, x);
    auto * history = inp->mctx->get_r_l(il);
    ggml_tensor * mixed;
    if (moe_slots && s == 1 && (t >= 64 || (t == 1 && moe_decode_phase)) && channels == 16896 && cparams.n_rs_seq == 0 &&
        inp->mctx->get_head() == 0 && inp->mctx->get_size() == 1 && history->ne[1] == 1 &&
        history->type == GGML_TYPE_F32 && l.ssm_conv1d->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(history) && ggml_is_contiguous(l.ssm_conv1d) &&
        ggml_is_contiguous(q_proj) && ggml_is_contiguous(k_proj) && ggml_is_contiguous(v_proj)) {
        // Keep Q, K and V in their native layouts. Only the final three time steps persist.
        auto * prev = build_rs(inp, history, hparams.n_embd_r(), 1);
        ggml_tensor * inputs[] = {q_proj, k_proj, v_proj, l.ssm_conv1d, prev, history};
        mixed = ggml_custom_4d(ctx0, GGML_TYPE_F32, channels, t, 1, 1, inputs, 6,
                [](ggml_tensor * dst, int, int, void *) {
                    const auto * w = (const float *) dst->src[3]->data;
                    const auto * prev = (const float *) dst->src[4]->data;
                    auto * cache = (float *) dst->src[5]->data;
                    int c = 0;
                    for (int p = 0; p < 3; ++p) {
                        const auto * src = (const float *) dst->src[p]->data;
                        const int width = dst->src[p]->ne[0];
                        for (int i = 0; i < width; ++i, ++c) {
                            auto sample = [&](int j) { return j < 3 ? prev[c*3+j] : src[(j-3)*width+i]; };
                            for (int j = 0; j < dst->ne[1]; ++j) {
                                float y = 0;
                                for (int k = 0; k < 4; ++k) y += sample(j+k)*w[c*4+k];
                                ((float *) dst->data)[j*dst->ne[0]+c] = y/(1.0f + std::exp(-y));
                            }
                            for (int j = 0; j < 3; ++j) cache[c*3+j] = sample(dst->ne[1]+j);
                        }
                    }
                }, 1, nullptr);
        mixed->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_CONV;
    } else {
        auto * qkv = ggml_concat(ctx0, ggml_concat(ctx0, q_proj, k_proj, 0), v_proj, 0);
        auto * conv = build_conv_state(inp, history, ggml_reshape_3d(ctx0, qkv, channels, t, s), hparams.ssm_d_conv, channels, il);
        mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    }

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    auto * states = inp->mctx->get_s_l(il);
    const bool single = moe_slots && s == 1 && states->ne[1] == 1 && inp->mctx->get_head() == 0 &&
            inp->mctx->get_size() == 1 && cparams.n_rs_seq == 0 && states->type == GGML_TYPE_F32;
    const bool direct = single && moe_decode_phase && inp->mctx->get_rs_z() < 0;
    const bool fresh  = single && !moe_decode_phase && inp->mctx->get_rs_z() == 0;
    // A fresh sequence reads the same zero row but still updates each layer's own state.
    auto * state = direct ? states : fresh && zero_state ? zero_state : build_rs(inp, states, hparams.n_embd_s(), s);
    if (fresh) zero_state = state;
    auto * gate = build_lora_mm(l.wqkv_gate, x);
    ggml_tensor * out;
    if (single && (t >= 64 || direct) && h == 24 && d == 128 && v == 64 && r == 3 &&
            ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(g) &&
            ggml_is_contiguous(beta) && ggml_is_contiguous(states) && ggml_is_contiguous(state) &&
            value->nb[3] == channels*sizeof(float) && value->nb[2] == v*h*sizeof(float)) {
        // Keep only the final read of each three-step update, without repeating queries or padding values.
        ggml_tensor * inputs[] = {q, k, value, g, beta, state, states};
        out = ggml_custom_4d(ctx0, GGML_TYPE_F32, v*h, t, 1, 1, inputs, 7,
                [](ggml_tensor * dst, int, int, void *) {
                    const auto * q = (const float *) dst->src[0]->data;
                    const auto * k = (const float *) dst->src[1]->data;
                    const auto * v = (const float *) dst->src[2]->data;
                    const auto * g = (const float *) dst->src[3]->data;
                    const auto * beta = (const float *) dst->src[4]->data;
                    const auto * initial = (const float *) dst->src[5]->data;
                    auto * cache = (float *) dst->src[6]->data;
                    const int stride = dst->src[2]->nb[3]/sizeof(float);
                    for (int h = 0; h < 24; ++h) {
                        for (int r = 0; r < 64; ++r) {
                            const int offset = (h*128+r)*128;
                            float * row = cache + offset;
                            if (cache != initial) std::copy_n(initial + offset, 128, row);
                            for (int t = 0; t < dst->ne[1]; ++t) {
                                for (int j = 0; j < 3; ++j) {
                                    const int step = (3*t+j)*24+h;
                                    float proj = 0;
                                    const float decay = j == 0 ? std::exp(g[t*24+h]) : 1.0f;
                                    for (int i = 0; i < 128; ++i) {
                                        row[i] *= decay;
                                        proj += row[i]*k[step*128+i];
                                    }
                                    const float delta = (v[t*stride+(j*24+h)*64+r]-proj)*beta[step];
                                    for (int i = 0; i < 128; ++i) row[i] += delta*k[step*128+i];
                                }
                                float y = 0;
                                for (int i = 0; i < 128; ++i) y += row[i]*q[(t*24+h)*128+i];
                                ((float *)dst->data)[(t*24+h)*64+r] = y/std::sqrt(128.0f);
                            }
                        }
                        std::fill_n(cache + (h*128+64)*128, 64*128, 0.0f);
                    }
                }, 1, nullptr);
        out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_GDP;
        ggml_build_forward_expand(gf, out);
        if (t >= 1024) ggml_build_forward_expand(gf, gate);
    } else {
        // decay on the first update, read on the last one
        // Earlier query results are discarded. Repeating avoids a CPU-only leading pad on Metal.
        q = ggml_repeat_4d(ctx0, q, d, h, r, n_tokens);
        g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

        // the delta-net kernel expects a square state
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
        state = ggml_reshape_4d(ctx0, state, d, d, h, s);
        out = build_recurrent_attn(inp, states,
                ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, value, d, h, t*r, s),
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
        out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
        out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    }
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
