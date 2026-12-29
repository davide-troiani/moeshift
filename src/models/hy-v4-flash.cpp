// Adapted from ggml-org/llama.cpp, hy-v4-flash.cpp (MIT, see LICENSE).
#include "models.h"
#include "../../ggml/src/ggml-metal/ggml-metal-impl.h"
#include "llama-kv-cache-iswa.h"
#include "llama-moe-slot.h"
#include "llama-moe-tensor-loader.h"

#include <algorithm>
#include <cinttypes>
#include <filesystem>
#include <limits>

void llama_model_hy_v4_flash::load_arch_hparams(llama_model_loader & ml) {
    auto & hp = hparams;
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hp.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hp.n_layer_dense_lead);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hp.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hp.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hp.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hp.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hp.n_ff_exp);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,        hp.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,       hp.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,        hp.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,         hp.expert_gating_func);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,       hp.moe_latent_size);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hp.swiglu_clamp_exp, hp.n_layer);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,     hp.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,   hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE, hc_magnitude);

    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hp.n_swa);
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hp.rope_freq_base_train_swa);
    hp.rope_freq_scale_train_swa = hp.rope_freq_scale_train;
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hp.swa_layers, hp.n_layer);

    bool select_tail;
    std::array<bool, LLAMA_MAX_LAYERS> indexer{};
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hp.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hp.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hp.indexer_top_k);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL, kpool);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, select_tail);
    ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, indexer, hp.n_layer);

    if (hp.dsv4_hc_mult != 4 || hp.n_layer_dense_lead >= hp.n_layer || !hp.n_expert_used ||
        hp.n_expert_shared != 1 || hp.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        !hp.n_embd || !hp.moe_latent_size || !hp.n_ff_exp || !hp.n_swa || !hp.is_swa_any() ||
        std::none_of(indexer.begin(), indexer.end(), [](bool enabled) { return enabled; }) ||
        !hp.n_lora_q || !hp.n_lora_kv || hp.n_embd_head_k_mla_impl <= hp.n_rot() ||
        !hp.n_embd_head_v_mla_impl || !hp.n_rot() || hp.n_rot() % 2 ||
        !hp.indexer_n_head || hp.indexer_head_size <= hp.n_rot() ||
        kpool != 4 || !select_tail || hp.indexer_top_k < 2*kpool || hp.indexer_top_k % kpool ||
        hp.n_embd_head_k_full + 2ull*hp.indexer_head_size > INT32_MAX) {
        throw std::runtime_error("hy_v4_flash: unsupported attention, hyper-connection or expert layout");
    }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (indexer[i] == hp.is_swa(i) || hp.n_head_kv(i) != 1 || !hp.n_head(i) ||
            hp.n_embd_head_k(i) != uint64_t(hp.n_lora_kv) + hp.n_rot() || hp.n_embd_head_v(i) != hp.n_lora_kv ||
            hp.n_rot(i) != hp.n_rot() || !(hp.swiglu_clamp_exp[i] > 0)) {
            throw std::runtime_error(format("hy_v4_flash: invalid layer %u", i));
        }
    }
    // Store both indexer projections beside each full-attention MLA key so cache restores stay atomic.
    hp.n_embd_head_k_full += 2*hp.indexer_head_size;

    std::vector<uint32_t> modules;
    ml.get_arr(LLM_KV_PLE_LAYERS, modules);
    ml.get_key(LLM_KV_PLE_NGRAM_SIZE, hp.ple_ngram_size);
    ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hp.ple_heads_per_ngram);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hp.ple_head_dim);
    ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, multipliers);
    ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS, offsets);
    ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, buckets);
    ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID, pad_id);
    ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP, token_map);

    if (hp.ple_ngram_size != 3 || hp.ple_heads_per_ngram != 8 || hp.ple_head_dim != 96) {
        throw std::runtime_error("hy_v4_flash: unsupported Engram geometry");
    }
    hp.ple_n_heads = (hp.ple_ngram_size - 1)*hp.ple_heads_per_ngram;
    if (modules.empty() ||
        multipliers.size() != modules.size()*hp.ple_ngram_size || pad_id >= token_map.size() ||
        offsets.size() != modules.size()*hp.ple_n_heads || buckets.size() != offsets.size() ||
        std::any_of(token_map.begin(), token_map.end(), [](int32_t t) { return t < 0; })) {
        throw std::runtime_error("hy_v4_flash: inconsistent Engram metadata");
    }
    for (size_t i = 0; i < modules.size(); ++i) {
        if (modules[i] >= hp.n_layer || (i && modules[i] <= modules[i-1])) {
            throw std::runtime_error("hy_v4_flash: invalid Engram layer order");
        }
        hp.is_ple_impl.set(modules[i]);
    }
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_hy_v4_flash::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    llama_moe_tensor_loader routed(*this, ml);
    if (moe_slot_bank_enabled()) {
        if (moe_slot_bank_size() < n_expert) {
            throw std::runtime_error(format("hy_v4_flash requires moe-prefill-bank >= %d", (int) n_expert));
        }
        ml.use_mmap = false;
    }

    std::string file;
    ml.get_key(LLM_KV_PLE_FILE, file);
    if (ml.model_path.empty() || file.empty() || file == "." || file == ".." ||
        file.find_first_of("/\\") != std::string::npos || file.find('\0') != std::string::npos ||
        token_map.size() != (size_t) n_vocab) {
        throw std::runtime_error("hy_v4_flash: invalid Engram companion filename or token map");
    }
    const auto path = (std::filesystem::path(ml.model_path).parent_path() / file).string();
    std::unique_ptr<FILE, decltype(&fclose)> fp(ggml_fopen(path.c_str(), "rb"), fclose);
    if (!fp) throw std::runtime_error("hy_v4_flash: cannot open Engram companion " + path);
    ggml_context * ctx = nullptr;
    gguf_context_ptr meta(gguf_init_from_file_ptr(fp.get(), {true, &ctx}));
    ggml_context_ptr tensors(ctx);
    const auto * table = meta && tensors ? ggml_get_tensor(ctx, "per_layer_token_embd.weight") : nullptr;
    const auto arch_id = meta ? gguf_find_key(meta.get(), "general.architecture") : -1;
    if (arch_id < 0 || gguf_get_kv_type(meta.get(), arch_id) != GGUF_TYPE_STRING ||
        ml.arch_name != gguf_get_val_str(meta.get(), arch_id) ||
        !table || table->type != GGML_TYPE_BF16 || !ggml_is_matrix(table) || table->ne[0] != hparams.ple_head_dim ||
        table->ne[1] > INT32_MAX || gguf_get_n_tensors(meta.get()) != 1) {
        throw std::runtime_error("hy_v4_flash: invalid BF16 Engram table in " + path);
    }
    for (size_t i = 0; i < offsets.size(); ++i) {
        if (buckets[i] < 2 || offsets[i] > (uint64_t) table->ne[1] || buckets[i] > table->ne[1] - offsets[i]) {
            throw std::runtime_error(format("hy_v4_flash: Engram head %zu exceeds table bounds", i));
        }
    }
    ple_reader = std::make_unique<llama_ssd_rows>(fileno(fp.get()),
            gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), 0),
            table->type, table->ne[0], table->ne[1], 32*1024*1024);
    LLAMA_LOG_INFO("%s: HY Flash Engram: %" PRId64 " BF16 rows on SSD, 32 MiB row cache\n", __func__, table->ne[1]);

    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t q = hparams.n_lora_q, kv = hparams.n_lora_kv;
    const int64_t dk = hparams.n_embd_head_k_mla(), dv = hparams.n_embd_head_v_mla();
    const int64_t d = hparams.moe_latent_size, f = hparams.n_ff_exp;
    const int64_t idx = hparams.indexer_head_size;
    const int64_t cols = hparams.ple_n_heads, dim = hparams.ple_head_dim;

    tok_embd      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,    "weight"), {n_embd, n_vocab}, 0);
    output        = create_tensor(tn(LLM_TENSOR_OUTPUT,        "weight"), {n_embd, n_vocab}, 0);
    output_norm   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,   "weight"), {n_embd}, 0);
    hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc*n_embd, hc}, 0);
    hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc}, 0);
    hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        const int64_t heads = hparams.n_head(i);
        auto weight = [&](llm_tensor id, std::initializer_list<int64_t> shape) {
            return create_tensor(tn(id, "weight", i), shape, 0);
        };
        l.attn_norm      = weight(LLM_TENSOR_ATTN_NORM, {n_embd});
        l.attn_sinks     = weight(LLM_TENSOR_ATTN_SINKS, {heads});
        l.wq_a           = weight(LLM_TENSOR_ATTN_Q_A, {n_embd, q});
        l.attn_q_a_norm  = weight(LLM_TENSOR_ATTN_Q_A_NORM, {q});
        l.wq_b           = weight(LLM_TENSOR_ATTN_Q_B, {q, heads*dk});
        l.wkv_a_mqa      = weight(LLM_TENSOR_ATTN_KV_A_MQA, {n_embd, kv + n_rot});
        l.attn_kv_a_norm = weight(LLM_TENSOR_ATTN_KV_A_NORM, {kv});
        l.wk_b           = weight(LLM_TENSOR_ATTN_K_B, {dk - n_rot, kv, heads});
        l.wv_b           = weight(LLM_TENSOR_ATTN_V_B, {kv, dv, heads});
        l.wo             = weight(LLM_TENSOR_ATTN_OUT, {heads*dv, n_embd});
        l.wqkv_gate      = weight(LLM_TENSOR_ATTN_GATE, {n_embd, heads*dv});
        l.attn_post_norm = weight(LLM_TENSOR_ATTN_POST_NORM, {n_embd});
        l.hc_attn_fn     = weight(LLM_TENSOR_HC_ATTN_FN, {hc*n_embd, 2*hc});
        l.hc_attn_base   = weight(LLM_TENSOR_HC_ATTN_BASE, {2*hc});
        l.hc_attn_scale  = weight(LLM_TENSOR_HC_ATTN_SCALE, {2});
        l.hc_ffn_fn      = weight(LLM_TENSOR_HC_FFN_FN, {hc*n_embd, 2*hc});
        l.hc_ffn_base    = weight(LLM_TENSOR_HC_FFN_BASE, {2*hc});
        l.hc_ffn_scale   = weight(LLM_TENSOR_HC_FFN_SCALE, {2});
        l.ffn_norm       = weight(LLM_TENSOR_FFN_NORM, {n_embd});
        l.ffn_post_norm  = weight(LLM_TENSOR_FFN_POST_NORM, {n_embd});

        if (!hparams.is_swa(i)) {
            l.indexer_attn_k           = weight(LLM_TENSOR_INDEXER_ATTN_K, {n_embd, idx});
            l.indexer_k_norm           = weight(LLM_TENSOR_INDEXER_K_NORM, {idx});
            l.indexer_compressor_value = weight(LLM_TENSOR_INDEXER_COMPRESSOR_VALUE, {idx, idx});
            l.indexer_compressor_gate  = weight(LLM_TENSOR_INDEXER_COMPRESSOR_GATE, {idx, idx});
            l.indexer_compressor_ape   = weight(LLM_TENSOR_INDEXER_COMPRESSOR_APE, {idx, kpool});
            l.indexer_compressor_norm  = weight(LLM_TENSOR_INDEXER_COMPRESSOR_NORM, {idx});
            l.indexer_attn_q_b         = weight(LLM_TENSOR_INDEXER_ATTN_Q_B, {q, idx*hparams.indexer_n_head});
            l.indexer_proj             = weight(LLM_TENSOR_INDEXER_PROJ, {n_embd, hparams.indexer_n_head});
        }
        if (hparams.is_ple(i)) {
            l.engram_kv          = weight(LLM_TENSOR_ENGRAM_KV, {cols*dim, n_embd*(hc+1)});
            l.engram_kv_b        = weight(LLM_TENSOR_ENGRAM_KV_B, {n_embd, hc+1});
            l.engram_gate        = weight(LLM_TENSOR_ENGRAM_GATE, {n_embd, hc});
            l.engram_lookup_norm = weight(LLM_TENSOR_ENGRAM_LOOKUP_NORM, {dim, cols});
            l.engram_pre_gamma   = weight(LLM_TENSOR_ENGRAM_PRE_GAMMA, {n_embd});
            l.engram_hc_scale    = weight(LLM_TENSOR_ENGRAM_HC_SCALE, {n_embd, hc});
        }
        if (i < (int) hparams.n_layer_dense_lead) {
            l.ffn_gate = weight(LLM_TENSOR_FFN_GATE, {n_embd, n_ff});
            l.ffn_down = weight(LLM_TENSOR_FFN_DOWN, {n_ff, n_embd});
            l.ffn_up   = weight(LLM_TENSOR_FFN_UP, {n_embd, n_ff});
        } else {
            l.ffn_gate_inp    = weight(LLM_TENSOR_FFN_GATE_INP, {n_embd, n_expert});
            l.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, 0);
            l.ffn_latent_down = weight(LLM_TENSOR_FFN_ROUTED_DOWN, {n_embd, d});
            l.ffn_latent_up   = weight(LLM_TENSOR_FFN_ROUTED_UP, {d, n_embd});
            l.ffn_up_exps     = routed.create(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), {d, f, n_expert}, 0);
            l.ffn_gate_exps   = routed.create(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps   = routed.create(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {f, d, n_expert}, 0);
            if (!l.ffn_gate_exps || !l.ffn_up_exps || !l.ffn_down_exps) {
                throw std::runtime_error(format("hy_v4_flash: missing routed weights in layer %d", i));
            }
            l.ffn_gate_shexp = weight(LLM_TENSOR_FFN_GATE_SHEXP, {n_embd, f});
            l.ffn_up_shexp   = weight(LLM_TENSOR_FFN_UP_SHEXP, {n_embd, f});
            l.ffn_down_shexp = weight(LLM_TENSOR_FFN_DOWN_SHEXP, {f, n_embd});
        }
    }
    routed.finish();
}

struct llama_model_hy_v4_flash::inputs : llm_graph_input_i {
    const llama_model_hy_v4_flash & model;
    const llama_kv_cache_context * cache;
    std::vector<ggml_tensor *> rows;
    ggml_tensor * members = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * mask = nullptr;
    ggml_tensor * tail = nullptr;

    inputs(const llama_model_hy_v4_flash & model, const llama_kv_cache_context * cache) :
        model(model), cache(cache) {}

    bool can_reuse(const llm_graph_params & params) override {
        cache = static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_base();
        return rows.front()->ne[2] == params.ubatch.n_tokens &&
               (members ? members->ne[1]*model.kpool == cache->get_n_kv() :
                          cache->get_n_kv() <= model.hparams.indexer_top_k);
    }

    void set_input(const llama_ubatch * batch) override {
        if (!batch->token || batch->n_seqs_unq != 1) {
            throw std::runtime_error("hy_v4_flash requires one text sequence");
        }
        const auto & hp = model.hparams;
        const size_t nt = batch->n_tokens;
        std::vector<llama_token> prev;
        cache->get_prev_tokens(*batch, 2, prev);
        auto id = [&](llama_token token) -> uint64_t {
            return model.token_map.at(token == LLAMA_TOKEN_NULL ? model.pad_id : token);
        };
        std::vector<int32_t> ids(nt*hp.ple_n_heads);
        std::vector<float> data(ids.size()*hp.ple_head_dim);
        for (size_t e = 0; e < rows.size(); ++e) {
            const auto * mult = model.multipliers.data() + e*hp.ple_ngram_size;
            for (size_t i = 0; i < nt; ++i) {
                uint64_t hash = id(batch->token[i])*mult[0];
                for (int n = 1; n <= 2; ++n) {
                    hash ^= id(prev[2*i + 2 - n])*mult[n];
                    for (uint32_t h = 0; h < hp.ple_heads_per_ngram; ++h) {
                        const size_t col = (n-1)*hp.ple_heads_per_ngram + h;
                        const size_t c = e*hp.ple_n_heads + col;
                        ids[i*hp.ple_n_heads + col] = model.offsets[c] + hash % model.buckets[c];
                    }
                }
            }
            model.ple_reader->read_rows(ids.data(), ids.size(), data.data());
            ggml_backend_tensor_set(rows[e], data.data(), 0, ggml_nbytes(rows[e]));
        }

        if (!members) return;
        // A restored prefix can occupy nonconsecutive KV cells. Pool in sequence order.
        const auto seq = batch->seq_id_unq[0];
        const auto & cells = cache->get_cells(seq);
        const size_t k = model.kpool, np = members->ne[1];
        std::vector<int32_t> order;
        order.reserve(cache->get_n_kv());
        for (uint32_t j = 0; j < cache->get_n_kv(); ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq)) order.push_back(j);
        }
        auto by_pos = [&](int32_t a, int32_t b) { return cells.pos_get(a) < cells.pos_get(b); };
        if (!std::is_sorted(order.begin(), order.end(), by_pos)) std::sort(order.begin(), order.end(), by_pos);
        std::vector<int32_t> pos(np), tails(nt*k);
        std::vector<float> bias(nt*np, -INFINITY);
        for (size_t g = 0; g < order.size()/k; ++g) pos[g] = cells.pos_get(order[g*k]);
        for (size_t i = 0; i < nt; ++i) {
            const auto p = batch->pos[i];
            const auto it = std::lower_bound(order.begin(), order.end(), p,
                    [&](int32_t cell, llama_pos t) { return cells.pos_get(cell) < t; });
            if (it == order.end() || cells.pos_get(*it) != p) throw std::runtime_error("HY Flash: missing KV cell");
            const size_t rank = it - order.begin();
            const size_t group = rank/k;
            std::fill_n(bias.data() + i*np, group, 0.0f);
            for (size_t j = 0; j < k; ++j) tails[i*k + j] = order[std::min(group*k + j, rank)];
        }
        order.resize(order.size()/k*k);
        order.resize(np*k, 0);
        ggml_backend_tensor_set(members, order.data(), 0, ggml_nbytes(members));
        ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
        ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
        ggml_backend_tensor_set(tail, tails.data(), 0, ggml_nbytes(tail));
    }
};

ggml_tensor * llama_model_hy_v4_flash::graph::build_engram(ggml_tensor * x, ggml_tensor * rows, int il) const {
    const auto & l = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    // The Engram norms use fp32 epsilon independently of the transformer RMSNorm.
    constexpr float eps = std::numeric_limits<float>::epsilon();
    auto * r = ggml_mul(ctx0, ggml_rms_norm(ctx0, rows, eps), l.engram_lookup_norm);
    auto * kv = build_lora_mm(l.engram_kv, ggml_reshape_2d(ctx0, r, r->ne[0]*r->ne[1], n_tokens));
    kv = ggml_add(ctx0, ggml_reshape_3d(ctx0, kv, n_embd, hc + 1, n_tokens), l.engram_kv_b);
    auto * key = ggml_view_3d(ctx0, kv, n_embd, hc, n_tokens, kv->nb[1], kv->nb[2], 0);
    auto * val = ggml_view_3d(ctx0, kv, n_embd, 1, n_tokens, kv->nb[1], kv->nb[2], hc*kv->nb[1]);

    auto * dot = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, eps), ggml_rms_norm(ctx0, ggml_cont(ctx0, key), eps));
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, dot, l.engram_gate)), 1.0f/sqrtf(n_embd));
    auto * mag = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    auto * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    auto * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    auto * scale = ggml_add(ctx0, ggml_repeat_4d(ctx0, gate, n_embd, hc, n_tokens, 1), l.engram_hc_scale);
    auto * signal = ggml_mul(ctx0, ggml_rms_norm(ctx0, ggml_cont(ctx0, val), eps), l.engram_pre_gamma);
    return ggml_add(ctx0, x, ggml_mul(ctx0, scale, signal));
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_pool_mask(
        ggml_tensor * keys, ggml_tensor * x, ggml_tensor * qr, ggml_tensor * pos, int il) {
    const auto & l = model.layers[il];
    const int64_t d = hparams.indexer_head_size, heads = hparams.indexer_n_head;
    const int64_t k = model.kpool, np = inp->members->ne[1];
    auto rope = [&](ggml_tensor * t, ggml_tensor * p) {
        auto * front = ggml_view_3d(ctx0, t, d - n_rot, t->ne[1], t->ne[2], t->nb[1], t->nb[2], 0);
        auto * back = ggml_view_3d(ctx0, t, n_rot, t->ne[1], t->ne[2], t->nb[1], t->nb[2], (d - n_rot)*t->nb[0]);
        back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), p, nullptr, n_rot, rope_type, n_ctx_orig,
                             freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
    };

    auto * rows = ggml_get_rows(ctx0, keys, ggml_reshape_1d(ctx0, inp->members, np*k));
    ggml_tensor * pooled;
    if (moe_slots && d == 128 && k == 4 && rows->type == GGML_TYPE_F32 &&
        l.indexer_compressor_ape->type == GGML_TYPE_F32 && ggml_is_contiguous(l.indexer_compressor_ape)) {
        ggml_tensor * args[] = {rows, l.indexer_compressor_ape};
        pooled = ggml_custom_4d(ctx0, GGML_TYPE_F32, d, np, 1, 1, args, 2,
                [](ggml_tensor * dst, int, int, void *) {
                    const auto * rows = (const float *) dst->src[0]->data;
                    const auto * bias = (const float *) dst->src[1]->data;
                    for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
                        const auto * v = rows + i/128*1024 + i%128;
                        float p[4], total = 0, result = 0;
                        for (int j = 0; j < 4; ++j) p[j] = v[256*j + 128] + bias[128*j + i%128];
                        const float peak = *std::max_element(p, p+4);
                        for (auto & x : p) {
                            x = std::exp(x - peak);
                            total += x;
                        }
                        for (int j = 0; j < 4; ++j) result += (p[j]/total)*v[256*j];
                        ((float *) dst->data)[i] = result;
                    }
                }, 1, nullptr);
        pooled->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_POOL4;
    } else {
        auto * pv = ggml_view_3d(ctx0, rows, d, k, np, rows->nb[1], k*rows->nb[1], 0);
        auto * pg = ggml_view_3d(ctx0, rows, d, k, np, rows->nb[1], k*rows->nb[1], d*rows->nb[0]);
        auto * logits = ggml_add(ctx0, pg, l.indexer_compressor_ape);
        logits = ggml_cont(ctx0, ggml_permute(ctx0, logits, 1, 0, 2, 3));
        auto * probs = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, logits, k, d*np));
        pv = ggml_cont(ctx0, ggml_permute(ctx0, pv, 1, 0, 2, 3));
        pooled = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_reshape_3d(ctx0, probs, k, d, np), pv));
    }
    pooled = build_norm(ggml_reshape_2d(ctx0, pooled, d, np), l.indexer_compressor_norm, nullptr, LLM_NORM_RMS, il);
    pooled = rope(ggml_reshape_3d(ctx0, pooled, d, 1, np), inp->positions);
    auto * iq = rope(ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, qr), d, heads, n_tokens), pos);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(d*heads)));
    auto * scores = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, pooled, d, np), ggml_permute(ctx0, iq, 0, 2, 1, 3));
    if (moe_slots && heads == 16 && np % 256 == 0 && ggml_is_contiguous(scores) && ggml_is_contiguous(weights)) {
        // Reduce the 16 head planes directly, avoiding a full transposed copy and two intermediates.
        ggml_tensor * args[] = {scores, weights, inp->mask};
        scores = ggml_custom_4d(ctx0, GGML_TYPE_F32, np, n_tokens, 1, 1, args, 3,
                [](ggml_tensor * dst, int, int, void *) {
                    const auto * s = (const float *) dst->src[0]->data;
                    const auto * w = (const float *) dst->src[1]->data;
                    const auto * m = (const float *) dst->src[2]->data;
                    const int64_t n = ggml_nelements(dst);
                    for (int64_t i = 0; i < n; ++i) {
                        float sum = 0;
                        for (int h = 0; h < 16; ++h) sum += std::max(s[i + n*h], 0.0f)*w[16*(i/dst->ne[0]) + h];
                        ((float *) dst->data)[i] = sum + m[i];
                    }
                }, 1, nullptr);
        scores->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_INDEX16;
    } else {
        scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 2, 0, 3));
        scores = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, scores), ggml_reshape_3d(ctx0, weights, heads, 1, n_tokens)));
        scores = ggml_add(ctx0, ggml_reshape_2d(ctx0, scores, np, n_tokens), inp->mask);
    }

    // Keep the current group separately, even when fewer than four positions are visible.
    const int64_t count = hparams.indexer_top_k/k - 1;
    auto * top = ggml_top_k(ctx0, scores, count);
    auto * cells = ggml_get_rows(ctx0, inp->members, ggml_reshape_1d(ctx0, ggml_cont(ctx0, top), count*n_tokens));
    cells = ggml_concat(ctx0, ggml_reshape_2d(ctx0, cells, k*count, n_tokens), inp->tail, 0);
    return build_top_k_mask(attn->get_kq_mask(), cells);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_attention(ggml_tensor * x, ggml_tensor * pos, int il) {
    const auto & l = model.layers[il];
    const int64_t heads = hparams.n_head(il), dk = hparams.n_embd_head_k_mla(), rank = hparams.n_lora_kv;
    const bool swa = hparams.is_swa(il);
    auto rope = [&](ggml_tensor * t) {
        // For text all M-RoPE planes have the same position; keep the checkpoint's interleaved pairs.
        return ggml_rope_ext(ctx0, ggml_cont(ctx0, t), pos, nullptr, n_rot, rope_type, n_ctx_orig,
                             model.get_rope_freq_base(cparams, il), model.get_rope_freq_scale(cparams, il),
                             ext_factor, attn_factor, beta_fast, beta_slow);
    };
    auto * qr = build_norm(build_lora_mm(l.wq_a, x), l.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq_b, qr), dk, heads, n_tokens);
    auto * q0 = ggml_view_3d(ctx0, q, dk - n_rot, heads, n_tokens, q->nb[1], q->nb[2], 0);
    auto * qp = ggml_view_3d(ctx0, q, n_rot, heads, n_tokens, q->nb[1], q->nb[2], (dk - n_rot)*q->nb[0]);
    q0 = build_lora_mm(l.wk_b, ggml_permute(ctx0, q0, 0, 2, 1, 3));
    q = ggml_concat(ctx0, ggml_permute(ctx0, q0, 0, 2, 1, 3), rope(qp), 0);

    auto * kv = build_lora_mm(l.wkv_a_mqa, x);
    auto * latent = ggml_view_2d(ctx0, kv, rank, n_tokens, kv->nb[1], 0);
    auto * kp = ggml_view_3d(ctx0, kv, n_rot, 1, n_tokens, kv->nb[1], kv->nb[1], rank*kv->nb[0]);
    latent = build_norm(latent, l.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    auto * key = ggml_concat(ctx0, ggml_reshape_3d(ctx0, latent, rank, 1, n_tokens), rope(kp), 0);
    const auto * cache = swa ? attn->mctx->get_swa() : attn->mctx->get_base();
    if (!swa) {
        auto * ik = build_norm(build_lora_mm(l.indexer_attn_k, x), l.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
        auto * packed = ggml_concat(ctx0, build_lora_mm(l.indexer_compressor_value, ik),
                                         build_lora_mm(l.indexer_compressor_gate, ik), 0);
        key = ggml_concat(ctx0, key, ggml_reshape_3d(ctx0, packed, packed->ne[0], 1, n_tokens), 0);
    }
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, key, swa ? attn->get_k_idxs_swa() : attn->get_k_idxs(), il));

    auto * raw = cache->get_k(ctx0, il);
    const int64_t nk = cache->get_n_kv();
    auto * k = ggml_view_4d(ctx0, raw, rank + n_rot, 1, nk, 1, raw->nb[1], raw->nb[2], raw->nb[3], 0);
    auto * v = ggml_view_4d(ctx0, raw, rank, 1, nk, 1, raw->nb[1], raw->nb[2], raw->nb[3], 0);
    auto * mask = swa ? attn->get_kq_mask_swa() : attn->get_kq_mask();
    if (!swa && inp->members) {
        auto * keys = ggml_view_2d(ctx0, raw, 2*hparams.indexer_head_size, nk, raw->nb[2],
                                  ggml_row_size(raw->type, rank + n_rot));
        mask = build_pool_mask(keys, x, qr, pos, il);
    }
    const bool fuse_gate = moe_slots && cparams.flash_attn && n_tokens >= 256 && l.wv_b->ne[1] == 256;
    auto * out = build_attn_mha(q, k, v, nullptr, mask, l.attn_sinks, fuse_gate ? nullptr : l.wv_b, 1.0f/sqrtf(dk), il);
    auto * gate = build_lora_mm(l.wqkv_gate, x);
    if (fuse_gate) {
        // Read V directly in projection order and overwrite the gate with the token-major result.
        auto * latent = ggml_reshape_3d(ctx0, out, rank, heads, n_tokens);
        auto * values = ggml_mul_mat(ctx0, l.wv_b, ggml_permute(ctx0, latent, 0, 2, 1, 3));
        cb(values, "fattn_mla", il);
        out = ggml_custom_inplace(ctx0, gate, &values, 1, [](ggml_tensor * dst, int, int, void *) {
            const auto * v = (const float *) dst->src[1]->data;
            auto * g = (float *) dst->data;
            for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
                const auto row = i%dst->ne[0]/256*dst->ne[1] + i/dst->ne[0];
                g[i] = v[row*256 + i%256] * (1.0f/(1.0f + std::exp(-g[i])));
            }
        }, 1, nullptr);
        out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_GATE;
    } else {
        out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, gate));
    }
    return build_norm(build_lora_mm(l.wo, out), l.attn_post_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_latent_moe(ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    build_moe_lookahead(x, il + 1 < n_layer ? &model.layers[il + 1] : nullptr, il);
    auto * shared = build_ffn(x, l.ffn_up_shexp, nullptr, nullptr, l.ffn_gate_shexp, nullptr, nullptr,
                              l.ffn_down_shexp, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
    if (moe_slots && moe_decode_phase) les_parallel_ffn = shared;
    auto * logits = build_lora_mm(l.ffn_gate_inp, x);
    auto * latent = build_lora_mm(l.ffn_latent_down, x);
    auto * out = build_moe_ffn(latent, l.ffn_gate_inp,
            moe_decode_phase && l.ffn_up_exps_dec   ? l.ffn_up_exps_dec   : l.ffn_up_exps,
            moe_decode_phase && l.ffn_gate_exps_dec ? l.ffn_gate_exps_dec : l.ffn_gate_exps,
            moe_decode_phase && l.ffn_down_exps_dec ? l.ffn_down_exps_dec : l.ffn_down_exps,
            l.ffn_exp_probs_b, n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits);
    if (moe_slots && !moe_decode_phase) moe_slots->prefill_after(ctx0, gf, out, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, out));
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_flash::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_hy_v4_flash::graph::graph(const llama_model_hy_v4_flash & model, const llm_graph_params & params) :
        llm_graph_context(params), model(model) {
    attn = build_attn_inp_kv_iswa();
    const auto * cache = attn->mctx->get_base();
    inp = static_cast<inputs *>(res->add_input(std::make_unique<inputs>(model, cache)));
    if (cache->get_n_kv() > hparams.indexer_top_k) {
        const int64_t np = cache->get_n_kv()/model.kpool;
        inp->members   = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, model.kpool, np);
        inp->positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, np);
        inp->mask      = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, np, n_tokens);
        inp->tail      = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, model.kpool, n_tokens);
        ggml_set_input(inp->members);
        ggml_set_input(inp->positions);
        ggml_set_input(inp->mask);
        ggml_set_input(inp->tail);
    }
    auto * pos = build_inp_pos();
    auto * ids = build_inp_out_ids();
    const int64_t hc = hparams.dsv4_hc_mult;
    auto * x = build_inp_embd(model.tok_embd);
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    // Independent residual streams share one attention or FFN update with learned input and output gates.
    ggml_tensor * post = nullptr;
    const bool fuse_hc = moe_slots && hc == 4 && n_embd == 3072;
    auto mix_streams = [&](ggml_tensor * gates, ggml_tensor * update) {
        const int64_t nt = streams->ne[2];
        ggml_tensor * inputs[] = {streams, gates, update};
        auto * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, update ? hc : nt, update ? nt : 1, 1,
                inputs, update ? 3 : 2, [](ggml_tensor * dst, int, int, void *) {
                    const auto * x = (const float *) dst->src[0]->data;
                    const auto * g = (const float *) dst->src[1]->data;
                    const auto * u = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
                    auto * y = (float *) dst->data;
                    for (int64_t t = 0; t < dst->src[0]->ne[2]; ++t) {
                        for (int c = 0; c < 3072; ++c) {
                            float sum = 0;
                            for (int j = 0; j < 4; ++j) {
                                const auto i = (4*t+j)*3072 + c;
                                if (u) y[i] = x[i] + u[t*3072+c]*g[4*t+j];
                                else sum += x[i]*g[4*t+j];
                            }
                            if (!u) y[t*3072+c] = sum;
                        }
                    }
                }, 1, nullptr);
        out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_HC;
        return out;
    };
    auto read = [&](ggml_tensor * fn, ggml_tensor * scale, ggml_tensor * base) {
        const int64_t nt = streams->ne[2];
        auto * flat = ggml_reshape_2d(ctx0, streams, hc*n_embd, nt);
        auto * mix = build_lora_mm(fn, ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps));
        auto gates = [&](int i, float factor) {
            auto * m = ggml_view_2d(ctx0, mix, hc, nt, mix->nb[1], i*hc*mix->nb[0]);
            auto * s = ggml_view_1d(ctx0, scale, 1, i*scale->nb[0]);
            auto * b = ggml_view_1d(ctx0, base, hc, i*hc*base->nb[0]);
            auto * g = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, m, s), b));
            return ggml_scale_bias(ctx0, g, factor, model.hc_eps);
        };
        auto * pre = gates(0, 1.0f);
        if (mix->ne[0] == 2*hc) post = gates(1, model.hc_magnitude);
        if (fuse_hc) return mix_streams(pre, nullptr);
        ggml_tensor * sum = nullptr;
        for (int i = 0; i < hc; ++i) {
            auto * v = ggml_view_2d(ctx0, streams, n_embd, nt, streams->nb[2], i*streams->nb[1]);
            auto * w = ggml_view_2d(ctx0, pre, 1, nt, pre->nb[1], i*pre->nb[0]);
            auto * term = ggml_mul(ctx0, v, w);
            sum = sum ? ggml_add(ctx0, sum, term) : term;
        }
        return sum;
    };
    auto write = [&](ggml_tensor * update) {
        if (fuse_hc) {
            streams = mix_streams(post, update);
            return;
        }
        auto * u = ggml_reshape_3d(ctx0, update, n_embd, 1, n_tokens);
        u = ggml_repeat_4d(ctx0, u, n_embd, hc, n_tokens, 1);
        streams = ggml_add(ctx0, streams, ggml_mul(ctx0, u, ggml_reshape_3d(ctx0, post, 1, hc, n_tokens)));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if (hparams.is_ple(il)) {
            auto * rows = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, hparams.ple_n_heads, n_tokens);
            ggml_set_input(rows);
            inp->rows.push_back(rows);
            streams = build_engram(streams, rows, il);
        }
        x = read(l.hc_attn_fn, l.hc_attn_scale, l.hc_attn_base);
        x = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
        write(build_attention(x, pos, il));
        x = read(l.hc_ffn_fn, l.hc_ffn_scale, l.hc_ffn_base);
        x = build_norm(x, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        if (l.ffn_gate_inp) {
            x = build_latent_moe(x, il);
        } else {
            x = build_ffn(x, l.ffn_up, nullptr, nullptr, l.ffn_gate, nullptr, nullptr,
                          l.ffn_down, nullptr, nullptr, nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        write(build_norm(x, l.ffn_post_norm, nullptr, LLM_NORM_RMS, il));
        streams = build_cvec(streams, il);
        cb(streams, "l_out", il);
    }
    if (ids) {
        auto * flat = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, streams, n_embd*hc, n_tokens), ids);
        streams = ggml_reshape_3d(ctx0, flat, n_embd, hc, flat->ne[1]);
    }
    x = read(model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    res->t_embd = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(res->t_embd, "result_norm", -1);
    res->t_logits = build_lora_mm(model.output, res->t_embd);
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}
