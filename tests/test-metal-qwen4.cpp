#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

struct comparison {
    ggml_tensor * reference;
    ggml_tensor * optimized;
    const char * name;
};

static bool test_qwen4(ggml_backend_t backend, int width) {
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    std::vector<comparison> tests;
    auto compare = [&](ggml_tensor * reference, ggml_tensor * optimized, const char * name) {
        ggml_set_output(reference);
        ggml_set_output(optimized);
        ggml_build_forward_expand(graph, reference);
        ggml_build_forward_expand(graph, optimized);
        tests.push_back({reference, optimized, name});
    };

    // The top-k cut can pass through four equal scores. Include a partial
    // sort block, a permuted cache, masked cells and ties between blocks.
    const int nt = 129;
    const int blocks = width/4;
    auto * dots = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, blocks, 4, nt);
    auto * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width);
    auto * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, blocks, nt);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, nt);
    auto * heads = ggml_cont(ctx, ggml_permute(ctx, ggml_relu(ctx, dots), 1, 0, 2, 3));
    auto * score = ggml_add(ctx, ggml_reshape_2d(ctx, ggml_sum_rows(ctx, heads), blocks, nt), bias);
    auto * expanded = ggml_get_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, score)), cells);
    expanded = ggml_add(ctx, ggml_cont(ctx, ggml_transpose(ctx, expanded)), ggml_cast(ctx, mask, GGML_TYPE_F32));
    ggml_tensor * inputs[] = {dots, cells, bias, mask};
    auto * fast = ggml_custom_4d(ctx, GGML_TYPE_F32, width, nt, 1, 1, inputs, 4, nullptr, 1, nullptr);
    fast->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_QSA4;
    compare(expanded, fast, "indexer");
    auto * top = ggml_top_k(ctx, expanded, 2051);
    top->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_QSA4;
    compare(ggml_top_k(ctx, expanded, 2051), top, "top_k");
    auto * selected = ggml_top_k(ctx, fast, 2051);
    selected->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_QSA4;
    compare(top, selected, "top_k_set");

    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, nt);
    auto * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, nt);
    auto * gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192);
    auto * streams = ggml_reshape_3d(ctx, x, 2048, 4, nt);
    auto * norm = ggml_rms_norm(ctx, streams, 1e-6f);
    auto * fused = ggml_mul(ctx, ggml_rms_norm(ctx, streams, 1e-6f), ggml_reshape_2d(ctx, gamma, 2048, 4));
    compare(ggml_mul(ctx, ggml_reshape_2d(ctx, norm, 8192, nt), gamma), fused, "hc_norm");

    auto * gated = ggml_mul(ctx, x, ggml_sigmoid(ctx, gate));
    auto row = [&](int i) { return ggml_view_2d(ctx, gated, 2048, nt, gated->nb[1], i*2048*sizeof(float)); };
    auto * mixed = ggml_cont(ctx, row(0));
    for (int i = 1; i < 4; ++i) mixed = ggml_add(ctx, mixed, row(i));
    ggml_tensor * hc[] = {x, gate};
    auto * mix = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, nt, 1, 1, hc, 2, nullptr, 1, nullptr);
    mix->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MIX4;
    compare(ggml_scale(ctx, mixed, 0.25f), mix, "hc");

    auto * up = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 8192);
    auto * lo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, nt);
    auto projection = [&](bool fuse) {
        ggml_tensor * src[] = { x, ggml_mul_mat(ctx, up, lo), lo };
        auto * y = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, nt, 1, 1, src, fuse ? 3 : 2, nullptr, 1, nullptr);
        y->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MIX4;
        return y;
    };
    compare(projection(false), projection(true), "hc_project");

    auto * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, nt);
    auto * inject = ggml_view_2d(ctx, packed, 4, nt, packed->nb[1], 256*sizeof(float));
    auto * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, 0.25f)), 2.0f);
    auto * repeat = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, mix, 2048, 1, nt), 2048, 4, nt, 1);
    auto * ref = ggml_add(ctx, streams, ggml_mul(ctx, repeat, ggml_reshape_3d(ctx, w, 1, 4, nt)));
    ggml_tensor * scatter[] = {streams, mix, inject};
    auto * combined = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, 4, nt, 1, scatter, 3, nullptr, 1, nullptr);
    combined->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_INJECT4;
    compare(ref, combined, "hc_inject");

    auto * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, nt);
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, nt);
    auto * weighted = ggml_mul(ctx, experts, weights);
    ggml_tensor * rows[8];
    for (int i = 0; i < 8; ++i) {
        rows[i] = ggml_view_2d(ctx, weighted, 2048, nt, weighted->nb[2], i*weighted->nb[1]);
        ggml_build_forward_expand(graph, rows[i]);
    }
    auto * sum = rows[0];
    for (int i = 1; i < 8; ++i) sum = ggml_add(ctx, sum, rows[i]);
    ggml_tensor * moe[] = {experts, weights};
    auto * reduced = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, nt, 1, 1, moe, 2, nullptr, 1, nullptr);
    reduced->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MOE8;
    compare(sum, reduced, "moe");

    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 16, nt);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 16, nt);
    auto * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, nt);
    auto * v = ggml_view_3d(ctx, qkv, 128, 32, nt, 128*sizeof(float), qkv->nb[1], 4096*sizeof(float));
    auto * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 32, nt);
    auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 32, nt);
    auto * s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128*128*32, 1, 1);
    auto * grouped = ggml_gated_delta_net(ctx, q, k, v, g, b, s);
    grouped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_GDN4;
    compare(ggml_gated_delta_net(ctx, q, k, v, g, b, s), grouped, "gdn");

    auto * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, nt, 16);
    auto * key = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 256, 2, width);
    auto * value = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 256, 2, width);
    auto attn = [&](ggml_tensor * a, ggml_tensor * c) {
        return ggml_flash_attn_ext(ctx, query, ggml_permute(ctx, a, 0, 2, 1, 3),
                ggml_permute(ctx, c, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    };
    auto * tiled_attn = attn(ggml_cast(ctx, key, GGML_TYPE_F16), ggml_cast(ctx, value, GGML_TYPE_F16));
    tiled_attn->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    compare(attn(key, value), tiled_attn, "attention");

    // Check both the single-token result and the in-place state update.
    constexpr int D = 128*128*32;
    auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
    auto first = [&](ggml_tensor * t) {
        return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], 1, t->nb[1], t->nb[2], 0);
    };
    auto * ref_step = ggml_gated_delta_net(ctx, first(q), first(k), first(v), first(g), first(b), s);
    ggml_tensor * step_in[] = {first(q), first(k), first(v), first(g), first(b), cache};
    auto * step = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 32, 1, 1, step_in, 6, nullptr, 1, nullptr);
    step->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_STEP;
    compare(ggml_view_1d(ctx, ref_step, 4096, 0), step, "gdn_step");
    tests.push_back({ggml_view_1d(ctx, ref_step, D, 4096*sizeof(float)), cache, "gdn_state"});

    auto * conv_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    auto * history = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 8192);
    auto * conv_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*8192, 1);
    auto * conv_in = ggml_concat(ctx, history, ggml_transpose(ctx, qkv), 0);
    ggml_tensor * conv_inputs[] = {qkv, conv_w, history, conv_state};
    auto * conv = ggml_custom_4d(ctx, GGML_TYPE_F32, 8192, nt, 1, 1, conv_inputs, 4, nullptr, 1, nullptr);
    conv->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_CONV;
    compare(ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, conv_w)), conv, "conv");
    auto * tail = ggml_view_2d(ctx, conv_in, 3, 8192, conv_in->nb[1], nt*sizeof(float));
    compare(ggml_cont(ctx, tail), conv_state, "conv_state");

    // A verification pass can start from an older snapshot, including a
    // slot that it subsequently overwrites. Compare each saved state and
    // each result with successive ordinary one-row operations.
    const int count = width == 3072 ? 3 : 2;
    auto * snapshots = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 3);
    auto * initial = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto slice = [&](ggml_tensor * t, int start, int n) {
        return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], t->nb[2]*start);
    };
    ggml_tensor * multi_in[] = {
        slice(q, 0, count), slice(k, 0, count), slice(v, 0, count),
        slice(g, 0, count), slice(b, 0, count), snapshots, initial,
    };
    auto * multi = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 32, count, 1, multi_in, 7, nullptr, 1, nullptr);
    multi->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_STEP;
    ggml_build_forward_expand(graph, multi);

    auto * tails = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*8192, 3);
    auto * prefix = ggml_view_2d(ctx, qkv, 8192, count, qkv->nb[1], 0);
    ggml_tensor * prefix_in[] = {prefix, conv_w, history, tails};
    auto * prefix_out = ggml_custom_4d(ctx, GGML_TYPE_F32, 8192, count, 1, 1, prefix_in, 4, nullptr, 1, nullptr);
    prefix_out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_CONV;
    compare(ggml_view_2d(ctx, conv, 8192, count, conv->nb[1], 0), prefix_out, "conv_prefix");
    auto * prev = s;
    for (int t = 0; t < count; ++t) {
        const int back = count - 1 - t;
        auto at = [&](ggml_tensor * x) { return slice(x, t, 1); };
        auto * one = ggml_gated_delta_net(ctx, at(q), at(k), at(v), at(g), at(b), prev);
        compare(ggml_view_1d(ctx, one, 4096, 0), at(multi), "gdn_verified_row");
        prev = ggml_view_3d(ctx, one, D, 1, 1, D*sizeof(float), D*sizeof(float), 4096*sizeof(float));
        compare(prev, ggml_view_1d(ctx, snapshots, D, back*snapshots->nb[1]), "gdn_rollback");
        auto * expected = ggml_view_2d(ctx, conv_in, 3, 8192, conv_in->nb[1], (t + 1)*sizeof(float));
        compare(ggml_cont(ctx, expected), ggml_view_1d(ctx, tails, 3*8192, back*tails->nb[1]), "conv_rollback");
    }

    auto * tile_w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 64, 256);
    auto * tile_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, nt);
    auto * tile_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, nt);
    auto * tiles = ggml_mul_mat_id(ctx, tile_w, tile_x, tile_ids);
    tiles->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    compare(ggml_mul_mat_id(ctx, tile_w, tile_x, tile_ids), tiles, "moe_tiles");

    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) throw std::runtime_error("Metal allocation failed");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1, 1);
    for (auto * t : {x, gate, q, k, qkv, g, b, s, query, key, value, dots, bias, mask, cells, experts, weights, gamma, packed, conv_w, history, tile_w, tile_x, up, lo}) {
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            float f = random(rng);
            if (t == q || t == k) f *= 0.1f;
            if (t == g) f = -std::abs(f);
            if (t == b) f = std::abs(f);
            if (t == dots && (i/blocks)%3 == 0) f = std::round(f);
            if (t == bias) f = i%blocks == 0 ? 1e9f : 0;
            if (t == mask) {
                f = i%width > 2200 + (i/width)*4 || i%7 == 0 ? -INFINITY : 0;
                if (width > 6144 && (i/width)%2 == 0) {
                    f = (i/width) && (i*37)%width < 2192 ? 0 : -INFINITY;
                }
            }
            data[i] = f;
        }
        if (t == cells) {
            std::vector<int32_t> indices(width);
            for (int i = 0; i < width; ++i) indices[i] = (i*37%width)/4;
            ggml_backend_tensor_set(t, indices.data(), 0, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<uint8_t> bytes(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, data.data(), bytes.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
    }

    std::vector<int32_t> routes(nt*8);
    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < 8; ++i) routes[t*8+i] = i < 3 ? i : 3 + (t*17+i)%251;
    }
    ggml_backend_tensor_set(tile_ids, routes.data(), 0, ggml_nbytes(tile_ids));
    std::vector<float> state(D);
    ggml_backend_tensor_get(s, state.data(), 0, ggml_nbytes(s));
    ggml_backend_tensor_set(cache, state.data(), 0, ggml_nbytes(s));
    const int32_t start = count - 1;
    ggml_backend_tensor_set(initial, &start, 0, sizeof(start));
    ggml_backend_tensor_set(snapshots, state.data(), start*snapshots->nb[1], ggml_nbytes(s));

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
    bool ok = true;
    for (const auto & t : tests) {
        if (ggml_nbytes(t.optimized) != ggml_nbytes(t.reference)) throw std::runtime_error("size mismatch");
        if (t.optimized == selected) {
            // TOP_K does not specify output order. Compare complete sets,
            // including the exact cells selected from ties at the cutoff.
            std::vector<int32_t> a(ggml_nelements(top)), b(a.size());
            ggml_backend_tensor_get(top, a.data(), 0, ggml_nbytes(top));
            ggml_backend_tensor_get(selected, b.data(), 0, ggml_nbytes(selected));
            for (size_t i = 0; i < a.size(); i += top->ne[0]) {
                std::sort(a.begin()+i, a.begin()+i+top->ne[0]);
                std::sort(b.begin()+i, b.begin()+i+top->ne[0]);
            }
            if (a != b) throw std::runtime_error("QSA selection mismatch");
            continue;
        }
        std::vector<float> expected(ggml_nbytes(t.reference)/sizeof(float)), result(expected.size());
        ggml_backend_tensor_get(t.reference, expected.data(), 0, ggml_nbytes(t.reference));
        ggml_backend_tensor_get(t.optimized, result.data(), 0, ggml_nbytes(t.optimized));
        size_t diff = 0;
        float max_diff = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (std::memcmp(&expected[i], &result[i], sizeof(float)) != 0) {
                if (!diff) std::fprintf(stderr, "%s mismatch at %zu: %.9g != %.9g\n", t.name, i, expected[i], result[i]);
                max_diff = std::max(max_diff, std::abs(expected[i] - result[i]));
                ++diff;
            }
        }
        std::printf("%s width=%d diff=%zu/%zu max=%.9g\n", t.name, width, diff, expected.size(), max_diff);
        ok = ok && diff == 0;
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

// Exercise both output partitions and an incomplete final 32-token panel.
static bool test_projection(ggml_backend_t backend, ggml_type type, int k, int m, bool uniform = false) {
    const int n = type == GGML_TYPE_Q8_0 && (m == 4096 || k == 512) ? 4097 : 1025;
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    const bool nano = m == 768;
    const bool routed = nano || m == 512 || k == 512;
    const int active = nano ? 10 : 8;
    const int experts = nano ? 512 : 256;
    auto * ids = routed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, active, n) : nullptr;
    auto * w = ggml_new_tensor_3d(ctx, type, k, m, routed ? experts : 1);
    auto * x = routed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, k == 512 || nano ? active : 1, n)
                      : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto project = [&]() { return routed ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x); };
    auto * reference = project();
    auto * split = project();
    split->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, split);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) throw std::runtime_error("Metal allocation failed");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> data;
    std::vector<uint8_t> bytes(w->nb[2]);
    if (routed) {
        // These blocks start with a half scale. Vary the
        // scale across experts so that a wrong expert index fails the test.
        for (auto & v : bytes) v = rng() & 255;
        for (int e = 0; e < experts; ++e) {
            const auto scale = ggml_fp32_to_fp16((e+1)*1e-5f);
            for (size_t j = 0; j < bytes.size(); j += ggml_type_size(type)) {
                std::memcpy(bytes.data()+j, &scale, sizeof(scale));
            }
            ggml_backend_tensor_set(w, bytes.data(), e*bytes.size(), bytes.size());
        }
        std::vector<int32_t> routes(n*active);
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < active; ++i) {
                routes[t*active+i] = uniform ? (t*active+i)%experts :
                        i < 2 ? experts-1-i : (t*17+i)%(experts-5);
            }
        }
        ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    } else {
        data.resize(ggml_nelements(w));
        for (auto & v : data) v = random(rng);
        ggml_quantize_chunk(type, data.data(), bytes.data(), 0, m, k, nullptr);
        ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    }
    data.resize(ggml_nelements(x));
    for (auto & v : data) v = random(rng);
    if (nano || k == 12288) {
        // Alternate all-zero columns with live ones in every 32-row panel.
        for (size_t i = 0; i < data.size(); i += 2) data[i] = 0;
    }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
    std::vector<float> expected(ggml_nelements(reference)), result(expected.size());
    ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
    ggml_backend_tensor_get(split, result.data(), 0, ggml_nbytes(split));
    const bool match = std::memcmp(expected.data(), result.data(), ggml_nbytes(reference)) == 0;
    std::printf("projection %s %dx%dx%d match=%d\n", ggml_type_name(type), k, m, n, match);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return match;
}

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    bool ok = true;
    for (int width : {3072, 4352, 6144, 12544, 65536, 67584, 78848}) ok &= test_qwen4(backend, width);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0}) {
        ok &= test_projection(backend, type, 4096, 2048);
    }
    ok &= test_projection(backend, GGML_TYPE_Q8_0, 2048, 4096);
    ok &= test_projection(backend, GGML_TYPE_Q8_0, 12288, 3072);
    ok &= test_projection(backend, GGML_TYPE_IQ3_XXS, 4096, 768);
    ok &= test_projection(backend, GGML_TYPE_IQ3_XXS, 4096, 768, true);
    ok &= test_projection(backend, GGML_TYPE_Q8_0, 8192, 260);
    ok &= test_projection(backend, GGML_TYPE_Q5_K, 2048, 12288);
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS}) {
        ok &= test_projection(backend, type, 2048, 512);
        ok &= test_projection(backend, type, 512, 2048);
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
