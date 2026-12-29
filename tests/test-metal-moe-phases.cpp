#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

// Feed identical scores, including ties, to the ordinary Metal sort and the
// single-token router. Reuse the graph to catch stale generations of IDs.
template<int experts, int used>
static void test_decode_router(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
    auto * sorted = ggml_argsort_top_k(ctx, scores, used);
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, sorted);
    auto * activation = ggml_silu(ctx, ggml_scale(ctx, scores, 0.25f));
    ggml_build_forward_expand(reference, activation);

    auto * selected = ggml_argsort_top_k(ctx, scores, used);
    auto * mapped = ggml_map_custom2(ctx, selected, selected,
        [](ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * pred, int, int, void *) {
            for (int j = 0; j < used; ++j) {
                int32_t id = ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = id == ((const int32_t *) pred->data)[j] ? id : -1;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * graph = ggml_new_graph(ctx);
    auto * fused = ggml_silu(ctx, ggml_scale(ctx, scores, 0.25f));
    ggml_build_forward_expand(graph, fused);
    ggml_build_forward_expand(graph, mapped);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> logits(experts);
    for (int step = 0; step < 8; ++step) {
        for (int i = 0; i < experts; ++i) logits[i] = float((i*(13+step))%71 - 35);
        if (experts == 512) logits[511-step] = 100;
        ggml_backend_tensor_set(scores, logits.data(), 0, ggml_nbytes(scores));
        if (ggml_backend_graph_compute(backend, reference) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal router computation failed");
        int32_t want[used], got[used];
        ggml_backend_tensor_get(sorted, want, 0, sizeof(want));
        ggml_backend_tensor_get(mapped, got, 0, sizeof(got));
        for (int i = 0; i < used; ++i) if (want[i] != got[i]) throw std::runtime_error("router order changed");
        std::vector<float> act(experts), ref(experts);
        ggml_backend_tensor_get(activation, ref.data(), 0, ggml_nbytes(activation));
        ggml_backend_tensor_get(fused, act.data(), 0, ggml_nbytes(fused));
        if (act != ref) throw std::runtime_error("scaled SiLU changed the decode activation");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// The CPU publishes mapped IDs while Metal can still write earlier router scratch.
static void test_qwen4_slot_storage(ggml_backend_t metal) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    if (!cpu) throw std::runtime_error("CPU backend is required");
    ggml_backend_t backends[] = {metal, cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 128, false, true));
    auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
    auto * scores = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
    ggml_set_output(scores); // Leave the eight gathered weights as the first reusable block.
    auto * ids = ggml_argsort_top_k(ctx.get(), scores, 8);
    auto * weights = ggml_get_rows(ctx.get(), ggml_reshape_2d(ctx.get(), scores, 1, 256), ids);
    auto * sum = ggml_sum_rows(ctx.get(), ggml_reshape_1d(ctx.get(), weights, 8));
    ggml_build_forward_expand(graph, sum);
    auto * slots = ggml_map_custom1(ctx.get(), ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int i = 0; i < 8; ++i) ((int32_t *) dst->data)[i] = ((const int32_t *) src->data)[i] % 21;
        }, 1, nullptr);
    slots->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    slots->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    ggml_build_forward_expand(graph, slots);
    ggml_backend_sched_set_tensor_backend(sched.get(), scores, metal);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) throw std::runtime_error("router allocation failed");
    if (ggml_backend_sched_get_tensor_backend(sched.get(), slots) != metal)
        throw std::runtime_error("slot mapping left the Metal decode graph");
    if (slots->data == weights->data) throw std::runtime_error("CPU slot IDs alias GPU routing weights");

    float logits[256];
    for (int i = 0; i < 256; ++i) logits[i] = float(i);
    ggml_backend_tensor_set(scores, logits, 0, sizeof(logits));
    if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("scheduled router computation failed");
    int32_t got[8];
    ggml_backend_tensor_get(slots, got, 0, sizeof(got));
    for (int i = 0; i < 8; ++i)
        if (got[i] != (255 - i) % 21) throw std::runtime_error("incorrect mapped slot");
}

// Both phases must read the same signed slot list. Leave a valid but
// incorrect list in graph storage so accidental reads there are detectable.
template<int rows>
static void test_qwen4_slots(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, rows);
    auto * mapped = ggml_map_custom1(ctx, ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int j = 0; j < 8*rows; ++j) {
                const int slot = 7 - ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = j % 2 ? -slot - 1 : slot;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 8);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
    auto * ready = ggml_mul_mat_id(ctx, weights, input, mapped);
    auto * late = ggml_mul_mat_id(ctx, weights, input, mapped);
    ready->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
    late->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
    auto * sum = ggml_add(ctx, ready, late);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> w(256*4*8), x(256*rows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(1 + i/256);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(1 + i/(256*4));
    ggml_backend_tensor_set(weights, w.data(), 0, ggml_nbytes(weights));
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    int32_t unused[8*rows] = {};
    ggml_backend_tensor_set(mapped, unused, 0, sizeof(unused));
    int32_t published[256];
    const int32_t * table = published;
    for (int step = 0; step < 16; ++step) {
        int32_t selected[8*rows];
        for (int j = 0; j < 8*rows; ++j) selected[j] = (j + step + 2*(j/8)) % 8;
        // Reuse the same graph with a changing snapshot of the resident slots.
        // On each step the odd columns must be filled only by the missing phase.
        if (step >= 8) {
            for (auto & slot : published) slot = -1;
            for (int j = 0; j < 8*rows; j += 2) published[selected[j]] = 7 - selected[j];
            mapped->op_params[8] = GGML_QWEN4_HITS;
            std::memcpy(mapped->op_params + 9, &table, sizeof(table));
        }
        ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Qwen4 slot computation failed");
        }
        float result[32*rows];
        ggml_backend_tensor_get(sum, result, 0, sizeof(result));
        ggml_backend_tensor_get(mapped, unused, 0, sizeof(unused));
        for (int i = 0; i < 32*rows; ++i) {
            if (unused[i/4] != 0 || result[i] != 256*(1 + i/32)*(8 - selected[i/4])) {
                throw std::runtime_error("Qwen4 slot list was stale or aliased graph storage");
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

template<int used = 8>
static void test_expert_projection(ggml_backend_t backend, ggml_type type, int k, int m) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, 1);
    auto * mapped = ggml_map_custom1(ctx.get(), ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int j = 0; j < used; ++j) {
                int slot = ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = j % 2 ? -slot - 1 : slot;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * weights = ggml_new_tensor_3d(ctx.get(), type, k, m, used);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, k == 512 || k == 4096 || used == 16 ? used : 1, 1);
    auto * ready = ggml_mul_mat_id(ctx.get(), weights, input, mapped);
    auto * late = ggml_mul_mat_id(ctx.get(), weights, input, mapped);
    ready->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
    late->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
    auto * sum = ggml_add(ctx.get(), ready, late);
    auto * plain = ggml_mul_mat_id(ctx.get(), weights, input, ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, sum);
    ggml_build_forward_expand(graph, plain);
    ggml_tensor * mix = nullptr;
    ggml_tensor * ref = nullptr;
    auto * probs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, used);
    if (m == 2048 || m == 1536) {
        ggml_tensor * split[] = {ready, probs, late};
        ggml_tensor * joined[] = {plain, probs};
        mix = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, m, 1, 1, 1, split, 3, nullptr, 1, nullptr);
        ref = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, m, 1, 1, 1, joined, 2, nullptr, 1, nullptr);
        for (auto * t : {mix, ref}) {
            t->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MOE8;
            ggml_build_forward_expand(graph, t);
        }
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<uint8_t> bytes(ggml_nbytes(weights));
    uint32_t seed = 42;
    for (auto & b : bytes) b = (seed = seed*1664525u + 1013904223u) >> 24;
    // Keep block scales finite for both quantizations.
    for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) {
        if (type == GGML_TYPE_MXFP4) bytes[i] = 120 + bytes[i]%8;
        else bytes[i+1] = 0x20;
    }
    std::vector<float> x(ggml_nelements(input)), got(m*used), expected(m*used);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(i*0.21f);
    int32_t selected[used];
    float scores[used];
    for (int j = 0; j < used; ++j) {
        selected[j] = (7 + 5*j)%used;
        scores[j] = (j+1)*0.01f;
    }
    ggml_backend_tensor_set(probs, scores, 0, sizeof(scores));
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    ggml_backend_tensor_set(weights, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("quantized expert computation failed");
    ggml_backend_tensor_get(sum, got.data(), 0, ggml_nbytes(sum));
    ggml_backend_tensor_get(plain, expected.data(), 0, ggml_nbytes(plain));
    if (got != expected) throw std::runtime_error("quantized phase projections changed the Metal reduction");
    if (mix) {
        got.resize(m);
        expected.resize(m);
        ggml_backend_tensor_get(mix, got.data(), 0, ggml_nbytes(mix));
        ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
        if (got != expected) throw std::runtime_error("the split expert sum changed the router order");
    }
    ggml_backend_buffer_free(buffer);
}

// Append a single-row router so the preceding nodes use the decode encoder.
static void add_decode_marker(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * ids) {
    auto * marker = ggml_map_custom1(ctx, ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            std::memcpy(dst->data, src->data, 8*sizeof(int32_t));
        }, 1, nullptr);
    marker->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    marker->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    ggml_build_forward_expand(graph, marker);
}

static void test_qwen4_projection(ggml_backend_t backend, ggml_type type, int k, int m) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * weights = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    auto * y = ggml_mul_mat(ctx.get(), weights, x);
    ggml_tensor * streams = nullptr;
    if (k == 256 && m == 8192) {
        streams = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m);
        ggml_tensor * src[] = {streams, y, x};
        y = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 2048, 1, 1, 1, src, 3, nullptr, 1, nullptr);
        y->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MIX4;
    }
    auto * ref = ggml_new_graph(ctx.get());
    auto * fast = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(ref, y);
    ggml_build_forward_expand(fast, y);
    add_decode_marker(ctx.get(), fast, ids);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<uint8_t> bytes(ggml_nbytes(weights));
    uint32_t seed = 42;
    for (auto & b : bytes) b = (seed = seed*1664525u + 1013904223u) >> 24;
    for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) {
        bytes[i+1] = 0x20;
        if (type == GGML_TYPE_Q5_K) bytes[i+3] = 0x20;
    }
    if (streams) {
        std::vector<float> data(m);
        for (int i = 0; i < m; ++i) data[i] = std::cos(i*0.17f);
        ggml_backend_tensor_set(streams, data.data(), 0, ggml_nbytes(streams));
    }
    std::vector<float> input(k), expected(ggml_nelements(y)), got(expected.size());
    for (int i = 0; i < k; ++i) input[i] = std::sin(i*0.33f);
    int32_t zero[8] = {};
    ggml_backend_tensor_set(ids, zero, 0, sizeof(zero));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(weights, bytes.data(), 0, bytes.size());
    if (ggml_backend_graph_compute(backend, ref) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("reference projection failed");
    ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
    if (ggml_backend_graph_compute(backend, fast) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("decode projection failed");
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
    if (got != expected) throw std::runtime_error("decode projection changed the Metal reduction");
    ggml_backend_buffer_free(buffer);
}

static void test_qwen4_attention(ggml_backend_t backend, int width) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * key = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 256, 2, width);
    auto * value = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 256, 2, width);
    auto * query = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 256, 1, 16);
    auto * mask = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, width);
    auto * result = ggml_flash_attn_ext(ctx.get(), query, ggml_permute(ctx.get(), key, 0, 2, 1, 3),
            ggml_permute(ctx.get(), value, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    auto * ref = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(ref, result);
    auto * fast = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(fast, result);
    add_decode_marker(ctx.get(), fast, ids);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<float> x(ggml_nelements(key));
    std::vector<uint8_t> bytes(ggml_nbytes(key));
    uint32_t seed = 42;
    for (auto * tensor : {key, value, query}) {
        for (auto & f : x) f = (int32_t)(seed = seed*1664525u + 1013904223u)/2147483648.f;
        if (tensor == query) ggml_backend_tensor_set(tensor, x.data(), 0, ggml_nbytes(tensor));
        else {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), bytes.data(), 0, 2*width, 256, nullptr);
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
    }
    int32_t zero[8] = {};
    ggml_backend_tensor_set(ids, zero, 0, sizeof(zero));
    std::vector<ggml_fp16_t> bias(width);
    std::vector<float> expected(4096), got(4096);
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < width; ++i) bias[i] = ggml_fp32_to_fp16(step && (i/(step == 1 ? 4 : 1))%3 ? -INFINITY : 0);
        ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
        if (ggml_backend_graph_compute(backend, ref) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("reference attention failed");
        ggml_backend_tensor_get(result, expected.data(), 0, ggml_nbytes(result));
        ggml_backend_tensor_memset(result, 0xff, 0, ggml_nbytes(result));
        if (ggml_backend_graph_compute(backend, fast) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("sparse attention failed");
        ggml_backend_tensor_get(result, got.data(), 0, ggml_nbytes(result));
        if (got != expected) throw std::runtime_error("sparse Q8_0 attention changed the Metal reduction");
    }
    ggml_backend_buffer_free(buffer);
}

// Full SME tiles, one partial tile per hot expert and nine-bit expert IDs.
static void test_hy_routed_prefill(ggml_backend_t backend) {
    constexpr int n = 1025, d = 1536, active = 16;
    ggml_context_ptr storage(ggml_init({1024*1024, nullptr, true}));
    auto * ctx = storage.get();
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, active, n);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, n);
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q1_0, d, d, 512);
    auto * y = ggml_mul_mat_id(ctx, w, x, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer) throw std::runtime_error("HY prefill allocation failed");
    std::vector<int32_t> routes(active*n);
    std::vector<float> input(d*n);
    std::vector<uint8_t> expert(w->nb[2]);
    std::mt19937 rng(31);
    for (int j = 0; j < active; ++j) {
        const int id = 511 - 31*j;
        for (int i = 0; i < n; ++i) routes[i*active + (i+j)%active] = id;
        for (auto & b : expert) b = rng();
        for (size_t i = 1; i < expert.size(); i += ggml_type_size(w->type)) expert[i] = 0x20;
        ggml_backend_tensor_set(w, expert.data(), id*w->nb[2], expert.size());
    }
    for (auto & f : input) f = std::uniform_real_distribution<float>(-1, 1)(rng);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    std::vector<float> ref(ggml_nelements(y)), got(ref.size());
    for (auto * output : {&ref, &got}) {
        if (output == &got) y->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
        ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("HY routed prefill failed");
        ggml_backend_tensor_get(y, output->data(), 0, ggml_nbytes(y));
    }
    if (got != ref) throw std::runtime_error("HY routed prefill changed the Metal reduction");
}

// Compare the prefill shortcuts with the ordinary Metal graph, including a
// partial four-token convolution tile and routes above the 8-bit boundary.
static void test_nemo_prefill(ggml_backend_t backend) {
    constexpr int nt = 65;
    ggml_context_ptr storage(ggml_init({4*1024*1024, nullptr, true}));
    auto * ctx = storage.get();
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> inputs;
    auto input = [&](int width, int rows, int planes = 1, ggml_type type = GGML_TYPE_F32) {
        auto * t = ggml_new_tensor_3d(ctx, type, width, rows, planes);
        inputs.push_back(t);
        return t;
    };
    struct pair { ggml_tensor * a; ggml_tensor * b; const char * name; bool exact; };
    std::vector<pair> cases;
    auto compare = [&](ggml_tensor * a, ggml_tensor * b, const char * name, bool exact = false) {
        ggml_build_forward_expand(graph, a);
        ggml_build_forward_expand(graph, b);
        cases.push_back({a, b, name, exact});
    };

    auto * routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, nt);
    auto * table = input(64, 64, 512, GGML_TYPE_MXFP4);
    auto * x = input(64, 1, nt);
    auto * tiled = ggml_mul_mat_id(ctx, table, x, routes);
    tiled->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    compare(ggml_mul_mat_id(ctx, table, x, routes), tiled, "Nemo tiled experts");

    auto * hy_routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, nt);
    auto * hy_tiles = ggml_mul_mat_id(ctx, table, x, hy_routes);
    hy_tiles->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    compare(ggml_mul_mat_id(ctx, table, x, hy_routes), hy_tiles, "HY tiled experts");

    auto * hy_gate = ggml_scale(ctx, input(1536, nt), 200.0f);
    auto * hy_up = ggml_scale(ctx, input(1536, nt), 200.0f);
    auto * hy_ref = ggml_swiglu_split(ctx, ggml_clamp(ctx, hy_gate, -INFINITY, 10), ggml_clamp(ctx, hy_up, -10, 10));
    auto * hy_act = ggml_custom_inplace(ctx, hy_gate, &hy_up, 1, nullptr, 1, nullptr);
    hy_act->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_SWIGLU;
    compare(hy_ref, hy_act, "HY clamped SwiGLU");

    auto * hy_scores = input(256, nt, 16);
    auto * hy_weights = input(16, 1, nt);
    auto * hy_mask = input(256, nt);
    auto * hy_heads = ggml_cont(ctx, ggml_permute(ctx, hy_scores, 1, 2, 0, 3));
    auto * hy_sum = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_relu(ctx, hy_heads), hy_weights));
    ggml_tensor * hy_parts[] = {hy_scores, hy_weights, hy_mask};
    auto * hy_index = ggml_custom_4d(ctx, GGML_TYPE_F32, 256, nt, 1, 1, hy_parts, 3, nullptr, 1, nullptr);
    hy_index->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_INDEX16;
    compare(ggml_add(ctx, ggml_reshape_2d(ctx, hy_sum, 256, nt), hy_mask), hy_index, "HY indexer");

    auto * hy_rows = input(256, 4, nt);
    auto * hy_bias = input(128, 4);
    auto hy_plane = [&](int offset) {
        return ggml_view_3d(ctx, hy_rows, 128, 4, nt, hy_rows->nb[1], hy_rows->nb[2], offset*sizeof(float));
    };
    auto * hy_logits = ggml_cont(ctx, ggml_permute(ctx, ggml_add(ctx, hy_plane(128), hy_bias), 1, 0, 2, 3));
    auto * hy_values = ggml_cont(ctx, ggml_permute(ctx, hy_plane(0), 1, 0, 2, 3));
    auto * hy_probs = ggml_soft_max(ctx, ggml_reshape_2d(ctx, hy_logits, 4, 128*nt));
    auto * pooled = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_reshape_3d(ctx, hy_probs, 4, 128, nt), hy_values));
    ggml_tensor * hy_pool_inputs[] = {hy_rows, hy_bias};
    auto * hy_pool = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, nt, 1, 1, hy_pool_inputs, 2, nullptr, 1, nullptr);
    hy_pool->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_POOL4;
    compare(pooled, hy_pool, "HY indexer pooling", true);

    auto * hy_streams = input(3072, 4, nt);
    auto * hy_gates = input(4, nt);
    auto * hy_update = input(3072, nt);
    ggml_tensor * hc_args[] = {hy_streams, hy_gates, hy_update};
    auto * hy_read = ggml_custom_4d(ctx, GGML_TYPE_F32, 3072, nt, 1, 1, hc_args, 2, nullptr, 1, nullptr);
    auto * hy_write = ggml_custom_4d(ctx, GGML_TYPE_F32, 3072, 4, nt, 1, hc_args, 3, nullptr, 1, nullptr);
    hy_read->op_params[GGML_MOE_PIPELINE_PARAM] = hy_write->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_HC;
    auto * gates = ggml_reshape_3d(ctx, hy_gates, 1, 4, nt);
    auto * terms = ggml_mul(ctx, hy_streams, gates);
    ggml_tensor * hy_mixed = nullptr;
    for (int j = 0; j < 4; ++j) {
        auto * term = ggml_view_2d(ctx, terms, 3072, nt, terms->nb[2], j*terms->nb[1]);
        hy_mixed = hy_mixed ? ggml_add(ctx, hy_mixed, term) : ggml_cont(ctx, term);
    }
    compare(hy_mixed, hy_read, "HY stream read", true);
    auto * repeated = ggml_repeat(ctx, ggml_reshape_3d(ctx, hy_update, 3072, 1, nt), hy_streams);
    compare(ggml_add(ctx, hy_streams, ggml_mul(ctx, repeated, gates)), hy_write, "HY stream write", true);

    auto * hy_v = input(256, nt, 32);
    auto * hy_g = ggml_scale(ctx, input(256*32, nt), 30.0f);
    auto * ordered = ggml_cont_2d(ctx, ggml_permute(ctx, hy_v, 0, 2, 1, 3), 256*32, nt);
    auto * gated = ggml_custom_inplace(ctx, hy_g, &hy_v, 1, nullptr, 1, nullptr);
    gated->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_GATE;
    compare(ggml_mul(ctx, ordered, ggml_sigmoid(ctx, hy_g)), gated, "HY attention gate", true);

    auto * hy_mask_kv = input(192, nt, 1, GGML_TYPE_F16);
    for (int nh : {32, 64}) {
        auto * query = ggml_permute(ctx, input(576, nh, nt), 0, 2, 1, 3);
        auto * kv = input(nh == 32 ? 832 : 576, 192, 1, GGML_TYPE_F16);
        auto * key = ggml_view_2d(ctx, kv, 576, 192, kv->nb[1], 0);
        auto * val = ggml_view_2d(ctx, kv, 512, 192, kv->nb[1], 0);
        auto * sinks = ggml_scale(ctx, input(nh, 1), 80.0f);
        auto attention = [&]() {
            auto * result = ggml_flash_attn_ext(ctx, query, key, val, hy_mask_kv, 1.0f/16, 0, 0);
            ggml_flash_attn_ext_add_sinks(result, sinks);
            return result;
        };
        auto * fast = attention();
        fast->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_PREFILL;
        compare(attention(), fast, "HY latent attention", true);
    }

    auto * scores = input(256, nt, 4);
    auto * weights = input(4, nt);
    auto * heads = ggml_cont(ctx, ggml_permute(ctx, scores, 2, 1, 0, 3));
    auto * ref = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_relu(ctx, heads), weights));
    auto * visible = input(256, nt, 1, GGML_TYPE_F16);
    ggml_tensor * parts[] = {scores, weights, visible};
    auto * index = ggml_custom_4d(ctx, GGML_TYPE_F32, 256, nt, 1, 1, parts, 3, nullptr, 1, nullptr);
    index->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_INDEX4;
    compare(ggml_add(ctx, ggml_cont(ctx, ggml_permute(ctx, ref, 2, 1, 0, 3)), ggml_cast(ctx, visible, GGML_TYPE_F32)),
            index, "Nemo indexer");

    auto * streams = input(3, 3072);
    auto * write = input(1, 3);
    auto * update = input(1, 3072);
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        auto * mix = input(3, 3, 1, type);
        ggml_tensor * hc[] = {streams, mix, write, update};
        auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, 3, 3072, 1, 1, hc, 4, nullptr, 1, nullptr);
        out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_WRITE;
        compare(ggml_add(ctx, ggml_mul_mat(ctx, mix, streams), ggml_mul_mat(ctx, write, update)), out, "Nemo stream write");
    }
    auto * read = input(3, 1);
    auto * sum = ggml_mul_mat(ctx, read, streams);
    sum->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_HC;
    compare(ggml_mul_mat(ctx, read, streams), sum, "Nemo stream read");

    auto * q = input(3072, nt);
    auto * k = input(9216, nt);
    auto * v = input(4608, nt);
    auto * filters = input(4, 16896);
    auto * history = input(3, 16896);
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 16896);
    auto * qkv = ggml_concat(ctx, ggml_concat(ctx, q, k, 0), v, 0);
    auto * seq = ggml_concat(ctx, history, ggml_transpose(ctx, qkv), 0);
    ggml_tensor * conv_inputs[] = {q, k, v, filters, history, state};
    auto * mixed = ggml_custom_4d(ctx, GGML_TYPE_F32, 16896, nt, 1, 1, conv_inputs, 6, nullptr, 1, nullptr);
    mixed->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_CONV;
    compare(ggml_silu(ctx, ggml_ssm_conv(ctx, seq, filters)), mixed, "Nemo convolution");
    compare(ggml_cont(ctx, ggml_view_2d(ctx, seq, 3, 16896, seq->nb[1], nt*sizeof(float))), state, "Nemo history");

    constexpr int steps = 3*nt, size = 128*128*24;
    auto * query = input(128, 24, steps);
    auto * key = input(128, 24, steps);
    auto * value = input(128, 24, steps);
    auto * beta = input(1, 24, steps);
    auto * gate = input(1, 24, steps);
    auto * initial = input(size, 1);
    auto * plain = ggml_gated_delta_net(ctx, query, key, value, gate, beta, initial);
    auto * cache = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    auto * q_last = ggml_cont(ctx, ggml_view_3d(ctx, query, 128, 24, nt, query->nb[1], 3*query->nb[2], 2*query->nb[2]));
    auto * g_first = ggml_cont(ctx, ggml_view_2d(ctx, gate, 24, nt, 3*gate->nb[2], 0));
    auto * v_narrow = ggml_cont(ctx, ggml_view_4d(ctx, value, 64, 24, 3, nt, value->nb[1], value->nb[2], 3*value->nb[2], 0));
    ggml_tensor * gdp_inputs[] = {q_last, key, v_narrow, g_first, beta, initial, cache};
    auto * gdp = ggml_custom_4d(ctx, GGML_TYPE_F32, 64*24, nt, 1, 1, gdp_inputs, 7, nullptr, 1, nullptr);
    gdp->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_GDP;
    compare(ggml_cont(ctx, ggml_view_3d(ctx, plain, 64, 24, nt, 128*sizeof(float), 3*plain->nb[1], 2*plain->nb[1])),
            gdp, "Nemo GDP values");
    compare(ggml_view_1d(ctx, plain, size, steps*plain->nb[1]), cache, "Nemo GDP state");

    auto * a = input(1536, 1536, 1, GGML_TYPE_Q8_0);
    auto * b = input(1536, 2049);
    auto * split = ggml_mul_mat(ctx, a, b);
    split->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_PROJECT;
    compare(ggml_mul_mat(ctx, a, b), split, "Nemo dense projection");

    auto * hy_q = input(1024, 8192, 1, GGML_TYPE_Q8_0);
    auto * hy_x = input(1024, 1025);
    auto * hy_split = ggml_mul_mat(ctx, hy_q, hy_x);
    hy_split->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_HY_PREFILL;
    compare(ggml_mul_mat(ctx, hy_q, hy_x), hy_split, "HY split projection", true);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer) throw std::runtime_error("Nemo prefill allocation failed");
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    for (auto * t : inputs) {
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            float f = dist(rng);
            if (t == hy_mask_kv) f = i%192 > i/192*3 || (i/8)%3 == 0 ? -INFINITY : 0;
            if (t == gate) f = (i/24)%3 == 0 ? -std::abs(f) : 0;
            if (t == beta) f = std::abs(f);
            if ((t == value && i%128 >= 64) || (t == initial && (i/128)%128 >= 64)) f = 0;
            data[i] = f;
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<uint8_t> bytes(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, data.data(), bytes.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
    }
    int32_t hy_ids[16*nt];
    for (int i = 0; i < 16*nt; ++i) hy_ids[i] = i%16 == 0 ? 511 : (i*37)%511;
    ggml_backend_tensor_set(hy_routes, hy_ids, 0, sizeof(hy_ids));
    int32_t ids[10*nt];
    for (int i = 0; i < 10*nt; ++i) ids[i] = i%10 == 0 ? 511 : (i*37)%511;
    ggml_backend_tensor_set(routes, ids, 0, sizeof(ids));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("Nemo prefill failed");
    for (const auto & test : cases) {
        std::vector<float> want(ggml_nelements(test.a)), got(ggml_nelements(test.b));
        ggml_backend_tensor_get(test.a, want.data(), 0, ggml_nbytes(test.a));
        ggml_backend_tensor_get(test.b, got.data(), 0, ggml_nbytes(test.b));
        if (want.size() != got.size()) throw std::runtime_error(test.name);
        if (test.exact && want != got) throw std::runtime_error(test.name);
        for (size_t i = 0; i < want.size(); ++i) {
            if (!(std::abs(want[i]-got[i]) <= 1e-5f)) throw std::runtime_error(test.name);
        }
    }
}

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4})
    for (int rows : {1, 3}) for (int mask = 0; mask < 4; ++mask) {
        const int experts = type == GGML_TYPE_MXFP4 ? 10 : 2;
        const int outputs = 4*experts*rows;
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * weights = ggml_new_tensor_3d(ctx, type, 256, 4, experts);
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, rows);
        auto * plain_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, rows);
        auto * plain = ggml_mul_mat_id(ctx, weights, input, plain_ids);
        auto * resident = ggml_mul_mat_id(ctx, weights, input, ids);
        auto * missing = ggml_mul_mat_id(ctx, weights, input, ids);
        resident->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
        missing->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
        auto * sum = ggml_add(ctx, resident, missing);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        ggml_build_forward_expand(graph, plain);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> w(256*4*experts), x(256*rows), result(outputs), ready(outputs), late(outputs), reference(outputs);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.1f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(float(i) * 0.2f);
        std::vector<uint8_t> quantized(ggml_nbytes(weights));
        ggml_quantize_chunk(type, w.data(), quantized.data(), 0, 4*experts, 256, nullptr);
        std::vector<int32_t> slots(experts*rows);
        for (int r=0; r<rows; ++r) for (int e=0; e<experts; ++e)
            slots[experts*r+e] = mask & (1<<(e%2)) ? -e-1 : e;
        std::vector<int32_t> unsigned_slots(experts*rows);
        for (int i = 0; i < experts*rows; ++i) unsigned_slots[i] = i%experts;
        ggml_backend_tensor_set(plain_ids, unsigned_slots.data(), 0, ggml_nbytes(plain_ids));
        ggml_backend_tensor_set(weights, quantized.data(), 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, slots.data(), 0, ggml_nbytes(ids));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal phase computation failed");
        ggml_backend_tensor_get(sum, result.data(), 0, ggml_nbytes(sum));
        ggml_backend_tensor_get(resident, ready.data(), 0, ggml_nbytes(resident));
        ggml_backend_tensor_get(missing, late.data(), 0, ggml_nbytes(missing));
        ggml_backend_tensor_get(plain, reference.data(), 0, ggml_nbytes(plain));
        for (int i=0; i<outputs; ++i) {
            const float expected = reference[i];
            const bool pending = slots[i/4]<0;
            if (!(std::abs(result[i]-expected)<=1e-4f) ||
                !(std::abs(ready[i]-(pending?0:expected))<=1e-4f) ||
                !(std::abs(late[i]-(pending?expected:0))<=1e-4f))
                throw std::runtime_error("resident/missing phase selection changed the expert result");
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    for (int width : {256, 4096, 6144, 6656}) test_qwen4_attention(backend, width);
    for (auto type : {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K}) {
        test_qwen4_projection(backend, type, 2048, 12288);
        test_qwen4_projection(backend, type, 4096, 2048);
    }
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        test_qwen4_projection(backend, type, 3072, 9216);
    }
    test_decode_router<256, 8>(backend);
    test_decode_router<512, 10>(backend);
    test_decode_router<512, 16>(backend);
    for (auto type : {GGML_TYPE_Q1_0, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        test_expert_projection<16>(backend, type, 1536, 1536);
    }
    test_nemo_prefill(backend);
    test_hy_routed_prefill(backend);
    for (int k : {768, 1536, 3072, 4096}) test_qwen4_projection(backend, GGML_TYPE_Q8_0, k, 3072);
    test_qwen4_slot_storage(backend);
    test_qwen4_slots<1>(backend);
    test_qwen4_slots<2>(backend);
    test_qwen4_slots<3>(backend);
    test_qwen4_projection(backend, GGML_TYPE_Q8_0, 8192, 260);
    test_qwen4_projection(backend, GGML_TYPE_Q8_0, 256, 8192);
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S}) {
        test_expert_projection(backend, type, 2048, 512);
        test_expert_projection(backend, type, 512, 2048);
    }
    for (auto type : {GGML_TYPE_MXFP4, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XXS}) {
        test_expert_projection(backend, type, 768, 4096);
        test_expert_projection(backend, type, 4096, 768);
    }
    ggml_backend_free(backend);
}
