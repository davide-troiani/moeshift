#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

// Feed identical scores, including ties, to the ordinary Metal sort and the
// single-token router. Reuse the graph to catch stale generations of IDs.
static void test_qwen4_decode(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * sorted = ggml_argsort_top_k(ctx, scores, 8);
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, sorted);
    auto * activation = ggml_silu(ctx, ggml_scale(ctx, scores, 0.25f));
    ggml_build_forward_expand(reference, activation);

    auto * selected = ggml_argsort_top_k(ctx, scores, 8);
    auto * mapped = ggml_map_custom2(ctx, selected, selected,
        [](ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * pred, int, int, void *) {
            for (int j = 0; j < 8; ++j) {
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
    std::vector<float> logits(256);
    for (int step = 0; step < 8; ++step) {
        for (int i = 0; i < 256; ++i) logits[i] = float((i*(13+step))%71 - 35);
        ggml_backend_tensor_set(scores, logits.data(), 0, ggml_nbytes(scores));
        if (ggml_backend_graph_compute(backend, reference) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal router computation failed");
        int32_t want[8], got[8];
        ggml_backend_tensor_get(sorted, want, 0, sizeof(want));
        ggml_backend_tensor_get(mapped, got, 0, sizeof(got));
        for (int i = 0; i < 8; ++i) if (want[i] != got[i]) throw std::runtime_error("router order changed");
        std::vector<float> act(256), ref(256);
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

static void test_qwen4_iq3(ggml_backend_t backend, int k, int m) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 1);
    auto * mapped = ggml_map_custom1(ctx.get(), ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int j = 0; j < 8; ++j) {
                int slot = ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = j % 2 ? -slot - 1 : slot;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_IQ3_S, k, m, 8);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, k == 512 ? 8 : 1, 1);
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
    auto * probs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    if (m == 2048) {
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
    // Random grids and signs, with finite half scales in every block.
    for (size_t i = 0; i < bytes.size(); i += ggml_type_size(weights->type)) bytes[i+1] = 0x20;
    std::vector<float> x(ggml_nelements(input)), got(m*8), expected(m*8);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(i*0.21f);
    int32_t selected[] = {7, 5, 3, 1, 6, 4, 2, 0};
    float scores[] = {0.01f, 0.15f, 0.07f, 0.19f, 0.09f, 0.10f, 0.21f, 0.18f};
    ggml_backend_tensor_set(probs, scores, 0, sizeof(scores));
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    ggml_backend_tensor_set(weights, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("IQ3_S expert computation failed");
    ggml_backend_tensor_get(sum, got.data(), 0, ggml_nbytes(sum));
    ggml_backend_tensor_get(plain, expected.data(), 0, ggml_nbytes(plain));
    if (got != expected) throw std::runtime_error("IQ3_S phase projections changed the Metal reduction");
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
    std::vector<float> input(k), expected(m), got(m);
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
    if (got != expected) throw std::runtime_error("four-row projection changed the Metal reduction");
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
    test_qwen4_decode(backend);
    test_qwen4_slot_storage(backend);
    test_qwen4_slots<1>(backend);
    test_qwen4_slots<2>(backend);
    test_qwen4_slots<3>(backend);
    test_qwen4_iq3(backend, 2048, 512);
    test_qwen4_iq3(backend, 512, 2048);
    ggml_backend_free(backend);
}
