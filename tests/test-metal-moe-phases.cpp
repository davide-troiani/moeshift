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
    ggml_build_forward_expand(graph, mapped);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> logits(256);
    for (int step = 0; step < 8; ++step) {
        for (int i = 0; i < 256; ++i) logits[i] = float((i*(13+step))%71);
        ggml_backend_tensor_set(scores, logits.data(), 0, ggml_nbytes(scores));
        if (ggml_backend_graph_compute(backend, reference) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal router computation failed");
        int32_t want[8], got[8];
        ggml_backend_tensor_get(sorted, want, 0, sizeof(want));
        ggml_backend_tensor_get(mapped, got, 0, sizeof(got));
        for (int i = 0; i < 8; ++i) if (want[i] != got[i]) throw std::runtime_error("router order changed");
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

int main() {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0})
    for (int rows : {1, 3}) for (int mask = 0; mask < 4; ++mask) {
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * weights = ggml_new_tensor_3d(ctx, type, 256, 4, 2);
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows);
        auto * plain_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows);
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
        std::vector<float> w(256*4*2), x(256*rows), result(8*rows), ready(8*rows), late(8*rows), reference(8*rows);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.1f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(float(i) * 0.2f);
        std::vector<uint8_t> quantized(ggml_nbytes(weights));
        ggml_quantize_chunk(type, w.data(), quantized.data(), 0, 8, 256, nullptr);
        std::vector<int32_t> slots(2*rows);
        for (int r=0; r<rows; ++r) for (int e=0; e<2; ++e)
            slots[2*r+e] = mask & (1<<e) ? -e-1 : e;
        std::vector<int32_t> unsigned_slots(2*rows);
        for (int i = 0; i < 2*rows; ++i) unsigned_slots[i] = i%2;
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
        for (int i=0; i<8*rows; ++i) {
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
    test_qwen4_decode(backend);
    test_qwen4_slot_storage(backend);
    test_qwen4_slots<1>(backend);
    test_qwen4_slots<2>(backend);
    test_qwen4_slots<3>(backend);
    ggml_backend_free(backend);
}
