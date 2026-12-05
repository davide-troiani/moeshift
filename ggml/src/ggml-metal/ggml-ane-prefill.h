#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns true if LLAMA_ANE_PREFILL_DIR is configured and manifest loaded.
bool ggml_ane_prefill_enabled(void);
bool ggml_ane_prefill_thermal_ok(void);

// Minimum token count to trigger ANE prefill offload.
int64_t ggml_ane_prefill_min_tokens(void);

// Fast check whether a GGML_OP_MUL_MAT node can be offloaded to the ANE.
bool ggml_ane_prefill_can_run(const struct ggml_tensor * op);

// Fast check whether fused shared-expert ANE model exists for layer `il`.
bool ggml_ane_prefill_has_shexp(int layer);
bool ggml_ane_prefill_has_ffn(int layer);

// Synchronous fused dense SwiGLU FFN on ANE: y = down(silu(gate(x)) * up(x)).
bool ggml_ane_prefill_run_ffn(
    int layer,
    int64_t n_tokens,
    const float * x_f32,
    float * y_f32,
    double * out_ane_ms,
    double * out_xpose_ms);

// Ensure ANE MLModel instances are loaded (called before a prefill graph).
void ggml_ane_prefill_ensure_loaded(void);

// Release loaded MLModel instances asynchronously on decode to restore macOS page cache.
bool ggml_ane_prefill_has_loaded_models(void);
void ggml_ane_prefill_release_models_async(void);

// Execute Y[N, M] = X[N, K] * W[M, K]^T on ANE with double-buffered ping-pong tile pipelining.
bool ggml_ane_prefill_run(
    const struct ggml_tensor * op,
    const float * x_f32,
    float * y_f32,
    double * out_ane_ms,
    double * out_xpose_ms);

// Async fused shared-expert handle.
typedef struct ggml_ane_async_job * ggml_ane_async_job_t;

// Launch fused shared-expert (gate + silu + up + down + sigmoid gate) asynchronously on ANE.
// Returns opaque handle, or NULL on failure (caller falls back to Metal).
ggml_ane_async_job_t ggml_ane_prefill_start_shexp_async(
    int layer,
    int64_t n_tokens,
    const float * x_f32,
    float * y_f32);

// Wait for async shared-expert job to finish and free handle. Returns true on success.
bool ggml_ane_prefill_wait_shexp(
    ggml_ane_async_job_t job,
    double * out_wall_ms);

#ifdef __cplusplus
}
#endif
