# ANE Prefill (CoreML INT8) & Hot/Cold Co-Activation Expert Repacking

This document describes two orthogonal, opt-in optimizations for Apple Silicon Macs:

1. **ANE Prefill (`ggml-ane-prefill`)** — offloads dense prefill projections and fused FFN / MoE shared experts to the Apple Neural Engine (ANE) using **only Apple's public `CoreML.framework` API** (no private `_ANEClient` APIs).
2. **Hot/Cold Mixed-Precision & Co-Activation Expert Repacking (`moeshift-repack-hotcold`)** — shrinks and reorders MoEShift's per-layer `layer_XXX.bin` expert files so the active working set fits inside macOS's RAM page cache on 16–24 GB Macs, while keeping co-activated experts physically contiguous on disk.

Both features are **disabled by default** and fully backwards-compatible with existing MoEShift configs and GGUF shards.

---

## 1. ANE Prefill Architecture (`CoreML.framework`, INT8)

### Apple Silicon ANE Findings (Apple M4, macOS 27.3)

Validated with CoreML `MLComputePlan` and `coremltools 9.0`:

| Representation | ANE placement (`MLComputePlan`) | M4 throughput (`B=1024`, `[2048×12288]`) | Notes |
|---|---|---|---|
| `constexpr_blockwise_shift_scale` (INT8 block-32/64) | **CPU fallback** | ~1.7 TF/s | Do not use for ANE |
| Dynamic-weight `BatchedMatMul` | ANE | 1.4–4.4 TF/s | 2.3–5.4× slower than compiled weights |
| FP16 `mb.conv` 1×1 | **100% ANE** | ~11–12 TF/s | 2× RAM/disk footprint |
| **`constexpr_affine_dequantize` (per-channel INT8, `axis=0`) + `mb.conv` 1×1** | **100% ANE** | **12.78 TF/s (4.66× Metal MPS)** | Half size of FP16; matches Metal greedy output |

Additional hardware constraint discovered on M4:
- **`aned` active-model ceiling (~120–140 models/process)**: loading 180 simultaneous `MLModel` instances causes `aned` contention and prediction failures starting around the ~142nd model. Keeping total compiled models at **≤120** (e.g. `120` for 40-layer Qwen4-35B; `108` for 36-layer Qwen3-4B by skipping tiny GQA `attn_k`/`attn_v`) loads cleanly and fast (`~360 ms` warm reload on Qwen4).

### Runtime Design (`ggml/src/ggml-metal/ggml-ane-prefill.{h,mm}` & `ggml-metal-context.m`)

- **Ping-pong double-buffered tiling (`tile=1024`)**: overlaps CPU L1-tiled NEON `transpose_out(t-1)` and `transpose_in(t+1)` with asynchronous `ANE(t)` execution, cutting visible transpose overhead by ~3×.
- **Asynchronous fused MoE shared experts (`shexp_fused`)**: detects `ffn_shexp_gated-{il}` subgraphs, skips their redundant Metal nodes, and executes `sigmoid(sg(x)) * down(silu(gate(x)) * up(x))` on ANE in parallel with Metal `MUL_MAT_ID` + SSD `pread`. Uses a dedicated reusable scratch-buffer pool and GPU sync before copy-back at the join node to avoid `ggml_gallocr` memory aliasing.
- **Fused dense SwiGLU FFN (`ffn_fused`)**: detects dense `down(swiglu(gate(x), up(x)))` subgraphs (Llama, Qwen3, Mistral, Gemma) and runs the entire FFN in a single ANE call without intermediate `d_ff` transfers.
- **Zero decode RAM penalty (`LLAMA_ANE_RELEASE_ON_DECODE=1`, default)**: releases loaded `MLModel` instances asynchronously upon entering decode (`max_batch <= 8`), returning 100% of RAM to the macOS page cache; reloads on demand (`~360 ms` cached) at the next long prefill.
- **Fanless thermal guard (`LLAMA_ANE_THERMAL_GUARD=1`, opt-in)**: checks `NSProcessInfo.processInfo.thermalState` (cached every 500 ms); runs ANE when `thermalState == 0` (Nominal) and automatically falls back to Metal if `thermalState >= 1` so CPU+GPU+NPU do not contend on a fanless thermal budget.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LLAMA_ANE_PREFILL_DIR` | *(unset)* | Path to directory containing `manifest.json` and `.mlmodelc` bundles. Enables ANE prefill. |
| `LLAMA_ANE_MIN_TOKENS` | `256` | Minimum batch size `N` to route to ANE. |
| `LLAMA_ANE_RELEASE_ON_DECODE` | `1` | Asynchronously release `MLModel` handles on decode to preserve macOS page cache. |
| `LLAMA_ANE_THERMAL_GUARD` | `0` | Set to `1` on fanless Macs to fall back to Metal when `thermalState >= 1`. |
| `LLAMA_ANE_NO_SHEXP` | `0` | Set to `1` to disable asynchronous MoE `shexp_fused`. |
| `LLAMA_ANE_VERBOSE` | `0` | Set to `1` to log per-subgraph timings and load/release events to `stderr`. |

---

## 2. Hot/Cold Mixed-Precision & Co-Activation Expert Repacking

### Motivation

On a 24 GB MacBook Air M4 running `Qwen4-35B-A3B UD-Q4_K_M`, the 40 active routed-expert layers occupy `18.76 GiB` (`19.28 GiB` with unused MTP layer 40), exceeding the ~13–14 GiB of free macOS page cache. Consequently, ~58% of long-prompt TTFT (`~20 s` out of `35 s`) is spent in SSD `pread`.

Profiling 17,440 layer-step routing records via `LLAMA_MOE_SWEEP` revealed strong routing skew:
- **The hottest 25% of experts capture 80.6% of all activations.**

*(Negative result worth noting: we also benchmarked per-layer partial `F_NOCACHE` (`layers 0..K-1` cached, `K..39` uncached) across `K = 22, 26, 30` to avoid cyclic LRU eviction. It consistently regressed decode by `-9%` (`9.66 → 8.78 tok/s`) and increased prefill `pread` by `+1–2.4 s` because it blocks hot Zipf experts in upper layers from staying in XNU's 2-queue UBC cache and disables kernel `cluster_read`. Keeping `LLAMA_MOE_F_NOCACHE=0` globally is strictly better.)*

### Solution

1. **Co-activation disk permutation (`layer_perms`)**:
   - `moeshift-repack-hotcold` reads a routing sweep (`LLAMA_MOE_SWEEP`), builds per-layer frequency and co-activation matrices, and greedily chains hot and co-activated experts into contiguous disk slots inside `layer_XXX.bin`.
   - The permutation map is stored under `"layer_perms"` in `experts/manifest.json`.
   - At model load (`src/llama-model.cpp`), `ffn_gate_inp` router rows are permuted identically in RAM (<2 ms across 40 layers). This is an **exact mathematical identity** — zero accuracy impact, zero changes to `llama-moe-slot.cpp`, and `readv_span` naturally coalesces adjacent co-activated experts.
2. **Boundary-preserving mixed precision + manifest `quant_type` override**:
   - `src/llama-moe-tensor-loader.cpp` now honors `quant_type` from `experts/manifest.json` even when the original GGUF shards store a higher quant, avoiding any duplication of the base GGUF files.
   - Keeping sensitive boundary layers untouched (`L00..L03` + `L36..L39` in original `IQ4_XS`/`Q5_K`/`Q6_K`) and re-quantizing middle layers (`L04..L35`) to `Q2_K` (`gate`/`up`) + `Q3_K` (`down`) shrinks active experts from **`18.76 GiB → 12.64 GiB`** (`-32.6%`), fitting inside the 24 GB Mac's RAM page cache and cutting prefill `pread` by `-44%` (`22.4 s → 12.5 s`).

---

## 3. Usage

### Build

```sh
cmake -B build -DGGML_METAL=ON
cmake --build build --target moeshift moeshift-repack-hotcold llama-bench -j 8
```

### Step 1: Export CoreML INT8 ANE bundles

```sh
# Works for both MoE (Qwen4-35B) and dense GGUFs (Qwen3-4B, Llama, Gemma, ...)
uv run --python 3.11 --with coremltools --with numpy --with pyyaml \
  python tools/moe/ane_prepare.py \
  --model /path/to/model-00001-of-00002.gguf \
  --out-dir /path/to/ane-prefill \
  --tile 1024 --workers 6
```

### Step 2: Capture routing trace & repack MoE experts (optional)

```sh
# 1. Run MoEShift briefly with LLAMA_MOE_SWEEP=/tmp/routing.sweep in moeshift.json env
# 2. Repack experts into a new directory (original experts/ and GGUF shards stay untouched):
./build/bin/moeshift-repack-hotcold \
  --in-dir  /path/to/experts \
  --out-dir /path/to/experts-hotcold \
  --sweep   /tmp/routing.sweep \
  --keep-head 4 --keep-tail 4 --mid-gu Q2_K --mid-down Q3_K --threads 8
```

### Step 3: Enable in `moeshift.json`

```json
"args": {
  "moe-experts": "/path/to/experts-hotcold"
},
"env": {
  "LLAMA_ANE_PREFILL_DIR": "/path/to/ane-prefill",
  "LLAMA_ANE_MIN_TOKENS": 256,
  "LLAMA_ANE_RELEASE_ON_DECODE": 1,
  "LLAMA_ANE_THERMAL_GUARD": 1
}
```

---

## 4. Benchmarks (MacBook Air M4, 24 GB, fanless, macOS 27.3)

All head-to-head runs were thermal-matched (`thermalState: 0 → 1`, AC power, 83% free memory, `temperature=0.0`, `cache_prompt=false`, identical prompts).

### A. Qwen4-35B-A3B (`UD-Q4_K_M`, MoEShift)

| Scenario | Metric | Official MoEShift (Metal) | ANE v2 only (`19.3 GiB`) | **Hot/Cold `12.6 GiB` + Co-Act + ANE v2** | Delta vs Official |
|---|---|---:|---:|---:|---:|
| **Warmup** | Latency | `5.28 s` | `5.03 s` | **`4.45 s`** | **`-15.7%`** |
| **Short · thinking off** (`116 → 192`) | TTFT | `3.02 s` | `2.93 s` | **`2.31 s`** | **`-23.5%`** |
| | Decode | `11.3 tok/s` | `11.4 tok/s` | **`12.7 tok/s`** | **`+12.3%`** |
| **Short · thinking on** (`115 → 1024`) | TTFT | `3.42 s` | `3.24 s` | **`2.41 s`** | **`-29.5%`** |
| | Decode | `11.1 tok/s` | `11.1 tok/s` | **`12.5 tok/s`** | **`+12.6%`** |
| **Long · thinking off** (`5334 → 192`) | TTFT | `34.90 s` (`153.0 t/s`) | `34.48 s` (`154.8 t/s`) | **`31.71 s` (`168.4 t/s`)** | **`-9.2%`** |
| | Decode | `9.9 tok/s` | `9.7 tok/s` | **`10.8 tok/s`** | **`+9.3%`** |
| **Long · thinking on** (`5333 → 1024`, warm) | TTFT | `39.18 s` (`138.0 t/s`) | `41.96 s` *(no guard)* | **`34.87 s` (`153.1 t/s`)** | **`-11.0%`** |
| | Decode | `9.4 tok/s` | `8.6 tok/s` | **`10.1 tok/s`** | **`+7.4%`** |
| **Total (4 scenarios)** | Wall time | `5m 22.9s` | `5m 36.1s` | **`4m 51.6s`** | **`-31.3 s` (-9.7%)** |

### B. Dense Model in RAM: Qwen3-4B (`Q4_K_M`, `llama-bench -b 2048 -ub 2048 -fa 1`)

With zero SSD bottleneck, the same CoreML INT8 ANE backend (`108` bundles: `attn_q`, `attn_output`, `ffn_fused`) delivers:

| Test | Metal only | **ANE Prefill (CoreML INT8)** | Speedup |
|---|---:|---:|---:|
| `pp1024` | `316.6 tok/s` | **`439.3 tok/s`** | **`1.39×`** |
| `pp2048` | `272.6 tok/s` | **`544.5 tok/s`** | **`2.00×`** |
| `pp4096` | `253.3 tok/s` | **`476.0 tok/s`** | **`1.88×`** |
| `tg128` (decode) | `31.8 tok/s` | **`35.3 tok/s`** | **`+11.1%`** *(GPU stays cool)* |
| Greedy output (48 tok) | Baseline | **Token-for-token identical** | **0 drift** |

---

## 5. Trade-offs & Limitations

- **ANE prefill alone on SSD-bound MoEs** yields modest gains (~4–5% end-to-end on 5K prompts) because ~58% of TTFT is NVMe `pread`. Its impact scales directly as I/O drops (up to `2.0×` on RAM-resident dense models).
- **One-time CoreML disk-cache warmup**: the first run after generating `.mlmodelc` bundles compiles them into macOS's on-disk ANE cache (~10 s for 120 bundles on Qwen4); subsequent loads take ~360 ms.
- **Mixed-precision middle layers (`Q2_K`/`Q3_K`)**: tested qualitatively on French/English/code technical synthesis with coherent outputs; for strict lossless equivalence, `moeshift-repack-hotcold` can be run with `--keep-head 40` (co-activation permutation only, zero re-quantization).
