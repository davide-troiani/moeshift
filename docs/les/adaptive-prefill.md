# Adaptive prefill

MoEShift uses different expert-memory budgets for reading a prompt (prefill)
and generating a reply (decode). The [supported SSD architectures](../architecture.md#supported-llm-architectures)
use this path on Apple Silicon with Metal. Inference parallelism is fixed to one.

## Configuration

Edit the model configuration in `~/.config/moeshift/config.json`:

| Setting | Default | Effect |
|---|---:|---|
| `args.prefill-max-tokens` | `3072` | Maximum logical batch and physical microbatch size. Smaller batches reduce peak working memory. |
| `args.moe-prefill-bank` | `256` / `512` / `128` | Shared prefill slots for Qwen4 / Flash Next / Inkling. A larger bank can reduce SSD reads, using more memory. |
| `args.moe-decode-bank` | `0` | Shared expert slots retained during decode. Must be smaller than the prefill bank. Packed Qwen4 reuses the allocation for decode windows. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1` | Overlap prefill expert reads with computation. |

The three `args` entries also accept CLI overrides with the corresponding
`--` names. Runtime tuning is read from JSON, not inherited shell exports.
The presets use window 12 and prefetch depth 3. See
[protected decode cache](protected-decode-cache.md) for per-model slot counts.

## Execution and phase transitions

The server fills each batch with available prompt tokens up to the configured
limit. With SSD streaming, Inkling, NemoChonk and Qwen4-35B-A3B skip checkpoint splits
when the request sets `cache_prompt` to `false`. This avoids rereading experts
for short batches at the user boundary and the end of the prompt. Different
batch boundaries can change numerical rounding and the generated text, even
at temperature zero. Requests with prompt caching keep the configured
checkpoints. The shared prefill bank covers 256 experts
for Qwen4, 512 for Flash Next and NemoChonk, and 128 for Inkling 2 Mini.
A full NemoChonk Nano MXFP4_MOE expert layer occupies 1,632 MiB, above the
1,200 MiB staging limit. Prefill reads the selected experts into the bank.

Inkling groups adjacent experts from the packed file into a single vectored
read, writing each one straight into its slot. With the prefill pipeline
enabled, batches of at least 512 tokens start staging a full layer when at
least 75% of its experts are needed. A dense layer also starts the next read
while Metal computes. Sparse routing uses the bounded reads when there is no
staged read for the current layer. The Qwen profiles use full-layer reads
starting at 1,024 tokens. Packed Qwen4-35B-A3B alternates two layer buffers
so Metal can use a layer directly while the next one loads. With the
ordinary layout, Qwen4-35B-A3B copies disjoint experts from the staged
layer into their slots concurrently.

The tiled Metal Flash Attention kernel looks up Inkling's relative bias from
the projected table as it consumes each causal or sliding-window mask tile.
The [Inkling preset](../../configs/inkling-2-mini.json) uses a 3,072-token batch
limit to reuse each expert read across prompt tokens.

Before switching phases, the runtime synchronizes GPU work and drains expert
readers. It invalidates cached mappings and sets the active Metal buffer ranges
for the new phase. During decode, the unused shared-bank ranges are released;
the decode windows and protected cache stay active. Virtual
addresses stay reserved while discarded host pages become reusable by macOS.
The next prefill restores the shared-bank ranges before using them.

Expert execution uses the common Metal phase identifiers in
`ggml/src/ggml-metal/ggml-metal-impl.h`: `ALL` (0), `RESIDENT` (1), and
`MISSING` (2). The resident/missing path requires Metal placement. Predictions
schedule reads; the actual router determines which experts are computed.

In Inkling's single-token SSD decode, Metal fuses the L2 clipping of the
attention queries, keys and relative-position queries. It also fuses SiTU
within each expert phase, so the existing readiness dependency still gates
the missing experts. Unsupported tensor layouts use the ordinary operations.

Set `env.LLAMA_MOE_QUIET` to `0` for diagnostics such as `adaptive-batch`,
`adaptive phase=prefill/decode`, `phase-scratch`, and `protected-cache`.

The pipeline stages at most 1,200 MiB of expert data per layer; larger layers
use bounded slot reads instead.

## Code and verification

The server sets batch and bank budgets in `tools/server/server-les.cpp`.
`src/llama-moe-slot.cpp` handles phase transitions and expert readers;
`src/llama-context.cpp` coordinates the graph and phase scratch memory.

With tests enabled in the build:

```sh
cmake --build build --target moeshift test-les-active-ranges test-metal-moe-phases -j 8
ctest --test-dir build -R '^(test-les-active-ranges|test-metal-moe-phases)$' --output-on-failure
```

These checks cover Metal active-range shrink/restore and shared phase constants.
They are not end-to-end performance benchmarks; see the repository README for
measured inference results.
