# Adaptive prefill

MoEShift uses different expert-memory budgets for reading a prompt (prefill)
and generating a reply (decode). The [supported SSD architectures](../architecture.md#supported-llm-architectures)
use this path on Apple Silicon with Metal. Inference parallelism is fixed to one.

## Configuration

Edit the model configuration in `~/.config/moeshift/config.json`:

| Setting | Default | Effect |
|---|---:|---|
| `args.prefill-max-tokens` | `3072` | Maximum logical batch and physical microbatch size. Smaller batches reduce peak working memory. |
| `args.moe-prefill-bank` | `256` / `512` / `128` | Shared prefill slots for Qwen4 and MiniCPM-o / Flash Next, HY Flash and NemoChonk / Inkling. A larger bank can reduce SSD reads, using more memory. |
| `args.moe-decode-bank` | `0` | Shared expert slots retained during decode. Must be smaller than the prefill bank. Packed Qwen4 and MiniCPM-o reuse the allocation for decode windows. |
| `env.LLAMA_MOE_PREFILL_PIPELINE` | `1` | Overlap prefill expert reads with computation. |

The three `args` entries also accept CLI overrides with the corresponding
`--` names. Runtime tuning is read from JSON, not inherited shell exports.
The examples use window 12 (16 for HY Flash) and prefetch depth 3. See
[protected decode cache](protected-decode-cache.md) for per-model slot counts.

## Execution and phase transitions

The server fills each batch with available prompt tokens up to the configured
limit. With SSD streaming, HY Flash, Inkling, MiniCPM-o 5.5, NemoChonk and Qwen4-35B-A3B skip checkpoint splits
when the request sets `cache_prompt` to `false`. This avoids rereading experts
for short batches at the user boundary and the end of the prompt. Different
batch boundaries can change numerical rounding and the generated text, even
at temperature zero. Requests with prompt caching keep the configured
checkpoints. The shared prefill bank covers 256 experts
for Qwen4 and MiniCPM-o, 512 for Flash Next, HY Flash and NemoChonk, and 128 for Inkling 2 Mini.

[MiniCPM-o 5.5 Q8_0](../../configs/minicpm-o-5.5-q8.json) alternates two
816 MiB buffers. From 1,024 tokens, the first read overlaps attention and
subsequent reads overlap computation on the previous layer. On M4 Pro,
Metal and SME can split Q8_0 projections up to 8,192 tokens. The model
shares Qwen4's fused convolution, recurrent update, grouped attention and
eight-expert reduction. It retains the Qwen3.5 normalization, SiLU gate
and dense causal mask. Decode reuses the allocation for per-layer windows.

[HY4.1 Flash IQ2_XXS](../../configs/hy4.1-flash.json) uses one 1,215 MiB
buffer for its 41 packed layers. For batches of at least 1,024 tokens the
first read overlaps the dense layer. After each routed FFN, a scalar
dependency lets the SSD reader reuse the buffer during the next attention
layer. The next router waits for the read to finish before publishing IDs.
Shorter batches load only the selected experts.

On M4 Pro with shared storage and 512-bit SME, batches of 1,024–8,192
tokens can split the large attention projections and all three routed
projections between Metal and the CPU. SME handles complete 32-row tiles
from up to 64 busy experts. Metal handles the rest, including partial tiles.
Both use the same half inputs and FP32 accumulation order. The single expert
buffer leaves room for the temporary panels, which are released at decode.

In the F16 latent cache path, Metal groups 16 query heads for prefill batches
of at least 256 tokens. They share the same visible keys. The kernel skips
fully masked groups of eight keys and retains the 64-key softmax steps and
per-head sinks. Metal also applies the attention gate while reordering V,
mixes the four residual streams, and pools four indexer keys per group.
Pooling also runs during decode. For a multiple of 256 key groups, Metal
combines the 16 indexer score planes and the causal group mask in one pass.
The router still selects 16 experts per token. Metal clamps SwiGLU in place
and combines their outputs in router order.

NemoChonk Nano sizes each of its two prefill buffers for the largest of the
28 routed layers. Each buffer holds 1,632 MiB for MXFP4_MOE or 1,320 MiB
for the tested GSQ-RCO IQ3_S file. The latter mixes IQ3_S, IQ3_XXS, IQ2_S
and IQ2_XXS experts. The reader uses each layer's actual stride.
With the pipeline enabled, 512 prompt slots, zero retained slots and enough
space in the shared Metal allocation, prefill alternates the two buffers.
At 1,024 tokens or more the SSD reader loads the next routed layer
while Metal uses the current one. It skips dense layers. Shorter batches
read selected experts. The second region reuses space reserved for decode.
Setting `LLAMA_MOE_PREFILL_PIPELINE` to `0` keeps the single-bank reader.

On M4 Pro with shared storage and 512-bit SME, Nano batches of 1,024–8,192
tokens can split dense and routed IQ projections between Metal and the CPU.
Metal prepares the same half-precision inputs for both. SME accumulates in
FP32 and skips a column of a down projection only when all 32 activations
in the tile are zero. If no expert has 32 rows, Metal handles all routes.
The shared workspace is released at the start of streamed decode.

Metal skips the empty half of partial expert tiles, applies the F16 attention
mask while combining the indexer scores and shares keys and queries across
16 state rows in the recurrent update. For batches of 2,048–8,192 tokens,
builds with Accelerate can also split Q8_0 projections and the busiest MXFP4
experts. Different accumulation orders can change rounding and generated text.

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

### Qwen4-35B-A3B on Apple Silicon

On M4 Pro, large packed prefill batches (1,024 to 4,096 tokens) can split
projections between Metal and the CPU's Scalable Matrix Extension (SME).
Metal prepares half-precision operands using the same conversions as its
matrix kernel. The CPU accumulates in FP32, in the same order, and writes
disjoint output columns or complete 32-token tiles of busy experts. The
backend checks the device, vector width, storage and tensor layouts before
splitting the work. Other devices use Metal for the projections.

For Qwen4 sparse attention, the indexer selects 2,051 cells per query.
Long rows use a fixed-size histogram to find the cutoff one byte at a time.
The selection preserves the order of the original 1,024-cell runs when
resolving ties. Only membership matters when constructing the mask.
Above 65,536 cells the attention kernel continues to share keys and values
across the eight query heads of each KV head. It skips groups of eight
fully masked cells and retains the original 64-cell softmax steps.
The persistent K and V formats still come from the JSON configuration.

With the same batch size, additional context still increases the cost of
scanning scores and masks. To check for a sudden slowdown, compare adjacent
batches using the differences in token counts and elapsed times from
`prompt processing`. The logged tokens per second are cumulative.
See the [long-context check](../../benchmarks/README.md#qwen4-long-context-check).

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

The separate staging buffer is limited to 1,200 MiB per layer. Larger layers
use bounded slot reads unless they can stream directly into Metal memory.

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
