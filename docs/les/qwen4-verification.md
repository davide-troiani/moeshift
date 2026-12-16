# Qwen4 verification on Metal

The worker skips the prediction block by default. To use it, explicitly set
`"spec-type": "draft-mtp"` in the model's `args`. This requires a Qwen4 GGUF
with the prediction block. With the Qwen4-35B-A3B IQ3_XXS SSD preset and
prefill and decode banks of 256 and 0, the worker logs
`Qwen4 IQ3_XXS draft-mtp n_max=2 (explicit)`. Image requests on this profile
use the target model alone. The draft context still takes memory.

The appended prediction layer proposes up to two tokens. Its vocabulary
projection covers common and recent token blocks. The target still scores
the full vocabulary and its sampler decides every emitted token. Verification
shares expert reads across up to three rows and uses temporary storage for
overflow routes. Metal records recurrent and convolution states after each
row so a rejected suffix can be discarded. The server shortens the window at
256-token boundaries to preserve the attention reduction order.

Batched verification requires enough space for temporary routes in the
packed bank and an enabled protected cache. Other layouts keep single-row
decode windows. Set `"spec-type": "none"` or omit the option to disable MTP.
