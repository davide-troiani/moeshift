# MoEShift

**Run LLMs larger than your Mac's memory.**

MoEShift is an SSD-streaming inference engine for Apple Silicon. It loads models experts on demand, leaving more memory available for your applications.

Run Qwen4-35B-A3B RCO-GSQ IQ3_XXS at **36 tok/s** with just **3.43GB peak RAM** on M5 Pro. In our tests, MoEShift was the fastest inference engine that used the least amount of RAM, compared to Splash.

![Qwen4-35B-A3B GSQ-RCO IQ3_XXS writing a story about a self-aware coffee machine in OpenCode](assets/moeshift-opencode-demo.gif)

*Qwen4-35B-A3B RCO-GSQ IQ3_XXS in OpenCode*

## Tests and benchmarks

### Qwen4-35B-A3B on a 24 GB M5 Pro

With the model loaded, MoEShift streamed the first token in **1.33 s** and
finished a 256-token reply in **7.10 s**. The test used the IQ3_XXS model
in the demo, with no prompt cache or speculative decoding.

| Input tokens | Time to first token (TTFT) | Generation | Processing | Peak worker RAM |
|---:|---:|---:|---:|
| 521–523 | **1.33 s** | **36.03 tok/s** | **737 tok/s** | **3.43 GB** |

Speeds and latencies are medians of three requests.

### From launch to the first complete reply

MoEShift streamed Qwen4's experts from SSD, keeping the inference worker's
peak memory at **3.41 GB** through the first reply.
Both Macs had an **M5 Pro with a 20-core GPU** and the model files on disk.
Each fresh server received **522 input tokens** and generated **256 tokens**.

| Engine |  Mac RAM | Qwen4 configuration | Peak memory | Launch to full reply |
|---|---:|---|---:|---:|
| **MoEShift** | 24 GB | GSQ-RCO IQ3_XXS | **3.41 GB**  | **13.31 s** |
| [Splash][splash] | 64 GB | MLX 4-bit + DFlash2 | 22.07 GB tracked allocations | 13.73 s |

MoEShift's median covers three launches (13.27–13.91 s). The 
Splash run loaded all the weights in RAM and took 11.42 s
to signal readiness and 2.31 s to answer.
[Test method and source data](benchmarks/README.md#qwen4-on-apple-silicon)

[splash]: https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-round2-m5-pro-mac-mini-bench/blob/main/results/fast_splash.json

## Quick start

You'll need an Apple Silicon Mac with at least **8 GB of RAM** and
[Homebrew](https://brew.sh/).

For the model in the demo, follow the [manual IQ3_XXS setup](configs/README.md#qwen4-iq3_xxs).
Allow **70 GB of SSD space** for the model files and prepared experts.
For a guided install, run the setup wizard below.

```sh
brew install davide-troiani/moeshift/moeshift
moeshift
```

Choose a model on first launch. MoEShift downloads it, prepares the files
and starts a localhost server that handles one inference request at a time.

| Setup wizard preset | Free SSD space | Model ID |
|---|---:|---|
| Qwen4-35B-A3B · UD-Q4_K_M | 56 GB | `qwen4-35b-a3b-q4-k-m` |
| Qwen 3.8 Flash Next (125B) | 120 GB | `qwen-3.8-flash-next-rco-gsq-iq3-xxs` |
| Inkling 2 Mini (26B) | 34 GB | `inkling-2-mini` |

In OpenCode or another OpenAI-compatible client, set the base URL to
`http://127.0.0.1:8080/v1` and select the model ID you configured.

## Configuration

To adjust memory use or conversation length, edit the JSON configuration and
restart MoEShift. [Configuration reference](configs/README.md)

All three wizard presets support SSD streaming. Other supported GGUF models can load directly
and have different memory requirements. [Supported models](docs/supported-architectures.md) ·
[Architecture](docs/architecture.md)

## Contributing

MoEShift is in alpha. If you hit a problem during setup or while using a model,
[open an issue](https://github.com/davide-troiani/moeshift/issues/new/choose).
For fixes and pull requests, see the [contributing guide](CONTRIBUTING.md).

### Share a result from your Mac

Running a Mac with less than 24 GB? Tell us which model you tried, what else
was open and how your Mac felt while it answered. Someone with the same Mac
could use that information before downloading the model.
[Run the benchmark](benchmarks/README.md) and
[share your result](https://github.com/davide-troiani/moeshift/issues/new?template=benchmark_result.yml).

## Credits and license

MoEShift builds on [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni),
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[ggml](https://github.com/ggml-org/ggml).

The models above use files published by
ISTA-DASLab ([Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
[Flash Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF))
and Unsloth ([Qwen4](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M),
[Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)).

Original Git history and copyright notices are retained. See [LICENSE](LICENSE)
and the bundled third-party licenses. Model weights retain their own licenses.
