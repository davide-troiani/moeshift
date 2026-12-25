# MoEShift

**Run LLMs larger than your Mac's memory.**

MoEShift is an SSD-streaming inference engine for Apple Silicon. It loads model experts on demand, leaving more memory available for your applications.

Run Qwen4-35B-A3B GSQ-RCO IQ3_XXS at **36 tok/s** with just **3.43 GB peak RAM** on M5 Pro.

![Qwen4-35B-A3B GSQ-RCO IQ3_XXS writing a story about a self-aware coffee machine in OpenCode](assets/moeshift-opencode-demo.gif)

*Qwen4-35B-A3B GSQ-RCO IQ3_XXS in OpenCode*

## MoEShift vs. other inference engines

**MoEShift achieved the fastest prefill and decode in both tests while using under 2.9 GB of RAM.** With comparable memory use, it decoded around 3× faster than [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge). It also decoded 29–33% faster than [Splash](https://github.com/incoai/splash) while using around a quarter of its RAM.

All tests ran on the same **24 GB Apple M4 Pro** with identical Qwen4-35B-A3B GSQ-RCO IQ3_XXS GGUF files. Each percentage shows the difference relative to MoEShift for the same prompt.

| Prompt | Engine | Prefill (tok/s) | Decode (tok/s) | Peak RAM |
|---|---|---:|---:|---:|
| 83 tokens | **MoEShift** | **64.68** | **40.10** | **2.79 GB** |
| 83 tokens | BigMoeOnEdge | 20.88 (−68%) | 13.31 (−67%) | 2.74 GB (−2%) |
| 83 tokens | BigMoeOnEdge (~8 GB) | 40.02 (−38%) | 27.49 (−31%) | 7.98 GB (+186%) |
| 83 tokens | Splash | 64.20 (−0.7%) | 31.12 (−22%) | 11.17 GB (+301%) |
| 6,071 tokens | **MoEShift** | **739.42** | **37.94** | **2.89 GB** |
| 6,071 tokens | BigMoeOnEdge | 268.43 (−64%) | 13.41 (−65%) | 2.88 GB (−0.1%) |
| 6,071 tokens | BigMoeOnEdge (~8 GB) | 317.64 (−57%) | 26.47 (−30%) | 8.34 GB (+189%) |
| 6,071 tokens | Splash | 738.79 (−0.1%) | 28.55 (−25%) | 11.17 GB (+287%) |

Test conditions:

- MoEShift 0.1.0-alpha.12, BigMoeOnEdge v0.57.1 and Splash 1.8.2.
- [Short prompt](benchmarks/short.json) and full [long prompt](benchmarks/long.json). One inference per configuration and prompt, run sequentially, with 512 generated tokens, temperature 0, thinking disabled and no prompt cache hits.
- MoEShift used its existing configuration with speculative decoding disabled. BigMoeOnEdge used `--auto --cache-ceil-mb 400` or `--cache-ceil-mb 6050` with context sizes of 2,048 and 8,192 for the short and long prompts respectively, and `--ubatch 2048` for the long prompt.
- Splash used `--max-memory 11G --max-context 8192` with its DFlash2 draft. It could not start the model with Metal memory budgets of 3, 8 or 10 GiB.
- Speeds come from each engine's request timings. Peak RAM is the inference process's lifetime `phys_footprint_peak` reported by macOS `footprint -p`, in decimal GB.

## Tests and benchmarks

### NemoChonk Nano 95B-A7B GSQ-RCO IQ3_S on a 24 GB M4 Pro

| Input tokens | Decode | Prefill | Peak RAM |
|---:|---:|---:|---:|
| [5,984](benchmarks/long.json) | **24.16 tok/s** | **525.91 tok/s** | **4.20 GB** |

### Qwen4-35B-A3B on a 24 GB M5 Pro

With the model loaded, MoEShift streamed the first token in **1.33 s** and
finished a 256-token reply in **7.10 s**. The test used the IQ3_XXS model
in the demo, with no prompt cache or speculative decoding.

| Input tokens | Time to first token (TTFT) | Generation | Processing | Peak worker RAM |
|---:|---:|---:|---:|---:|
| 521–523 | **1.38 s** | **46.08 tok/s** | **1.435 tok/s** | **3.43 GB** |

Speeds and latencies are medians of three requests.

More tests are available as GitHub issues (pay attention to the runtime version; more recent 
releases offer better performance overall).

## Quick start

You'll need an Apple Silicon Mac with at least **8 GB of RAM** and
[Homebrew](https://brew.sh/).

```sh
brew install davide-troiani/moeshift/moeshift
moeshift
```

Choose a model on first launch. The first preset uses the same Qwen4
quantization as the demo. MoEShift downloads the model, prepares the files and
starts a localhost server that handles one inference request at a time.

| Setup wizard preset | Free SSD space | Model ID |
|---|---:|---|
| Qwen4-35B-A3B · GSQ-RCO IQ3_XXS | 70 GB | `qwen4-35b-a3b-rco-gsq-iq3-xxs` |
| Qwen 3.8 Flash Next (125B) | 120 GB | `qwen-3.8-flash-next-rco-gsq-iq3-xxs` |
| Inkling 2 Mini (26B) | 34 GB | `inkling-2-mini` |
| Qwen4-35B-A3B · GSQ-RCO IQ3_XXS + Unsloth IQ4_NL n-gram table, 64K | 40 GB | `qwen4-35b-a3b-rco-gsq-iq3-xxs-unsloth-ple` |
| Qwen4-35B-A3B · same files, 96K context, prompt cache off | 40 GB (shared) | `qwen4-35b-a3b-rco-gsq-iq3-xxs-unsloth-ple` |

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

ISTA-DASLab publishes the [Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
and [Flash Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
GSQ-RCO quantizations used by the wizard.

Original Git history and copyright notices are retained. See [LICENSE](LICENSE)
and the bundled third-party licenses. Model weights retain their own licenses.
