# MoEShift

**Run a local language model that’s bigger than your Mac’s memory.**

On Apple Silicon, MoEShift keeps the full model on your SSD and reads the
parts it needs as it works. That leaves more memory for the editor, browser and
other apps you use alongside your local assistant.

Use MoEShift with OpenCode or another OpenAI-compatible client.

![Qwen 3.8 Flash Next answering in OpenCode on a Mac running MoEShift](assets/moeshift-opencode-demo.gif)

## Requirements

You need an Apple Silicon Mac (M-series) with at least **10 GB of RAM** and [Homebrew](https://brew.sh/).

| Model in the setup wizard | Free SSD space needed |
|---|---:|
| Qwen4-35B-A3B | 56 GB |
| Qwen 3.8 Flash Next (125B) | 120 GB |
| Inkling 2 Mini (26B) | 34 GB |

## Quick start

```sh
brew install davide-troiani/moeshift/moeshift
moeshift
```

On first launch, choose a model. MoEShift downloads it, prepares the files
and starts a localhost server that handles one inference request at a time.

Configure your coding agent or API client with the OpenAI-compatible base URL
`http://127.0.0.1:8080/v1` and the model ID for your preset.

| Model | Model ID |
|---|---|
| Qwen4-35B-A3B | `qwen4-35b-a3b-q4-k-m` |
| Flash Next (125B) | `qwen-3.8-flash-next-rco-gsq-iq3-xxs` |
| Inkling 2 Mini (26B) | `inkling-2-mini` |

## Tests and benchmarks

### Qwen4-35B-A3B on M4 Pro

The UD-Q4_K_M model ran on a Mac mini with 24 GB of unified memory, using SSD
streaming, 256 prefill slots and MTP disabled.

| Measurement | Short prompt | Long prompt |
|---|---:|---:|
| Input tokens | 83 | 6,071 |
| Total RAM occupied | **5.3GB** | **5.5GB** |
| Prompt processing | - | **339.63 tok/s** |
| Text generation | **20.00 tok/s** | **19.08 tok/s** |
| Wall time for a 512-token reply | 27.35 s | 47.65 s |

Each column shows the median of three runs after one warmup, with prompt caching
disabled. [Benchmark protocol](benchmarks/README.md)

Read independent benchmarks [here](https://github.com/davide-troiani/moeshift/issues).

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

The setup wizard uses model files published by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
and Unsloth ([Qwen4](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M),
[Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)).

Original Git history and copyright notices are retained. See [LICENSE](LICENSE)
and the bundled third-party licenses. Model weights retain their own licenses.
