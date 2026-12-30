# Basalt Nano · 0.12.0.4

**[Nano 0.12.0.4](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.4)** is a Linux source prerelease of [Basalt v0.12.0](https://github.com/jesdga95/basalt/commit/09a63c28966a905ba28752d74fd99a7ce970c961) for Zen 5 and a single RTX 5090. For text and images, start with the **[1M vision preset](docs/mistral5-nano-5090/nano-1m-vision.json)**. It keeps dynamic vision, streamed encoder weights and 1,048,576 positions with INT8 KV.

[Get started](docs/mistral5-nano-5090/setup.md) · [Weights](docs/mistral5-nano-5090/weights.md) · [Upgrade from 0.12.0.3](docs/mistral5-nano-5090/0.12.0.4.md#upgrade-from-01203) · [Measurements](docs/mistral5-nano-5090/0.12.0.4.md#what-to-expect) · [Credits](docs/mistral5-nano-5090/credits.md)

## Faster reads for fresh text prompts

On one RTX 5090 at 600 W, the 14,856-token benchmark prompt took **621.5 ms** to read, down from 1,284 ms with 0.12.0.3. That is **2.07× the prompt throughput**. The 59,331-token read changed by less than 0.1%.

The change applies to eligible text requests with INT8 KV, vision off and a context limit of 65,536 positions or less. It shares expert transfers across two or four prompt chunks using memory already available for the read. **The default 1M vision profile keeps its existing path.** The model pack, tokenizer and three configuration files are unchanged.

[When the optimization applies](docs/mistral5-nano-5090/0.12.0.4.md#when-it-applies) · [Check your engine version](docs/mistral5-nano-5090/0.12.0.4.md#check-your-engine-version) · [Build options](docs/mistral5-nano-5090/build.md) · [Release history](docs/mistral5-nano-5090/history.md)

## Working with Nano

- The 1M vision profile reads encoder weights in layers and can share an upload across images. You can reuse a retained image or select a crop using [`uuid_crop`](https://github.com/jesdga95/basalt/pull/4695).
- Long documents can reuse earlier text checkpoints. Unchanged cache segments can share RAM across checkpoints.
- Nano can keep expert weights between prompt chunks. The [router preparation work](https://github.com/jesdga95/basalt/pull/3678) runs alongside the 0.12 machinery for sharing GPU memory between prompts and generation.
- Streamed Chat Completions can report [per-token timings](https://github.com/jesdga95/basalt/pull/4693). [Responses](https://github.com/jesdga95/basalt/pull/4820) reports timings at completion.

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

- **[Original Mistral 5 Nano Preview](docs/models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](docs/mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. The single-card release tests used our [local conversion](docs/mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](docs/mistral5-nano-5090/weights.md#why-we-use-heretic).

## Quick start

This fork runs the [Basalt](https://github.com/jesdga95/basalt) web UI and OpenAI-compatible server on Linux x86-64. The test machine has 32 GiB of VRAM and 48 GiB of RAM. Check the [compiler and CUDA requirements](docs/mistral5-nano-5090/build.md#dependencies) before building. You need a separate Nano weight pack. Start in the [verified source directory](docs/mistral5-nano-5090/setup.md#1-get-the-source).

~~~bash
./build-nano
uv sync --locked
~~~

On another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. [Set an absolute model path and start the server](docs/mistral5-nano-5090/setup.md#4-start-a-local-server). Open the web UI at [127.0.0.1:18187](http://127.0.0.1:18187). Use `mistral-5-nano` at the `/v1` API base.

| Choose a profile | When to use it |
| --- | --- |
| [64K](docs/mistral5-nano-5090/nano-64k.json) | Short conversations and day-to-day coding. A smaller KV cache leaves room for more experts on the card. |
| [1M](docs/mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions. The larger checkpoint budget can save a second read of an unchanged prefix. |
| [1M vision](docs/mistral5-nano-5090/nano-1m-vision.json) | Dynamic vision and streamed encoder weights are enabled. |

The 1M vision preset uses INT8 KV. The two text presets retain FP8 KV. The [short-context comparison](docs/mistral5-nano-5090/0.12.0.4.md#what-to-expect) uses INT8 KV with vision off. All three use automatic expert placement, 15 workers and speculation level 4. **`"fit-max-tokens": true`** caps requested output at the remaining space. The prompt itself still has to fit. The two text profiles leave vision off. [Configure memory and worker counts](docs/mistral5-nano-5090/setup.md#3-choose-a-profile).

## Try the image session

Start the [1M vision profile](docs/mistral5-nano-5090/nano-1m-vision.json) or use `"kv": "int8"`, `"vision": "dynamic"` and `"vision-stream": true` in your local configuration and restart. Send [the original example JPEG from R10](https://raw.githubusercontent.com/slow4cyl/basalt-zen5-5090-nano/8b124a52fcf27164672e660a8cce5ee9a37dfb4a/docs/mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. JPEG crops use the oriented picture. PNG crops use the stored pixel grid. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](docs/mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](docs/mistral5-nano-5090/r9.md#stream-chat-timings)

## Accuracy and limits

The earlier R12 tests used a single RTX 5090. Streamed vision uses scaled FP16 for grids of at least 1,088 fitted cells and BF16 below that size. In those tests, four images passed the average agreement and relative error checks against FP32. This small set cannot establish accuracy on every chart, scan or photo. Sampled replies can vary even when fixed text scores match.

## Multi-GPU feedback

The target is **one RTX 5090**. Multiple GPUs remain unverified. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

<details>
<summary>Model guides and packs from upstream Basalt</summary>

The Nano helper builds Mistral 5 only. This [upstream model table](https://github.com/jesdga95/basalt/blob/09a63c28966a905ba28752d74fd99a7ce970c961/README.md#models) describes the wider source tree. See [the complete model index](docs/models/index.md) for details.

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

</details>

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic).

[slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork. See [contributors and original pull requests](docs/mistral5-nano-5090/credits.md), [R12 attributions for the source and assets](docs/mistral5-nano-5090/r12-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](LICENSE). The [model weights have separate terms](docs/mistral5-nano-5090/weights.md#licenses).
