# Basalt Nano · R12

## What this fork adds to Mistral 5 Nano

This release builds on [Basalt v0.11.0](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). Here are the main differences for a single RTX 5090 compared with the [upstream v0.12.0 source at `289f99ccad`](https://github.com/jesdga95/basalt/tree/289f99ccad42e3bc3ceda3f5424a7638d0bf1c32).

- **Images.** With `--vision-stream`, pictures in the same request can share a layer upload. Each picture uses BF16 or tiled FP16 according to its fitted size. On Linux, eligible reads can use two 35 MiB host buffers. [jemo19’s `uuid_crop`](https://github.com/jesdga95/basalt/pull/4695) selects a region from a retained image.
- **Client feedback.** [21stcaveman’s `timings_per_token`](https://github.com/jesdga95/basalt/pull/4693) reports progress in streamed Chat Completions. [MarrasFederico’s Responses support](https://github.com/jesdga95/basalt/pull/4820) includes final timings. The engine can report a reused prefix even on a short read.
- **Conversation reuse.** Checkpoints can share unchanged segments in RAM. On the 1M FP8 profile, an eligible 48K plain-text edit can resume at token 32,768.
- **Long prompts.** Chunks can share workspace and expert weights. Nano can prepare the [first routing kernel](https://github.com/jesdga95/basalt/pull/3678) before transfers begin, overlap 16-row scan steps with expert work and split attention scoring into smaller groups.
- **Expert placement.** Temporary GPU copies favor frequent misses. Eligible INT8 sessions through 64K can keep weights in place as the cache grows and fit a third prompt chunk.
- **Generation.** [aleka07’s merge](https://github.com/jesdga95/basalt/pull/5095) combines and normalizes CPU and GPU expert results in one kernel. Nano also distributes vocabulary rescoring across the 5090.
- **Speculation.** Nano can draw from four candidates per step, extend repeated records and edits, and check grammar before skipping a draft pass.
- **Zen 5.** Nano groups workers by shared L3 cache, uses AVX-512 for small expert jobs and [processes MXFP4 terms in pairs](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/e62c270bb1632334d83c10c89b7fd0b4b0243fb1). The Linux build helper offers optional GCC profiling and BOLT. Presets cover 64K text, 1M text and 1M vision.

[Source comparison and limits](docs/mistral5-nano-5090/vs-main.md) · [Contributors and original work](docs/mistral5-nano-5090/credits.md)

[**Download R12 source**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/basalt-zen5-5090-nano-0.11.0.12.tar.gz) · [Quick start](docs/mistral5-nano-5090/setup.md) · [Weights](docs/mistral5-nano-5090/weights.md) · [Results](docs/mistral5-nano-5090/r12-results.md) · [Credits](docs/mistral5-nano-5090/credits.md)

**Engram V3 is optional and off by default.** [Set up a separate Engram build](docs/mistral5-nano-5090/engram-v3.md) with your existing Nano pack. It keeps vision on and needs 94.64 GiB of extra data. The R12 performance results below use plain Heretic.

## What to expect

**R12 cuts the wait for new images.** A full detail page took 385 ms to encode, down from 959 ms on R11. Four fresh images in one API request took 0.64 seconds to count, down from 1.32 seconds. A repeated request that could reuse those images took about 25 ms on both builds.

| Same machine, same model | R11 | R12 |
| --- | ---: | ---: |
| One image, warm average | 423 ms | **215 ms** |
| Two or three images together, average per group | 1,198 ms | **476 ms** |
| Answers after encoding, six identical replies | 863 ms | 862 ms |
| Basalt conversation and prose | 474 tokens/s | 479 tokens/s |
| Sampled chat and writing | 518 tokens/s | 509 tokens/s |

Text speed was mixed. Fixed text took essentially the same time. All 20,210 text scores matched, and each run got all 16 document fields right. Some image calculations changed. The chart came closer to the full-precision reference, though individual rows still differed.

These timings compare **R12 with R11** on one EPYC 4585PX and RTX 5090 at a 600 W power limit, using [synthetic0x’s Heretic](docs/mistral5-nano-5090/weights.md#why-we-use-heretic), one slot, 1M FP8, streamed vision and no Engram. The comparison with upstream above covers source code only.

[Release notes](docs/mistral5-nano-5090/r12.md) · [Detailed measurements](docs/mistral5-nano-5090/r12-results.md) · [Request metrics](docs/mistral5-nano-5090/r12-requests.csv) · [Benchmark data](docs/mistral5-nano-5090/r12-comparison.json) · [Correctness checks](docs/mistral5-nano-5090/r12-checks.json)

[Full guide](docs/mistral5-nano-5090.md) · [Offline guide](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/basalt-nano-r12-guide.zip) · [Guide checksum](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/basalt-nano-r12-guide.zip.sha256) · [Source checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/SHA256SUMS) · [Release files](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.12)

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

- **[Original Mistral 5 Nano Preview](docs/models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](docs/mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. The performance tests use our [local conversion](docs/mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](docs/mistral5-nano-5090/weights.md#why-we-use-heretic).

### Nano Variants With and Without Engram V3

On the same 96 questions, **Stock Nano went from 94 to 95 correct** with Engram V3. Heretic went from 92 to **96**, and BreadChonk v4 from 93 to **95**. All three generated **13–14% fewer tokens per second** on longer answers with Engram. Each version had one run at maximum reasoning effort. These were R10 tests. [Try Engram with R12](docs/mistral5-nano-5090/engram-v3.md).

[**See the scores and trade-offs**](docs/mistral5-nano-5090/nano-quality.md) · [All 144 questions side by side](docs/mistral5-nano-5090/nano-quality/questions.md) · [How we scored them](docs/mistral5-nano-5090/nano-quality/method.md)

## Quick start

This fork runs the [Basalt](https://github.com/jesdga95/basalt) web UI and OpenAI-compatible server on Linux x86-64. The test machine has 32 GiB of VRAM and 48 GiB of RAM. Check the [compiler and CUDA requirements](docs/mistral5-nano-5090/build.md#dependencies) before building. You need a separate Nano weight pack. An existing R11 pack still works.

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.12 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

On another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. [Set an absolute model path and start the server](docs/mistral5-nano-5090/setup.md#4-start-a-local-server). Open the web UI at [127.0.0.1:18187](http://127.0.0.1:18187). Use `mistral-5-nano` at the `/v1` API base.

| Choose a profile | When to use it |
| --- | --- |
| [64K](docs/mistral5-nano-5090/nano-64k.json) | Short conversations and day-to-day coding. A smaller KV cache leaves room for more experts on the card. |
| [1M](docs/mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions. The larger checkpoint budget can save a second read of an unchanged prefix. |
| [1M vision](docs/mistral5-nano-5090/nano-1m-vision.json) | The measured image profile. Dynamic vision and streamed encoder weights are enabled. |

All three profiles use FP8 KV, automatic expert placement, 15 workers and speculation level 4. **`"fit-max-tokens": true`** caps requested output at the remaining space. The prompt itself still has to fit. The two text profiles leave vision off. [Configure memory and worker counts](docs/mistral5-nano-5090/setup.md#3-choose-a-profile).

## Try the image session

Start the [1M vision profile](docs/mistral5-nano-5090/nano-1m-vision.json) or enable `"vision": "dynamic"` and `"vision-stream": true` in your local configuration and restart. Send [the original example JPEG from R10](https://raw.githubusercontent.com/slow4cyl/basalt-zen5-5090-nano/8b124a52fcf27164672e660a8cce5ee9a37dfb4a/docs/mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. JPEG crops use the oriented picture. PNG crops use the stored pixel grid. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](docs/mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](docs/mistral5-nano-5090/r9.md#stream-chat-timings)

## Accuracy and limits

We tested a single RTX 5090. Streamed vision uses scaled FP16 for grids of at least 1,088 fitted cells and BF16 below that size. Four images passed the average agreement and relative error checks against FP32. This small set cannot establish accuracy on every chart, scan or photo. Sampled replies can vary even when fixed text scores match.

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

<details>
<summary>Model guides and packs from upstream Basalt</summary>

The Nano helper builds Mistral 5 only. This [upstream model table](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md#models) describes the wider source tree. See [the complete model index](docs/models/index.md) for details.

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

</details>

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic).

[slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork. See [contributors and original pull requests](docs/mistral5-nano-5090/credits.md), [attributions for the source and assets](docs/mistral5-nano-5090/r12-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](LICENSE). The [model weights have separate terms](docs/mistral5-nano-5090/weights.md#licenses).
