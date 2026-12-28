<picture>
  <source media="(max-width: 700px)" srcset="docs/mistral5-nano-5090/images/r9-mobile.jpg">
  <img src="docs/mistral5-nano-5090/images/r9-desktop.jpg" width="100%" alt="A single copper column rises among dark basalt pillars.">
</picture>

# Basalt Nano · R10

**Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**

[**Download R10**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-zen5-5090-nano-0.11.0.10.tar.gz) · [Quick start](docs/mistral5-nano-5090/setup.md) · [Weights](docs/mistral5-nano-5090/weights.md) · [Benchmarks](docs/mistral5-nano-5090/r10-results.md) · [**Answer quality**](docs/mistral5-nano-5090/nano-quality.md) · [Credits](docs/mistral5-nano-5090/credits.md) · [Release files](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.10)

This independent [Basalt](https://github.com/jesdga95/basalt) fork runs Nano’s web UI and OpenAI-compatible API locally on Linux x86-64. R10 speeds up a common vision task. Ask about several different images in a row and the system can reuse the encoder weights even when the pictures have nothing in common.

On one RTX 5090 at a **600 W limit**, R10 started streaming sooner on **all six images** we tried. The combined wait fell from **6.869 to 5.659 seconds** compared with R9. Short chat ran 0.76% slower in the same session.

[**Illustrated guide**](docs/mistral5-nano-5090.md) · [Download the offline guide](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-nano-r10-guide.zip) · [Guide checksum](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-nano-r10-guide.zip.sha256) · [Source checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/SHA256SUMS) · [Upgrade from R9](docs/mistral5-nano-5090/r10.md#upgrade-from-r9)

## R9 vs R10

<picture>
  <source media="(max-width: 700px)" srcset="docs/mistral5-nano-5090/images/r10-vision-phone.png">
  <img src="docs/mistral5-nano-5090/images/r10-vision-web.png" width="100%" alt="R10 reached first streamed output sooner on six chart images. Total wait fell 17.6% on one RTX 5090 at 600 W.">
</picture>

Both builds read the same six titles. We measured from the request to the first streamed text or reasoning. We left the Linux file cache intact, so the results depend on available RAM. We ran one sequence per build.

| One RTX 5090 at 600 W | R9 | R10 | Change |
| --- | ---: | ---: | ---: |
| First output across six charts | 6.869 s | 5.659 s | −17.6% |
| Six completed chart requests | 7.338 s | 6.134 s | −16.4% |
| All 42 server requests, including images | 24.949 s | 22.479 s | −9.9% |
| Short chat, four calls | 481.04 tok/s | 477.39 tok/s | −0.76% |
| Native conversation and prose | 471.86 tok/s | 468.81 tok/s | −0.65% |
| Native mixed generation | 1,090.31 tok/s | 1,147.21 tok/s | +5.22% |

**Why the mixed score went up.** The fast structured task generated 7,871 tokens on R10 and 6,597 on R9. Its own speed barely changed. That longer answer gave structured output more weight in the average. For everyday chat, use the two rows above the mixed score.

[Measurements and limitations](docs/mistral5-nano-5090/r10-results.md) · [42 requests per build](docs/mistral5-nano-5090/r10-requests.csv) · [Native data and settings](docs/mistral5-nano-5090/r10-comparison.json) · [Earlier R9 vs upstream](docs/mistral5-nano-5090/r9-results.md)

## What changed

- **Images.** [skyf0l](https://github.com/jesdga95/basalt/pull/4865) moved cuBLAS setup out of the per-image path. [slow4cyl with OpenAI Codex](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/0abf86c9fe2c9a3ea8e4f50581dbc0dc4dc3014a) grouped adjacent weight reads and enabled Linux to reuse clean file pages when enough memory is available.
- **Long prompts.** [HyacinthLo](https://github.com/jesdga95/basalt/pull/4874) accounted for memory Nano can give back when its FP8 context grows. The free VRAM floor stays in place.
- **Conversations.** [jemo19](https://github.com/jesdga95/basalt/pull/4917) kept more useful checkpoints when a conversation will fit after required evictions. The memory budget stays the same.

The last two changes have no separate measured speed claim. [Code, contributors and upgrade options](docs/mistral5-nano-5090/r10.md).

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

![A cutaway in rough volcanic rock reveals tightly stacked sheets of copper.](docs/mistral5-nano-5090/images/r9-weights.jpg)

- **[Original Mistral 5 Nano Preview](docs/models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](docs/mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. The R9 and R10 speed tests above use our [local conversion](docs/mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](docs/mistral5-nano-5090/weights.md#why-we-use-heretic).

### Nano Variants With and Without Engram V3

On the same 96 questions, **Stock Nano went from 94 to 95 correct** with Engram V3. Heretic went from 92 to **96**, and BreadChonk v4 from 93 to **95**. All three generated **13–14% fewer tokens per second** on longer answers with Engram. Each version had one run at maximum reasoning effort. This experimental add-on is separate from the R10 download.

[**See the scores and trade-offs**](docs/mistral5-nano-5090/nano-quality.md) · [All 144 questions side by side](docs/mistral5-nano-5090/nano-quality/questions.md) · [How we scored them](docs/mistral5-nano-5090/nano-quality/method.md)

## Build and start the server

![Illustration of a three-fan graphics card and two copper-clad memory modules on a dark motherboard.](docs/mistral5-nano-5090/images/r9-workstation.jpg)

*Illustration of a single-card setup. The tests used 32 GiB VRAM and 48 GiB system RAM.*

Check the [Linux, CUDA and compiler prerequisites](docs/mistral5-nano-5090/build.md#dependencies). The source release needs a separate Nano weight pack. If you already run R9, keep your compatible pack and [rebuild in a clean directory](docs/mistral5-nano-5090/r10.md#upgrade-from-r9).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.10 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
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

![A copper observatory on the left overlooks a river and a copper arch bridge on the right.](docs/mistral5-nano-5090/images/r9-observatory.jpg)

Start the [1M vision profile](docs/mistral5-nano-5090/nano-1m-vision.json) or enable `"vision": "dynamic"` and `"vision-stream": true` in your local configuration and restart. Send [the original JPEG](docs/mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](docs/mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](docs/mistral5-nano-5090/r9.md#stream-chat-timings)

## Accuracy and limits

The two builds matched on all recorded top-256 and target scores for **20,210 positions** across 37 conversations. The logo and chart encoder outputs also matched R9 exactly. Both builds scored **0.993662** against the independent high-precision chart reference, below the **0.995** threshold. [Quality details](docs/mistral5-nano-5090/r10-results.md#fixed-replay-and-quality).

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

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork.

See [full credits and original contributions](docs/mistral5-nano-5090/credits.md), [the attribution ledger](docs/mistral5-nano-5090/r10-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](LICENSE). The [model weights have separate terms](docs/mistral5-nano-5090/weights.md#licenses).
