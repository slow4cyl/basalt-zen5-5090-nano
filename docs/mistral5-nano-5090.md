<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r9-mobile.jpg">
  <img src="mistral5-nano-5090/images/r9-desktop.jpg" width="100%" alt="A single copper column rises among dark basalt pillars.">
</picture>

# Basalt Nano · R10

**Mistral 5 Nano on AMD Zen 5 and one NVIDIA GeForce RTX 5090**

[**Download R10**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-zen5-5090-nano-0.11.0.10.tar.gz) · [Quick start](mistral5-nano-5090/setup.md) · [Weights](mistral5-nano-5090/weights.md) · [Benchmarks](mistral5-nano-5090/r10-results.md) · [**Answer quality**](mistral5-nano-5090/nano-quality.md) · [Credits](mistral5-nano-5090/credits.md) · [Release files](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.10)

This independent [Basalt](https://github.com/jesdga95/basalt) fork runs Nano’s web UI and OpenAI-compatible API locally on Linux x86-64. R10 speeds up a common vision task. Ask about several different images in a row and the system can reuse the encoder weights even when the pictures have nothing in common.

On one RTX 5090 at a **600 W limit**, R10 started streaming sooner on **all six images** we tried. The combined wait fell from **6.869 to 5.659 seconds** compared with R9. Short chat ran 0.76% slower in the same session.

[**Download the offline guide**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-nano-r10-guide.zip) · [Guide checksum](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/basalt-nano-r10-guide.zip.sha256) · [Source checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.10/SHA256SUMS) · [Upgrade from R9](mistral5-nano-5090/r10.md#upgrade-from-r9)

## R9 vs R10

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r10-vision-phone.png">
  <img src="mistral5-nano-5090/images/r10-vision-web.png" width="100%" alt="R10 reached first streamed output sooner on six chart images. Total wait fell 17.6% on one RTX 5090 at 600 W.">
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

[Measurements and limitations](mistral5-nano-5090/r10-results.md) · [42 requests per build](mistral5-nano-5090/r10-requests.csv) · [Native data and settings](mistral5-nano-5090/r10-comparison.json) · [Earlier R9 vs upstream](mistral5-nano-5090/r9-results.md)

## What changed

- **Images.** [skyf0l](https://github.com/jesdga95/basalt/pull/4865) moved cuBLAS setup out of the per-image path. [slow4cyl with OpenAI Codex](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/0abf86c9fe2c9a3ea8e4f50581dbc0dc4dc3014a) grouped adjacent weight reads and enabled Linux to reuse clean file pages when enough memory is available.
- **Long prompts.** [HyacinthLo](https://github.com/jesdga95/basalt/pull/4874) accounted for memory Nano can give back when its FP8 context grows. The free VRAM floor stays in place.
- **Conversations.** [jemo19](https://github.com/jesdga95/basalt/pull/4917) kept more useful checkpoints when a conversation will fit after required evictions. The memory budget stays the same.

The last two changes have no separate measured speed claim. [Code, contributors and upgrade options](mistral5-nano-5090/r10.md).

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

![A cutaway in rough volcanic rock reveals tightly stacked sheets of copper.](mistral5-nano-5090/images/r9-weights.jpg)

- **[Original Mistral 5 Nano Preview](models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. The R9 and R10 speed tests above use our [local conversion](mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](mistral5-nano-5090/weights.md#why-we-use-heretic).

### Nano Variants With and Without Engram V3

On the same 96 questions, **Stock Nano went from 94 to 95 correct** with Engram V3. Heretic went from 92 to **96**, and BreadChonk v4 from 93 to **95**. All three generated **13–14% fewer tokens per second** on longer answers with Engram. Each version had one run at maximum reasoning effort. This experimental add-on is separate from the R10 download.

[**See the scores and trade-offs**](mistral5-nano-5090/nano-quality.md) · [All 144 questions side by side](mistral5-nano-5090/nano-quality/questions.md) · [How we scored them](mistral5-nano-5090/nano-quality/method.md)

## Build and start the server

![Illustration of a three-fan graphics card and two copper-clad memory modules on a dark motherboard.](mistral5-nano-5090/images/r9-workstation.jpg)

*Illustration of a single-card setup. The tests used 32 GiB VRAM and 48 GiB system RAM.*

Check the [Linux, CUDA and compiler prerequisites](mistral5-nano-5090/build.md#dependencies). The source release needs a separate Nano weight pack. If you already run R9, keep your compatible pack and [rebuild in a clean directory](mistral5-nano-5090/r10.md#upgrade-from-r9).

~~~bash
git clone --depth 1 --branch v0.11.0-zen5-5090-nano.10 https://github.com/slow4cyl/basalt-zen5-5090-nano.git
cd basalt-zen5-5090-nano
./build-nano
uv sync --locked
~~~

On another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. [Set an absolute model path and start the server](mistral5-nano-5090/setup.md#4-start-a-local-server). Open the web UI at [127.0.0.1:18187](http://127.0.0.1:18187). Use `mistral-5-nano` at the `/v1` API base.

| Choose a profile | When to use it |
| --- | --- |
| [64K](mistral5-nano-5090/nano-64k.json) | Short conversations and day-to-day coding. A smaller KV cache leaves room for more experts on the card. |
| [1M](mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions. The larger checkpoint budget can save a second read of an unchanged prefix. |
| [1M vision](mistral5-nano-5090/nano-1m-vision.json) | The measured image profile. Dynamic vision and streamed encoder weights are enabled. |

All three profiles use FP8 KV, automatic expert placement, 15 workers and speculation level 4. **`"fit-max-tokens": true`** caps requested output at the remaining space. The prompt itself still has to fit. The two text profiles leave vision off. [Configure memory and worker counts](mistral5-nano-5090/setup.md#3-choose-a-profile).

## Try the image session

![A copper observatory on the left overlooks a river and a copper arch bridge on the right.](mistral5-nano-5090/images/r9-observatory.jpg)

Start the [1M vision profile](mistral5-nano-5090/nano-1m-vision.json) or enable `"vision": "dynamic"` and `"vision-stream": true` in your local configuration and restart. Send [the original JPEG](mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](mistral5-nano-5090/r9.md#stream-chat-timings)

## Images and memory

![A layered blue-black silicon die bridges two dark circuit boards with copper traces.](mistral5-nano-5090/images/r9-memory.jpg)

With streamed vision, the server reads encoder weights as it needs them. R10 reads adjacent tensors together when their positions in the pack allow it. For a single card with no experts on disk, Linux can keep recently read weight pages in spare system memory. The kernel can reclaim those pages. The encoder still processes the new pixels on every fresh image.

With less available RAM or a tight memory limit, Nano can still use the original reader. If you work mostly with text, the existing profiles leave vision disabled.

## Returning to a document

![Three clothbound books with fanned ivory pages and copper tabs stand between pieces of basalt.](mistral5-nano-5090/images/r9-volumes.jpg)

Nano can save checkpoints of an inactive conversation. If the cache already needs to release idle cells, R10 accounts for that space before deciding which extra checkpoints fit. The measured profile reserves 4,096 MiB of host RAM and 712 MiB of VRAM. It allows ten parked conversations in a 2,560 MiB cache with a 6,144 MiB free-memory floor.

Both builds reused 7,207 tokens across the three conversation-switch calls in this run. They also reused the same 29,278 tokens over six document edits. The comparison shows similar times for those workloads. [Request timings](mistral5-nano-5090/r10-results.md#server-requests).

## Reading a new document

![A glowing copper river runs between terraces of dark basalt and vanishes into mist.](mistral5-nano-5090/images/r9-context.jpg)

Nano uses GPU memory for both the growing context and expert weights. During eligible single-slot FP8 growth, the engine can temporarily give back some expert memory to process the prompt. R10 counts those bytes once when sizing the workspace and preserves the free VRAM floor. Five native reads took 4.264 s on R9 and 4.257 s on R10 in total.

For the [earlier 1K to 1M sweep](mistral5-nano-5090/r9-results.md#context-sweep), we compared **R9** with [upstream Basalt at `81a9943788`](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be). Those charts describe the previous release. The new measurements compare R10 directly with R9.

## Drafting and generation

![Three unmarked copper keycaps sit on mechanical switches set into slate.](mistral5-nano-5090/images/r9-draft.jpg)

Nano predicts several possible next tokens before the main model checks them. More accepted tokens can reduce the number of steps needed to finish an answer. Even when two runs generate the same number of tokens, different drafts can change the time.

We forced identical continuations for 13 cases. The 3,328 tokens took 8.8125 s on R9 and 8.7346 s on R10, including recording scores. Both took 1,220 verification steps. For the four free chat replies, R10 needed ten extra steps and took 15 ms longer overall.

## Time to an answer

<picture>
  <source media="(max-width: 700px)" srcset="mistral5-nano-5090/images/r10-service-phone.png">
  <img src="mistral5-nano-5090/images/r10-service-web.png" width="100%" alt="All 42 calls took 24.949 seconds on R9 and 22.479 on R10. Images account for most of the difference.">
</picture>

The request mix includes a warmup, six fresh charts, logos, documents, conversation switches, image references, crops, API timing and three expected errors. [Per-request records](mistral5-nano-5090/r10-requests.csv) · [All rates and counts](mistral5-nano-5090/r10-results.md#native-generation-and-reading)

## Tools and checks

![Brass dividers, a mechanical pencil and a copper-rimmed dial gauge lie on dark slate.](mistral5-nano-5090/images/r9-tools.jpg)

Chat Completions can report per-token timings while streaming. Responses reports timings in the final response. [Try the timing examples](mistral5-nano-5090/r9.md#stream-chat-timings).

The release passed 4,051 Python tests with 27 skips and four focused CPU tests. The skips include optional software, external model fixtures and Windows-only checks. [Hardware](mistral5-nano-5090/hardware.md) · [Validation records](mistral5-nano-5090/r10-checks.json)

## Accuracy and limits

The two builds matched on all recorded top-256 and target scores for **20,210 positions** across 37 conversations. The logo and chart encoder outputs also matched R9 exactly. Both builds scored **0.993662** against the independent high-precision chart reference, below the **0.995** threshold. [Quality details](mistral5-nano-5090/r10-results.md#fixed-replay-and-quality).

## Multi-GPU feedback

I’ve only tested this release with **one RTX 5090**. I haven’t tested multiple GPUs yet. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork.

The [full credits and original contributions](mistral5-nano-5090/credits.md) cover the three R10 ports, earlier integrations, model sources, tools and artwork. See [the attribution ledger](mistral5-nano-5090/r10-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](../THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](../LICENSE). The [model weights have separate terms](mistral5-nano-5090/weights.md#licenses).
