# Basalt Nano · 0.12.0.2

**[Nano 0.12.0.2](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.2) runs [Basalt v0.12.0](https://github.com/jesdga95/basalt/commit/09a63c28966a905ba28752d74fd99a7ce970c961) on Zen 5 and one RTX 5090.** The final `.2` identifies this fork’s second release on that engine. The standard 1M vision preset uses INT8 KV and leaves Engram off.

[Get started](mistral5-nano-5090/setup.md) · [Weights](mistral5-nano-5090/weights.md) · [Changes and test results](mistral5-nano-5090/0.12.0.2.md) · [Upgrade from 0.12.0.1](mistral5-nano-5090/0.12.0.2.md#upgrade-from-01201) · [Credits](mistral5-nano-5090/credits.md)

## What changed in 0.12.0.2

- **Expert precision.** Eligible CPU and GPU experts use the full unsigned byte range for nonnegative activations. This can change generated text. Mean KL divergence changed by −0.00004509 and first-choice agreement by −0.0171 percentage points.
- **Screenshots.** Set `"min_image_area_percent": 80` to reject a request if the fitted canvas retains less than 80% of an input image’s pixel area. The check also applies to cached images. Omit it to keep the usual resizing behavior.
- **Vision.** One rotation table serves 30 encoder layers. Time to encode a chart, tiny image and logo together changed from 172.6 to 163.5 ms on one RTX 5090 with a 600 W power limit. All five test images matched the previous encoder byte for byte.
- **Serving.** The Experts map stops drawing idle frames. Live chat preserves prompt counts through continuations. Nano also checks for failed transfers and invalid conversation cache ranges.

We tested on one RTX 5090 with a 600 W power limit. The native benchmark recorded conversation +1.38%, structured output −0.47%, prose +2.04% in tokens per second. Across 12 longer chat and prose requests, throughput went from 526.4 to 521.1 tokens/s (−1.00%). Full-corpus replay with scoring went from 638.2 to 628.0 tokens/s (−1.59%). Mixed HTTP requests took about the same time in both tests (−0.15% and −0.16% across 84 pairs each).

[Check which engine is running](mistral5-nano-5090/0.12.0.2.md#check-your-engine-version) · [Build options](mistral5-nano-5090/build.md) · [Release history](mistral5-nano-5090/history.md)

## Working with Nano

- The 1M vision profile reads encoder weights in layers and can share an upload across images. You can reuse a retained image or select a crop using [`uuid_crop`](https://github.com/jesdga95/basalt/pull/4695).
- Long documents can reuse earlier text checkpoints. Unchanged cache segments can share RAM across checkpoints.
- Nano can keep expert weights between prompt chunks. The [router preparation work](https://github.com/jesdga95/basalt/pull/3678) runs alongside the 0.12 machinery for sharing GPU memory between prompts and generation.
- Streamed Chat Completions can report [per-token timings](https://github.com/jesdga95/basalt/pull/4693). [Responses](https://github.com/jesdga95/basalt/pull/4820) reports timings at completion.

## Why Nano?

I think Nano is the best model to run on an RTX 5090 right now. That’s why I built this fork around it.

Nano has 95 billion parameters and activates about 7 billion per token. It combines a million-token window, a vision encoder and a built-in three-token drafter. The 55.15 GiB pack spans the card and system RAM. Keeping frequently used experts on the GPU lets us run the whole model on one 32 GiB card with help from the CPU.

### Which weights should I use?

- **[Original Mistral 5 Nano Preview](models/mistral5.md#pack)** keeps Mistral’s original response behavior. [jesdga’s Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) is a ready-made option.
- **[synthetic0x’s Heretic](mistral5-nano-5090/weights.md#why-we-use-heretic)** is the checkpoint we chose for fewer refusals while retaining the experts, vision encoder and drafter. The single-card release tests used our [local conversion](mistral5-nano-5090/weights.md#download-and-convert). It keeps the MXFP4 expert codes and rounds selected projections to MXFP8.

| Publisher’s comparison | Original | Heretic |
| --- | ---: | ---: |
| MMLU-Pro correct, low effort | 129/168 | 131/168 |
| MMLU-Pro correct, high effort | 135/168 | 134/168 |
| Refusals, low effort | 18/24 | 0/24 |
| Refusals, high effort | 19/24 | 0/24 |

The publisher ran these checks in vLLM. Answering more often says little about accuracy. Heretic got two more questions right at low effort and one fewer at high effort. [Paired results, precision checks and limitations](mistral5-nano-5090/weights.md#why-we-use-heretic).

### Nano Variants With and Without Engram V3

On the same 96 questions, **Stock Nano went from 94 to 95 correct** with Engram V3. Heretic went from 92 to **96**, and BreadChonk v4 from 93 to **95**. All three generated **13–14% fewer tokens per second** on longer answers with Engram. Each version had one run at maximum reasoning effort. These were R10 tests. [Set up the optional 0.12.0.2 kit](mistral5-nano-5090/0.12.0.2.md#optional-engram-v3). [Archived R12 Engram guide](mistral5-nano-5090/engram-v3.md).

[**See the scores and trade-offs**](mistral5-nano-5090/nano-quality.md) · [All 144 questions side by side](mistral5-nano-5090/nano-quality/questions.md) · [How we scored them](mistral5-nano-5090/nano-quality/method.md)

## Quick start

This fork runs the [Basalt](https://github.com/jesdga95/basalt) web UI and OpenAI-compatible server on Linux x86-64. The test machine has 32 GiB of VRAM and 48 GiB of RAM. Check the [compiler and CUDA requirements](mistral5-nano-5090/build.md#dependencies) before building. You need a separate Nano weight pack. Start in the [verified source directory](mistral5-nano-5090/setup.md#1-get-the-source).

~~~bash
./build-nano
uv sync --locked
~~~

On another supported x86-64 CPU, use `./build-nano --portable` in a fresh checkout. [Set an absolute model path and start the server](mistral5-nano-5090/setup.md#4-start-a-local-server). Open the web UI at [127.0.0.1:18187](http://127.0.0.1:18187). Use `mistral-5-nano` at the `/v1` API base.

| Choose a profile | When to use it |
| --- | --- |
| [64K](mistral5-nano-5090/nano-64k.json) | Short conversations and day-to-day coding. A smaller KV cache leaves room for more experts on the card. |
| [1M](mistral5-nano-5090/nano-1m.json) | Long documents, tools and repeated questions. The larger checkpoint budget can save a second read of an unchanged prefix. |
| [1M vision](mistral5-nano-5090/nano-1m-vision.json) | Dynamic vision and streamed encoder weights are enabled. |

The 1M vision preset uses INT8 KV. The two text presets retain FP8 KV and were outside this full release comparison. All three use automatic expert placement, 15 workers and speculation level 4. **`"fit-max-tokens": true`** caps requested output at the remaining space. The prompt itself still has to fit. The two text profiles leave vision off. [Configure memory and worker counts](mistral5-nano-5090/setup.md#3-choose-a-profile).

## Try the image session

Start the [1M vision profile](mistral5-nano-5090/nano-1m-vision.json) or use `"kv": "int8"`, `"vision": "dynamic"` and `"vision-stream": true` in your local configuration and restart. Send [the original example JPEG from R10](https://raw.githubusercontent.com/slow4cyl/basalt-zen5-5090-nano/8b124a52fcf27164672e660a8cce5ee9a37dfb4a/docs/mistral5-nano-5090/images/r9-observatory.jpg) once. Use the returned `X-Basalt-Image-Session` header and the same image UUID for both follow-ups.

| View | `uuid_crop` in upright pixels |
| --- | --- |
| Observatory | `[60, 96, 508, 432]` |
| Bridge | `[948, 234, 1748, 684]` |

The last two coordinates are the exclusive right and bottom edges. JPEG crops use the oriented picture. PNG crops use the stored pixel grid. The server retains the whole upload. Crop locally before sending if some pixels must remain private. [Run the Python example](mistral5-nano-5090/r9.md#reuse-an-image) · [Show generation speed while streaming](mistral5-nano-5090/r9.md#stream-chat-timings)

## Images and memory

With streamed vision, Nano reads the encoder weights layer by layer. On a single GPU with no expert spill to disk, Linux can retain recently used weights in memory. The first image may still need a disk read. If memory is tight, the encoder can switch to the lower-memory reader.

The server keeps image identities separate by session. If a conversation has been evicted, a follow-up can need image rows again. In a two-image test, R11 kept the verified rows it still had and requested only the missing image. A reference to an unknown image or an invalid crop still fails. [Vision retry tests](mistral5-nano-5090/r11-results.md#vision-and-streaming)

## Returning to a document

The 1M preset reserves space for conversation checkpoints. Keep the document and instructions unchanged and put a changing question at the end so the server can reuse an earlier prefix. A change near the beginning can force a full read. The cache is finite and later requests can evict older checkpoints.

## Drafting and generation

Nano predicts a few tokens ahead. The full model checks the proposals and may accept several in one step. Two replies of the same length can take different amounts of time. The [fixed replay](mistral5-nano-5090/r12-results.md#fixed-replay) uses the same next tokens to help separate the cost of each step from differences in the answers.

## Time to an answer

The first streamed output can be reasoning. Visible answer text may come later. [Request timings](mistral5-nano-5090/r12-requests.csv) include both when available. Chat Completions clients can request per-token timings, and Responses supplies timings on completion. [Streaming example](mistral5-nano-5090/r9.md#stream-chat-timings)

## Accuracy and limits

The earlier R12 tests used a single RTX 5090. Streamed vision uses scaled FP16 for grids of at least 1,088 fitted cells and BF16 below that size. In those tests, four images passed the average agreement and relative error checks against FP32. This small set cannot establish accuracy on every chart, scan or photo. Sampled replies can vary even when fixed text scores match.

## Multi-GPU feedback

The target is **one RTX 5090**. Multiple GPUs remain unverified. If you try it, [let me know how it goes](https://github.com/slow4cyl/basalt-zen5-5090-nano/issues/new?template=multi-gpu.md). Successes and failures are both welcome. Include your GPU models, VRAM per card, CPU, RAM, context length and split settings. Please remove private prompts and local paths from logs.

## Credits

[Jesús Gulfo and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine and server. [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. We used [synthetic0x’s Heretic checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic).

[slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this fork. See [contributors and original pull requests](mistral5-nano-5090/credits.md), [R12 attributions for the source and assets](mistral5-nano-5090/r12-attributions.json), the [original Basalt README](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md), [third-party notices](../THIRD_PARTY_LICENSES) and [upstream sponsors](https://github.com/sponsors/jesdga95).

## License

The code is [MIT licensed](../LICENSE). The [model weights have separate terms](mistral5-nano-5090/weights.md#licenses).
