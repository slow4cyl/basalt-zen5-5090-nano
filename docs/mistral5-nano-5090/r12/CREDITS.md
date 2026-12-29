# Sources and contributors

This candidate builds on [Basalt](https://github.com/jesdga95/basalt) and [slow4cyl’s Zen 5 and RTX 5090 Nano fork](https://github.com/slow4cyl/basalt-zen5-5090-nano). Existing license files, third-party notices and contributor credits travel with the source. The model used for these measurements is [synthetic0x’s Heretic variant](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic). No weights are included.

The work below adapts parts of upstream changes to R11. Each link credits the source, including work that has since been updated or merged. [Serving and tool credits](SERVING.md) cover the API, Unicode, crop and tool changes.

## Vision

- @etsukow developed [#4102](https://github.com/jesdga95/basalt/pull/4102). @jesdga95 [co-authored the initial tile](https://github.com/jesdga95/basalt/commit/58aef344470bc92181e671da16623b69883fc8ac). @jemo19 contributed the overlapped attention implementation in [#4988](https://github.com/jesdga95/basalt/pull/4988). @giveen [integrated the shared tile](https://github.com/jesdga95/basalt/commit/acc0d387087e7742914cb0b52093e14791305c9f) and [@dmilewski’s work on preparing weights](https://github.com/jesdga95/basalt/pull/4102#issuecomment-8095161194).
- @bvisible [identified overflow in dense documents](https://github.com/jesdga95/basalt/pull/4102#issuecomment-8130147987), proposed the scaling factor and [checked it on real pages](https://github.com/jesdga95/basalt/pull/4102#issuecomment-8144328386). @giveen [implemented the change](https://github.com/jesdga95/basalt/pull/4102#issuecomment-8141564299) in [45e1857281](https://github.com/jesdga95/basalt/commit/45e1857281f0c8b6bad5f807616fd7b4608624e9).
- Earlier work includes [@FalconDD’s streaming in #3375](https://github.com/jesdga95/basalt/pull/3375), [@StevenPereiraCS’s request in #3823](https://github.com/jesdga95/basalt/issues/3823) and the existing Nano encoder.
- Work specific to this fork includes choosing precision by image size, converting streamed weights on the GPU, sharing one weight upload between small and large pictures, keeping a deferred image in order, and reusing GPU memory after its last read so the GPU can process one layer while the next layer uploads.

## Prompt processing

@slow4cyl’s [#3678](https://github.com/jesdga95/basalt/pull/3678) prepares the prompt router earlier and queues one layer in advance on qualifying single-stream text reads. This port keeps R11’s existing two physical buffers and the separate refill path.

## CPU, memory, recovery and image handling

- **Conversation memory.** If the engine cannot record a page lock, it releases that lock. A failed attempt to register a shared prefix leaves other conversations’ ownership intact. Reserved checkpoint buffers can return without allocating more memory. Thanks to jayrodge for [#5156](https://github.com/jesdga95/basalt/pull/5156) and [#5161](https://github.com/jesdga95/basalt/pull/5161), and to giveen for [the reservation follow-up](https://github.com/jesdga95/basalt/pull/5161#issuecomment-8142126513).
- **Prompt transfers.** Adapted jayrodge’s [#5231](https://github.com/jesdga95/basalt/pull/5231) using slow4cyl’s [#3678 recovery work](https://github.com/jesdga95/basalt/commit/6b7abe947f7acacfa3134d7477d3e7d98872af3c). If a pageable upload fails, the engine clears unsent work and waits for accepted copies before reusing buffers. The engine stops if it cannot confirm completion or restore the device.
- **Stall recovery.** The watchdog follows image and video encoding and idle KV ceiling queries while the engine is awake. On a stall exit the watchdog skips flushing standard output so it can exit even when a writer is blocked. Thanks to benjamingothlund-star for [#5045](https://github.com/jesdga95/basalt/pull/5045), dmilewski for [the video report](https://github.com/jesdga95/basalt/pull/5045#issuecomment-8127005918), giveen for [the video follow-up](https://github.com/jesdga95/basalt/pull/5045#issuecomment-8139778441) and [#4848](https://github.com/jesdga95/basalt/pull/4848), and jayrodge for [#5157](https://github.com/jesdga95/basalt/pull/5157). Nano also reports progress at each encoder layer.
- **Image groups.** Local work by slow4cyl connects uncached images to Nano’s existing grouped encoder. Images can share streamed weights while retaining their own output order and cache handles. The engine limits prepared images to eight and two full grids, then reduces the group when GPU space is tight. Single-image borrowing builds on fortun8te’s [#3055](https://github.com/jesdga95/basalt/pull/3055).
- **Streamed reads.** Local work by slow4cyl lets the calling thread and up to three helpers read disjoint parts of a large layer. The engine checks the largest span of the first layer before each pass. A cold or uncertain sample keeps the existing sequential path. On eligible cached reads, the same helpers find the peak magnitude of the projection weights while each layer uploads. When the sample and memory checks pass, Nano can alternate two 35 MiB host buffers. It keeps the full device buffers and uploads each layer in three pieces. Other paths retain the full host staging area.

The [first commit of #5045](https://github.com/jesdga95/basalt/commit/bf625690d6fa3e5dfe4a44727d1e172183940227) also credits Claude Opus 5.6 as a co-author.

## Tested and removed

We tested the [worker parking change](https://github.com/jesdga95/basalt/commit/a7bab4295eaac94611298715d90e5eedc17c6c05) from [#5165](https://github.com/jesdga95/basalt/pull/5165) by @averyjohnkucan-arch. Two builds with this change took about 0.3% longer to generate fixed text than R11. Removing it and retraining the build put the two engines within a millisecond of each other across 6,656 forced rows per engine. Retraining can also affect performance, so this comparison cannot isolate the cause.
