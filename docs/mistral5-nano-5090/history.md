# Basalt Nano release history

[Current guide](../mistral5-nano-5090.md) · [All downloads](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases) · [0.12.0.4 credits](0.12.0.4.md#credits) · [0.12.0.3 credits](0.12.0.3.md#credits) · [0.12.0.2 credits](0.12.0.2.md#credits) · [Early credits](credits-r6.md)

**December 30, 2026 · [Nano 0.12.0.4](0.12.0.4.md) · Basalt 0.12.0** groups eligible fresh text reads and preserves the existing 1M vision preset. [Downloads](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.4) · [Upgrade from 0.12.0.3](0.12.0.4.md#upgrade-from-01203) · [Release tests](0.12.0.4.md#what-to-expect)

**December 30, 2026 UTC · [Nano 0.12.0.3](0.12.0.3.md) · Basalt 0.12.0** updates long prompt reads, document checkpoints and single-card generation. Existing 0.12.0.2 profiles and model packs still work. [Prerelease downloads](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.3) · [Upgrade from 0.12.0.2](0.12.0.3.md#upgrade-from-01202) · [Release tests](0.12.0.3.md#what-to-expect)

**December 29, 2026 UTC · [Nano 0.12.0.2](0.12.0.2.md) · Basalt 0.12.0** improves the precision of eligible expert products, adds an optional minimum image area, reuses rotation tables during image encoding and checks memory transfers and saved conversations. The 1M vision profile keeps INT8 KV and streamed weights. [Get 0.12.0.2](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.2) · [Upgrade from 0.12.0.1](0.12.0.2.md#upgrade-from-01201) · [Check your version](0.12.0.2.md#check-your-engine-version) · [Results against 0.12.0.1](0.12.0.2.md#what-to-expect)

## Earlier Nano releases

**December 29, 2026 UTC · [Nano 0.12.0.1](0.12.0.1.md) · Basalt 0.12.0** is the first Nano release on the 0.12 engine. It carries forward R12’s vision and tool support. The tested 1M vision profile uses INT8 KV. Engram V3 is an optional download. [Get 0.12.0.1](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.1) · [0.12.0.1 version](0.12.0.1.md#check-your-engine-version) · [Results against R12](0.12.0.1.md#what-to-expect)

**December 29, 2026 UTC · [R12](r12.md) · Basalt 0.11.0** shares encoder work across pictures and updates tool calls and queued requests. On one RTX 5090, mean encoding time fell from **423 to 215 ms** for individual images and from **1,198 to 476 ms** for groups. Sampled chat and prose generated **1.7% fewer tokens per second**. [R11 compared with R12](r12-results.md) · [Archived R12 source comparison](vs-main.md) · [Contributors](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/5d36809b228e354a991a7d5e20e4c90137f19426/docs/mistral5-nano-5090/credits.md)

**December 28, 2026 UTC · [R11](r11.md)** updates Nano generation, image retries and request handling. [Changes against main](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea/docs/mistral5-nano-5090/vs-main.md) · [R10 compared with R11](r11-results.md) · [Contributors](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea/docs/mistral5-nano-5090/credits.md)

**December 27, 2026 UTC · [R10](r10.md)** groups image reads, reuses encoder resources and updates context and checkpoint budgets. [R9 compared with R10](r10-results.md) · [Contributors](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/8b124a52fcf27164672e660a8cce5ee9a37dfb4a/docs/mistral5-nano-5090/credits.md)

**December 26, 2026 · [R9](r9.md)** includes the R7 and R8 local builds. [Direct R6 comparison](r9.md#measurements) · [R9 versus upstream](r9-results.md) · [1K to 1M scaling](r9-results.md#context-sweep)

## December 24–25, 2026 · Christmas Edition

**[Christmas update · R6](r6.md)** reads long documents faster. On one RTX 5090 with a 600 W power limit, a 65,507-token input went from **2.672 to 2.599 seconds** versus R5, a **2.8%** increase in prompt throughput. On a 262,145-token input, R6 saved 0.27 seconds in one comparison. R5 and R6 returned matching scores on all 320 full-vocabulary checks. [Speed and accuracy](r6.md#results) · [Contributors](credits-r6.md#christmas-update--r6)

**[Christmas update · R5](r5.md)** speeds up copying, checks tool calls, shows cached tokens earlier and keeps old cancellation requests from stopping a new worker. On one RTX 5090, the combined changes raised decode throughput **4.09%** across a mixed test of 38 requests per build. Copying improved most. The 48K document sequence ran slower in that mix. [Results and limits](r5.md#results) · [Contributors and original patches](credits-r6.md#combined-nano-changes-after-r4)

[Christmas R4](r4.md) introduced the streaming, long-read and GPU memory changes. The upstream charts below cover the earlier R3 release.

## R3 against upstream

One RTX 5090 with a **600 W power limit**, EPYC 4585PX, FP8 KV and a 1M context limit. The [upstream build](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) and [fork](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) used identical compiler settings without profile training.

<picture>
  <source media="(max-width: 700px)" srcset="images/upstream-phone.png">
  <img src="images/upstream-web.png" alt="Automatic placement. Generation throughput rose 17.4% for conversation, 17.2% for prose and 17.5% for structured output." width="100%">
</picture>

| Workload | Upstream | Christmas Edition | Change | Same placement¹ |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 388.9 | **456.6** | +17.4% | +9.0% |
| Prose | 413.8 | **484.9** | +17.2% | +6.1% |
| Structured output | 1,742.9 | **2,048.2** | +17.5% | +3.6% |
| Read 14,856 tokens | 21,223.2 | **22,041.7** | +3.9% | +1.1% |
| Read 59,331 tokens | 22,842.5 | **23,899.7** | +4.6% | +4.8% |

¹ Rates are tokens/s with automatic expert placement. The final column shows a separate comparison with 4,147 fixed GPU slots and the same expert ranking on both sides. Each mean covers two fresh runs per build, measured in upstream, fork, fork, upstream order. Output lengths varied. [All eight runs, settings and memory use](upstream.md).

In the [separate server comparison](serving.md), the profiled R3 build averaged **543.2 tokens/s** across 20 chat and prose replies, versus **435.3** upstream. This includes reasoning tokens. Returning to a 48K document took 0.68 seconds of prompt time at 1M, down from 2.09. At 64K the same return was slower, 2.88 seconds versus 2.14.

[Results from 1K to 1M inputs](serving.md#generation-rate-by-input-length) · [Validation](validation.md) · [Test hardware](hardware.md) · [Reproduce the tests](reproduce.md)
