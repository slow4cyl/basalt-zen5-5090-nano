# R10 compared with R9

[Release guide](../mistral5-nano-5090.md) · [Upgrade](r10.md) · [Requests](r10-requests.csv) · [Measurements](r10-comparison.json) · [Quality checks](r10-checks.json) · [Hardware](hardware.md) · [Credits](credits.md)

**The clearest change was the wait for new images.** Across six different charts, time to first streamed output fell from **6.869 to 5.659 seconds** in total. Each chart finished sooner. The four short chat replies took 15 ms longer in total.

Both profiled engines used one overclocked **RTX 5090 at a 600 W power limit**, an AMD EPYC 4585PX, 48 GiB DDR5-8400, [Heretic MXFP4](weights.md), FP8 KV, 15 CPU workers, speculation level 4, one slot, streamed vision and a 1,048,576-token limit. With automatic placement each build reported 5,394 primary GPU slots. The measured split was 163 experts per layer on the card during prompt work and 349 in RAM. No experts spilled to disk.

We ran each server once, R9 then R10. We reversed the order for `basalt-bench`. These are observations from one pair per workload. Automatic placement and independently generated replies both affect results. There was no four-run ABBA comparison or independent timing of each contribution. The [earlier comparison against upstream](r9-results.md) used R9.

## Six new images

<picture>
  <source media="(max-width: 700px)" srcset="images/r10-vision-phone.png">
  <img src="images/r10-vision-web.png" width="100%" alt="The six image waits fell by 11.8% to 26.8%. The following table gives the individual times.">
</picture>

We sent six different PNGs from the Nano guide in the order below and asked for the headline. Both engines returned the same six titles. We timed from sending each request until the first nonempty text or reasoning arrived. The final visible answer can appear later.

| Input | R9 first output | R10 first output | Time saved |
| --- | ---: | ---: | ---: |
| [Report reuse, desktop](images/cache-web.png) | 1,161.2 ms | 1,024.4 ms | 11.8% |
| [Context length, desktop](images/context-web.png) | 1,154.4 ms | 1,017.1 ms | 11.9% |
| [Chat and prose, desktop](images/service-web.png) | 1,147.4 ms | 960.3 ms | 16.3% |
| [Report reuse, phone](images/cache-phone.png) | 1,138.8 ms | 927.8 ms | 18.5% |
| [Context length, phone](images/context-phone.png) | 1,139.8 ms | 904.9 ms | 20.6% |
| [Chat and prose, phone](images/service-phone.png) | 1,127.5 ms | 824.8 ms | 26.8% |
| **All six** | **6,869.1 ms** | **5,659.3 ms** | **17.6%** |

The six requests came at the end of the run. We left the Linux file cache intact. The images were new, but the system could reuse the encoder weights. The first logo request earlier in the sequence went from 1,229.3 to 943.1 ms. Hardware, memory pressure and the state of the cache matter, particularly on the first image after starting a server.

## Server requests

<picture>
  <source media="(max-width: 700px)" srcset="images/r10-service-phone.png">
  <img src="images/r10-service-web.png" width="100%" alt="Total wall time dropped from 24.949 to 22.479 seconds over the same 42 requests. Most of the saving came from images.">
</picture>

Times below include the complete reply. We summed individual request times, excluding server startup and pauses between calls.

| Workload | Requests | R9 | R10 |
| --- | ---: | ---: | ---: |
| Read six new charts | 6 | 7.338 s | 6.134 s |
| Logo, follow-ups and alternating images | 9 | 4.397 s | 3.719 s |
| New documents, edits and conversation switches | 11 | 8.328 s | 8.309 s |
| Short chat | 4 | 2.511 s | 2.526 s |
| Other calls, including crops and error checks | 12 | 2.375 s | 1.791 s |
| **Total** | **42** | **24.949 s** | **22.479 s** |

This image-heavy sequence finished **9.9% sooner**. The two new document prompts took 2,610.5 vs 2,608.4 ms to process. The six edits took 3,795.1 vs 3,786.9 ms. Both servers handled 39 successful calls and returned the three expected HTTP 400 responses for an invalid flag, an out-of-session image reference and an invalid crop. The total includes those checks and a warmup.

Short chat produced 1,120 tokens on each build. R9 took 559 verification steps and R10 took 569. The pooled decode rate changed from **481.04 to 477.39 tokens/s** (−0.76%). Two outputs matched in full and three had identical visible answers. These four calls do not establish a general text speedup.

## Native generation and reading

The aggregate generation score rose from **1,090.31 to 1,147.21 tokens/s** (+5.22%). The fastest task, structured output, contributed 1,274 more tokens on R10 at nearly the same speed. That change in the mix raised the combined score. Conversation and prose together went from **471.86 to 468.81 tokens/s** (−0.65%).

| Generation | R9 tokens/s | R10 tokens/s | Output tokens R9 → R10 | ms/window R9 → R10 | Passes/s R9 → R10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversation | 461.72 | 457.21 | 1,200 → 1,200 | 4.268 → 4.374 | 234.3 → 228.6 |
| Structured | 2,052.07 | 2,053.11 | 6,597 → 7,871 | 9.291 → 8.371 | 107.6 → 119.5 |
| Prose | 482.84 | 481.02 | 1,159 → 1,200 | 3.774 → 3.735 | 264.9 → 267.8 |

| Uncached input | R9 tokens/s | R10 tokens/s | R9 time | R10 time |
| --- | ---: | ---: | ---: | ---: |
| 958 tokens | 3,070.51 | 3,151.32 | 312 ms | 304 ms |
| 1,884 tokens | 5,832.82 | 5,779.14 | 323 ms | 326 ms |
| 9,297 tokens | 17,345.10 | 17,312.80 | 536 ms | 537 ms |
| 14,856 tokens | 24,116.90 | 24,234.90 | 616 ms | 613 ms |
| 59,331 tokens | 23,952.80 | 23,952.80 | 2,477 ms | 2,477 ms |

## Fixed replay and quality

To hold output work constant, we forced the same 3,328 tokens across 13 continuations using verification widths of two, three or four. Both sides had 1,220 windows, identical requests, hit and lookup counts and identical score files. Elapsed decode time, including writing scores, fell from **8,812.5 to 8,734.6 ms** (0.88%). All 13 cases were faster in this pair. Forced replay measures a different workload from free generation.

The broader quality check compared the archived R9 run and R10 against the same [Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview). The top 256 token scores and target records matched byte for byte at all **20,210 positions in 37 conversations**. We did not compare the full vocabulary. All 2,577 executable CUDA sections matched by image, section index, size and digest. The host executables differ.

**Known limitation.** The logo and chart encoder outputs matched R9 exactly. Against the separate higher-precision reference, the standalone logo reached mean cosine similarity 0.999563. Both versions scored **0.993662** on the large chart, below the required **0.995**. The chart therefore failed the absolute check on both builds. In a separate low-memory test the encoder read a 3,025-row image twice with 906 MiB free and produced the same rows as with ample memory.

The release build passed four focused CPU tests. With the compiled executables present, the Python suite passed 4,051 tests with 27 skips and one warning in the invalid-scale conversion test. Skips cover optional tools, other platforms, GPU dependencies and model data. We have no multi-GPU measurements.

## Check the records

Run the first command from the repository root with Python 3.10 or later. It verifies the [request file](r10-requests.csv) and [image digests](r10-comparison.json), matches the two runs, checks the native rates and compares replay counts. The second command also checks the charts using Python 3.12+, Pillow 13 and FreeType with WOFF2 support. Drop `--check` to redraw them.

~~~bash
python3 -IB docs/mistral5-nano-5090/r10_data.py
python3 -IB docs/mistral5-nano-5090/r10-charts.py --check
~~~

The request CSV has one row per call per build, including uncached input counts, timing in milliseconds and SHA-256 digests when available. It omits conversation text, image session identifiers and generated answers. A blank field means that metric was unavailable for the endpoint. [Measurements and flags](r10-comparison.json) · [Checks and limitations](r10-checks.json) · [Source identity](r10.md#source-identity)

## Run the native workload

Use the same pack on both builds. Set `PACK` to its absolute path and `LOGS` to a fresh directory. The command below uses the [profiled executable](profiles.md) as in the measurements. Use `bin/basalt` for a standard build. This does not upload a score.

~~~bash
bin/basalt-bench --engine bin/basalt-bolt --model "$PACK" --logs "$LOGS" \
  --seed 1 -o json -t conv,struct,prose -p 1024,2048,10240,16384,65536 -r 1 -- \
  --spec 4 --kv fp8 --max-context 1048576 --max-running 1 --pool-workers 15 \
  --ram-reserve-mib 4096 --vram-reserve-mib 712 --prompt-cache-root 256 \
  --prompt-cache 9 --checkpoint-pool-mib 304 --conversation-cache-mib 2560 \
  --conversation-cache-slots 10 --conversation-cache-min-free-mib 6144 \
  --expert-cache auto --vision --vision-stream
~~~

The two [GCC PGO and LLVM BOLT builds](profiles.md) used separate training profiles. This command reproduces the native workload. The compact HTTP and replay records support recalculation of the tables without publishing the original conversations or distribution files.
