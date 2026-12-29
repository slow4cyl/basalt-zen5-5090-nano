# What the Nano tests measure

The comparison uses one RTX 5090 with a 600 W power limit and an EPYC 4585PX. The limit describes the card setting. We did not measure average power or energy per task. Both sides ran the same local Heretic MXFP4 model with vision streaming, one slot, FP8 attention cache, 1,048,576 positions, 15 workers, automatic expert placement and Engram off. The tests used isolated processes while the production container was stopped.

[A source and binary manifest](identity.json) pins both optimized engines. In the main tables, A denotes installed R11 and B denotes the measured R12 build. The candidate includes newly trained GCC and LLVM BOLT profiles. Each profiling pass used nine FP8 and eight INT8 requests. All 34 finished. The serving comparisons use FP8. All 79 logged CUDA objects were freshly compiled. The 33 sources without GCC profile counts were the same as in R11. Run-to-run timing, code layout and choice of generated tokens can all affect comparisons.

## Image timing

Each of four processes started fresh in A, B, B, A order. Each processed one initial logo, the same five images one at a time in forward and reverse order, then three groups. The first group contained a chart, a tiny image and a logo. The other two groups contained the same detail and A4 pages in opposite orders. A negative time change means faster. The pooled percentage uses summed times on each side. The individual rows and the aggregate rows in [the timing table](image-timing.csv) overlap. See [all 56 timed image calls in order](image-order.csv) for the first and repeated observations.

- **First image** includes initial setup in that process. File cache contents were left alone. A first image does not necessarily require a disk read.
- **Warm singles** average ten fresh image encodes per process. The engine rereads the streamed vision weights. The file cache can serve the bytes.
- **Groups** measure one command for the entire group, including file I/O. Each output is compared with the same build's standalone encoding at the chosen precision.
- **Answer time** measures five separate questions in each process after the image features are ready. The questions check 16 known fields. The repeated fields measure consistency on the same examples.
- **Additional pages** use [eleven image combinations](image-groups.csv), including a repeated maximum-size page. This compares one earlier sealed R11 run with one later candidate run. The groups overlap with the main comparison and should be reported separately.
- **API time** includes request handling. The [four HTTP checks in both orders](multi-http-both.csv) use a fresh server per build. The [first order](multi-http.csv) also shows individual image-preparation times. The image columns measure server media preparation, including cache reads and assembly. Wall time covers the whole request. Only the sheet request generates an answer. The other three requests count tokens.

## Precision and correctness

The original engine uses BF16 for the streamed image encoder. In this build an image with at least 1,088 fitted cells uses scaled FP16 projections and tiled attention. Smaller images and the resident encoder use the previous path. A cell covers four 14-pixel patches after fitting. Both precision paths accumulate in FP32. The encoder preserves order when images of different sizes share a pass.

The existing thresholds require mean row cosine of at least 0.995 and relative L2 error at most 0.10 against a separate CPU FP32 calculation. [The agreement table](image-agreement.csv) includes the lowest row cosine so a high average cannot hide outliers. Chart, logo, A4 and detail have independent reference calculations. The tiny image is a shape and reproducibility control. The test compares the candidate with R11, the selected precision reference and repeated outputs separately. Matching a precision reference permits changes from R11 on the larger images.

The cutoff was selected on this machine. At 1,024 cells the tiled route was 16.64 and 8.71 ms slower in the two test orders. At 1,088 it was 0.93 and 2.73 ms faster. At 1,118, the size of the chart, it was 11.69 and 5.78 ms faster. These tuning measurements preceded the change to smaller buffers. The crossover can move with the computer, image shape and cache state. The cutoff does not change with cache state.

## How the image tests fit together

The separate [buffer trial](buffer-trial.csv) measures one change inside the image encoder. Both sides already use the 1,088-cell cutoff. The comparison starts after image preparation and stops after the encoder returns the output rows and markers. One executable switches between two full host buffers and two smaller ones. It checks the selected branch, transferred byte count, output rows and markers. It excludes four setup calls, then alternates A, B, B, A, B, A, A, B for each of eight cases. All 32 adjacent pairs favored the smaller buffers. Total time fell from 9.433 to 8.396 seconds. This measures cached encoding in a dedicated test program. The main tables above compare complete optimized engines.

On this pack, two full pinned host buffers require 218,136,576 bytes. Two smaller buffers require 73,400,320 bytes. The saving is 138.03125 MiB of temporary system memory. The GPU still has space for full layers. Each of 30 layers moves in three pieces, for 90 copies totaling the same 3,272,048,640 bytes, excluding the separate global weights. CPU helpers take the largest absolute weight across all pieces before the GPU uses the scale.

The smaller buffers require a supported layer layout, two GPU buffers, a successful pin and enough system and cgroup memory. The one-slot, no-spill path also checks whether the largest file span in the first layer has clean pages in the OS cache. This sample cannot prove the whole pack is resident. A failed or unsupported sample keeps the full buffers. The file reader can still use direct I/O when the file cache is unsuitable. No weights or completed image outputs are carried over by the temporary buffers.

## Text tests

| Comparison | Work per build | What to look for |
| --- | --- | --- |
| Fixed generation | 13 inputs with 256 forced rows each, in each of two orders | The same tokens, score rows and expert placement make compute cost comparable. |
| Extended score check | 3,328 rows at width 4 and 16,882 at width 32 in one order | Compare the target and top 256 score records and check for changed outputs. |
| HTTP replies | 42 calls per order, including four regular chats | Measure latency for the whole request and generation speed separately. |
| Sampled replies | Three chats, three prose tasks and two constrained JSON requests per order | Inspect response checks and window counts when token rates change. |
| Native Basalt driver | Conversation, structured output, prose and five prompt lengths per order | Inspect each task, token count and stop condition before using the combined rate. |
| First and repeated reads | Seven fresh texts with 16 forced continuations each | Inspect the first 14,856-token prompt separately from the next prompt of the same length. |

The [text table](text-rates.csv) reports generation rates. The [check records](text-checks.json) also include request timing and quality checks. Where multiple runs are combined, token rate is total tokens divided by total generation seconds. Higher rates are faster. Lower elapsed times are faster. First visible text and first engine token need not occur together, especially with reasoning enabled.

The sampled chats and prose use high reasoning effort, temperature 1, top-p 1, min-p 0.005 and a cap of 1,792 generated tokens. The structured controls use strict JSON schemas. A seed fixes the sampling input, while the engine can change its draft width based on earlier timings. Two runs can accept different numbers of draft tokens or write different answers. The fixed tests address that source of variation. They do not measure the model's general intelligence.

For the [read comparison](read-time.csv) each input has four different tokens after the common opening. A repeated length therefore measures another read with a different continuation. The prompt change applies to eligible single-stream text passes with staging and no spill. The evidence is the timing of the complete build. The timings cannot isolate the contribution of each individual prompt change.

### Reading the native Basalt results

The [native rates](native-rates.csv), [native read times](native-reads.csv) and [per-run metrics](native.json) come from local executions of the same Basalt driver, fixtures and model. Each engine has its own freshly trained CPU profile. The measured runs retain timing, finish reason and token counts. The tests did not submit a score to a leaderboard.

The engine logs [recorded all 32 measured prompt reads](native-counters.csv), eight per process. Every reused count was zero. This cross-check matters because upstream [#5258](https://github.com/jesdga95/basalt/pull/5258) discusses reporting of reused counts by the driver. The labels in the driver are nominal lengths. For example, `pp16384` used 14,856 prompt tokens.

A combined rate gives greater weight to a task that generated more tokens. Structured output is much faster than prose because repeated structure is often predictable. If one run writes less structured text, the combined rate can fall even when the individual tasks have similar speeds. The interactive subtotal combines conversation and prose. Read the counts and both test orders alongside it.

In separate diagnostic runs a private copy of the driver recorded the generated token IDs. A second program decoded them with the model’s own tokenizer, required one unwrapped JSON array, checked the terminal stop, and verified all 200 records in order. It checked the six requested fields, rejected duplicate keys and compared the formatted and compact content separately. See [the content checks](structured-content.csv). Those runs can establish correctness only for their own outputs. Raw replies, reasoning, token IDs and model files are excluded from this report.

The [task mix calculation](native-mix.json) applies R11's token counts to the measured rates for each task. For each build, divide the total R11 token count by the sum of each R11 task count divided by that build's rate. This estimate helps explain sensitivity to the task mix. It does not replace the measured combined rate.

## How we looked for regressions

A fixed-generation time increase of 0.65% or a read-time increase of 3% triggered review. For the HTTP tests the thresholds were a 3% chat rate decrease, 3% increase in cold prompt time, 5% increase in time to the first streamed text on chart requests or 4% increase in edit prompt time. The same signal in both orders called for isolating changes. Any new correctness failure, layout change or expert-placement discrepancy required separate inspection regardless of time. These are operational thresholds chosen for the experiment. They are not statistical confidence bounds.

## Scope

All results are for one physical RTX 5090 on the same machine. Other CPUs, multiple GPUs, cold disk throughput and resident vision speed require their own measurements. The 16 fields check the selected images. They cannot establish general OCR accuracy or output equivalence on unseen documents. The test sets overlap, so their percentages and case counts should not be added.
