# R11 and R10 on one RTX 5090

[Guide](../mistral5-nano-5090.md) · [What changed against main](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea/docs/mistral5-nano-5090/vs-main.md) · [Checks](r11-checks.json) · [All 204 HTTP records](r11-requests.csv) · [Measurements](r11-comparison.json)

R11 keeps verified image data during retries, handles interrupted streams more reliably and fixes two sampling issues. In a two-image retry, the server processed only the missing image. R10 processed both again.

On this machine, sampled chat and writing went from **488 to 513 tokens/s** (+5.1%). Excluding the two writing prompts that drove most of the difference leaves a 1.7% gain. The Basalt conversation and prose benchmark was essentially flat at **474 vs 473 tokens/s**. Reading prompts and generating fixed continuations together took **0.27% less time**. Very short replies sometimes needed extra steps.

## How to read these results

We ran plain **Mistral 5 Nano Heretic** with dynamic streamed vision, no Engram, one slot, automatic expert placement, FP8 KV, a 1,048,576-token limit, 15 CPU workers and speculation level 4. The AMD EPYC 4585PX machine had 48 GiB of RAM and one overclocked RTX 5090 with 32 GiB of VRAM. The **600 W** setting was a power limit. We did not measure energy consumption.

The main performance tables each cover fresh processes in both orders. The separate follow-up on the shortest replies ran once per build. The R10 first column compares R11 with R10 when R10 ran first. The R11 first column uses the reverse order. Rates divide total tokens by total time. Latencies are totals unless marked as medians. **Lower times and higher rates are better.** Two orders can expose a large ordering effect but give limited precision for small changes.

These measurements compare the two optimized builds on this machine. The [comparison with main](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea/docs/mistral5-nano-5090/vs-main.md) covers source differences. Historical results on other pages describe the binaries named on those pages.

## Chat and writing

The sampled panel used the same three chat and three prose requests per order on both builds. We used high reasoning effort, temperature 1, top-p 1, top-k 0, min-p 0.005, fixed seeds and a 1,792-token cap. Generation includes reasoning. The first piece of a streamed reply can therefore precede the first visible answer by seconds. The JSON row is a separate pair of schema checks per order. These totals exclude the warmup.

| Measure | R10 | R11 | Pooled change | R10 first | R11 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| All sampled answers · tokens/s | 488.10 | 513.04 | +5.11% | +1.06% | +9.17% |
| Chat · tokens/s | 487.38 | 495.18 | +1.60% | +2.28% | +1.01% |
| Prose · tokens/s | 488.77 | 530.69 | +8.58% | -0.02% | +17.40% |
| All sampled answers · wall ms | 42,273.3 | 39,803.1 | -5.84% | -0.83% | -10.49% |
| Median first output · ms | 72.52 | 69.58 | -4.05% | -1.85% | -5.11% |
| Median first visible · ms | 2,911.14 | 2,814.21 | -3.33% | -0.56% | -5.06% |
| JSON checks · wall ms | 713.4 | 692.7 | -2.90% | +2.32% | -7.53% |

| Group | Tokens, R10 → R11 | Steps, R10 → R11 | Tokens per step | ms per step |
| --- | ---: | ---: | ---: | ---: |
| Chat | 9,774 → 9,569 | 5,227 → 5,108 | 1.870 → 1.873 | 3.837 → 3.783 |
| Prose | 10,401 → 10,372 | 5,555 → 5,042 | 1.872 → 2.057 | 3.831 → 3.876 |

R11 finished the 12 sampled requests in **39.80 seconds**. R10 took **42.27 seconds**. Nine pairs ran faster by tokens per second. The models produced different answers in every pair. Each returned visible text on all 12 calls. Eleven ended naturally, and `short-prose1` reached the cap on both builds when R10 ran first.

**Two writing prompts explain much of the gain.** In the R11-first run, `short-prose1` and `short-prose2` together took 490 fewer verification steps and saved 1.55 seconds of generation time. Omitting those two prompts in *both* orders as a sensitivity check moves the overall rate difference from +5.11% to +1.74%. The complete results above include them.

Each step took about the same time on average, 3.834 ms on R10 and 3.829 ms on R11. R11 kept about 5% more tokens per step. How well Nano predicts the next part of an answer matters even when the input and random seed match.

## Vision and streaming

Each order included 42 calls per build. The panel totals include a warmup, token counting, three deliberately invalid requests and the other API checks. The rows describe selected parts of the panel and should not be added together. For charts we sum the time to the first streamed output on each of six image requests per order.

| Measure | R10 | R11 | Pooled change | R10 first | R11 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 84 calls · wall ms | 44,881.6 | 45,032.0 | +0.34% | +0.55% | +0.12% |
| Short replies · tokens/s | 477.35 | 478.51 | +0.24% | +0.32% | +0.17% |
| Short replies · median first output ms | 38.59 | 38.00 | -1.52% | -1.77% | -1.81% |
| Short replies · median first visible ms | 404.37 | 398.64 | -1.42% | -1.54% | +0.47% |
| New documents · prompt ms | 5,218.0 | 5,214.0 | -0.08% | +0.14% | -0.30% |
| Edits · prompt ms | 7,569.1 | 7,530.9 | -0.50% | -0.24% | -0.76% |
| Conversation switches · prompt ms | 2,005.3 | 2,000.4 | -0.24% | -0.86% | +0.37% |
| Logo requests · wall ms | 7,442.6 | 7,464.4 | +0.29% | +0.22% | +0.36% |
| Six charts per order · total first output ms | 11,346.6 | 11,336.7 | -0.09% | +0.08% | -0.25% |

The two builds handled the same requests and reused the same number of input tokens. The four short chats together finished a little faster in each order. The complete API panel took 27 ms longer in one order and 123 ms longer in the other. One crop request accounted for 66 ms of the second difference. This panel includes network, CPU and GPU work on the same machine.

<details>
<summary>Why the shortest replies sometimes took longer to generate</summary>

We looked separately at 31 streaming requests per order with at most 48 generated tokens per build, excluding the warmup. Most of these calls spent far more time reading than answering. Both builds returned the same visible text on all 58 pairs that showed an answer. The other four pairs reached their 24-token cap during reasoning.

| Same short requests, both orders | R10 | R11 |
| --- | ---: | ---: |
| Tokens generated, including reasoning | 1,548 | 1,561 |
| Verification steps | 717 | 760 |
| Generation rate | 420.90 tokens/s | 406.03 tokens/s |
| Total time in the client | 38.075 s | 38.218 s |

R11 generated **3.53% fewer tokens per second** here. The median difference in total wait per call was **+0.92 ms**. Even for the 48 identical answers including reasoning, R11 needed 30 more verification steps. It spent 88 ms longer generating them, although the whole requests finished 24 ms sooner in total.

Nano adjusts how many tokens to try at a time using the cost and acceptance of earlier steps. This can change even with the same seed. To check the slowdown, we ran a separate follow-up with fresh processes in the order below. Each processed the same 42 calls. We kept the same 31 request names for the comparison.

| Follow-up, in run order | Verification steps | Generation rate | Client time |
| --- | ---: | ---: | ---: |
| R11 | 372 | 412.06 tokens/s | 19.164 s |
| Five-change build | 398 | 405.86 tokens/s | 19.195 s |
| R10 | 391 | 411.98 tokens/s | 19.052 s |

This time R11 needed fewer steps than R10, and the rates were almost identical. Taking out half the changes did not help. The small wait difference remains worth watching. We kept this follow-up separate from the original results. The [checks file](r11-checks.json) includes the individual records under `short_reply_followup`.

</details>

For an image retry we also tested the case where the server still holds one of two images. In a controlled test with a counting encoder, R10 re-encoded both. R11 re-encoded only the missing image and preserved the other image’s rows and identity. This held for both the built-in and the separate encoder paths. Saving one call in that scenario does not predict a percentage change in request time.

Across requests that had visible text from both versions, the visible text hashes matched on **64/68** in the API panels and **5/18** in the sampled panels. These counts include eligible warmups and checks. A changed response can affect time or length. The hashes do not grade the answer.

## Basalt benchmark

Each build ran one conversation, one structured output and one prose task in each order. Interactive generation combines conversation and prose. The three-task rate also includes the structured task, which can accept many proposed tokens at once.

| Measure | R10 | R11 | Pooled change | R10 first | R11 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversation · tokens/s | 459.92 | 458.72 | -0.26% | +1.54% | -2.00% |
| Structured · tokens/s | 2,071.22 | 2,079.87 | +0.42% | +0.89% | +0.04% |
| Prose · tokens/s | 489.31 | 489.07 | -0.05% | +2.19% | -2.19% |
| Conversation and prose · tokens/s | 473.61 | 472.87 | -0.16% | +2.05% | -2.35% |
| All three · tokens/s | 1,129.41 | 1,139.09 | +0.86% | -1.03% | +2.65% |
| Five cold reads · tokens/s | 20,264.3 | 20,250.1 | -0.07% | -0.31% | +0.16% |

| Group | Tokens, R10 → R11 | Steps, R10 → R11 | Tokens per step | ms per step |
| --- | ---: | ---: | ---: | ---: |
| Conversation | 2,400 → 2,400 | 1,219 → 1,255 | 1.969 → 1.912 | 4.281 → 4.169 |
| Structured | 14,087 → 14,437 | 785 → 789 | 17.945 → 18.298 | 8.664 → 8.798 |
| Prose | 2,226 → 2,235 | 1,193 → 1,233 | 1.866 → 1.813 | 3.813 → 3.706 |
| Conversation and prose | 4,626 → 4,635 | 2,412 → 2,488 | 1.918 → 1.863 | 4.050 → 3.940 |
| All three | 18,713 → 19,072 | 3,197 → 3,277 | 5.853 → 5.820 | 5.183 → 5.109 |

The order changed the result. Across all three tasks, R11 generated 2.65% more tokens per second when it ran first and 1.03% fewer when R10 ran first. In the conversation and prose tasks, the direction flipped. R11 ran each verification step faster in both orders but accepted fewer tokens per step.

**Why the totals can look different from chat.** The structured task often copies a long run of tokens in one step. A longer structured answer puts more of that fast work into the total. In the R11-first comparison, R11 produced 7,839 structured tokens and R10 produced 7,489. In the other order, both produced 6,598. This is one reason to look at the separate rates before using the combined score to predict chat speed.

### Reading prompts

The benchmark requests nominal sizes of 1K, 2K, 10K, 16K and 64K. The rows below use actual input token counts. Each time is the sum of two cold reads per build.

| Measure | R10 | R11 | Pooled change | R10 first | R11 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 958 tokens · prompt ms | 613.0 | 613.0 | +0.00% | +0.66% | -0.64% |
| 1,884 tokens · prompt ms | 656.0 | 665.0 | +1.37% | +3.40% | -0.60% |
| 9,297 tokens · prompt ms | 1,074.0 | 1,073.0 | -0.09% | +0.00% | -0.19% |
| 14,856 tokens · prompt ms | 1,234.0 | 1,226.0 | -0.65% | -0.81% | -0.49% |
| 59,331 tokens · prompt ms | 4,943.0 | 4,949.0 | +0.12% | +0.20% | +0.04% |

## Fixed replay

We supplied the exact same next 256 tokens for each of 13 continuations. Each build processed 3,328 positions and 1,220 verification steps per order. The engine also wrote the target and top 256 scores. That extra work makes these times different from normal generation. Each cell totals both orders except the two order-specific changes.

| Measure | R10 | R11 | Pooled change | R10 first | R11 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| All continuations · ms | 17,496.2 | 17,378.9 | -0.67% | -0.48% | -0.86% |
| Two at a time · ms | 5,802.2 | 5,745.9 | -0.97% | -0.83% | -1.11% |
| Three at a time · ms | 7,708.4 | 7,651.7 | -0.74% | -0.58% | -0.89% |
| Four at a time · ms | 3,985.6 | 3,981.3 | -0.11% | +0.24% | -0.46% |
| Without the first case · ms | 16,232.5 | 16,113.7 | -0.73% | -0.52% | -0.94% |
| Prompt reads · ms | 6,101.8 | 6,156.4 | +0.89% | +0.90% | +0.88% |

The **same continuation** took less time to generate in both orders. Eleven of the thirteen cases improved on average. Reading the prompts took 0.89% longer. Adding the two engine timers gives 23.598 seconds on R10 and 23.535 on R11 across both orders, a difference of 63 milliseconds (0.27%). This is a small change. It excludes server and network time.

**Standard source build.** As a separate check we used `./build-nano` without profile training on the same machine. The same recorded scores and image matched. Generation time changed by -1.15% with R10 first and -0.97% with R11 first, -1.06% across both orders. The figures above use the profiled builds. The [standalone records](r11-checks.json) include both source-build comparisons under `standard_build`.

## Finding the slowdown

The first build combined ten upstream changes. With an ordinary build, the fixed replay took 0.213% longer across both orders. After profile training that gap reached **0.885%**, slower in both orders. We stopped before the longer panels.

We kept five changes and checked again. The gap narrowed to **0.599%**, still concentrated in cases that needed more CPU work. The two remaining sampler fixes alone took **1.275%** longer, with all 13 cases slower both ways. The smaller builds lacked the proposed GPU merge and CPU job sort. Removing those changes had not removed the slowdown.

In all three new binaries, GCC processed one term per iteration in a frequently used CPU loop for MXFP4 weights. In the previous optimized R10 binary it processed two. The source for this loop was identical. We changed the source to explicitly handle two terms in the original order, starting with one term when the count is odd. We also spelled out the original addition order. Then we restored all ten contributions and built fresh profiles.

The comparison with the original ten-change build isolates one **source** difference. Each build had its own training run, so differences in layout and other compiler decisions can still contribute.

With all ten changes and the explicit CPU loop, the fixed generation test took **0.67% less time than R10**. The six cases with the most expert misses improved by 0.75%. The other seven improved by 0.60%. The earlier slowdown had concentrated in the first group.

The same cases took 1.15% less time than in the initial profiled build with all ten changes. R10 itself took 0.40% longer in this later session. Both comparisons support keeping the loop. Individual requests can still get slower.

<details>
<summary>Initial group, smaller groups and per-order numbers</summary>

### Fixed continuations during bisection

Every arm replayed 3,328 forced tokens in the same 1,220 verification windows. Times include score writes. A is the R10 control. B is the candidate. Positive percentages mean longer decode.

- **Plain 10** includes [#4203](https://github.com/jesdga95/basalt/pull/4203), [#4745](https://github.com/jesdga95/basalt/pull/4745), [#4932](https://github.com/jesdga95/basalt/pull/4932), [#4944](https://github.com/jesdga95/basalt/pull/4944), [#4976](https://github.com/jesdga95/basalt/pull/4976), [#4997](https://github.com/jesdga95/basalt/pull/4997), [#5036](https://github.com/jesdga95/basalt/pull/5036), [#5095](https://github.com/jesdga95/basalt/pull/5095), [#5110](https://github.com/jesdga95/basalt/pull/5110), [#5118](https://github.com/jesdga95/basalt/pull/5118).
- **Profiled 10** includes [#4203](https://github.com/jesdga95/basalt/pull/4203), [#4745](https://github.com/jesdga95/basalt/pull/4745), [#4932](https://github.com/jesdga95/basalt/pull/4932), [#4944](https://github.com/jesdga95/basalt/pull/4944), [#4976](https://github.com/jesdga95/basalt/pull/4976), [#4997](https://github.com/jesdga95/basalt/pull/4997), [#5036](https://github.com/jesdga95/basalt/pull/5036), [#5095](https://github.com/jesdga95/basalt/pull/5095), [#5110](https://github.com/jesdga95/basalt/pull/5110), [#5118](https://github.com/jesdga95/basalt/pull/5118).
- **Profiled 5** includes [#4745](https://github.com/jesdga95/basalt/pull/4745), [#4932](https://github.com/jesdga95/basalt/pull/4932), [#4997](https://github.com/jesdga95/basalt/pull/4997), [#5110](https://github.com/jesdga95/basalt/pull/5110), [#5118](https://github.com/jesdga95/basalt/pull/5118).
- **Profiled 2** includes [#4745](https://github.com/jesdga95/basalt/pull/4745), [#4932](https://github.com/jesdga95/basalt/pull/4932).
- **Profiled 10 + loop** includes [#4203](https://github.com/jesdga95/basalt/pull/4203), [#4745](https://github.com/jesdga95/basalt/pull/4745), [#4932](https://github.com/jesdga95/basalt/pull/4932), [#4944](https://github.com/jesdga95/basalt/pull/4944), [#4976](https://github.com/jesdga95/basalt/pull/4976), [#4997](https://github.com/jesdga95/basalt/pull/4997), [#5036](https://github.com/jesdga95/basalt/pull/5036), [#5095](https://github.com/jesdga95/basalt/pull/5095), [#5110](https://github.com/jesdga95/basalt/pull/5110), [#5118](https://github.com/jesdga95/basalt/pull/5118) and the two-term CPU loop.

| Set | Order | R10 ms | Candidate ms | Change | Higher six | Lower seven | Width 2 | Width 3 | Width 4 | Slower cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 10 | AB | 8765.5 | 8810.0 | +0.508% | +1.246% | -0.201% | -0.117% | +0.681% | +1.081% | 9/13 |
| Plain 10 | BA | 8807.5 | 8800.4 | -0.081% | -0.032% | -0.127% | -0.665% | +0.243% | +0.144% | 3/13 |
| Profiled 10 | AB | 8719.1 | 8781.4 | +0.715% | +1.356% | +0.101% | +0.308% | +0.460% | +1.797% | 9/13 |
| Profiled 10 | BA | 8707.4 | 8799.3 | +1.055% | +1.937% | +0.215% | +0.076% | +0.950% | +2.689% | 11/13 |
| Profiled 5 | AB | 8711.6 | 8764.1 | +0.603% | +1.084% | +0.143% | -0.097% | +0.639% | +1.552% | 10/13 |
| Profiled 5 | BA | 8718.6 | 8770.5 | +0.595% | +1.191% | +0.027% | +0.145% | +0.701% | +1.044% | 10/13 |
| Profiled 2 | AB | 8709.5 | 8791.2 | +0.938% | +1.483% | +0.419% | +0.772% | +0.667% | +1.706% | 13/13 |
| Profiled 2 | BA | 8718.0 | 8858.5 | +1.612% | +2.474% | +0.790% | +1.428% | +1.360% | +2.365% | 13/13 |
| Profiled 10 + loop | AB | 8731.5 | 8690.0 | -0.475% | -0.371% | -0.575% | -0.832% | -0.577% | +0.242% | 3/13 |
| Profiled 10 + loop | BA | 8764.7 | 8688.9 | -0.865% | -1.122% | -0.617% | -1.108% | -0.894% | -0.455% | 2/13 |

| Set | Mean R10 ms | Mean candidate ms | Change | Higher six | Lower seven | Slower both orders | Without highest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 10 | 8786.50 | 8805.20 | +0.213% | +0.605% | -0.164% | 3/13 | +0.077% |
| Profiled 10 | 8713.25 | 8790.35 | +0.885% | +1.646% | +0.158% | 9/13 | +0.584% |
| Profiled 5 | 8715.10 | 8767.30 | +0.599% | +1.138% | +0.085% | 9/13 | +0.457% |
| Profiled 2 | 8713.75 | 8824.85 | +1.275% | +1.978% | +0.605% | 13/13 | +1.143% |
| Profiled 10 + loop | 8748.10 | 8689.45 | -0.670% | -0.748% | -0.596% | 2/13 | -0.788% |

The six highest miss counts per layer per window occurred at replay positions 7, 11, 10, 9, 8, 13, in descending order. The last column omits position 7. Rank is (lookups − hits) / (28 × windows). The groups overlap the width breakdown, which includes four width-2 cases, six width-3 cases and three width-4 cases.

All 20 arms matched the same ordered inputs, emitted tokens, 566,237 hits, 669,905 lookups and recorded score and logo digests. Mean changes compare the two mean durations. Each build has two orders on one machine. Differences can also reflect compiler training and code placement. Each comparison covers the entire indicated set.

#### Profiled 10 compared with Profiled 10 + loop

| Order | Before ms | With loop ms | Change | R10 change | Relative change | With loop vs R10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AB | 8781.40 | 8690.00 | -1.041% | +0.142% | -1.181% | -0.475% |
| BA | 8799.30 | 8688.90 | -1.255% | +0.658% | -1.900% | -0.865% |
| Mean | 8790.35 | 8689.45 | -1.148% | +0.400% | -1.542% | -0.670% |

The first change compares the two candidate times. Relative change compares each candidate divided by its own R10 time. The source change pairs terms in the CPU down projection. Each build also used fresh compiler profiles. The comparison covers separate sessions and cannot isolate the effect of the loop.

</details>

## Correctness and limitations

**Text.** We forced the same next tokens in 37 conversations. At all 20,210 positions, the recorded target and top 256 scores matched R10 byte for byte. The file digest is `0db534cf89ef587236d4aec9da0d745964c665c68602ebe5104d83bb30df668d`. This checks a known sequence. It cannot establish whether a fresh answer will be better or worse.

**Vision.** The service logo and both standalone image encodings matched their R10 records. R10’s independent comparison against a higher-precision reference scored **0.999563** mean cosine similarity on the logo and **0.993662** on the chart, below the **0.995** target for the chart. We matched the archived outputs and did not repeat that reference calculation. The chart limitation remains.

**Server and kernels.** All 13 selected native tests passed with the GPU available. The tests cover cancellation before dispatch, cached prompt handling, sampler synchronization and redraws, CPU expert calculations, CUDA arithmetic and graph replay. The separate streamed-vision and full-card fallback tests passed. The full Python server and tools suite reported **4032 passed, 58 skipped, 1 warning, 7352 subtests passed in 93.60s (0:01:33)**. The count includes the tools tests and any optional tests that could run in this environment.

<details>
<summary>CPU arithmetic and timing</summary>

Two programs checked the CPU change. The first compared 74,752 intermediate values and 179,945 writes to overlapping output ranges against scalar results. It found zero bit differences. The [public fixture](../../tools/nano-5090/sectors.cpp) also checked 288 positions in lists of expert jobs and compared 56,064 rows against double-precision calculations. R10 and R11 produced identical 523,264-byte output files. Both had the same error against the higher-precision reference. The largest row error divided by the sum of absolute products was 1.85e-07. The [CPU method](../../tools/nano-5090/sectors.md) explains the test range, including extreme inputs and cancellation.

On logical CPU 9 of the same AMD EPYC 4585PX, we ran a **single-threaded** calculation with a warm matrix. We used the same GCC flags on each build, without profile training, in the order R10, R11, R11, R10. Each observation averages 64 calls. The table shows the mean time per call in microseconds. Lower is better.

| Active quartets per list | Active inputs | R10 µs | R11 µs | Time change |
| --- | ---: | ---: | ---: | ---: |
| 1 | 24 | 0.6725 | 0.5905 | -12.20% |
| 16 | 576 | 7.6048 | 7.5337 | -0.93% |
| 32 | 1,152 | 14.4098 | 14.7417 | +2.30% |
| 33 | 1,176 | 14.7487 | 14.3521 | -2.69% |
| 63 | 2,256 | 33.4628 | 33.0626 | -1.20% |
| 64 | 2,304 | 34.1071 | 33.5024 | -1.77% |
| Mixed | 1,141 | 14.8213 | 14.6521 | -1.14% |

The case with 32 quartets took longer on R11 in both pairs. The other shapes varied in how much time they saved. Actual Nano requests mix different inputs and workers with GPU work. The full request timings above measure the user-facing result.

</details>

<details>
<summary>Two CUDA operations in isolation</summary>

Before the CPU adjustment, we measured gate normalization followed by output projection, plus a separate merge of CPU and GPU expert results. At four rows the first operation fell from 4.456 to 3.421 microseconds. In the initial candidate, splitting the second operation took 8.335 microseconds and combining it took 4.3865 microseconds. The merge test starts with CPU results ready and prefetch disabled. A real server can still wait for those results. [Measurements, individual runs and reproduction steps](../../tools/nano-5090/gpu-method.md)

</details>

The tests cover a single RTX 5090. The new sampler fixes can change individual answers when constrained sampling rejects a choice. Matching forced scores does not guarantee the same text on every request. The standalone image encoder retains a known limitation on a large chart, described in the measurements.

## Source and builds

The two optimized engines in the main comparison were compiled for Zen 5 and SM 120 with GCC 16.2.1, CUDA 13.5 and link-time optimization. Each used its own GCC profile followed by its own LLVM BOLT profile. The two passes used the same training inputs for each build. They included long FP8 prompts and shorter INT8 examples, all separate from the performance comparison. No comparison panel used INT8. The [ordinary source build](build.md) skips profile training. See the [profiled build instructions](profiles.md) for the optional second route.

Engine identifiers are `d83aaa63598e014a668fcca34703b5cecd28aeca` for R10 and `e95c038854a9653f67b2a09159c59d209c1694db` for R11. The [public code](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/e62c270bb1632334d83c10c89b7fd0b4b0243fb1) includes two earlier OpenAPI documentation and test changes in its starting point. The code delta from that starting point matches the one added to the measured R10 tree. Git’s full-index binary diff has SHA-256 `f9bc53d20a1fb11a66a6955e5185b9e75c3b901cba7463a8a07678a39a5a32be`. [Source archive and patches](build.md#source-archives-and-patches) · [Full credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea/docs/mistral5-nano-5090/credits.md)

The HTTP tests used each version’s engine and Python server with the same R10 device and vision helpers. Dynamic vision runs in the engine. The native benchmark used each build’s own helpers with text inputs. The replay used the same expert profile with prompt caching disabled. The [comparison data](r11-comparison.json) includes digests of the executables, request inputs and test images.

## Check the records

Run from the source root with Python 3.10 or newer. This checks the recorded revisions, request digests, CSV rows, chart inputs and aggregate calculations. It does not run inference or submit a score.

~~~bash
python3 -IB docs/mistral5-nano-5090/r11_data.py
python3 -IB docs/mistral5-nano-5090/r11_slices.py
~~~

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
