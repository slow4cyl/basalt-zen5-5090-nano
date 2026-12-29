# R12 results on one RTX 5090

> **Archive for Basalt 0.11.0.** For the newer engine, see [Nano 0.12.0.2 on Basalt 0.12.0](0.12.0.2.md#what-to-expect).

[Release notes](r12.md) · [Test method](r12/METHOD.md) · [Contributors](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/5d36809b228e354a991a7d5e20e4c90137f19426/docs/mistral5-nano-5090/credits.md) · [Source comparison with main](vs-main.md)

**R12 helps most when the server sees a new image.** Encoding took about half the time for one warm image and two-fifths the time for a group. Every measured group and every warm single image improved in both test orders. Once the model had the image, answering took about the same time.

Text generation was mixed. Fixed continuations were essentially tied. Conversation and prose in the Basalt driver ran 0.9% faster. Sampled chat and writing ran 1.7% slower. The results support an upgrade for vision. They give text-only users little reason to expect a speed change.

| Measurement | R11 | R12 | Change |
| --- | ---: | ---: | ---: |
| First logo in a fresh process | 283 ms | 220 ms | 22.4% less time |
| Warm image, average of 20 per build | 423 ms | 215 ms | 49.1% less time |
| Image group, average of 6 per build | 1,198 ms | 476 ms | 60.3% less time |
| Four new images, API token count | 1,316 ms | 640 ms | 51.4% less time |
| Same images, cached token count | 25.0 ms | 25.1 ms | 0.4% more time |
| Answer after encoding, six identical replies | 862.5 ms | 862.1 ms | 0.05% less time |
| Whole HTTP test, 84 requests per build | 44.76 s | 42.62 s | 4.8% less time |
| Fixed generation, 6,656 positions | 17.447 s | 17.449 s | 0.01% more time |
| Sampled chat and writing | 518.0 tokens/s | 509.3 tokens/s | 1.7% slower |
| Basalt conversation and prose | 474.4 tokens/s | 478.7 tokens/s | 0.9% faster |

**Checks.** All 20,210 text score rows matched. Each engine got all 16 document fields right in both processes. R12 passed the comparison with a full-precision reference on four images. R11 missed the average requirement on the chart. A fifth, tiny input tested shape and repeatability.

The comparison uses [synthetic0x’s Heretic](weights.md#why-we-use-heretic), streamed vision, one slot, 1M FP8, 15 workers and no Engram. The machine has an EPYC 4585PX, 48 GiB of RAM and one RTX 5090 with a **600 W power limit**. Both releases used separately trained GCC and BOLT profiles. All times compare with R11 on this machine. No upstream leaderboard submission was made.

## Vision

<details>
<summary><b>Which images got faster?</b></summary>

Mean elapsed time per image or group, with two independent engine processes per build. The first logo in each process is counted separately. A chart, a small logo and a tiny input share a single encoder pass even though the chart uses different arithmetic.

| Input | Calls per build | R11 | R12 | Time saved |
| --- | ---: | ---: | ---: | ---: |
| First logo in the process | 2 | 283 ms | 220 ms | 22.4% |
| Warm logo | 4 | 195 ms | 123 ms | 37.0% |
| Chart | 4 | 218 ms | 175 ms | 19.8% |
| Tiny picture | 4 | 191 ms | 120 ms | 36.9% |
| A4 document | 4 | 553 ms | 273 ms | 50.5% |
| Full detail page | 4 | 959 ms | 385 ms | 59.8% |
| Chart, tiny picture and logo | 2 | 592 ms | 175 ms | 70.4% |
| Detail page and A4 | 2 | 1,501 ms | 625 ms | 58.3% |
| A4 and detail page | 2 | 1,501 ms | 627 ms | 58.3% |

The first chart ran after two logos. The first chart averaged 223.00 → 205.55 ms. The repeated chart averaged 212.3 → 143.6 ms. Both runs got faster, with more of the benefit appearing on repeat. The test left the operating system file cache alone.

R12 was faster in all 20 warm single-image comparisons and all six grouped comparisons. Reversing the run order changed the saving on single images from 49.49% to 48.73% and on groups from 60.34% to 60.25%. The same images recur. The sample describes these test cases and hardware.

An additional screen of eleven image combinations took 15.20 → 5.93 seconds in total. All eleven improved. That screen uses an earlier R11 session and a later R12 session. It includes repeated pages and shares inputs with the main test.

[All 56 timed image calls](r12/image-order.csv) · [Two-order summary](r12/image-timing.csv) · [Eleven additional groups](r12/image-groups.csv)

</details>

<details>
<summary><b>Image quality, output order and recovery</b></summary>

The engine uses the previous precision for smaller images. At 1,088 fitted cells and above, the streamed encoder now uses scaled FP16 calculations and processes attention in smaller tiles. The chart, A4 and full detail images therefore produce different internal numbers from R11. Each variant was checked against an independent CPU reference for four images.

| Chart comparison with FP32 | R11 | R12 |
| --- | ---: | ---: |
| Mean row cosine, higher is closer | 0.993662 | 0.999700 |
| Lowest row cosine | 0.183496 | 0.890628 |
| Rows below 0.995, out of 1,118 | 70 | 10 |
| Relative L2 error, lower is closer | 0.073975 | 0.015592 |

The acceptance rule uses the **mean** cosine and overall relative error. R12 passed all four reference images. R11 missed the mean requirement on the chart. Individual rows can still differ. For example, the lowest row on the full detail page scored 0.779423 in R12. The tiny picture checks shape and repeatability only.

Each of four processes answered all 16 checked fields correctly. The five questions per process took 838 → 829 ms on average after encoding. R12 wrote fewer tokens on the two-image questions. For the six pairs with identical complete answers, elapsed time was nearly tied at 862.5 → 862.1 ms. These checks cover the supplied documents and fields.

We also checked 54 image results in batches, eleven media handles, reversed inputs, groups at the size limit and malformed inputs. A separate test compared 27 image occurrences in eleven groups against whole-layer controls. The output rows and separator markers matched bit for bit.

In a seven-call fault test, the same encoder recovered after two simulated read failures. It handled a rejected memory reservation using the original full-size buffers, then used the smaller buffers again. All four successful mixed groups matched the references exactly. This test injected failures in a private build without exhausting system memory.

[Accuracy by image](r12/image-agreement.csv) · [Output checks](r12/image-checks.json) · [Group checks](r12/group-checks.json) · [How the tests work](r12/METHOD.md)

</details>


<details>
<summary><b>First requests, cache hits and actual API latency</b></summary>

A separate client sent the same four requests to each fresh server, reversing build order for the second pair. The initial request counted tokens for four new images. Its measured image preparation fell from 1,276 to 600 ms. The whole request fell from 1,316 to 640 ms. Here “new” means the server had no cached image features. The operating system could still have the weights in its file cache.

| Request | New image encodes | R11 wall time | R12 wall time |
| --- | ---: | ---: | ---: |
| Count four images | 4 | 1,315.99 ms | 640.02 ms |
| Repeat the count | 0 | 24.99 ms | 25.10 ms |
| Ask about the retained sheet | 0 | 897.30 ms | 895.54 ms |
| Return to the original set | 0 | 11.95 ms | 12.03 ms |

For API calls that can reuse every image, almost all the benefit has already been realized. In the broader HTTP test, chart requests took 12.24% less wall time and reached the first streamed output 13.44% sooner. The first streamed output can be reasoning.

[Both client orders](r12/multi-http-both.csv) · [Individual image answers](r12/image-answers.csv) · [All HTTP and sampled rows](r12-requests.csv)

</details>

<details>
<summary><b>Why the encoder takes less time and uses less pinned RAM</b></summary>

The encoder reads a layer once and can apply it to several pictures before moving to the next layer. It can handle small BF16 and large tiled FP16 pictures together, then return the results in request order. The encoder reuses memory when a layer finishes. The maximum device workspace charge remains 916,275,200 bytes. Two full pages used 900,816,896 bytes in the layout test.

On eligible warm reads, two 35 MiB buffers replace 208.03 MiB of pinned host memory. The engine sends each layer in three pieces and waits for the previous transfer before reusing a buffer. The same number of bytes cross to the GPU. In a separate comparison with identical image math, encoding 32 individual and grouped calls took 9.43 seconds with the full buffers and 8.40 seconds with the smaller ones. This test excludes the initial image preparation.

Cold or unsupported systems can still use the full buffers. A clean sample from the first layer is a hint about the cache. It cannot establish that every page in the model is resident. The smaller buffers are temporary CPU memory. They do not increase GPU capacity.

[Buffer timing by case](r12/buffer-trial.csv) · [Selection rules and limits](r12/METHOD.md#how-the-image-tests-fit-together)

</details>

## Fixed replay

The two orders gave opposite results, with R12 taking 0.20% less time in one and 0.23% more in the other. Across both, 13 prompts of 256 positions each took 17,446.9 ms on R11 and 17,449.0 ms on R12. The engine saw the same next tokens and produced identical recorded scores, window counts and tier counts.

The larger single-order check covered 3,328 positions at width 4 and 16,882 at width 32. The target and the top 256 score records agreed at every position. The tests check numerical behavior on those inputs. Matching scores do not guarantee identical sampled replies.

## Text and request timing

<details>
<summary><b>Chat, prose, structured output and short replies</b></summary>

| Workload | R11 tokens/s | R12 tokens/s | Change |
| --- | ---: | ---: | ---: |
| Basalt conversation | 463.42 | 464.32 | +0.19% |
| Basalt prose | 487.10 | 495.16 | +1.65% |
| Basalt structured output | 2,081.06 | 2,057.87 | −1.11% |
| Basalt combined generation | 1,170.25 | 1,166.19 | −0.35% |
| Short chat in the HTTP panel | 483.45 | 479.59 | −0.80% |
| Short chat including a fresh repeat | 483.38 | 480.58 | −0.58% |
| Streaming replies up to 48 tokens | 409.98 | 409.83 | −0.04% |
| High-effort sampled chat and prose | 518.03 | 509.30 | −1.69% |

The short chat repeat used the same four prompts in each test order. Across the original and repeat tests there were 16 paired calls. R12 took 0.21% less wall time overall and produced 37 fewer tokens. For the 62 short streaming replies, all 58 nonempty visible answers matched. Four pairs reached the cap without visible text.

The 12 high-effort sampled pairs came from six prompts in two orders. R12 generated 2.46% fewer tokens per verification step, while a step took 0.79% less time. The net rate fell in both orders, by 2.46% and 0.90%. The 12 pairs all differed in visible output. Total time for these chat and writing calls rose 0.77%. This is a measured slowdown on this sample. It does not isolate an individual code change.

The Basalt driver weights tasks by how many tokens they produced. Holding task counts at R11’s mixture gives estimated rates of 1,170.25 and 1,170.23 tokens/s. The observed rate in the table includes the actual output lengths.

The separate structured-content run checked 200 objects and all six fields per object. Both outputs had exactly 6,459 visible tokens and the same compact JSON digest. The runs used 1,021 and 138 reasoning tokens respectively, plus a terminal stop. These separate traces check content. They do not replace the timed runs.

[Generation rates](r12/text-rates.csv) · [Paired workloads](r12/paired-workloads.csv) · [Repeat check](r12/short-repeat.csv) · [Native rates](r12/native-rates.csv) · [Task mix](r12/native-mix.json) · [Structured output](r12/structured-content.csv)

</details>

<details>
<summary><b>Long prompt reads and repeated prefixes</b></summary>

The first 14,856-token read took 646.4 ms on R11 and 613.7 ms on R12. The next input of the same length took 582.4 and 582.5 ms. The inputs have different continuations. In the native runs all 32 prompt counters recorded zero reuse. The 32.7 ms improvement is one first read. It should not be applied to every request.

We kept both physical staging buffers and moved some routing setup earlier. Only qualifying text passes with one stream, staging and no spill can use the shorter lookahead. The seven-request test also contains lengths outside that route.

[Seven prompt reads](r12/read-time.csv) · [Native prompt timing](r12/native-reads.csv) · [Engine counters](r12/native-counters.csv) · [Full native summary](r12/native.json)

</details>

## Checks and reproducibility

<details>
<summary><b>Verification, regressions and source identity</b></summary>

- The standard engine build passed 157 distinct CPU and five GPU tests. Two CPU doctor checks ran twice. A CPU-affinity subcase needed an allowed CPU number of at least 64 and skipped here. We ran the video fixture separately with FFmpeg and checked frame progress.
- The measured tree with local build products passed 3,047 server tests and skipped 34. The public source checkout passed 3,046 and skipped 36. Both passed 7,009 subtests. The public checkout has an additional OpenAPI schema test.
- The selected build retains R11’s worker parking behavior. Two profiled candidates with a change from [#5165](https://github.com/jesdga95/basalt/pull/5165) took about 0.3% longer on fixed generation. We removed that change and profiled again. Different profiles can affect timing independently of the source change.
- Public code [`bcc9e4ccb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/bcc9e4ccb13a9d2408130dd94b0da4e8fe561143) carries the changes tested on the measured tree `3bc61a76ca`. The public R11 parent already had an extra description of `timings_per_token` in OpenAPI and a test for it. Those remain the only differing build inputs. The two engine patches differ in the blob identifiers on one OpenAPI index line. The release exporter verifies both trees.
- No Engram graft, model data or private prompts are in the release. The [separate Engram comparison](nano-quality.md) used a different experiment.

Run the included calculation from the repository root with Python 3.11 or newer.

~~~bash
python3 -IB docs/mistral5-nano-5090/r12_data.py
~~~

It recomputes the published aggregates and checks request records, source pins and hashes. It does not run the model. The [measurement method](r12/METHOD.md) explains the test sets and timing boundaries.

[Verification script](r12_data.py) · [Comparison JSON](r12-comparison.json) · [Request CSV](r12-requests.csv) · [Checks](r12-checks.json) · [Source and binaries](r12/identity.json) · [Attribution ledger](r12-attributions.json)

</details>
