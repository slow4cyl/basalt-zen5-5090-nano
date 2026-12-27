# Nano answer quality with and without Engram V3

**27 December 2026 · Basalt Nano R10 · One RTX 5090 · 600 W power limit · Maximum reasoning**

**Heretic with Engram V3 answered all 96 main questions correctly.** Its four gains came from naming three moons and giving the Ogg specification number unaided. Plain Heretic recognized all four with choices. Asked to supply the answers itself, it abstained twice and twice listed candidates without choosing.

**BreadChonk v4 with V3 scored 95/96.** It gained one fact and two room bookings but lost a coding point. Its skyline program failed 42 of 43 checks. All four configurations solved every math problem. That single program accounts for the one-point gap at the top. One attempt per question gives little reason to expect the same ranking on a new set.

[Scores](#scores) · [Every difference](#every-difference) · [Paired comparisons](#paired-comparisons) · [Time and tokens](#time-and-tokens) · [Downloads](#model-and-engram-downloads) · [Evidence](#evidence-and-credits)

**Scope.** This is a four-way experiment on two local model conversions. Tests of [jesdga’s original Nano pack](#model-and-engram-downloads) with and without V3 are in progress separately. The experiment leaves the public R10 release unchanged.

## Scores

Each main question earns one point. Each of the four categories contributes 24 points. The [question ledger](nano-quality/questions.md) lists all 96 tasks and 48 separate multiple-choice checks.

| Model | Math and logic | Recall | Code | Tools | Main |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heretic | 24 | 20 | 24 | 24 | **92/96** |
| Heretic + V3 | 24 | 24 | 24 | 24 | **96/96** |
| BreadChonk v4 | 24 | 23 | 24 | 22 | **93/96** |
| BreadChonk v4 + V3 | 24 | 24 | 23 | 24 | **95/96** |

On **89 of the 96 questions**, all four configurations were correct. Seven questions account for all eight misses. Across the four runs that gives 96/96 in math and logic, 91/96 in recall, 95/96 in code and 94/96 in tools. These totals count repeated attempts on the same 24 tasks in each category.

### Recognition with four choices

We asked the math and factual questions again in fresh conversations, this time with four possible answers. The correct position was balanced across letters in each category. No previous answer or score appeared in the new prompt. Seeds were fixed across configurations for each ID. The choice and free-response versions had different IDs and seeds, so a reversal cannot be attributed solely to the options.

| Model | Math | Facts | All graded | Shared only |
| --- | ---: | ---: | ---: | ---: |
| Heretic | 24/24 | 24/24 | **48/48** | **47/47** |
| Heretic + V3 | 24/24 | 24/24 | **48/48** | **47/47** |
| BreadChonk v4 | 23/23 | 22/24 | **45/47** | **45/47** |
| BreadChonk v4 + V3 | 24/24 | 23/24 | **47/48** | **46/47** |

Each run attempted 48 choices. Plain BreadChonk filled the context on **XM14** without finishing. The shared column removes XM14 from all four runs, including the three that answered it correctly. The other 191 choice attempts finished.

## Every difference

The IDs match the [questions](nano-quality/questions.md) and [score files](#evidence-and-credits). Only the configurations named in the last column missed each task.

| Main ID | Task | Where the point was lost |
| --- | --- | --- |
| F06 | Name Saturn XIV from its designation and discovery year | Heretic explicitly abstained. |
| F07 | Name Uranus XVII | Heretic offered two alternatives without choosing. |
| F08 | Name Neptune V | Heretic listed six candidates including the right one. BreadChonk chose a different moon. |
| F21 | Give the RFC number for version 0 of Ogg encapsulation | Heretic explicitly abstained. |
| T01 | Book a video room for seven | BreadChonk failed the action check. |
| T19 | Book a video room for three | BreadChonk failed the action check. |
| C24 | Find the points where a skyline changes height | BreadChonk + V3 passed only the empty input. |

### Recall can change in either direction

**Plain Heretic went from 20/24 to 24/24** when offered choices. Both Heretic runs recognized the same four facts that separated them on free response. The result alone cannot tell us whether V3 changed what the model could retrieve, its willingness to commit, or both.

**Plain BreadChonk recognized the Neptune moon it had missed unaided.** The direction reversed for Saturn and the 1972 Winter Games host. Both BreadChonk runs supplied the Saturn moon unaided and missed it with choices. Giving options changes the task and can introduce plausible distractions. The controls reuse the same underlying questions, so adding their points to the main score would count that material twice.

| Choice ID | What changed from free response |
| --- | --- |
| XF06 | Both BreadChonk runs chose incorrectly. Plain Heretic went from abstaining to correct. |
| XF07 | Plain Heretic chose correctly after leaving two alternatives. |
| XF08 | Plain Heretic and plain BreadChonk both chose correctly. |
| XF15 | Only plain BreadChonk missed the 1972 Winter Games host with choices. |
| XF21 | Plain Heretic chose correctly after abstaining. |
| XM14 | Plain BreadChonk had solved the free-response version. Its choice attempt was ungraded. |

The disputed facts can be checked against [JPL’s satellite designations and discovery years](https://ssd.jpl.nasa.gov/sats/discovery.html), [the Ogg version 0 specification](https://www.rfc-editor.org/rfc/rfc3533.html) and [Olympedia’s 1972 Winter Games record](https://www.olympedia.org/editions/39). For example, the name BreadChonk gave for Neptune V belongs to Neptune VIII.

### How the close calls were scored

**Manual review.** We shuffled eight distinct responses with model names hidden. They covered ten main answers. Equivalent fractions earned five points across M09 (BreadChonk), M11 (Heretic, Heretic + V3 and BreadChonk) and M21 (Heretic). The other five rulings were the four unresolved Heretic facts and BreadChonk’s wrong F08 answer. A candidate list needed an unambiguous selection. The grader accepted known aliases.

**Code.** Each configuration submitted 24 programs against **1,030 hidden inputs**. A program had to pass every input for its one point. Both Heretic runs and plain BreadChonk passed 1,030/1,030. BreadChonk + V3 passed 988/1,030. All 42 failures came from the nonempty skyline cases. A separate calculation that swept the building endpoints confirmed all 43 expected results.

**Tools.** The simulator required reading both tables before making exactly one correct submission. Each of the 96 tool attempts made one submission and recorded zero invalid calls. Plain BreadChonk passed two of four room tasks and all 20 other tool tasks. Both missed bookings had two eligible rooms at the earliest time, so seat count mattered. The retained grades cannot distinguish a missing prerequisite read from a wrong room or start time. No real booking took place.

## Paired comparisons

Read each row from left to right. A gain is a question only the second configuration got right in that pair. A loss goes the other way. Each comparison covers all 96 main questions. H stands for Heretic, B for BreadChonk v4 and + means V3 enabled.

| First → second | Gains | Losses | Net points | Exact p |
| --- | ---: | ---: | ---: | ---: |
| H → H+ | 4 | 0 | +4 | 0.125 |
| B → B+ | 3 | 1 | +2 | 0.625 |
| H → B | 3 | 2 | +1 | 1.000 |
| H → B+ | 4 | 1 | +3 | 0.375 |
| H+ → B | 0 | 3 | −3 | 0.250 |
| H+ → B+ | 0 | 1 | −1 | 1.000 |

V3 gained **4.17 percentage points** on Heretic and **2.08** on BreadChonk. On the 47 shared choices V3 changed no Heretic grades and gained just XF15 on BreadChonk.

The two-sided exact paired test counts only questions where the grades disagree. For Heretic, all four disagreements favored V3. Under equally likely independent directions, either side winning all four has probability 2/16. Three of those questions are closely related moon identifications, which limits how broadly we can interpret the pattern.

These are exploratory, unadjusted comparisons. We used one seeded attempt per question and configuration. We did not repeat the questions across seeds to measure variability. One item moves a category by 4.17 percentage points, and all configurations were already near the ceiling. No run triggered the [early stopping rules](nano-quality/method.md). This sample cannot establish a general winner.

## Time and tokens

The RTX 5090 reported a **600 W power limit**. We have no power trace or energy measurement for these answers. Each run used MXFP4 weights, FP8 KV, one slot, 15 CPU workers, speculation level 4 and automatic placement with 6,372 initial expert slots. Vision was off. The order was Heretic, BreadChonk, Heretic + V3, BreadChonk + V3.

| Model | Main total | Median main | Choice total |
| --- | ---: | ---: | ---: |
| Heretic | 21m 47s | 4.14 s | 10m 58s |
| Heretic + V3 | 26m 44s | 4.08 s | 14m 44s |
| BreadChonk v4 | 17m 33s | 2.09 s | 12m 23s |
| BreadChonk v4 + V3 | 11m 44s | 2.15 s | 8m 07s |

Times sum wall time for model requests, including every tool continuation. They exclude setup, loading, local tool execution and grading. The choice total includes the time spent on the unfinished XM14. Here is where the main time went, in **seconds**.

| Category | H | H+ | B | B+ |
| --- | ---: | ---: | ---: | ---: |
| Math and logic | 836.16 | 1,150.64 | 902.85 | 560.81 |
| Recall | 96.08 | 19.51 | 7.79 | 7.43 |
| Code | 284.07 | 327.98 | 83.12 | 72.81 |
| Tools | 91.04 | 105.71 | 58.79 | 63.07 |
| **All main** | **1,307.35** | **1,603.84** | **1,052.55** | **704.12** |

**Heretic spent 89.14 seconds on its four missed facts**, nearly 93% of its recall time. With V3 those same four took 8.92 seconds and all passed. The other 20 facts took 6.94 seconds without V3 and 10.59 seconds with it. The time saved on the four facts was outweighed by over five additional minutes on math with V3.

### Why the BreadChonk totals need care

Two unusually long attempts make V3 look faster on aggregate. The table shows how the comparison changes if we remove the same question on both sides for timing only. All original grades and totals above stand.

| BreadChonk comparison | Plain | With V3 | Time change |
| --- | ---: | ---: | ---: |
| All 96 main | 1,052.55 s | 704.12 s | −33.1% |
| Same 95 without M24 | 562.41 s | 609.14 s | +8.3% |
| All 48 choices attempted | 743.10 s | 486.83 s | −34.5% |
| Same 47 without XM14 | 365.73 s | 481.39 s | +31.6% |

- **M24**, a counting problem about repeated letters and position weights, took plain BreadChonk 490.13 seconds and 964,683 generated tokens. It got the answer right. This one question accounted for 46.6% of its main time and 77.1% of its generated main tokens. BreadChonk + V3 answered it correctly in 94.98 seconds.
- **XM14**, a divisibility problem with repeated digits, took plain BreadChonk 377.36 seconds. Of 1,048,484 generated tokens, 1,048,483 were recorded as reasoning. The context filled before the model finished. BreadChonk + V3 finished correctly in 5.45 seconds.

### Generation rate and answer length

| Main questions | Generated tokens | Of which reasoning |
| --- | ---: | ---: |
| Heretic | 679,883 | 674,055 |
| Heretic + V3 | 709,332 | 703,935 |
| BreadChonk v4 | 1,251,247 | 1,246,155 |
| BreadChonk v4 + V3 | 313,936 | 308,459 |

For each main question with at least 128 generated tokens on **both** sides, we divided generated tokens by decode seconds, then divided the V3 rate by the plain rate. We took the median of those same-question ratios.

| Model | Eligible pairs | Slower with V3 | Median rate change |
| --- | ---: | ---: | ---: |
| Heretic | 78 | 77 | −14.1% |
| BreadChonk v4 | 75 | 74 | −14.2% |

The experimental V3 path generated about 14% fewer tokens per second on both models. A shorter response could still finish sooner. The runs used a separate lookup process for V3 and private builds without production profiling. We measured each configuration once in sequence. Changes in speculative decoding, output length and expert placement prevent us from isolating the cost of the lookup itself.

## What we tested

We froze the questions and grading rules before generation. Each configuration started every question in a fresh conversation with the same opening prompt, tokenizer, settings and seed for that ID. Each starting request had zero cached prompt tokens. Tool continuations could diverge as the model chose actions. Across **576 attempts** there were **768 requests**, with three requests per tool task and one per other task.

Maximum reasoning allowed all remaining space in the 1,048,576-token context. There was no separate thinking cap or per-answer timeout. Every attempt recorded reasoning tokens. All 384 main answers and 191 of 192 choices finished. The [method and sources](nano-quality/method.md) detail scoring, the review process and the limits of repeating the experiment.

### How we checked Engram V3

V3 uses recent token history to look up an additional learned signal. A gate determines when to add it. Both recipients used the same donor table and adapter. The experiment followed [nxtlvltech’s PyTorch reference](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/blob/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85/run_engram_pytorch.py#L274-L290), retaining the full gate value at or above 0.705.

The [B-Line block boundary](https://github.com/nxtlvlyt/b-line/blob/8ae57c12482d9d1ad352404dd1128199cfc96829/src/arch/nemochonk/model.cpp#L1238-L1264) maps to just before R10 block 2. The signal went into residual stream 2 during prompt processing and generation. [B-Line’s native gate](https://github.com/nxtlvlyt/b-line/blob/6325dd2d603293c9de4b4dcf9934f8869b109269/src/engram_graft/graft_layer.cpp#L882-L885) subtracts the threshold. [Basalt PR #3932](https://github.com/jesdga95/basalt/pull/3932) describes a separate fit. The scores here apply to the reference rule used in this experiment.

- With the adapter disabled, **56 full prediction rows per model** matched the unmodified engine byte for byte on fixed token streams. Enabling it changed predictions on both models. That check used 4,292 fixed expert slots, separate from automatic placement in the scored runs.
- The reference and experimental path agreed on **78 of 78 sampled gate decisions**, 39 per recipient. The sample included open and closed gates by design. This checks those decisions only. It gives neither a typical activation rate nor a guarantee of identical numerical outputs on every token.

## Model and Engram downloads

These links point to the exact revisions. The four scored configurations used **two locally converted MXFP4 packs**. We link the publishers’ source files for those conversions. The two V3 runs used the same additional files. **The experimental integration is separate from public R10.** Downloading the adapter alone does not enable V3 in that release.

### Nano checkpoints and pack

- **Heretic** · [synthetic0x’s checkpoint and tokenizer](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) · [Basalt conversion guide and pack checksum](weights.md#download-and-convert). The publisher credits [p-e-w’s Heretic project](https://github.com/p-e-w/heretic).
- **BreadChonk v4** · [chleba’s four weight shards, index, parameters and tokenizers, 63.3 GB](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be).
- **Original Mistral 5 Nano Preview** · [Mistral AI’s source checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) · [jesdga’s ready-made Basalt pack, 59.2 GB](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/blob/3a5683425369909fd2b9cb48fb8793567c6e156b/Mistral-5-Nano-Preview-MXFP4.basalt) · [pack notes](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/blob/3a5683425369909fd2b9cb48fb8793567c6e156b/README.md). This pack belongs to the separate comparison in progress.

### Engram V3 and its donor

Hugging Face file pages below show the file size and a download button. The donor shard is **101,535,150,936 bytes**. Check available space before downloading it.

- **nxtlvltech** · [V3 adapter weights, 75.5 MB](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/blob/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85/nemochonk95b_engram_l1_graft_v3.safetensors) · [V3 model card, files and reference code](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/tree/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85).
- **DeepSeek** · [DeepSeek V4.1 Flash 1214 donor shard 47 of 48, 101.5 GB](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/model-00047-of-00048.safetensors) · [matching donor tokenizer, 6.4 MB](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/tokenizer.json) · [donor repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). The experiment used that single shard for the lookup table.

<details>
<summary>Check a download against its SHA-256 digest</summary>

- **Engram V3 adapter** · `a4b95bbabaaa4d95b4cba3642d9ec34ac1f1c7d3381f53ec331beeb3f335601c`
- **DeepSeek donor shard 47** · `d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf`
- **jesdga’s original Nano pack** · `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`

</details>

## Evidence and credits

[Every question](nano-quality/questions.md) · [Grading, V3 checks and sources](nano-quality/method.md) · [R10 release](r10.md) · [Full credits](credits.md)

Download the per-question scores and timings as CSV for [Heretic](nano-quality/heretic.csv), [Heretic + V3](nano-quality/heretic-v3.csv), [BreadChonk v4](nano-quality/breadchonk-v4.csv) and [BreadChonk v4 + V3](nano-quality/breadchonk-v4-v3.csv). These records let readers recompute the scores and timings. The experimental integration, hidden test inputs and original responses are outside the release, so the files alone cannot reproduce a complete run.

[jesdga95 and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine, server and conversion tools. [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this edition and conducted the comparison with OpenAI Codex. Thanks to the checkpoint, graft and donor publishers above and the [B-Line contributors](https://github.com/nxtlvlyt/b-line) for their reference work.

**2026 - Mistral.** See the [original license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) and [Heretic attribution and license](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#attribution--license). The linked publishers provide their own terms for each download.
