# Nano Variants With and Without Engram V3

## TL;DR

**Stock Nano scored 94/96 without Engram V3 and 95/96 with it.** Heretic went from 92 to **96/96**, the only perfect main score. It also got all 48 multiple-choice questions right. BreadChonk v4 went from 93 to **95/96**, gaining three points and losing one on code.

<img src="nano-quality/overview.png" width="640" alt="Main scores out of 96 and median changes in tokens per second with Engram V3. Stock Nano went from 94 to 95 (up 1), 13.4% slower across 77 matched questions. Heretic went from 92 to 96 (up 4), 14.1% slower across 78 matched questions. BreadChonk v4 went from 93 to 95 (up 2), 14.2% slower across 75 matched questions.">

**The trade-off was speed.** With Engram, all three generated **13–14% fewer tokens per second** on longer answers. That turns a minute of generation into about 70 seconds for the same amount of text, including thinking.

Engram lets Nano look up patterns another model learned. All three gained a point on the same question about a moon of Neptune.

We scored one answer per question at maximum reasoning effort. Multiple choice counted separately. The R10 download does not include Engram.

**Engram is optional.** Match your source archive to the kit for [0.12.0.3](0.12.0.3.md#optional-engram-v3), [0.12.0.2](0.12.0.2.md#optional-engram-v3), [0.12.0.1](0.12.0.1.md#optional-engram-v3) or [R12 on Basalt 0.11.0](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/ce038092a14e944e71f3de6eed552d5811c9fc26/docs/mistral5-nano-5090/engram-v3.md). The scores on this page come from the earlier model comparison. See [0.12.0.2 performance](0.12.0.2.md#what-to-expect) for the plain engine on Basalt 0.12.0.

## Explore the results

<a name="scores"></a>
<details>
<summary><strong>Scores by subject and exactly which answers changed</strong></summary>

Each subject is worth 24 points. A correct final answer, a program that passed all its checks or a properly completed action earned one point.

| Model | Math & logic | Recall | Code | Tools | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock Nano | 24 | 22 | 24 | 24 | **94/96** |
| Stock Nano + V3 | 24 | 23 | 24 | 24 | **95/96** |
| Heretic | 24 | 20 | 24 | 24 | **92/96** |
| Heretic + V3 | 24 | 24 | 24 | 24 | **96/96** |
| BreadChonk v4 | 24 | 23 | 24 | 22 | **93/96** |
| BreadChonk v4 + V3 | 24 | 24 | 23 | 24 | **95/96** |

**All six versions got 89 of 96 questions right in common.** The remaining 7 questions account for all 11 missed points across the six runs.

<img src="nano-quality/changes.png" width="640" alt="Engram V3 gains and losses on the same 24 questions in each category. Stock Nano gained F08. Both runs missed F21. Heretic gained F06, F07, F08, F21. BreadChonk v4 gained F08, T01, T19 and lost C24.">

Each mark is one question. Read left to right from 01 to 24 in each subject. The symbols show gains and losses on the same question when we enabled Engram.

| Model | Gained with V3 | Lost with V3 | Change |
| --- | ---: | ---: | ---: |
| Stock Nano | F08 | None | +1 |
| Heretic | F06, F07, F08, F21 | None | +4 |
| BreadChonk v4 | F08, T01, T19 | C24 | +2 |

Find any ID in the [side-by-side results](nano-quality/questions.md). M means math and logic, F means factual recall, C means Python code and T means simulated actions.

</details>

<a name="every-difference"></a>
<details>
<summary><strong>Why answers lost points and how close calls were scored</strong></summary>

| ID | Task | What happened |
| --- | --- | --- |
| F08 | Neptune V | Stock Nano and BreadChonk v4 each picked a different moon from the one requested. Heretic listed six names, including the right one, without choosing. All three answered correctly with V3. |
| F21 | RFC for the Ogg container | Stock Nano with and without V3 and plain Heretic all declined to give the standard’s number. Describing the format did not answer the question. |
| F06 | Saturn XIV | Heretic explicitly declined to name the moon. |
| F07 | Uranus XVII | Heretic gave two alternatives without choosing one. |
| C24 | Skyline change points including drops to zero | BreadChonk v4 + V3 passed the empty input and failed all 42 nonempty cases. |
| T01 | Schedule a video room for seven | BreadChonk v4 failed the simulated room booking. |
| T19 | Schedule a video room for three | BreadChonk v4 failed a second simulated room booking. |

**Stock Nano.** Both runs got the math, code and action tasks right. On F08 the plain model supplied the name of Neptune VIII when asked for Neptune V. On F21 both versions acknowledged uncertainty and supplied no number. V3 improved unaided recall by one answer.

**Heretic.** The entire four-point gain came from three moons and one internet standard. Twice it had declined to answer and twice it had listed possibilities without selecting one. A list had to identify a single choice to earn credit. We cannot distinguish better recall from a greater willingness to commit.

**BreadChonk v4.** With Engram it got one more fact and two more bookings right. Its new programming miss cost one point. The total of 95 matches Stock Nano + V3, but their misses were different.

### What the checks found

- **Review.** OpenAI Codex checked 16 flagged final answers against the fixed key under random labels. We grouped identical answers to the same question within each batch. The first comparison used eight cards for ten answers. The stock pair used six more cards. A separate Codex session received only those six unlabeled cards and agreed with all six decisions. Eight answers earned credit for exact equivalent fractions on M09, M11 or M21, including LaTeX notation. The other eight were factual misses.
- **Code.** Each version submitted 24 programs. A program had to pass every hidden input to earn its point. Both Stock Nano runs, both Heretic runs and plain BreadChonk v4 passed 1,030/1,030 inputs. BreadChonk v4 + V3 passed 988/1,030. An independent calculation at the building endpoints confirmed the expected results for all 43 skyline inputs.
- **Actions.** All 144 attempts made one submission each and recorded zero invalid calls. The simulator also required both table reads and the correct submission. Plain BreadChonk v4 passed two of the four meeting-room tasks and all 20 other tasks. Both missed bookings had two eligible rooms at the earliest time, so seat count mattered. The saved grades do not distinguish a missing read from a wrong room or time. No actual bookings were made.

</details>

<a name="recognition-with-four-choices"></a>
<details>
<summary><strong>Did showing four possible answers help?</strong></summary>

We asked the 24 math and 24 factual questions again, with options, in fresh conversations. Counting them in the main score would count that material twice. Each answer letter was correct six times per subject. We used a new seed for the choice version and shared it across models.

| Model | Math | Facts | All graded | Same questions |
| --- | ---: | ---: | ---: | ---: |
| Stock Nano | 24/24 | 24/24 | **48/48** | 47/47 |
| Stock Nano + V3 | 24/24 | 23/24 | **47/48** | 46/47 |
| Heretic | 24/24 | 24/24 | **48/48** | 47/47 |
| Heretic + V3 | 24/24 | 24/24 | **48/48** | 47/47 |
| BreadChonk v4 | 23/23 | 22/24 | **45/47** | 45/47 |
| BreadChonk v4 + V3 | 24/24 | 23/24 | **47/48** | 46/47 |

Stock Nano got all 48 choices right on its own. With V3, it scored 47/48. It missed XF07, a question it had answered correctly without choices. Both versions of Heretic got all 48 choices right. Plain Heretic recovered all four facts it missed in the main test when it could choose from a list.

Plain BreadChonk v4 ran out of context on XM14. Its 45/47 counts only the questions it finished. The last column compares the same 47 questions for everyone. On those, BreadChonk v4 gained one correct answer with V3. The V3 run also finished XM14 correctly.

### Where a grade changed after options appeared

N means Stock Nano, H means Heretic and B means BreadChonk v4. A plus sign means V3. A dash means no model in that column.

| ID | Question | Right only with choices | Right only unaided | Unfinished |
| --- | ---: | ---: | ---: | ---: |
| XF06 | Saturn XIV | H | B, B+ | — |
| XF07 | Uranus XVII | H | N+ | — |
| XF08 | Neptune V | N, H, B | — | — |
| XM14 | Rearrange repeated digits for divisibility by 12 | — | — | B |
| XF15 | Winter Games host in 1972 | — | B | — |
| XF21 | RFC for the Ogg container | N, N+, H | — | — |

A model can recognize a name it could not recall unaided. Plausible alternatives can also distract it. We changed the wording and seed when we introduced the options, so this comparison cannot isolate the effect of the options alone.

The disputed facts can be checked against [JPL’s satellite designations and discovery years](https://ssd.jpl.nasa.gov/sats/discovery.html), [the Ogg version 0 specification](https://www.rfc-editor.org/rfc/rfc3533.html) and [Olympedia’s 1972 Winter Games record](https://www.olympedia.org/editions/39). For example, the name Stock Nano and BreadChonk v4 gave for Neptune V belongs to Neptune VIII.

</details>

<a name="paired-comparisons"></a>
<details>
<summary><strong>All 15 model comparisons and how much confidence to place in them</strong></summary>

Read left to right. A gain means only the second version answered correctly. A loss means only the first did. The first three rows compare the same weights with Engram switched on. N means Stock Nano, H means Heretic, B means BreadChonk v4 and + means V3.

| Pair | Gains | Losses | Net points | Exact p |
| --- | ---: | ---: | ---: | ---: |
| N → N+ | 1 | 0 | +1 | 1.000 |
| H → H+ | 4 | 0 | +4 | 0.125 |
| B → B+ | 3 | 1 | +2 | 0.625 |
| N → H | 0 | 2 | −2 | 0.500 |
| N → H+ | 2 | 0 | +2 | 0.500 |
| N → B | 1 | 2 | −1 | 1.000 |
| N → B+ | 2 | 1 | +1 | 1.000 |
| N+ → H | 0 | 3 | −3 | 0.250 |
| N+ → H+ | 1 | 0 | +1 | 1.000 |
| N+ → B | 1 | 3 | −2 | 0.625 |
| N+ → B+ | 1 | 1 | 0 | 1.000 |
| H → B | 3 | 2 | +1 | 1.000 |
| H → B+ | 4 | 1 | +3 | 0.375 |
| H+ → B | 0 | 3 | −3 | 0.250 |
| H+ → B+ | 0 | 1 | −1 | 1.000 |

In a 96-question test, one more correct answer moves the score by 1.04 percentage points. In a 24-question category the same answer moves it by 4.17 points.

The two-sided exact paired test counts only questions where the grades disagree. For Heretic, all four disagreements favored V3. Under equally likely independent directions, either side winning all four has probability 2/16. Three of those questions are closely related moon identifications, which limits how broadly we can interpret the pattern.

These are exploratory, two-sided paired checks. We made no adjustment for comparing many pairs. Several questions share a template. We did not vary the seed within any one question, and most scores are close to the ceiling. The results say which answers changed in this test. They give little evidence about the size of the effect on other tasks.

</details>

<a name="time-and-tokens"></a>
<details>
<summary><strong>Time to answer, reasoning length and generation speed</strong></summary>

The wall times below sum requests, including follow-ups for tool tasks. They exclude model loading, local tool execution and grading. The choice totals include time spent on unfinished answers.

| Model | Main total | Median main | Choice total |
| --- | ---: | ---: | ---: |
| Stock Nano | 19m 50s | 3.65 s | 8m 38s |
| Stock Nano + V3 | 22m 11s | 3.57 s | 11m 02s |
| Heretic | 21m 47s | 4.14 s | 10m 58s |
| Heretic + V3 | 26m 44s | 4.08 s | 14m 44s |
| BreadChonk v4 | 17m 33s | 2.09 s | 12m 23s |
| BreadChonk v4 + V3 | 11m 44s | 2.15 s | 8m 07s |

N means Stock Nano, H means Heretic and B means BreadChonk v4. A plus sign means V3.

| Seconds | N | N+ | H | H+ | B | B+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Math & logic | 807.12 | 954.72 | 836.16 | 1,150.64 | 902.85 | 560.81 |
| Recall | 45.33 | 14.82 | 96.08 | 19.51 | 7.79 | 7.43 |
| Code | 253.04 | 258.33 | 284.07 | 327.98 | 83.12 | 72.81 |
| Tools | 84.88 | 102.68 | 91.04 | 105.70 | 58.79 | 63.07 |
| All main | 1,190.37 | 1,330.54 | 1,307.35 | 1,603.84 | 1,052.55 | 704.12 |

**Stock Nano took 19m 50s on the main set. With V3 it took 22m 11s**, about 2m 20s more using the unrounded totals. The typical answer barely changed, from a median of 3.65 to 3.57 seconds. Just two math tasks, M08 and M24, added about 210 seconds combined, more than the total increase. M04 alone went the other way, from 181.81 to 81.10 seconds.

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

### How long the answers were

| Model | Main tokens | Reasoning included | Choice tokens | Reasoning included |
| --- | ---: | ---: | ---: | ---: |
| Stock Nano | 617,691 | 612,421 | 281,895 | 281,751 |
| Stock Nano + V3 | 591,680 | 586,334 | 305,467 | 305,323 |
| Heretic | 679,883 | 674,055 | 358,902 | 358,758 |
| Heretic + V3 | 709,332 | 703,935 | 404,683 | 404,536 |
| BreadChonk v4 | 1,251,247 | 1,246,155 | 1,253,056 | 1,252,914 |
| BreadChonk v4 + V3 | 313,936 | 308,459 | 224,284 | 224,140 |

Reasoning tokens are included in each total. A long internal calculation can lead to a very short visible answer.

### How quickly the models generated tokens

For each main question with at least 128 generated tokens on **both** sides, we divided generated tokens by decode seconds, then divided the V3 rate by the plain rate. We took the median of those same-question ratios.

| Model | Pairs | Slower with V3 | Median rate change |
| --- | ---: | ---: | ---: |
| Stock Nano | 77 | 75 | −13.4% |
| Heretic | 78 | 77 | −14.1% |
| BreadChonk v4 | 75 | 74 | −14.2% |

For a fixed number of tokens, a 14% drop in generation rate means about 16% more generation time. At 86% of the original rate, output that took 60 seconds takes about 70. The model may also change how long it thinks. Stock Nano used 26,011 fewer main-set tokens with V3 and still took longer overall.

The experimental V3 implementation uses an additional lookup process. The models often generated different amounts of text and took different paths through the engine. These results cannot separate lookup costs from those differences. The [method](nano-quality/method.md) covers timing, rebuilds, interruptions and stopping rules.

</details>

<a name="what-we-tested"></a>
<details>
<summary><strong>Test conditions and evidence that Engram was active</strong></summary>

We fixed the questions and rules before generation. Each run started every task with zero cached tokens, the same initial instructions and the same seed for that ID. Tool interactions could diverge. The six files cover **864 attempts** comprising **1,152 requests across the six runs**, including tool follow-ups. We excluded interrupted conversations and restarted those tasks at the original seed.

One RTX 5090 with a 600 W power limit ran all six conditions. We used FP8 KV, one text slot, 15 CPU workers, vision off, automatic placement and 6,372 initial expert slots. We measured no energy per answer.

The only limit on how long the model could think was the space remaining in its 1,048,576-token context. We set no answer deadline or separate thinking cap. If it ran out of room, we recorded the time and left the answer ungraded.

V3 uses recent token history to look up an additional learned signal. A gate determines when to add it. All three models used the same donor table and adapter. The experiment followed [nxtlvltech’s PyTorch reference](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/blob/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85/run_engram_pytorch.py#L274-L290), retaining the full gate value at or above 0.705.

The [B-Line block boundary](https://github.com/nxtlvlyt/b-line/blob/8ae57c12482d9d1ad352404dd1128199cfc96829/src/arch/nemochonk/model.cpp#L1238-L1264) maps to just before R10 block 2. The signal went into residual stream 2 during prompt processing and generation. [B-Line’s native gate](https://github.com/nxtlvlyt/b-line/blob/6325dd2d603293c9de4b4dcf9934f8869b109269/src/engram_graft/graft_layer.cpp#L882-L885) subtracts the threshold. [Basalt PR #3932](https://github.com/jesdga95/basalt/pull/3932) describes a separate fit. The scores here apply to the reference rule used in this experiment.

- With V3 disabled, all **56 full prediction rows for each model** matched the plain engine byte for byte. Enabling V3 changed the digest of each of the three input groups per model. This separate test used 4,292 fixed expert slots.

- The experimental code and the reference agreed on **117 of 117 sampled decisions** to apply or skip the update. We deliberately included both outcomes. This checks those samples only.

The [method and verification notes](nano-quality/method.md) include gate counts during scoring, test input sizes, numerical tolerances, executable identities and the grading rules.

</details>

<a name="model-and-engram-downloads"></a>
<details>
<summary><strong>Download the three models, Engram V3 and the donor files</strong></summary>

We used the ready-made Basalt pack for Stock Nano, plus local MXFP4 conversions for Heretic and BreadChonk v4. The links below identify the tested revisions. Each Engram run also used the same V3 adapter, donor table and donor tokenizer. **These downloads alone do not add Engram support to R10.**

### Model sources

- **Stock Nano (Mistral 5 Nano Preview)** · [Mistral AI’s source checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) · [jesdga’s ready-made Basalt pack, 59.2 GB](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/blob/3a5683425369909fd2b9cb48fb8793567c6e156b/Mistral-5-Nano-Preview-MXFP4.basalt) · [pack notes](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/blob/3a5683425369909fd2b9cb48fb8793567c6e156b/README.md).
- **Heretic** · [synthetic0x’s checkpoint and tokenizer](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) · [Basalt conversion guide and pack checksum](weights.md#download-and-convert). The publisher credits [p-e-w’s Heretic project](https://github.com/p-e-w/heretic).
- **BreadChonk v4** · [chleba’s four weight shards, index, parameters and tokenizers, 63.3 GB](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be).

### Engram V3 and its donor

Hugging Face file pages below show the file size and a download button. The donor shard is **101,535,150,936 bytes**. Check available space before downloading it.

- **nxtlvltech** · [V3 adapter weights, 75.5 MB](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/blob/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85/nemochonk95b_engram_l1_graft_v3.safetensors) · [V3 model card, files and reference code](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/tree/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85).
- **DeepSeek** · [DeepSeek V4.1 Flash 1214 donor shard 47 of 48, 101.5 GB](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/model-00047-of-00048.safetensors) · [matching donor tokenizer, 6.4 MB](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/tokenizer.json) · [donor repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe). The experiment used that single shard for the lookup table.

### SHA-256 checksums for the downloaded files

- **Engram V3 adapter** · `a4b95bbabaaa4d95b4cba3642d9ec34ac1f1c7d3381f53ec331beeb3f335601c`
- **DeepSeek donor shard 47** · `d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf`
- **jesdga’s original Nano pack** · `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`

</details>

<a name="evidence-and-credits"></a>
<details>
<summary><strong>Individual score files, credits and licensing</strong></summary>

| Variant | Without Engram | With Engram |
| --- | ---: | ---: |
| Stock Nano | [original.csv](nano-quality/original.csv) | [original-v3.csv](nano-quality/original-v3.csv) |
| Heretic | [heretic.csv](nano-quality/heretic.csv) | [heretic-v3.csv](nano-quality/heretic-v3.csv) |
| BreadChonk v4 | [breadchonk-v4.csv](nano-quality/breadchonk-v4.csv) | [breadchonk-v4-v3.csv](nano-quality/breadchonk-v4-v3.csv) |

The six files contain timings, answers marked right, wrong or unfinished, request hashes and review flags. They omit private responses, reasoning text, answer keys and hidden programming inputs. They let readers check the calculations. A full rerun would also require the original tasks and experimental implementation.

[Every question](nano-quality/questions.md) · [Grading, V3 checks and sources](nano-quality/method.md) · [R10 release](r10.md) · [Full credits](credits.md)

[jesdga95 and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine, server and conversion tools. [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this edition and conducted the comparison with OpenAI Codex. Thanks to the checkpoint, graft and donor publishers above and the [B-Line contributors](https://github.com/nxtlvlyt/b-line) for their reference work.

The charts use [Geist and Geist Mono](https://github.com/vercel/geist-font), copyright 2024 The Geist Project Authors, distributed under the [SIL Open Font License 1.1](../../serve/web/fonts/OFL.txt).

**2026 - Mistral.** See the [original license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) and [Heretic attribution and license](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#attribution--license). The linked publishers provide their own terms for each download.

</details>

[All 144 tasks](nano-quality/questions.md) · [Grading and verification](nano-quality/method.md) · [Back to the Nano guide](../mistral5-nano-5090.md)
