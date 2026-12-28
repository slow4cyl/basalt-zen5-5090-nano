# How the Nano comparison was run

[Scorecard](../nano-quality.md) · [Every question](questions.md) · [Nano guide](../../mistral5-nano-5090.md)

We gave Stock Nano, Heretic and BreadChonk v4 the same problems twice, once on their own and once with Engram V3. We scored the final answer or action. Each question had the same instructions, sampling settings and starting seed across all six runs. The model could use all the room left in its context to think.

<a name="what-stayed-fixed"></a>
<details>
<summary><strong>Hardware, run order and the two interrupted questions</strong></summary>

| Decision | Setting |
| --- | --- |
| Test date | 27 December 2026 (US Central time) |
| Hardware | AMD EPYC 4585PX, 48 GiB system RAM, one GeForce RTX 5090, 32 GiB VRAM, 600 W limit |
| Engine | Basalt 0.11.0, R10 Nano source, native Zen 5 and SM 120 builds without profile-guided optimization or BOLT |
| Generation | One text slot, vision off, 1,048,576 tokens of context, FP8 KV cache, four speculative positions, 15 CPU workers |
| Placement | Automatic expert cache, 6,372 initial slots, 712 MiB VRAM reserve and 4,096 MiB system RAM reserve |
| Reasoning | Maximum effort, no fixed thinking or output budget, no reserved wrap-up, no user stop sequence or wall-clock answer timeout |
| Sampling | Temperature 1, top-p 1, top-k 0 and min-p 0.005. Each question gets its own seed, shared across models. |
| Isolation | Separate server processes, fresh conversation per problem, no prompt cache or conversation parking. Tool replies carry forward only within their own problem. |
| Repetitions | One result per question per condition. Order was Heretic, BreadChonk v4, Heretic + V3, BreadChonk v4 + V3, Stock Nano, Stock Nano + V3. |

The 600 W figure is the card’s power limit. We did not measure energy per answer. The automatic expert cache can change during generation. Every completed record had reasoning tokens and zero cached prompt tokens.

**Two interrupted questions.** The test client stopped during M15 and during the second turn of T18 while testing Stock Nano without Engram. Both times we preserved every completed result, loaded the same binary and settings in a fresh process and restarted only the interrupted question from the same seed. We excluded the partial M15 request and the two requests from the interrupted T18 conversation from scoring and timing. The score files keep the completed attempts. The service logs and the submitted question records agree on prompt, cached and generated token counts for both Stock Nano runs.

The stock pair came later, after a clean rebuild from the same engine source. The donor file was still downloading during the first part of the Stock Nano run. After the second interruption we ran the test client in a separate service for the remainder of Stock Nano and for all of Stock Nano + V3. We did not control process placement across restarts. Read timing as an observation about these specific answers.

</details>

<details>
<summary><strong>Question order, grading and review</strong></summary>

### Why keep the choices separate?

For each index 01 through 24, the model first worked through a math problem (M), a factual question (F), a programming task (C) and a tool task (T). After all 96 main problems, it alternated four-choice versions of the math and fact questions (XM and XF). Each answer letter was correct six times per 24-question section. Each choice question started a new conversation.

Seeing four candidates can make a hard name easier to recognize. Counting the same fact twice in the main score would also give recall extra weight. The choice round measures how the answer changes when options are present. Its seed is matched across models for that ID, but differs from the free-response seed.

### How one point was awarded

- **Math and logic.** Compare the final value to an exact rational number. Equivalent fractions, integers and exact decimal forms qualify. Thousands separators, common markup and signs are normalized. The model gets no partial credit for a promising derivation.
- **Factual recall.** Compare against a key and allowed aliases after case, accent and punctuation normalization. A completed abstention or a list that leaves the choice unresolved earns zero. Unrecognized wording goes to review.
- **Programming.** Extract one Python 3.14 `solve(data)` function. Run it on the entire task’s hidden input set. The caller compares JSON results outside the execution environment. Lists must have the right order, length and values. For an expected integer, a float with the same whole value passes. A Boolean fails. One failed input costs that task’s single point.
- **Tools.** The model can read two named tables and submit a code plus integer. The simulator checks that it read both tables before submitting and made exactly one valid submission with the expected pair. A statement of success cannot substitute for the action. No calls affect real accounts or bookings.
- **Choices.** Accept the correct letter or the unambiguous full text of an option. Unrecognized notation goes to review.

The programming cases span 24 functions and 1,030 hidden inputs, with 42 to 45 inputs per function. Each answer ran in a disposable process with no network, a read-only runtime, 512 MiB address space, 20 CPU seconds and a 40-second process timeout. These limits start when executing submitted code. They place no time limit on the model generating it.

### Review and missing answers

We scored final answers, program outputs and tool actions. Reasoning text played no part in grading. Unclear answers were grouped by question and identical response, assigned random labels and reviewed without the model name. A matching fraction earned the same point whether the model wrote plain text or LaTeX. The per-attempt CSV records every reviewed decision.

The test did not force an early answer. An unfinished response stays outside the denominator. For a shared comparison, a question counts only if every model in that comparison finished it. The time and token ledger still includes all attempts. This is why a context-exhausting attempt can affect the measured duration while contributing no grade.

The review took place in two batches. The first covered Heretic and BreadChonk v4. The second covered the two Stock Nano runs. The model labels were hidden inside each batch. OpenAI Codex reviewed the flagged final answers against the answer key. The primary session had seen progress counters, which limits the blinding. A second Codex session checked the six anonymous Stock Nano cards without those counters and agreed on all six.

</details>

<details>
<summary><strong>Paired comparisons, timing and stopping rules</strong></summary>

### Paired comparisons

For each task compare the two verdicts. A gain is a miss becoming a pass. A loss is a pass becoming a miss. Shared passes and shared misses do not help separate the models. The exploratory two-sided exact paired test uses the probability of a split at least as lopsided as the one observed if gains and losses were equally likely.

For example, four changes all in one direction can occur in either direction under that assumption. The probability is 2 out of 16, or 0.125. These comparisons use no correction for multiple comparisons. Several questions share a template, and a different generation seed could change an individual answer. A one-point lead here cannot establish a general intelligence ranking.

### Time and generation rate

The client measured from sending each request to the end of the streamed response. We sum the turns of a task, excluding time spent outside the requests on grading, local tool execution, loading weights or starting a process. Generated tokens include reasoning. They do not measure how much text the reader saw.

To reproduce the speed figures, use only the **96 main questions**. Keep pairs with at least 128 generated tokens on **both** sides. In the CSV files these are the rows with IDs beginning M, F, C or T and a qualifying `generated_tokens` count in both files. For each task divide generated tokens by generation seconds, then divide the V3 rate by the plain rate. Take the median of those ratios. A long repetitive answer can dominate a pooled rate and still contribute only one ratio to the median. The CSV gives the times rounded to milliseconds for wall time and tenths of a millisecond for generation.

Timing is context for the quality results. We did not pin the routes, force the same generated tokens or alternate repeated runs. These durations cannot isolate the intrinsic cost of Engram from differences in generated work, speculative acceptance, placement or system load.

### Checks between answers

We checked for severe regressions every eight questions from question 16 through 96 in the main set and from question 16 through 40 in the separate choice round. The comparison used completed, already graded pairs. Ambiguous answers stayed out until review. Heretic was the starting reference. We also compared BreadChonk + V3 and Stock Nano + V3 with the corresponding plain models.

| Stop condition | Rule |
| --- | --- |
| Accuracy | At least 14 pairs, at least 10 percentage points behind and a one-sided paired exact probability at most 0.025 |
| Sustained slowdown | At least 12 pairs of 128 or more generated tokens each, median rate below 60% of reference, at least three quarters below 65% and no net accuracy gain |
| Incomplete responses | Two unfinished answers in a row trigger a technical stop. A repeating tool loop with at most two distinct calls after ten turns is flagged for review. |

These checks ran between questions. They do not set a deadline for an answer or provide a second significance test.

</details>

<a name="what-engram-changed"></a>
<details>
<summary><strong>How Engram V3 works in this experiment</strong></summary>

The experimental path looks up short patterns in recent text and retrieves learned vectors from a local table. A learned gate decides whether a retrieved vector should influence the model. There is no web search, retrieval of answer keys or second language model generating answers. The intervention changes the inputs to later layers, so even a small number of activations can change the rest of a response.

1. Rebuild the recent suffix from up to 384 confirmed Nano tokens. Keep at most 256 UTF-8 bytes, reset on control tokens and wait for split characters to complete. Reconstruct the history on a new proposal so a rejected draft cannot become history.
2. Tokenize the suffix with the donor tokenizer. A normalization map groups 129,280 entries into 99,092 classes. Use two-, three- and four-token histories with eight hash heads each to look up 24 rows.
3. Each row provides 256 FP8 values and eight scale bytes. Unpack 6,144 values per position. A separate CPU process reads the donor table locally and passes the row bytes to the engine. The table has 384,006,168 rows.
4. Normalize the vector and compute the key and value projections with BF16 inputs and FP32 accumulation. Compare the normalized key with the normalized hidden state of stream 2. The gate is a sigmoid of their scaled dot product plus the learned bias.
5. For valid positions with a gate of at least **0.705**, add the projected value times the learned gain and the full gate value. Other positions receive zero. The adapter strength was 1, with RMS epsilon 0.00001. Other residual streams stay unchanged at the point of injection.

We followed the [V3 PyTorch calculation](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/blob/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85/run_engram_pytorch.py#L274). The [B-Line native gate](https://github.com/nxtlvlyt/b-line/blob/6325dd2d603293c9de4b4dcf9934f8869b109269/src/engram_graft/graft_layer.cpp#L882-L885) subtracts the threshold before scaling. [Basalt PR #3932](https://github.com/jesdga95/basalt/pull/3932) describes another fit. Results here apply to the equation above.

### Why the block number matters

The [B-Line reference parser](https://github.com/nxtlvlyt/b-line/blob/8ae57c12482d9d1ad352404dd1128199cfc96829/tests/nemo_ref.py#L275-L289) counts the opening mixer and feed-forward layer together. [R10](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/8b124a52fcf27164672e660a8cce5ee9a37dfb4a/src/models/mistral5/pack.cpp#L18-L37) gives them separate indices. An early probe inserted the adapter halfway through the pair and recorded zero open gates. We discarded that build before scoring.

The tested path runs immediately before R10 index 2, after both opening layers. That corresponds to [the start of B-Line block 1](https://github.com/nxtlvlyt/b-line/blob/8ae57c12482d9d1ad352404dd1128199cfc96829/src/arch/nemochonk/model.cpp#L1238-L1264). We checked the layer types and kept the published parameters and gate threshold.

</details>

<a name="independent-implementation-checks"></a>
<details>
<summary><strong>How we checked the implementation</strong></summary>

| Check | Evidence |
| --- | --- |
| Token handling | All 261,144 ordinary Nano tokens and 129,280 donor map entries checked. The [UTF-8 reference](https://github.com/nxtlvlyt/b-line/blob/6325dd2d603293c9de4b4dcf9934f8869b109269/src/engram_graft/utf8_bridge.cpp#L135-L205) covered split characters, control tokens, oversized pieces and malformed bytes. |
| Table lookups | 133,272 index comparisons across 190 trials, plus 3,144 directly checked row indices. Replayed prefixes and rejected draft tails were included. |
| CUDA arithmetic | At widths from 1 to 128, the no-op check preserved other streams and a zero-strength adapter left the input unchanged. Active masks agreed with the CPU reference on 128 synthetic positions and 128 positions using real table data. The active counts were 68 and 50 respectively. |
| Inactive path | For each checkpoint, compare a standard build to the graft build with strength zero. Compare every FP32 value across the 262,144-token vocabulary, including the position and target token for each row. |
| Active path | Enable the graft on those same input streams. Check each group’s digest, nonzero activity, finite gate values and sampled layer outputs against the published PyTorch equation. |

The fixed-input check used a separate frozen placement of 4,292 expert slots, zero spill, FP8 KV and the full context. The three streams used 4,119, 233 and 667 input tokens. They scored 32, 16 and 8 positions at widths 4, 2 and 1 respectively. That is **56 rows and 14,680,064 FP32 values per checkpoint**. The inactive path preserved all rows byte for byte. Enabling V3 changed the digest of all three groups on each checkpoint. A changed group digest cannot identify which individual rows changed.

| Checkpoint | Gate decisions agreeing | Active in sample | Largest absolute gate error | Relative L2 error of update |
| --- | ---: | ---: | ---: | ---: |
| Stock Nano | 39/39 | 20 | 0.00001854 | 0.00011993 |
| Heretic | 39/39 | 20 | 0.00001854 | 0.00011993 |
| BreadChonk v4 | 39/39 | 20 | 0.00001854 | 0.00011993 |

The fixed-input sample includes open and closed gates by design. Matching figures from shared input streams are dependent. They do not estimate the usual frequency of activation.

The latest periodic snapshots from the actual scored V3 runs show how often the extra signal was applied while evaluating positions.

| Model with V3 | Valid positions | Open gates | Nonfinite values |
| --- | ---: | ---: | ---: |
| Stock Nano | 1,348,974 | 13,845 | 0 |
| Heretic | 1,649,348 | 17,352 | 0 |
| BreadChonk v4 | 816,187 | 8,039 | 0 |

These counters include rejected speculative work and can omit positions after the final snapshot. They cannot tell us which answer tokens changed or whether a particular lookup improved an answer.

### Fixed-input fingerprints

The sampled gate results happened to agree across the three models. The final vocabulary predictions still differed across models, both with V3 and without it. Each cell shows the first 12 hexadecimal digits of a SHA-256 digest for an ordered group of predictions, including the position and next-token ID for each row. The code compared the full digests.

| Model | Path | 32 rows | 16 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| Stock Nano | Plain and zero strength | `d070c41c032b` | `95112f12a460` | `5d3c2770cdde` |
| Stock Nano | Engram V3 | `b5417f341ab6` | `f4d704dff5d2` | `2337bdd1a21b` |
| Heretic | Plain and zero strength | `2ad229e82229` | `98114e53815e` | `eff217a16179` |
| Heretic | Engram V3 | `08ee7dafa729` | `0268443e6f78` | `0a8b70d0bff1` |
| BreadChonk v4 | Plain and zero strength | `98e45556e7ed` | `464876eef830` | `93da8d9cdea5` |
| BreadChonk v4 | Engram V3 | `ddf62a13cd85` | `e0cd94dc6f78` | `158f5d3225aa` |

The zero-strength path and plain path share a row because they matched on every group. This check verifies the inactive integration and shows that the active one changes the calculation. Only the question results measure whether that change helped.

</details>

<a name="what-can-be-verified"></a>
<details>
<summary><strong>How to audit the numbers and identify the exact builds</strong></summary>

The [question ledger](questions.md) and its CSV files contain every attempt, score, request fingerprint, seed, time, test count and reasoning token count. They allow independent score and timing calculations. They exclude private outputs, reasoning text and hidden programming inputs. The adapter integration was an experimental build. The public R10 download does not include it. Readers can audit the numbers. A full rerun would also require the private integration and original task set.

Each request fingerprint is SHA-256 of the initial request template encoded as UTF-8 JSON with keys sorted, no insignificant whitespace and Unicode left unescaped. It includes the seed, user message, sampling options and any tool schemas. It precedes insertion of the model alias, generated tool calls and replies. Seeds are one plus the first seven hexadecimal digits, interpreted as an integer, of the SHA-256 digest of that same JSON encoding of the array `["Nano-exam-1", id]`.

| Identity | Digest |
| --- | --- |
| Frozen tasks, including grading material | `f2659d19b7878186531d8397d66c319f45b6f703299f9c9110aff8b3ba859f18` |
| Ordered initial templates in the frozen task definition | `67567586e3e7a35a5eeec76f940cb745cd6511d10c664f4b4ba646209af708de` |
| R10 test checkout | `d83aaa63598e014a668fcca34703b5cecd28aeca` |
| Stock Nano executable, SHA-256 | `5bdefe9553a810ed2cf709c281261eb5e91fce050bbddb0657fc336305b9af67` |
| Stock Nano + V3 executable, SHA-256 | `dd2afa25b145e564fbc38aff3f44ee50ade05a773eca598a16babcde5c956312` |
| Heretic and BreadChonk plain executable, SHA-256 | `16a4477f382464fc352f0b267b9b5eca25df774a62ebb93a5af11bd2f6878453` |
| Heretic and BreadChonk + V3 executable, SHA-256 | `adea16dc19a92dec10a8cff7e0a98000224c57c03059109e577d5929cf02c22c` |

The original test checkout and [public R10](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/8b124a52fcf27164672e660a8cce5ee9a37dfb4a) have identical `src`, `include`, `cmake`, `CMakeLists.txt` and `data` Git objects. The differences under `serve` are the OpenAPI description and its test. The private V3 build added the prompt and verification hooks and a CUDA library.

The three pack headers report the same hashes for the four tokenizer sections, the expert weights and their layout. All three GGUF sections have different hashes. These section digests identify the compared inputs, without attributing a score change to a particular tensor.

| Basalt pack | Bytes | GGUF section SHA-256 |
| --- | ---: | ---: |
| Stock Nano | 59,214,119,810 | `376dcdfd8276e7e5d4809499823256bf87c8c65e8c5c9b5ea3fa6666dfa28663` |
| Heretic | 59,214,119,832 | `aa00b3f4b57cb12cbd500233f23140ecf014de7d03edb719564f9f3f920bfbe0` |
| BreadChonk v4 | 59,214,119,811 | `5a9b861185e0e94b1188b683141ac5d6df9be45dd498c73a276767f941580ba6` |

Shared expert section SHA-256 is `c7bfaf96928b8d2021397a14027590308afc614af59dc3dc74caa77051826d31`. The [download section](../nano-quality.md#model-and-engram-downloads) lists the exact sources and the whole-file hashes for the official pack, adapter and donor shard.

</details>

<a name="sources-and-credit"></a>
<details>
<summary><strong>Sources and credit</strong></summary>

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) published Nano Preview. [jesdga](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/3a5683425369909fd2b9cb48fb8793567c6e156b) published the Stock Nano Basalt pack. [jesdga95 and Basalt contributors](https://github.com/jesdga95/basalt) developed the engine. The [fork credits](../credits.md) cover the Zen 5 and RTX 5090 changes.
- [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) published Heretic. [chleba](https://huggingface.co/chleba/breadchonk-nano-95b/tree/784bd1c54195feecb2a77a936db8fa1d108db0be) published BreadChonk v4. We used separate MXFP4 conversions of those checkpoints.
- [nxtlvltech](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/tree/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85) published the V3 adapter and reference. [B-Line contributors](https://github.com/nxtlvlyt/b-line) provided the implementation references for the block boundary, [history handling](https://github.com/nxtlvlyt/b-line/blob/6325dd2d603293c9de4b4dcf9934f8869b109269/src/engram_graft/slot_tracker.cpp#L107-L123) and UTF-8 checks.
- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) published the donor table and tokenizer. The adapter and the donor are separate downloads. No model weights accompany these results.
- The local comparison, task design, instrumented integration and scoring were prepared for this fork by [slow4cyl](https://github.com/slow4cyl) with OpenAI Codex. No model graded another model’s hidden reasoning.

</details>

[Back to the comparison](../nano-quality.md)
