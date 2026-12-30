# Mistral 5 Nano precision

What the `mistral5` pack of Mistral 5 Nano Preview costs against the model as the vLLM reference runs it. The release is not
BF16: its routed experts are MXFP4, the format they were trained in, and no BF16 copy of them exists, so the pack's experts are
the release's own bits. The method is the [quality suite](quality-suite.md); the pack and its converter are in
[model file](../model-file/mistral5.md), the model in its [guide](../models/mistral5.md).

## Where each stage rounds

| Part | Format |
| --- | --- |
| Routed experts, and the MTP block's | MXFP4 (E2M1 codes, a power-of-two UE8M0 scale per 32 values), the release's nibbles and scales repacked bit for bit (ggml type 39); no gate matrix, an up and a down |
| Attention, shared experts, dense MLPs, the indexer's queries, the MTP input projection | MXFP8 (E4M3 codes, a UE8M0 scale per 32 values) under the scales the release stores, rounded once from BF16 |
| DeltaProduct projections, output head | MXFP8 with the smallest power-of-two scale per 32 values that brings the largest magnitude within 448, rounded once from BF16 |
| Routers, latent projections, decay and beta projections, the indexer's keys and head weights, token embedding | BF16 as stored |
| Vision tower, merger, adapter | BF16 as stored |
| Norms, convolutions, residual logits, router biases, decay terms | F32 |
| DeltaProduct state | F32 |
| Attention cache | one FP8 (E4M3) row of 528 bytes and one indexer row of 132 bytes a position (the release's own FP8 rows); `--kv int8` stores the attention rows as int8 with the same scales |

Nothing is rounded twice: every MXFP8 tensor comes from the BF16 checkpoint in one step, and a pack holds one copy of each tensor.

- **Decode:** the MXFP8 projections and the routed experts on the card read 8-bit activations,
  normally signed q8_1 codes with one scale per 32 values. Each product quantizes its FP32 input once. CPU experts use 8-bit inputs for the up projection.
  With all experts backed by RAM on one card (including mixed-home single-GPU tiers where GPU homes and RAM together
  hold the layer with no file tier) and AVX2 + FMA or AVX-512 available, the column-major sparse `W_down` kernel
  reads the FP32 squared-ReLU hidden rows directly and skips zero columns. The dense CPU path rounds those rows to Q8_0.
  The AVX-512 MXFP4 sector path for a 768 by 4,096 expert with the ReLU cap of 16
  builds an unsigned plan directly from the nonnegative squared activations. That includes CPU work
  in routed prompt reads. Each block of 32 values uses an FP32 scale of peak / 255.
  Codes round to nearest even after multiplication by 255 / peak. A zero block contributes nothing.
  For peaks below 255 × 2⁻²³, use 127 levels above zero and round the scale to FP16 to preserve
  tiny-block behavior. Values outside the finite interval [0, 256] take the original CPU path.
  This changes the intermediate rounding. It keeps the packed weights and signed Q8_0 format intact.
  On the GPU a complete fused ReLU² sector call uses the same unsigned rule. It writes one
  FP32 scale and 32 unsigned bytes in the existing 36-byte scratch block. The down kernel multiplies
  the signed doubled MXFP4 weights by those unsigned codes. Calls that split the two phases or use
  the unfused path keep signed q8_1 on both sides. The tiny-block rule above uses nearest even
  for codes. A tie can differ from the signed GPU conversion. The prompt MXFP8 kernels and KV formats are unchanged.
  For the Nano sector checks, run the CPU test `mxfp4_cpu_rows_test` and the GPU test
  `native_expert_sector_u8` with CTest. The latter uses synthetic weights and checks
  both the stored activations and the full expert against double precision.
  A second card quantizes an expert's input with the main card's own instruction sequence, so an expert gives the same rows on
  either card. A greedy reply can depend on expert placement because the CPU and GPU products round differently.
  This also applies when automatic placement moves work to temporary GPU copies during a reply.
  Copying the drafter's RAM experts can change its proposals. The target still verifies every token.
- **Output head in decode:** a greedy pick or a list of at most 64 tokens, on one card or a tensor pair, reads two stages.
  Every row is scored from a 2-bit copy, then the rows within 4 logits of the position's 64th best approximate score are
  scored exactly, with the whole head's bits; the other rows keep their approximate logits. The margin is measured, not
  a proven bound: `mx_vhead_parity` finds no row of the true top 64 left out. With pinned experts, one card gave the whole
  head's tokens in eight requests of 250 (greedy, seeded with four `top_k` settings, a JSON schema). Log probabilities,
  grammar redraws, copied logits and one-card batch windows read the whole head, so the scores below do too.
  On one card a `min_p` list with no `top_k` and no `top_p` reads the two stages as well: the rows within 7 logits of the best,
  which hold every token a `min_p` of 0.001 keeps, are scored exactly with a margin of 12: on
  synthetic rows the copy put one 9.3 further below the best than it is, its own error and the best row's together. Five seeded requests of 600
  tokens gave the whole head's tokens.
- **Prompt:** the MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32
  values); the experts run grouped by expert on the int8 tensor cores against their MXFP4 bytes in place. The fused
  squared-ReLU MXFP8 epilogue uses `tanh.approx.f32` (matching the SwiGLU softcap epilogue, within 1 E4M3 ulp of FP32
  `tanhf` followed by `quantize_tokens`). In a routed
  read ([the model page](../models/mistral5.md#prompt-and-decode)) the experts the CPU computes read q8_1 activations from the
  FP32 latent rows as in decode, so their pairs round as decoded rows do. Which reads are routed ones depends on measured
  times, as the split of the experts does. Short reads run as decode windows, how short depends on the placement
  ([the model page](../models/mistral5.md#prompt-and-decode)). A prompt chunk's DeltaProduct scan sums a row's dot products of
  the state in a different order from a window's scan (all of a row's dots together, the steps' coupling from the rows' inner
  products), so a prompt's states and a window's differ in the last FP32 bits; both are within 1e-6 of an FP64 reference.
- **Indexer:** the scores that choose each row's best 2,048 keys use the FP8 indexer keys the release specifies; the attention
  itself reads the FP8 key and value rows. Above 262,144 visible keys, eligible groups of 128 prompt
  queries estimate a cutoff per row from a sample. Above 524,288 keys a single 32-query panel also qualifies.
  Each query scores every visible key and keeps a prefix of the score order, breaking ties by position.
  A short or overflowing list triggers full selection for that row. The chosen positions stay in ascending order.
- **Nucleus sampling** can sort up to 1,024 candidates for a single session with top-k disabled,
  `0 < top_p < 1` and `min_keep=1`. The cutoff uses the full vocabulary mass before min-p and temperature.
  If the list overflows, misses required mass or lands too close to the cutoff, the full sampler retries
  the whole window with the original logits and draw counters.
- **Drafting:** the MTP drafter only proposes; verify keeps what plain decoding would have produced, and the kernels' sums are in
  a fixed order per row, so a row's bits do not depend on the rows beside it. Greedy output is the same with drafting on or off
  and at any window width when the experts sit in the same places. A start with `--spec 0` loads no drafter, so its expert cache
  holds a different number of experts per layer than a drafting start, and the card and the CPU can round an expert differently.
- The **vision encoder** keeps the original BF16 weights and activations for pinned encoding and for streamed
  pictures with fewer than 1,088 fitted cells (4,352 patches). Each 28-pixel cell contains four patches.
  The encoder selects precision for each picture separately and returns results in input order.
- For streamed pictures with at least 1,088 fitted cells, the encoder converts projection weights to FP16 on each
  refill. While the GPU receives a layer, the CPU finds its peak magnitude in the same unchanged host buffer.
  Each layer has a power-of-two scale. The merger and adapter share a separate scale.
  In a mixed group, each layer serves all BF16 pictures first. The compute stream then converts its projection
  weights in place for the FP16 pictures. The merger and adapter follow the same order. A group of only large
  pictures instead converts layers on the upload stream and the merger and adapter on the CPU.
  The products accumulate in FP32 and restore the scale before adding the residual. Dividing the SwiGLU product by 16
  before FP16 storage and restoring that factor in the down projection gives large activations more range.
  Patch embeddings and residuals stay in FP32. Attention uses FP16 queries, keys, values and tile probabilities,
  with FP32 scores, softmax sums and output accumulation. These changes can affect answers to pictures.
  [Image parity](../../tools/mistral5_vision_parity.py) compares each picture with the FP32 CPU reference.
  Its default limits are a mean row cosine of at least 0.995 and relative L2 error at most 0.10.

## Quality against the reference

The reference is the release in Mistral's vLLM fork (commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, torch 2.14.0 with CUDA 13.0,
mistral_common 2.0.0rc1), BF16 activations and KV cache, eager mode, one H200 NVL, from the checkpoint revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`. The suite's 417 conversations (687,743 tokens, 491,059 assistant rows) were generated
by greedy decoding with the model thinking: Mistral's template has no setting that turns thinking off, so the prompts ask for
reasoning effort `low`, and the assistant rows include the `[THINK]` blocks. Token caps are four times the other models', and 359
of the conversations ended on their own. Because of the thinking, these numbers are not directly comparable with other models'.

The pack scores through the decode path that serves requests (`--spec 0`), on one RTX 5090 with `--kv fp8` (the default):

| Kind | KLD mean |
| --- | ---: |
| chat | 0.0067 |
| multi-turn | 0.0065 |
| code | 0.0042 |
| reasoning | 0.0019 |
| tools | 0.0039 |
| long | 0.0100 |
| **all** | **0.00601 ± 0.00016** |

Over the whole suite: top-1 agreement **97.32%**, PPL ratio **1.0053**. The error bar is the conversation bootstrap of the
[suite](quality-suite.md#design). Most of the weights are the release's own bits, and what the pack rounds (MXFP8 under the release's block
scales) is the format the model was trained in.

`--kv int8` and a second card (`--gpu-mode peer`) are not in the table above; the peer's experts are the same bits and compute
on the card in the same way as the main card's.

The prompt row path's 1,024-row cutoff was scored paired on the full suite against the build with the 320-row cutoff, both on
unfrozen high-residency peer placement (the eligible window path; promotions active) with `--kv fp8` and the same reference:
mean KLD 0.005995 ± 0.000160 against 0.006046 ± 0.000157 (paired A-B
+0.000051 ± 0.000019), top-1 agreement 97.3030 ± 0.0609% against 97.3034 ± 0.0601% (paired difference +0.0004 ± 0.0097
percentage points), PPL ratio 1.00534 ± 0.000208 against 1.00543 ± 0.000202. KLD is lower and top-1 is the same within the
paired error bar. This scoring covers the changed-output path on unfrozen high-residency peer placement; single card, tensor
mode, `--diag-tier-frozen` and low-residency peer placements keep the 320-row cutoff and the existing row path, so their
output does not change.

## Nano 0.12.0.4 on one RTX 5090

The [compact prompt path](../mistral5-nano-5090/0.12.0.4.md#when-it-applies) uses the CPU activation thresholds for eligible groups of one or two rows. A direct substitution of the GPU activation changed some quantization decisions near a threshold. The existing CPU selection rule and the refusal checks control which rows receive the replacement codes.

For each of five synthetic prompts on one RTX 5090 at 600 W, we fixed the next tokens and compared the full vocabulary against Nano 0.12.0.3. **All 58,720,256 log probabilities matched bit for bit** across the 224 positions. Input lengths were 14,856, 12,345, 13,995, 15,059 and 16,088 tokens.

Standard scoring bypasses grouping. We therefore ran the same inputs twice. The production scoring comparison checked that unchanged path. A separate diagnostic enabled grouping for scored inputs by changing the host admission check. It linked the release CUDA and model objects. The logs confirmed four chunks at widths 3,840, 3,200, 3,584, 3,840 and 4,096 respectively. Both comparisons matched every value. These checks measure agreement on the supplied continuations. They cannot establish general answer quality or guarantee identical responses on other inputs and hardware.

[Release checks and scope](../mistral5-nano-5090/0.12.0.4.md#quality-and-verification) · [Comparison rows](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.4/quality-0.12.0.4.csv)

## Nano 0.12.0.3 on one RTX 5090

The Zen 5 fork used the same [Heretic MXFP4 pack](../mistral5-nano-5090/weights.md) for both versions, on one RTX 5090 at 600 W with INT8 KV, automatic expert placement and no prompt cache. This pack differs from the Nano Preview model that produced the BF16 reference. The changes between these two versions are much smaller than their distance from that reference.

| Engine | Mean KL divergence | Top-1 agreement (%) | Perplexity ratio to BF16 |
| --- | ---: | ---: | ---: |
| 0.12.0.2 | 0.0306308 ± 0.0015136 | 94.46177 ± 0.16422 | 1.0326915 ± 0.0017576 |
| 0.12.0.3 | 0.0306391 ± 0.0015132 | 94.46360 ± 0.16407 | 1.0327429 ± 0.0017575 |

Values show the estimate ± one bootstrap standard error. We averaged two executions of each build over the same 491,059 scored assistant positions. We resampled the 417 conversations as paired groups, keeping both executions together, with 2,000 NumPy draws and seed 0. We computed each perplexity ratio from the mean difference in negative log likelihood.

For 0.12.0.3 minus 0.12.0.2, the paired KL change was 0.00000834 ± 0.00001402 and the change in top-1 agreement was 0.00183 ± 0.00613 percentage points. Both pooled changes met the one-standard-error limits. The [release report](../mistral5-nano-5090/0.12.0.3.md#quality-and-verification) includes all four comparisons, two rejected builds, a second bootstrap calculation and the fixed-placement check. Automatic placement can change the generated text.

## Single GPU in the R6 Christmas fork

We ran two profiled native builds on [one RTX 5090 at 600 W](../mistral5-nano-5090/hardware.md) with the same [Heretic MXFP4 pack](../mistral5-nano-5090/weights.md), FP8 KV, 1,048,576 context, 15 CPU workers, speculation level 4 and automatic placement. The [R5 engine](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d0a61204ee1e85c17a0bf85e3394d01db6153887) and [R6 engine](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/22a6ff8925d8b8e954d6c3dff24ba1c9d895bad2) each had 163 GPU and 349 RAM homes per layer. Disk spill and prefix reuse were zero.

Both builds predicted the next token after each supplied prefix. We compared their top 256 scores with the [published Nano assistant reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/resolve/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview/ref_mistral5_nano_assistant.safetensors). The reference uses stock weights, BF16 activations and BF16 KV. Heretic changes the weights, so absolute scores include model differences. Use the **paired change** to compare builds. Lower KL and perplexity ratios and higher top-choice agreement are better.

| Group and measure | R5 | R6 | Paired change |
| --- | ---: | ---: | ---: |
| Seven long inputs · Mean KL divergence, nats | 0.058196 ± 0.005554 | 0.058196 ± 0.005554 | 0.000000 ± 0.000000 |
| Seven long inputs · Top choice vs reference, % | 93.3121 ± 0.4901 | 93.3121 ± 0.4901 | 0.0000 ± 0.0000 |
| Seven long inputs · Perplexity ratio vs reference | 1.057196 ± 0.006663 | 1.057196 ± 0.006663 | 0.000000 ± 0.000000 |
| 17 additional splits · Mean KL divergence, nats | 0.015500 ± 0.002120 | 0.015500 ± 0.002120 | 0.000000 ± 0.000000 |
| 17 additional splits · Top choice vs reference, % | 96.5993 ± 0.4341 | 96.5993 ± 0.4341 | 0.0000 ± 0.0000 |
| 17 additional splits · Perplexity ratio vs reference | 1.019357 ± 0.003415 | 1.019357 ± 0.003415 | 0.000000 ± 0.000000 |

Each ± value is one standard error from 2,000 resamples of whole conversations. The last column is R6 minus R5 with the same draws, in percentage points for top choice. The test allows up to one paired standard error of higher mean KL or lower top-choice agreement. The long-input check covered **12,530** assistant positions, including reasoning. Perplexity uses the 12,530 positions where the reference included the target.

Seven conversations (410–416) exercised the scan at the normal prompt boundary. To check chat and code, we also moved the boundary to the last 256 assistant tokens in 17 other conversations with at least 3,072 preceding tokens. This forced Nano to process the earlier part of an answer as a prompt. Those 4,352 positions are reported separately. Together these are 24 of the 417 published conversations. R5’s long-input scores were preserved from an earlier run on the same machine, boot, binary and settings. The other checks ran fresh on both builds.

**R5 and R6 produced byte-identical top-256 score files on both sets.** The precision comparison covers these prefixes and the supplied target tokens. Other prompts, sampling and hardware may give different answers.

[Protocol and measured performance](../mistral5-nano-5090/r6.md) · [Per-conversation sums, quality intervals and checksums](../mistral5-nano-5090/r6-checks.json)

## Tensor mode

`--gpu-mode tensor` ([GPUs](../configuration/gpus.md#tensor-mode)) splits each layer between two cards and sums the halves:

- **Decode sums:** over P2P each card rounds its FP32 partial to BF16 the same way and the two are added card 0's first,
  so both cards hold the same bits after every sum; over the host link the partials cross in FP32 and add card 0's first.
  The halves split each product's dot products in another order than one card's kernels, so a few elements land one BF16 ulp
  apart from a one-card run, and later layers carry that as any reordering would.
- **Experts:** each routed expert is computed whole on the card or the CPU that holds it (the same q8_1 up activations and,
  on an AVX2 or AVX-512 host with column-major sparse `W_down`, direct FP32 down accumulation as on one card), so which experts sit
  where changes the rounding as it does on one card.
- **Prompt:** chunks of 64 rows or more scan the DeltaProduct state in BF16 on the tensor cores, 16 rows at a time (about
  3e-3 relative state error against FP64, where one card's FP32 scan is within 1e-6); smaller chunks and strip tails under
  64 rows fall back to the FP32 scalar scan. Over P2P the residual is split by rows: each card adds its own FP32 partial to
  the other's 8-bit (block-32) partial, one rounding per update; over the host link the partials cross in BF16. The latent
  scatter-add of the routed experts uses FP32 atomics, so two runs of the same prompt can differ below 2e-6 while both cards
  stay bitwise the same within a run.
- **Drafting:** greedy output is the same with drafting on or off; `mistral5_tp2_parity` checks `--spec 4` against
  `--spec 0` token for token, including a full 32-row verify window, and one card against two on the logits.

Scored on the full 417-conversation suite (`--gpu 0,1 --gpu-mode tensor --kv fp8 --spec 0`, 491,059 assistant rows,
`--quality-max-context 34000`): mean KLD **0.006056 ± 0.000162**, top-1 agreement **97.29 ± 0.06%**, PPL ratio
**1.005346 ± 0.000207** (within 0.2σ of one card's 0.00601 ± 0.00016). On the 21-conversation `--smoke` subset (26,133 rows),
`--kv int8 --spec 0` scores KLD **0.004800 ± 0.000390** (top-1 97.44 ± 0.23%, PPL ratio 1.003986 ± 0.000701) in tensor mode
and **0.004842 ± 0.000395** (top-1 97.39 ± 0.21%) on one card; one-card `--kv fp8 --spec 0` with column-major sparse `W_down`
scores **0.005252 ± 0.000405** (top-1 97.35 ± 0.20%) against **0.005370 ± 0.000414** (top-1 97.32 ± 0.25%) with q8_1 CPU down
activations.

### AVX2 CPU experts

On a Core Ultra 9 285K and one RTX 5090 at 475 W, the same 417 conversations were scored with 5,600 GPU expert
copies across 28 layers, FP8 KV, `--spec 0` and a 34,000-token context. The comparison uses the assistant reference,
top 256 and 2,000 conversation bootstrap resamples. Each ± is one standard error.

| CPU down projection | Mean KLD | Top-1 agreement | PPL ratio |
| --- | ---: | ---: | ---: |
| Dense Q8_0 | 0.006014 ± 0.000158 | 97.279% ± 0.061% | 1.005329 ± 0.000206 |
| Sparse FP32 | 0.005993 ± 0.000162 | 97.294% ± 0.060% | 1.005337 ± 0.000196 |

The paired changes were −0.000020 ± 0.000022 KLD and +0.015 ± 0.020 percentage points of top-1 agreement.
The scorer bounds missing reference IDs by the last logged probability on each row. The column-major layout also
changes the GPU decode and prompt kernels, so these scores cover the complete layout change.

### Sparse column-major `W_down` for VRAM homes

With fixed mixed homes (`150` VRAM / `362` RAM per layer, `--diag-tier-frozen`, FP8 KV, `--spec 0`, RTX 5090 at 475 W,
CUDA 13.3, 417 conversations / 491,059 scored assistant rows against `ref_mistral5_nano_assistant.safetensors`,
2,000 conversation bootstrap resamples), permuting the VRAM homes to the column-major layout lets them use
`mxfp4_down_sparse.cuh` instead of the row-major dense kernel:

| Metric | Row-major dense (`main`) | Column-major sparse (VRAM homes) | Paired delta |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.00599909 ± 0.00015932 | 0.00600937 ± 0.00015746 | +0.00001028 ± 0.00002352 |
| Top-1 agreement | 97.32089% ± 0.05968% | 97.30582% ± 0.05940% | −0.01507 ± 0.01874 pp |
| PPL / BF16 | 1.005266 ± 0.000186 | 1.005458 ± 0.000200 | +0.01909 ± 0.01061% relative |

KLD and top-1 match within noise; relative PPL increases by about 1.8 standard errors. Because
`mxfp4_down_sparse.cuh` accumulates full 32-element blocks in `int32` across contiguous group order (while the dense
kernel reduces 16-element half-blocks in lane-interleaved order), this is not bitwise equivalent and greedy output can
diverge on mixed homes (4 of 6 prompts diverged at `150/362`; copies-only `512` RAM / `150` copies matched all 747
tokens). Pinned ABBA decode latency at 475 W (ms/window): conversation `7.343 → 5.778`, structured `9.908 → 7.340`,
prose `5.813 → 4.362`.

### Approximate tanh in the squared ReLU, and weighted copy slots beside the homes

These runs also read prompts with a chunk-16 tensor-core DeltaProduct scan, which is not part of this path: they bound the
approximate tanh, the fused prompt kernels and the copy slots together with it. Scored across all 417 conversations (`493,592` raw rows, `491,059` scored assistant rows, zero target exclusions for
PPL, `--max-context 36864 --prompt-cache 0 --spec 0 --kv fp8`, `score_top=256`, `ppl_t=16`, `2,000` paired conversation
bootstrap resamples against `ref_mistral5_nano_assistant.safetensors` SHA-256
`d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76` on `Mistral-5-Nano-Preview-MXFP4.basalt` SHA-256
`a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`, RTX 5090 32 GB, Linux `sm_120`):

- **Active mixed-home placement** (`3ee1e4fb6` vs `0e9bbfa64`, CUDA 13.4; both arms `233` VRAM homes + `279` RAM
  experts per layer; baseline `532` uniform copy slots (`252/layer`, `86.80%` decode hit rate) → candidate `1,484`
  weighted copy slots (`286/layer [241..397 weighted]`, `27` prompt `ext_` loans of `1.80 GiB`, `94.00%` decode hit
  rate); missing reference IDs bounded by row minimum `2,735,457` / `2,737,586`; prompt `2,529.8 → 3,342.5 tok/s`,
  decode `457.2 → 553.9 tok/s`):

| Metric (mixed-home, 491,059 assistant rows, 417 convs) | Baseline (`3ee1e4fb6`) | Candidate (`0e9bbfa64`) | Paired delta (`B − A`) |
| --- | ---: | ---: | ---: |
| Mean KLD | `0.006007 ± 0.000161` | `0.006026 ± 0.000159` | `+0.000019 ± 0.000022` (`+0.86σ`) |
| Top-1 agreement | `97.3013% ± 0.0600%` | `97.3030% ± 0.0598%` | `+0.0016 ± 0.0203 pp` (`+0.08σ`) |
| PPL / BF16 | `1.005422 ± 0.000200` | `1.005322 ± 0.000197` | `PPL(B)/PPL(A) = 0.999900 ± 0.000095` |

- **Copies-only placement** (`381f15bc4` vs `0e9bbfa64`, CUDA 13.3, 475 W; both arms `512` RAM homes + `285` GPU copies
  per layer; missing reference IDs bounded by row minimum `2,738,150` / `2,739,599`):

| Metric (copies-only, 491,059 assistant rows, 417 convs) | Baseline (`381f15bc4`) | Candidate (`0e9bbfa64`) | Paired delta (`B − A`) |
| --- | ---: | ---: | ---: |
| Mean KLD | `0.006033` | `0.006027` | `−0.000006 ± 0.000014` |
| Top-1 agreement | `97.2889%` | `97.3066%` | `+0.0177 ± 0.0112 pp` |
| PPL / BF16 | `1.005416 ± 0.000205` | `1.005387 ± 0.000203` | `PPL(B)/PPL(A) = 0.999971 ± 0.000055` |

All paired deltas are within noise on both active mixed-home and copies-only placements. On a pinned fixed-placement
control (`--diag-tier-frozen --expert-cache 6272`, `224` VRAM + `288` RAM, 21 smoke conversations / `26,133` assistant
rows), decode scoring is bit-exact (`Δ KLD = 0.000000`, `Δ top-1 = 0.0000 pp`, `PPL(B)/PPL(A) = 1.000000`,
`max|Δlogp| = 0`).

### Chunk-16 tensor-core GDP prompt scan

Built for `sm_120a`/`sm_121a` (`BASALT_CUDA_ARCH_A`) and runtime-gated on `major >= 9` and `>= 77,632` B opt-in shared
memory, `PromptPath` runs the chunk-16 BF16 tensor-core WY scan (`gdp_scan_tc_prompt`) in place of `gdp_gram` plus the
FP32 `gdp_scan_prompt` kernel when opt-in shared memory and strip scratch are available. Because the WY scan accumulates
in BF16 on the tensor cores rather than FP32, outputs are not bitwise identical to the FP32 scan. Scored on the full
417-conversation quality suite (`max-context 36000`, `491,059` assistant rows, `0` rows outside top-K, against
`ref_mistral5_nano_assistant.safetensors`, SHA-256 `d4d448ec63c1a6eb5415fc2d46d8449e8f35dcda899d12b7015999d71a532f76`,
2,000 conversation bootstrap resamples), comparing `main` `79c7003ce` (A, including `#4624` and `#4697`) against the
combined `#4624 + #4626` merge `f2332a25f` (B). Engine flags: `--gpu 0,1,2 --gpu-mode peer --peer-reserve-mib 600,600
--kv fp8 --spec 4 --diag-tier-frozen --prompt-cache 0 --ppl-t 32 --top 256`, with pinned placement of `275` main copies
(`24.82 GiB`), `403` second-card experts (`4,437` on RTX 5080, `153` per layer across `29` layers; `7,250` on RTX 3090,
`250` per layer across `29` layers), `109` RAM, `0` file, and `0.0%` CPU lookups. Power limits: RTX 5090 at 500 W,
RTX 5080 at 280 W, and RTX 3090 at 280 W with its FP16 Tensor Core rate unlocked. In this `sm_120` build, `gdp_scan_tc`
compiles as `sm_120a` and runs exclusively on the lead RTX 5090 (the RTX 3090 peer is `sm_86`).

Over all `417` conversations (`491,059` assistant rows), Arm A scores KLD `0.006018 ± 0.000157`, top-1
`97.3123 ± 0.0599%`, and PPL/ref `1.005340 ± 0.000206`; Arm B scores KLD `0.006023 ± 0.000157`, top-1
`97.3138 ± 0.0605%`, and PPL/ref `1.005355 ± 0.000208`. All `393/393` non-dispatched conversations (`390` non-triggered
and `3` fallback-only) are byte-identical, while all `24/24` dispatched conversations differ as expected:

| Subset | Convs (rows) | Byte check | KLD `B - A` (SE, 95% CI) | top-1 `B - A` pp (SE, 95% CI) | `PPL_B / PPL_A` (95% CI) |
| --- | --- | --- | --- | --- | --- |
| All `417` | `417` (`491,059`) | `24` diff / `393` id | `+0.000006 ± 0.000009` (`[-0.000010, +0.000025]`) | `+0.001425 ± 0.004899` (`[-0.008328, +0.010733]`) | `1.000015` (`[0.999946, 1.000078]`) |
| Dispatched (`20` short + `4` long, `800` dispatches) | `24` (`37,482`) | `24/24` diff | `+0.000075 ± 0.000116` (`[-0.000147, +0.000298]`) | `+0.018676 ± 0.063862` (`[-0.100797, +0.153190]`) | `1.000192` (`[0.999360, 1.001033]`) |
| Short dispatched (`<410`) | `20` (`31,825`) | `20/20` diff | `+0.000077 ± 0.000134` (`[-0.000180, +0.000350]`) | `+0.003142 ± 0.071943` (`[-0.132610, +0.148174]`) | `1.000028` (`[0.999090, 1.000956]`) |
| Long all (`410..416`) | `7` (`12,530`) | `4` diff / `3` id | `+0.000027 ± 0.000107` (`[-0.000192, +0.000218]`) | `+0.047885 ± 0.073642` (`[-0.072823, +0.210065]`) | `1.000503` (`[0.999826, 1.001462]`) |
| Long dispatched (`410..413`) | `4` (`5,657`) | `4/4` diff | `+0.000060 ± 0.000229` (`[-0.000435, +0.000423]`) | `+0.106063 ± 0.155774` (`[-0.153092, +0.460059]`) | `1.001115` (`[0.999670, 1.002474]`) |
| Fallback-only (`414..416`, `192` fallbacks) | `3` (`6,873`) | `3/3` id | `+0.000000` | `+0.000000` | `1.000000` |
| Non-triggered (`prefill_n <= 320`) | `390` (`446,704`) | `390/390` id | `+0.000000` | `+0.000000` | `1.000000` |

Every 95% CI spans zero across all subsets. In this combined run, `scan_fork` ran on the 20 short triggered conversations
(`152..228`, `35 MiB` owned `scan_fork` plus `15 MiB / 32` chunks owned `gdp_scan_tc`) and did not run on `410..416`.
On `410..413`, `gdp_scan_tc` took `62 MiB / 128` chunks owned (`4/7` dispatched, updating the earlier standalone 5-of-7
split). On `414`, `415`, and `416` (`prefill_n` `24,539`, `28,505`, and `31,051`), `plan_gdp_tc()` returned
`GdpTcMode::None` because `protect == false` blocked loan-tail use (leaving `145 MiB` of the loan tail unused by TC)
and spare owned VRAM above `free_floor() + kMargin` was below the `62.3 MiB` (`128`-chunk) strip requirement, so
`414..416` fell back cleanly to the FP32 scan and stayed byte-identical. Merge `3506daee6` of `main` `769c099dd`
leaves the kernels, planner, headers, and tests identical (moving `PromptPath::gdp_input()` into `prompt_gdp_tc.cpp`
and masking `loan_pool` inside `alloc_gdp_tc_buf()`), merge `0dabb3534` of `7700800c5` only trims one blank line
and tightens one comment line in `prompt.cpp`, and merging `main` `2f74f9bdb` moves `PromptPath::gdp_input()` into
`prompt_products.cpp` (removing the duplicate copy from `prompt_gdp_tc.cpp`); the routed-read path from `769c099dd`
stays disabled under both `--gpu-mode peer` and `--diag-tier-frozen`.

## Reproduce

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt --quality ref_mistral5_nano_assistant.safetensors --quality-max-context 34000
```

The reference file and corpus are the `mistral5-nano-preview/` folder of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) ([scoring a pack](quality-suite.md#score-a-basalt-pack)).
