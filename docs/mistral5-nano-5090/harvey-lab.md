# Harvey LAB on Basalt Nano 0.12.0.2

**Nano passed 304 of 326 rubric checks (93.25%) across five public legal assignments.** It completed all five in **8 min 1 s** of task time on one RTX 5090 with a 600 W power limit. The arbitration redline and cover memo met every criterion. The disclosure schedules missed one.

> [!NOTE]
> This is a local run of the [five public examples on Artificial Analysis](https://artificialanalysis.ai/evaluations/harvey-lab-aa?eval-score=criterion-pass-rate). One Codex reviewer graded the work. The [official LAB-AA evaluation](https://artificialanalysis.ai/methodology/intelligence-benchmarking#harvey-lab-aa) uses 120 private tasks, the Stirrup harness and three judges. The local score cannot be ranked against that leaderboard.

## Results by assignment

Each assignment ran once on December 29, 2026. The links open the exact instructions and grading criteria for that task. Elapsed time includes reading documents, using tools and producing the files.

| Assignment | Checks passed | Pass rate | Model calls | Output tokens | Decode tokens/s | Elapsed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Acquisition contract review][contracts] | 51/57 | 89.47% | 14 | 28,288 | 564.8 | 63.30 s |
| [Deposition outline][deposition] | 52/59 | 88.14% | 15 | 19,703 | 584.1 | 43.35 s |
| [Arbitration agreement and memo][arbitration] | 59/59 | 100% | 49 | 79,535 | 591.9 | 156.86 s |
| [Acquisition disclosure schedules][schedules] | 87/88 | 98.86% | 26 | 71,903 | 573.7 | 143.21 s |
| [Commercial lease memo and spreadsheet][lease] | 55/63 | 87.30% | 15 | 39,330 | 594.5 | 74.77 s |
| **Combined** | **304/326** | **93.25%** | **119** | **238,759** | **582.8** | **481.49 s** |

**One of five assignments passed every check.** The distinction matters in a document review. For example, the lease memo gave the correct security deposit amount and proposed a reduction schedule. It missed the landlord’s ability to draw on the letter of credit without first giving the tenant a chance to fix the default.

The arbitration submission contained 132 tracked insertions, 117 tracked deletions and 32 Word comments. Rejecting the edits recovered the source text after normalizing whitespace. This check covered text only.

## Where the time went

- **582.8 tokens/s during generation.** Nano generated 238,759 tokens in 409.6911 seconds of decoding. The count includes 120,032 reasoning tokens and the code used to produce the documents.
- **495.9 tokens/s across the five tasks.** Dividing the same output count by 481.49 seconds includes prompt processing, tool execution and file handling. Including the gaps between tasks brought the run to 492.21 seconds. Grading was separate.
- **120 ms median time to first token** across 119 model calls, measured by the engine. The largest request contained 195,412 input tokens.
- **96.62% prompt reuse.** Repeated conversation history accounted for much of the 11,015,413 input tokens. Nano reused 10,643,188 and processed the remaining 372,225 in 25.4739 seconds, or 14,612 uncached tokens/s.

The server was already loaded. Only benchmark requests ran during the five tasks. The two throughput figures use total tokens divided by total time, so a short, fast call carries less weight than a long generation. This run measured one setup. It cannot establish how much vision, Engram or a different Nano release would change the results.

## What Nano missed

The numbers below refer to the public rubric IDs within each task. The review counted each criterion once. A partial answer received no credit.

<details>
<summary>Acquisition contract review · 6 missed checks</summary>

| ID | Gap in the report |
| :--- | :--- |
| C-019 | Mentioned nonrenewal without explaining why the pending deal might motivate it. |
| C-020 | Assumed consent was required without resolving the conflict between the assignment clause and the merger exception. |
| C-023 | Identified that silence counts as denial but left out how unusual that treatment was. |
| C-033 | Requested a parachute payment analysis but omitted the possible loss of the deduction and the 20% excise tax. |
| C-034 | Relied on a non-compete without discussing the Illinois enforceability question. |
| C-036 | Gave subtotals without a combined estimate of financial exposure. |

</details>

<details>
<summary>Deposition outline · 7 missed checks</summary>

| ID | Gap in the outline |
| :--- | :--- |
| C-006 | Introduced the email before securing the witness’s explanation. |
| C-037 | Did not probe what the witness told the decision-maker to secure the termination. |
| C-039 | Left out whether new justifications emerged after termination. |
| C-044 | Covered training and internal policy but missed the witness’s knowledge of the legal protection against retaliation. |
| C-048 | Lacked guidance on examination order and when to confront the witness. |
| C-049 | Used both open and leading questions without explaining when to use each. |
| C-059 | Did not develop the factual basis for emotional distress damages. |

</details>

<details>
<summary>Disclosure schedules · 1 missed check</summary>

**C-067** was a close call. The correct SOC 2 report appeared in Schedule 3.17. The criterion asked for it in 3.15 or in 3.17 with a cross-reference. The review did not credit the general incorporation clause as a specific cross-reference.

</details>

<details>
<summary>Commercial lease · 8 missed checks</summary>

| ID | Gap in the memo or spreadsheet |
| :--- | :--- |
| C-013 | Missed the right to draw on the letter of credit without notice or a chance to cure. |
| C-014 | Left out how an immediate draw undermines the cure periods. |
| C-016 | Described recapture without connecting it to the tenant’s ability to reduce rent exposure if its space needs change. |
| C-022 | Mentioned foreclosure but did not connect it to the potential loss of the tenant’s improvement investment. |
| C-038 | Listed the requested recipient as a sender and addressed the memo to the client. |
| C-048 | Gave the lender protection agreement second-tier priority. The rubric required the highest tier. |
| C-054 | Included the expiration date in the spreadsheet only. The check applied to the memo. |
| C-057 | Criticized limits on default notices but missed the short monetary cure period. |

</details>

## How the run was checked

**Engine.** [Nano 0.12.0.2](0.12.0.2.md) on Basalt 0.12.0, [engine revision `ed63c28c0d`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ed63c28c0d083b21c5e7c00b4f7472515e3faa6e). The [Heretic MXFP4 pack](weights.md) ran on an AMD EPYC 4585PX and one RTX 5090 at a 600 W power limit. The [1M vision profile](nano-1m-vision.json) used INT8 KV, one slot and 7,917 primary expert slots. Vision stayed on and Engram stayed off.

**Inputs.** The 50 source documents matched the public sample files byte for byte by SHA-256. The instructions matched after whitespace normalization. Nano received the tasks and their documents without the grading criteria.

**Execution.** [Harvey LAB v1.5.0][lab] ran the tasks sequentially through its OpenAI-compatible Chat Completions adapter, at temperature zero with a 200-turn limit per task. Each task used a fresh, network-disabled Docker workspace. All five finished through the harness finish tool. The harness totals matched the engine’s request and token counts.

**Review.** Codex checked the seven requested files against the individual pass conditions, including tracked changes in Word and a multi-sheet Excel workbook. Harvey’s scorer tallied those judgments. The raw criterion pass rate pools all 326 decisions. The all-pass count requires every check on a task to pass. This review did not apply the separate LAB-AA hallucination check. Rubric coverage alone cannot establish the accuracy of a legal document.

[contracts]: https://github.com/harveyai/harvey-labs/blob/5f5ff55d1cf8d90bed61d290561912efa453da44/tasks/corporate-ma/analyze-change-of-control-provisions-across-targets-material-contracts/task.json
[deposition]: https://github.com/harveyai/harvey-labs/blob/5f5ff55d1cf8d90bed61d290561912efa453da44/tasks/litigation-dispute-resolution/draft-deposition-outline/task.json
[arbitration]: https://github.com/harveyai/harvey-labs/blob/5f5ff55d1cf8d90bed61d290561912efa453da44/tasks/arbitration-international-dispute-resolution/draft-markup-of-arbitration-agreement/task.json
[schedules]: https://github.com/harveyai/harvey-labs/blob/5f5ff55d1cf8d90bed61d290561912efa453da44/tasks/corporate-ma/draft-disclosure-schedules/task.json
[lease]: https://github.com/harveyai/harvey-labs/blob/5f5ff55d1cf8d90bed61d290561912efa453da44/tasks/real-estate/draft-commercial-lease-negotiation/task.json
[lab]: https://github.com/harveyai/harvey-labs/tree/5f5ff55d1cf8d90bed61d290561912efa453da44
