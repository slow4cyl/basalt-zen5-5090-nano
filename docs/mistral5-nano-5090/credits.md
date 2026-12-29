# Basalt Nano 0.12.0.2 credits

[Release notes](0.12.0.2.md) · [Contribution ledger](0.12.0.2-attributions.json) · [0.12.0.1 credits](0.12.0.1.md#credits) · [Release history](history.md)

[Basalt 0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) by [@jesdga95](https://github.com/jesdga95) and the [upstream contributors](https://github.com/jesdga95/basalt/graphs/contributors) powers both 0.12.0.1 and 0.12.0.2. [@slow4cyl](https://github.com/slow4cyl) integrated these changes for the single-card Zen 5 build. The ledger links each upstream revision to its integration commit.

| Upstream work | Contributors | Changes in Nano |
| --- | --- | --- |
| [#5258](https://github.com/jesdga95/basalt/pull/5258) | [@jemo19](https://github.com/jemo19) | Count reused and newly read tokens from the accepted request when benchmarking continuous single-slot serving. |
| [#4693](https://github.com/jesdga95/basalt/pull/4693) | [@21stcaveman](https://github.com/21stcaveman) | Preserve prompt and cache counts during chat continuations, with the two follow-up fixes. |
| [#5264](https://github.com/jesdga95/basalt/pull/5264) | [@MarrasFederico](https://github.com/MarrasFederico) | Explain which reasoning levels each model supports in Chat Completions and Responses. |
| [#5224](https://github.com/jesdga95/basalt/pull/5224) | [@jemo19](https://github.com/jemo19) | Document client tools, custom calls, replay and incomplete Responses. |
| [#5151](https://github.com/jesdga95/basalt/pull/5151) | [@win10ogod](https://github.com/win10ogod) | Clarify final usage and ignored options for raw Completions. |
| [#5274](https://github.com/jesdga95/basalt/pull/5274) | [@MarrasFederico](https://github.com/MarrasFederico) · [@jemo19](https://github.com/jemo19) | Document and test a cutoff before the first automatic tool call. |
| [#5342](https://github.com/jesdga95/basalt/pull/5342) | [@joaofernandes](https://github.com/joaofernandes) · [@jemo19](https://github.com/jemo19) | Stop idle animations in the Experts map and cancel stale frames after a resize. |
| [#5241](https://github.com/jesdga95/basalt/pull/5241) | [@garciarsdiego](https://github.com/garciarsdiego) | Apply the existing browser origin and fetch-site checks to console event streams. |
| [#4698](https://github.com/jesdga95/basalt/pull/4698) | [@jemo19](https://github.com/jemo19) | Report the image budget and honor an optional minimum retained area, including cache hits and retries. |
| [#5350](https://github.com/jesdga95/basalt/pull/5350) | [@woodsonl](https://github.com/woodsonl) | Reject an expert cache update if its CUDA transfer event fails. |
| [#5207](https://github.com/jesdga95/basalt/pull/5207) | [@Schumi08](https://github.com/Schumi08) | Check valid and backed rows before saving and restoring a single-device conversation in RAM. |
| [#5344](https://github.com/jesdga95/basalt/pull/5344) | [@rodrigoramosrs](https://github.com/rodrigoramosrs) | Reuse image rotation tables across encoder layers. This port uses the single GPU and covers both BF16 and FP16 paths. |
| [#5256](https://github.com/jesdga95/basalt/pull/5256) | [@lil-sassy](https://github.com/lil-sassy) | Adapt pin refusal handling to streamed vision. Check free RAM and retain the system reserve before falling back to pageable memory. |

The Expert map resize fix came from @jemo19. The original #5342 commit also credits Claude Opus 5.6. The image rotation port borrows the table approach from #5344. It keeps Nano’s existing attention kernels, uses temporary space after patch projection and preserves the original calculation as a fallback.

## Local numerical changes

These changes by [@slow4cyl](https://github.com/slow4cyl) originated in this fork.

- [ef39505654](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ef3950565412c329059d3a4a200546c3d121259d) Zen 5 sector experts use 256 levels for nonnegative squared ReLU activations, with independent scalar checks.
- [49ff23a676](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/49ff23a6761e2f781cf1de7f97df8a0059951277) A fused GPU expert pair passes unsigned activation bytes and an FP32 scale through existing scratch. Split and unfused calls keep the signed format.
- [d3bfc35e9b](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d3bfc35e9bf737f1e71c94666f5422dd28e766ac) Register the GPU comparison with CTest and document both activation formats.
- [ed63c28c0d](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ed63c28c0d083b21c5e7c00b4f7472515e3faa6e) Run the sector comparison on SM 120 builds that support the resident layout.

## Archived R12 and earlier contributions

The following history covers the earlier Basalt 0.11.0 releases.

[Source ledger](r12-attributions.json) · [R11 credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.11/docs/mistral5-nano-5090/credits.md) · [Basalt license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.12/LICENSE) · [Third-party notices](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.12/THIRD_PARTY_LICENSES) · [History](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.12/docs/mistral5-nano-5090/history.md)

[Jesús Gulfo](https://github.com/jesdga95) and the [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine, Nano support, server, converters and test infrastructure. The archived R12 line started from [Basalt v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). [slow4cyl](https://github.com/slow4cyl/basalt-zen5-5090-nano) maintains this single-card Zen 5 and RTX 5090 edition.

## R12 contributions

[Vision, memory and recovery](r12/CREDITS.md) · [Serving and tools](r12/SERVING.md) · [Measurements](r12-results.md) · [Upstream comparison](vs-main.md)

The table links each upstream source and the commit that integrates it. Some rows credit a specific part of a larger change. The local entries include implementation and verification with OpenAI Codex.

| Contributor | Source | What shipped | Nano commit |
| --- | --- | --- | --- |
| [slow4cyl](https://github.com/slow4cyl) | [#3678](https://github.com/jesdga95/basalt/pull/3678) · [`647a202509`](https://github.com/jesdga95/basalt/commit/647a2025090a8387ba9bb09dc863e89fac3fa671) | Prepare the router before the first eligible prompt pass. | [`7a5a1a3ac4`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/7a5a1a3ac4138ee22069e4f754c1501604317551) |
| [slow4cyl](https://github.com/slow4cyl) | [#3678](https://github.com/jesdga95/basalt/pull/3678) · [`a32fa68706`](https://github.com/jesdga95/basalt/commit/a32fa68706389e1b69ac8edce9728c02d636ba62) | Limit lookahead on eligible single-stream prompt reads while retaining the two staging buffers. | [`7a5a1a3ac4`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/7a5a1a3ac4138ee22069e4f754c1501604317551) |
| [jayrodge](https://github.com/jayrodge) | [#5156](https://github.com/jesdga95/basalt/pull/5156) · [`544fa5edb7`](https://github.com/jesdga95/basalt/commit/544fa5edb7fc1f41bc9f0d4451a5a345ddf101ef) | Release locks on registration failure and retain existing shared-prefix owners. | [`d957e4d8fc`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d957e4d8fc0571959e1a9b15496c6acb156ad8b9) |
| [jayrodge](https://github.com/jayrodge) | [#5161](https://github.com/jesdga95/basalt/pull/5161) · [`64448191d2`](https://github.com/jesdga95/basalt/commit/64448191d26b6b4b34d31e2ebf5e08ef4c4f8095) | Return checkpoint blocks without allocating during cleanup. Include the reserved-buffer follow-up. | [`d957e4d8fc`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d957e4d8fc0571959e1a9b15496c6acb156ad8b9) |
| [jayrodge](https://github.com/jayrodge) | [#5231](https://github.com/jesdga95/basalt/pull/5231) · [`aca9e2779d`](https://github.com/jesdga95/basalt/commit/aca9e2779d32b3dc8f6ff6d31ae4ebd4268480bd) | Clear pending descriptors and drain accepted transfers on a refused pageable upload. | [`754c7245ad`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/754c7245ad99513a177e970c5e1b6d8b56ad433a) |
| [slow4cyl](https://github.com/slow4cyl) | [#3678](https://github.com/jesdga95/basalt/pull/3678) · [`6b7abe947f`](https://github.com/jesdga95/basalt/commit/6b7abe947f7acacfa3134d7477d3e7d98872af3c) | Adapt the copy failure handling to the Nano staging path. | [`754c7245ad`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/754c7245ad99513a177e970c5e1b6d8b56ad433a) |
| [benjamingothlund-star](https://github.com/benjamingothlund-star) | [#5045](https://github.com/jesdga95/basalt/pull/5045) · [`4fe34c0b8d`](https://github.com/jesdga95/basalt/commit/4fe34c0b8dff35c5d11c39cd121e8613d4c907e8) | Track progress during image and video encoding. Include the frame-progress follow-up. | [`c075fa306f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/c075fa306fa2545f7d59eb13490ef807da884547) |
| [jayrodge](https://github.com/jayrodge) | [#5157](https://github.com/jesdga95/basalt/pull/5157) · [`22e76a2c9c`](https://github.com/jesdga95/basalt/commit/22e76a2c9ce4bc41ad10cd684f8580ba208e8fb2) | Track idle KV limit queries while the engine is awake. | [`c075fa306f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/c075fa306fa2545f7d59eb13490ef807da884547) |
| [giveen](https://github.com/giveen) | [#4848](https://github.com/jesdga95/basalt/pull/4848) · [`cc96249346`](https://github.com/jesdga95/basalt/commit/cc962493461aa3bb9b1fdba44c11f0c833bad835) | Avoid waiting on a blocked output lock during a watchdog exit. | [`c075fa306f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/c075fa306fa2545f7d59eb13490ef807da884547) |
| [danielc852](https://github.com/danielc852) | [#4467](https://github.com/jesdga95/basalt/pull/4467) · [`40c2548c20`](https://github.com/jesdga95/basalt/commit/40c2548c208d6c1a80104899fb8b9c3523bb23ce) | Adapt the shared hook for a forced tool opening. | [`49777c563a`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/49777c563a1e7ffa1f72a8c81c1ff837d34bd9d7) |
| [jayrodge](https://github.com/jayrodge) | [#5146](https://github.com/jesdga95/basalt/pull/5146) · [`a906e1f02f`](https://github.com/jesdga95/basalt/commit/a906e1f02f999bdcedff6fe2ec12b5bf3d707223) | Honor a selected tool name for every call in the reply. | [`49777c563a`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/49777c563a1e7ffa1f72a8c81c1ff837d34bd9d7) |
| [jayrodge](https://github.com/jayrodge) | [#5155](https://github.com/jesdga95/basalt/pull/5155) · [`9a3c2c6ac8`](https://github.com/jesdga95/basalt/commit/9a3c2c6ac8c7f9458ce1e5515e33e96e557839a7) | Honor reasoning opt-out on completed turns that have tool results. | [`3e0bbcea0e`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/3e0bbcea0e388048db8f0500b2dbf243dcca7b0e) |
| [giveen](https://github.com/giveen) | [#4854](https://github.com/jesdga95/basalt/pull/4854) · [`b952c609c4`](https://github.com/jesdga95/basalt/commit/b952c609c4f6e5fc8618ff5863444339d7b579d0) | Use MCP inputSchema when parameters are absent in Responses. | [`7f8eb7ae34`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/7f8eb7ae3481a96211626cdccf0af99060281e9d) |
| [lil-sassy](https://github.com/lil-sassy) | [#5057](https://github.com/jesdga95/basalt/pull/5057) · [`d0fed3d9fc`](https://github.com/jesdga95/basalt/commit/d0fed3d9fc2f16780938a928ebbd2c03a0aa4ca1) | Keep explicit strict schemas across the three request formats and tool discovery. | [`ccb9ca0224`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ccb9ca02246752d36df300ebb28c04a24d664b04) |
| [win10ogod](https://github.com/win10ogod) | [#5148](https://github.com/jesdga95/basalt/pull/5148) · [`1a4a39d0b4`](https://github.com/jesdga95/basalt/commit/1a4a39d0b48db4617de9171346163c0154b789e1) | Send keep-alives and handle cancellation while a client waits for a slot. | [`c42698342b`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/c42698342bd1c4782747d892a8c12ef80e329613) |
| [jemo19](https://github.com/jemo19) | [#4695](https://github.com/jesdga95/basalt/pull/4695) · [`c438ac14ff`](https://github.com/jesdga95/basalt/commit/c438ac14fffe716bfe861a647b1f1659af9dde25) | Apply the final PNG orientation and transparency change for UUID crops. | [`591910ba34`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/591910ba34e92322f3345124c060f0f01a0d4413) |
| [jayrodge](https://github.com/jayrodge) | [#5188](https://github.com/jesdga95/basalt/pull/5188) · [`773c2a2ba9`](https://github.com/jesdga95/basalt/commit/773c2a2ba9ba3f655adec5dd344978eb2eeb7176) | Repair unpaired surrogates in prompts and echoed completions. | [`1448c52a7f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/1448c52a7f51f67a12dddd7366c2da9e8dcf89e9) |
| [jayrodge](https://github.com/jayrodge) | [#5193](https://github.com/jesdga95/basalt/pull/5193) · [`c841f7ed1c`](https://github.com/jesdga95/basalt/commit/c841f7ed1cc79e4f0f03e6f3ab24ae4b0db692b2) | Escape unpaired surrogates in monitor details. | [`1448c52a7f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/1448c52a7f51f67a12dddd7366c2da9e8dcf89e9) |
| [jemo19](https://github.com/jemo19) | [#5218](https://github.com/jesdga95/basalt/pull/5218) · [`c043ddba59`](https://github.com/jesdga95/basalt/commit/c043ddba59a5037db6988213a716f70b471a150f) | Protect streamed JSON and related response paths. | [`1448c52a7f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/1448c52a7f51f67a12dddd7366c2da9e8dcf89e9) |
| [danielc852](https://github.com/danielc852) | [#5220](https://github.com/jesdga95/basalt/pull/5220) · [`87deaecefd`](https://github.com/jesdga95/basalt/commit/87deaecefd0381941bf3f0fc8d2939d1fc0d8661) | Repair unpaired surrogates in token counting. | [`1448c52a7f`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/1448c52a7f51f67a12dddd7366c2da9e8dcf89e9) |
| [slow4cyl](https://github.com/slow4cyl) | Local | Favor normalized full headings within existing documentation search groups. | [`77ebb420f2`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/77ebb420f2c27ffd0a5c3bafe261ec8076ae666a) |
| [etsukow](https://github.com/etsukow) | [#4102](https://github.com/jesdga95/basalt/pull/4102) · [`45e1857281`](https://github.com/jesdga95/basalt/commit/45e1857281f0c8b6bad5f807616fd7b4608624e9) | Port scaled projections, tiled attention and the dense-page correction to Nano. See the linked notes for each contributor’s role. | [`bcc9e4ccb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/bcc9e4ccb13a9d2408130dd94b0da4e8fe561143) |
| [jemo19](https://github.com/jemo19) | [#4988](https://github.com/jesdga95/basalt/pull/4988) · [`d22f53a881`](https://github.com/jesdga95/basalt/commit/d22f53a88177fa2c4019657e16603374ae2079df) | Reuse the overlapped attention tile integrated in the shared vision path. | [`bcc9e4ccb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/bcc9e4ccb13a9d2408130dd94b0da4e8fe561143) |
| [slow4cyl](https://github.com/slow4cyl) | Local | Select precision by grid size. Share layer uploads across ordered images, reuse released buffers and stage warm reads in bounded slices. | [`bcc9e4ccb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/bcc9e4ccb13a9d2408130dd94b0da4e8fe561143) |

On [#4102](https://github.com/jesdga95/basalt/pull/4102), jesdga95 co-authored the initial tile, dmilewski contributed weight staging and giveen integrated the shared tile and staging changes. bvisible reported and retested the document overflow and proposed the scale correction that giveen implemented. Earlier work includes streaming by FalconDD, the request by StevenPereiraCS and the memory loan by fortun8te.

giveen also contributed the follow-ups on checkpoint reservations, video progress and raw completion echo. dmilewski reported the video issue. The original image watchdog commit credits Claude Opus 5.6. We tested the worker parking change from averyjohnkucan-arch and retained the R11 worker implementation.

## R11 changes since R10

### GPU launches and CPU experts

| Contributor | Upstream PR and snapshot | Contribution to R11 | Nano commit |
| --- | --- | --- | --- |
| [jhumbo](https://github.com/jhumbo) | [#5110](https://github.com/jesdga95/basalt/pull/5110) · [`7958ffe7cf`](https://github.com/jesdga95/basalt/commit/7958ffe7cfbfd1f3f705b570378ce2e760aa9003) | Allow the output projection to launch during gate normalization while preserving the data dependency. | [`d3287cc97b`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/d3287cc97b56545b9fd5cdaa3c2eaf5f35795af2) |
| [aleka07](https://github.com/aleka07) | [#5095](https://github.com/jesdga95/basalt/pull/5095) · [`20ea560ae3`](https://github.com/jesdga95/basalt/commit/20ea560ae371ca5cde7c11f03babee31b648aeb8) | Combine CPU and GPU results and normalize the output in one kernel on eligible single-card windows. The first draft step keeps its original order. | [`a9621a167d`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/a9621a167dad81be44feafed9a154500b22c7c2d) |
| [michaelw9999](https://github.com/michaelw9999) | [#4203](https://github.com/jesdga95/basalt/pull/4203) · [`6bfac405d8`](https://github.com/jesdga95/basalt/commit/6bfac405d884f884b96c27f9a0a9acbe2ecee728) | Start larger CPU expert jobs first in small batches. Only that ordering change is included. | [`ac0391b222`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ac0391b2224eada3d08e33729a22a139f725e13b) |

### Sampling and cancellation

| Contributor | Upstream PR and snapshot | Contribution to R11 | Nano commit |
| --- | --- | --- | --- |
| [Noir-Lime](https://github.com/Noir-Lime) | [#4932](https://github.com/jesdga95/basalt/pull/4932) · [`1ee204416f`](https://github.com/jesdga95/basalt/commit/1ee204416f0f95698d7d7da5301d904b86f8bf98) | Give a masked or biased redraw a fresh random draw after a refused token. | [`78880503e3`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/78880503e33a2c4fa0ab43f3183b99c86a6a0bbd) |
| [DanielTillett](https://github.com/DanielTillett) | [#4745](https://github.com/jesdga95/basalt/pull/4745) · [`853beac417`](https://github.com/jesdga95/basalt/commit/853beac41747913f170d4c5290d527a687e3ac30) | Synchronize reads before sampler threads reuse shared memory. | [`75ff7b8056`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/75ff7b8056052ed2318c83813a4f78035d596616) |
| [DanielTillett](https://github.com/DanielTillett) | [#4944](https://github.com/jesdga95/basalt/pull/4944) · [`c0b9c031c5`](https://github.com/jesdga95/basalt/commit/c0b9c031c50d28277e64f506461d94766dbddbee) | Carry early cancellation through dispatch, prompt reuse and the first decode window. | [`dd4640b758`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/dd4640b758d9408c4ce422eadfc49d42942bfcd2) |

### Images and interrupted streams

| Contributor | Upstream PR and snapshot | Contribution to R11 | Nano commit |
| --- | --- | --- | --- |
| [jemo19](https://github.com/jemo19) | [#4997](https://github.com/jesdga95/basalt/pull/4997) · [`5cffa67407`](https://github.com/jesdga95/basalt/commit/5cffa6740751640f76b269f56089e1a91f52961f) | Recover verified image rows already in the request when an encode needs a retry. | [`73ecd6d5a4`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/73ecd6d5a451d55d2ce2ea13ff5680a32ac3d59c) |
| [jemo19](https://github.com/jemo19) | [#5118](https://github.com/jesdga95/basalt/pull/5118) · [`28401f8aef`](https://github.com/jesdga95/basalt/commit/28401f8aef68e5a19917bc70568caa83843ab4e3) | Retain normalized image keys through the encoder queue and retries, even after a shared cache entry expires. | [`73ecd6d5a4`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/73ecd6d5a451d55d2ce2ea13ff5680a32ac3d59c) |
| [lil-sassy](https://github.com/lil-sassy) | [#4976](https://github.com/jesdga95/basalt/pull/4976) · [`5a38923ced`](https://github.com/jesdga95/basalt/commit/5a38923ced314399eb79bb36331ffd16d7908b26) | Close raw completion streams when sending headers or output fails. | [`7c4ed211cc`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/7c4ed211ccddbf2e30ad14ee76496aa39f8ee788) |
| [lil-sassy](https://github.com/lil-sassy) | [#5036](https://github.com/jesdga95/basalt/pull/5036) · [`50047ba4e1`](https://github.com/jesdga95/basalt/commit/50047ba4e1355768f49f5da760dad2476427324d) | Close Chat Completions and Messages streams on exit, including disconnects while sending headers. | [`b759acb089`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/b759acb089ad054ad2adf2d1e6d2699041d57179) |

### Release checks and packaging

The two image-retry changes share one integration commit. The [job ordering](https://github.com/jesdga95/basalt/commit/bc3d72141ce7701c978b8f90ac9a233f75fbdf48) comes from michaelw9999. [jesdga95](https://github.com/jesdga95) and [giveen](https://github.com/giveen) also contributed to that PR. The snapshot links to giveen’s final revision.

[slow4cyl](https://github.com/slow4cyl) contributed [`e62c270bb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/e62c270bb1632334d83c10c89b7fd0b4b0243fb1) with assistance from OpenAI Codex. This local change processes MXFP4 terms in pairs in the CPU down projection and preserves the order of additions.

[slow4cyl](https://github.com/slow4cyl) with OpenAI Codex adapted these changes, prepared the [measurements](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.11/docs/mistral5-nano-5090/r11-results.md) and assembled the release. The [comparison with upstream](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.11/docs/mistral5-nano-5090/vs-main.md) identifies which changes are also in main.

The R11 copies of the [R9](r9-attributions.json) and [R10](r10-attributions.json) ledgers now link eight historical illustrations to the [R10 tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images). Only those links changed. The original image hashes and contributor records are unchanged.

## R10 changes since R9

| Contributor | Upstream PR and commit | Work in R10 | Nano commit |
| --- | --- | --- | --- |
| [skyf0l](https://github.com/skyf0l) | [#4865](https://github.com/jesdga95/basalt/pull/4865) · [65e3ba4cb9](https://github.com/jesdga95/basalt/commit/65e3ba4cb91d50d12c468c1d6f28fbb087b54d40) | Keep one cuBLAS handle per image encoder and bind the active stream and workspace on each run. Nano preserves device-free metadata inspection and tests repeated reads under low VRAM. | [3a5614cf0c](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/3a5614cf0c42edae1b1732e605c17121b3b6ebac) |
| [HyacinthLo](https://github.com/HyacinthLo) | [#4874](https://github.com/jesdga95/basalt/pull/4874) · [b2bc1927b2](https://github.com/jesdga95/basalt/commit/b2bc1927b2a8a383b2df6e512f02fd5d8af0a6ec) | Count reclaimable extension slots toward the prompt workspace once on eligible single-slot FP8 growth. Preserve the free-memory floor and existing INT8 behavior. | [213915f293](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/213915f2932b9432cf0e12257aedf39dd7f3a3e8) |
| [jemo19](https://github.com/jemo19) | [#4917](https://github.com/jesdga95/basalt/pull/4917) · [a85329119a](https://github.com/jesdga95/basalt/commit/a85329119a71e5b6030e0470b32d43969d4536ad) | Retain optional conversation checkpoints when releasing the idle cells that must already be evicted would leave enough room. Keep the RAM budget unchanged. | [ebae737199](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/ebae73719963902219033369928c48ded1bb5585) |

[slow4cyl](https://github.com/slow4cyl) with OpenAI Codex adapted the three contributions and implemented the [contiguous image reads and guarded Linux page reuse](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/0abf86c9fe2c9a3ea8e4f50581dbc0dc4dc3014a). The earlier vision work includes [StevenPereiraCS’s request for on-demand reads](https://github.com/jesdga95/basalt/issues/3823) and [IVoyt’s workspace sizing](https://github.com/jesdga95/basalt/pull/4361). See the [integration notes](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/r10.md) for what shipped.

The R10 comparison uses the Basalt benchmark fixtures, the same 37 selected Basalt quality conversations as R9, the Basalt logo and the fork’s six original desktop and phone charts. The R10 release retains R9’s Pinnacle artwork and illustrated guide. The [new charts](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/r10-charts.py) use Geist and Geist Mono, Pillow and FreeType. slow4cyl with OpenAI Codex prepared the measurements, charts, code checks, release and offline guide.

The R10 test series also evaluated work by [shear99](https://github.com/jesdga95/basalt/pull/4487), [etsukow](https://github.com/jesdga95/basalt/pull/4102), [James Zhao (Noir-Lime)](https://github.com/jesdga95/basalt/pull/4626) and [michaelw9999](https://github.com/jesdga95/basalt/pull/4203). R10 excluded those four changes.

## Changes since R6

The 13 PRs and the local timing test span 12 commits between [the R6 release](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/24fce2df61f2605dd8dfa214f5516491bdadd5fd) and the R9 code revision `c5be6658e4`. R7 and R8 were local builds. The source column links to the original contribution. The Nano column identifies the local integration. Where several changes share a commit, each source keeps its own credit.

### R7

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| James Zhao ([Noir-Lime](https://github.com/Noir-Lime)) | [#4681](https://github.com/jesdga95/basalt/pull/4681) · [`651374b592`](https://github.com/jesdga95/basalt/commit/651374b5922c068bc9567a47e5f4826804a83341) | Build the suffix index during eligible single-request prompt reads. Nano joins the worker before decoding and keeps a synchronous fallback. | `236b3de321` |
| James Zhao ([Noir-Lime](https://github.com/Noir-Lime)) | [#4463](https://github.com/jesdga95/basalt/pull/4463) · [`d7986c005c`](https://github.com/jesdga95/basalt/commit/d7986c005cd639420113533c413fd3c37627ad4e) … [`47b59d17f7`](https://github.com/jesdga95/basalt/commit/47b59d17f7855adf762b2724f4c57ac7a187d0f7) | Cache image conversation prefixes and serialized token IDs. Nano bounds this cache to two entries and retains its own video and slot handling. | `e15d8c0ed3` |
| [NektoDron](https://github.com/NektoDron) | [#4483](https://github.com/jesdga95/basalt/pull/4483) · [`2637181a3e`](https://github.com/jesdga95/basalt/commit/2637181a3edfade4d5bd51a7d80fbefadb15f953) … [`5ef9093684`](https://github.com/jesdga95/basalt/commit/5ef90936846e3a7f891f63d0d4944df8171ad46b) | Reuse an uploaded image by ID within the caller’s session. Includes API documentation and tests. | `37d3bca129` |
| [jemo19](https://github.com/jemo19) | [#4689](https://github.com/jesdga95/basalt/pull/4689) · [`663de9a2e0`](https://github.com/jesdga95/basalt/commit/663de9a2e034778b18c403e622838071e8e8eba5) … [`4c0b12dfbd`](https://github.com/jesdga95/basalt/commit/4c0b12dfbd337c85fe13b44de9e319d0bdf76f7b) | Extend image references to Responses and Messages token counting. | `37d3bca129` |
| [jemo19](https://github.com/jemo19) | [#4695](https://github.com/jesdga95/basalt/pull/4695) · [`d9ce9a3627`](https://github.com/jesdga95/basalt/commit/d9ce9a362773df8ac6d94a27f6ea3b645c09bcf2) … [`c27a381282`](https://github.com/jesdga95/basalt/commit/c27a38128283bd2c3780d2c1b6c0da8ddaa88be8) | Crop retained images in upright pixel coordinates. Nano applies its own request limits. | `37d3bca129` |
| Hamid Maadani ([21stcaveman](https://github.com/21stcaveman)) | [#4693](https://github.com/jesdga95/basalt/pull/4693) · [`031c5ed10b`](https://github.com/jesdga95/basalt/commit/031c5ed10b3ee7913830f61db57fab09a0b37324) | Report optional per-token timing in streaming Chat Completions. Nano waits for two tokens before reporting a rate. | `e612004bc3` |
| [slow4cyl](https://github.com/slow4cyl) | Local follow-up | Added a deterministic test for the first measured token interval and documented the streaming behavior. | `83e8a08c43` |

### R8

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| [shear99](https://github.com/shear99) | [#4727](https://github.com/jesdga95/basalt/pull/4727) · [`c860fc3ed1`](https://github.com/jesdga95/basalt/commit/c860fc3ed17176e919bfb23ebd945620ef7c4d98) | Keep the same image history when returned text has identical bytes but different token boundaries. Nano adapted the first revision of the proposal. | `3ff85178a7` |
| [hagudelom](https://github.com/hagudelom) | [#4793](https://github.com/jesdga95/basalt/pull/4793) · [`c942a060c4`](https://github.com/jesdga95/basalt/commit/c942a060c4e6c1c672db4075368177101a42d20f) | Match eligible parked RAM checkpoints, including their images. Nano adds checks for the local adapter and device state. | `350e3a6ce9` |

### R9

| Contributor | Source | Contribution to Nano | Nano commit |
|---|---|---|---|
| [benjamingothlund-star](https://github.com/benjamingothlund-star) and Claude Opus 5.6 | [#4818](https://github.com/jesdga95/basalt/pull/4818) · [`15456a5733`](https://github.com/jesdga95/basalt/commit/15456a5733047b535ca67877c1643a469eb77c92) | Keep the GIL during regex scans in the Python tokenizer. | `38e7320bed` |
| Federico Marras ([MarrasFederico](https://github.com/MarrasFederico)) | [#4820](https://github.com/jesdga95/basalt/pull/4820) · [`81dbe6548b`](https://github.com/jesdga95/basalt/commit/81dbe6548b4a194de5ea5e22ead9313282df7efe) | Include request timings in the final Responses API object for both streaming and ordinary requests. | `eee1bac815` |
| [jemo19](https://github.com/jemo19) | [#4821](https://github.com/jesdga95/basalt/pull/4821) · [`89242aa1b9`](https://github.com/jesdga95/basalt/commit/89242aa1b9552ed46810266511d4257971ef89c7) | Clean up conversation store test fixtures and check that their temporary directory is empty. | `1be22f4eb6` |
| Federico Marras ([MarrasFederico](https://github.com/MarrasFederico)) | [#4822](https://github.com/jesdga95/basalt/pull/4822) · [`c24ce51521`](https://github.com/jesdga95/basalt/commit/c24ce515217b0cc8967bb0e83fdf570894815b0e) | Identify engines that reject named media files. Nano retains its existing retry for missing images. | `411688db98` |
| [IVoyt](https://github.com/IVoyt) | [#4361](https://github.com/jesdga95/basalt/pull/4361) · [`82397f7b44`](https://github.com/jesdga95/basalt/commit/82397f7b446a179f115e5901a26a309fc2c16167) | Size the temporary image encoder allocation from the prepared picture. Nano uses the single-card change and tests the allowed grid sizes. | `c5be6658e4` |

### Release preparation

[slow4cyl](https://github.com/slow4cyl) with OpenAI Codex added the [OpenAPI description and test](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/b8fded2db0a836b86cde653cc2a679d930519d9f) in `b8fded2db0`. This was the final R9 server revision. The R9 native engine stayed at `c5be6658e4`. The fork also prepared the profiles, comparison, packaging and documentation. The README model index comes from the [original Basalt table](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c/README.md#models).

### Reports and related contributions

- [soporte-defontsoft](https://github.com/soporte-defontsoft) [#3596](https://github.com/jesdga95/basalt/issues/3596) reported image history being read again. [MarrasFederico](https://github.com/MarrasFederico) [#4220](https://github.com/jesdga95/basalt/pull/4220) covered adding the first image. [fukc-gihtub](https://github.com/fukc-gihtub) [#3171](https://github.com/jesdga95/basalt/pull/3171) documented the position bound that the later work respects. These are the antecedents cited by shear99. The Nano adaptation of #4727 ends at [`c860fc3ed1`](https://github.com/jesdga95/basalt/commit/c860fc3ed17176e919bfb23ebd945620ef7c4d98).
- [hagudelom](https://github.com/hagudelom) wrote the [checkpoint implementation](https://github.com/jesdga95/basalt/commit/c942a060c4e6c1c672db4075368177101a42d20f) for #4793. [bhanuprasad14](https://github.com/bhanuprasad14) contributed the separate [Windows test allocation fix](https://github.com/jesdga95/basalt/commit/c901c868231147e289bec2578757ee801721bf74) at the PR tip. Nano kept its existing test harness. The ledger separates the two contributions.
- [vehystrix](https://github.com/vehystrix) [#4817](https://github.com/jesdga95/basalt/issues/4817) reported missing Responses timings. [rj5w86gwfv-cmd](https://github.com/rj5w86gwfv-cmd) [#4816](https://github.com/jesdga95/basalt/issues/4816) reported the image file error. [IVoyt](https://github.com/IVoyt) [#4353](https://github.com/jesdga95/basalt/issues/4353) documented the encoder memory problem. The #4361 port uses the single-GPU work. The later two-GPU reporting change remained upstream.
- [rhclayto](https://github.com/rhclayto) [#1220](https://github.com/jesdga95/basalt/issues/1220) is the original method-probe report referenced by an inherited handler comment that the fork shortened.

## Work carried forward

The [earlier credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/credits.md) identify prior adaptations and design work. The ledger keeps the published R4–R6 entries and indexes the earlier references. The following groups describe how that work relates to Nano.

### Single-card work and scoring

| Area | Contributors and original work |
|---|---|
| Single-card integration, memory, builds and router tests | [slow4cyl](https://github.com/slow4cyl) [#3678](https://github.com/jesdga95/basalt/pull/3678) · [slow4cyl](https://github.com/slow4cyl) [#4112](https://github.com/jesdga95/basalt/pull/4112) · [slow4cyl](https://github.com/slow4cyl) [#3861](https://github.com/jesdga95/basalt/pull/3861) · [slow4cyl](https://github.com/slow4cyl) [#3944](https://github.com/jesdga95/basalt/pull/3944) |
| Scoring and expert scheduling shared with upstream | [slow4cyl](https://github.com/slow4cyl) and [7catdev](https://github.com/7catdev) on [`d79b282d`](https://github.com/jesdga95/basalt/commit/d79b282da88d4b891a9a76dcb2dc4430de49fa29) and [`5bb7dcc2`](https://github.com/jesdga95/basalt/commit/5bb7dcc21616e212e8b0c3fd1c89dbdcecfbfa51). [slow4cyl](https://github.com/slow4cyl) and [archafton](https://github.com/archafton) on [`4588f4da`](https://github.com/jesdga95/basalt/commit/4588f4da7bf817cacf25775183fdb0058450290f). Document checkpoints by [slow4cyl](https://github.com/slow4cyl) in [`1e2c94fd`](https://github.com/jesdga95/basalt/commit/1e2c94fd58e6eba8bf88d1b9894cf7ff411a4871). |
| Sparse scoring, selection and scan design | [7catdev](https://github.com/7catdev) [#3827](https://github.com/jesdga95/basalt/pull/3827) · [Noir-Lime](https://github.com/Noir-Lime) [#3373](https://github.com/jesdga95/basalt/pull/3373) · [Noir-Lime](https://github.com/Noir-Lime) [#3429](https://github.com/jesdga95/basalt/pull/3429) · [Noir-Lime](https://github.com/Noir-Lime) [#3443](https://github.com/jesdga95/basalt/pull/3443) · [boernerpascal](https://github.com/boernerpascal) [#4095](https://github.com/jesdga95/basalt/pull/4095) · [woodsonl](https://github.com/woodsonl) [#3783](https://github.com/jesdga95/basalt/pull/3783) |

### Verification and memory

| Area | Contributors and original work |
|---|---|
| Verification, radix selection and synchronisation | [M4trixm4n](https://github.com/M4trixm4n) [#3508](https://github.com/jesdga95/basalt/pull/3508) · [boernerpascal](https://github.com/boernerpascal) [#4079](https://github.com/jesdga95/basalt/pull/4079) · [giveen](https://github.com/giveen) [#4126](https://github.com/jesdga95/basalt/pull/4126). [7catdev](https://github.com/7catdev) and [M4trixm4n](https://github.com/M4trixm4n) on [`f29060c2`](https://github.com/jesdga95/basalt/commit/f29060c23361401b55d375403ea67136e68a6bde). Pascal Börner and Claude Code on [`47594035`](https://github.com/jesdga95/basalt/commit/47594035629cc3073cafcf865a4cc1d6b95b1af7). |
| Prompt memory, KV growth, CUDA pinning and cache initialization | [Amekn](https://github.com/Amekn) [#3308](https://github.com/jesdga95/basalt/pull/3308) · [njetty](https://github.com/njetty) [#3748](https://github.com/jesdga95/basalt/pull/3748) · [giveen](https://github.com/giveen) [#3578](https://github.com/jesdga95/basalt/pull/3578) · [MrRoza](https://github.com/MrRoza) [#4271](https://github.com/jesdga95/basalt/pull/4271). [iggerask](https://github.com/iggerask) fixed the empty expert group case in [`21b97319`](https://github.com/jesdga95/basalt/commit/21b97319750696a081b9d7c96646cd06810f826a). |
| Dense allocation and short-read staging | [RBozydar](https://github.com/RBozydar) [#4329](https://github.com/jesdga95/basalt/pull/4329) · [RBozydar](https://github.com/RBozydar) [#4330](https://github.com/jesdga95/basalt/pull/4330) |

### Prompt reads and scheduling

| Area | Contributors and original work |
|---|---|
| Drafting, suffix indexing and system boundaries | [jesdga95](https://github.com/jesdga95) [#3741](https://github.com/jesdga95/basalt/pull/3741) · [hagudelom](https://github.com/hagudelom) [#3745](https://github.com/jesdga95/basalt/pull/3745) · [zohaib-a-ahmed](https://github.com/zohaib-a-ahmed) [#4327](https://github.com/jesdga95/basalt/pull/4327) · [slow4cyl](https://github.com/slow4cyl) [#4314](https://github.com/jesdga95/basalt/pull/4314) and [`94915bb9`](https://github.com/jesdga95/basalt/commit/94915bb9f132ca516f9dc7b94e8486c2080f4748) |
| Prompt text, image chunking and weight streaming | [T910317](https://github.com/T910317) [#3714](https://github.com/jesdga95/basalt/pull/3714) · [GautamtmD](https://github.com/GautamtmD) [#3668](https://github.com/jesdga95/basalt/pull/3668) · [FalconDD](https://github.com/FalconDD) [#3375](https://github.com/jesdga95/basalt/pull/3375). [StevenPereiraCS](https://github.com/StevenPereiraCS) [#3823](https://github.com/jesdga95/basalt/issues/3823) requested on-demand encoder reads. |
| CPU and GPU scheduling references | [M4trixm4n](https://github.com/M4trixm4n) [#3406](https://github.com/jesdga95/basalt/pull/3406) · [Noir-Lime](https://github.com/Noir-Lime) [#3279](https://github.com/jesdga95/basalt/pull/3279) · [bvisible](https://github.com/bvisible) [#3453](https://github.com/jesdga95/basalt/pull/3453) · [robatum](https://github.com/robatum) [#4028](https://github.com/jesdga95/basalt/pull/4028). These proposals informed the fork’s own dispatch choices. |

### Tools and streaming

| Area | Contributors and original work |
|---|---|
| Tool validation, retries and grammar | [shear99](https://github.com/shear99) [#3594](https://github.com/jesdga95/basalt/pull/3594) · [giveen](https://github.com/giveen) [#3369](https://github.com/jesdga95/basalt/pull/3369) · [MarrasFederico](https://github.com/MarrasFederico) [#4132](https://github.com/jesdga95/basalt/pull/4132) · [MarrasFederico](https://github.com/MarrasFederico) [#4334](https://github.com/jesdga95/basalt/pull/4334) · [TheDyXer](https://github.com/TheDyXer) [#4281](https://github.com/jesdga95/basalt/pull/4281). [stondo](https://github.com/stondo) on [`7cf4cdea`](https://github.com/jesdga95/basalt/commit/7cf4cdeaf68eb4796e11df91b49e33ade3c54faa), [hvboq](https://github.com/hvboq) on [`40b513b8`](https://github.com/jesdga95/basalt/commit/40b513b8b9b7c127f9ea6826efb35002a9b392d9). Claude Opus 5.6 is credited on [`8c2def4e`](https://github.com/jesdga95/basalt/commit/8c2def4e7d7bf76d24480be45b33f495a645e305). |
| R4 streaming, UTF-8 markers, retries, scoring and memory | [Noir-Lime](https://github.com/Noir-Lime) [#4470](https://github.com/jesdga95/basalt/pull/4470) · [danielc852](https://github.com/danielc852) [#4571](https://github.com/jesdga95/basalt/pull/4571) · [danielc852](https://github.com/danielc852) [#4576](https://github.com/jesdga95/basalt/pull/4576) · [Noir-Lime](https://github.com/Noir-Lime) [#4561](https://github.com/jesdga95/basalt/pull/4561) · [itsmikeybee](https://github.com/itsmikeybee) [#4581](https://github.com/jesdga95/basalt/pull/4581) · [hvboq](https://github.com/hvboq) [#4290](https://github.com/jesdga95/basalt/pull/4290). [redrumrider](https://github.com/redrumrider) co-authored #4571 and #4576. The #4581 source revision [`8928adfc`](https://github.com/jesdga95/basalt/commit/8928adfcda59a8bca64dae77798b43305196265b) credits Hermes Agent. |

### R5 and R6

| Area | Contributors and original work |
|---|---|
| R5 copy size, cancellation, live prefix reporting and graph fallback | [JacobME-oss](https://github.com/JacobME-oss) [#4590](https://github.com/jesdga95/basalt/pull/4590) · [jayrodge](https://github.com/jayrodge) [#4598](https://github.com/jesdga95/basalt/pull/4598) · [tabipsami](https://github.com/tabipsami) [#4614](https://github.com/jesdga95/basalt/pull/4614) · [anttttti](https://github.com/anttttti) [#4622](https://github.com/jesdga95/basalt/pull/4622). [slow4cyl](https://github.com/slow4cyl) added the fast-read follow-up in [`4b813b785`](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/4b813b7854021d10264069b00a462543cc4e0af9). |
| R5 tool parser, fixtures and no-tools behavior | [jamessmhong-droid](https://github.com/jamessmhong-droid) [#4616](https://github.com/jesdga95/basalt/pull/4616) · [redrumrider](https://github.com/redrumrider) [#4522](https://github.com/jesdga95/basalt/issues/4522) · [TheDyXer](https://github.com/TheDyXer) [#4234](https://github.com/jesdga95/basalt/pull/4234). Redrumrider supplied the report, parser change and fixtures. The source commits for #4616 and #4234 also credit Claude Opus 5.6. |
| R6 single-card scan and overlap | [Noir-Lime](https://github.com/Noir-Lime) [#4626](https://github.com/jesdga95/basalt/pull/4626) · [Noir-Lime](https://github.com/Noir-Lime) [#4624](https://github.com/jesdga95/basalt/pull/4624) informed the design. [7catdev](https://github.com/7catdev) contributed the FP32 scan and shared-memory fix in [`ef7e3307`](https://github.com/jesdga95/basalt/commit/ef7e3307a407a29d22cd1e3f653662764305a16e) and [`e34cb6e8`](https://github.com/jesdga95/basalt/commit/e34cb6e80c006657e34489f17eb3e4ef4c19e798). [giveen](https://github.com/giveen) [#4093](https://github.com/jesdga95/basalt/pull/4093) supports in-place state updates. The experimental Tensor Core path stayed out of the release. |

## Forks, kernels and libraries

- [7catdev · BasaltTP](https://github.com/7catdev/BasaltTP) — Earlier single-card work drew on paired TMA projections and stable expert routing. Sampled cutoffs and spare KV capacity informed the design.
- [iostream-dev · Basalt Turbo v0.11](https://github.com/iostream-dev/basalt-turbo-v0.11/commit/27d722d635f941cf09fa55e1a402cdcbd533ec52) — Grammar preflight for eligible copies and the port of the single-byte tokenizer shortcut. Nano keeps its own copy limits.
- [huimengya · basalt-5060ti-turbo](https://github.com/huimengya/basalt-5060ti-turbo/commit/96aa668d6331ce0d61b275930b723e367c7636a4) — Original byte shortcut behind the Turbo port. That source commit lists Codex as author.
- [The ggml authors · llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d/ggml/src/ggml-cuda) — FP32 activation matrix-vector code adapted in src/models/mistral5/kernels/gdp_window.cuh. The file carries its own MIT notice.
- [Neroued and NInfer contributors](https://github.com/Neroued/ninfer) — Prompt projection work acknowledged in src/prefill/mx8_dense.cu and the bundled notices.

The BasaltTP references are [`6d500ed6`](https://github.com/7catdev/BasaltTP/commit/6d500ed60558bd6aa2f07c6755a5fdefe583edcc), [`74cb9f13`](https://github.com/7catdev/BasaltTP/commit/74cb9f135ad4029e1d60bad80eac12fc3fb8fed3), [`9e469c87`](https://github.com/7catdev/BasaltTP/commit/9e469c878d5b1d2e750702bdedf2cfaa6b221e5c) and [`607bf38e`](https://github.com/7catdev/BasaltTP/commit/607bf38ec7d8245e8583d945c69632477e580993). The [Turbo acknowledgments](https://github.com/iostream-dev/basalt-turbo-v0.11/blob/6cf8317b3d6c3410c28a5758ba8787e66fadfca1/CREDITS.md) trace the byte shortcut back to huimengya’s fork. Keep the [in-file ggml copyright and license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/src/models/mistral5/kernels/gdp_window.cuh) and [NInfer source credit](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/src/prefill/mx8_dense.cu) with the code.

## Models and evaluation

**2026 - Mistral.** See the [original model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/LICENSE.md) and [Heretic attribution and license](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/blob/10de1c683c072e9aa50965cd629faad8e1e76a1c/README.md#attribution--license). Model weights are obtained separately. The [conversion guide](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/weights.md) identifies the pack and the results supplied by its publisher.

- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6) — Mistral 5 Nano Preview, tokenizer, Pixtral vision components and multi-token prediction block.
- [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) — Heretic checkpoint used to make the measured local MXFP4 pack.
- [Philipp Emanuel Weidmann (p-e-w)](https://github.com/p-e-w/heretic) — Original Heretic project credited by the checkpoint publisher.
- [synthetic0x · heretic-mistral5](https://github.com/synthetic0x/heretic-mistral5) — Checkpoint preparation and publisher evaluation code.
- [Mistral · Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) — vLLM fork used in the checkpoint publisher’s evaluation.
- [TIGER-Lab · MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) — Benchmark behind the publisher’s comparison quoted in the Nano weights guide.
- [Jesús Gulfo and Basalt converter contributors](https://github.com/jesdga95/basalt/commit/d2028fcb863f09a668ece90dad193a2fd0f1f2c4) — Converter revision for the measured local pack.
- [jesdga · stock Basalt conversion](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) — Alternative stock model linked in the guide. The local tests used the Heretic conversion.

- [jesdga · Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/mistral5-nano-preview) — Reference for Nano score replay. The R9 comparison used 37 selected conversations.
- [Basalt contributors · Nano benchmark fixtures](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/data/bench/mistral5) — Conversation, prose, structured generation and prompt-read fixtures.
- [slow4cyl · Nano fork](https://github.com/slow4cyl/basalt-zen5-5090-nano) — Local integration, single-card experiments, HTTP fixtures, profile tuning, measurements and release preparation with OpenAI Codex.

The [full Basalt quality suite](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/precision/quality-suite.md#what-it-is) draws prompts from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) · [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) · [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) · [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) · [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) · [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail). This credits the full corpus. The R9 replay used a subset.

## Artwork, typography and tooling

**Pinnacle**, the R9 [desktop cover](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/images/r9-desktop.jpg) and [phone cover](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/docs/mistral5-nano-5090/images/r9-mobile.jpg), was generated for this fork with OpenAI image generation via Codex on December 26, 2026. The phone image uses the desktop composition as its reference. Both are included under the repository’s [MIT license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.9/LICENSE). No external images, logos or typefaces were used in the covers.

**Historical R9 illustrations.** The Baba Banga Codex session created the following eight additional illustrations with OpenAI image generation on December 26, 2026. All came from original text prompts without external images, logos or typefaces. Workstation and Memory illustrate concepts. The hardware measurements come from the actual test machine.

- [Workstation](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-workstation.jpg) · [Volumes](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-volumes.jpg) · [Observatory](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-observatory.jpg) · [Two crops from one upload](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/r9.md#reuse-an-image)
- [Weights](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-weights.jpg) · [Context](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-context.jpg) · [Draft](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-draft.jpg) · [Tools](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-tools.jpg) · [Memory](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.10/docs/mistral5-nano-5090/images/r9-memory.jpg)

**Benchmark figures.** slow4cyl with OpenAI Codex adapted the earlier plotting code to render [the direct R9 comparison](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/zen5-5090-nano/docs/mistral5-nano-5090/r9-results.md) in desktop and phone layouts. The data comes from [upstream Basalt at `81a9943788`](https://github.com/jesdga95/basalt/commit/81a9943788697c9becc04f7c9dd0d956d32fa8be) and R9, using Basalt’s native fixtures and the fork’s synthetic server workloads. The renderer uses Pillow, FreeType and the Geist fonts.

- [Basalt project](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/assets/basalt-mark.svg) — Project mark and logo artwork in the source tree. The image replay uses the light Basalt lockup.
- [The Geist Project Authors](https://github.com/vercel/geist-font) — Geist and Geist Mono for the web UI and plots. Copyright 2024 The Geist Project Authors. SIL Open Font License 1.1.
- [Pillow contributors](https://python-pillow.org/) — Chart rendering and image processing.
- [FreeType contributors](https://freetype.org/) — Font rendering for charts.
- [OpenAI image generation](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/docs/mistral5-nano-5090/images/christmas.png) — Historical Christmas cover for R3 through R6.
- [OpenAI Codex](https://openai.com/codex/) — Engineering, test and benchmark support, documentation and attribution research for the fork.

The [font license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/serve/web/fonts/OFL.txt) accompanies the typefaces. Credit for the original holiday illustration stays with that edition.

### Development and build tools

[GNU Compiler Collection](https://gcc.gnu.org/) · [CMake](https://cmake.org/) · [Ninja](https://ninja-build.org/) · [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) · [LLVM BOLT](https://github.com/llvm/llvm-project/tree/main/bolt) · [Python](https://www.python.org/) · [Astral · uv](https://github.com/astral-sh/uv) · [Git](https://git-scm.com/) · [GitHub CLI](https://cli.github.com/) · [Docker](https://www.docker.com/)

Desktop and phone preview checks used [Playwright](https://github.com/microsoft/playwright), [Chromium](https://www.chromium.org/), [markdown-it-py](https://github.com/executablebooks/markdown-it-py) and [DejaVu Fonts](https://dejavu-fonts.github.io/).

### Python dependency credits

Thanks to the authors and maintainers of each linked project. Versions come from `uv.lock`. The first group records the packages added to the test environment since the Basalt base. The project links identify the corresponding distributions.

- Added for tests — [attrs 26.1.0](https://pypi.org/project/attrs/26.1.0/) · [jsonschema 4.26.0](https://pypi.org/project/jsonschema/4.26.0/) · [jsonschema-specifications 2025.9.1](https://pypi.org/project/jsonschema-specifications/2025.9.1/) · [referencing 0.37.0](https://pypi.org/project/referencing/0.37.0/) · [rpds-py 2026.9.1](https://pypi.org/project/rpds-py/2026.9.1/) · [typing-extensions 4.16.0](https://pypi.org/project/typing-extensions/4.16.0/)
- Runtime — [Jinja2 3.1.6](https://pypi.org/project/jinja2/3.1.6/) · [MarkupSafe 3.0.3](https://pypi.org/project/markupsafe/3.0.3/) · [numpy 2.5.3](https://pypi.org/project/numpy/2.5.3/) · [pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) · [psutil 7.2.2](https://pypi.org/project/psutil/7.2.2/) · [pypdf 7.0.1](https://pypi.org/project/pypdf/7.0.1/) · [PyYAML 6.0.3](https://pypi.org/project/pyyaml/6.0.3/) · [regex 2026.9.10](https://pypi.org/project/regex/2026.9.10/) · [tqdm 4.70.1](https://pypi.org/project/tqdm/4.70.1/)
- Other test and transitive packages — [colorama 0.4.6](https://pypi.org/project/colorama/0.4.6/) · [execnet 2.1.2](https://pypi.org/project/execnet/2.1.2/) · [iniconfig 2.3.1](https://pypi.org/project/iniconfig/2.3.1/) · [packaging 26.4](https://pypi.org/project/packaging/26.4/) · [pluggy 1.7.0](https://pypi.org/project/pluggy/1.7.0/) · [Pygments 2.21.0](https://pypi.org/project/pygments/2.21.0/) · [pytest 9.1.1](https://pypi.org/project/pytest/9.1.1/) · [pytest-timeout 2.4.0](https://pypi.org/project/pytest-timeout/2.4.0/) · [pytest-xdist 3.9.0](https://pypi.org/project/pytest-xdist/3.9.0/) · [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/)

### Notices included in the source tree

Retain the [MIT license](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/LICENSE), copyright © 2026 Jesús Gulfo, and the complete [third-party notices](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES). The links below index the notices included with the full Basalt source tree. Some apply only to other models or optional features.

**Libraries and kernels**

[Strata](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L4) · [Project Maya](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L30) · [ggml and llama.cpp](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L57) · [llama.cpp gguf-py](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L92) · [ExLlamaV3](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L118) · [sushi](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L145) · [stb_image](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L176) · [Infernix](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L204) · [ninfer](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L442) · [ingine-batch](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L542)

#### Model formats and optional features

[ERNIE-5.5-Flash-Preview](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L556) · [Mistral 5 Nano Preview](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L568) · [DeepSeek-V4.1 chat encoding](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L584) · [Qwen4 chat encoding](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L611) · [FFmpeg](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L619) · [marked](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/v0.11.0-zen5-5090-nano.6/THIRD_PARTY_LICENSES#L633)
