# Nano serving changes

## Requests and tools

- **Queued streams** send a heartbeat every ten seconds while waiting for a batch slot. Once the server detects a cancellation, the waiting request can leave the queue while the active reply continues. [#5148](https://github.com/jesdga95/basalt/pull/5148) by @win10ogod.
- **Named tool choices** apply to every call in a reply. With `preserve_reasoning` set to false, Nano drops reasoning from completed turns, including those followed by tool results, and keeps the active assistant turn. [#5146](https://github.com/jesdga95/basalt/pull/5146) and [#5155](https://github.com/jesdga95/basalt/pull/5155) by @jayrodge. The shared parser also uses the forced-opening hook from [#4467](https://github.com/jesdga95/basalt/pull/4467) by @danielc852.
- **Tool schemas** in Responses now use MCP’s `inputSchema` when `parameters` is absent. Chat, Messages and Responses preserve an explicit `strict` setting of `true` when building the grammar, including for tools discovered later. [#4854](https://github.com/jesdga95/basalt/pull/4854) by @giveen and [#5057](https://github.com/jesdga95/basalt/pull/5057) by @lil-sassy.

## Text, images and search

- **Malformed Unicode** in prompts and token counts gets one replacement character per unpaired surrogate. [#5188](https://github.com/jesdga95/basalt/pull/5188) by @jayrodge and [#5220](https://github.com/jesdga95/basalt/pull/5220) by @danielc852. In [follow-up `773c2a2ba9ba`](https://github.com/jesdga95/basalt/pull/5188#issuecomment-8147593523), @giveen made raw completions echo the repaired prompt and suffix in both response modes.
- **Monitor details and streamed JSON** escape unpaired surrogates while preserving valid UTF-8. The same handling covers four additional Chat and Messages error paths. [#5193](https://github.com/jesdga95/basalt/pull/5193) by @jayrodge and [#5218](https://github.com/jesdga95/basalt/pull/5218) by @jemo19.
- **Image UUID crops** use stored PNG coordinates and preserve supported transparency keys. JPEG orientation still applies. The server rejects crops of 16-bit RGB PNGs with a transparent color key. Only the [final change](https://github.com/jesdga95/basalt/commit/c438ac14fffe716bfe861a647b1f1659af9dde25) from [#4695](https://github.com/jesdga95/basalt/pull/4695) by @jemo19 was included.
- **Documentation search** now favors headings matching the whole normalized query within each priority group. This local fix keeps all Nano pages searchable.

## Verification and limits

The measured tree with local build products passed 3,047 server tests and skipped 34. The public source checkout passed 3,046 and skipped 36. Both passed 7,009 subtests. The public checkout has an additional OpenAPI schema test. Queue tests used a simulated clock to check the ten-second heartbeat.

In a separate single-slot API check, the queued request canceled with zero output, the active reply continued, and a fresh chat returned text. Repeating a crop by UUID gave the same count of 38 tokens. All chat prompts in that check had zero cached tokens. Tool checks inspected generated calls without executing them.

Malformed tool definitions can still fail before prompt repair. The request monitor retains original text, so restrict access to its web interface.
