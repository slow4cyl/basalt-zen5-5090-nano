# Start Mistral 5 Nano on one RTX 5090

[Release guide](../mistral5-nano-5090.md) · [Build choices](build.md) · [Model conversion](weights.md) · [Test hardware](hardware.md)

Use Linux x86-64 with an RTX 5090, the [build dependencies](build.md#dependencies) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The measured machine had 32 GiB VRAM and 48 GiB RAM. Allow space for a **55.15 GiB** pack, plus the original checkpoint if converting. Close other GPU-heavy programs first.

**This starts plain Nano with Engram off.** For the optional, separate build see [the 0.12.0.1 notes](0.12.0.1.md#optional-engram-v3).

## 1. Get the source

Place the source archive and its `SHA256SUMS` file in an empty directory. Verify the archive before extracting it.

~~~bash
archive=basalt-zen5-5090-nano-0.12.0.1.tar.gz
grep -F "  $archive" SHA256SUMS | sha256sum --check --strict - &&
  tar -xzf "$archive" &&
  cd basalt-zen5-5090-nano-0.12.0.1
~~~

If using a checkout of this release, start in its root directory. Keep the hidden `.github` directory. CMake reads the minimum CUDA version from it.

## 2. Build and get the weights

On a Zen 5 CPU, run the commands below. The default uses Zen 5 instructions. On another supported x86-64 CPU, use `./build-nano --portable` in a fresh extraction. [PGO and BOLT](profiles.md) are optional.

~~~bash
./build-nano
uv sync --locked
bin/basalt --version
~~~

Use a compatible Nano `.basalt` pack. We converted [Nano Heretic](weights.md#download-and-convert) locally. It changes model behavior relative to the [original Mistral release](../models/mistral5.md#pack). The archive contains source and configuration files only. The pack includes the drafter.

## 3. Choose a profile

| Setting | [64K](nano-64k.json) | [1M](nano-1m.json) |
| --- | --- | --- |
| Good starting point for | Chat and shorter prompts | Long documents and tools |
| Total token positions | 65,536 | 1,048,576 |
| KV cache | FP8 | FP8 |
| GPU placement | Automatic | Automatic |
| CPU expert workers | 15 | 15 |
| Speculation level | 4 | 4 |
| Fit requested output to remaining context | On | On |
| Vision | Off | Off |

For pictures, use [1M vision](nano-1m-vision.json). The 0.12.0.1 vision preset uses `"kv": "int8"`, `"vision": "dynamic"` and `"vision-stream": true`. The text-only presets retain FP8. See the [quality check](0.12.0.1.md#how-we-checked-the-release) for why we changed the vision preset. The [R11 and R12 comparison](r12-results.md) used the [earlier FP8 vision settings](r12-vision.json). R12 selects [projection precision](../precision/mistral5.md) for each picture after resizing. Large streamed images can give different answers from R11.

All three profiles set `"fit-max-tokens": true`. A request for more output than fits is capped at the remaining space. The prompt must still fit. Set the option to `false` in your local file if you prefer an error for an oversized output request. See [vision and streaming examples](r9.md#reuse-an-image).

Keep space for reasoning and the answer inside the limit. If your CPU has fewer cores, remove `pool-workers` from your **local copy** to let Basalt choose. The 1M file reserves 712 MiB of VRAM and 4,096 MiB of RAM. It allows up to ten conversations in a 2,560 MiB RAM cache with a 6,144 MiB free-memory floor. Actual capacity depends on the machine and other applications.

## 4. Start a local server

Set `PACK` to an existing file. This writes a new local configuration with an absolute weight path and keeps the template unchanged. Use `nano-1m.json` for long text or `nano-1m-vision.json` for pictures.

~~~bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
profile=docs/mistral5-nano-5090/nano-1m-vision.json
.venv/bin/python - "$profile" <<'PY'
import json, os, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = json.loads(p.read_text())
cfg["models"][0]["model"] = str(pathlib.Path(os.environ["PACK"]).resolve(strict=True))
with open(p.stem + "-local.json", "x") as out:
    json.dump(cfg, out, indent=2)
PY
bin/basalt serve --config "$(basename "$profile" .json)-local.json"
~~~

Each profile gets its own file. On a later launch, run `bin/basalt serve --config nano-1m-vision-local.json` for the example above. For text, use `nano-64k-local.json` or `nano-1m-local.json` as the config path. For a completed BOLT build use `bin/basalt-bolt` as the executable. Stop the previous server before switching.

Open [the web UI](http://127.0.0.1:18187) after loading. All three configurations bind to loopback. The API base is `http://127.0.0.1:18187/v1` and the model name is `mistral-5-nano`. Try this in a second terminal.

~~~bash
curl -fsS http://127.0.0.1:18187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Describe how basalt forms in two sentences."}],"temperature":0,"max_tokens":256}'
~~~

See the [R3 server tests](serving.md) for the difference between first streamed output and the first visible answer. The vision profile uses INT8 KV. The text profiles use FP8 KV. If you enable persistent disk storage, keep a separate directory for each format.
