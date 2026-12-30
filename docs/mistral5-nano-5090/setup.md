# Start Mistral 5 Nano on one RTX 5090

[Release guide](../mistral5-nano-5090.md) · [Build choices](build.md) · [Model conversion](weights.md) · [Test hardware](hardware.md)

Use Linux x86-64 with an RTX 5090, the [build dependencies](build.md#dependencies) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The measured machine had 32 GiB VRAM and 48 GiB RAM. Allow space for a **55.15 GiB** pack, plus the original checkpoint if converting. Close other GPU-heavy programs first.

**For text and images, start Nano 0.12.0.4 with the 1M vision preset.** If you already run 0.12.0.3, see [how to upgrade](0.12.0.4.md#upgrade-from-01203).

## 1. Get the source

Download the [0.12.0.4 source archive](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.4/basalt-zen5-5090-nano-0.12.0.4.tar.gz) and [SHA256SUMS](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.4/SHA256SUMS) into an empty directory. Open Bash there and verify the archive before extracting it.

~~~bash
archive=basalt-zen5-5090-nano-0.12.0.4.tar.gz
awk -v file="$archive" '$2 == file {print}' SHA256SUMS | sha256sum --check --strict - &&
  tar -xzf "$archive" &&
  cd basalt-zen5-5090-nano-0.12.0.4
~~~

If using a checkout of this release, start in its root directory. Keep the hidden `.github` directory. CMake reads the minimum CUDA version from it.

## 2. Build and get the weights

On a Zen 5 CPU, run the commands below. The default uses Zen 5 instructions. On another supported x86-64 CPU, use `./build-nano --portable` in a fresh extraction. [PGO and BOLT](profiles.md) are optional.

~~~bash
./build-nano &&
  uv sync --locked &&
  bin/basalt --version
~~~

The archive build should report `v0.12.0 (242fcd7f07)`. [Check the commit](0.12.0.4.md#check-your-engine-version) to tell Nano editions apart.

Use a compatible Nano `.basalt` pack. We converted [Nano Heretic](weights.md#download-and-convert) locally. It changes model behavior relative to the [original Mistral release](../models/mistral5.md#pack). The archive includes the code, guides and profiles. Obtain the weights separately. The pack includes the drafter.

## 3. Choose a profile

For images and text together, use **1M vision**. The [image encoder](../models/mistral5.md#vision) runs on the GPU and reads weights from the pack as needed. Both text-only profiles leave vision off.

| Setting | [1M vision](nano-1m-vision.json) | [64K text](nano-64k.json) | [1M text](nano-1m.json) |
| --- | --- | --- | --- |
| Total token positions | 1,048,576 | 65,536 | 1,048,576 |
| KV cache | INT8 | FP8 | FP8 |
| Vision | Dynamic, streamed | Off | Off |
| Expert placement | Automatic | Automatic | Automatic |
| CPU expert workers | 15 | 15 | 15 |
| Speculation level | 4 | 4 | 4 |

The 1M vision profile keeps the [INT8 choice from 0.12.0.1](0.12.0.1.md#how-we-checked-the-release). The [R11 and R12 measurements](r12-results.md) used [FP8 KV with vision](r12-vision.json). The encoder chooses [projection precision](../precision/mistral5.md) for each picture after resizing.

All three profiles set `"fit-max-tokens": true`. A request for more output than fits is capped at the remaining space. The prompt must still fit. Set the option to `false` in your local file if you prefer an error for an oversized output request. See [vision and streaming examples](r9.md#reuse-an-image).

Keep space for reasoning and the answer inside the limit. If your CPU has fewer cores, remove `pool-workers` from your **local copy** to let Basalt choose. Both 1M profiles reserve 712 MiB of VRAM and 4,096 MiB of RAM. Each allows up to ten conversations in a 2,560 MiB RAM cache with a 6,144 MiB free-memory floor. Actual capacity depends on the machine and other applications.

For the [short-context text comparison](0.12.0.4.md#when-it-applies), start with a separate local copy of the 64K text file and set `"kv": "int8"`. Keep the 1M vision file for image requests.

## 4. Start a local server

From the source root, set `PACK` to your model file. The commands create a new local configuration and start the server only if that file was written successfully. For text alone, change `profile` to the path of either text template above.

~~~bash
export PACK=/absolute/path/to/NemoChonk-Nano-95B-A7B-Heretic-MXFP4-MTP.basalt
profile=docs/mistral5-nano-5090/nano-1m-vision.json
.venv/bin/python - "$profile" <<'PY' &&
import json, os, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = json.loads(p.read_text())
pack = pathlib.Path(os.environ["PACK"]).resolve(strict=True)
if not pack.is_file():
    raise SystemExit("PACK must point to a model file")
cfg["models"][0]["model"] = str(pack)
with open(p.stem + "-local.json", "x") as out:
    json.dump(cfg, out, indent=2)
PY
  bin/basalt serve --config "$(basename "$profile" .json)-local.json"
~~~

The script leaves existing configurations untouched. On a later launch, run `bin/basalt serve --config nano-1m-vision-local.json` for the example above. For text, use `nano-64k-local.json` or `nano-1m-local.json` as the config path. For a completed BOLT build use `bin/basalt-bolt` as the executable. Stop the previous server before switching.

Open [the web UI](http://127.0.0.1:18187) after loading. All three configurations bind to loopback. The API base is `http://127.0.0.1:18187/v1` and the model name is `mistral-5-nano`. Try this in a second terminal.

~~~bash
curl -fsS http://127.0.0.1:18187/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Describe how basalt forms in two sentences."}],"temperature":0,"max_tokens":256}'
~~~

See the [R3 server tests](serving.md) for the difference between first streamed output and the first visible answer. The vision profile uses INT8 KV. The text profiles use FP8 KV. If you enable persistent disk storage, keep a separate directory for each format.
