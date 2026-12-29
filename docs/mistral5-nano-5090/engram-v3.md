# Engram V3 for Nano R12

> **Archived R12 instructions.** The kit below requires the R12 source archive. Match the kit to your source release. See [Engram for 0.12.0.2](0.12.0.2.md#optional-engram-v3) or [the 0.12.0.1 kit](0.12.0.1.md#optional-engram-v3).

**Engram is off by default.** The [standard R12 setup](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/775a82ad0c67a789d2ed593e53b34c0e3e41794c/docs/mistral5-nano-5090/setup.md) works without any extra files. If you opt in, you get a second engine that reads learned patterns from a local table as it processes text. It uses your existing Nano model and keeps vision enabled.

[**Download the R12 Engram kit**](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/basalt-nano-r12-engram-v3.tar.gz) · [SHA-256](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12/basalt-nano-r12-engram-v3.tar.gz.sha256) · [Source inventory and input versions](engram-v3.json) · [Earlier quality tests](nano-quality.md)

| Decision | What to expect |
| --- | --- |
| Extra storage | **94.64 GiB** for the three downloads, plus about 73 MiB of generated data, the build and temporary files. You still need your own Nano pack. |
| Answer quality | On our [earlier R10 test](nano-quality.md), Stock Nano gained one correct answer out of 96, Heretic gained four and BreadChonk v4 gained two. One run per variant gives limited evidence. |
| Speed | The R10 variants generated about **13–14% fewer tokens per second** on longer answers with V3. The [R12 speed comparison](r12-results.md) used plain Heretic. |
| Compatibility | We tested Linux x86-64 on Zen 5, one RTX 5090, 48 GiB of RAM, a [Heretic MXFP4 pack](weights.md) and local NVMe storage. One slot, 1M FP8 context and streamed vision. |
| Switching back | Stop the Engram process and start your ordinary R12 server. You can keep the downloads. |

## 1. Get both source archives

You need the [R12 build dependencies](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/5d36809b228e354a991a7d5e20e4c90137f19426/docs/mistral5-nano-5090/build.md#dependencies), GNU patch, binutils, the liburing development package, Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/getting-started/installation/). The donor filesystem must support direct reads and Linux must allow io_uring. The kit is for a native Linux build. Use a trusted, private directory on a fast disk.

Run the commands in Bash. This first step fetches source only. The Engram kit has its own checksum alongside the original R12 source checksum list.

~~~bash
mkdir -p "$HOME/nano-v3"
cd "$HOME/nano-v3"
(
  set -euo pipefail
  release=https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.11.0-zen5-5090-nano.12
  src=basalt-zen5-5090-nano-0.11.0.12.tar.gz
  kit=basalt-nano-r12-engram-v3.tar.gz
  for file in "$src" SHA256SUMS "$kit" "$kit.sha256"
  do
    curl -fsSLO "$release/$file"
  done
  grep -F "  $src" SHA256SUMS | sha256sum --check -
  sha256sum --check "$kit.sha256"
  tar -xzf "$src"
  tar -xzf "$kit"
  (cd basalt-nano-r12-engram-v3 && sha256sum --check SHA256SUMS)
)
~~~

## 2. Build and prepare the table

Use the same terminal. Set `MODEL` to the absolute path of your own Nano pack. Keep the kit, source, build and data in separate directories. Read the [input terms and credits](#inputs-and-credits) first.

~~~bash
cd "$HOME/nano-v3/basalt-nano-r12-engram-v3"
R12="$HOME/nano-v3/basalt-zen5-5090-nano-0.11.0.12"
BUILD="$HOME/nano-v3/build"
ASSETS="$HOME/nano-v3/data"
MODEL="/path/to/your/Nano-MXFP4.basalt"
bash setup.sh --source "$R12" --out "$BUILD" --assets "$ASSETS" --jobs 8 --download
~~~

**Only `--download` fetches the three extra model files.** Setup also installs Python dependencies into a private environment. The first import checks the complete files and builds the lookup index locally. If the network drops after compilation, rerun `bash setup.sh --resume --out "$BUILD" --assets "$ASSETS" --download`.

<details>
<summary><strong>I already have the files</strong></summary>

Use the exact revisions under [inputs and credits](#inputs-and-credits). Place these three regular files under `$ASSETS` and omit `--download` in step 2. Setup reads the shard in place.

~~~text
adapter/nemochonk95b_engram_l1_graft_v3.safetensors
donor/model-00047-of-00048.safetensors
donor/tokenizer.json
~~~

The first pass verifies all three hashes. Later starts check file identity, size, timestamps and headers. After moving the data, use `bash setup.sh --resume --out "$BUILD" --assets "$ASSETS"`. To force a full reread, run `"$BUILD/.venv/bin/python" -IB prepare.py --assets "$ASSETS" --verify`.

</details>

## 3. Check the setup and start

Check your model tokenizer, prepared files and local reader without loading the GPU.

~~~bash
python3 -IBu run.py --build "$BUILD" --assets "$ASSETS" --model "$MODEL" --check
~~~

Stop other inference on that GPU. This next command starts a temporary local server, checks text and vision, verifies Engram activity and exits.

~~~bash
python3 -IBu run.py --build "$BUILD" --assets "$ASSETS" --model "$MODEL" --smoke-test
~~~

Once that passes, start your session.

~~~bash
python3 -IBu run.py --build "$BUILD" --assets "$ASSETS" --model "$MODEL"
~~~

Open [the local UI](http://127.0.0.1:18187) or point a client at `http://127.0.0.1:18187/v1` with model name `mistral-5-nano`. Keep the terminal open. The first text request initializes Engram. The terminal prints **Engram V3 active** after it sees both donor lookups and a positive gate sample. A short answer may finish before that sample.

**To turn Engram off**, press Ctrl+C and start your [ordinary R12 server](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/5d36809b228e354a991a7d5e20e4c90137f19426/docs/mistral5-nano-5090/setup.md#4-start-a-local-server). The launcher keeps conversation state separate and disables disk conversation caching. Save anything important before you stop.

<details>
<summary><strong>What we verified and what to do if setup fails</strong></summary>

We built the kit from the R12 source archive. On a 5090 with Heretic, the engine found a color in a passage, read the Basalt logo, answered a follow-up about that image and answered the text question again. We saw active gates and reads from shard 47. We also checked a regular server start and shutdown. These are integration checks. We have no paired R12 quality or performance result for Engram.

The add-on uses the V3 reference gate at 0.705 on text rows. Picture embeddings bypass it. The build uses the standard compiler optimizations without the machine-specific R12 benchmark profiles. The patched executable reports `bcc9e4ccb1-dirty` because applying the add-on changes the tagged source. The build writes its own record in `engram-build.json`.

- If the source check fails, extract the named archive with the hidden `.github` directory intact. Use a new output folder. The branch can contain later documentation changes.
- If the reader cannot open, check the donor disk's direct I/O support and the host's io_uring permissions. The optional reader needs both.
- The reader checks the Nano layout and tokenizer. Verify the complete model separately against a checksum you trust.
- If a reader fails mid-session, close the launcher, check the data and restart. The launcher does not silently switch to plain Nano.

</details>

## Inputs and credits

- [jesdga95 and the Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors) built the engine. See [R12 credits](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/5d36809b228e354a991a7d5e20e4c90137f19426/docs/mistral5-nano-5090/credits.md) and [the base MIT license](../../LICENSE).
- [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) published Nano. [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) published Heretic. Review the [model terms](weights.md#licenses) before use.
- [nxtlvltech](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/tree/7cbec9ba54ddc54c12af7ac3a37396f0bf348a85) published the root V3 adapter and reference code. The kit uses the root file. The `basalt_pr3932/` fit has different parameters. The [B-Line contributors](https://github.com/nxtlvlyt/b-line) and Xenithium contributed the underlying design.
- [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) supplied shard 47 of 48 and its tokenizer. You need only that shard.
- [slow4cyl](https://github.com/slow4cyl) with OpenAI Codex integrated the graft for this fork. The separate source kit includes the code, full notices, version pins and SHA-256 hashes. No model weights or compiled binaries are included.
