# Build Nano for an RTX 5090

[Release guide](../mistral5-nano-5090.md) · [Weights](weights.md) · [Optional compiler profiles](profiles.md)

The Linux x86-64 helper defaults to **AMD Zen 5**. Use `--portable` on a different CPU. All three choices build only Mistral 5 support, target NVIDIA SM 120 and leave the model and GPU untouched during compilation. Use the source root for the commands below.

| CPU target | Command | What changes |
| --- | --- | --- |
| Zen 5, including the EPYC 4585PX | `./build-nano` | Enables Zen 5 instructions, tuning, a preference for 512-bit vectors and link-time optimization. |
| Other supported x86-64 CPUs | `./build-nano --portable` | Uses the compiler's baseline CPU target and Basalt's runtime vector dispatch. |
| Zen 5 scheduling with the portable baseline | `./build-nano --tune-only` | Adds `-mtune=znver5` to C, C++ and the CUDA host pass. |

**Coming from [Preview 2](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-nano-mxfp4-5090.2)?** Its default was portable and its `--zen5` selected scheduling alone. In this fork `--zen5` explicitly selects the new native default. A native binary can use Zen 5 instructions throughout the program. Keep it on compatible hardware.

For native Windows x64, follow the [Visual Studio and CMake instructions](../platforms.md#building-on-windows). The [0.12.0.2 results](0.12.0.2.md#what-to-expect) cover Linux x86-64.

## Dependencies

- Linux x86-64, Bash, GNU coreutils, Python 3.10 or newer, CMake 3.24 or newer and Ninja. The build helper uses only the Python standard library. The optional API server uses Python 3.12–3.14 and the packages in `uv.lock`.
- A CUDA 13 toolkit with NVCC and cuBLAS, plus a compatible NVIDIA driver for inference. Use [NVIDIA’s supported host compiler combinations](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy). The checkout reads the toolkit minimum from [release.yml](../../.github/workflows/release.yml), so keep the hidden `.github` directory.
- GCC, G++, `gcc-ar` and `gcc-ranlib` from the same toolchain. [GCC 14 added the Zen 5 target](https://gcc.gnu.org/gcc-14/changes.html). The portable option supports the [project minimum](../building.md) of GCC 13 on Linux. Use a host with AVX2, FMA and F16C for this Nano path.
- The comparison host had 48 GiB RAM and a 32 GiB RTX 5090. Free memory affects automatic expert placement. See [weights](weights.md) for model size and storage requirements.

## Compile and inspect

Choose one variant per fresh checkout or extraction. To see the commands without compiling, pass `--plan`. The [launcher](../../build-nano) runs [the build helper](../../tools/nano-5090/build.py).

```bash
./build-nano --plan
./build-nano
bin/basalt --version
```

The helper builds `bin/basalt`, `bin/basalt-bench` and `bin/basalt-device`. It keeps CMake state and `compile_commands.json` under `build-nano-zen5/`, `build-nano-portable/` or `build-nano-tune-only/`.

The **0.12.0.2 source archive** reports `v0.12.0 (ed63c28c0d)` from its [engine manifest](../../tools/nano-5090/revision.json). The 0.12.0.1 archive reports `v0.12.0 (07f6aadf07)`. A Git checkout reports its own commit. [Check your engine version](0.12.0.2.md#check-your-engine-version) before comparing builds. A change to the listed engine, build, data or server inputs marks that build dirty. The [R12 test binary](hardware.md#r12-test-binary) has a separate revision and checksum.

Builds default to eight parallel jobs. Native builds also allow six GCC link workers. For a smaller memory budget, limit both.

```bash
JOBS=4 ./build-nano --lto-jobs 2
```

Use `CC`, `CXX`, `GCC_AR`, `GCC_RANLIB` and `CUDACXX` for individual tool paths. NVCC uses the same G++ as the C++ build. For example, with a versioned GCC 14 toolchain and a toolkit under `/usr/local/cuda`, inspect the selection with

```bash
CC=gcc-14 CXX=g++-14 GCC_AR=gcc-ar-14 GCC_RANLIB=gcc-ranlib-14 \
CUDACXX=/usr/local/cuda/bin/nvcc ./build-nano --plan
```

Remove `--plan` to build. Clear any inherited compiler or linker flags named by the helper, especially a global `-march=native` when making a portable build. To use a toolchain file or another host target, follow the [general CMake guide](../building.md). For the API server, run `uv sync --locked` and follow the [release guide](../mistral5-nano-5090.md).

## Reproduce the historical R11 and R12 comparison

Start with the [R11 and R12 results](r12-results.md) and [recorded commands](r12-comparison.json). The measured engines used [PGO and BOLT](profiles.md).

For R11 use [the R10 and R11 workload and records](r11-results.md#run-the-native-workload). For R10 use [the R9 to R10 workload and records](r10-results.md#run-the-native-workload). For R9 use [the R9 comparison against upstream](r9-results.md#native-runs) and [chart instructions](r9-results.md#verify-the-figures). The two-build instructions below cover R3.

The [native records](upstream-results.json) include the CMake and build commands, commit IDs, executable digests, expert profiles and individual runs. Both source trees received the **same** compiler options. On the recorded toolchain, `JOBS=14 ./build-nano --plan` reproduces those command arrays. The upstream tree uses the CMake commands directly. Both native binaries were built without compiler training or BOLT.

| Setting | Value in both builds |
| --- | --- |
| Source | [Upstream main at d7f166a2](https://github.com/jesdga95/basalt/commit/d7f166a2bbbbb36b6ff986a314fc6ddaad6be1f2) and [fork at 104b9ae2](https://github.com/slow4cyl/basalt-zen5-5090-nano/commit/104b9ae2584fc3d3db9509ff756c1358cc4d2b1c) |
| Host | GCC and G++ 16.2.1, CMake 3.31.6, Ninja, Release |
| C and C++ | `-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition` |
| CUDA | NVCC 13.5.79, `120-real`, `-O3 -DNDEBUG -Xcompiler=-march=znver5,-mtune=znver5` |
| Targets | `BASALT_MODELS=mistral5`, `BUILD_TESTING=ON`, `BASALT_BUILD_BENCH=OFF` for optional microbenchmarks, NVTX and Python environment setup off |

The [vector width preference](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html) guides GCC's vectorizer. Individual source files still have their own ISA settings. The measured difference includes engine changes, differing automatic expert placement and generated sequences. It cannot quantify a compiler flag's contribution.

### Replot the generation chart

Use Python with Pillow and FreeType built with WOFF2 support. The [renderer](upstream_chart.py) reads the bundled Geist fonts, checks the four automatic runs against the published summary and writes desktop and phone PNG files. Run `--values-only` to print the numbers without writing images.

```bash
python3 docs/mistral5-nano-5090/upstream_chart.py --out figures
```

## Source archives and patches

The [complete 0.12.0.2 source archive](setup.md#1-get-the-source) includes all engine and server changes. It needs no patches. Use a fresh directory for the build.

For a Git checkout, choose **one** patch according to the exact clean starting commit. Both routes produce the complete 0.12.0.2 release tree, including documentation and tools.

| Clean starting point | Patch |
| --- | --- |
| [Nano 0.12.0.1 release tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/5ba1a27aaa193922092466f2a4819bc4932e8f48) at `5ba1a27aaa` | [nano-0.12.0.2-source.patch](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/nano-0.12.0.2-source.patch) |
| [Upstream Basalt v0.12.0](https://github.com/jesdga95/basalt/tree/09a63c28966a905ba28752d74fd99a7ce970c961) at `09a63c2896` | [nano-0.12.0.2-upstream.patch](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/nano-0.12.0.2-upstream.patch) |

Verify the selected patch and [source.json](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/source.json) against [SHA256SUMS](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/SHA256SUMS). Follow the [upgrade instructions](0.12.0.2.md#upgrade-from-01201) for the Nano tag. For the upstream route, start at the upstream commit above and use `nano-0.12.0.2-upstream.patch`. After `git apply --index`, compare `git write-tree` with `release_tree` in `source.json`.

### Earlier releases

The [0.12.0.1 instructions](0.12.0.1.md#upgrade-from-r12) cover the historical upgrade from R12. To build 0.12.0.2 directly from an older installation, use the full 0.12.0.2 archive.

Download the [R12 assets](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.12). For a fresh build, choose `basalt-zen5-5090-nano-0.11.0.12.tar.gz`. It includes the helper, configuration templates and documentation. The separate `source.json` identifies the release tree, the public code revision, the measured build, earlier R3 comparisons and patch bases.

| Optional asset | Starting point | Result |
| --- | --- | --- |
| `nano-engine.patch` | Official v0.11.0 at `14a54d7236` | Measured R3 source |
| `nano-r3.patch` | Preview 2 **engine** at `21ad71dc9f` | The same R3 source |
| `nano-r4.patch` | R3 **release tag** at `f28030cbf5` | R4 engine and server at `aa0ba983f5` |
| `nano-r4-source.patch` | Same R3 release tag | Full R4 release tree including packaging and guides |
| `nano-r5.patch` | R4 **release tag** at `3245310427` | R5 engine and server at `4b813b7854` |
| `nano-r5-source.patch` | Same R4 release tag | Full R5 release tree including packaging, results and guides |
| `nano-r6.patch` | R5 **release tag** at `8a493d54f1` | R6 engine at `22a6ff8925` |
| `nano-r6-source.patch` | Same R5 release tag | Full R6 release tree including the measurement files and guides |
| `nano-r9.patch` | R6 **release tag** at `24fce2df61` | R9 engine and server at `b8fded2db0` |
| `nano-r9-source.patch` | Same R6 release tag | Full R9 release tree including credits, templates and evidence |
| `nano-r10.patch` | R9 release tag at `883bb65071` | R10 engine and tests at `0abf86c9fe` |
| `nano-r10-source.patch` | Same R9 release tag | Complete R10 tree including the guide, profiles, checks and credits |
| `nano-r11.patch` | Public R10 branch at `4419ef477a` | R11 engine, server and tests at `e62c270bb1` |
| `nano-r11-source.patch` | R10 release tag at `8b124a52fc` | Full R11 tree, including the six-way model report, build helper, checks, results and credits |
| `nano-r12.patch` | R11 release tag at `0af4eba13f` | R12 code at `bcc9e4ccb1`, including the engine, server, tests and related API and precision notes |
| `nano-r12-source.patch` | Same R11 release tag | Full R12 tree including the updated archive stamp, build tools, guides, results and credits |
| [`nano-bf16-attention.patch`](nano-bf16-attention.patch) | R3 source | Diagnostic BF16 attention products with FP8 KV storage. This changes arithmetic and was excluded from the measured binaries. |

**Upgrading from R11.** Start with a clean [R11 release tag](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/v0.11.0-zen5-5090-nano.11). Apply **one** R12 patch. Choose `nano-r12-source.patch` for the complete release or `nano-r12.patch` to review and integrate just the code changes and their supporting files. The complete archive needs no patches.

For a historical R11 build, use the [R11 archive](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.11.0-zen5-5090-nano.11) or [choose one R11 patch](r11.md#upgrade-from-r10).

For R10, use the archive or apply **one** R10 patch to the clean `v0.11.0-zen5-5090-nano.9` tag. [Upgrade from R9](r10.md#upgrade-from-r9) explains the choices. The older patch routes below remain available for historical builds.

For R9, use the complete archive or apply **one** R9 patch to a clean checkout of `v0.11.0-zen5-5090-nano.6`. The full source patch contains the updated profiles and archive stamp. [Upgrade instructions](r9.md#upgrade-from-r6) cover existing local configurations. The other patches below are for historical builds.

To upgrade from R5, start with a clean checkout of `v0.11.0-zen5-5090-nano.5`. Apply **one** R6 patch. Choose `nano-r6-source.patch` if you also want the build metadata, release notes and results. The complete R6 archive needs no patches.

To upgrade from R4, apply **one** R5 patch to the clean R4 release tag. Use `nano-r5-source.patch` to include the build metadata, results and documentation. The two R4 patches remain available to update the R3 release tag. For historical R3 builds, the first two patches in the table are alternatives. Neither uses the current upstream comparison revision as its base. To verify one in a clean, disposable checkout of its starting commit, download the corresponding patch beside the checkout and run

```bash
git apply --check ../nano-engine.patch &&
git apply --index ../nano-engine.patch &&
test "$(git write-tree)" = f97158c319fac933fd06897cb74c2d4d60bea054
```

For the second route substitute `nano-r3.patch` in both commands. The patches stop at the measured engine tree, whose original helper still has Preview 2 semantics. Use the tagged release for the new helper.

## Package the source

To package the committed release, use a full-history checkout at the tag. The [packager](../../tools/nano-5090/package.py) checks the release and patch results in an isolated Git index, archives committed files, verifies their contents and modes and writes `SHA256SUMS`. The 0.12.0.2 packager writes the source archive, both patches, the three configurations, a [Markdown guide ZIP](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/basalt-nano-0.12.0.2-guide.zip) and `source.json`. Its checksum list covers this set. The [published checksums](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/SHA256SUMS) also cover the separately assembled downloads on the [release page](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/tag/v0.12.0-zen5-5090-nano.2).

```bash
python3 -IB tools/nano-5090/package.py --out ../nano-dist &&
  (cd ../nano-dist && sha256sum --check --strict SHA256SUMS)
```
