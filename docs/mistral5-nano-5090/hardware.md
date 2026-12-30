# Nano test hardware and software

[Release guide](../mistral5-nano-5090.md) · [0.12.0.4 runs](0.12.0.4.md#what-to-expect) · [0.12.0.3 runs](0.12.0.3.md#what-to-expect) · [0.12.0.2 runs](0.12.0.2.md#what-to-expect) · [0.12.0.1 runs](0.12.0.1.md) · [R12 runs](r12-results.md) · [R11 runs](r11-results.md) · [R10 runs](r10-results.md) · [R9 runs](r9-results.md) · [R3 native](upstream.md) · [R3 server](serving.md) · [Build options](build.md)

All new measurements used **one GeForce RTX 5090 at a 600 W power limit**. They describe this machine. Available VRAM, RAM bandwidth, CPU speed and the model pack can all affect expert placement and results.

| Component | Test configuration |
| --- | --- |
| Processor | AMD EPYC 4585PX, 16 Zen 5 cores, 32 threads, 96 + 32 MiB L3, one NUMA node |
| Motherboard | ASUS ROG Crosshair X870E Apex, BIOS 2306 |
| RAM | V-Color 2 × 24 GiB, dual-channel DDR5-8400 |
| Graphics | NVIDIA GeForce RTX 5090, 32 GiB GDDR7, SM 120, PCIe 5.0 ×16 |
| Storage | Intel Optane P5800X 1.6 TB, ext4 |
| OS | CachyOS with a custom `7.4.0-3-cachyos-epyc-nano-bb` kernel, Clang AutoFDO and Propeller |
| CPU policy | SMT enabled, AMD P-State EPP, performance governor, 15 expert workers |
| Toolchain | NVIDIA driver 620.85.02, CUDA 13.5.79, GCC 16.2.1, CMake 3.31.6, Ninja, Release, `120-real` |

## GPU settings

The card was overclocked. These are the configured offsets on the test machine. The software leaves clocks, voltages and power limits alone. Actual clock speeds vary under load. The [R9 native runs](r9-study.json) and [R3 runs](upstream-results.json) include per-task clock samples.

| Domain | Clock offset | Voltage offset |
| --- | ---: | ---: |
| GPC | +264 MHz | −38 mV |
| XBAR | +392 MHz | −12 mV |
| SYS | +392 MHz | −10 mV |
| NVD | +392 MHz | −8 mV |
| Memory | +6,000 MHz in driver units | Unchanged |

## Nano 0.12.0.4 test binary

The [0.12.0.4 comparison](0.12.0.4.md#what-to-expect) used the same RTX 5090 at 600 W, EPYC 4585PX and [Heretic pack](weights.md). The 16K and 64K benchmark labels describe prompt sizes. Both reads used the benchmark’s 59,375-position context and INT8 KV. A separate check used the [1M vision preset](nano-1m-vision.json). The [checks file](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.4/checks-0.12.0.4.json) identifies the binaries.

## Nano 0.12.0.3 test binary

The [comparison with 0.12.0.2](0.12.0.3.md#what-to-expect) used a single RTX 5090 at a 600 W power limit, an AMD EPYC 4585PX and 48 GiB RAM. The [INT8 vision profile](nano-1m-vision.json) and Heretic pack are unchanged. [Release checks](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.3/checks-0.12.0.3.json) identify the two local executables and the reference data.

## Nano 0.12.0.2 test binary

The [0.12.0.2 comparison](0.12.0.2.md#what-to-expect) used Basalt 0.12.0, [INT8 KV at 1M](nano-1m-vision.json), Heretic MXFP4 and one slot. The engine revision was `ed63c28c0d`. The local service uses a different runtime library path from the standalone build. The [checks file](https://github.com/slow4cyl/basalt-zen5-5090-nano/releases/download/v0.12.0-zen5-5090-nano.2/checks-0.12.0.2.json) records the executable hashes for both builds.

## R12 test binary

The [R11 and R12 comparison](r12-results.md) used the [1M vision profile](r12-vision.json), 15 workers and the [Heretic pack](weights.md) without Engram. Both measured engines used GCC PGO and LLVM BOLT. The [standard build checks](r12-checks.json) ran separately.

| R12 reference | Value |
| --- | --- |
| Public code | [`bcc9e4ccb1`](https://github.com/slow4cyl/basalt-zen5-5090-nano/tree/bcc9e4ccb13a9d2408130dd94b0da4e8fe561143) |
| Measured source revision | `3bc61a76caafc61e1def71fd396fa6a9125477d7` |
| Measured engine SHA-256 | `d839caedb1420627acd2227877aa21c8929069b8ac7dc2b45a74492c2dd94332` |

The [build records](r12-comparison.json) identify the public server and measured native engine separately. A local [profiled build](profiles.md) trains on your machine and can produce a different checksum.

## R11 test binary

The [R10 and R11 tests](r11-results.md) used an AMD EPYC 4585PX, one RTX 5090 with a 600 W power limit, 48 GiB of RAM and 15 workers. The measured build (`e95c038854`) used fresh GCC and LLVM BOLT training data. Its engine SHA-256 is `b5314cb46868d417eff1aab6580c33569b0ce44469fa1d826ab99263ae309bbc`. The [public source](r11.md#source-identity) carries the same changes. Results apply to the settings in the report. An unprofiled build can behave differently.

## R10 test binary

The R9 and R10 comparison used separate GCC and LLVM BOLT profiles. The measured R10 engine has SHA-256 `f654b2e87268abb62f1a225aa7aa12470e9a3e652b11f9b7f4b0b6574045982a`. Its local identifier was `d83aaa6359`. The [public source](r10.md#source-identity) retains exactly the measured native code changes on the tagged R9 base. The release is source only.

## R9 test binaries

The [R9 comparison](r9.md#measurements) used the same profiled R6 executable as below. The R9 native executable at `c5be6658e4` has SHA-256 `2335d072e1e80f421f0f2afc9c2c3954f45c5802f5b251bd5986344458044955`. See [both build records](r9-comparison.json) for the individual compiler profiles and driver digests.

## R6 test binaries

The [R6 comparison](r6.md) uses separate GCC profiles and BOLT training for each build. On the machine above, the executable SHA-256 values were

| Engine | SHA-256 |
| --- | --- |
| R5 `d0a61204ee` | `ff39e6b5b0698f862f37879e78724d6083eafbdb15e0fc91883523baf31219e0` |
| R6 `22a6ff8925` | `52b3aa8786a8c2ff5049939d4d6cc0d89e01cb69badf30bcaca4c628e4964757` |

## R3 build identity

The [matched source comparison](upstream.md) uses the native Zen 5 compiler settings on both checkouts. Neither of those binaries uses profile-guided optimization. The [HTTP comparison](serving.md) also measures the separately optimized server executable. Its [R3 profile recipe](https://github.com/slow4cyl/basalt-zen5-5090-nano/blob/f28030cbf5658a9da552e3c6a11888d605406dd1/docs/mistral5-nano-5090/profiles.md) uses GCC PGO followed by LLVM BOLT. The published source contains synthetic training inputs so that another machine can generate its own profiles.

| Executable | SHA-256 |
| --- | --- |
| Upstream native | `e46dd6b0f6bd65ba58ef46f433fd284459053d561236d554804c683dcd21a45f` |
| Christmas native | `5198b58d3e2011b0598449fe865f9750e7ba275bd79f808455dc687813d5826f` |
| Christmas profiled | `532681f94a29ebbf3e2f7949345cf8ac1a2ab4e6145590b504ffbce4343bfc18` |
| R3 Portable, 64K build check | `39c0390b7fbfddb06a601b46ad4097d0be19bb0adf6ef5ef9022c95fecd32801` |
| R3 Zen 5, 64K build check | `d06f99d0e8c4a599f5205835308b8ed8790fbb6524c1ad85bfe9d5cdf8db2ec2` |

The [64K build check](validation.md#64k-build-comparison) used fresh checkouts. Its Zen 5 executable has the same source revision and CMake options as the native Christmas build above, but the executable hashes differ. The published results identify each binary separately.

No custom kernel, overclock, downloaded execution profile or system tuning script is required to build the source. The [historical checks](validation.md) identify their own baselines.
