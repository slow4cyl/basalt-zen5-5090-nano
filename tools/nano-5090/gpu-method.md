# Nano CUDA timing and arithmetic checks

These synthetic tests measure two operations in isolation on a single RTX 5090. They do not measure chat throughput. One graph can overlap work that is serialized here. A live CPU expert reply can arrive later than a test reply. Use the serving and forced-row results to judge the complete engine.

The baseline source was R10 `d83aaa63598e014a668fcca34703b5cecd28aeca`. The candidate was the initial ten-change integration `31d118ba7b31646b37d6bacc423882b48524e1ee`, before the explicit CPU sector unroll and profile-guided release builds. Each build supplied its own CUDA libraries. The same expanded gate test drove both builds. Power limit was 600 W. Graphics clock snapshots in run order were 3,225, 3,225, 3,210 and 3,210 MHz. Memory clock snapshots were 16,801 MHz throughout. Snapshots do not establish constant clocks.

All raw times and means below are microseconds per operation. The calculation uses the rounded raw values, with two observations per column. Time saved is `100 × (1 − mean B / mean A)`. These small samples do not support a confidence interval. For both tables logical GB/s is `useful bytes / (1,000 × mean microseconds)` in decimal units. The counters below are defined analytically. They do not measure DRAM or PCIe traffic.

## Gate normalization and projection

The [gate launch change by jhumbo](https://github.com/jesdga95/basalt/pull/5110) allows the dependent projection to start sooner. At one through eight rows its first weight loads can precede the wait for activation codes. Wider products take different paths, with a packed projection at 32 rows. Only the first table compares R10 (A) with the initial integration (B). The columns follow the actual order A, B, B, A.

One operation runs the gate norm and a 1,536-to-3,072 projection for T rows. Each graph contains 200 operations. After one warm replay, the host times 100 replays with stream synchronization per replay, then divides elapsed time by 20,000. The useful byte count is one packed MXFP8 weight matrix per operation, including scales, `3,072 × (1,536 / 128) × 132 = 4,866,048` bytes at every T. Input, output, intermediate traffic, repeated fetches and synchronization add time without increasing that count.

| T | A1 | B1 | B2 | A2 | Mean A | Mean B | Saved | A GB/s | B GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.288 | 3.230 | 3.232 | 4.293 | 4.2905 | 3.2310 | 24.69% | 1134.14 | 1506.05 |
| 2 | 4.319 | 3.315 | 3.312 | 4.337 | 4.3280 | 3.3135 | 23.44% | 1124.32 | 1468.55 |
| 3 | 4.353 | 3.427 | 3.427 | 4.374 | 4.3635 | 3.4270 | 21.46% | 1115.17 | 1419.91 |
| 4 | 4.461 | 3.417 | 3.425 | 4.451 | 4.4560 | 3.4210 | 23.23% | 1092.02 | 1422.41 |
| 8 | 5.573 | 4.177 | 4.172 | 5.534 | 5.5535 | 4.1745 | 24.83% | 876.21 | 1165.66 |
| 9 | 5.710 | 5.351 | 5.345 | 5.707 | 5.7085 | 5.3480 | 6.32% | 852.42 | 909.88 |
| 16 | 6.100 | 5.399 | 5.401 | 6.089 | 6.0945 | 5.4000 | 11.40% | 798.43 | 901.12 |
| 17 | 7.662 | 6.743 | 6.750 | 7.673 | 7.6675 | 6.7465 | 12.01% | 634.63 | 721.27 |
| 31 | 10.440 | 8.806 | 8.818 | 10.425 | 10.4325 | 8.8120 | 15.53% | 466.43 | 552.21 |
| 32 | 6.846 | 6.579 | 6.594 | 6.860 | 6.8530 | 6.5865 | 3.89% | 710.06 | 738.79 |

For each width the fixture overwrote the intermediate and output buffers before 64 direct and 64 graph calls. It checked the Q8_1 codes and FP32 projections against each build's own plain launches. All 5,120 comparisons passed. Each executable reported 4,905 programmatic launches. This checks launch ordering and repeatability within each build. A separate test is needed for cross-build model outputs.

## Expert merge and weighted sum

The [single-card merge change by aleka07](https://github.com/jesdga95/basalt/pull/5095) combines remote and local expert outputs directly into the weighted sum and normalization. This adaptation keeps R10's warm-up thresholds. Both observations come from the **same candidate build**. Each process ran split (A) first and fused (B) second. This comparison does not reverse their order.

One operation handles T rows with ten selections per row, each 768 FP32 values wide. Remote replies were already ready and the timed calls had no prefetch. Each timing includes 200 direct operations after one warm call with a device synchronization before and after the timed loop. Count exactly one logical source per selection, each routing weight, an output per row and the normalization vector once, `4 × (10 × T × 768 + 10 × T + T × 768 + 768)` bytes. This convention excludes routing IDs, tables, tickets, split intermediates and repeated reads. It gives both methods equal credit for the same result.

| T | Remote selections | Bytes | A1 | B1 | A2 | B2 | Mean A | Mean B | Saved | A GB/s | B GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 70,736 | 4.877 | 3.509 | 4.900 | 3.519 | 4.8885 | 3.5140 | 28.12% | 14.47 | 20.13 |
| 3 | 8 | 104,568 | 6.471 | 3.912 | 6.490 | 3.886 | 6.4805 | 3.8990 | 39.83% | 16.14 | 26.82 |
| 4 | 13 | 138,400 | 8.339 | 4.391 | 8.331 | 4.382 | 8.3350 | 4.3865 | 47.37% | 16.60 | 31.55 |

The correctness check also covered all-local, all-remote, sparse, mixed and aborted work, with and without warming. At T = 1, 2, 3, 4, 5, 8, 16 and 32 the fused results matched the split FP32 results bit for bit. The maximum absolute error against the independent FP64 computation was 8.914 × 10⁻⁷. The maximum stabilized relative error was 1.978 × 10⁻⁵, computed as `|result − reference| / (|reference| + 0.01)`. The denominator uses addition, including for nonzero references.

The local savings in these tables cannot be added or converted directly to tokens per second. Expert placement, host waiting, prompt and decode geometry, actual width frequencies and overlap all affect how much latency reaches the user.

## Reproduce the expanded CUDA tests

The measured source and its public counterpart have identical Git trees under `src/` and `include/`. The top-level `CMakeLists.txt` matches as well. The full Git revisions differ. These instructions use the public history.

| Arm | Measured revision | Equivalent public source |
| --- | --- | --- |
| A, R10 | `d83aaa63598e014a668fcca34703b5cecd28aeca` | `4419ef477a6a0cac5fb440ebbda57500dcad09d5` |
| B, initial ten | `31d118ba7b31646b37d6bacc423882b48524e1ee` | `ac0391b2224eada3d08e33729a22a139f725e13b` |

B is the parent of the CPU unroll commit `e62c270bb1632334d83c10c89b7fd0b4b0243fb1`. Use this parent for the CUDA comparison. Both arms use an expanded copy of B's test header. The header checks T9 and the partial T17 and T31 cases, and overwrites the packed T32 scratch before comparison. It is included only by the standalone program. The engine sources stay clean.

Use Bash at the root of a full checkout containing this guide, `gate-pair.cpp` and `gate-tail.patch`. The measured system used Linux x86-64, Zen 5, GCC 16.2.1, CMake, Ninja, CUDA 13.5 and an RTX 5090. Both arms used the same toolchain. The CUDA toolkit path below should contain `bin/nvcc`, `targets/x86_64-linux/include`, `targets/x86_64-linux/lib` and `lib/libcudart_static.a`. Set `FIX` to the absolute directory containing the two fixture files if they are elsewhere. No weights are required.

```bash
set -euo pipefail
FIX=${FIX:-"$PWD/tools/nano-5090"}
CUDA=${CUDA:-/opt/cuda}
OUT=$(mktemp -d)
A=4419ef477a6a0cac5fb440ebbda57500dcad09d5
B=ac0391b2224eada3d08e33729a22a139f725e13b
test "$(git rev-parse e62c270bb1632334d83c10c89b7fd0b4b0243fb1^)" = "$B"
git worktree add --detach "$OUT/A" "$A"
git worktree add --detach "$OUT/B" "$B"
K=src/models/mistral5/kernels
mkdir -p "$OUT/test/$K"
cp "$OUT/B/$K/gate_norm_parity.hpp" "$OUT/test/$K/"
(
    cd "$OUT/test"
    git apply --check "$FIX/gate-tail.patch"
    git apply "$FIX/gate-tail.patch"
    printf '%s  %s\n' 11ea518b150fdd04655532ef5697ee1b22a421bc83f1655ba00b71a59bf5e8d0 \
        "$K/gate_norm_parity.hpp" | sha256sum --check
)
printf 'Results directory %s\n' "$OUT"
```

The benchmark links test code directly to each build's static libraries. Only the candidate has the fused merge function. The `INCLUDE_NANO_MERGE_CASE` definition controls the test driver alone. Six LTO jobs were used for the source builds and one for the small driver. The compiler flags below reproduce the ordinary, unprofiled library configuration.

```bash
host='-O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 -flto=6 -fno-math-errno -fno-reorder-blocks-and-partition'
for arm in A B
do
    src="$OUT/$arm"
    build="$src/build-nano-zen5"
    merge=0
    if [[ "$arm" == B ]]
    then
        merge=1
    fi
    cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$(command -v gcc)" -DCMAKE_CXX_COMPILER="$(command -v g++)" \
        -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)" \
        -DCMAKE_AR="$(command -v gcc-ar)" -DCMAKE_RANLIB="$(command -v gcc-ranlib)" \
        -DCMAKE_C_FLAGS_RELEASE="$host" -DCMAKE_CXX_FLAGS_RELEASE="$host" \
        -DCMAKE_CUDA_FLAGS_RELEASE='-O3 -DNDEBUG -Xcompiler=-march=znver5,-mtune=znver5' \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CUDA_ARCHITECTURES=120-real \
        -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=OFF -DBASALT_MODELS=mistral5 \
        -DBASALT_NVTX=OFF -DBASALT_PYTHON_ENV=OFF -DBASALT_CUDA_RUNPATH=ON
    cmake --build "$build" --parallel 6 --target basalt basalt-bench basalt-device
    (
        cd "$build"
        g++ -std=c++20 -DBASALT_CUDA_CC=120 -DINCLUDE_NANO_MERGE_CASE="$merge" \
            -O3 -DNDEBUG -march=znver5 -mtune=znver5 -mprefer-vector-width=512 \
            -flto=1 -fno-math-errno -fno-reorder-blocks-and-partition -Wall -Wextra \
            -I"$OUT/test/$K" -I"$src/$K" -I"$src/include" \
            -isystem "$CUDA/targets/x86_64-linux/include" "$FIX/gate-pair.cpp" \
            -L"$CUDA/targets/x86_64-linux/lib/stubs" -L"$CUDA/targets/x86_64-linux/lib" \
            libmistral5_kernels.a libkernels.a libprefill_mxfp8.a "$CUDA/lib/libcudart_static.a" \
            libkernels_tile.a libcore.a "$CUDA/lib/libcudart_static.a" \
            "$(g++ -print-file-name=librt.a)" libmodel_file.a libplatform.a \
            -ldl -lcudadevrt -lcudart_static -lrt -lpthread -ldl -o "$OUT/gate-$arm"
    )
done
```

Use one available GPU for the whole sequence. Keep the power policy and machine load consistent. Record the toolchain, driver, clocks, temperatures and power limit with the four logs. The executable returns a failure code for a missing device, missing programmatic launches, a failed parity check or a CUDA error. An ordinary run without `--bench` checks arithmetic and ordering only.

```bash
"$OUT/gate-A" --bench > "$OUT/A1.log"
"$OUT/gate-B" --bench > "$OUT/B1.log"
"$OUT/gate-B" --bench > "$OUT/B2.log"
"$OUT/gate-A" --bench > "$OUT/A2.log"
for log in "$OUT"/{A1,B1,B2,A2}.log
do
    test "$(grep -c '0 of 128 direct and graph runs differ' "$log")" = 10
    test "$(grep -c '^bench gate norm + projection T' "$log")" = 10
    grep 'PDL calls recorded' "$log"
done
for log in "$OUT"/{B1,B2}.log
do
    grep 'moe_merge_combine split bits matched' "$log"
    test "$(grep -c '^bench moe_merge_combine T' "$log")" = 3
done
```

Read the ten `bench gate norm + projection` lines by width and the three `bench moe_merge_combine` lines in each candidate log. Take the mean of the two times for each method and width before computing the rates. The driver prints rates using unrounded times. The tables use the three-decimal times from the logs, so the final digits can differ. Compare T17 and T31 to their same-width plain references and T32 to the separate packed reference. The reference is local to each executable. This test does not compare logits across engine versions.

The two detached worktrees can be removed after the logs are saved.

```bash
git worktree remove "$OUT/A"
git worktree remove "$OUT/B"
```

[Standalone test source](gate-pair.cpp) · [Expanded comparison header patch](gate-tail.patch)
