# MXFP4 sector arithmetic on the CPU

This test covers one 768 × 4096 down projection. It needs an x86-64 CPU with AVX-512 VNNI and F16C. The commands target Zen 5 and use GCC. Run them on a compatible host. No GPU, model file, server, root privileges or external test library is required.

## Compare two source trees

Use a new directory for the outputs. Set `R10` and `R11` to the roots of the two source trees. Compile the **same** `sectors.cpp` twice. The first build uses the original headers and the second uses the candidate headers. A compiler toolchain or flags change makes this a different comparison.

```bash
fixture="$R11/tools/nano-5090/sectors.cpp"
flags=(-std=c++20 -O3 -march=znver5 -mtune=znver5 -mprefer-vector-width=512
       -mavx512vnni -mno-avx512vbmi -fno-fast-math -ffp-contract=off -fno-math-errno)
g++ "${flags[@]}" -I"$R10/src/kernels/cpu/sectors" -I"$R10/include" "$fixture" -o sectors-a
g++ "${flags[@]}" -I"$R11/src/kernels/cpu/sectors" -I"$R11/include" "$fixture" -o sectors-b
./sectors-a --dump reference.f32
./sectors-b --compare reference.f32
sha256sum "$fixture" "$R10/src/kernels/cpu/sectors/down.hpp" "$R11/src/kernels/cpu/sectors/down.hpp" reference.f32
```

Stop on any failure. Running without arguments checks the arithmetic alone. `--dump` requires a new file. `--compare` rejects short input, extra bytes, nonfinite values and bit differences, including signed zero. An equivalent audit writes both dumps separately and compares their entire contents with `cmp`. Each file contains 73 cases of 1,024 partial values followed by 768 outputs in little-endian FP32, totaling 523,264 bytes. Byte equality gives zero maximum absolute and relative differences between builds. Record the SHA-256 of the original output with the exact revisions and compiler.

## Arithmetic checks

The fixture generates canonical MXFP4 weight blocks and Q8_0 activations with a fixed pseudorandom seed. The packed weight plane has 64-byte alignment. The Q8 input and output addresses vary. The fast path accepts E8M0 exponents 48 through 170, nonnegative activation codes through 127 and nonnegative half scales through 4. The test includes the smallest positive half subnormal and zero scales with nonzero activation bytes. The regular CPU test suite covers rejection and fallback.

Each of the two block parities and eight quartet groups sees all 65 possible list lengths. Extra cases cover 0, 1, 2, 3, 63 and 64 entries in every group, a zero-scale row and a last-position singleton. The checks cover both tile halves, 12 tiles and all the active-word half combinations.

- A scalar FP32 reference computes four-element integer dot products in the original block order, accumulates by FMA and folds the two parities and then the groups at distances 4, 2 and 1. It reads canonical weights directly. All 74,752 partial values and 179,945 output writes must match exactly. The latter count includes overlapping row intervals. The 1,095 intervals include empty, one-row, aligned, unaligned and cross-tile writes. Outside each interval every canary must survive.
- A separate FP64 reference dequantizes each of the 4,096 weights and activations and accumulates in column order. It uses neither the packed layout nor the scalar FP32 scale table. The test reports errors over 56,064 full outputs and over the checked partial values. Extreme synthetic scales can produce very large absolute errors even with small fractional error.
- The operation handles one token per call. Eight inputs also occupy each position in lists of one to eight independent plans. Across 288 positions the test checks that neighboring plans and cuts do not change the output. This is a kernel-level check. It does not exercise the live worker scheduler.

For a double result `y`, define `e = |float_result − y|` and `S = sum(|weight × activation|)`. The JSON fields `max_abs` and `max_rel` report the largest `e` and the largest `e / |y|` for nonzero references. `zero_refs` and `max_zero` describe exact zeros separately. `max_scaled` is the largest `e / S` for positive `S`. Fields beginning with `product_` cover the partials.

To handle cancellation, every comparison also requires `e ≤ 4.1 × 10⁻⁶ × S`. Zero magnitude requires exact zero. In the generated domain the quartet integer dot and the power-of-two-adjusted half scale are exact. Each contribution passes through at most 64 single-precision FMAs and four additions. With round-to-nearest, the bound `γ(n,u) = n u / (1 − n u)` gives `γ(68,2⁻²⁴) + γ(4096,2⁻⁵³) < 4.1 × 10⁻⁶`. No fast-math reassociation is allowed. The FP64 check supplements the mandatory bit comparison.

## Optional timing

After parity passes, keep host load, clock policy and CPU affinity fixed. Record the actual CPU and compiler versions, power policy, revisions, command, output and four readings in run order.

```bash
./sectors-a --bench > a1.jsonl
./sectors-b --bench > b1.jsonl
./sectors-b --bench > b2.jsonl
./sectors-a --bench > a2.jsonl
```

Each line times a full call to `sectors::apply` on one prepared matrix and one plan. There are four warm calls and 64 timed calls. Arrangement, plan preparation, reference computation, final validation and checksum are outside the interval. The operation repeatedly accesses the same data on one thread. The executable never pins itself. Uniform cases have `n` active quartets per list. For `n = -1` the lists have different lengths. `terms` is their total. `active` counts nonzero Q8 activation elements after scaling. All timing cases have nonzero scales. Require matching geometry and checksum across all arms.

The useful rate counts one multiply and one add per nonzero input element per output. Thus `useful_tflops = 2 × active × 768 / (us × 10⁶)`. The unit is a dense arithmetic equivalent. The implementation also does integer dot products, exponent decoding and reductions. Average the two times in each arm before computing a rate. Report time saved as `100 × (1 − mean_B / mean_A)`. These warm CPU measurements cannot establish end-to-end token throughput.
