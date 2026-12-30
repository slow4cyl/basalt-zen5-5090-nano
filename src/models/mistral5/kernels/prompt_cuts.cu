// Exact breakpoints of the capped activation in the native mixed-format prompt product.
#include "models/mistral5/prompt_mixed.hpp"
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {
__device__ __forceinline__ unsigned encode(unsigned x, float cap, int which) {
    const float v = fmaxf(cap * tanhf(__uint_as_float(x) / cap), 0.f);
    const float y = v * v;
    if (which == 128) {
        const unsigned ratio = __float_as_uint(y * (1.f / 448.f));
        return ((ratio >> 23) & 255u) + unsigned((ratio & 0x7fffffu) != 0);
    }
    const float inverse = __uint_as_float((254u - which) << 23);
    return unsigned(__nv_cvt_float_to_fp8(y * inverse, __NV_SATFINITE, __NV_E4M3));
}

__global__ void cuts_kernel(PromptCuts* p, float cap) {
    // Positive finite encodings are ordered as unsigned integers. The upper sentinel is infinity.
    unsigned lo = 0, hi = 0x7f800000u;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (encode(mid, cap, blockIdx.x) < threadIdx.x) lo = mid + 1;
        else hi = mid;
    }
    if (blockIdx.x == 128) p->scale[threadIdx.x] = lo;
    else p->value[blockIdx.x][threadIdx.x] = lo;
}
}  // namespace

void prompt_cuts(PromptCuts* mapped, float cap, void* stream) {
    cuts_kernel<<<129, 128, 0, (cudaStream_t) stream>>>(mapped, cap);
}

namespace {
// The host takes the first one-row groups in expert order, then the
// first two-row groups. For each size its stopping rule is monotone.
__device__ inline bool take_group(int remaining, int groups, int rows, int workers) {
    const int waves = 1 + (rows - 1) / workers;
    return waves <= 8 && rows <= PromptReplay::rows && remaining - groups >= 2 + 23 * waves;
}

__global__ void replay_plan(const __grid_constant__ PromptReplay choice, const int32_t* bounds, const int32_t* tokens,
                            int32_t* plan, PromptReplayScratch* p) {
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    const int from = bounds[e], n = bounds[e + 1] - from;
    const bool late = (choice.late[w] >> lane) & 1u;
    const unsigned a = __ballot_sync(0xffffffffu, late && n == 1);
    const unsigned b = __ballot_sync(0xffffffffu, late && n == 2);
    __shared__ int one[16], two[16];
    if (!lane) {
        one[w] = __popc(a);
        two[w] = __popc(b);
    }
    const int remaining = __syncthreads_count(late && n > 0);
    const unsigned lower = (1u << lane) - 1;
    int pre1 = __popc(a & lower), pre2 = __popc(b & lower);
    for (int j = 0; j < w; ++j) {
        pre1 += one[j];
        pre2 += two[j];
    }
    const bool first = late && n == 1 && take_group(remaining, pre1 + 1, pre1 + 1, choice.workers);
    const int n1 = __syncthreads_count(first);
    const bool second = late && n == 2 &&
        take_group(remaining, n1 + pre2 + 1, n1 + 2 * (pre2 + 1), choice.workers);
    const int n2 = __syncthreads_count(second);
    const bool apply = n1 + n2 >= 8;
    const int i = apply ? min(n1, pre1) : 0, j = apply ? min(n2, pre2) : 0;
    const int row = i + 2 * j;
    plan[e] = row;
    plan[513 + e] = i + j;
    if (!e) {
        plan[512] = apply ? n1 + 2 * n2 : 0;
        plan[513 + 512] = apply ? n1 + n2 : 0;
    }
    p->rejected[e] = 0;
    if (apply && (first || second)) {
        for (int k = 0; k < n; ++k) {
            p->original[row + k] = from + k;
            p->token[row + k] = tokens[from + k];
            p->expert[row + k] = e;
        }
    }
}

__device__ inline unsigned locate(const uint32_t* cuts, unsigned value) {
    unsigned idx = 0;
#pragma unroll
    for (unsigned step = 64; step; step >>= 1)
        if (cuts[idx + step] <= value) idx += step;
    return idx;
}

// Use the host's generated thresholds exactly, even for values at a
// rounding boundary. Record the input blocks on which it checks weights.
__global__ void replay_pack(const PromptCuts* cuts, const int32_t* plan, PromptReplayScratch* p,
                            const uint8_t* act, int rows) {
    const int r = blockIdx.x;
    if (r >= plan[512]) return;
    const int c = blockIdx.y * 256 + threadIdx.x, b = c >> 5;
    const unsigned raw = __float_as_uint(p->up[r][c]);
    const unsigned positive = (raw >> 31) ? 0 : raw;
    unsigned hi = positive;
#pragma unroll
    for (int step = 16; step; step >>= 1)
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, step));
    const unsigned scale = locate(cuts->scale, hi);
    const unsigned code = locate(cuts->value[scale], positive);
    const bool any = __any_sync(0xffffffffu, code != 0);
    bool bad = (raw & 0x7fffffffu) >= 0x7f800000u || code == 127 || (any && !scale);
    p->code[r][c] = uint8_t(code);
    if (!(c & 31)) {
        p->scale[r][b] = uint8_t(scale);
        p->active[r][24 + b] = uint8_t(any ? scale : 0);
    }
    if (c < 768) {
        const int t = p->token[r];
        const uint8_t x = act[t * 768 + c] & 127;
        const bool used = __any_sync(0xffffffffu, x != 0);
        const uint8_t s = act[rows * 768 + t * 24 + b];
        if (!(c & 31)) p->active[r][b] = used ? s : 0;
        bad |= x == 127 || (used && (!s || s == 255));
    }
    if (__syncthreads_or(bad) && !threadIdx.x) atomicExch(p->rejected + p->expert[r], 1);
}

// Both 4096 x 768 products contain 98304 exponent bytes. A zero
// activation block skips its weights. Otherwise the sum of encoded
// powers minus 264 must lie in [-126,90], the host fma32 envelope.
__global__ void replay_valid(const int32_t* plan, PromptReplayScratch* p,
                             const unsigned long long* up, const unsigned long long* down, bool sectors) {
    const int r = blockIdx.x;
    if (r >= plan[512]) return;
    const int e = p->expert[r];
    const bool second = blockIdx.y >= 12;
    const auto* w = reinterpret_cast<const uint8_t*>(second ? down[e] : up[e]);
    const uint8_t* scales = p->active[r] + (second ? 24 : 0);
    const int start = (blockIdx.y % 12) * 8192 + threadIdx.x;
    bool bad = false;
#pragma unroll 4
    for (int i = start; i < start + 8192; i += 256) {
        const bool packed = second && sectors;
        // Each 69632-byte parity stripe starts with the powers for
        // 64 inputs of one parity over the corresponding 64 output rows.
        const int b = packed ? (((i >> 6) & 63) * 2 + ((i >> 12) & 1)) : second ? i % 128 : i % 24;
        const int off = packed ? (i >> 12) * 69632 + (i & 4095) : i * 17;
        const int s = scales[b], power = w[off];
        bad |= s && (!power || power == 255 || unsigned(s + power - 138) > 216u);
    }
    if (__syncthreads_or(bad) && !threadIdx.x) atomicExch(p->rejected + e, 1);
}

__global__ void replay_store(const int32_t* plan, const PromptReplayScratch* p, uint8_t* hidden, int rows) {
    const int r = blockIdx.x;
    if (r >= plan[512] || p->rejected[p->expert[r]]) return;
    const int row = p->original[r];
    for (int col = threadIdx.x; col < 4096; col += 256)
        hidden[row * 4096 + col] = p->code[r][col];
    if (threadIdx.x < 128)
        hidden[rows * 10 * 4096 + row * 128 + threadIdx.x] = p->scale[r][threadIdx.x];
}
}  // namespace

void prompt_replay_plan(const PromptReplay& choice, const int32_t* bounds, const int32_t* tokens,
                        int32_t* plan, PromptReplayScratch* scratch, void* stream) {
    replay_plan<<<1, 512, 0, (cudaStream_t) stream>>>(choice, bounds, tokens, plan, scratch);
}

void prompt_replay_apply(const PromptReplay& choice, const int32_t* plan, PromptReplayScratch* scratch,
                         const unsigned long long* up, const unsigned long long* down, bool sectors,
                         const void* act, int rows, void* hidden, void* stream) {
    constexpr int n = PromptReplay::rows;
    replay_pack<<<dim3(n, 16), 256, 0, (cudaStream_t) stream>>>(
        choice.cuts, plan, scratch, static_cast<const uint8_t*>(act), rows);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    replay_valid<<<dim3(n, 24), 256, 0, (cudaStream_t) stream>>>(plan, scratch, up, down, sectors);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    replay_store<<<n, 256, 0, (cudaStream_t) stream>>>(plan, scratch, static_cast<uint8_t*>(hidden), rows);
}

}  // namespace basalt::models::mistral5
