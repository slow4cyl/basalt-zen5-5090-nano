// Private activation between the fused gateless up projection and its resident sector down.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::sector_detail {

struct U8 {
    float scale;
    int words[8];
};
static_assert(sizeof(U8) == 36);

// One full warp owns a nonnegative block. Keep a half-rounded scale for tiny
// blocks so the product with the smallest permitted weight scale stays normal.
__device__ __forceinline__ void store(float x, U8* dst, int lane) {
    float peak = x;
#pragma unroll
    for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, i));
    const bool tiny = peak < 255.f * 0x1p-23f;
    const int limit = tiny ? 127 : 255;
    float d = __fdiv_rn(peak, float(limit));
    if (tiny) d = __half2float(__float2half_rn(d));
    const float inv = d > 0.f ? __fdiv_rn(float(limit), peak) : 0.f;
    const int q = __float2int_rn(__fmul_rn(x, inv));
    reinterpret_cast<uint8_t*>(dst->words)[lane] = static_cast<uint8_t>(min(q, limit));
    if (!lane) dst->scale = d;
}

// The table contains signed, doubled E2M1 codes. Do not sign-extend an activation.
__device__ __forceinline__ int dot(int weights, int codes, int sum) {
    int result;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(result) : "r"(weights), "r"(unsigned(codes)), "r"(sum));
    return result;
}

}  // namespace basalt::kernels::sector_detail
