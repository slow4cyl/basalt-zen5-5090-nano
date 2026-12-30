// A tile holds 16 consecutive output rows by 32 weights. Each warp reads one
// tile. Every four lanes handle two rows separated by eight. A lane sees four
// words of four E4M3 values each, in the order expected by the two k16 MMAs.
// Bit 6 is usually set. The other seven bits take 14 bytes per lane. A 32-bit
// header for each row pair holds two scale offsets and the missing bits.
#pragma once
#include "basalt/kernels/mx7.hpp"
#include <cuda_runtime.h>

namespace basalt::kernels::mx7 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
constexpr int kIn = 3072, kOut = 18432, kLayers = 32, kBlocks = kIn / 32, kGroups = kOut / 16;
constexpr int kTiles = kGroups * kBlocks, kRow = 132 * (kIn / 128), kRaw = kOut * kRow;
constexpr int kMain = 480 * kTiles, kSide = 64;
constexpr u32 kBit = 0x40404040u;
static_assert(kMain + kGroups * kSide * sizeof(u64) == kMx7Stride && kMx7Stride < kRaw);
static_assert(kRaw == 58392576 && kMx7Stride % 256 == 0);

struct Pair {
    uint4 w;
    u32 sa, sb;
};

__device__ __forceinline__ u32 spread(u32 a) {
    a = (a | (a << 8)) & 0x00ff00ffu;
    return (a | (a << 4)) & 0x0f0f0f0fu;
}

__device__ __forceinline__ u32 flag(u32 v, u32 shift) {
    // PTX defines a zero result even when the unsigned shift distance exceeds 31.
    u32 result;
    asm("shl.b32 %0,%1,%2;" : "=r"(result) : "r"(v), "r"(shift));
    return result;
}

__device__ __forceinline__ void fragments(uint4 w, uint32_t* a, uint32_t* b) {
    a[0] = mxmma::e4m3x2_half2(w.x);
    a[2] = mxmma::e4m3x2_half2(w.x >> 16);
    a[1] = mxmma::e4m3x2_half2(w.z);
    a[3] = mxmma::e4m3x2_half2(w.z >> 16);
    b[0] = mxmma::e4m3x2_half2(w.y);
    b[2] = mxmma::e4m3x2_half2(w.y >> 16);
    b[1] = mxmma::e4m3x2_half2(w.w);
    b[3] = mxmma::e4m3x2_half2(w.w >> 16);
}

__device__ __forceinline__ Pair read(const u8* __restrict__ src, int scale, int tile, int lane) {
    const int t = lane & 3, g = lane >> 2;
    const auto* ptr = reinterpret_cast<const u32*>(src + 480 * tile);
    uint4 w;
    w.x = __ldg(ptr + lane);
    w.y = __ldg(ptr + 32 + lane);
    w.z = __ldg(ptr + 64 + lane);
    const u32 lo = __ldg(reinterpret_cast<const u16*>(ptr + 96) + lane);
    const u32 h = __ldg(ptr + 112 + g);
    // XOR the listed exceptions. Unused slots encode cancelling pairs at zero.
    // Odd cardinalities turn off the last slot using bit 30.
    const u32 d0 = flag(1, (h & 63) - t * 16);
    const u32 d1 = flag(1, ((h >> 6) & 63) - t * 16);
    const u32 d2 = flag(1, ((h >> 12) & 63) - t * 16);
    const u32 d3 = flag(1 - ((h >> 30) & 1), ((h >> 18) & 63) - t * 16);
    u32 bits = (d0 ^ d1 ^ d2 ^ d3) & 65535u;
    if (__builtin_expect((h >> 31) != 0, 0)) {
        const auto* p = reinterpret_cast<const u16*>(src + kMain);
        bits = __ldg(p + ((tile / kBlocks) * kSide + (h & (kSide - 1))) * 4 + t);
    }
    const u32 e = spread(bits);
    w.w = spread(lo) | ((w.x & kBit) << 1) | ((w.y & kBit) >> 1) | ((w.z & kBit) >> 2);
    w.x = (w.x & ~kBit) | (~(e << 6) & kBit);
    w.y = (w.y & ~kBit) | (~(e << 5) & kBit);
    w.z = (w.z & ~kBit) | (~(e << 4) & kBit);
    w.w = (w.w & ~kBit) | (~(e << 3) & kBit);
    return {w, scale + ((h >> 24) & 7), scale + ((h >> 27) & 7)};
}

}  // namespace basalt::kernels::mx7
