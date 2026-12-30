#pragma once

#include "mxfp4_sector_u8.cuh"

#include <type_traits>

namespace basalt::kernels {
namespace {
// Each half warp reads either or both 32-byte halves for 16 pairs of outputs.
// Skip loads of inactive groups, keeping the original lane and reduction
// order. The zero input still contributes a zero integer product.
__device__ __forceinline__ int sector_load(const unsigned short* p, int active) {
    int q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u16 %0, [%2]; }" : "+r"(q) : "r"(active), "l"(p));
    return q;
}

__device__ __forceinline__ float sector_scale(uint8_t e) {
    // The resident path has already checked the [48,170] E8M0 range.
    return __uint_as_float((static_cast<unsigned>(e) - 1u) << 23);
}
template<bool U8> using SectorBlock = std::conditional_t<U8, sector_detail::U8, block_q8_1>;

template <int N, bool Paired, bool U8>
__device__ __forceinline__ void sector_dot(const unsigned char* __restrict__ tile, const SectorBlock<U8>* __restrict__ hq,
                                           const int* __restrict__ dst, float* __restrict__ out,
                                           float* __restrict__ partial) {
    const int t = threadIdx.x, j = t >> 4, r = t & 15;
    const int start = j >> 1, iq = 2 * (j & 1);
    const auto* base = tile + (start & 1) * 69632 + (start >> 1) * 64 + r + 32 * (blockIdx.x & 1);
    // The two adjacent halfwords feed the same eight-row tensor lane.
    const auto* blocks = tile + (start & 1) * 69632 + 4096 + (start >> 1) * 1024 + iq * 64 + 32 * (blockIdx.x & 1);
    const auto* head = reinterpret_cast<const unsigned short*>(blocks) + 2 * (r & 7) + (r >> 3);
    float s[N][2] = {};
#pragma unroll 4
    for (int i = 0; i < 8; i++) {
        const int b = i * 16 + start;
        const float w0 = sector_scale(base[512 * i]), w1 = sector_scale(base[512 * i + 16]);
        int v[N][2] = {};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            int l = (g & 1) + (g & 2) * 2;
            int a[N], any = 0;
#pragma unroll
            for (int n = 0; n < N; n++) {
                if constexpr (U8) a[n] = hq[n * 128 + b].words[iq + l];
                else a[n] = reinterpret_cast<const int*>(hq[n * 128 + b].qs)[iq + l];
                any |= a[n];
            }
            const auto* wp = head + 4096 * i + 32 * l;
            int2 q;
            if constexpr (Paired) {
                q = mx4_join(sector_load(wp, any & 65535), sector_load(wp + 256, unsigned(any) >> 16));
            } else {
                unsigned word =
                    unsigned(sector_load(wp, any & 65535)) | (unsigned(sector_load(wp + 256, unsigned(any) >> 16)) << 16);
                q = get_int_from_table_16(word, kvalues_mxfp4);
            }
#pragma unroll
            for (int n = 0; n < N; n++) {
                if constexpr (U8) {
                    v[n][0] = sector_detail::dot(q.x, a[n], v[n][0]);
                    v[n][1] = sector_detail::dot(q.y, a[n], v[n][1]);
                } else {
                    v[n][0] = ggml_cuda_dp4a(q.x, a[n], v[n][0]);
                    v[n][1] = ggml_cuda_dp4a(q.y, a[n], v[n][1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < N; n++) {
            float d;
            if constexpr (U8) d = hq[n * 128 + b].scale;
            else d = __low2float(hq[n * 128 + b].ds);
            s[n][0] += (d * w0) * v[n][0];
            s[n][1] += (d * w1) * v[n][1];
        }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
        partial[n * 1024 + (r << 5) + (j ^ (r << 1))] = s[n][0];
        partial[n * 1024 + 512 + (r << 5) + (j ^ (r << 1))] = s[n][1];
    }
    __syncthreads();
    const int warp = t >> 5, lane = t & 31;
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float v = warp_sum(partial[n * 1024 + a * 512 + (warp << 5) + (lane ^ (warp << 1))]);
            if (!lane) out[dst[n] * 768 + blockIdx.x * 32 + warp + 16 * a] = v;
        }
    }
}
// Two neighboring halfwords from the same 32-byte sector serve outputs
// r and r+8 (and the high nibbles r+16 and r+24). Both use the same mask.
__device__ __forceinline__ unsigned sector_word_load(const unsigned* p, unsigned active) {
    unsigned q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u32 %0, [%2]; }"
        : "+r"(q) : "r"(active), "l"(p));
    return q;
}

// Each octet handles 32 outputs. Warp halves own the same 16 partials
// apart, so their first XOR-16 addition can precede the shared transpose.
template <int N>
__device__ __forceinline__ void sector_word_dot(const uint8_t* __restrict__ tile,
                                               const sector_detail::U8* __restrict__ hq,
                                               const int* __restrict__ dst, float* __restrict__ out,
                                               float* __restrict__ partial) {
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, r = lane & 7;
    const int start = warp + ((lane & 16) >> 1), iq = (lane & 8) >> 2;
    const int half = 32 * (blockIdx.x & 1);
    const auto* base = tile + (start & 1) * 69632 + (start >> 1) * 64 + half + r;
    const auto* blocks = tile + (start & 1) * 69632 + 4096 + (start >> 1) * 1024 + iq * 64 + half;
    const auto* head = reinterpret_cast<const unsigned*>(blocks) + r;
    float s[N][4] = {};
#pragma unroll 2
    for (int i = 0; i < 8; i++) {
        const int b = i * 16 + start;
        float w[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) w[a] = sector_scale(base[512 * i + 8 * a]);
        int v[N][4] = {};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int l = (g & 1) + (g & 2) * 2;
            int a[N], any = 0;
#pragma unroll
            for (int n = 0; n < N; n++) {
                a[n] = hq[n * 128 + b].words[iq + l];
                any |= a[n];
            }
            const auto* wp = head + 2048 * i + 16 * l;
            const unsigned lo = sector_word_load(wp, any & 65535);
            const unsigned hi = sector_word_load(wp + 128, unsigned(any) >> 16);
            const int2 q0 = mx4_join(lo, hi);
            const int2 q1 = mx4_join(lo >> 16, hi >> 16);
#pragma unroll
            for (int n = 0; n < N; n++) {
                v[n][0] = sector_detail::dot(q0.x, a[n], v[n][0]);
                v[n][1] = sector_detail::dot(q1.x, a[n], v[n][1]);
                v[n][2] = sector_detail::dot(q0.y, a[n], v[n][2]);
                v[n][3] = sector_detail::dot(q1.y, a[n], v[n][3]);
            }
        }
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float d = hq[n * 128 + b].scale;
#pragma unroll
            for (int a = 0; a < 4; ++a) s[n][a] += (d * w[a]) * v[n][a];
        }
    }
    // Lane 0..15 keeps r and r+8. Its partner keeps r+16 and r+24.
    // Preserve the original low + high operand order for both additions.
    const int j = warp * 2 + (iq >> 1);
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const float lo = s[n][a], hi = s[n][a + 2];
            const float other = __shfl_xor_sync(0xffffffffu, lane & 16 ? lo : hi, 16);
            partial[n * 512 + j * 32 + (lane ^ warp ^ (8 * a))] = lane & 16 ? other + hi : lo + other;
        }
    }
    __syncthreads();
    const int k = lane & 15;
    const int swizzle = (k >> 1) | ((k & 1) << 3);
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const int row = warp + 8 * a + (lane & 16);
            float v = partial[n * 512 + k * 32 + (row ^ swizzle)];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (!k) out[dst[n] * 768 + blockIdx.x * 32 + row] = v;
        }
    }
}

__global__ void __launch_bounds__(256, 3)
sector_word_down(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ start,
                 const int* __restrict__ ng, const int* __restrict__ ent, const block_q8_1* __restrict__ hq,
                 NativeExpertLayout L, float* __restrict__ out) {
    __shared__ float partial[3 * 512];
    __shared__ alignas(16) uint8_t staged[3 * 4608];
    const auto* xs = reinterpret_cast<const sector_detail::U8*>(staged);
    pdl_wait();
    for (int g = blockIdx.y; g < *ng; g += gridDim.y) {
        const auto* tile = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (blockIdx.x >> 1) * 139264;
        const int end = start[g + 1];
        for (int e = start[g]; e < end; e += 3) {
            if (e != start[g] || g != (int) blockIdx.y) __syncthreads();
            for (int r = threadIdx.x; r < min(end - e, 3) * 288; r += 256)
                mxfp4_cp_async_ca_16(staged + r * 16, reinterpret_cast<const uint8_t*>(hq) + size_t(e) * 4608 + r * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if (end - e == 1) sector_word_dot<1>(tile, xs, ent + e, out, partial);
            else if (end - e == 2) sector_word_dot<2>(tile, xs, ent + e, out, partial);
            else sector_word_dot<3>(tile, xs, ent + e, out, partial);
        }
    }
}

template <bool Paired, bool U8>
__global__ void __launch_bounds__(512, 2)
    sector_down(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ start, const int* __restrict__ ng,
                const int* __restrict__ ent, const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                float* __restrict__ out) {
    __shared__ float partial[3 * 1024];
    // All 32 outputs share each quantized input strip.
    __shared__ alignas(16) uint8_t staged[3 * 4608];
    const auto* xs = reinterpret_cast<const SectorBlock<U8>*>(staged);
    pdl_wait();
    for (int g = blockIdx.y; g < *ng; g += gridDim.y) {
        const auto* tile = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (blockIdx.x >> 1) * 139264;
        int end = start[g + 1];
        for (int e = start[g]; e < end; e += 3) {
            if (e != start[g] || g != (int)blockIdx.y) __syncthreads();
            for (int r = threadIdx.x; r < min(end - e, 3) * 288; r += 512)
                mxfp4_cp_async_ca_16(staged + r * 16, reinterpret_cast<const uint8_t*>(hq) + size_t(e) * 4608 + r * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if (end - e == 1)
                sector_dot<1, Paired, U8>(tile, xs, ent + e, out, partial);
            else if (end - e == 2)
                sector_dot<2, Paired, U8>(tile, xs, ent + e, out, partial);
            else
                sector_dot<3, Paired, U8>(tile, xs, ent + e, out, partial);
        }
    }
}
} // namespace
} // namespace basalt::kernels
