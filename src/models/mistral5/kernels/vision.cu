// src/models/mistral5/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (basalt/models/mistral5/kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include "vision/attention.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

// The ordinary case is an integer exponent adjustment. Preserve signed zeros
// and round subnormals to nearest even, including ties and carry into normal
// values, independent of the device's FP32 flush-to-zero setting.
__global__ void stage_weights_kernel(uint16_t* w, uint64_t count, unsigned bias) {
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += (uint64_t) gridDim.x * blockDim.x) {
        const unsigned bits = w[i];
        const unsigned mag = bits & 0x7fffu, sign = bits & 0x8000u;
        unsigned value = 0;
        if (mag >= bias + 128) {
            value = (mag - bias) << 3;
        } else {
            const unsigned drop = 1 + (bias >> 7) - (mag >> 7);
            if (drop <= 11) {
                const unsigned sig = 0x400u | ((mag & 0x7fu) << 3);
                const unsigned tie = (sig >> drop) & 1u;
                value = (sig + (1u << (drop - 1)) - 1 + tie) >> drop;
            }
        }
        w[i] = (uint16_t) (sign | value);
    }
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, float* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch;
    for (int i = threadIdx.x; i < 3 * per; i += blockDim.x) {
        const int c = i / per, ky = (i % per) / patch, kx = i % patch;
        out[(size_t) r * 3 * per + i] = planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx];
    }
}

__global__ void rms_bf16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) blockIdx.x * n + i] = to_bf16(xr[i] * inv * w[i]);
}

// Even frequencies for y, odd for x. Round the double power before forming
// the float angle, exactly as for a single pair without a shared table.
__device__ __forceinline__ float2 rotation(int pos, int i, int hd, float theta) {
    const int m = i < hd / 4 ? 2 * i : 2 * (i - hd / 4) + 1;
    const float f = (float) pow((double) theta, -2.0 * m / hd);
    float sn, cs;
    sincosf((float) pos * f, &sn, &cs);
    return make_float2(sn, cs);
}

constexpr int kPairs = kVisionHeadDim / 2;
static_assert(kThreads % kPairs == 0);

__global__ void rope_table_kernel(float2* table, float theta) {
    const int pos = blockIdx.x, i = threadIdx.x;
    table[(size_t) pos * kPairs + i] = rotation(pos, i, kVisionHeadDim, theta);
}

// A thread handles the same pair in each of its heads. Both layouts use
// the picture's own width even when two pictures share a group table.
__device__ __forceinline__ float2 grid_rotation(const float2* table, int r, int gx) {
    const int i = threadIdx.x % kPairs;
    const int pos = i < kPairs / 2 ? r / gx : r % gx;
    return table[(size_t) pos * kPairs + i];
}

// grid (rows, 3): y 0 q, 1 k, 2 v
template<bool Reuse>
__global__ void qkv_rope_kernel(const float* qkv, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k,
                                uint16_t* v, const float2* table) {
    const int r = blockIdx.x, part = blockIdx.y, W = heads * hd;
    const float* src = qkv + (size_t) r * 3 * W + (size_t) part * W;
    uint16_t* dst = (part == 0 ? q : part == 1 ? k : v) + (size_t) r * W;
    if (part == 2) {
        for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = to_bf16(src[i]);
        return;
    }
    float2 angle{};
    if constexpr (Reuse) angle = grid_rotation(table, r, gx);
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        if constexpr (!Reuse) {
            const int i = j % (hd / 2);
            angle = rotation(i < hd / 4 ? r / gx : r % gx, i, hd, theta);
        }
        const float sn = angle.x, cs = angle.y;
        const float a = src[2 * j], b = src[2 * j + 1];
        dst[2 * j] = to_bf16(a * cs - b * sn);
        dst[2 * j + 1] = to_bf16(a * sn + b * cs);
    }
}

__global__ void softmax_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[(size_t) blockIdx.x * n + i] = to_bf16(__expf(row[i] - m) * inv);
}

__global__ void swiglu_kernel(const float* gu, int f, uint16_t* out) {
    const float* row = gu + (size_t) blockIdx.x * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        out[(size_t) blockIdx.x * f + i] = to_bf16(g / (1.f + __expf(-g)) * row[f + i]);
    }
}

__global__ void unfold2_kernel(const uint16_t* x, int gx, int w, uint16_t* out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[(size_t) mr * 4 * w + i] = x[((size_t) (2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__global__ void gelu_kernel(const float* x, int64_t count, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_bf16(0.5f * v * (1.f + t));
    }
}

// Head-major FP16 attention and scaled FP16 feed-forward activations.
__device__ __forceinline__ uint16_t to_f16(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ void rms_f16_stage(const float* x, const float* w, int n, float eps, uint16_t* out, int row) {
    __shared__ float red[32];
    const float* xr = x + (size_t) row * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) row * n + i] = to_f16(xr[i] * inv * w[i]);
}

__global__ void rms_f16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    rms_f16_stage(x, w, n, eps, out, blockIdx.x);
}

// A block transposes a patch to head-major order. Q and K share each pair's rotation across heads.
template<bool Reuse>
__global__ void qkv_rope_f16_kernel(const float2* qkv, int rows, int gx, int heads, float theta, __half2* q, __half2* k,
                                    __half2* v, const float2* table) {
    const int r = blockIdx.x, width = heads * kPairs;
    const float2* src = qkv + (size_t) r * 3 * width;
    const int i = threadIdx.x % kPairs;
    const float2 angle = Reuse ? grid_rotation(table, r, gx)
                               : rotation(i < kPairs / 2 ? r / gx : r % gx, i, kVisionHeadDim, theta);
    const float sn = angle.x, cs = angle.y;
    for (int j = threadIdx.x; j < width; j += kThreads) {
        const float2 a = src[j], b = src[width + j], c = src[2 * width + j];
        const size_t at = ((size_t) (j / kPairs) * rows + r) * kPairs + i;
        q[at] = __floats2half2_rn(a.x * cs - a.y * sn, a.x * sn + a.y * cs);
        k[at] = __floats2half2_rn(b.x * cs - b.y * sn, b.x * sn + b.y * cs);
        v[at] = __floats2half2_rn(c.x, c.y);
    }
}

namespace attn = basalt::vision::attention;

__global__ void __launch_bounds__(128) attention_kernel(const __half* q, const __half* k, const __half* v, __half* out,
                                                        int n, int begin, int end, float scale_log2) {
    constexpr int D = kVisionHeadDim;
    attn::run<D, D>(q, k, v, out, n, gridDim.y, blockIdx.y, begin + blockIdx.x * attn::BQ, end,
                    0, n, begin, scale_log2);
}

__device__ void swiglu_stage(const float* gu, int f, uint16_t* out, int r) {
    const float* row = gu + (size_t) r * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        out[(size_t) r * f + i] = to_f16(g / (1.f + __expf(-g)) * row[f + i] / kVisionSwiGluDivisor);
    }
}

__global__ void swiglu_f16_kernel(const float* gu, int f, uint16_t* out) {
    swiglu_stage(gu, f, out, blockIdx.x);
}

__device__ void gelu_stage(const float* x, int64_t count, uint16_t* out, int block) {
    for (int64_t i = (int64_t) block * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_f16(0.5f * v * (1.f + t));
    }
}

__global__ void gelu_f16_kernel(const float* x, int64_t count, uint16_t* out) {
    gelu_stage(x, count, out, blockIdx.x);
}

}  // namespace

void v_stage_weights(uint16_t* w, uint64_t count, int shift, void* stream) {
    if (!w || !count || shift < -112 || shift > 24)
        basalt::throw_invalid("mistral5 invalid vision matrix scale or span");
    const unsigned blocks = (unsigned) std::min<uint64_t>(1 + (count - 1) / kThreads, 4096);
    stage_weights_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(w, count, (unsigned) (112 - shift) << 7);
    check("v_stage_weights");
}

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_bf16");
}

void v_rope_table(float* table, int positions, float theta, void* stream) {
    if (!table || (uintptr_t) table % alignof(float2) || positions <= 0)
        basalt::throw_invalid("mistral5 invalid vision rotation table");
    rope_table_kernel<<<positions, kPairs, 0, (cudaStream_t) stream>>>((float2*) table, theta);
    check("v_rope_table");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream, const float* table) {
    if (table && (hd != kVisionHeadDim || (uintptr_t) table % alignof(float2)))
        basalt::throw_invalid("mistral5 invalid BF16 vision rotation table");
    const dim3 grid(rows, 3);
    if (table)
        qkv_rope_kernel<true><<<grid, kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, theta, q, k, v,
                                                                           (const float2*) table);
    else
        qkv_rope_kernel<false><<<grid, kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, theta, q, k, v, nullptr);
    check("v_qkv_rope");
}

void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream) {
    softmax_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(s, n, p);
    check("v_softmax_bf16");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, w, out);
    check("v_unfold2");
}

void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_bf16");
}

void v_rms_f16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_f16");
}

void v_qkv_rope_f16(const float* qkv, int rows, int gx, int heads, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                    void* stream, const float* table) {
    if ((uintptr_t) table % alignof(float2))
        basalt::throw_invalid("mistral5 invalid FP16 vision rotation table");
    const float2* x = (const float2*) qkv;
    auto* qs = (__half2*) q;
    auto* ks = (__half2*) k;
    auto* vs = (__half2*) v;
    if (table)
        qkv_rope_f16_kernel<true><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, rows, gx, heads, theta, qs, ks, vs,
                                                                               (const float2*) table);
    else
        qkv_rope_f16_kernel<false><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, rows, gx, heads, theta, qs, ks, vs,
                                                                                nullptr);
    check("v_qkv_rope_f16");
}

void v_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int n, int heads, int begin,
                 int end, void* stream) {
    const dim3 grid((end - begin + attn::BQ - 1) / attn::BQ, heads);
    const float scale = (1.f / std::sqrt((float) kVisionHeadDim)) * 1.4426950408889634f;
    attention_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>((const __half*) q, (const __half*) k, (const __half*) v,
                                                            (__half*) out, n, begin, end, scale);
    check("v_attention");
}

void v_swiglu_f16(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu_f16");
}

void v_gelu_f16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_f16_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_f16");
}

}  // namespace basalt::models::mistral5
