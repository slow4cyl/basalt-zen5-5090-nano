// Row norms: a weighted RMSNorm over one fp32 row per block, the same norm fused behind the hyper-connection collapse
// (hc_pre), so the collapsed row never makes a round trip through memory before it is normalised, and an affine
// LayerNorm a block a row (beside the host-exact one, a thread a row in double).
#include "basalt/kernels/row_norm.hpp"

#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>


namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxVec = 8;    // float4 per thread: n <= 4 * kMaxVec * kThreads

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Stage: normalise the row held in v (this thread's float4 columns threadIdx.x + c*kThreads) and write it. The sum
// of squares runs warp then block in a fixed order.
__device__ __forceinline__ void rms_scale_store(float4 (&v)[kMaxVec], int n, const float* __restrict__ w, float eps,
                                                float* __restrict__ out, float* red) {
    const int n4 = n >> 2;
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        if (threadIdx.x + c * kThreads < n4) {
            ss = fmaf(v[c].x, v[c].x, ss);
            ss = fmaf(v[c].y, v[c].y, ss);
            ss = fmaf(v[c].z, v[c].z, ss);
            ss = fmaf(v[c].w, v[c].w, ss);
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += red[i];
    const float scale = rsqrtf(t / (float) n + eps);
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) {
            // the weight row has no 16-byte alignment guarantee
            const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            reinterpret_cast<float4*>(out)[i] =
                make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
        }
    }
}

template <bool Pdl>
__global__ void __launch_bounds__(kThreads)
rms_norm_rows_kernel(const float* x, const float* __restrict__ w, int n, float eps,
                     float* __restrict__ out) {
    if constexpr (Pdl) {
        pdl_wait();
        pdl_launch_dependents();
    }
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) v[c] = xr[i];
    }
    rms_scale_store(v, n, w, eps, out + (size_t) blockIdx.x * n, red);
}

// Add the residuals in their original order and use the same reduction as a materialised row.
__global__ void __launch_bounds__(kThreads)
add_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z,
                    const float* __restrict__ w, int n, float eps, float* __restrict__ sum, float* __restrict__ out) {
    __shared__ float red[kThreads / 32];
    const size_t row = (size_t) blockIdx.x * n;
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i >= n / 4) break;
        const float4 a = reinterpret_cast<const float4*>(x + row)[i], b = reinterpret_cast<const float4*>(y + row)[i];
        float4 t = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        if (z) {
            const float4 r = reinterpret_cast<const float4*>(z + row)[i];
            t = make_float4(t.x + r.x, t.y + r.y, t.z + r.z, t.w + r.w);
        }
        v[c] = t;
        if (sum) reinterpret_cast<float4*>(sum + row)[i] = t;
    }
    rms_scale_store(v, n, w, eps, out + row, red);
}

// Two concurrent blocks share the input. Keep the existing arithmetic in rms_scale_store.
__global__ void __launch_bounds__(kThreads)
rms_norm_pair_kernel(const float* x, const float* wa, const float* wb, int n, float eps, float* a, float* b) {
    __shared__ float red[kThreads / 32];
    float4 v[kMaxVec];
#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int k = threadIdx.x + i * kThreads;
        if (k < n / 4) v[i] = reinterpret_cast<const float4*>(x)[k];
    }
    rms_scale_store(v, n, blockIdx.x ? wb : wa, eps, blockIdx.x ? b : a, red);
}

template <bool Third>
__global__ void __launch_bounds__(kThreads)
rms_norm_sum_kernel(const float4* a, const float4* b, const float4* c, const float* w, int n, float eps,
                    float4* residual, float* out) {
    pdl_wait();
    __shared__ float red[kThreads / 32];
    float4 v[kMaxVec];
#pragma unroll
    for (int i = 0; i < kMaxVec; ++i) {
        const int k = threadIdx.x + i * kThreads;
        if (k < n / 4) {
            const float4 u = a[k], t = b[k];
            float4 sum = make_float4(u.x + t.x, u.y + t.y, u.z + t.z, u.w + t.w);
            if constexpr (Third) {
                const float4 r = c[k];
                sum = make_float4(sum.x + r.x, sum.y + r.y, sum.z + r.z, sum.w + r.w);
            } else {
                residual[k] = sum;
            }
            v[i] = sum;
        }
    }
    rms_scale_store(v, n, w, eps, out, red);
}

// Stage: collapse the four hyper-connection streams of one token with pre[0..3] (the arithmetic of hc_pre), store
// the collapsed row when requested, and normalise it.
template<bool SaveCur, bool Pdl>
__global__ void __launch_bounds__(kThreads)
hc_pre_rms_norm_kernel(const float* x, const float* pre, int pre_stride,
                       const float* __restrict__ w, int n, float eps, float* __restrict__ cur,
                       float* __restrict__ out) {
    if constexpr (Pdl) {
        pdl_wait();
        pdl_launch_dependents();
    }
    __shared__ float red[kThreads / 32];
    const int t = blockIdx.x, n4 = n >> 2;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) {
            float4 acc = xv[i];
            acc.x *= p[0]; acc.y *= p[0]; acc.z *= p[0]; acc.w *= p[0];
#pragma unroll
            for (int s = 1; s < kHcMult; ++s) {
                const float4 q = xv[(size_t) s * n4 + i];
                acc.x = fmaf(q.x, p[s], acc.x); acc.y = fmaf(q.y, p[s], acc.y);
                acc.z = fmaf(q.z, p[s], acc.z); acc.w = fmaf(q.w, p[s], acc.w);
            }
            v[c] = acc;
            if constexpr (SaveCur) reinterpret_cast<float4*>(cur + (size_t) t * n)[i] = acc;
        }
    }
    rms_scale_store(v, n, w, eps, out + (size_t) t * n, red);
}

// One thread a row, in double and in index order: the arithmetic of the host loop this replaced, term for term.
__global__ void layernorm_affine_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, int n_tokens, int n, float eps,
                                            float* __restrict__ out) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n_tokens) return;
    const float* r = x + (size_t) t * n;
    float* d = out + (size_t) t * n;
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += r[i];
    mean /= n;
    double var = 0;
    for (int i = 0; i < n; ++i) {
        const double dv = (double) r[i] - mean;
        var += dv * dv;
    }
    var /= n;
    const double inv = 1.0 / sqrt(var + (double) eps);
    for (int i = 0; i < n; ++i) d[i] = (float) (((double) r[i] - mean) * inv * (double) w[i] + (double) b[i]);
}

// The block's sum of a value from every thread (each gets it): warp sums, then the warps' in order.
__device__ __forceinline__ float block_total(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += red[i];
    __syncthreads();   // red is free for the next sum
    return t;
}

__global__ void __launch_bounds__(kThreads)
layernorm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int n,
                      float eps, float* __restrict__ out) {
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kMaxVec];
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) {
            v[c] = xr[i];
            s += (v[c].x + v[c].y) + (v[c].z + v[c].w);
        }
    }
    const float mean = block_total(s, red) / (float) n;
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        if (threadIdx.x + c * kThreads < n4) {
            v[c].x -= mean, v[c].y -= mean, v[c].z -= mean, v[c].w -= mean;
            q = fmaf(v[c].x, v[c].x, q);
            q = fmaf(v[c].y, v[c].y, q);
            q = fmaf(v[c].z, v[c].z, q);
            q = fmaf(v[c].w, v[c].w, q);
        }
    }
    const float inv = rsqrtf(block_total(q, red) / (float) n + eps);
    float4* o = reinterpret_cast<float4*>(out + (size_t) blockIdx.x * n);
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4)
            o[i] = make_float4(fmaf(v[c].x * inv, w[4 * i], b[4 * i]), fmaf(v[c].y * inv, w[4 * i + 1], b[4 * i + 1]),
                               fmaf(v[c].z * inv, w[4 * i + 2], b[4 * i + 2]), fmaf(v[c].w * inv, w[4 * i + 3], b[4 * i + 3]));
    }
}

// Eight lanes own a consecutive Q8_1 block. Keep native_quantize_q8_1's
// XOR sum order (16,8,4 across lanes followed by 2,1 within each float4).
__device__ __forceinline__ void norm_put4(float4 y, Q81Fm* out, int i) {
    float maximum = fm_max(fm_max(fm_abs(y.x), fm_abs(y.y)), fm_max(fm_abs(y.z), fm_abs(y.w)));
    float4 s = y;
#pragma unroll
    for (int delta = 4; delta != 0; delta >>= 1) {
        maximum = fm_max(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
        s.x = fm_add(s.x, __shfl_xor_sync(0xffffffffu, s.x, delta));
        s.y = fm_add(s.y, __shfl_xor_sync(0xffffffffu, s.y, delta));
        s.z = fm_add(s.z, __shfl_xor_sync(0xffffffffu, s.z, delta));
        s.w = fm_add(s.w, __shfl_xor_sync(0xffffffffu, s.w, delta));
    }
    const float sum = fm_add(fm_add(s.x, s.z), fm_add(s.y, s.w));
    const float d = q8_1_finite(fm_div(maximum, 127.f));
    Q81Fm& dst = out[i >> 3];
    const char4 codes = make_char4(q8_1_code_fm(y.x, d, maximum), q8_1_code_fm(y.y, d, maximum),
                                  q8_1_code_fm(y.z, d, maximum), q8_1_code_fm(y.w, d, maximum));
    *reinterpret_cast<char4*>(dst.qs + 4 * (i & 7)) = codes;
    if ((i & 7) == 0) dst.ds = q8_1_ds(d, sum);
}

// Same 256-thread float4 row partition, two block totals and affine
// operations as layernorm_rows_kernel. Only the final store changes.
__global__ void __launch_bounds__(kThreads)
layernorm_q8_3072_kernel(const float4* __restrict__ x, const float4* __restrict__ w, const float4* __restrict__ b,
                         int n, float eps, Q81Fm* __restrict__ out) {
    static_assert(3 * 4 * kThreads == 3072 && sizeof(Q81Fm) == 36);
    __shared__ float red[kThreads / 32];
    const int t = threadIdx.x;
    float4 wv[3], bv[3], v[3];
    pdl_launch_dependents();
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        wv[c] = w[t + c * kThreads];
        bv[c] = b[t + c * kThreads];
    }
    pdl_wait();
    const float4* xr = x + (size_t) blockIdx.x * (3072 / 4);
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        v[c] = xr[t + c * kThreads];
        s += (v[c].x + v[c].y) + (v[c].z + v[c].w);
    }
    const float mean = block_total(s, red) / (float) n;
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        v[c].x -= mean, v[c].y -= mean, v[c].z -= mean, v[c].w -= mean;
        q = fmaf(v[c].x, v[c].x, q);
        q = fmaf(v[c].y, v[c].y, q);
        q = fmaf(v[c].z, v[c].z, q);
        q = fmaf(v[c].w, v[c].w, q);
    }
    const float inv = rsqrtf(block_total(q, red) / (float) n + eps);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float4 a = wv[c], b0 = bv[c];
        const float4 y = make_float4(fmaf(v[c].x * inv, a.x, b0.x), fmaf(v[c].y * inv, a.y, b0.y),
                                     fmaf(v[c].z * inv, a.z, b0.z), fmaf(v[c].w * inv, a.w, b0.w));
        norm_put4(y, out + (size_t) blockIdx.x * (3072 / 32), t + c * kThreads);
    }
}

void check_geometry(int n) {
    if (n % 4 || n > 4 * kMaxVec * kThreads) basalt::throw_invalid("row norm: unsupported width");
}

}  // namespace

void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    check_geometry(n);
    if (pdl_state().on)
        launch_pdl(rms_norm_rows_kernel<true>, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, w, n, eps,
                   out);
    else
        rms_norm_rows_kernel<false><<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void add_rms_norm(const float* x, const float* y, const float* z, const float* w, int n_tokens, int n, float eps,
                  float* sum, float* out, void* stream) {
    check_geometry(n);
    add_rms_norm_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, y, z, w, n, eps, sum, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void rms_norm_pair(const float* x, const float* wa, const float* wb, int n, float eps, float* a, float* b, void* stream) {
    check_geometry(n);
    rms_norm_pair_kernel<<<2, kThreads, 0, (cudaStream_t) stream>>>(x, wa, wb, n, eps, a, b);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void rms_norm_sum(const float* a, const float* b, const float* c, const float* w, int n, float eps, float* residual,
                  float* out, void* stream) {
    check_geometry(n);
    if (!c && !residual) basalt::throw_invalid("row norm: missing residual output");
    launch_pdl(c ? rms_norm_sum_kernel<true> : rms_norm_sum_kernel<false>, dim3(1), dim3(kThreads), 0,
               (cudaStream_t) stream, (const float4*) a, (const float4*) b, (const float4*) c, w, n, eps,
               (float4*) residual, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream) {
    check_geometry(n);
    if (pdl_state().on) {
        const auto kernel = cur ? hc_pre_rms_norm_kernel<true, true> : hc_pre_rms_norm_kernel<false, true>;
        launch_pdl(kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x, pre, pre_stride, w, n, eps, cur,
                   out);
    } else {
        const auto kernel = cur ? hc_pre_rms_norm_kernel<true, false> : hc_pre_rms_norm_kernel<false, false>;
        kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, w, n, eps, cur, out);
    }
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                    void* stream) {
    check_geometry(n);
    if (n_tokens <= 0) return;
    layernorm_rows_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, b, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_q8_3072(const float* x, const float* w, const float* b, int n_tokens, float eps, void* out, void* stream) {
    if (n_tokens <= 0) return;
    launch_pdl(layernorm_q8_3072_kernel, dim3(n_tokens), dim3(kThreads), 0, (cudaStream_t) stream,
               (const float4*) x, (const float4*) w, (const float4*) b, 3072, eps, (Q81Fm*) out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream) {
    if (n <= 0 || n > 4096) basalt::throw_invalid("layernorm: unsupported width");
    const int threads = 128, blocks = (n_tokens + threads - 1) / threads;
    layernorm_affine_rows_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(x, w, b, n_tokens, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
