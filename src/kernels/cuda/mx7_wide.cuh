// Included inside basalt::kernels. A full 32-column product uses the same
// activation layout as the original raw path, including the scale pairs.
// For a partial group only the final valid row can be repeated as padding.
#pragma once
namespace {
using Mx7Columns = Set32<mx7::kIn>;
static_assert(sizeof(Mx7Columns) == 36u * mx7::kIn && alignof(Mx7Columns) == 128);

__global__ void __launch_bounds__(128)
mx7_pack_columns(const uint32_t* __restrict__ x, Mx7Columns* __restrict__ dst, int rows) {
    pdl_launch_dependents();
    pdl_wait();
    const int u = blockIdx.x, ct = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    constexpr unsigned pitch = mx7::kBlocks * 9;
    const int last = rows - 1;
    const auto* p = x + 9 * u;
    const int col = min(ct * 8 + g, last);
    const unsigned a = p[col * pitch + 1 + t], b = p[col * pitch + 5 + t];
    dst->values[u][ct][lane] = make_uint2(a, b);
    if (g == 0) {
        const int j = ct * 8 + 2 * t;
        const float lo = __half2float(__ushort_as_half(p[min(j, last) * pitch] & 65535u));
        const float hi = __half2float(__ushort_as_half(p[min(j + 1, last) * pitch] & 65535u));
        dst->scales[u][ct][t] = make_float2(lo, hi);
    }
}

// The two chains per warp combined at stride 16 must match the reduction
// in the native 32-column product and in the smaller width kernels.
__global__ void __launch_bounds__(512, 1)
mx7_columns(const uint8_t* __restrict__ w, const Mx7Columns* __restrict__ x, float* __restrict__ y,
            int scale, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int warps = 16;
    __shared__ float partial[4 * warps * 128];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 16;
    float sums[4][2][4] = {};
    constexpr float zero[4] = {};
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 3
    for (int k = 0; k < mx7::kBlocks; k += 32) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int u = k + s * warps + wp;
            const auto f = mx7::read(w, scale, (row0 >> 4) * mx7::kBlocks + u, lane);
            const float d0 = __uint_as_float(f.sa << 23), d1 = __uint_as_float(f.sb << 23);
            uint32_t a[2][4];
            mx7::fragments(f.w, a[0], a[1]);
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const float2 d = __ldg(&x->scales[u][ct][t]);
                const uint2 r = __ldg(&x->values[u][ct][lane]);
                uint4 b;
                mxmma::s8x4_half2(r.x, b.x, b.y);
                mxmma::s8x4_half2(r.y, b.z, b.w);
                float z[4];
                mxmma::mma_f16_k16(z, a[0], b.x, b.y, zero);
                mxmma::mma_f16_k16(z, a[1], b.z, b.w, z);
                sums[ct][s][0] = __fmaf_rn(__fmul_rn(d.x, d0), z[0], sums[ct][s][0]);
                sums[ct][s][1] = __fmaf_rn(__fmul_rn(d.y, d0), z[1], sums[ct][s][1]);
                sums[ct][s][2] = __fmaf_rn(__fmul_rn(d.x, d1), z[2], sums[ct][s][2]);
                sums[ct][s][3] = __fmaf_rn(__fmul_rn(d.y, d1), z[3], sums[ct][s][3]);
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = (2 * t + (j & 1)) * 16 + (j >> 1) * 8 + g;
            const float h = __fadd_rn(sums[ct][0][j], sums[ct][1][j]);
            partial[(ct * warps + wp) * 128 + (i ^ ((i >> 2) & 24))] = h;
        }
    }
    __syncthreads();
    const int i = tid & 127;
    const auto* p = partial + (tid >> 7) * warps * 128 + (i ^ ((i >> 2) & 24));
    float z[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        z[j] = __fadd_rn(p[j * 128], p[(j + 8) * 128]);
    const float a = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
    const float b = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
    const int column = tid >> 4;
    if (column < rows) y[column * mx7::kOut + row0 + (tid & 15)] = __fadd_rn(a, b);
#else
    __trap();
#endif
}
}  // namespace
