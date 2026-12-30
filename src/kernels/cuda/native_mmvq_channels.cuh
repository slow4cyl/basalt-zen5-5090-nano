// src/kernels/cuda/native_mmvq_channels.cuh - 32-output MXFP8 down projection for short windows.
// Restored from Basalt Nano24 (local source tree 25a3a4fe20), inside native_mmvq_mx.cu.
#pragma once

// One tile stores 32 outputs. For every group of 32 inputs, eight planes of
// 128 bytes cover the codes. A 32-byte sector within a plane is all 32 outputs
// for one input. Each lane's word holds rows g, g+8, g+16 and g+24.
// The tile ends with 32 scale bytes per group in the same row order.
__global__ void channel_layout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                            int n_in, unsigned* invalid) {
    const int nb = n_in / 32;
    const int row = 32 * blockIdx.x;
    const int u = 8 * blockIdx.y + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane % 8, t = lane / 8;
    const int stride = (n_in / 128) * kMxBlock;
    const uint8_t* first = src + (row + g) * stride + (u >> 2) * kMxBlock;
    uint8_t* tile = dst + row * stride;
    if (t == 0) {
        unsigned scale = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            scale |= unsigned(first[8 * r * stride + (u & 3)]) << (8 * r);
        reinterpret_cast<unsigned*>(tile + 1024 * nb)[8 * u + g] = scale;
    }
    unsigned* plane = reinterpret_cast<unsigned*>(tile + 1024 * u) + lane;
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = 4 + 32 * (u & 3) + 4 * t + 16 * j;
        unsigned value[4] = {};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const unsigned w = *reinterpret_cast<const unsigned*>(first + k + 8 * r * stride);
            // A masked zero times a NaN would change a result. In this case
            // the caller leaves the entire matrix in the ordinary layout.
            bad |= __vcmpeq4(w & 0x7f7f7f7fu, 0x7f7f7f7fu);
#pragma unroll
            for (int b = 0; b < 4; ++b)
                value[b] |= ((w >> (8 * b)) & 255u) << (8 * r);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) plane[128 * j + 32 * b] = value[b];
    }
    if (bad) atomicOr(invalid, 1u);
}

// The general window kernel consumes one 16-output half at a time from
// the tile, using the same two K16 fragments and original reduction order.
__device__ __forceinline__ void channel_fragments(const uint8_t* tile, int half_offset, int u, int nb, int g, int t,
                                               uint32_t (&a)[4], uint32_t (&b)[4], float& d0, float& d1) {
    const uint32_t s = __ldg(reinterpret_cast<const uint32_t*>(tile + 1024 * nb) + u * 8 + g) >> half_offset;
    d0 = mxmma::ue8m0_f32(s & 255);
    d1 = mxmma::ue8m0_f32((s >> 8) & 255);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + 1024 * u) + t * 8 + g;
    const unsigned sel = half_offset ? 0x7362 : 0x5140;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t* q = p + j * 64;
        const unsigned lo = __byte_perm(__ldg(q), __ldg(q + 32), sel);
        const unsigned hi = __byte_perm(__ldg(q + 128), __ldg(q + 160), sel);
        a[2 * j] = mxmma::e4m3x2_half2(lo);
        a[2 * j + 1] = mxmma::e4m3x2_half2(lo >> 16);
        b[2 * j] = mxmma::e4m3x2_half2(hi);
        b[2 * j + 1] = mxmma::e4m3x2_half2(hi >> 16);
    }
}

__device__ __forceinline__ unsigned conditional_word(const unsigned* p, unsigned bits) {
    unsigned value = 0;
    asm("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }"
        : "+r"(value)
        : "r"(bits), "l"(p));
    return value;
}
__device__ __forceinline__ unsigned all_columns(unsigned x) {
    x |= __shfl_xor_sync(0xffffffffu, x, 4);
    return x | __shfl_xor_sync(0xffffffffu, x, 8);
}
// Each of the 32 warps owns one accumulation chain. Its two 16-row halves
// share one set of activation fragments and one mask for each of 32 inputs.
// Four lanes per input group hold the up to four live columns. Broadcast
// through each quad of groups so every output skips the same zero products.
template <int K>
__global__ void __launch_bounds__(1024)
    channel_down(const uint32_t* __restrict__ w, const uint32_t* __restrict__ x, float* __restrict__ y, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 32 independent partials. The last 4 floats in each plane keep reads conflict free.
    __shared__ __align__(16) float z[32 * 132];
    pdl_launch_dependents();
    pdl_wait();
    constexpr int nb = K / 32;
    const int r = blockIdx.x, tid = threadIdx.x, wp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int c = (g % 4 < n) ? g % 4 : 0;
    const auto xg = x + 9 * nb * c;
    const auto x0 = x + 9 * nb * (2 * t < n ? 2 * t : 0);
    const auto x1 = x + 9 * nb * (2 * t + 1 < n ? 2 * t + 1 : 0);
    const auto tile = w + r * nb * 264;
    const auto plane = tile + 8 * t + g;
    const auto sc = tile + 256 * nb + g;
    constexpr float zero[4] = {};
    float acc[2][4] = {};
#pragma unroll 2
    for (int u = wp; u < nb; u += 32) {
        const unsigned lo = __ldg(xg + u * 9 + 1 + t), hi = __ldg(xg + u * 9 + 5 + t);
        unsigned m = all_columns(lo), v = all_columns(hi);
        const unsigned* p = plane + 256 * u;
        const unsigned s = __ldg(sc + 8 * u);
        const auto dx0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0 + u * 9))));
        const auto dx1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1 + u * 9))));
        const unsigned a = conditional_word(p, m & 255u);
        const unsigned b = conditional_word(p + 32, m & 0xff00u);
        const unsigned d = conditional_word(p + 64, m & 0xff0000u);
        const unsigned e = conditional_word(p + 96, m >> 24);
        const unsigned f = conditional_word(p + 128, v & 255u);
        const unsigned h = conditional_word(p + 160, v & 0xff00u);
        const unsigned i = conditional_word(p + 192, v & 0xff0000u);
        const unsigned j = conditional_word(p + 224, v >> 24);
        unsigned b00, b01, b10, b11;
        mxmma::s8x4_half2(lo, b00, b01);
        mxmma::s8x4_half2(hi, b10, b11);
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const auto dw0 = mxmma::ue8m0_f32((s >> (16 * l)) & 255);
            const auto dw1 = mxmma::ue8m0_f32((s >> (16 * l + 8)) & 255);
            const unsigned pick = l ? 0x7362 : 0x5140;
            const unsigned ab = __byte_perm(a, b, pick), de = __byte_perm(d, e, pick);
            const unsigned fh = __byte_perm(f, h, pick), ij = __byte_perm(i, j, pick);
            unsigned a0[4] = {mxmma::e4m3x2_half2(ab), mxmma::e4m3x2_half2(ab >> 16), mxmma::e4m3x2_half2(de),
                              mxmma::e4m3x2_half2(de >> 16)};
            unsigned a1[4] = {mxmma::e4m3x2_half2(fh), mxmma::e4m3x2_half2(fh >> 16), mxmma::e4m3x2_half2(ij),
                              mxmma::e4m3x2_half2(ij >> 16)};
            float dot[4];
            mxmma::mma_f16_k16(dot, a0, b00, b01, zero);
            mxmma::mma_f16_k16(dot, a1, b10, b11, dot);
            acc[l][0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc[l][0]);
            acc[l][1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc[l][1]);
            acc[l][2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc[l][2]);
            acc[l][3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc[l][3]);
        }
    }
    // Only columns 0..3 can be live. Interleave g and t for the vector
    // stores. The two low bits in each stored quartet select g+8*r.
    if (t < 2) {
        auto* ptr = reinterpret_cast<float4*>(z + 132 * wp + 64 * t + 4 * (g ^ (t * 4)));
        ptr[0] = make_float4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
        ptr[8] = make_float4(acc[0][1], acc[0][3], acc[1][1], acc[1][3]);
    }
    __syncthreads();
    // Eight lanes per output. First add the chain pair (0,2) and the
    // pair (1,3), then combine them and reduce logical warps 4,2,1.
    const int idx = tid / 8, col = idx / 32;
    if (col < n) {
        const auto src = z + 132 * (tid % 8) + idx;
        float left = __fadd_rn(src[0], src[16 * 132]);
        float right = __fadd_rn(src[8 * 132], src[24 * 132]);
        float sum = __fadd_rn(left, right);
#pragma unroll
        for (int i = 4; i >= 1; i /= 2) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, i));
        if (tid % 8 == 0)
            y[col * 3072 + r * 32 + (idx % 4) * 8 + (((idx / 4) % 8) ^ ((col / 2) * 4))] = sum;
    }
#else
    __trap();
#endif
}
