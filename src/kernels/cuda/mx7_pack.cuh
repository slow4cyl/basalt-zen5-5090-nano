// Included at the end of native_mmvq_mx.cu in basalt::kernels.
// All validation, packing and ownership transfer happens at load time.
#pragma once
namespace mx7 {
namespace {

struct Census {
    unsigned min_inv[kLayers], max[kLayers], peak[kLayers];
    unsigned cursor[kGroups], error;
};
static_assert(sizeof(Census) <= kMx7PackScratch - kMx7Stride);
static_assert(kSide == 64 && kBlocks == 96);

__device__ __forceinline__ int offset(int tile, int g) {
    return ((tile / kBlocks) * 16 + g) * kRow + 132 * ((tile % kBlocks) / 4);
}

__device__ __forceinline__ u32 word(const u8* raw, int t, int j) {
    return *reinterpret_cast<const u32*>(raw + 4 * t + 16 * (j & 1) + kRow * 8 * (j / 2));
}

// Inspect all matrices before any overlapping destination can be written.
// A row pair with more than four exceptions needs one 64-bit literal mask.
__global__ void survey(const u8* raw, Census* census) {
    __shared__ unsigned min_inv, hi, literals;
    const int id = threadIdx.x, layer = blockIdx.y;
    if (!id) min_inv = hi = literals = 0;
    __syncthreads();
    unsigned low = 255, high = 0, count = 0;
    for (int i = id; i < kBlocks * 8; i += blockDim.x) {
        const int tile = blockIdx.x * kBlocks + i / 8;
        const auto* p = raw + size_t(layer) * kRaw + offset(tile, i & 7);
        const unsigned sa = p[tile & 3], sb = p[8 * kRow + (tile & 3)];
        low = min(low, min(sa, sb));
        high = max(high, max(sa, sb));
        const auto* x = p + 4 + 32 * (tile & 3);
        int n = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) n += __popc((~word(x, t, j)) & kBit);
        }
        count += n > 4;
    }
    atomicMax(&min_inv, 255 - low);
    atomicMax(&hi, high);
    if (count) atomicAdd(&literals, count);
    __syncthreads();
    if (!id) {
        atomicMax(census->min_inv + layer, min_inv);
        atomicMax(census->max + layer, hi);
        atomicMax(census->peak + layer, literals);
    }
}

__global__ void encode(const u8* __restrict__ raw, u8* __restrict__ out, int scale, Census* c) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= kTiles * 8) return;
    const int tile = id >> 3, g = id & 7;
    const auto* p = raw + offset(tile, g);
    const u32 sa = p[tile & 3], sb = p[8 * kRow + (tile & 3)];
    if (sa - scale > 7 || sb - scale > 7) {
        atomicOr(&c->error, 1u);
        return;
    }
    const auto* codes = p + 4 + 32 * (tile & 3);
    auto* v = reinterpret_cast<u32*>(out + 480 * tile);
    u64 mask = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int lane = g * 4 + t;
        u32 x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = word(codes, t, j);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (!(x[j] & (64u << (8 * i)))) mask |= 1ull << (16 * t + 4 * i + j);
        }
        v[lane] = (x[0] & ~kBit) | ((x[3] >> 1) & kBit);
        v[32 + lane] = (x[1] & ~kBit) | ((x[3] << 1) & kBit);
        v[64 + lane] = (x[2] & ~kBit) | ((x[3] << 2) & kBit);
        u32 low = x[3] & 0x0f0f0f0fu;
        low = (low | (low >> 4)) & 0x00ff00ffu;
        reinterpret_cast<u16*>(v + 96)[lane] = u16(low | (low >> 8));
    }
    const int count = __popcll(mask);
    u32 h = ((sa - scale) << 24) | ((sb - scale) << 27);
    if (count <= 4) {
        h |= u32(count & 1) << 30;
        for (int j = 0; j < count; ++j) {
            h |= u32(__ffsll(mask) - 1) << (6 * j);
            mask &= mask - 1;
        }
    } else {
        const int group = tile / kBlocks;
        const auto k = atomicAdd(c->cursor + group, 1u);
        if (k >= kSide) {
            atomicOr(&c->error, 2u);
            return;
        }
        reinterpret_cast<u64*>(out + kMain)[group * kSide + k] = mask;
        h |= 0x80000000u | k;
    }
    v[112 + g] = h;
}

// Restore each byte to the original location, including all scale fields.
// The same mapping can audit packed weights against the input before the copy.
template <bool Check>
__global__ void unpack(const u8* __restrict__ src, int scale, u8* raw, unsigned* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kTiles * 32) return;
    const int tile = i / 32, t = i & 3, g = (i >> 2) & 7;
    const auto f = read(src, scale, tile, i & 31);
    auto* p = raw + offset(tile, g);
    auto* q = p + 4 + 32 * (tile & 3);
    constexpr int rb = 8 * kRow;
    if constexpr (Check) {
        if (p[tile & 3] != f.sa || p[rb + (tile & 3)] != f.sb ||
            word(q, t, 0) != f.w.x || word(q, t, 1) != f.w.y ||
            word(q, t, 2) != f.w.z || word(q, t, 3) != f.w.w)
            atomicOr(errors, 4u);
    } else {
        if (t == 0) {
            p[tile & 3] = u8(f.sa);
            p[rb + (tile & 3)] = u8(f.sb);
        }
        *reinterpret_cast<u32*>(q + 4 * t) = f.w.x;
        *reinterpret_cast<u32*>(q + 4 * t + 16) = f.w.y;
        *reinterpret_cast<u32*>(q + 4 * t + rb) = f.w.z;
        *reinterpret_cast<u32*>(q + 4 * t + rb + 16) = f.w.w;
    }
}

inline bool overlap(const void* a, size_t n, const void* b, size_t m) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(a), second = reinterpret_cast<uintptr_t>(b);
    return first <= second ? second - first < n : first - second < m;
}

}  // namespace
}  // namespace mx7

bool native_mx7_pack_gdp(uint8_t* base, int layers, int* scales, void* scratch, size_t bytes,
                         bool& packed, void* stream) {
    using namespace mx7;
    packed = false;
    if (layers != kLayers || !base || !scales || !scratch || bytes < kMx7PackScratch ||
        ((uintptr_t(base) | uintptr_t(scratch)) & 255u) ||
        overlap(base, size_t(kRaw) * kLayers, scratch, kMx7PackScratch))
        return true;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* tmp = static_cast<u8*>(scratch);
    auto* c = reinterpret_cast<Census*>(tmp + kMx7Stride);
    Census stats{};
    if (cudaMemsetAsync(c, 0, sizeof(*c), s) != cudaSuccess) return false;
    survey<<<dim3(kGroups, kLayers), 256, 0, s>>>(base, c);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(&stats, c, sizeof(stats), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess)
        return false;
    for (int l = 0; l < kLayers; ++l) {
        const int low = 255 - int(stats.min_inv[l]), high = int(stats.max[l]);
        if (low <= 0 || high >= 255 || low > high || high - low > 7 || stats.peak[l] > kSide) return true;
    }

    if (cudaMemsetAsync(tmp + kMain, 0, kMx7Stride - kMain, s) != cudaSuccess) return false;

    // The compact destination may overlap its own source. A temporary matrix
    // makes each operation disjoint. Ascending copies cannot reach a later input.
    // All failures after the first copy are fatal, including a failed comparison.
    for (int l = 0; l < kLayers; ++l) {
        auto* raw = base + size_t(l) * kRaw;
        auto* dst = base + size_t(l) * kMx7Stride;
        const int scale = 255 - int(stats.min_inv[l]);
        if (cudaMemsetAsync(c->cursor, 0, sizeof(c->cursor), s) != cudaSuccess) return false;
        encode<<<kTiles * 8 / 256, 256, 0, s>>>(raw, tmp, scale, c);
        if (cudaGetLastError() != cudaSuccess) return false;
        unpack<true><<<kTiles * 32 / 256, 256, 0, s>>>(tmp, scale, raw, &c->error);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(dst, tmp, kMx7Stride, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            return false;
        scales[l] = scale;
    }
    unsigned error = 0;
    if (cudaMemcpyAsync(&error, &c->error, sizeof(error), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess || error)
        return false;
    packed = true;
    return true;
}

bool native_mx7_expand(const uint8_t* packed, int scale, uint8_t* raw, void* stream) {
    using namespace mx7;
    if (!packed || !raw || scale < 1 || scale > 254 || ((uintptr_t(packed) | uintptr_t(raw)) & 3u) ||
        overlap(packed, kMx7Stride, raw, kRaw)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    unpack<false><<<kTiles * 32 / 256, 256, 0, s>>>(packed, scale, raw, nullptr);
    return cudaGetLastError() == cudaSuccess;
}
