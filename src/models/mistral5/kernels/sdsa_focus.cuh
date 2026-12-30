// Exact one-million-key selection for narrow, single-session windows.
// Included inside sdsa.cu after sdsa_row_cut.cuh.
#pragma once
#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC == 120
namespace focus {
static_assert(kTopChunkKeys == 8192 && kTopThreads == kCutBins && kTopMaxChunks == 64);
constexpr int take_keys = 2048;
// At three rows, 43 chunks per row fit in the first 170 blocks. Narrower
// windows retain two 8K loads. Only the captured width controls the tile.
constexpr int chunks = kTopMaxChunks;
constexpr int row_chunks(int rows) { return rows == 3 ? 43 : chunks; }
constexpr int fans = 8;
constexpr int max_rows = 3;
static_assert(kTopMergeFan == 8 && max_rows * chunks <= 2 * 170);
template<int Loads> struct Tile {
    static_assert(Loads == 2 || Loads == 3);
    static constexpr int span = Loads * kTopChunkKeys;
    static constexpr int parts = Loads * 2;
    static constexpr int lists = ((1 << 20) + span - 1) / span;
    static_assert(span <= 65535 && lists <= fans * kTopMergeFan);
    static_assert(lists == row_chunks(Loads) && lists * Loads <= 170);
};
struct Focus {
    uint32_t lo;
    int shift;
};

// One maximum per stratum. A majority tie among maxima gets 512 bins
// ordered by position. Otherwise resolve the high-score band. Values
// outside it are retained in monotone extreme bins. Every key participates
// in count and filter independently of these 4096 sample values.
__global__ void __launch_bounds__(1024) focus_kernel(const float* __restrict__ x, int64_t ld,
                                                      const int32_t* __restrict__ pos, Focus* maps) {
    bk::pdl_wait();
    const int r = blockIdx.x, t = threadIdx.x, n = pos[r] + 1;
    if (n <= take_keys) return;
    const float* s = x + (size_t) r * ld;
    // Jitter the sampled vector within its 1/1024 interval. n/4 may
    // be below 1024. Even then __umulhi rounds into [0, floor(n/4)).
    const uint32_t h = (t * 0x7feb352du + 0x6816ac41u) ^ (r * 0x41c64e6du);
    const uint32_t f = ((uint32_t) t << 22) | (h & 0x3fffffu);
    const int i = (int) __umulhi(f, (uint32_t) n >> 2) * 4;
    const float4 v = *reinterpret_cast<const float4*>(s + i);
    uint32_t value = max(max(order_key(v.x), order_key(v.y)), max(order_key(v.z), order_key(v.w)));
    value = __reduce_max_sync(0xffffffffu, value);
    __shared__ uint32_t maxima[32];
    if (!(t & 31)) maxima[t >> 5] = value;
    __syncthreads();
    if (t < 32) {
        const uint32_t m = maxima[t];
        const unsigned peers = __match_any_sync(0xffffffffu, m);
        const unsigned ties = __ballot_sync(0xffffffffu, __popc(peers) > 16);
        const uint32_t lo = __reduce_min_sync(0xffffffffu, m);
        const uint32_t hi = __reduce_max_sync(0xffffffffu, m);
        const uint32_t pivot = __shfl_sync(0xffffffffu, m, max(0,__ffs(ties)-1));
        if (!t) {
            if (ties) maps[r] = Focus{pivot, -1};
            else maps[r] = Focus{lo, max(0, 32 - __clz(hi-lo) - 9)};
        }
    }
}

// Both outer bands retain a coarse monotone magnitude histogram even
// when the guide is badly misleading. Three mantissa bits per octave,
// magnitudes 2^-10 through 2^6 and open ends. NaN remains below -inf.
__device__ __forceinline__ uint32_t focus_outer(uint32_t key) {
    const int x=(int)(key >> 20);
    if (key & 0x80000000u) return (uint32_t)min(255,max(128,x-2856));
    return (uint32_t)min(127,max(0,x-984));
}
__device__ __forceinline__ uint32_t outer_floor(uint32_t bin) {
    if (bin==0) return 0;
    if (bin==128) return 0x80000000u;
    return (bin+(bin<128 ? 984u : 2856u)) << 20;
}

__device__ __forceinline__ uint32_t focus_position(uint32_t i) {
    return 767u - (i >> 11);
}
__device__ __forceinline__ uint32_t focus_bin(uint32_t key, uint32_t i, Focus map) {
    const uint32_t outer=focus_outer(key);
    if (key < map.lo) return outer;
    if (map.shift < 0) return key==map.lo ? focus_position(i) : 768u+outer;
    const uint32_t d=(key-map.lo) >> map.shift;
    return d<512u ? 256u+d : 768u+outer;
}

template<int Loads>
__device__ __forceinline__ void focus_load(const float* s, int n, uint32_t (&rk)[Tile<Loads>::parts][4],
                                           uint8_t (&valid)[Tile<Loads>::parts]) {
    load_reg8k(s, min(n,kTopChunkKeys), rk[0], valid[0], rk[1], valid[1]);
    const int prev = min(n,kTopChunkKeys);
    if constexpr (Loads == 2) {
        load_reg8k(s + prev, n - prev, rk[2], valid[2], rk[3], valid[3]);
    } else {
        load_reg8k(s + prev, min(n - prev, kTopChunkKeys), rk[2], valid[2], rk[3], valid[3]);
        const int again = min(n, 2 * kTopChunkKeys);
        load_reg8k(s + again, n - again, rk[4], valid[4], rk[5], valid[5]);
    }
}

template<int Loads>
__global__ void __launch_bounds__(kTopThreads) focus_count_kernel(
    const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int chunks,
    const Focus* __restrict__ maps, uint16_t* __restrict__ hist) {
    bk::pdl_wait();
    constexpr int span_keys = Tile<Loads>::span;
    const int c = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, first = c * span_keys;
    const int total = pos[r]+1;
    if (total <= take_keys || first >= total) return;
    const int n = min(span_keys,total-first);
    const Focus map = maps[r];
    constexpr int parts = Tile<Loads>::parts;
    uint32_t rk[parts][4];
    uint8_t vm[parts];
    focus_load<Loads>(scores + (size_t)r * ld + first,n,rk,vm);
    __shared__ uint32_t bins[kCutBins];
    bins[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int h=0; h<parts; ++h)
#pragma unroll
        for (int j=0; j<4; ++j) {
            const uint32_t i=first + 4*(h*kTopThreads + tid) + j;
            const bool live=(vm[h] >> j) & 1u;
            const uint32_t b=focus_bin(rk[h][j],i,map);
            if (map.shift<0) hist_add_warp(bins,live,b,tid & 31);
            else if (live) atomicAdd(&bins[b],1u);
        }
    __syncthreads();
    hist[((size_t)r * chunks + c) * kCutBins + tid] = (uint16_t)bins[tid];
}

__device__ __forceinline__ uint64_t slot_value(uint32_t key, uint32_t first, uint32_t i) {
    return ((uint64_t)key << 32) | (first+i);
}

template<int Loads>
__device__ __forceinline__ int focus_filter_stage(TopRadixShared& sm, const float* __restrict__ s, int n,
                                                uint32_t first_pos, const uint16_t* __restrict__ hists,
                                                int used, Focus map, uint64_t* __restrict__ cand) {
    const int tid = threadIdx.x;
    constexpr int parts = Tile<Loads>::parts;
    uint32_t rk[parts][4];
    uint8_t vm[parts];
    focus_load<Loads>(s,n,rk,vm);
    uint32_t sum = 0;
#pragma unroll 4
    for (int c = 0; c < used; ++c) sum += hists[(size_t)c*kCutBins + tid];
    sm.hist[tid] = sum;
    __syncthreads();
    find_thr_bin_1024(sm,take_keys);
    const uint32_t cut = sm.thr_bin;
    uint32_t keep[parts] = {};
    // A nonempty threshold bin has a representable minimum. In the
    // upper outer band intersect its minimum with the end of the center.
    // The lower outer minimum already precedes the center.
    if (map.shift>=0 || cut<256u || cut>=768u) {
        uint32_t floor_key;
        if (cut<256u) floor_key=outer_floor(cut);
        else if (cut>=768u) {
            const uint32_t end=map.lo+(map.shift<0 ? 1u : (512u<<map.shift));
            floor_key=max(end,outer_floor(cut-768u));
        } else floor_key=map.lo+((cut-256u)<<map.shift);
#pragma unroll
        for (int h=0; h<parts; ++h)
#pragma unroll
            for (int j=0; j<4; ++j)
                if (rk[h][j] >= floor_key) keep[h] |= 1u << j;
    } else {
#pragma unroll
        for (int h=0; h<parts; ++h) {
            const bool ties = focus_position(first_pos + (h*kTopThreads+tid)*4) >= cut;
#pragma unroll
            for (int j=0; j<4; ++j) {
                const uint32_t k = rk[h][j];
                if (k > map.lo || (k == map.lo && ties)) keep[h] |= 1u << j;
            }
        }
    }
#pragma unroll
    for (int h=0; h<parts; ++h) keep[h] &= vm[h];
    int all = 0, offsets[parts];
#pragma unroll
    for (int t=0; t<Loads; ++t) {
        int total = 0;
        const int packed = __popc(keep[2*t]) | (__popc(keep[2*t+1]) << 16);
        // The middle scan's barrier fences reads of wsum before a third scan.
        const int off = block_excl_scan((t & 1) ? sm.wt : sm.wsum,packed,total);
        offsets[2*t] = all + (off & 0xFFFF);
        offsets[2*t+1] = all + (total & 0xFFFF) + (off >> 16);
        all += (total & 0xFFFF) + (total >> 16);
    }
    __syncthreads();
    if (all > take_keys) {
        top_select_f32_stage(sm,s,n,take_keys,[&](int rank, int64_t p, uint32_t key) {
            cand[rank] = slot_value(key,first_pos,(uint32_t)p);
        });
        return take_keys;
    }
#pragma unroll
    for (int h=0; h<parts; ++h)
#pragma unroll
        for (int j=0; j<4; ++j)
            if (keep[h] >> j & 1u)
                cand[offsets[h]++] = slot_value(rk[h][j],first_pos,(h*kTopThreads+tid)*4+j);
    return all;
}

template<int Loads>
__global__ void __launch_bounds__(kTopThreads) focus_filter_kernel(
    const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int chunks,
    const Focus* __restrict__ maps, const uint16_t* __restrict__ hist,
    uint64_t* __restrict__ cand, int* __restrict__ count, int* __restrict__ arrived) {
    bk::pdl_wait();
    constexpr int span_keys = Tile<Loads>::span;
    const int c = blockIdx.x, r = blockIdx.y, first = c*span_keys, n = pos[r]+1;
    if (n <= take_keys || first >= n) return;
    __shared__ TopRadixShared sm;
    const size_t list = (size_t)r * chunks + c;
    const int kept = focus_filter_stage<Loads>(sm,scores+(size_t)r*ld+first,min(span_keys,n-first),first,
        hist+(size_t)r*chunks*kCutBins,(n+span_keys-1)/span_keys,maps[r],cand+list*take_keys);
    if (!threadIdx.x) {
        count[list] = kept;
        if (!c) arrived[r] = 0;
    }
}

template<int Loads>
__global__ void __launch_bounds__(kTopThreads) focus_pick_kernel(const int32_t* __restrict__ pos,
    const uint64_t* __restrict__ cand, const int* __restrict__ count, uint64_t* gcand, int* gcount,
    int* arrived, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    constexpr int chunks = Tile<Loads>::lists, span_keys = Tile<Loads>::span;
    const int g = blockIdx.x, r = blockIdx.y, n = pos[r] + 1;
    if (n <= take_keys) return;
    __shared__ CutPickShared sh;
    cut_pick_stage(sh, cand + (size_t)r * chunks * take_keys, count + r * chunks,
                   (n + span_keys - 1) / span_keys, take_keys, sel + r * take_keys, g,
                   gcand + (size_t)r * fans * take_keys, gcount + r * fans, arrived + r);
}

// No reuse during the pick. The maps occupy the first 128 bytes,
// leaving the candidates aligned and the original scratch budget intact.
constexpr size_t map_bytes = 128;
static_assert(max_rows * sizeof(Focus) <= map_bytes);
static constexpr size_t space(int rows) {
    const int chunks = row_chunks(rows);
    return map_bytes + (size_t)rows * ((chunks + fans) * (take_keys * sizeof(uint64_t) + sizeof(int)) +
                                     chunks * kCutBins * sizeof(uint16_t) + sizeof(int));
}

static bool eligible(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k,
                     int32_t* sel, void* scratch, int sms, size_t room) {
    return sms == 170 && rows >= 1 && rows <= max_rows && top_k == take_keys && ld == (1 << 20) &&
           scores && pos && sel && scratch && !(((uintptr_t)scores | (uintptr_t)sel | (uintptr_t)scratch) & 15) &&
           !((uintptr_t)pos & 3) && space(rows) <= room;
}

template<int Loads>
static void launch_tiled(const float* scores, int64_t ld, const int32_t* pos, int rows,
                         int32_t* sel, void* scratch, cudaStream_t st) {
    constexpr int chunks = Tile<Loads>::lists;
    const size_t lists = (size_t)rows * chunks, merged = (size_t)rows * fans;
    auto* maps = static_cast<Focus*>(scratch);
    auto* cand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + map_bytes);
    auto* gcand = cand + lists * take_keys;
    auto* count = reinterpret_cast<int*>(gcand + merged * take_keys);
    auto* gcount = count + lists;
    auto* arrived = gcount + merged;
    auto* hist = reinterpret_cast<uint16_t*>(arrived + rows);
    const dim3 grid((unsigned)chunks, (unsigned)rows);
    bk::launch_pdl(focus_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, maps);
    bk::launch_pdl(focus_count_kernel<Loads>, grid, dim3(kTopThreads), 0, st, scores, ld, pos, chunks,
                   (const Focus*)maps, hist);
    bk::launch_pdl(focus_filter_kernel<Loads>, grid, dim3(kTopThreads), 0, st, scores, ld, pos, chunks,
                   (const Focus*)maps, (const uint16_t*)hist, cand, count, arrived);
    bk::launch_pdl(focus_pick_kernel<Loads>, dim3((unsigned)fans, (unsigned)rows), dim3(kTopThreads), 0, st,
                   pos, (const uint64_t*)cand, (const int*)count, gcand, gcount, arrived, sel);
}

static void launch(const float* scores, int64_t ld, const int32_t* pos, int rows,
                   int32_t* sel, void* scratch, cudaStream_t st) {
    if (rows == 3) launch_tiled<3>(scores, ld, pos, rows, sel, scratch, st);
    else launch_tiled<2>(scores, ld, pos, rows, sel, scratch, st);
}
}  // namespace focus
#endif
