// MXFP4 down projection. Each plan belongs to one activation row.
#pragma once
#include <immintrin.h>
#include "planes.hpp"
#include "basalt/platform/compiler.hpp"
#include <algorithm>
#include <bit>
namespace basalt::kernels::cpu::sectors {
inline void store(uint8_t* p, __m256i x) {
    const auto low = _mm256_castsi256_si128(x);
    const auto high = _mm256_extracti128_si256(x, 1);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p), low);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 512), _mm_srli_si128(low, 8));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 256), high);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 768), _mm_srli_si128(high, 8));
}
// Rearrange all nibbles even if an exponent falls outside the fast path. The
// caller can then undo the whole operation without a second copy of the model.
bool arrange(uint8_t* plane) {
    alignas(64) uint8_t tmp[kTile];
    int outside = 0;
    const __m128i lo = _mm_set1_epi8(15);
    for (int tile = 0; tile < kTiles; ++tile, plane += kTile) {
        for (int b = 0; b < 128; ++b) {
            uint8_t* lane = tmp + (b & 1) * kParity;
            uint8_t* scale = lane + (b >> 1) * 64;
            uint8_t* qs = lane + 4096 + (b >> 1) * 1024;
            for (int t = 0; t < 32; t += 4) {
                __m256i x[4];
                for (int i = 0; i < 4; ++i) {
                    const int r = (t & 16) * 2 + ((t + i) & 15) / 2 + 8 * (i & 1);
                    const uint8_t* p = plane + r * kStride + 17 * b;
                    const uint8_t* q = p + 16 * kStride;
                    scale[r] = *p;
                    scale[r + 16] = *q;
                    outside |= unsigned(*p - 48) > 122u;
                    outside |= unsigned(*q - 48) > 122u;
                    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                    __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 1));
                    __m128i even = _mm_or_si128(_mm_and_si128(lo, a), _mm_andnot_si128(lo, _mm_slli_epi16(d, 4)));
                    __m128i odd = _mm_or_si128(_mm_and_si128(lo, _mm_srli_epi16(a, 4)), _mm_andnot_si128(lo, d));
                    x[i] = _mm256_set_m128i(odd, even);
                }
                __m256i t0 = _mm256_unpacklo_epi16(x[0], x[1]), t1 = _mm256_unpackhi_epi16(x[0], x[1]);
                __m256i t2 = _mm256_unpacklo_epi16(x[2], x[3]), t3 = _mm256_unpackhi_epi16(x[2], x[3]);
                store(qs + 2 * t,       _mm256_unpacklo_epi32(t0, t2));
                store(qs + 2 * t + 64,  _mm256_unpackhi_epi32(t0, t2));
                store(qs + 2 * t + 128, _mm256_unpacklo_epi32(t1, t3));
                store(qs + 2 * t + 192, _mm256_unpackhi_epi32(t1, t3));
            }
        }
        std::memcpy(plane, tmp, kTile);
    }
    return outside == 0;
}

// Each parity has eight independent dot lanes. Preserve the increasing order
// of nonzero terms in every lane. Reuse the same address after a skipped term.
inline void append(Plan& p, int* used, int a, unsigned k, int g, uint32_t u, uint32_t adjust) {
    // Missing halves may reread the other half, since their input is zero.
    const unsigned off0 = k * 1024u + (unsigned((u & 65535u) == 0) << 9);
    const unsigned off1 = k * 1024u + (unsigned((u >> 16) != 0) << 9);
    p.terms[a][g][used[g]] = {off0 | (off1 << 16), u, adjust};
    used[g] += u != 0;
}

// A half scale can be zero even with nonzero bytes after underflow.
void prepare(const uint8_t* input, Plan& p) {
    uint32_t signs = 0;
    p.valid = false;
    for (int a = 0; a < 2; ++a) {
        int used[8] = {};
        for (unsigned k = 0; k < 64; ++k) {
            const uint8_t* b = input + 34 * (2 * k + a);
            uint16_t d;
            std::memcpy(&d, b, sizeof d);
            if (d == 0) continue;
            if (d > 0x4400u) return;
            uint32_t adjust = std::bit_cast<uint32_t>(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d)))) - (128u << 23);
            for (int g = 0; g < 8; ++g) {
                const uint32_t u = load32(b + 2 + 4 * g);
                signs |= u;
                append(p, used, a, k, g, u, adjust);
            }
        }
        std::memcpy(p.used[a], used, sizeof used);
    }
    p.valid = !(signs & 0x80808080u);
}

// The first operand of dpbusd is unsigned. A capped squared ReLU can use all
// 256 levels. Form the plan directly, retaining the scale in FP32.
bool prepare_relu2(const float* hidden, Plan& p) {
    p.valid = false;
    for (int a = 0; a < 2; ++a) {
        int used[8] = {};
        for (unsigned k = 0; k < 64; ++k) {
            const float* x = hidden + 32 * (2 * k + a);
            const __m512 lo = _mm512_loadu_ps(x);
            const __m512 hi = _mm512_loadu_ps(x + 16);
            // Unsigned bit order rejects negatives and non-finite inputs even
            // when the caller flushes subnormals. Accept either signed zero.
            const auto bits = [](__m512 v) {
                const auto u = _mm512_castps_si512(v);
                return _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(u, _mm512_set1_epi32(INT32_MIN)), u);
            };
            const uint32_t top = _mm512_reduce_max_epu32(_mm512_max_epu32(bits(lo), bits(hi)));
            if (top > std::bit_cast<uint32_t>(256.f)) return false;
            if (!top) continue;
            const float peak = std::bit_cast<float>(top);
            // With E8M0 in [48,170], d >= 2^-23 keeps even the smallest
            // bit of d * 2^(E-128) normal. Keep Q8_0 for smaller blocks.
            const bool tiny = peak < 255.f * 0x1p-23f;
            const float levels = tiny ? 127.f : 255.f;
            float d = peak / levels;
            if (tiny) {
                d = _cvtsh_ss(_cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                if (d == 0.f) continue;
            }
            const __m512 inv = _mm512_set1_ps(levels / peak);
            const auto codes = [inv](__m512 v) {
                constexpr int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
                return _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32(_mm512_mul_ps(v, inv), rn));
            };
            alignas(32) uint32_t words[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(words), _mm256_set_m128i(codes(hi), codes(lo)));
            const uint32_t adjust = std::bit_cast<uint32_t>(d) - (128u << 23);
            for (int g = 0; g < 8; ++g) append(p, used, a, k, g, words[g], adjust);
        }
        std::memcpy(p.used[a], used, sizeof used);
    }
    p.valid = true;
    return true;
}

struct Pair { __m512 a, b; };
inline Pair plus(Pair x, Pair y) { return {_mm512_add_ps(x.a, y.a), _mm512_add_ps(x.b, y.b)}; }
BASALT_FORCEINLINE void add_term(Pair& sum, const uint8_t* lane, const Entry& entry, int g, int half, __m512i order) {
    const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const auto nibble = _mm512_set1_epi8(15);
    const auto zero = _mm512_setzero_si512();
    const unsigned pos = entry.index;
    const uint8_t* weights = lane + 4096 + 64 * g;
    auto low = _mm512_load_si512(weights + (pos & 65535u));
    auto high = _mm512_load_si512(weights + (pos >> 16));
    const auto w = _mm512_permutex2var_epi16(low, order, high);
    const auto u = _mm512_set1_epi32((int) entry.input);
    const auto adj = _mm512_set1_epi32((int) entry.adjust);
    const auto* s = reinterpret_cast<const __m128i*>(lane + ((pos >> 4) & 4032) + 32 * half);
    const auto e0 = _mm512_cvtepu8_epi32(_mm_load_si128(s));
    const auto e1 = _mm512_cvtepu8_epi32(_mm_load_si128(s + 1));
    const auto d0 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e0, 23), adj));
    const auto d1 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(e1, 23), adj));
    const auto l = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, nibble));
    const auto h = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), nibble));
    const auto dot0 = _mm512_dpbusd_epi32(zero, u, l);
    const auto dot1 = _mm512_dpbusd_epi32(zero, u, h);
    sum.a = _mm512_fmadd_ps(d0, _mm512_cvtepi32_ps(dot0), sum.a);
    sum.b = _mm512_fmadd_ps(d1, _mm512_cvtepi32_ps(dot1), sum.b);
}

inline Pair product(const uint8_t* lane, const Entry* list, int n, int g, int half, __m512i order) {
    Pair sum{_mm512_setzero_ps(), _mm512_setzero_ps()};
    // Peel an odd first term so the paired loads keep the original FMA order.
    int i = 0;
    if (n & 1) add_term(sum, lane, list[i++], g, half, order);
    for (; i < n; i += 2) {
        // append redirects an empty low pair to the live high half.
        // Issue one hint per future entry and keep the final four pairs unchanged.
        if (i + 9 < n) {
            const auto* w = lane + 4096 + 64 * g;
            _mm_prefetch(reinterpret_cast<const char*>(w + (list[i + 8].index & 65535u)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w + (list[i + 9].index & 65535u)), _MM_HINT_T0);
        }
        add_term(sum, lane, list[i], g, half, order);
        add_term(sum, lane, list[i + 1], g, half, order);
    }
    return sum;
}

void apply(const uint8_t* plane, const Plan& p, float* dst, int lo, int hi) {
    for (int r = lo & ~31; r < hi; r += 32) {
        const int half = (r >> 5) & 1;
        const uint8_t* tile = plane + (r >> 6) * kTile;
        // Pair 16-bit halves for each output into a 4-byte VNNI lane.
        const auto order = _mm512_add_epi16(_mm512_set1_epi16(short(half * 16)),
            _mm512_setr_epi32(0x200000, 0x220002, 0x240004, 0x260006, 0x280008, 0x2a000a, 0x2c000c, 0x2e000e,
                              0x210001, 0x230003, 0x250005, 0x270007, 0x290009, 0x2b000b, 0x2d000d, 0x2f000f));
        Pair sums[8];
        for (int g = 0; g < 8; ++g) {
            Pair a = product(tile, p.terms[0][g], p.used[0][g], g, half, order);
            Pair b = product(tile + kParity, p.terms[1][g], p.used[1][g], g, half, order);
            sums[g] = plus(a, b);
        }
        // Keep the same 4, 2, 1 reduction tree under profile-guided compilation.
        const Pair even = plus(plus(sums[0], sums[4]), plus(sums[2], sums[6]));
        const Pair odd = plus(plus(sums[1], sums[5]), plus(sums[3], sums[7]));
        sums[0] = plus(even, odd);
        if (r >= lo && r + 32 <= hi) {
            _mm512_storeu_ps(dst + r, sums[0].a);
            _mm512_storeu_ps(dst + r + 16, sums[0].b);
        } else {
            alignas(64) float block[32];
            _mm512_store_ps(block, sums[0].a);
            _mm512_store_ps(block + 16, sums[0].b);
            const int start = std::max(lo, r), end = std::min(hi, r + 32);
            std::memcpy(dst + start, block + (start - r), (end - start) * sizeof(float));
        }
    }
}
} // namespace basalt::kernels::cpu::sectors
