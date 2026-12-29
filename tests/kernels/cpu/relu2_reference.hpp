// Scalar oracle for one 768 x 4096 canonical MXFP4 down matrix and a squared ReLU row.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace relu2_reference {

// Use binary32 round-to-nearest arithmetic without reassociation. Each 17-byte
// weight block holds an E8M0 exponent and 16 bytes pairing columns i and i+16.
// A rejected input leaves the entire destination unchanged.
inline bool apply(const std::uint8_t* canonical, const float* hidden, float* dst, int lo = 0, int hi = 768) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    if (lo < 0 || hi > 768 || lo > hi) return false;
    float scale[128] = {};
    std::uint8_t code[4096] = {};
    for (int b = 0; b < 128; ++b) {
        const float* x = hidden + 32 * b;
        float peak = 0.f;
        for (int i = 0; i < 32; ++i) {
            // Inspect bits first so even a negative subnormal is rejected with DAZ enabled.
            const auto bits = std::bit_cast<std::uint32_t>(x[i]);
            if (bits > 0x43800000u && bits != 0x80000000u) return false;
            peak = std::max(peak, x[i]);
        }
        if (peak == 0.f) continue;
        const bool tiny = peak < 255.f * 0x1p-23f;
        const float levels = tiny ? 127.f : 255.f;
        const float raw = peak / levels;
        // A tiny Q8_0 scale rounds to 0..4 units of the binary16 subnormal step.
        scale[b] = tiny ? std::nearbyint(raw * 0x1p24f) * 0x1p-24f : raw;
        if (scale[b] == 0.f) continue;
        const float mult = levels / peak;
        for (int i = 0; i < 32; ++i) {
            const float z = x[i] * mult;
            const int lower = static_cast<int>(z);
            const float midpoint = float(lower) + .5f;
            const int up = z > midpoint || (z == midpoint && (lower & 1));
            code[b * 32 + i] = static_cast<std::uint8_t>(lower + up);
        }
    }
    // The integral table stores twice the E2M1 magnitude. Fold its 1/2 into
    // the exponent and accumulate each quartet in its original parity lane.
    constexpr int magnitude[] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int r = lo; r < hi; ++r) {
        float partial[2][8] = {};
        for (int b = 0; b < 128; ++b) {
            if (scale[b] == 0.f) continue;
            const auto* block = canonical + (128 * r + b) * 17;
            const float d = std::ldexp(scale[b], int(block[0]) - 128);
            for (int g = 0; g < 8; ++g) {
                int dot = 0;
                for (int i = 4 * g; i < 4 * g + 4; ++i) {
                    const int pair = block[1 + i % 16];
                    const int nibble = i < 16 ? pair & 15 : pair >> 4;
                    const int w = magnitude[nibble & 7];
                    dot += (nibble & 8 ? -w : w) * code[32 * b + i];
                }
                float& sum = partial[b % 2][g];
                sum = std::fma(d, float(dot), sum);
            }
        }
        for (int g = 0; g < 8; ++g) partial[0][g] += partial[1][g];
        for (int step = 4; step; step /= 2)
            for (int g = 0; g < step; ++g) partial[0][g] += partial[0][g + step];
        dst[r] = partial[0][0];
    }
    return true;
}

}  // namespace relu2_reference
