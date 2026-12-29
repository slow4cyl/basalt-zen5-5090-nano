// src/models/mistral5/vision_scale.hpp - scale a group of image encoder matrices for FP16 products.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

// Validate and scan the same immutable matrix range used by the DMA transfer.
inline uint16_t vision_weight_peak(const uint16_t* w, size_t count) {
    if (!w || !count || count > (size_t) PTRDIFF_MAX / sizeof(*w)) return 0x7f80;
    uint16_t peak = 0;
    for (size_t i = 0; i < count; ++i) peak = std::max(peak, (uint16_t) (w[i] & 0x7fff));
    return peak;
}

inline int vision_weight_shift(uint16_t peak) {
    return std::min(24, 15 - ((int) (peak >> 7) - 127));
}

/// Convert BF16 weights in place. Apply the inverse scale in the FP32 product before adding the residual.
/// Check the entire group first so a rejected group leaves its weights and scale unchanged.
inline bool stage_vision_weights(uint16_t* w, size_t count, float& scale) {
    const uint16_t peak = vision_weight_peak(w, count);
    if (peak >= 0x7f80) return false;
    const int shift = vision_weight_shift(peak);
    const unsigned bias = (127 - 15 - shift) << 7;
    scale = std::ldexp(1.f, -shift);
    const auto normal = [bias](uint16_t x) {
        return (uint16_t) ((x & 0x8000u) | (((x & 0x7fffu) - bias) << 3));
    };

    // FP16 stores three more fraction bits. All normal results are exact and can convert in parallel.
    constexpr size_t block = 1024;
    for (size_t b = 0; b < count; b += block) {
        const size_t end = std::min(b + block, count);
        uint16_t low = 0x7fff;
        for (size_t i = b; i < end; ++i) low = std::min(low, (uint16_t) (w[i] & 0x7fff));
        if (low >= bias + 128) {
            for (size_t i = b; i < end; ++i) w[i] = normal(w[i]);
            continue;
        }
        for (size_t i = b; i < end; ++i) {
            const unsigned mag = w[i] & 0x7fffu;
            if (mag >= bias + 128) {
                w[i] = normal(w[i]);
                continue;
            }
            // Shift the significand into FP16 subnormal units and round to nearest, ties to even.
            // All BF16 subnormals fall below half a unit even at the maximum shift.
            const unsigned sign = w[i] & 0x8000u;
            const unsigned drop = 1 + (bias >> 7) - (mag >> 7);
            if (drop > 11) {
                w[i] = (uint16_t) sign;
                continue;
            }
            const unsigned sig = 0x400u | ((mag & 0x7fu) << 3);
            const unsigned add = (1u << (drop - 1)) - 1 + ((sig >> drop) & 1u);
            w[i] = (uint16_t) (sign | ((sig + add) >> drop));
        }
    }
    return true;
}

}  // namespace basalt::models::mistral5
