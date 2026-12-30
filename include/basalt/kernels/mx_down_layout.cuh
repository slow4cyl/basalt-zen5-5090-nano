// Paired MXFP8 matrices use one immutable physical layout per geometry.
// The source pack is unchanged. Loader, narrow and wide windows, and TMA must agree.
#pragma once

#include <cstdint>

namespace basalt::kernels {
__host__ __device__ constexpr bool mx_down_channels(int64_t rows, int64_t cols) {
    return rows == 3072 && (cols == 4096 || cols == 12288);
}
}  // namespace basalt::kernels
