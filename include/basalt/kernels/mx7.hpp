// Reversible device representation of the 3072 by 18432 GDP input matrix.
#pragma once
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr size_t kMx7Stride = 53673984;
inline constexpr size_t kMx7PackScratch = kMx7Stride + 65536;

// During loading only. The caller owns 32 contiguous full matrices, 32 host scale slots,
// and disjoint temporary device space. A successful return with packed=false leaves all
// matrices unchanged. A failure is fatal even when packed=false.
bool native_mx7_pack_gdp(uint8_t* base, int layers, int* scales, void* scratch, size_t scratch_bytes,
                         bool& packed, void* stream);

// One complete matrix at the supplied scale. The raw destination must be disjoint and
// writable for the duration of its use by all following operations on this stream.
bool native_mx7_expand(const uint8_t* packed, int scale, uint8_t* raw, void* stream);

// Process 1..32 activation records. For 17..32 the optional 128-byte aligned
// workspace holds 3072 * 36 bytes disjoint from input and output on this stream.
bool native_mx7_mmvq(const uint8_t* packed, int scale, const void* xq, float* y, int rows,
                     void* spare, size_t spare_bytes, void* stream);

}  // namespace basalt::kernels
