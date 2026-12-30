// Included after the native MXFP8 MMVQ internals inside basalt::kernels.
// Reuse the original chains and reduction tree for all activation widths.
#pragma once
namespace {
template <int CT, int WPB, int Unroll = 3>
__global__ void __launch_bounds__(32 * WPB)
mx7_product(const uint8_t* __restrict__ w, const uint32_t* x, float* __restrict__ y, int n, int scale) {
    __shared__ float partial[8 * 16 * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    mx_mmvq_stage<46, CT, WPB, false, 16, false, true, 0, false, false, true, Unroll>(
        w, x, y, mx7::kIn, n, 9 * mx7::kBlocks, mx7::kOut, int(blockIdx.x) * 16, 0,
        int(threadIdx.x), partial, nullptr, scale);
}
}  // namespace

bool native_mx7_mmvq(const uint8_t* packed, int scale, const void* xq, float* y, int rows,
                     void* spare, size_t spare_bytes, void* stream) {
    if (!packed || !xq || !y || rows < 1 || rows > 32 || scale < 1 || scale > 254 ||
        ((uintptr_t(packed) | uintptr_t(xq) | uintptr_t(y)) & 3u)) return false;
    const auto* x = static_cast<const uint32_t*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(mx7::kGroups);
    if (rows <= 8) {
        launch_pdl(mx7_product<1, 32>, grid, dim3(1024), 0, s, packed, x, y, rows, scale);
    } else if (rows <= 16) {
        launch_pdl(mx7_product<2, 32>, grid, dim3(1024), 0, s, packed, x, y, rows, scale);
    } else if (spare && spare_bytes >= sizeof(Mx7Columns) && !(uintptr_t(spare) & 127u)) {
        auto* input = static_cast<Mx7Columns*>(spare);
        launch_pdl(mx7_pack_columns, dim3(mx7::kBlocks), dim3(128), 0, s, x, input, rows);
        launch_pdl(mx7_columns, grid, dim3(512), 0, s, packed, input, y, scale, rows);
    } else {
        launch_pdl(mx7_product<4, 8, 4>, grid, dim3(256), 0, s, packed, x, y, rows, scale);
    }
    return cudaGetLastError() == cudaSuccess;
}
