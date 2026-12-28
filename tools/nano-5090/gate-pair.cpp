// Build with each tree's own libraries. Use the expanded gate test for both.
// The combined tree also provides the fused merge test.
#include "gate_norm_parity.hpp"
#if INCLUDE_NANO_MERGE_CASE
#include "moe_ring_parity.hpp"
#endif

int main(int argc, char** argv) {
    using namespace basalt::models::mistral5::kernel_test;
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    if (argc != 1 && !bench) return 2;
    try {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 1;
        if (!test_gate_norm_projection(bench)) return 1;
        if (basalt::kernels::pdl_count() <= 0) {
            std::fprintf(stderr, "No PDL launches. Reject this comparison.\n");
            return 1;
        }
        std::printf("PDL calls recorded %ld\n", basalt::kernels::pdl_count());
#if INCLUDE_NANO_MERGE_CASE
        if (!test_moe_merge_combine(bench)) return 1;
#endif
        ck("kernel checks");
        return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
