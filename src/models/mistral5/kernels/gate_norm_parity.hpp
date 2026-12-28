// src/models/mistral5/kernels/gate_norm_parity.hpp - a decode window's gated group norm and the output projection behind it,
// launched as programmatic dependents.
#pragma once

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5::kernel_test {

// The projection may start while the norm runs, so the codes between them are poisoned before each run: a read ahead of
// the norm's end changes the bits. Direct and as a replayed graph, the last rows of the plain launches' window give the same
// bits in a window of their own.
inline bool test_gate_norm_projection(bool bench) {
    namespace bk = basalt::kernels;
    const GdpShape s;
    constexpr int R = kSoloRows, E = 3072, kRuns = 64, kChain = 200;
    const int W = s.out_cols();
    float *x = dev(seeded_uniform((size_t) R * W, -1, 1, 51)), *gate = dev(seeded_uniform((size_t) R * W, -2, 2, 52));
    float *norm = dev(seeded_uniform(W, 0.5f, 1.5f, 53)), *y = zeros<float>((size_t) R * E);
    std::vector<uint8_t> mx((size_t) E * (W / 128) * 132);   // finite E4M3 codes behind each 128 values' four scales
    Rng rng(54);
    for (size_t i = 0; i < mx.size(); ++i) mx[i] = i % 132 < 4 ? (uint8_t) (120 + rng.next() % 8) : (uint8_t) (rng.next() & 0xF7);
    uint8_t* w = dev(mx);
    const size_t code_bytes = (size_t) R * (W / 32) * 36;
    uint8_t* codes = zeros<uint8_t>(code_bytes);
    const size_t spare_bytes = (size_t) W * 36;
    uint8_t* spare = zeros<uint8_t>(spare_bytes);
    const auto check = [](cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(std::string("gate norm projection: ") + cudaGetErrorString(status));
    };
    ck("gate norm buffers");
    check(cudaDeviceSynchronize());
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const auto pair = [&](int rows) {
        const size_t first = (size_t) (R - rows) * W;
        gdp_gate_norm(x + first, gate + first, W, norm, 1e-5f, rows, s, nullptr, codes, GdpCodes::Q8_1, st);
        if (rows == kSoloRows) {
            if (!bk::native_mxfp8_full32(w, codes, y, W, E, false, spare, spare_bytes, st))
                throw std::runtime_error("gate norm projection: missing full window path");
        } else {
            bk::native_mxfp8_mmvq(w, codes, y, W, E, rows, st);
        }
    };
    const auto take = [&](int rows) {
        check(cudaStreamSynchronize(st));
        ck("gate norm and projection");
        std::vector<float> out((size_t) rows * E);
        check(cudaMemcpy(out.data(), y, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return out;
    };
    // R10 has its own packed 32-column product. Keep a plain reference for it
    // and the original 16-row reference for the ordinary window kernels.
    pair(kRows);
    const auto plain = take(kRows);
    pair(R);
    const auto wide = take(R);
    const auto plain_codes = host(codes, code_bytes);
    ck("gate norm reference codes");
    const auto finite = [](float v) { return std::isfinite(v); };
    bool ok = std::all_of(plain.begin(), plain.end(), finite) && std::all_of(wide.begin(), wide.end(), finite);
    struct Replay {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~Replay() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    };
    const auto capture = [&](Replay& g, int rows, int pairs) {
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        {
            const bk::PdlScope pdl(true, true);
            for (int i = 0; i < pairs; ++i) pair(rows);
        }
        check(cudaStreamEndCapture(st, &g.graph));
        check(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0));
        ck("capture");
    };
    for (const int rows : {1, 2, 3, 4, 8, kRows, R}) {
        Replay one, chain;
        capture(one, rows, 1);
        const float* ref = rows == R ? wide.data() : plain.data() + (size_t) (kRows - rows) * E;
        const size_t n = rows * (code_bytes / R);
        std::vector<uint8_t> got(n);
        int bad = 0;
        for (int i = 0; i < 2 * kRuns; ++i) {
            check(cudaMemsetAsync(codes, 0x55, code_bytes, st));
            check(cudaMemsetAsync(y, 0xff, (size_t) rows * E * sizeof(float), st));
            if (i < kRuns) {
                const bk::PdlScope pdl(true, true);
                pair(rows);
            } else {
                check(cudaGraphLaunch(one.exec, st));
            }
            const auto out = take(rows);
            check(cudaMemcpy(got.data(), codes, n, cudaMemcpyDeviceToHost));
            bad += std::memcmp(out.data(), ref, out.size() * sizeof(float)) != 0 ||
                   std::memcmp(got.data(), plain_codes.data() + code_bytes - n, n) != 0;
        }
        std::printf("gate norm + projection T%d: %d of %d direct and graph runs differ\n", rows, bad, 2 * kRuns);
        if (bench) {
            capture(chain, rows, kChain);
            const double us = time_us([&] {
                check(cudaGraphLaunch(chain.exec, st));
                check(cudaStreamSynchronize(st));
            }, 100) / kChain;
            std::printf("bench gate norm + projection T%d %.3f us %.1f GB/s\n", rows, us, (double) mx.size() / (us * 1000.));
        }
        ok &= bad == 0;
    }
    check(cudaStreamDestroy(st));
    cudaFree(spare);
    cudaFree(x), cudaFree(gate), cudaFree(norm), cudaFree(y), cudaFree(w), cudaFree(codes);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
