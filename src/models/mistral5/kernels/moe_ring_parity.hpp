// src/models/mistral5/kernels/moe_ring_parity.hpp - observe the hand-off as the pool thread does, before any CUDA sync.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <atomic>

namespace basalt::models::mistral5::kernel_test {

inline bool test_moe_ring() {
    constexpr int W = 768, K = 10, R = kBatchCap;
    struct Payload {
        MoeBell bell;
        float x[R * W];
        int32_t ids[R * K];
    };
    Payload *h = nullptr, *d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(Payload), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess)
        throw std::runtime_error("moe_ring mapped buffer");
    h->bell = {};
    std::atomic_ref<uint32_t> ring(h->bell.ring), ticket(h->bell.ticket), done(h->bell.done);
    const auto x = rnd(2 * R * W, -1, 1, 42);
    std::vector<int32_t> ids(2 * R * K, 0);
    for (int i = 0; i < 2 * R * K; ++i)
        if (i / K % R % 3 != 1) ids[i] = i / (R * K) + 1;
    auto* dx = dev(x);
    auto* di = dev(ids);
    auto* tab = dev<unsigned long long>({1, 0, 0});
    auto* seq = dev<uint32_t>({UINT32_MAX});
    auto* out = zeros<float>(R * K * W);
    ck("moe_ring buffers");
    bool ok = true;
    auto publish = [&](int r, int layer, int offset) {
        moe_ring(di + offset * K, r, K, tab, dx + offset * W, W, layer, d->x, d->ids, &d->bell, seq, nullptr);
    };
    // A local row alone has nothing to send. Each following visit changes the bytes of every off-card row.
    publish(1, 0, 1);
    ok &= cudaDeviceSynchronize() == cudaSuccess && !ring.load() && !ticket.load();
    for (int v = 0; v < 64; ++v) {
        const int r = v < 32 ? 4 : R, off = (v % 2) * R;
        std::fill_n(h->x, r * W, -2.f);
        std::fill_n(h->ids, r * K, -1);
        publish(r, v, off);
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ring.load(std::memory_order_acquire)) {
            const auto status = cudaStreamQuery(nullptr);   // also flush a buffered launch
            if (status != cudaSuccess && status != cudaErrorNotReady) throw std::runtime_error(cudaGetErrorString(status));
            if (std::chrono::steady_clock::now() > end) throw std::runtime_error("moe_ring timed out");
        }
        ok &= ring.load() == (1u | (uint32_t) v << 8 | (uint32_t) r << 16);
        ok &= ticket.load(std::memory_order_relaxed) == (uint32_t) v + 1;
        ok &= std::equal(h->ids, h->ids + r * K, ids.data() + off * K);
        for (int i = 0; i < r * W; ++i) ok &= h->x[i] == (i / W % 3 == 1 ? -2.f : x[off * W + i]);
        ring.store(0, std::memory_order_relaxed);
        done.store(v + 1, std::memory_order_release);
    }
    // Reuse the mapped input space as the host's reply. Only pairs on the host may replace their output.
    constexpr int pairs = 4 * K;
    static_assert(pairs * W + 1 <= R * W);
    std::copy_n(x.data(), pairs * W + 1, h->x);
    for (int n : {1, 4, 16, pairs}) {
        std::vector<int32_t> selected(pairs);
        for (int i = 0; i < pairs; ++i) selected[i] = i * 17 % pairs < n;
        auto* ds = dev(selected);
        for (int offset : {0, 1}) {
            std::vector<float> want(pairs * W + 1, -2.f);
            cudaMemcpy(out, want.data(), want.size() * sizeof(float), cudaMemcpyHostToDevice);
            for (int i = 0; i < pairs; ++i)
                if (selected[i]) std::copy_n(h->x + i * W + offset, W, want.data() + i * W + offset);
            done.store(64, std::memory_order_release);
            auto merge = [&] {
                moe_merge(ds, 4, K, tab, d->x + offset, out + offset, W, &d->bell, seq, nullptr);
            };
            if (offset) {
                merge();
            } else {
                const double us = time_us(merge, 200);
                std::printf("bench moe_merge %d host pairs x %d: %.2f us, %.2f GB/s\n", n, W, us,
                            n * W * sizeof(float) / (us * 1000.0));
            }
            auto got = host(out, want.size());
            ok &= std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
        }
        cudaFree(ds);
    }
    // Abort releases the unanswered visit. A later visit must leave the payload and the unanswered ticket alone.
    publish(4, 3, 0);
    if (cudaDeviceSynchronize() != cudaSuccess || !ring.load()) throw std::runtime_error("moe_ring unanswered visit");
    std::atomic_ref<uint32_t>(h->bell.abort).store(1, std::memory_order_release);
    moe_merge(di, 4, K, tab, nullptr, out, W, &d->bell, seq, nullptr);
    publish(4, 5, R);
    ok &= cudaDeviceSynchronize() == cudaSuccess && ticket.load() == 65 && ring.load() == (1u | 3u << 8 | 4u << 16);
    ok &= std::equal(h->ids, h->ids + 4 * K, ids.data()) && std::equal(h->x, h->x + W, x.data());
    cudaFree(out), cudaFree(seq), cudaFree(tab), cudaFree(di), cudaFree(dx), cudaFreeHost(h);
    // moe_plan_q8: bit-identical to native_quantize_q8_1 + moe_plan across 1..32 rows (incl. duplicate & off-card ids).
    {
        constexpr int NE = 512, MR = 32, MP = MR * K;
        const auto lat = rnd(MR * W, -2, 2, 77);
        std::vector<unsigned long long> htab(NE, 0);
        for (int e = 0; e < NE; ++e)
            if (e % 3 != 0) htab[(size_t) e] = 0x10000000ULL + (unsigned long long) e * 4096ULL;
        auto* dlat = dev(lat);
        auto* dtab = dev(htab);
        const size_t q8b = (size_t) MR * (W / 32) * 36;
        uint8_t *q0 = zeros<uint8_t>(q8b), *q1 = zeros<uint8_t>(q8b);
        unsigned long long *p0 = zeros<unsigned long long>(MP), *p1 = zeros<unsigned long long>(MP);
        int32_t *s0 = zeros<int32_t>(MP + 2), *s1 = zeros<int32_t>(MP + 2);
        int32_t *n0 = zeros<int32_t>(1), *n1 = zeros<int32_t>(1);
        int32_t *d0 = zeros<int32_t>(MP), *d1 = zeros<int32_t>(MP);
        int32_t *t0 = zeros<int32_t>(MP), *t1 = zeros<int32_t>(MP);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        for (int r : {1, 4, 6, 7, 9, 10, 12, 13, 16, 17, 32}) {
            std::vector<int32_t> rids((size_t) r * K);
            for (int i = 0; i < r * K; ++i) rids[(size_t) i] = (i * 37 + r * 13) % NE;
            auto* dr = dev(rids);
            basalt::kernels::native_quantize_q8_1(dlat, q0, W, r, st);
            basalt::kernels::moe_plan(dr, r, K, NE, dtab, p0, s0, n0, d0, t0, st);
            moe_plan_q8(dr, r, dtab, dlat, q1, p1, s1, n1, d1, t1, st);
            cudaStreamSynchronize(st);
            const size_t qb = (size_t) r * (W / 32) * 36;
            const auto hq0 = host(q0, qb), hq1 = host(q1, qb);
            const int ng0 = host(n0, 1)[0], ng1 = host(n1, 1)[0];
            ok &= hq0 == hq1 && ng0 == ng1;
            const auto hs0 = host(s0, (size_t) ng0 + 2), hs1 = host(s1, (size_t) ng0 + 2);
            const int ent = hs0[(size_t) ng0];
            ok &= hs0 == hs1 && host(p0, (size_t) ng0) == host(p1, (size_t) ng0) &&
                  host(d0, (size_t) ent) == host(d1, (size_t) ent) && host(t0, (size_t) ent) == host(t1, (size_t) ent);
            cudaFree(dr);
        }
        cudaStreamDestroy(st);
        cudaFree(t1), cudaFree(t0), cudaFree(d1), cudaFree(d0), cudaFree(n1), cudaFree(n0);
        cudaFree(s1), cudaFree(s0), cudaFree(p1), cudaFree(p0), cudaFree(q1), cudaFree(q0);
        cudaFree(dtab), cudaFree(dlat);
    }
    return ok;
}

inline bool test_moe_merge_combine(bool bench) {
    constexpr int R = 32, K = 10, W = 768;
    constexpr float eps = 1e-5f;
    constexpr size_t warm_bytes = 18432u * 24u * 132u;
    struct Reply {
        MoeBell bell;
        float rows[R * K * W];
    };
    Reply *h = nullptr, *d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(Reply), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess)
        throw std::runtime_error("moe_merge_combine mapped buffer");
    h->bell = {};
    std::atomic_ref<uint32_t> done(h->bell.done), abort(h->bell.abort);
    // The first five local rows use the frozen latent_combine inputs.
    const auto card = seeded_uniform(R * K * W, -1, 1, 8), weights = seeded_uniform(R * K, 0, 1, 9);
    const auto norm = seeded_uniform(W, 0.5f, 1.5f, 10), reply = seeded_uniform(R * K * W, -1, 1, 11);
    std::copy(reply.begin(), reply.end(), h->rows);
    auto *src = dev(card), *wt = dev(weights), *nm = dev(norm);
    auto *work = zeros<float>(R * K * W), *ref = zeros<float>(R * W), *out = zeros<float>(R * W);
    auto* ids = zeros<int32_t>(R * K);
    std::vector<unsigned long long> table(512, 0);
    std::fill_n(table.begin(), 256, 1ull);
    auto* tab = dev(table);
    auto* seq = dev<uint32_t>({7});
    auto* warm = zeros<uint8_t>(warm_bytes);
    ck("moe_merge_combine buffers");
    auto wait = [&] {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (;;) {
            const auto status = cudaStreamQuery(nullptr);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotReady) throw std::runtime_error(cudaGetErrorString(status));
            if (std::chrono::steady_clock::now() > end) {
                done.store(7, std::memory_order_release);   // release an unexpected wait before failing
                throw std::runtime_error("moe_merge_combine timed out");
            }
        }
    };
    bool ok = true;
    double max_abs = 0., max_rel = 0.;
    std::vector<float> single;
    constexpr int mixed = -1, stopped = -2;
    for (int rows : {1, 2, 3, 4, 5, 8, 16, 32}) {
        const int n = rows * K;
        // The sparse cases straddle both short-window warming thresholds. A mixed batch also has fully local rows.
        for (int misses : {0, 1, 2, 3, mixed, n, stopped}) {
            const int first = misses == mixed ? R - rows : 0;
            const int off = first * K;
            std::vector<int32_t> picks(n);
            for (int i = 0; i < n; ++i) {
                const int row = first + i / K;
                const bool remote = misses == mixed ? row % 3 != 0 && (row + i % K) % 2 != 0 : misses == stopped || i < misses;
                picks[i] = ((off + i) * 37 + 5) % 256 + (remote ? 256 : 0);
                if (misses == mixed && i % K == 2) picks[i] = -1;
            }
            const float* host_rows = misses == 0 || misses == stopped ? nullptr : d->rows + off * W;
            abort.store(misses == stopped, std::memory_order_release);
            done.store(host_rows ? 7 : 6, std::memory_order_release);
            if (cudaMemcpy(ids, picks.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(work, src + off * W, n * W * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
                throw std::runtime_error("moe_merge_combine inputs");
            auto split = [&] {
                moe_merge(ids, rows, K, tab, host_rows, work, W, &d->bell, seq, nullptr);
                latent_combine(work, wt + off, rows, K, W, nm, eps, ref, nullptr);
            };
            auto fused = [&](bool prefetch) {
                moe_merge_combine(ids, wt + off, rows, tab, host_rows, src + off * W, nm, eps, out, &d->bell, seq,
                                  nullptr, prefetch ? warm : nullptr, prefetch ? warm_bytes : 0);
            };
            split();
            wait();
            const auto expected = host(ref, rows * W);
            std::vector<double> fp64(rows * W);
            for (int r = 0; r < rows; ++r) {
                double ss = 0.;
                for (int c = 0; c < W; ++c) {
                    double v = 0.;
                    for (int j = 0; j < K; ++j) {
                        const int p = r * K + j, idx = (off + p) * W + c;
                        const bool remote = picks[p] >= 256 && misses != stopped;
                        v += (double) weights[off + p] * (remote ? reply[idx] : card[idx]);
                    }
                    fp64[r * W + c] = v;
                    ss += v * v;
                }
                const double inv = 1. / std::sqrt(ss / W + eps);
                for (int c = 0; c < W; ++c) fp64[r * W + c] *= inv * norm[c];
            }
            for (bool prefetch : {false, true}) {
                if (cudaMemset(out, 0xff, rows * W * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("moe_merge_combine output");
                fused(prefetch);
                wait();
                const auto got = host(out, rows * W);
                ck("moe_merge_combine readback");
                bool match = std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0;
                if (misses == mixed) {
                    if (single.empty()) single = got;
                    match &= std::memcmp(got.data() + (rows - 1) * W, single.data(), W * sizeof(float)) == 0;
                }
                if (rows == 5 && misses == 0)
                    match &= fnv1a64(got.data(), got.size() * sizeof(float)) == 0x2c602836f1c6f21cull;
                for (size_t i = 0; i < got.size(); ++i) {
                    match &= std::isfinite(got[i]);
                    max_abs = std::max(max_abs, std::abs(got[i] - fp64[i]));
                }
                max_rel = std::max(max_rel, rel_err(got, fp64, 1e-2));
                if (!match) std::printf("FAIL moe_merge_combine rows %d mask %d warm %d\n", rows, misses, (int) prefetch);
                ok &= match;
            }
            if (bench && ok && misses == mixed && rows >= 2 && rows <= 4) {
                const double sep = time_us(split, 200), fus = time_us([&] { fused(false); }, 200);
                const double bytes = sizeof(float) * (n * W + n + rows * W + W);
                std::printf("bench moe_merge_combine T%d mixed: split %.3f us fused %.3f us %.1f effective GB/s\n",
                            rows, sep, fus, bytes / (fus * 1000.));
            }
        }
    }
    std::printf("moe_merge_combine split bits %s, FP64 max abs %.3e rel (floor 1e-2) %.3e\n",
                ok ? "matched" : "failed", max_abs, max_rel);
    cudaFree(warm), cudaFree(seq), cudaFree(tab), cudaFree(ids), cudaFree(out), cudaFree(ref), cudaFree(work);
    cudaFree(nm), cudaFree(wt), cudaFree(src), cudaFreeHost(h);
    return ok && max_rel < 1e-4;
}

}  // namespace basalt::models::mistral5::kernel_test
