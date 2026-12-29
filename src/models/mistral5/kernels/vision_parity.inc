float f16(uint16_t bits) { return __half2float(__half_raw{bits}); }

struct VisionError {
    double abs = 0., rel = 0.;
    void add(uint16_t bits, double want) { compare(f16(bits), want); }
    void compare(double got, double want) {
        const double diff = std::fabs(got - want);
        if (!std::isfinite(diff)) throw std::runtime_error("non-finite vision value");
        abs = std::max(abs, diff);
        if (want != 0.) rel = std::max(rel, diff / std::fabs(want));
    }
    void check(const char* label, double limit) const {
        std::printf("%s vs FP64: max abs %.3e relative %.3e\n", label, abs, rel);
        expect(abs < limit, label);
    }
};

double vision_angle(int pos, int pair, float theta) {
    constexpr int D = kVisionHeadDim;
    const int m = pair < D / 4 ? 2 * pair : 2 * (pair - D / 4) + 1;
    return pos * std::pow((double) theta, -2.0 * m / D);
}

void check_vision_rope(const std::vector<float>& qkv, int gx, int gy, float theta, bool tiled,
                       const uint16_t* q, const uint16_t* k, const uint16_t* v) {
    constexpr int heads = 16, D = kVisionHeadDim, W = heads * D;
    const int n = gx * gy;
    VisionError rope;
    auto add = [&](uint16_t bits, double want) { rope.compare(tiled ? f16(bits) : bf16(bits), want); };
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < D / 2; ++j) {
            const double a = vision_angle(j < D / 4 ? r / gx : r % gx, j, theta);
            const double c = std::cos(a), s = std::sin(a);
            for (int h = 0; h < heads; ++h) {
                const size_t at = (tiled ? (size_t) h * n + r : (size_t) r * heads + h) * D + 2 * j;
                const float* x = qkv.data() + (size_t) r * 3 * W + h * D + 2 * j;
                add(q[at], x[0] * c - x[1] * s);
                add(q[at + 1], x[0] * s + x[1] * c);
                add(k[at], x[W] * c - x[W + 1] * s);
                add(k[at + 1], x[W] * s + x[W + 1] * c);
                add(v[at], x[2 * W]);
                add(v[at + 1], x[2 * W + 1]);
            }
        }
    rope.check(tiled ? "v_qkv_rope_f16" : "v_qkv_rope", tiled ? 0.0011 : 0.008);
}

void test_vision_rope_grid(int gx, int gy, float theta, const float* table, cudaStream_t st) {
    constexpr int heads = 16, D = kVisionHeadDim;
    const int n = gx * gy;
    const size_t count = (size_t) n * heads * D;
    const auto qkv = seeded_uniform(3 * count, -2, 2, 73);
    float* src = dev(qkv);
    uint16_t* q = zeros<uint16_t>(3 * count);
    if (!src || !q) throw std::runtime_error("vision rotation allocation");
    uint16_t *k = q + count, *v = k + count;
    if (n == 4) {
        bool rejected = false;
        try {
            v_qkv_rope(src, n, gx, heads, 64, theta, q, k, v, st, table);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(rejected, "a 128-wide table cannot serve 64-wide heads");
    }
    for (bool tiled : {false, true}) {
        auto rotate = [&](const float* tab, float base) {
            // Distinct initial bits catch missing writes in either path.
            if (cudaMemsetAsync(q, tab ? 0xff : 0, 3 * count * sizeof(*q), st) != cudaSuccess)
                throw std::runtime_error("vision rotation sentinel");
            if (tiled) v_qkv_rope_f16(src, n, gx, heads, base, q, k, v, st, tab);
            else v_qkv_rope(src, n, gx, heads, D, base, q, k, v, st, tab);
            if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("vision rotation");
            return host(q, 3 * count);
        };
        const auto direct = rotate(nullptr, theta), got = rotate(table, theta);
        size_t errors = 0;
        VisionError delta;
        for (size_t i = 0; i < got.size(); ++i)
            if (direct[i] != got[i]) {
                ++errors;
                delta.compare(tiled ? f16(got[i]) : bf16(got[i]), tiled ? f16(direct[i]) : bf16(direct[i]));
            }
        std::printf("vision %s %d x %d QKV vs direct: %zu/%zu different words, max abs %.3e relative %.3e\n",
                    tiled ? "FP16" : "BF16", gx, gy, errors, got.size(), delta.abs, delta.rel);
        expect(errors == 0, "vision table and direct rotation must be bitwise equal");
        check_vision_rope(qkv, gx, gy, theta, tiled, got.data(), got.data() + count, got.data() + 2 * count);
        // A supplied table must actually replace theta, even if the direct path would also be exact.
        if (n == 4) expect(rotate(table, 1.f) == got, "vision rotation reads the supplied table");
    }
    cudaFree(src);
    cudaFree(q);
}

void test_vision_rope_table(bool full) {
    constexpr int D = kVisionHeadDim;
    cudaStream_t st;
    if (cudaStreamCreate(&st) != cudaSuccess) throw std::runtime_error("vision rotation stream");
    for (int positions : {2, 110}) {
        const float theta = positions == 2 ? 5000.f : 10000.f;
        const size_t words = (size_t) positions * D;
        const std::vector<float> guard(words + 4, -3.f);
        float* raw = dev(guard);
        if (!raw) throw std::runtime_error("vision rotation table allocation");
        float* table = raw + 2;  // one aligned pair on either side
        bool rejected = false;
        try {
            v_rope_table(raw + 1, positions, theta, st);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(rejected, "vision rotation table requires pair alignment");
        v_rope_table(table, positions, theta, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("vision rotation table");
        const auto saved = host(raw, guard.size());
        expect(saved[0] == -3.f && saved[1] == -3.f && saved[words + 2] == -3.f && saved[words + 3] == -3.f,
               "vision rotation table guards");
        VisionError error;
        for (int p = 0; p < positions; ++p)
            for (int j = 0; j < D / 2; ++j) {
                const int at = 2 + p * D + 2 * j;
                const double a = vision_angle(p, j, theta);
                error.compare(saved[at], std::sin(a));
                error.compare(saved[at + 1], std::cos(a));
            }
        error.check("v_rope_table", 1.e-5);
        auto grid = [&](int gx, int gy) { test_vision_rope_grid(gx, gy, theta, table, st); };
        if (positions == 2) grid(2, 2);
        else {
            grid(110, 2);
            grid(2, 110);
            grid(62, 70);  // nearest legal grids below, at and above the precision switch
            grid(64, 68);
            grid(66, 66);
            if (full) grid(110, 110);
        }
        expect(host(raw, guard.size()) == saved, "vision rotation preserves the shared table and guards");
        cudaFree(raw);
    }
    cudaStreamDestroy(st);
}

void test_vision_attention(int gx, int gy, bool bench) {
    constexpr int heads = 16, D = kVisionHeadDim, W = heads * D;
    const int n = gx * gy;
    const size_t count = (size_t) n * W;
    auto qkv = seeded_uniform(count * 3, -2, 2, 61);
    std::fill_n(qkv.begin(), W, 0.f);   // a uniform row catches unmasked padding in the last tile
    float* src = dev(qkv);
    uint16_t *q = zeros<uint16_t>(count), *k = zeros<uint16_t>(count), *v = zeros<uint16_t>(count);
    uint16_t *out = zeros<uint16_t>(count);
    auto rotate = [&] { v_qkv_rope_f16(src, n, gx, heads, 10000.f, q, k, v, nullptr); };
    auto attend = [&] { v_attention(q, k, v, out, n, heads, 0, n, nullptr); };
    rotate();
    attend();
    const auto Q = host(q, count), K = host(k, count), V = host(v, count), y = host(out, count);
    expect(std::all_of(y.begin(), y.end(), [](uint16_t bits) { return (bits & 0x7c00u) != 0x7c00u; }),
           "v_attention finite in every FP16 row");
    check_vision_rope(qkv, gx, gy, 10000.f, true, Q.data(), K.data(), V.data());
    VisionError attn;
    // Compare every query in a short grid, and the tile boundaries and extremes in a large one.
    std::vector<double> scores(n);
    for (int r = 0; r < n; ++r) {
        if (n > 256 && r != 0 && r != 63 && r != 64 && r != n / 2 && r != n - 1) continue;
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t) h * n * D;
            for (int t = 0; t < n; ++t) {
                double dot = 0.;
                for (int i = 0; i < D; ++i) dot += (double) f16(Q[base + r * D + i]) * f16(K[base + t * D + i]);
                scores[t] = dot / std::sqrt((double) D);
            }
            const double mx = *std::max_element(scores.begin(), scores.end());
            double sum = 0., acc[D] = {};
            for (int t = 0; t < n; ++t) {
                const double p = std::exp(scores[t] - mx);
                sum += p;
                for (int i = 0; i < D; ++i) acc[i] += p * f16(V[base + t * D + i]);
            }
            for (int i = 0; i < D; ++i) attn.add(y[(size_t) r * W + h * D + i], acc[i] / sum);
        }
    }
    attn.check("v_attention", 0.0015);
    // Keep the entire key set. Move a query to another warp and test a partial first and last query tile.
    for (int begin : {1, n / 2, n - 1}) {
        const int end = std::min(n, begin + 65);
        // begin >= 1 leaves room for a sentinel row immediately after the packed output.
        const size_t used = (size_t) (end - begin) * W;
        if (cudaMemset(out, 0xff, (used + W) * sizeof(*out)) != cudaSuccess)
            throw std::runtime_error("v_attention output sentinel");
        v_attention(q, k, v, out, n, heads, begin, end, nullptr);
        const auto part = host(out, used + W);
        expect(std::equal(part.begin(), part.begin() + used, y.begin() + (size_t) begin * W), "v_attention query window");
        expect(std::all_of(part.begin() + used, part.end(), [](uint16_t bits) { return bits == 0xffffu; }),
               "v_attention writes only requested rows");
    }
    if (bench) {
        const double rotation = time_us(rotate), attention = time_us(attend, 5);
        std::printf("v_qkv_rope_f16 n=%d: %.2f us %.2f GB/s\n", n, rotation, 18. * count / rotation / 1e3);
        std::printf("v_attention n=%d: %.2f us %.2f TFLOP/s\n", n, attention, 4. * W * n * n / attention / 1e6);
    }
    // Change the head stride, keeping the patch coordinates of the first rows.
    const int prefix = std::min(n / 2, 65);
    v_qkv_rope_f16(src, prefix, gx, heads, 10000.f, q, k, v, nullptr);
    auto same = [&](const uint16_t* ptr, const std::vector<uint16_t>& full) {
        const auto part = host(ptr, prefix * W);
        for (int h = 0; h < heads; ++h) {
            const auto first = part.begin() + h * prefix * D;
            if (!std::equal(first, first + prefix * D, full.begin() + h * n * D)) return false;
        }
        return true;
    };
    expect(same(q, Q) && same(k, K) && same(v, V), "v_qkv_rope_f16 head stride");
    for (void* p : {(void*) src, (void*) q, (void*) k, (void*) v, (void*) out}) cudaFree(p);
}

void test_vision_products(bool bench) {
    constexpr int rows = 68, width = 2048, ff = 6144, dim = 3072;
    const auto x = seeded_uniform(rows * width, -2, 2, 62), w = seeded_uniform(width, -1, 1, 63);
    const auto gu = seeded_uniform(rows * 2 * ff, -4, 4, 64), a = seeded_uniform(rows * dim, -3, 3, 65);
    float *dx = dev(x), *dw = dev(w), *dg = dev(gu), *da = dev(a);
    uint16_t* out = zeros<uint16_t>(rows * ff);
    auto norm = [&](int n, int r) { v_rms_f16(dx + r * width, dw, n, width, 1e-5f, out, nullptr); };
    auto gate = [&](int n, int r) { v_swiglu_f16(dg + r * 2 * ff, n, ff, out, nullptr); };
    auto gelu = [&](int n, int r) { v_gelu_f16(da + r * dim, n * dim, out, nullptr); };
    auto product = [&](const char* label, auto run, int cols, int bytes) {
        run(rows, 0);
        const auto all = host(out, rows * cols);
        for (int r : {1, 31, rows - 1}) {
            run(1, r);
            const auto one = host(out, cols);
            expect(std::equal(one.begin(), one.end(), all.begin() + r * cols), label);
        }
        if (bench) {
            const double us = time_us([&] { run(rows, 0); });
            std::printf("%s: %.2f us %.2f GB/s\n", label, us, bytes / us / 1e3);
        }
        return all;
    };
    const auto y = product("v_rms_f16", norm, width, (6 * rows + 4) * width);
    const auto z = product("v_swiglu_f16", gate, ff, 10 * rows * ff);
    // Dense document pages can drive the last layer past the finite FP16 range in either direction.
    std::vector<float> page(2 * ff, 256.f);
    page[ff] = 263.f;
    page[ff + 1] = -263.f;
    auto* large = dev(page);
    v_swiglu_f16(large, 1, ff, out, nullptr);
    const auto high = host(out, 2);
    expect(f16(high[0]) * kVisionSwiGluDivisor == 67328.f && f16(high[1]) * kVisionSwiGluDivisor == -67328.f,
           "vision SwiGLU document range");
    cudaFree(large);
    const auto g = product("v_gelu_f16", gelu, dim, 6 * rows * dim);
    VisionError yn, zn, gn;
    for (int r = 0; r < rows; ++r) {
        double ss = 0.;
        for (int i = 0; i < width; ++i) ss += (double) x[r * width + i] * x[r * width + i];
        for (int i = 0; i < width; ++i) yn.add(y[r * width + i], x[r * width + i] / std::sqrt(ss / width + 1e-5) * w[i]);
        for (int i = 0; i < ff; ++i) {
            const double u = gu[r * 2 * ff + i];
            zn.add(z[r * ff + i], u * sig(u) * gu[r * 2 * ff + ff + i] / kVisionSwiGluDivisor);
        }
        for (int i = 0; i < dim; ++i) {
            const double u = a[r * dim + i];
            gn.add(g[r * dim + i], 0.5 * u * (1. + std::tanh(0.7978845608028654 * (u + 0.044715 * u * u * u))));
        }
    }
    yn.check("v_rms_f16", 0.0006);
    zn.check("v_swiglu_f16", 0.004 / kVisionSwiGluDivisor);
    gn.check("v_gelu_f16", 0.0011);
    for (void* p : {(void*) dx, (void*) dw, (void*) dg, (void*) da, (void*) out}) cudaFree(p);
}

void test_vision_scale_transfer() {
    // Each realizable scale gets every finite input magnitude it can accept,
    // both signs, odd tail, misaligned subspan and guard words.
    size_t values = 0;
    for (int shift = -112; shift <= 24; ++shift) {
        const int peak = ((142 - shift) << 7) + 127;
        std::vector<uint16_t> v = {0xabcd};
        for (int m = 0; m <= peak; ++m) {
            v.push_back((uint16_t) m);
            v.push_back((uint16_t) (m | 0x8000));
        }
        v.push_back(0);
        v.push_back(0x5678);
        const size_t n = v.size() - 2;
        float scale = 0;
        auto* data = dev(v);
        v_stage_weights(data + 1, n, shift, nullptr);
        expect(stage_vision_weights(v.data() + 1, n, scale) && scale == std::ldexp(1.f, -shift),
               "vision weight shift");
        expect(host(data, v.size()) == v, "vision matrix upload differs from host staging");
        cudaFree(data);
        values += n;
    }
    {
        constexpr size_t n = 4096u * 256u + 3u;
        std::vector<uint16_t> v(n + 2, 0x3f80);
        v.front() = 0x1234;
        v[n - 2] = 0x8000;
        v[n - 1] = 0x2cc0;
        v[n] = 0xc044;
        v.back() = 0x5678;
        auto* data = dev(v);
        float scale = 0;
        v_stage_weights(data + 1, n, 14, nullptr);
        expect(stage_vision_weights(v.data() + 1, n, scale) && scale == std::ldexp(1.f, -14),
               "vision grid-stride tail peak");
        expect(host(data, v.size()) == v, "vision grid-stride conversion and guards");
        cudaFree(data);
        values += n;
    }
    std::printf("vision weight staging: %zu exact values across 137 scales\n", values);
}

void test_vision(bool bench) {
    test_vision_bf16();
    test_vision_rope_table(bench);
    test_vision_scale_transfer();
    test_vision_products(bench);
    test_vision_attention(2, 2, false);
    test_vision_attention(10, 6, false);
    test_vision_attention(8, 8, false);
    test_vision_attention(34, 2, bench);
    test_vision_attention(16, 18, bench);
    if (bench) test_vision_attention(110, 110, true);
}
