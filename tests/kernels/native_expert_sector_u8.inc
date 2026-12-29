// Resident gateless sectors only. The split phases exchange signed Q8_1.
// Capturing them back to back retains the original two GPU launches.
void signed_sector_call(SpCall& c, const bk::NativeExpertLayout& l, cudaStream_t s) {
    const int old = bk::native_expert_phase();
    bk::native_expert_set_mode(-1, 1);
    c.call(l, s);
    bk::native_expert_set_mode(-1, 2);
    c.call(l, s);
    bk::native_expert_set_mode(-1, old);
}

struct SectorError {
    double abs = 0., rel = 0., sq = 0., den = 0.;
    void add(double a, double b) {
        const double error = std::fabs(a - b);
        abs = std::max(abs, error);
        if (b != 0.) rel = std::max(rel, error / std::fabs(b));
        sq += error * error;
        den += b * b;
    }
    void report(const char* label) const {
        std::printf("%s max abs %.9g, relative (nonzero) %.9g, relative L2 %.9g\n",
                    label, abs, rel, std::sqrt(sq / std::max(den, 1e-60)));
    }
};

bool sector_micro(SpCall& c, const bk::NativeExpertLayout& l, cudaStream_t s, int rows,
                  bool u8, const std::vector<float>& expected) {
    constexpr int calls = 16, replays = 8;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    const size_t bytes = expected.size() * sizeof(float);
    std::vector<float> got(expected.size());
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    for (int i = 0; i < calls; ++i) {
        if (u8) c.call(l, s);
        else signed_sector_call(c, l, s);
    }
    float ms = 0.f;
    bool ok = cudaStreamEndCapture(s, &graph) == cudaSuccess &&
              cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
              cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess &&
              cudaMemsetAsync(c.dout, 0xff, bytes, s) == cudaSuccess &&
              cudaGraphLaunch(exec, s) == cudaSuccess && cudaEventRecord(start, s) == cudaSuccess;
    for (int i = 0; ok && i < replays; ++i) ok = cudaGraphLaunch(exec, s) == cudaSuccess;
    ok = ok && cudaEventRecord(end, s) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
         cudaEventElapsedTime(&ms, start, end) == cudaSuccess && ms > 0.f &&
         cudaMemcpy(got.data(), c.dout, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         std::memcmp(got.data(), expected.data(), bytes) == 0;
    if (start) cudaEventDestroy(start);
    if (end) cudaEventDestroy(end);
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (ok) {
        const double us = ms * 1000. / (calls * replays);
        std::printf("warm sector up+ReLU2+down rows=%d experts=%d entries=%d %s %.4f us/call "
                    "%.1f logical GB/s %.4f dense-equivalent TFLOP/s\n", rows, c.G, c.E, u8 ? "u8" : "signed",
                    us, c.G * l.bytes / (1000. * us), 4. * c.E * c.GH * c.GF / (1.e6 * us));
    }
    return ok;
}

// Check each block against the separately generated signed bytes. A normal
// pair rounds the same normalized activation on two grids. The two half-code
// errors bound |127*q_u - 255*q_s| by 191, allowing one unit for FP32 rounding.
bool sector_codes(const uint8_t* block, const uint8_t* old, int token, double* deq) {
    float d;
    uint16_t bits;
    std::memcpy(&d, block, 4);
    std::memcpy(&bits, old, 2);
    const float prior = ggml_fp16_to_fp32(bits);
    if (!(d >= 0.f && d <= 256.f / 255.f) || !std::isfinite(prior)) return false;
    int largest = 0;
    for (int i = 0; i < 32; ++i) largest = std::max(largest, int(block[4 + i]));
    if (token == 4 && largest != 127) return false;   // half scale
    if ((token == 5 || token == 6) && largest != 255) return false;
    if (token == 7 && largest != 0) return false;
    if (!largest) return d == 0.f && prior == 0.f;
    if (largest == 127) {
        if (!(d > 0.f && d == prior && d <= 0x1p-22f)) return false;
    } else if (largest != 255 || d < 0x1p-23f ||
               std::fabs(double(d) * 255 / 127 - prior) > std::max(0x1.01p-25, 0.0005 * prior)) {
        return false;
    }
    for (int i = 0; i < 32; ++i) {
        const int q = block[4 + i], prev = old[4 + i];
        if (prev > 127 || std::abs(127 * q - largest * prev) > 192) return false;
        deq[i] = double(d) * q;
    }
    return true;
}

int check_unsigned_sectors(const SpExperts& X, const bk::NativeExpertLayout& l, cudaStream_t s) {
    constexpr int gh = 768, gf = 4096, nt = 32, stride = gf / 32 * 36;
    if (X.GH != gh || X.GF != gf || X.D.size() < 3 || bk::native_expert_phase() != 0) return 1;
    const auto* traits = ggml_get_type_traits(GGML_TYPE_MXFP4);
    std::vector<float> U[3], prior[3][nt];
    for (int g = 0; g < 3; ++g) {
        std::vector<uint8_t> raw(l.down_off);
        if (cudaMemcpy(raw.data(), reinterpret_cast<const void*>(X.rm[g]), raw.size(),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        U[g].resize(gf * gh);
        for (int i = 0; i < gf; ++i) traits->to_float(raw.data() + i * l.up_row, U[g].data() + i * gh, gh);
    }
    auto x = sp_tokens(nt, gh, {0.9f, 100.f, -6.f, 0.5f}, 11);
    // A constant first block contributes -bias to every up row. Hit both
    // ranges of the scale, saturation and an all-zero token.
    const float bias[] = {-0x1p-8f, -0x1p-7f, -512.f, 0.f};
    for (int t = 4; t < 8; ++t) {
        std::fill_n(x.data() + t * gh, gh, 0.f);
        std::fill_n(x.data() + t * gh, 32, bias[t - 4]);
    }
    double worst = 0.;
    int checked = 0;
    SectorError stored, full, orig, delta;
    for (int rows : {1, 2, 3, 4, 8, 16, 32}) {
        SpCall c(gh, gf, 10 * rows, 10 * rows, nt);
        c.tokens(x, s);
        const std::vector<int> n = {rows, std::max(1, rows - 1), 1};
        std::vector<int32_t> tok, dst;
        for (int count : n)
            for (int i = count - 1; i >= 0; --i) tok.push_back(i);
        c.plan(X, n, tok);
        for (int i = c.E - 1; i >= 0; --i) dst.push_back(i);
        if (cudaMemcpy(c.ddst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        const size_t bytes = size_t(c.E) * gh * sizeof(float);
        std::vector<float> a(c.E * gh), b(a.size()), tmp(a.size());
        std::vector<uint8_t> old(c.E * stride), packed(old.size()), probe(old.size());
        auto run = [&](bool chain, bool legacy, bool fused, std::vector<float>& y, std::vector<uint8_t>& h) {
            auto* scratch = static_cast<uint8_t*>(c.dscr) + 3 * c.fa();
            if (cudaMemsetAsync(c.dout, 0xff, bytes, s) != cudaSuccess ||
                cudaMemsetAsync(scratch, 0xff, h.size(), s) != cudaSuccess) return false;
            const bool dep = bk::native_grouped_set_dependents(chain);
            const bool prev = bk::native_grouped_set_relu2_fused(fused);
            if (legacy) signed_sector_call(c, l, s);
            else c.call(l, s);
            bk::native_grouped_set_relu2_fused(prev);
            bk::native_grouped_set_dependents(dep);
            return cudaStreamSynchronize(s) == cudaSuccess &&
                   cudaMemcpy(y.data(), c.dout, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                   cudaMemcpy(h.data(), scratch, h.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        if (!run(true, true, true, a, old) || !run(true, false, false, tmp, probe) ||
            std::memcmp(a.data(), tmp.data(), bytes) || old != probe ||
            !run(true, false, true, b, packed) || !run(false, false, true, tmp, probe) ||
            std::memcmp(b.data(), tmp.data(), bytes) || packed != probe) {
            std::printf("sector signed fallback or unsigned launch mismatch at width %d\n", rows);
            return 1;
        }
        for (int g = 0, e = 0; g < 3; ++g) {
            for (int j = 0; j < n[g]; ++j, ++e) {
                const int t = tok[e];
                const auto* y = b.data() + dst[e] * gh;
                auto& first = prior[g][t];
                if (!first.empty()) {
                    if (std::memcmp(first.data(), y, gh * sizeof(float))) {
                        std::printf("sector changed at width %d group %d entry %d token %d\n", rows, g, j, t);
                        return 1;
                    }
                    continue;
                }
                first.assign(y, y + gh);
                ++checked;
                std::vector<double> h(gf), unrounded(gf);
                for (int i = 0; i < gf; i += 32) {
                    const size_t off = e * stride + (i / 32) * 36;
                    if (!sector_codes(packed.data() + off, old.data() + off, t, h.data() + i)) {
                        std::printf("sector codes at width %d group %d token %d block %d\n", rows, g, t, i / 32);
                        return 1;
                    }
                }
                // Full reference starts before input quantization and uses
                // dequantized weights, double accumulation and double tanh.
                for (int i = 0; i < gf; ++i) {
                    double u = 0.;
                    for (int k = 0; k < gh; ++k) u += double(U[g][i * gh + k]) * x[t * gh + k];
                    const double r = 16. * std::tanh(std::max(0., u) / 16.);
                    unrounded[i] = r * r;
                }
                double peak = 0., err = 0.;
                for (int r = 0; r < gh; ++r) {
                    double ref = 0., fp = 0.;
                    for (int i = 0; i < gf; ++i) {
                        const double w = X.D[g][r * gf + i];
                        ref += w * h[i];
                        fp += w * unrounded[i];
                    }
                    const double original = a[dst[e] * gh + r];
                    if (!std::isfinite(y[r]) || !std::isfinite(original) || !std::isfinite(ref) || !std::isfinite(fp)) return 1;
                    peak = std::max(peak, std::fabs(ref));
                    err = std::max(err, std::fabs(y[r] - ref));
                    stored.add(y[r], ref);
                    full.add(y[r], fp);
                    orig.add(original, fp);
                    delta.add(y[r], original);
                }
                if (!peak && err) return 1;
                if (peak) worst = std::max(worst, err / peak);
            }
        }
        if (rows <= 4 || rows == 16) {
            for (bool u8 : {false, true, true, false})
                if (!sector_micro(c, l, s, rows, u8, u8 ? b : a)) return 1;
        }
    }
    stored.report("u8 vs FP64 down on stored activations");
    full.report("u8 vs FP64 full expert");
    orig.report("signed vs FP64 full expert");
    delta.report("u8 vs signed");
    std::printf("sector %d distinct expert/token pairs, stored max error / row peak %.9g\n", checked, worst);
    return checked != 64 || worst > 1e-5 || delta.abs == 0.;
}
