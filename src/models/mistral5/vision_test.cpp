// src/models/mistral5/vision_test.cpp - a picture's plan and preprocessing against mistral_common 1.13.1's ImageEncoder
// (its cell grid, its block of tokens, and the processed array's sums and three sampled values) for three synthetic
// pictures: one upscaled to its cells, one within the limit, one shrunk to 1,540 pixels; and the encoder's
// weight conversion and metadata-only stage over a synthetic pack (no readable fd, no CUDA device).
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"
#include "models/mistral5/vision_reader.hpp"
#include "models/mistral5/vision_scale.hpp"
#include "basalt/platform/file_cache.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

basalt::vision::Image synth(int w, int h) {
    basalt::vision::Image im;
    im.w = w;
    im.h = h;
    im.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = im.rgb.data() + ((size_t) y * w + x) * 3;
            p[0] = (uint8_t) ((x * 7 + y * 3) % 256);
            p[1] = (uint8_t) ((x * x + 5 * y) % 256);
            p[2] = (uint8_t) (((x ^ y) * 11) % 256);
        }
    return im;
}

struct Want {
    int w, h, ph, pw, tokens;
    double sum, abs, s0, s1, s2;
};

void add_tensor(Pack& pack, const std::string& name, int type, uint64_t bytes) {
    TensorRef t;
    t.name = name;
    t.type = type;
    t.bytes = bytes;
    t.offset = 0;
    pack.tensors[name] = t;
}

Pack synth_pack(int layers, bool nano = false) {
    Pack pack;
    Geometry& g = pack.geo;
    g.n_embd = nano ? 3072 : 256;
    g.v_layers = layers;
    g.v_width = nano ? 2048 : 256;
    g.v_ff = nano ? 6144 : 512;
    g.v_heads = nano ? 16 : 2;
    g.v_patch = 14;
    g.v_image = 1540;
    g.v_merge = 2;
    g.v_theta = 10000.f;
    g.rms_eps = 1e-5f;
    const uint64_t W = g.v_width, F = g.v_ff, E = g.n_embd, pp = 3 * 14 * 14;
    add_tensor(pack, "v.patch_embd", kTypeBF16, W * pp * 2);
    add_tensor(pack, "v.ln_pre", kTypeF32, W * 4);
    add_tensor(pack, "v.pre_proj_norm", kTypeF32, W * 4);
    add_tensor(pack, "v.merger", kTypeBF16, W * W * 4 * 2);
    add_tensor(pack, "v.adapter_in", kTypeBF16, E * W * 2);
    add_tensor(pack, "v.adapter_out", kTypeBF16, E * E * 2);
    for (int l = 0; l < layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        add_tensor(pack, b + "attn_qkv", kTypeBF16, 3 * W * W * 2);
        add_tensor(pack, b + "attn_out", kTypeBF16, W * W * 2);
        add_tensor(pack, b + "ffn_gate_up", kTypeBF16, 2 * F * W * 2);
        add_tensor(pack, b + "ffn_down", kTypeBF16, W * F * 2);
        add_tensor(pack, b + "attn_norm", kTypeF32, W * 4);
        add_tensor(pack, b + "ffn_norm", kTypeF32, W * 4);
    }
    return pack;
}

// Check both signs of every finite BF16 value against the midpoints of adjacent FP16 values in double.
bool all_finite_weights() {
    constexpr unsigned n = 0x7f80;
    std::vector<uint16_t> w(2 * n);
    for (unsigned i = 0; i < n; ++i) {
        w[2 * i] = (uint16_t) i;
        w[2 * i + 1] = (uint16_t) (i | 0x8000u);
    }
    float scale = 0.f;
    if (!stage_vision_weights(w.data(), w.size(), scale) || scale != std::ldexp(1.f, 112)) return false;
    auto fp16 = [](int h) {
        return h < 1024 ? std::ldexp((double) h, -24) : std::ldexp(1024. + (h & 1023), (h >> 10) - 25);
    };
    int h = 0;
    for (unsigned i = 0; i < n; ++i) {
        const double bf = i < 128 ? std::ldexp((double) i, -133) : std::ldexp(128. + (i & 127), (int) (i >> 7) - 134);
        const double x = bf / scale;
        while (h < 0x7bff) {
            const double mid = (fp16(h) + fp16(h + 1)) * 0.5;
            if (x < mid || (x == mid && !(h & 1))) break;
            ++h;
        }
        if (w[2 * i] != h || w[2 * i + 1] != (h | 0x8000)) return false;
    }
    return true;
}

int weight_cases() {
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    std::vector<uint16_t> w = {0, 0x8000, 0x2c00, 0xac80, 0x2cc0, 0x3f80, 0xbf80, 0x4044};
    const std::vector<uint16_t> want = {0, 0x8000, 0, 0x8001, 2, 0x7400, 0xf400, 0x7a20};
    float scale = 0.f;
    require(stage_vision_weights(w.data(), w.size(), scale) && scale == std::ldexp(1.f, -14) && w == want,
            "signed zeros, halfway rounding and normal weights");
    uint16_t peak = 0xff7f;
    require(stage_vision_weights(&peak, 1, scale) && scale == std::ldexp(1.f, 112) && peak == 0xfbf8,
            "largest finite BF16 magnitude remains finite");
    uint16_t tiny = 0x3380;
    require(stage_vision_weights(&tiny, 1, scale) && scale == std::ldexp(1.f, -24) && tiny == 0x3c00,
            "small weights use the maximum shift");
    std::vector<uint16_t> mixed(2051, 0x3f80), converted(2051, 0x7400);
    mixed[7] = 0xbf80;
    converted[7] = 0xf400;
    mixed[1200] = 0x2cc0;
    converted[1200] = 2;
    mixed.back() = 0x4044;
    converted.back() = 0x7a20;
    require(stage_vision_weights(mixed.data(), mixed.size(), scale) && scale == std::ldexp(1.f, -14) &&
                mixed == converted, "a peak in the tail sets one scale for the whole group");
    require(all_finite_weights(), "all finite BF16 weights match the FP16 midpoint reference");
    constexpr uint16_t invalid[] = {0x7f80, 0xff80, 0x7fc0, 0xff81};
    for (uint16_t bad : invalid) {
        std::vector<uint16_t> group(1025, 0x3f80);
        group.back() = bad;
        const auto original = group;
        scale = 1.f;
        require(!stage_vision_weights(group.data(), group.size(), scale) && group == original && scale == 1.f,
                "a nonfinite tail leaves the group and scale unchanged");
    }
    uint16_t unit = 0x3f80;
    scale = 1.f;
    require(!stage_vision_weights(nullptr, 1, scale) && !stage_vision_weights(&unit, 0, scale) &&
                !stage_vision_weights(&unit, SIZE_MAX, scale) && unit == 0x3f80 && scale == 1.f,
            "invalid weight spans rejected before access");
    return fail;
}

// Exercise the three real upload lengths with one host slot and a small synthetic file.
// Reuse source bytes at odd, non-monotonic offsets. No two destination ranges overlap.
int layer_cases(VisionReader& reader, const std::vector<uint8_t>& data) {
    struct Span { uint64_t offset, bytes, dst; };
    using Spans = std::vector<Span>;
    constexpr uint64_t mb = 1ull << 20, chunk = 35 * mb, qkv = 16384, size = qkv + 104 * mb;
    const Spans spans{{31, qkv, 0}, {17, 24 * mb, qkv}, {9, 8 * mb, qkv + 24 * mb},
                      {23, 24 * mb, qkv + 32 * mb}, {5, 24 * mb, qkv + 56 * mb}, {39, 24 * mb, qkv + 80 * mb}};
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    require(reader.supports_ring() && VisionReader::layer_fits(spans, size) &&
                VisionReader::layer_fits(Spans{{1, size, 0}}, size), "dense and coalesced layer descriptors");
    const Spans gap{{1, 4, 0}, {7, 2, 6}}, overlap{{1, 4, 0}, {7, 6, 2}};
    require(!VisionReader::layer_fits(gap, 8) && !VisionReader::layer_fits(overlap, 8) &&
                !VisionReader::layer_fits(Spans{{1, 3, 0}, {4, 5, 3}}, 8) &&
                !VisionReader::layer_fits(Spans{{UINT64_MAX - 1, 8, 0}}, 8) &&
                !VisionReader::layer_fits(spans, size + 2), "reject gaps, overlap, split words, wrap and absent tail");
    std::vector<uint16_t> bank(chunk / 2 + 2, 0xffff);
    auto* w = bank.data() + 1;
    auto* dst = reinterpret_cast<uint8_t*>(w);
    require(!reader.read_layer(dst, gap, 0, 4, 8) && !reader.read_layer(dst, overlap, 0, 8, 8) &&
                !reader.read_layer(dst, spans, size - 2, 4, size) &&
                !reader.read_layer(dst, spans, UINT64_MAX - 1, 8, size) &&
                !reader.read_layer(dst, spans, 1, 2, size) && !reader.read_layer(dst, spans, 0, 1, size) &&
                !reader.read_layer(nullptr, spans, 0, chunk, size) && w[0] == 0xffff, "check full layout before writing");
    const Spans broken{{1, 24 * mb, 0}, {data.size() - 1, chunk - 24 * mb, 24 * mb}};
    require(!reader.read_layer(dst, broken, 0, chunk, chunk), "short helper range fails the chunk before reuse");
    uint16_t peak = 0;
    for (uint64_t begin = 0; begin < size; begin += chunk) {
        const uint64_t bytes = std::min(chunk, size - begin);
        w[bytes / 2] = 0xffff;
        bool same = reader.read_layer(dst, spans, begin, bytes, size);
        uint64_t pos = 0;
        for (const auto& sp : spans) {
            const uint64_t skip = begin > sp.dst ? std::min(begin - sp.dst, sp.bytes) : 0;
            const uint64_t n = std::min(bytes - pos, sp.bytes - skip);
            if (n && std::memcmp(dst + pos, data.data() + sp.offset + skip, n)) same = false;
            pos += n;
        }
        require(same && pos == bytes && bank.front() == 0xffff && w[bytes / 2] == 0xffff,
                "partial layer restored in destination order with intact guards");
        std::fill_n(w, bytes / 2, uint16_t(0x8000));
        if (!begin) std::fill_n(w, qkv / 2, uint16_t(0xffff));   // both FP32 norms are out of range
        const uint16_t value = begin == chunk ? 0x4555 : 0x3f80;
        w[begin == chunk ? 0 : bytes / 2 - 1] = (uint16_t) (value | 0x8000);
        const auto part = reader.peak_layer(dst, begin, bytes, qkv, size);
        require(part == value, "signed magnitude covers the first or last projection word");
        peak = std::max(peak, part);
    }
    require(peak == 0x4555, "the middle chunk controls the whole layer scale");
    w[0] = 0xff80;
    w[1] = 0x4000;
    w[2] = 0x7fc1;
    require(reader.peak_layer(dst, 0, 6, 2, 4) == 0x4000 &&
                reader.peak_layer(dst, 0, 2, 2, 6) == 0 && reader.peak_layer(dst, 6, 2, 2, 6) == 0 &&
                reader.peak_layer(dst, 2, 6, 2, 8) == 0x7fc1, "half-open endpoints and nonfinite projection");
    require(reader.peak_layer(dst, UINT64_MAX - 1, 4, 0, 2) == 0x7f80 &&
                reader.peak_layer(dst, 0, 4, 1, 4) == 0x7f80 && reader.peak_layer(dst + 1, 0, 4, 0, 4) == 0x7f80,
            "bad peak offsets fail before access");
    return fail;
}

int reader_cases() {
    using namespace basalt::platform;
    const std::string path = temp_dir() + "/basalt-vision-" + std::to_string(process_id()) + ".bin";
    std::vector<uint8_t> data((32u << 20) + 193);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 37 + i / 257);
    const int out = open_write_utf8(path);
    if (out < 0) return 1;
    const bool written = pwrite_all(out, data.data(), data.size(), 0);
    close_fd(out);
    const int fd = written ? open_fd_utf8(path) : -1;
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    if (fd >= 0) {
        std::vector<uint8_t> dst(data.size() + 2, 0x5a);
        {
            VisionReader reader(fd);
            require(!reader.supports_ring(), "the direct reader keeps its whole-layer path");
            const size_t n = data.size() - 31;
            require(reader.read(dst.data() + 1, n, 31) && dst[0] == 0x5a && dst[n + 1] == 0x5a &&
                    std::equal(data.begin() + 31, data.end(), dst.begin() + 1), "unaligned multi-chunk read through EOF");
            require(!reader.read(dst.data(), 128, data.size() - 127), "truncated tensor is rejected");
            require(!reader.read(dst.data(), 10, UINT64_MAX - 5), "offset overflow is rejected");
            require(reader.read(dst.data(), 61, 4095) && std::equal(data.begin() + 4095, data.begin() + 4156, dst.begin()),
                    "an independent span after a short read succeeds");
        }
        require(!file_range_cached(-1, 0, 1) && !file_range_cached(fd, 1, 0) &&
                    !file_range_cached(fd, data.size() - 1, 2) && !file_range_cached(fd, UINT64_MAX - 1, 4),
                "unknown and out-of-file ranges stay serial");
        require(!VisionReader::cached(fd, 4096), "small layers stay serial");
        if (auto cached = VisionReader::cached(fd, data.size())) {
            fail += layer_cases(*cached, data);
            const auto exact = [&](size_t n, size_t off) {
                std::fill(dst.begin(), dst.end(), 0x5a);
                return cached->read(dst.data() + 1, n, off) && dst.front() == 0x5a && dst[n + 1] == 0x5a &&
                       std::equal(data.begin() + off, data.begin() + off + n, dst.begin() + 1);
            };
            require(exact(data.size() - 31, 31), "cached unaligned span through EOF");

            // One extra half-word on either side makes a misaligned but valid matrix.
            // A scan into its guards would turn a finite result into a NaN magnitude.
            constexpr size_t part = (8u << 20) / sizeof(uint16_t);
            constexpr size_t words = 4 * part + 29;
            std::vector<uint16_t> bank(words + 2, 0x8000);
            bank.front() = bank.back() = 0x7fff;
            uint16_t* w = bank.data() + 1;
            auto peak_at = [&](size_t n, size_t pos, uint16_t bits) {
                w[pos] = bits;
                const auto peak = cached->peak(w, n);
                const bool ok = peak == (bits & 0x7fffu) && peak == vision_weight_peak(w, n) && w[pos] == bits;
                w[pos] = 0x8000;
                return ok;
            };
            require(cached->peak(nullptr, 1) == 0x7f80 && cached->peak(w, 0) == 0x7f80 &&
                        cached->peak(w, SIZE_MAX) == 0x7f80, "invalid peak ranges rejected before dispatch");
            require(peak_at(3, 2, 0x8001) && peak_at(2 * part + 3, 2 * part + 2, 0xff7f),
                    "serial and two-way peaks include the exact tail");
            require(peak_at(words, 0, 0x3f80) && peak_at(words, part, 0xc040) &&
                        peak_at(words, 2 * part, 0x7f7f) && peak_at(words, 3 * part, 0x8080) &&
                        peak_at(words, words - 1, 0xff7f), "each range contributes its unsigned magnitude");
            require(peak_at(words, 0, 0xff80) && peak_at(words, words - 1, 0xffc1) &&
                        cached->peak(w, words) == 0, "nonfinite ranges drain before reusing the bank");
            require(bank.front() == 0x7fff && bank.back() == 0x7fff &&
                        std::all_of(w, w + words, [](uint16_t x) { return x == 0x8000; }),
                    "the peak scan leaves source bytes and guards unchanged");
            require(!cached->read(dst.data() + 1, data.size(), 1), "short last range fails the whole read");
            require(peak_at(words, part - 1, 0xbeef), "a failed read leaves all peak helpers available");
            require(exact((16u << 20) + 3, 4097), "cached shorter span after a short read");
            require(!cached->read(dst.data(), data.size(), data.size()), "all ranges at EOF fail");
            require(!cached->read(dst.data(), data.size(), UINT64_MAX - 31), "cached offset overflow");
            require(exact(71, 4095) && exact(data.size(), 0), "serial tail and full reuse after failure");
        } else {
            std::printf("skip cached read helpers unavailable\n");
        }
        require(pread_all(fd, dst.data(), 1, 1) && dst[0] == data[1], "reader leaves the pack open");
        close_fd(fd);
    } else {
        fail = 1;
    }
    remove_file(path);
    return fail;
}

int stage_metadata_cases() {
    int fail = 0;
    auto require = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
        fail += !ok;
    };
    const Pack pack = synth_pack(2);
    // stage with fd = -1 succeeds only if it reads no weight bytes and needs no CUDA device
    ImageEncoder enc;
    std::string err;
    require(enc.stage(pack, -1, /*stream=*/true, err), "metadata-only stage succeeds with no readable fd");
    require(err.empty(), "stage leaves err empty on success");
    require(enc.staged(), "staged after metadata stage");
    require(enc.weights_bytes() == 4016128, "weights_bytes counts aligned globals + 2 layers");
    require(enc.region_bytes() > 0, "region_bytes computes the device carve");
    require(!enc.region_bytes({INT_MAX, 1}), "overflowing grid rejected before sizing");
    auto reject = [&](int Geometry::*field, int value, const char* what) {
        Pack p = pack;
        p.geo.*field = value;
        ImageEncoder image;
        std::string error;
        const bool ok = image.stage(p, -1, /*stream=*/true, error);
        require(!ok && !image.staged() && !error.empty() && error.find("v.") == std::string::npos, what);
    };
    reject(&Geometry::v_heads, 4, "head width mismatch rejected before tensor lookup");
    reject(&Geometry::v_image, INT_MAX, "overflowing image size rejected");
    reject(&Geometry::v_ff, 0, "zero feed-forward width rejected");
    reject(&Geometry::v_ff, -1, "negative feed-forward width rejected");
    reject(&Geometry::v_ff, INT_MAX, "overflowing paired feed-forward width rejected");
    reject(&Geometry::n_embd, 4 * pack.geo.v_width + 1, "adapter output wider than its workspace rejected");
    reject(&Geometry::v_patch, 7, "unsupported patch size rejected");
    Geometry huge = pack.geo;
    huge.v_layers = INT_MAX;
    huge.v_ff = INT_MAX / 2;
    require(!ImageEncoder::staged_bytes(huge), "overflowing total weight bytes rejected");
    {
        // Metadata only. Check the device carve at Nano geometry without allocating the weights.
        const Pack full = synth_pack(30, true);
        ImageEncoder image;
        std::string e;
        require(image.stage(full, -1, /*stream=*/true, e), "Nano streaming metadata");
        require(image.region_bytes(plan_image(1280, 720, 1540)) == 556679168, "landscape device bytes");
        require(image.region_bytes(plan_image(1024, 1024, 1540)) == 590692352, "square device bytes");
        require(image.region_bytes(plan_image(512, 512, 1540)) == 392511488, "small device bytes");
        require(image.region_bytes(plan_image(1540, 1540, 1540)) == image.region_bytes() &&
                    image.region_bytes() == 916275200, "largest image keeps the original cap");
        require(!image.region_bytes({0, 55}) && !image.region_bytes({55, 56}), "invalid grid rejected");
        ImageEncoder::PreparedImage pics[ImageEncoder::group_limit()]{};
        require(image.group_cells() == 3025 && enc.group_cells() == 0, "only reusable pixel buffers can be grouped");
        // A one-row uncompressed 24-bit BMP, width 29, requires two cells.
        std::vector<uint8_t> bmp(54 + 88, 0);
        bmp[0] = 'B'; bmp[1] = 'M'; bmp[2] = (uint8_t) bmp.size(); bmp[10] = 54;
        bmp[14] = 40; bmp[18] = 29; bmp[22] = 1; bmp[26] = 1; bmp[28] = 24;
        using Result = ImageEncoder::Preparation;
        ImageEncoder::PreparedImage deferred;
        deferred.reuse = true;
        require(image.prepare_bounded(bmp.data(), bmp.size(), deferred, 1, e) == Result::Deferred &&
                    deferred.planar.empty() && deferred.planar.capacity() == 0, "defer before preparing pixels");
        require(image.prepare_bounded(bmp.data(), bmp.size(), deferred, 2, e) == Result::Ready &&
                    deferred.plan.cols == 2 && deferred.plan.rows == 1 && deferred.planar.size() == 2 * 28 * 28 * 3,
                "admit a deferred image at the exact boundary");
        require(image.prepare_bounded(bmp.data(), 2, deferred, 1, e) == Result::Invalid,
                "a malformed image does not become a deferred image");
        e.clear();
        require(!image.group_room(nullptr, 1) && !image.group_room(pics, 0) &&
                    !image.group_room(pics, ImageEncoder::group_limit() + 1), "invalid group count");
        for (auto& p : pics) p.plan = {19, 19};
        require(image.group_room(pics, 8) == 475316224, "eight small grids fit with both weight banks");
        for (int i = 0; i < 3; ++i) pics[i].plan = {55, 55};
        require(image.group_room(pics, 2) == image.region_bytes(), "two full images share one bank within the cap");
        require(!image.group_room(pics, 3), "split a third full image");
        pics[1].plan = {1, 56};
        require(!image.group_room(pics, 2), "reject a tall thin grid before sizing");
        pics[0].plan = {26, 43};
        pics[1].plan = {1, 1};
        pics[2].plan = {34, 10};
        const auto bytes = image.region_bytes(pics[0].plan) + 341ull * 4 * 2048 * sizeof(float);
        require(image.group_room(pics, 3) == bytes, "charge the smaller pictures' full residuals");
        std::swap(pics[0], pics[2]);
        require(image.group_room(pics, 3) == bytes, "workspace size is independent of picture order");
        // Mixed precision still budgets the complete residual, including the pictures below the cutoff.
        pics[0].plan = plan_image(31 * 28, 35 * 28, 1540);
        pics[1].plan = plan_image(32 * 28, 34 * 28, 1540);
        pics[2].plan = plan_image(33 * 28, 33 * 28, 1540);
        const auto mixed = image.region_bytes(pics[2].plan) + (1085ull + 1088) * 4 * 2048 * sizeof(float);
        require(image.group_room(pics, 3) == mixed, "charge both sides of the tiled threshold");
    }
    // a 1-layer pack also stages structurally
    {
        Pack one = synth_pack(1);
        ImageEncoder e;
        std::string er;
        require(e.stage(one, -1, /*stream=*/true, er), "one-layer pack stages structurally");
        require(e.staged(), "staged after a one-layer metadata stage");
        require(e.weights_bytes() == 2703360, "weights_bytes of a one-layer pack is globals + one layer");
    }
    // missing tensor, wrong type, wrong byte count each fail naming the tensor
    {
        Pack p = pack;
        p.tensors.erase("v.merger");
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.merger") != std::string::npos,
                "missing tensor fails naming v.merger");
    }
    {
        Pack p = pack;
        p.tensors["v.ln_pre"].type = kTypeBF16;
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.ln_pre") != std::string::npos,
                "wrong type fails naming v.ln_pre");
    }
    {
        Pack p = pack;
        p.tensors["v.blk.1.ffn_down"].bytes -= 2;
        ImageEncoder e;
        std::string er;
        const bool ok = e.stage(p, -1, /*stream=*/true, er);
        require(!ok && !e.staged() && er.find("v.blk.1.ffn_down") != std::string::npos,
                "wrong byte count fails naming v.blk.1.ffn_down");
    }
    return fail;
}

}  // namespace

int main() {
    // python: ImageEncoder(ImageConfig(14, 1540, spatial_merge_size=2), ...)(ImageChunk(image=PIL synth(w, h)))
    const Want wants[] = {
        {61, 37, 56, 84, 8, 2087.954102, 11963.003900, -1.803921, 1.271495, -1.560959},
        {900, 300, 308, 924, 374, 159636.004689, 762272.083145, -1.793648, 0.111563, -0.686893},
        {2000, 1000, 784, 1540, 1568, 678059.727529, 3233894.769391, -1.776178, 0.143664, 1.164397},
    };
    int fail = 0;
    for (const Want& t : wants) {
        const ImagePlan p = plan_image(t.w, t.h, 1540);
        std::vector<float> img;
        preprocess(synth(t.w, t.h), p, img);
        const int H = p.h(), W = p.w();
        double sum = 0, abs = 0;
        for (float v : img) {
            sum += v;
            abs += std::fabs(v);
        }
        const double s0 = img[0], s1 = img[(size_t) H * W + (size_t) (H / 2) * W + W / 3], s2 = img[(size_t) 3 * H * W - 1];
        const bool ok = H == t.ph && W == t.pw && p.block_rows() == t.tokens && img.size() == (size_t) 3 * H * W &&
                        std::fabs(abs - t.abs) < 1e-4 * t.abs && std::fabs(sum - t.sum) < 1e-4 * t.abs &&
                        std::fabs(s0 - t.s0) < 2e-3 && std::fabs(s1 - t.s1) < 2e-3 && std::fabs(s2 - t.s2) < 2e-3;
        std::printf("%s %dx%d: %dx%d, %d rows, sum %.4f (want %.4f), abs %.4f (want %.4f), samples %.5f %.5f %.5f\n",
                    ok ? "ok" : "FAIL", t.w, t.h, W, H, p.block_rows(), sum, t.sum, abs, t.abs, s0, s1, s2);
        fail += !ok;
    }
    // Verify shared planner/loader decision for full-pin vs. 2-layer streaming ring.
    {
        const Geometry g = synth_pack(30, true).geo;
        const uint64_t full = ImageEncoder::staged_bytes_full(g);
        const uint64_t ring = ImageEncoder::staged_bytes_ring(g);
        const uint64_t kGiB = 1ull << 30;

        basalt::platform::HostMemory ample;
        ample.host_available = ample.host_pinnable = 16 * kGiB;
        ample.cgroup_available = ample.cgroup_limit = 16 * kGiB;
        ample.available = ample.pinnable = 16 * kGiB;
        const bool ok_ample = ImageEncoder::can_pin_all(g, ample, 4 * kGiB) &&
                              ImageEncoder::staged_bytes(g, ample, 4 * kGiB) == full;

        basalt::platform::HostMemory tight_leaf;
        tight_leaf.host_available = tight_leaf.host_pinnable = 16 * kGiB;
        tight_leaf.cgroup_available = tight_leaf.cgroup_limit = 1 * kGiB;
        tight_leaf.available = tight_leaf.pinnable = 1 * kGiB;
        const bool ok_leaf = !ImageEncoder::can_pin_all(g, tight_leaf, 0) &&
                             ImageEncoder::staged_bytes(g, tight_leaf, 0) == ring;

        basalt::platform::HostMemory tight_res;
        tight_res.host_available = tight_res.host_pinnable = 10 * kGiB;
        tight_res.cgroup_available = tight_res.cgroup_limit = 10 * kGiB;
        tight_res.available = tight_res.pinnable = 10 * kGiB;
        const bool ok_res = !ImageEncoder::can_pin_all(g, tight_res, 4 * kGiB) &&
                            ImageEncoder::staged_bytes(g, tight_res, 4 * kGiB) == ring;

        const bool ok_pin = full > ring && ok_ample && ok_leaf && ok_res &&
                            full == ImageEncoder::staged_bytes(g) &&
                            ring == ImageEncoder::staged_bytes_full(synth_pack(2, true).geo);
        std::printf("%s pin budget: full=%.2f MiB ring=%.2f MiB ample=%d tight_leaf=%d tight_res=%d\n",
                    ok_pin ? "ok" : "FAIL", full / 1048576.0, ring / 1048576.0, ok_ample, ok_leaf, ok_res);
        fail += !ok_pin;
    }
    fail += weight_cases();
    fail += stage_metadata_cases();
    fail += reader_cases();
    return fail ? 1 : 0;
}
