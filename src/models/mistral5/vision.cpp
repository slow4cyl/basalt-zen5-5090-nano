// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and its image encoder, with FP32 accumulation and tiled attention on large streamed pages.
// Weights can stay in pinned RAM or stream a layer at a time from the model file.
#include "models/mistral5/vision.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/file_cache.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision_reader.hpp"
#include "models/mistral5/vision_scale.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <utility>

namespace basalt::models::mistral5 {

namespace {

constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;
// With head width 128 the original BF16 score and probability tiles fit in the FP32 QKV region.
static_assert(kVisionHeadDim * 3 * sizeof(float) >= kQueryBlock * (sizeof(float) + sizeof(uint16_t)));

// Each 28-pixel cell contains four patches. Choose from a single picture's fitted grid,
// independent of its neighbours. A pinned encoder always retains its original BF16 weights.
constexpr bool tiled_vision(bool stream, int patches) {
    return stream && patches >= 4352;   // 1,088 fitted cells on the streamed path
}
// The nearest legal grids in Nano's 55 by 55 envelope are 1,085, 1,088 and 1,089 cells.
static_assert(!tiled_vision(true, 31 * 35 * 4) && !tiled_vision(true, 4351));
static_assert(tiled_vision(true, 32 * 34 * 4) && tiled_vision(true, 33 * 33 * 4));
static_assert(!tiled_vision(false, 32 * 34 * 4) && !tiled_vision(false, 55 * 55 * 4));

constexpr uint64_t kCublasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + core::cuda_error_text(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err.assign(what);
    err.append(": cuBLAS status ");
    err.append(std::to_string((int) s));
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    LayerSlices ls;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    struct Span {
        uint64_t offset, bytes, dst;
    };
    // Group 0 holds the globals. Each other group describes one layer in upload order.
    std::vector<std::vector<Span>> groups;
    int fd = -1;   // borrowed for the lifetime of the model
    uint64_t weight_bytes = 0;
    uint64_t stream_reserve = 0;
    bool cache_allowed = false;
    uint8_t* host = nullptr;   // null only with explicit layer streaming
    bool host_ring = false;    // under RAM pressure keep globals and two BF16 upload banks

    // Keep the widened patch embedding, both norms and alignment outside the matrix span.
    uint64_t adapter_words() const {
        const uint64_t end = g_ad_out + (uint64_t) E * E * 2;
        return (end - g_merger) / 2;
    }

    enum class Globals { All, Embedding, Adapter };

    bool load(int group, uint8_t* dst, VisionReader* reader, std::string& err, Globals part = Globals::All) const {
        for (const Span& sp : groups[group]) {
            // Only group zero is split. Its spans are separate tensors, aligned at stage().
            if (!group && part != Globals::All && (sp.dst < g_pre_proj) != (part == Globals::Embedding)) continue;
            if (!(reader ? reader->read(dst + sp.dst, sp.bytes, sp.offset)
                         : platform::pread_all(fd, dst + sp.dst, sp.bytes, sp.offset))) {
                err = group ? "reading image encoder layer " + std::to_string(group - 1) + " failed"
                            : "reading the image encoder globals failed";
                return false;
            }
        }
        if (group == 0 && part != Globals::Adapter) {   // widen the patch embedding to FP32 in place, from the end
            const uint16_t* src = (const uint16_t*) (dst + g_patch);
            for (uint64_t i = groups[0].front().bytes / 2; i-- > 0;) {
                const uint32_t u = (uint32_t) src[i] << 16;
                std::memcpy(dst + g_patch + i * 4, &u, 4);
            }
        }
        return true;
    }

    // One handle for this encoder. Every encode binds its own stream and workspace.
    cublasHandle_t blas = nullptr;
    ~Impl() {
        if (blas) cublasDestroy(blas);
        if (host) cudaFreeHost(host);
    }
    int max_side() const { return (image - 1) / kCell + 1; }
    int max_patches() const { return max_side() * max_side() * 4; }
    bool fits(const ImagePlan& p) const {
        return p.cols > 0 && p.rows > 0 && p.cols <= max_side() && p.rows <= max_side();
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n, int resident = 0, bool one_slot = false,
                 bool share_value = false, bool defer_adapter = false) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        // Only the residual survives from one layer to the next. Attention and
        // feed-forward scratch stay sized to the largest single picture.
        r.x = (float*) take((uint64_t) std::max(resident, n) * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = share_value ? r.h : (uint16_t*) take((uint64_t) n * W * 2);
        // QKV covers the original score and probability tiles too. Reserve at least one gate/up row.
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) F * 10);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        // The projection norm and adapter can occupy the first weight bank after the last layer.
        r.globals = take(defer_adapter ? g_pre_proj : g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = one_slot ? r.layer[0] : take(ls.bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

void ImageEncoder::allow_file_cache(bool enabled) {
    if (impl_) impl_->cache_allowed = enabled;
}

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->weight_bytes : 0; }

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, impl_->max_patches()).bytes : 0; }

uint64_t ImageEncoder::region_bytes(const ImagePlan& p) const {
    if (!impl_ || !impl_->fits(p)) return 0;
    return impl_->carve(nullptr, p.cols * p.rows * 4).bytes;
}

uint64_t ImageEncoder::staged_bytes(const Geometry& g) {
    if (g.v_heads < 1 || g.v_heads > 65535 || g.v_width != g.v_heads * kVisionHeadDim ||
        g.v_patch != kCell / 2 || g.v_merge != 2 || g.v_layers < 1 || g.v_ff < 1 ||
        g.v_ff > std::numeric_limits<int>::max() / 2 || g.n_embd < 1 || g.n_embd > 4 * g.v_width)
        return 0;
    return staged_bytes_full(g);
}

bool ImageEncoder::stage(const Pack& pack, int fd, bool stream, std::string& err, uint64_t ram_reserve) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    if (g.v_heads < 1 || g.v_layers < 1 || (size_t) g.v_layers > pack.tensors.size()) {
        err = "invalid image encoder layer or head count";
        return false;
    }
    const int64_t side = ((int64_t) g.v_image + kCell - 1) / kCell;
    const uint64_t planned = staged_bytes(g);
    // Grid y selects a head. A grouped encode stores patch offsets in ints.
    // The adapter reuses one n-by-W plane for (n/4)-by-E activations.
    if (!planned || g.v_image < 1 || side * side > std::numeric_limits<int>::max() / (4 * kMaxGroup)) {
        err = "invalid image encoder dimensions";
        return false;
    }
    m->W = g.v_width;
    m->F = g.v_ff;
    m->heads = g.v_heads;
    m->patch = g.v_patch;
    m->image = g.v_image;
    m->layers = g.v_layers;
    m->E = g.n_embd;
    m->theta = g.v_theta;
    m->text_eps = g.rms_eps;
    m->stream_reserve = ram_reserve;
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    struct Want {
        std::string name;
        int type;
        uint64_t bytes;
        uint64_t* at;
    };
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &m->g_patch},
        {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &m->g_ln_pre},
        {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &m->g_pre_proj},
        {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &m->g_merger},
        {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &m->g_ad_in},
        {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &m->g_ad_out},
    };
    // the patch embedding widened to fp32 (the pixels stay fp32), the rest as stored
    uint64_t o = 0;
    for (Want& w : globals) {
        *w.at = o;
        o += align(w.name == "v.patch_embd" ? w.bytes * 2 : w.bytes);
    }
    m->g_bytes = o;
    LayerSlices& ls = m->ls;
    o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    ls.attn_norm = slice((uint64_t) W * 4);
    ls.ffn_norm = slice((uint64_t) W * 4);
    ls.qkv = slice((uint64_t) 3 * W * W * 2);
    ls.out = slice((uint64_t) W * W * 2);
    ls.gate_up = slice((uint64_t) 2 * F * W * 2);
    ls.down = slice((uint64_t) W * F * 2);
    ls.bytes = o;
    m->weight_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    if (m->weight_bytes != planned) {
        err = "the encoder layout differs from the memory plan";
        return false;
    }
    m->fd = fd;
    // Validate the complete layout before allocating or reading the weights.
    m->groups.resize(1 + (size_t) m->layers);
    const auto* section = pack.file.find("gguf");
    int group = 0;
    auto want = [&](const std::string& name, int type, uint64_t bytes, uint64_t dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (section && (t->offset < section->offset || bytes > section->bytes ||
                        t->offset - section->offset > section->bytes - bytes)) {
            err = name + ": outside the encoder's section";
            return false;
        }
        // One read for adjacent weights in both layouts. Keep global tensors
        // separate because the patch embedding is expanded in place.
        if (group && !m->groups[group].empty()) {
            auto& prev = m->groups[group].back();
            if (t->offset >= prev.offset && t->offset - prev.offset == prev.bytes &&
                dst >= prev.dst && dst - prev.dst == prev.bytes) {
                prev.bytes += bytes;
                return true;
            }
        }
        m->groups[group].push_back({t->offset, bytes, dst});
        return true;
    };
    for (const Want& w : globals)
        if (!want(w.name, w.type, w.bytes, *w.at)) return false;
    for (int l = 0; l < m->layers; ++l) {
        group = l + 1;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!want(b + "attn_norm", kTypeF32, (uint64_t) W * 4, ls.attn_norm) ||
            !want(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, ls.ffn_norm) ||
            !want(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, ls.qkv) ||
            !want(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, ls.out) ||
            !want(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, ls.gate_up) ||
            !want(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, ls.down))
            return false;
    }
    if (!stream) {
        platform::HostMemory hm;
        const bool try_full = platform::host_available_memory(hm) && can_pin_all(g, hm, ram_reserve);
        if (!try_full || cudaHostAlloc((void**) &m->host, planned, cudaHostAllocPortable) != cudaSuccess) {
            if (try_full) (void) cudaGetLastError();
            m->host = nullptr;
            m->weight_bytes = staged_bytes_ring(g);
            m->host_ring = m->layers > 2;
            if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->weight_bytes, cudaHostAllocPortable),
                         "pinning the encoder's staging", err)) return false;
        }
        if (!m->load(0, m->host, nullptr, err)) return false;
        if (!m->host_ring) {
            for (int l = 0; l < m->layers; ++l)
                if (!m->load(l + 1, m->host + m->g_bytes + (uint64_t) l * ls.bytes, nullptr, err)) return false;
        }
    }
    // With fd == -1 the caller is inspecting the streamed layout without a device.
    if (fd >= 0) {
        if (!blas_ok(cublasCreate(&m->blas), "cublasCreate", err)) return false;
        if (!blas_ok(cublasSetMathMode(m->blas, CUBLAS_DEFAULT_MATH), "encoder math mode", err)) return false;
    }
    impl_ = std::move(m);
    return true;
}

struct ImageEncoder::Picture {
    ImagePlan plan;
    const std::vector<float>* planar = nullptr;
    std::vector<float>* out = nullptr;
    int offset = 0;
    int chunk = 0;
    int input = 0;
    int patches() const { return plan.cols * plan.rows * 4; }
};

bool ImageEncoder::prepare(const uint8_t* data, size_t bytes, PreparedImage& pic, std::string& err) const {
    return prepare_bounded(data, bytes, pic, INT64_MAX, err) == Preparation::Ready;
}

ImageEncoder::Preparation ImageEncoder::prepare_bounded(const uint8_t* data, size_t bytes, PreparedImage& pic,
                                                       int64_t available, std::string& err) const {
    if (!impl_) {
        err = "no image encoder";
        return Preparation::Invalid;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return Preparation::Invalid;
    const auto plan = plan_image(img.w, img.h, impl_->image);
    if ((int64_t) plan.cols * plan.rows > available) return Preparation::Deferred;
    vision::over_white(img, alpha);
    pic.plan = plan;
    if (pic.reuse) pic.planar.reserve((size_t) pic.plan.block_rows() * impl_->E);
    preprocess(img, pic.plan, pic.planar);
    return Preparation::Ready;
}

// Emit the last row first so the break and end tokens fit even when cells and rows alias.
static void picture_rows(const ImagePlan& p, int width, const float* brk, const float* end,
                         const std::vector<float>& cells, std::vector<float>& rows) {
    rows.resize((size_t) p.block_rows() * width);
    for (int y = p.rows; y-- > 0;) {
        const size_t row = (size_t) p.cols * width;
        float* out = rows.data() + (size_t) y * (row + width);
        std::memmove(out, cells.data() + (size_t) y * row, row * sizeof(float));
        std::memcpy(out + row, y + 1 == p.rows ? end : brk, (size_t) width * sizeof(float));
    }
}

int ImageEncoder::group_cells() const {
    // Each cell has 3*28*28 input floats. Only grow the prepared vector after its upload,
    // never shrink it or reallocate its storage while the stream may still read the pixels.
    if (!impl_ || impl_->host || impl_->E < 3 * kCell * kCell || impl_->image <= 0) return 0;
    const int64_t side = (impl_->image - 1) / kCell + 1;
    return side * side <= INT32_MAX / (4 * kMaxGroup) ? (int) (side * side) : 0;
}

uint64_t ImageEncoder::group_room(const PreparedImage* pics, int count) const {
    const int cells = group_cells();
    if (!cells || !pics || count < 1 || count > kMaxGroup) return 0;
    const int side = (impl_->image - 1) / kCell + 1;
    int largest = 0, total = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = pics[i].plan;
        if (p.cols < 1 || p.rows < 1 || p.cols > side || p.rows > side) return 0;
        const int n = p.cols * p.rows * 4;
        if (n > 2 * cells * 4 - total) return 0;
        largest = std::max(largest, n);
        total += n;
    }
    const uint64_t cap = region_bytes();
    const uint64_t two = impl_->carve(nullptr, largest, total).bytes;
    if (two <= cap) return two;
    // Dropping one weight slot fits a larger residual. Preserve the full cap charge for this layout.
    return impl_->carve(nullptr, largest, total, true).bytes <= cap ? cap : 0;
}

bool ImageEncoder::encode_group(PreparedImage* pics, int count, const float* brk, const float* end, std::string& err) {
    if (!group_room(pics, count)) {
        err = "picture group exceeds the encoder workspace";
        return false;
    }
    Picture group[kMaxGroup]{};
    for (int i = 0; i < count; ++i) {
        auto& pic = pics[i];
        // All uploads precede the adapter's downloads on the same compute stream. Before each
        // download, resize only constructs a disjoint tail. The original pixels stay in place.
        pic.planar.reserve((size_t) pic.plan.block_rows() * impl_->E);
        group[i] = {pic.plan, &pic.planar, &pic.planar};
    }
    if (!run_group(group, count, err)) return false;
    for (int i = 0; i < count; ++i) {
        auto& pic = pics[i];
        picture_rows(pic.plan, impl_->E, brk, end, pic.planar, pic.planar);
    }
    return true;
}

bool ImageEncoder::encode(const PreparedImage& pic, const float* brk, const float* end, std::vector<float>& rows,
                          int& n_rows, int& w, int& h, std::string& err) {
    const ImagePlan& p = pic.plan;
    std::vector<float> cells;
    if (!run(pic.planar, p, cells, err)) return false;
    w = p.w();
    h = p.h();
    n_rows = p.block_rows();
    picture_rows(p, impl_->E, brk, end, cells, rows);
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    Picture single{p, &planar, &out};
    return run_group(&single, 1, err);
}

bool ImageEncoder::run_group(Picture* pics, int count, std::string& err) {
    if (!impl_ || !impl_->blas || !pics || count < 1 || count > kMaxGroup) {
        err = "no image encoder or invalid picture count";
        return false;
    }
    const Impl& m = *impl_;
    const auto tiled = [&](const Picture& pic) { return tiled_vision(!m.host, pic.patches()); };
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        const auto& pic = pics[i];
        const auto& p = pic.plan;
        if (!m.fits(p) || !pic.planar || !pic.out || pic.planar->size() != (size_t) 3 * p.w() * p.h()) {
            err = "a picture outside the encoder's plan";
            return false;
        }
        pics[i].input = i;
        tiles += tiled(pic);
    }
    const int first_tiled = count - tiles;
    if (!tiles || !first_tiled) return run_ordered(pics, count, first_tiled, err);

    // Feed every BF16 consumer before converting the same device weights for FP16.
    // Reorder only descriptors. Pixel storage and result pointers stay paired.
    std::array<Picture, kMaxGroup> ordered{};
    int small = 0, large = first_tiled;
    for (int i = 0; i < count; ++i) {
        if (tiled(pics[i])) ordered[large++] = pics[i];
        else ordered[small++] = pics[i];
    }
    return run_ordered(ordered.data(), count, first_tiled, err);
}

bool ImageEncoder::run_ordered(Picture* pics, int count, int first_tiled, std::string& err) {
    const Impl& m = *impl_;
    const bool has_tiles = first_tiled < count;
    const bool mixed = first_tiled > 0 && has_tiles;
    const int W = m.W, F = m.F, E = m.E, H = m.heads, hd = kVisionHeadDim;
    const int pp = 3 * m.patch * m.patch;
    int largest = 0, total = 0, positions = 0;
    for (int i = 0; i < count; ++i) {
        auto& pic = pics[i];
        const int n = pic.patches();
        largest = std::max(largest, n);
        positions = std::max(positions, 2 * std::max(pic.plan.cols, pic.plan.rows));
        pic.offset = total;
        total += n;
        // Reproduce the exact GEMM shapes selected on a standalone encode.
        const uint64_t bytes = m.carve(nullptr, n).big_bytes;
        pic.chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, bytes / ((uint64_t) F * 10)));
    }
    const auto full = m.carve(nullptr, largest, total);
    const bool tight = !m.host && count > 1 && full.bytes > region_bytes();
    // A group with tiled pictures can retain both upload banks by sharing H with V.
    // QKV consumes H before RoPE writes V. Once RoPE finishes, the QKV tail
    // can hold all attention rows up to the output projection. BF16 also uses
    // the front of that buffer for scores and probabilities, one query tile at a time.
    const uint64_t output_bytes = align((uint64_t) largest * W * sizeof(uint16_t));
    bool share_value = tight && has_tiles && output_bytes <= full.big_bytes;
    const uint64_t output_start = share_value ? (full.big_bytes - output_bytes) & ~uint64_t(255) : 0;
    for (int i = 0; share_value && i < first_tiled; ++i) {
        const int n = pics[i].patches();
        const uint64_t values = (uint64_t) H * std::min(n, kQueryBlock) * n;
        if (values * (sizeof(float) + sizeof(uint16_t)) > output_start) share_value = false;
    }
    // The largest groups can also delay the adapter until the first bank is free.
    // Leave the input embedding resident. Keep the single-bank fallback for other geometries.
    const bool needs_room = share_value && m.carve(nullptr, largest, total, false, true).bytes > region_bytes();
    const bool defer_adapter = needs_room && m.g_bytes - m.g_pre_proj <= m.ls.bytes &&
                               m.carve(nullptr, largest, total, false, true, true).bytes <= region_bytes();
    if (needs_room && !defer_adapter) share_value = false;
    const bool one_slot = tight && !share_value;
    Impl::Region r = m.carve(nullptr, largest, total, one_slot, share_value, defer_adapter);
    if (r.bytes > region_bytes()) {
        err = "picture group exceeds the encoder workspace";
        return false;
    }
    uint8_t* base = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {}, copied[2] = {};
    cublasHandle_t blas = m.blas;
    const uint64_t stage_bytes = std::max(m.g_bytes, m.ls.bytes);
    // The globals can span both host slots. Device banks still hold whole layers.
    constexpr uint64_t slice = 35ull << 20;
    auto cached_reader = [&]() -> std::unique_ptr<VisionReader> {
        if (m.groups.size() <= 1) return {};
        const auto& first = m.groups[1];
        const auto span = std::max_element(first.begin(), first.end(),
                                           [](const auto& a, const auto& b) { return a.bytes < b.bytes; });
        if (span == first.end() || !platform::file_range_cached(m.fd, span->offset, span->bytes)) return {};
        return VisionReader::cached(m.fd, m.ls.bytes);
    };
    std::unique_ptr<VisionReader> prepared;
    bool ring = false;
    uint8_t* hstage = nullptr;
    std::unique_ptr<uint8_t[]> pageable;
    if (!m.host) {
        if (!one_slot && m.cache_allowed && m.g_bytes <= 2 * slice && m.ls.bytes > slice &&
            m.weight_bytes <= std::numeric_limits<uint64_t>::max() - 2 * slice &&
            platform::file_cache_fits(m.weight_bytes + 2 * slice) &&
            m.groups.size() > 1 && std::all_of(m.groups.begin() + 1, m.groups.end(), [&](const auto& spans) {
                return VisionReader::layer_fits(spans, m.ls.bytes);
            })) {
            prepared = cached_reader();
            ring = prepared && prepared->supports_ring();
        }
        cudaError_t status = cudaSuccess;
        auto pin = [&](uint64_t slot_bytes) {
            // A previous launch error must not look like a refused pin.
            if (!cuda_ok(cudaPeekAtLastError(), "before pinning image staging", err)) return false;
            status = cudaHostAlloc((void**) &hstage, 2 * slot_bytes, cudaHostAllocDefault);
            return true;
        };
        if (!pin(ring ? slice : stage_bytes)) return false;
        // Recheck the reserve with the actual pages pinned. Never hold both allocations.
        if (ring && status == cudaSuccess && !platform::file_cache_fits(m.weight_bytes)) {
            if (!cuda_ok(cudaFreeHost(hstage), "releasing image staging", err)) return false;
            hstage = nullptr;
            prepared.reset();
            ring = false;
            if (!pin(stage_bytes)) return false;
        }
        const bool refused = status == cudaErrorOperatingSystem || status == cudaErrorNotSupported;
        if (status == cudaErrorMemoryAllocation || refused) {
            const auto pending = cudaPeekAtLastError();
            if (pending != cudaSuccess) {
                if (pending != status) return cuda_ok(pending, "pinning image staging", err);
                const auto cleared = cudaGetLastError();
                if (cleared != status && !cuda_ok(cleared, "pinning image staging", err)) return false;
            }
            prepared.reset();
            ring = false;
            if (refused) {
                // A small ring refusal can require two full banks and the direct reader's scratch.
                platform::HostMemory hm{};
                const uint64_t reserve = std::max(m.stream_reserve, platform::ram_reserve());
                const uint64_t usable = platform::host_available_memory(hm) ? platform::ram_usable(hm, reserve, false) : 0;
                constexpr uint64_t scratch = VisionReader::scratch_bytes();
                if (usable < scratch || stage_bytes > (usable - scratch) / 2) {
                    err = "insufficient confirmed RAM for pageable image staging after " + core::cuda_error_text(status);
                    return false;
                }
            }
            pageable.reset(new (std::nothrow) uint8_t[2 * stage_bytes]);
            if (!pageable) { err = "no memory for image staging"; return false; }
            hstage = pageable.get();
            if (refused)
                basalt::log::warn("basalt mistral5", "image staging pin refused (%s), using %.1f MiB of pageable RAM",
                                  core::cuda_error_text(status).c_str(), (double) (2 * stage_bytes) / 1048576.0);
        } else if (!cuda_ok(status, "pinning the encoder's staging", err)) return false;
    }
    bool ok = cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err) &&
             (!ring || cuda_ok(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming), "event", err));
    // Match the standalone handle mode, including the FP32 patch embedding.
    bool tiled = first_tiled == 0;
    auto set_mode = [&](bool use_tiles) {
        const auto mode = use_tiles ? CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION : CUBLAS_DEFAULT_MATH;
        if (!blas_ok(cublasSetMathMode(blas, mode), "encoder math mode", err)) return false;
        tiled = use_tiles;
        return true;
    };
    auto select_picture = [&](int i) {
        if (tiled != (i >= first_tiled)) ok = ok && set_mode(i >= first_tiled);
        return ok;
    };
    if (ok) {
        r = m.carve(base, largest, total, one_slot, share_value, defer_adapter);
        ok = set_mode(tiled) &&
             blas_ok(cublasSetStream(blas, s), "encoder stream", err) &&
             blas_ok(cublasSetWorkspace(blas, r.ws, kCublasWorkspace), "encoder workspace", err);
    }
    const float one = 1.f, zero = 0.f;
    auto norm = [&](const float* x, const float* w, int n, float eps) {
        if (tiled) v_rms_f16(x, w, n, W, eps, r.h, s);
        else v_rms_bf16(x, w, n, W, eps, r.h, s);
    };
    // Restore the projection's scale in the FP32 product, before the residual add.
    // BF16 products use unit alpha as in the original encoder.
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, float scale,
                      cudaDataType out_t, bool accumulate) {
        const cudaDataType format = tiled ? CUDA_R_16F : CUDA_R_16BF;
        ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &scale,
                                       Wt, format, in, X, format, in, accumulate ? &one : &zero,
                                       Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "an encoder product", err);
        return ok;
    };
    try {
        std::unique_ptr<VisionReader> reader;
        float adapter_scale = 1.f;
        float ring_scale[2] = {1.f, 1.f};
        int adapter_shift = 0, ring_shift[2] = {};
        const uint64_t matrix_end = m.ls.down + (uint64_t) W * F * 2;
        const uint64_t layer_words = (matrix_end - m.ls.qkv) / 2;
        auto set_scale = [&](uint16_t peak, int& shift, float& scale) {
            if (peak >= 0x7f80) {
                err = "non-finite encoder weights";
                return false;
            }
            shift = vision_weight_shift(peak);
            scale = std::ldexp(1.f, -shift);
            return true;
        };
        auto convert_layer = [&](int bank, cudaStream_t stream) {
            auto* weights = reinterpret_cast<uint16_t*>(r.layer[bank] + m.ls.qkv);
            v_stage_weights(weights, layer_words, ring_shift[bank], stream);
        };
        using Globals = Impl::Globals;
        auto load_globals = [&](Globals part) {
            if (!m.load(0, hstage, reader.get(), err, part)) return false;
            if (!has_tiles || part == Globals::Embedding) return true;
            auto* weights = reinterpret_cast<uint16_t*>(hstage + m.g_merger);
            // In a mixed group the first consumers still need the unconverted BF16 matrices.
            if (mixed) return set_scale(vision_weight_peak(weights, m.adapter_words()), adapter_shift, adapter_scale);
            if (stage_vision_weights(weights, m.adapter_words(), adapter_scale)) return true;
            err = "non-finite encoder weights";
            return false;
        };
        if (ok && hstage) {
            const bool cache = ring || (m.cache_allowed && platform::file_cache_fits(m.weight_bytes));
            if (!cache) reader = std::make_unique<VisionReader>(m.fd);
            ok = load_globals(defer_adapter ? Globals::Embedding : Globals::All);
            if (ok && cache && !pageable) reader = ring ? std::move(prepared) : cached_reader();
        }
        int next_host = 0;
        bool pending[2] = {};
        auto wait_copy = [&](int slot) {
            return !pending[slot] || cuda_ok(cudaEventSynchronize(copied[slot]), "waiting for a host slot", err);
        };
        auto fetch = [&](int l) {
            const int b = l & 1;
            const cudaStream_t upload = one_slot ? s : cs;
            auto send = [&](const uint8_t* src, uint64_t begin, uint64_t bytes) {
                // Fence the first write to the bank against its last device reader.
                if (begin == 0 && !one_slot && l >= 2 &&
                    !cuda_ok(cudaStreamWaitEvent(cs, freed[b], 0), "waiting for a layer slot", err)) return false;
                return cuda_ok(cudaMemcpyAsync(r.layer[b] + begin, src, bytes, cudaMemcpyHostToDevice, upload),
                               "uploading a layer", err);
            };
            uint16_t peak = 0;
            if (ring) {
                // The host cursor crosses layer boundaries independently of device bank parity.
                for (uint64_t begin = 0; begin < m.ls.bytes;) {
                    const uint64_t bytes = std::min(slice, m.ls.bytes - begin);
                    const int slot = next_host;
                    next_host ^= 1;
                    if (!wait_copy(slot)) return false;
                    auto* src = hstage + slot * slice;
                    if (!reader->read_layer(src, m.groups[1 + l], begin, bytes, m.ls.bytes)) {
                        err = "reading image encoder layer " + std::to_string(l) + " failed";
                        return false;
                    }
                    if (!send(src, begin, bytes) ||
                        !cuda_ok(cudaEventRecord(copied[slot], upload), "recording a host slot upload", err)) return false;
                    pending[slot] = true;
                    if (has_tiles)
                        peak = std::max(peak, reader->peak_layer(src, begin, bytes, m.ls.qkv, matrix_end));
                    begin += bytes;
                }
            } else {
                uint8_t* src = nullptr;
                if (hstage || m.host_ring) {
                    // Refill a host bank after its DMA. The device bank waits for the last reader in send().
                    if (l >= 2 && !cuda_ok(cudaEventSynchronize(ready[b]), "waiting for the upload", err)) return false;
                    src = hstage ? hstage + b * stage_bytes : m.host + m.g_bytes + b * m.ls.bytes;
                    if (!m.load(1 + l, src, reader.get(), err)) return false;
                } else {
                    src = m.host + m.g_bytes + (uint64_t) l * m.ls.bytes;
                }
                if (!send(src, 0, m.ls.bytes)) return false;
                if (hstage && has_tiles) {
                    const auto* weights = reinterpret_cast<const uint16_t*>(src + m.ls.qkv);
                    peak = reader ? reader->peak(weights, layer_words) : vision_weight_peak(weights, layer_words);
                }
            }
            if (hstage && has_tiles) {
                // One scale for the entire layer. Mixed groups need the raw bank first.
                if (!set_scale(peak, ring_shift[b], ring_scale[b])) return false;
                if (!mixed) convert_layer(b, upload);
            }
            return cuda_ok(cudaEventRecord(ready[b], upload), "recording a layer upload", err);
        };
        if (ok) {
            const uint64_t bytes = defer_adapter ? m.g_pre_proj : m.g_bytes;
            ok = cuda_ok(cudaMemcpyAsync(r.globals, hstage ? hstage : m.host, bytes, cudaMemcpyHostToDevice, s),
                         "the encoder's weights", err);
            if (ok && hstage) ok = cuda_ok(cudaStreamSynchronize(s), "uploading the encoder globals", err);
            if (ok && !hstage) ok = fetch(0) && (m.layers < 2 || fetch(1));
            for (int i = 0; ok && i < count; ++i) {
                if (!select_picture(i)) break;
                const auto& pic = pics[i];
                const auto& planar = *pic.planar;
                const int gx = 2 * pic.plan.cols, gy = 2 * pic.plan.rows, n = pic.patches();
                float* state = r.x + (size_t) pic.offset * W;
                // the patches: planar in the big buffer's second half, its rows in the first
                float* rowsf = (float*) r.big;
                float* pl = rowsf + (size_t) n * pp;
                ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
                if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
                ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, CUDA_R_32F, pp,
                                                rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                                CUBLAS_GEMM_DEFAULT),
                                   "the patch embedding", err);
                if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), state, n, W, m.eps, s);
            }
        }
        // The last patch projection has consumed the embedding on s. Reuse only its
        // device slice, also present when the adapter is deferred. Each encode reloads it.
        float* rope = nullptr;
        const uint64_t table_bytes = (uint64_t) positions * hd * sizeof(float);
        if (ok && m.g_patch <= m.g_ln_pre && table_bytes <= m.g_ln_pre - m.g_patch) {
            rope = reinterpret_cast<float*>(r.globals + m.g_patch);
            v_rope_table(rope, positions, m.theta, s);
        }
        if (ok && hstage) ok = fetch(0);
        for (int l = 0; ok && l < m.layers; ++l) {
            core::progress_beat();
            const int b = l & 1;
            if (!one_slot) ok = cuda_ok(cudaStreamWaitEvent(s, ready[b], 0), "waiting for a layer", err);
            if (!ok) break;
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            // The bank stays live through both precisions. On one stream this orders
            // the last BF16 reader, the in-place conversion and all FP16 readers.
            for (int i = 0; ok && i < count; ++i) {
                if (!select_picture(i)) break;
                if (mixed && i == first_tiled) convert_layer(b, s);
                const float scale = tiled ? ring_scale[b] : one;
                const auto& pic = pics[i];
                const int gx = 2 * pic.plan.cols, n = pic.patches();
                float* state = r.x + (size_t) pic.offset * W;
                float* qkv = (float*) r.big;
                uint16_t* attention = share_value ? reinterpret_cast<uint16_t*>(r.big + output_start) : r.h;
                norm(state, (const float*) (L + m.ls.attn_norm), n, m.eps);
                if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, scale, CUDA_R_32F, false)) break;
                if (tiled) {
                    v_qkv_rope_f16(qkv, n, gx, H, m.theta, r.q, r.k, r.v, s, rope);
                    v_attention(r.q, r.k, r.v, attention, n, H, 0, n, s);
                } else {
                    v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s, rope);
                    // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities BF16 after them
                    for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                        const int qb = std::min(kQueryBlock, n - q0);
                        float* sc = (float*) r.big;
                        uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                        const float qk_scale = 1.f / std::sqrt((float) hd);
                        ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &qk_scale, r.k, CUDA_R_16BF, W,
                                                                hd, r.q + (size_t) q0 * W, CUDA_R_16BF, W, hd, &zero, sc, CUDA_R_32F, n,
                                                                (long long) qb * n, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                     "the encoder's scores", err);
                        if (!ok) break;
                        v_softmax_bf16(sc, (int64_t) H * qb, n, pr, s);
                        ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16BF, W, hd,
                                                                pr, CUDA_R_16BF, n, (long long) qb * n, &zero, attention + (size_t) q0 * W,
                                                                CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                                     "the encoder's attention", err);
                    }
                }
                if (!linear(attention, L + m.ls.out, state, n, W, W, scale, CUDA_R_32F, true)) break;
                norm(state, (const float*) (L + m.ls.ffn_norm), n, m.eps);
                // Each chunk holds FP32 gate and up outputs followed by a two-byte activation.
                const int chunk = pic.chunk;
                for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                    const int rc = std::min(chunk, n - r0);
                    float* gu = (float*) r.big;
                    uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                    if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, scale, CUDA_R_32F, false)) break;
                    if (tiled) v_swiglu_f16(gu, rc, F, act, s);
                    else v_swiglu(gu, rc, F, act, s);
                    const float down = tiled ? scale * kVisionSwiGluDivisor : one;
                    if (!linear(act, L + m.ls.down, state + (size_t) r0 * W, rc, F, W, down, CUDA_R_32F, true)) break;
                }
            }
            if (!one_slot) ok = ok && cuda_ok(cudaEventRecord(freed[b], s), "releasing a layer slot", err);
            if (hstage) {
                // Read the next layer while the current one runs.
                if (ok && l + 1 < m.layers) ok = fetch(l + 1);
            } else if (ok && l + 2 < m.layers) ok = fetch(l + 2);
        }
        if (ok && defer_adapter) {
            // The adapter spans both host slices. Its device copy on s follows
            // every reader of device bank zero, including any in-place conversion.
            ok = ring ? wait_copy(0) && wait_copy(1)
                      : cuda_ok(cudaEventSynchronize(ready[0]), "waiting for the adapter slot", err);
            ok = ok && load_globals(Globals::Adapter) &&
                 cuda_ok(cudaMemcpyAsync(r.layer[0], hstage + m.g_pre_proj, m.g_bytes - m.g_pre_proj,
                                         cudaMemcpyHostToDevice, s), "uploading the encoder adapter", err);
        }
        for (int i = 0; ok && i < count; ++i) {
            if (!select_picture(i)) break;
            if (mixed && i == first_tiled) {
                auto* weights = reinterpret_cast<uint16_t*>(r.globals + m.g_merger);
                v_stage_weights(weights, m.adapter_words(), adapter_shift, s);
            }
            const float scale = tiled ? adapter_scale : one;
            const auto& pic = pics[i];
            auto& out = *pic.out;
            const int gx = 2 * pic.plan.cols, gy = 2 * pic.plan.rows, n = pic.patches(), nm = n / 4;
            const float* state = r.x + (size_t) pic.offset * W;
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            norm(state, (const float*) (r.globals + m.g_pre_proj), n, m.text_eps);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, scale, tiled ? CUDA_R_16F : CUDA_R_16BF, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, scale, CUDA_R_32F, false);
            if (ok) {
                if (tiled) v_gelu_f16(a, (int64_t) nm * E, r.v, s);
                else v_gelu_bf16(a, (int64_t) nm * E, r.v, s);
            }
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, scale, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
            if (ok && !std::all_of(out.begin(), out.end(), [](float x) {
                    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
                })) {
                err = "non-finite encoder output for picture " + std::to_string(pic.input + 1);
                ok = false;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    // This handle survives errors and can serve a different precision on the next call.
    if (!blas_ok(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH), "resetting encoder math mode", err)) ok = false;
    if (!blas_ok(cublasSetStream(blas, nullptr), "resetting encoder stream", err)) ok = false;
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
        if (copied[i]) cudaEventDestroy(copied[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    if (hstage && !pageable) cudaFreeHost(hstage);
    return ok;
}

}  // namespace basalt::models::mistral5
