// src/models/mistral5/vision.hpp - Mistral 5 image input: the release's preprocessing and its image encoder (a 2D-rotary
// transformer over 14-pixel patches, a 2x2 patch merger and a two-layer adapter to the text model's width).
//
// A picture is scaled so its longer side is at most the encoder's image size, then resized (bicubic, a = -0.75, the
// release's cv2 INTER_CUBIC on float pixels) to whole 28-pixel cells and normalised with the CLIP mean and std. Its
// prompt block is a row of [IMG] per cell column and an [IMG_BREAK] per cell row, the last one [IMG_END]; the encoder's
// rows stand in for the [IMG] tokens' embeddings, the break and end tokens keep their own. The engine hands the whole
// block's rows back (the break and end rows from the token embedding), so the prompt holds one [IMG] per row.
#pragma once

#include "basalt/platform/memory.hpp"
#include "basalt/vision/preprocess.hpp"

#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Pack;

/// A picture's cells across and down, and the pixel size it is read at (28 pixels a cell).
struct ImagePlan {
    int cols = 0, rows = 0;
    int w() const { return cols * 28; }
    int h() const { return rows * 28; }
    int block_rows() const { return rows * (cols + 1); }   ///< its prompt block: a row a cell, a break a cell row
};

/// The release's plan of a w x h picture for an encoder of `image_size` pixels a side at most (28-pixel cells).
ImagePlan plan_image(int w, int h, int image_size);
/// The picture as planar float [3][h][w] at the plan's size: cv2-style bicubic (a = -0.75, replicated border) of the
/// 0-255 values, then (v / 255 - mean) / std with the CLIP statistics.
void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar);

/// Keep pinned projections in BF16. Convert streamed weights only for large picture grids.
/// Each encode borrows device storage for its picture and releases it afterwards.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the pack's v.* tensors (read from `fd`).
    bool stage(const Pack& pack, int fd, bool stream, std::string& err, uint64_t ram_reserve = 0);
    void allow_file_cache(bool enabled);
    bool staged() const { return impl_ != nullptr; }
    /// Full model-file layout for explicit streaming, otherwise the pinned weight storage.
    uint64_t weights_bytes() const;
    /// Default vision keeps either the entire encoder or its globals and a pair of upload banks.
    /// Explicit layer streaming uses transient buffers instead.
    static uint64_t staged_bytes_full(const Geometry& g) { return pin_size(g, g.v_layers); }
    static uint64_t staged_bytes_ring(const Geometry& g) { return pin_size(g, std::min(2, g.v_layers)); }
    /// Whether host memory (including leaf/cgroup cap and `ram_reserve` via `platform::ram_usable`) allows pinning all layers.
    static bool can_pin_all(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        if (g.v_layers <= 2) return false;
        const uint64_t full = staged_bytes_full(g);
        constexpr uint64_t kPinHeadroom = 4ull << 30;
        const uint64_t usable = platform::ram_usable(hm, ram_reserve, /*page_locked=*/true);
        return full && usable >= full && usable - full >= kPinHeadroom;
    }
    /// The page-locked bytes `stage` plans for this geometry and host memory state.
    static uint64_t staged_bytes(const Geometry& g);
    static uint64_t staged_bytes(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        return can_pin_all(g, hm, ram_reserve) ? staged_bytes_full(g) : staged_bytes_ring(g);
    }
    /// The device bytes an encode of the largest picture takes.
    uint64_t region_bytes() const;

    /// Prepare the exact grid before borrowing GPU memory.
    struct PreparedImage {
        ImagePlan plan;
        std::vector<float> planar;
        bool reuse = false;   // preallocate enough space to return a grouped result in the same vector
    };
    bool prepare(const uint8_t* data, size_t bytes, PreparedImage& pic, std::string& err) const;
    // A valid file can be deferred without materializing its planar buffer.
    enum class Preparation { Ready, Deferred, Invalid };
    Preparation prepare_bounded(const uint8_t* data, size_t bytes, PreparedImage& pic, int64_t available,
                                std::string& err) const;
    uint64_t region_bytes(const ImagePlan& p) const;

    /// Streamed groups reuse each prepared picture's pixels for its own output, in input order.
    static constexpr int group_limit() { return kMaxGroup; }
    int group_cells() const;
    uint64_t group_room(const PreparedImage* pics, int count) const;
    bool encode_group(PreparedImage* pics, int count, const float* brk, const float* end, std::string& err);

    /// A picture file's prompt block rows [block_rows][text width]: the [IMG] rows the encoder's, the [IMG_BREAK] and
    /// [IMG_END] rows `brk` and `end` (those tokens' embeddings).
    bool encode(const PreparedImage& pic, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                int& w, int& h, std::string& err);
    /// The encoder's rows of a planar picture at a plan's size ([rows * cols][text width], cells in raster order).
    bool run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& rows, std::string& err);

private:
    static uint64_t pin_size(const Geometry& g, int layers) {
        auto align256 = [](uint64_t n) { return (n + 255) & ~uint64_t{255}; };
        const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd,
                       pp = 3ull * g.v_patch * g.v_patch;
        const uint64_t globals = align256(W * pp * 2 * 2) + align256(W * 4) + align256(W * 4) +
                                 align256(W * W * 4 * 2) + align256(E * W * 2) + align256(E * E * 2);
        const uint64_t layer = align256(3 * W * W * 2) + align256(W * W * 2) + align256(2 * F * W * 2) +
                               align256(W * F * 2) + align256(W * 4) + align256(W * 4);
        if (layers < 1 || !layer || (uint64_t) layers > (UINT64_MAX - globals) / layer) return 0;
        return globals + (uint64_t) layers * layer;
    }
    static constexpr int kMaxGroup = 8;
    struct Picture;
    bool run_group(Picture* pics, int count, std::string& err);
    bool run_ordered(Picture* pics, int count, int first_tiled, std::string& err);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
