// src/models/mistral5/vision_reader.hpp - bounded reads from the open model during an image encode.
#pragma once

#include "models/mistral5/vision_scale.hpp"

#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <semaphore>
#include <thread>

namespace basalt::models::mistral5 {

// Keep the file cache available to experts. A file system that declines direct I/O, or a short
// aligned read at the end of the pack, can use the original descriptor for the remaining bytes.
class VisionReader {
public:
    static constexpr uint64_t scratch_bytes() { return kChunk; }

    explicit VisionReader(int fd) : fd_(fd), direct_(platform::open_unbuffered(fd)) {
        if (direct_ >= 0) scratch_ = (uint8_t*) platform::alloc_aligned(kChunk, kAlign);
    }
    ~VisionReader() {
        if (direct_ >= 0) platform::close_fd(direct_);
        platform::free_aligned(scratch_);
    }
    VisionReader(const VisionReader&) = delete;
    VisionReader& operator=(const VisionReader&) = delete;

    // The caller already admitted buffered reads. A null reader keeps its serial pread_all path.
    static std::unique_ptr<VisionReader> cached(int fd, uint64_t layer_bytes) {
        if (layer_bytes < 2 * kMinPart) return {};
        try {
            const auto cores = platform::detect_cpu_topology(false).worker_cores.size();
            if (cores < 4) return {};
            auto r = std::unique_ptr<VisionReader>(new VisionReader(fd, Buffered{}));
            r->lanes_ = cores >= 8 && layer_bytes >= 4 * kMinPart ? 4 : 2;
            for (int i = 0; i < r->lanes_ - 1; ++i) {
                auto* part = &r->parts_[i];
                part->thread = std::thread([part, fd] { part->run(fd); });
            }
            return r;
        } catch (const std::exception&) {
            return {};  // A partial set of helpers has already joined.
        }
    }

    bool read(uint8_t* dst, uint64_t bytes, uint64_t off) {
        if ((bytes && !dst) || bytes > std::numeric_limits<uint64_t>::max() - off) return false;
        const int lanes = lanes_for(bytes);
        if (lanes > 1) return split(dst, bytes, off, lanes, nullptr);
        // Aligned tensors can go straight into the reusable upload bank. Never round a read
        // into adjacent live data. On a rejected or short direct read, retry that same range
        // via scratch, even if the kernel already filled part of the destination.
        if (direct_ >= 0 && off % kAlign == 0 && reinterpret_cast<uintptr_t>(dst) % kAlign == 0) {
            while (bytes >= kAlign) {
                const uint64_t n = std::min(bytes - bytes % kAlign, kDirect);
                if (platform::pread(direct_, dst, n, off) != (int64_t) n) break;
                dst += n;
                off += n;
                bytes -= n;
            }
        }
        while (scratch_ && bytes > 0) {
            const uint64_t skip = off % kAlign;
            const uint64_t n = std::min(bytes, kChunk - skip);
            const uint64_t aligned = (skip + n + kAlign - 1) / kAlign * kAlign;
            if (platform::pread(direct_, scratch_, aligned, off - skip) < (int64_t) (skip + n)) break;
            std::memcpy(dst, scratch_ + skip, n);
            dst += n;
            off += n;
            bytes -= n;
        }
        return bytes == 0 || platform::pread_all(fd_, dst, bytes, off);
    }

    // A layer is packed by destination. File offsets need not be adjacent or ordered.
    bool supports_ring() const { return lanes_ > 1; }

    template <class Spans>
    static bool layer_fits(const Spans& spans, uint64_t layer_bytes) {
        Layer layer;
        return layer.set(spans, layer_bytes);
    }

    // Fill only this chunk, with dst[0] corresponding to byte begin in the device layer.
    // Split by output bytes so even reads across tensor boundaries use a single wave.
    template <class Spans>
    bool read_layer(uint8_t* dst, const Spans& spans, uint64_t begin, uint64_t bytes, uint64_t layer_bytes) {
        if (!supports_ring() || !dst || !bytes || ((begin | bytes) & 1) || begin > layer_bytes ||
            bytes > layer_bytes - begin) return false;
        Layer layer;
        if (!layer.set(spans, layer_bytes)) return false;
        const int lanes = lanes_for(bytes);
        return lanes == 1 ? layer.read(fd_, dst, begin, bytes) : split(dst, bytes, begin, lanes, &layer);
    }

    // Byte offsets are layer-relative. Empty intersections contribute zero to the
    // unsigned maximum. An invalid range fails the existing nonfinite check.
    uint16_t peak_layer(const uint8_t* src, uint64_t begin, uint64_t bytes, uint64_t matrix_begin, uint64_t matrix_end) {
        if (!src || !bytes || matrix_begin >= matrix_end || matrix_end > (uint64_t) PTRDIFF_MAX ||
            begin > (uint64_t) PTRDIFF_MAX || bytes > (uint64_t) PTRDIFF_MAX - begin ||
            ((begin | bytes | matrix_begin | matrix_end) & 1) || (uintptr_t) src % alignof(uint16_t)) return 0x7f80;
        const uint64_t lo = std::max(begin, matrix_begin), hi = std::min(begin + bytes, matrix_end);
        if (hi <= lo) return 0;
        return peak(reinterpret_cast<const uint16_t*>(src + (lo - begin)), (size_t) ((hi - lo) / 2));
    }

    // A completed read leaves the same helpers idle. The DMA engine and these
    // scans only read the bank. Join every range before another read can begin.
    uint16_t peak(const uint16_t* weights, size_t count) {
        if (!weights || !count || count > (size_t) PTRDIFF_MAX / sizeof(*weights)) return 0x7f80;
        const int lanes = lanes_for(count * sizeof(*weights));
        if (lanes == 1) return vision_weight_peak(weights, count);
        constexpr size_t block = kAlign / sizeof(*weights);
        const size_t step = count / lanes / block * block;
        for (int i = 1; i < lanes; ++i) {
            auto& p = parts_[i - 1];
            p.weights = weights + i * step;
            p.words = i + 1 == lanes ? count - i * step : step;
            p.start.release();
        }
        uint16_t value = vision_weight_peak(weights, step);
        for (int i = 0; i < lanes - 1; ++i) {
            auto& p = parts_[i];
            p.done.acquire();
            value = std::max(value, p.maximum);
        }
        return value;
    }

private:
    // The encoder merges adjacent spans from two norms and four projections.
    // A stack descriptor is borrowed only until all of this chunk's parts finish.
    struct Layer {
        struct Span { uint64_t offset, bytes, dst; };
        static constexpr size_t kMax = 6;
        Span spans[kMax];
        size_t count = 0;

        template <class Spans>
        bool set(const Spans& source, uint64_t bytes) {
            if (!bytes || bytes > (uint64_t) PTRDIFF_MAX) return false;
            uint64_t next = 0;
            for (const auto& sp : source) {
                if (count == kMax || sp.dst != next || !sp.bytes || (sp.bytes & 1) || sp.bytes > bytes - next ||
                    sp.offset > (uint64_t) INT64_MAX - sp.bytes) return false;
                spans[count++] = {sp.offset, sp.bytes, next};
                next += sp.bytes;
            }
            return next == bytes;
        }

        bool read(int fd, uint8_t* dst, uint64_t begin, uint64_t bytes) const {
            const uint64_t end = begin + bytes;
            for (size_t i = 0; i < count; ++i) {
                const auto& sp = spans[i];
                const uint64_t lo = std::max(begin, sp.dst), hi = std::min(end, sp.dst + sp.bytes);
                if (lo < hi && !platform::pread_all(fd, dst + (lo - begin), hi - lo, sp.offset + (lo - sp.dst)))
                    return false;
            }
            return true;
        }
    };

    bool split(uint8_t* dst, uint64_t bytes, uint64_t off, int lanes, const Layer* layer) {
        const uint64_t step = bytes / lanes / kAlign * kAlign;
        for (int i = 1; i < lanes; ++i) {
            auto& p = parts_[i - 1];
            p.layer = layer;
            p.dst = dst + i * step;
            p.off = off + i * step;
            p.bytes = i + 1 == lanes ? bytes - i * step : step;
            p.start.release();
        }
        bool ok = layer ? layer->read(fd_, dst, off, step) : platform::pread_all(fd_, dst, step, off);
        // Drain every write, even when a range failed or ended early.
        for (int i = 0; i < lanes - 1; ++i) {
            parts_[i].done.acquire();
            ok = parts_[i].ok && ok;
        }
        return ok;
    }

    int lanes_for(uint64_t bytes) const {
        if (lanes_ == 1 || bytes < 2 * kMinPart) return 1;
        return lanes_ == 4 && bytes >= 4 * kMinPart ? 4 : 2;
    }

    struct Buffered {};
    VisionReader(int fd, Buffered) : fd_(fd), direct_(-1) {}

    struct Part {
        std::thread thread;
        std::binary_semaphore start{0}, done{0};
        const Layer* layer = nullptr;
        uint8_t* dst = nullptr;
        uint64_t off = 0, bytes = 0;
        bool ok = false;
        const uint16_t* weights = nullptr;
        size_t words = 0;
        uint16_t maximum = 0;

        void run(int fd) {
            for (;;) {
                start.acquire();
                if (weights) {
                    maximum = vision_weight_peak(weights, words);
                    weights = nullptr;
                } else {
                    if (!dst) return;
                    ok = layer ? layer->read(fd, dst, off, bytes) : platform::pread_all(fd, dst, bytes, off);
                    layer = nullptr;
                    dst = nullptr;
                }
                done.release();
            }
        }
        ~Part() {
            if (!thread.joinable()) return;
            dst = nullptr;
            start.release();
            thread.join();
        }
    };
    static constexpr uint64_t kMinPart = 8ull << 20;
    Part parts_[3];
    int lanes_ = 1;
    static constexpr uint64_t kAlign = 4096, kChunk = 4ull << 20, kDirect = 128ull << 20;
    int fd_, direct_;
    uint8_t* scratch_ = nullptr;
};

}  // namespace basalt::models::mistral5
