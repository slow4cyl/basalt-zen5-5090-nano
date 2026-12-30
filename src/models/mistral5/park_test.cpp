// Exercise a short host branch and an immediate overwrite on a nonblocking session stream.
#include "models/mistral5/park.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    using namespace basalt;
    namespace park = models::mistral5::park;
    constexpr size_t segment = core::ConversationBuffer::segment_bytes;
    constexpr size_t row = 256, cut = segment - row, bytes = segment + row;
    core::ConversationKv k;
    k.head_dim = row;
    k.prefix = std::make_shared<core::ConversationPrefix>();
    k.prefix->host_copy = true;
    k.prefix->storage.resize(segment, 0x12);
    k.prefix_limit = cut - 1;
    k.k.resize(bytes - k.prefix_limit, 0x34);
    if (park::usable(k, bytes, 0, {})) return std::fprintf(stderr, "accepted a split row\n"), 1;
    k.prefix_limit = cut;
    k.k.pop_back();
    if (!park::usable(k, bytes, 0, {})) return std::fprintf(stderr, "refused an intact row\n"), 1;
    if (park::restore(k, [](const uint8_t*, size_t, size_t) { return true; }, segment))
        return std::fprintf(stderr, "skipped past the cut\n"), 1;

    // Real 6,544-byte rows straddle both immutable segment cuts. The
    // suffix is private. A resumed copy may start on either side.
    {
        constexpr size_t stride = 6544, total = (2 * segment / stride + 1) * stride;
        core::ConversationKv linked;
        linked.head_dim = stride;
        linked.prefix = std::make_shared<core::ConversationPrefix>(k.prefix);
        linked.prefix->host_copy = true;
        linked.prefix->storage.resize(segment, 0x56);
        linked.k.resize(total - 2 * segment, 0x78);
        if (!park::usable(linked, total, 0, {})) return std::fprintf(stderr, "refused an intact parent\n"), 1;
        for (size_t start : {size_t(0), segment - 1, segment, segment + 1, 2 * segment}) {
            size_t cursor = start;
            if (!park::restore(linked, [&](const uint8_t* p, size_t n, size_t at) {
                    if (at != cursor || !n || n > total - at) return false;
                    for (size_t i = 0; i < n; ++i)
                        if (p[i] != (at + i < segment ? 0x12 : at + i < 2 * segment ? 0x56 : 0x78)) return false;
                    cursor += n;
                    return true;
                }, start) || cursor != total) return std::fprintf(stderr, "bad parent or child range\n"), 1;
        }
        // The selected row can end on any side of either physical join.
        // Starts include byte-identical residuals from a previously restored owner.
        for (size_t end : {stride, (segment / stride) * stride, (segment / stride + 1) * stride,
                           (2 * segment / stride) * stride, total}) {
            for (size_t at : {size_t(0), segment - 1, segment, segment + 1, 2 * segment}) {
                const size_t start = std::min(at, end);
                size_t cursor = start;
                if (!park::upload_bytes(linked, end, start, [&](const uint8_t* data, size_t n, size_t off) {
                    if (off != cursor || !n || off > end || n > end - off) return false;
                    const uint8_t byte = off < segment ? 0x12 : off < 2 * segment ? 0x56 : 0x78;
                    if (data[0] != byte || data[n-1] != byte) return false;
                    if (off < segment && off + n > segment) return false;
                    if (off < 2 * segment && off + n > 2 * segment) return false;
                    cursor += n;
                    return true;
                }) || cursor != end) return std::fprintf(stderr, "bad clipped composite range\n"), 1;
            }
        }
        size_t calls = 0;
        if (park::upload_bytes(linked, total, 0, [&](const uint8_t*, size_t, size_t off) {
            ++calls;
            return off < segment;
        }) || calls != 2) return std::fprintf(stderr, "failed clipped child reached suffix\n"), 1;
        size_t seen = 0;
        if (park::restore(linked, [&](const uint8_t*, size_t, size_t at) {
                ++seen;
                return at < segment;
            }) || seen != 2) return std::fprintf(stderr, "failed child copy reached suffix\n"), 1;
        linked.prefix_limit = total - stride;
        if (park::usable(linked, total, 0, {})) return std::fprintf(stderr, "short composite range\n"), 1;
        linked.prefix_limit = 0;
        k.prefix->valid = false;
        if (park::usable(linked, total, 0, {})) return std::fprintf(stderr, "invalid parent used\n"), 1;
        k.prefix->valid = true;
        k.prefix->shared = 1;
        if (park::usable(linked, total, 0, {})) return std::fprintf(stderr, "borrowed parent used\n"), 1;
        k.prefix->shared = 0;
    }

    cudaStream_t stream;
    uint8_t* cells = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
    std::vector<uint8_t> result(bytes), expected(bytes, 0x12);
    std::fill(expected.begin() + cut, expected.end(), 0x34);
    bool ok = cudaMalloc(reinterpret_cast<void**>(&cells), bytes) == cudaSuccess &&
              park::upload(k, cells, bytes, stream, 0) && cudaStreamQuery(stream) == cudaSuccess &&
              cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected;
    // Mark the skipped range, overwrite the rest, then restore the last intact row and the private suffix.
    constexpr size_t skip = cut - row;
    std::fill_n(expected.begin(), skip, 0x56);
    ok = ok && park::upload(k, cells, bytes, stream, 0) &&
         cudaMemsetAsync(cells, 0x56, bytes, stream) == cudaSuccess &&
         park::upload(k, cells, bytes, stream, skip) && cudaStreamQuery(stream) == cudaSuccess &&
         cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected;
    // Materializing a prefix must leave both neighbouring bytes untouched.
    core::ConversationPrefix saved;
    saved.storage.resize(8194, 0x78);
    saved.shared = saved.storage.size() - 1;
    ok = ok && park::preserve(saved, 1, [&](uint8_t* p, size_t n, size_t at) {
        return park::download(p, cells + at, n);
    }) && saved.shared == 1 && saved.storage.visit(0, saved.storage.size(), [&](const uint8_t* p, size_t n, size_t at) {
        for (size_t i = 0; i < n; ++i) {
            const size_t j = at + i;
            if (p[i] != (j == 0 || j + 1 == saved.storage.size() ? 0x78 : expected[j])) return false;
        }
        return true;
    });
    // An acknowledged upload must be complete through its last requested byte.
    // Existing bytes on either side of the interval stay untouched.
    for (size_t through : {row, cut - row, cut, cut + row, bytes}) {
        for (size_t held : {size_t(0), std::min(through, cut - row), std::min(through, cut)}) {
            std::fill(expected.begin(), expected.end(), 0x9a);
            std::fill(expected.begin() + held, expected.begin() + std::min(through, cut), 0x12);
            if (through > cut) std::fill(expected.begin() + cut, expected.begin() + through, 0x34);
            ok = ok && cudaMemsetAsync(cells, 0x9a, bytes, stream) == cudaSuccess &&
                 park::upload(k, cells, through, stream, held) && cudaStreamQuery(stream) == cudaSuccess &&
                 cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected;
        }
    }
    // A fully private image is truncated without changing the owner or its size.
    {
        core::ConversationKv flat;
        flat.k.resize(bytes, 0x71);
        std::fill(expected.begin(), expected.end(), 0x92);
        std::fill_n(expected.begin(), segment, 0x71);
        ok = ok && cudaMemsetAsync(cells, 0x92, bytes, stream) == cudaSuccess &&
             park::upload(flat, cells, segment, stream, 0) && cudaStreamQuery(stream) == cudaSuccess &&
             cudaMemcpy(result.data(), cells, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && result == expected &&
             flat.k.size() == bytes;
    }
    // Fail the second write and require immediate refusal. No accepted range
    // reaches the bytes the caller intended to leave private.
    size_t seen = 0;
    ok = ok && !park::upload_bytes(k, cut + row, 0, [&](const uint8_t*, size_t n, size_t at) {
        ++seen;
        return at == 0 && n == cut;
    }) && seen == 2;
    auto accepted = [](const uint8_t*, size_t, size_t) { return true; };
    ok = ok && !park::upload_bytes(k, cut - row, cut, accepted) &&
         !park::upload_bytes(k, bytes + 1, 0, accepted) && k.prefix_limit == cut &&
         k.k.size() == bytes - cut && k.prefix->storage.size() == segment;
    cudaFree(cells);
    cudaStreamDestroy(stream);
    if (!ok) std::fprintf(stderr, "parked branch transfer or overwrite failed\n");
    return ok ? 0 : 1;
}
