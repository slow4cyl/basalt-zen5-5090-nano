// src/models/mistral5/prompt_pass_test.cpp - adjacent prompt pieces can share staging.
#include "models/mistral5/prompt_pass.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_cpu_plan.hpp"

#include "models/mistral5/prompt_refill.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

namespace {

constexpr bool check_retry_streams() {
    constexpr uint64_t row = 3 * 3072 * sizeof(float) + 2 * sizeof(int32_t);
    constexpr uint64_t room = ~uint64_t(0);
    for (int n : {10241, 11000, 12288, 13500, 14855, 15001, 15360, 16383, 16384}) {
        const int want = (n + 511) / 512 * 512;
        if (retry_stream_bytes(n, want, row, room)) return false;
        for (int chunks : {2, 4}) {
            const int width = want / chunks;
            const uint64_t bytes = (chunks - 1) * width * row;
            if (retry_stream_bytes(n, width, row, bytes) != bytes ||
                retry_stream_bytes(n, width, row, bytes - 1) ||
                retry_stream_bytes(n, width, room, room) ||
                prompt_pass(n, 16384, width, chunks).chunks != chunks) return false;
        }
    }
    return !retry_stream_bytes(10240, 2560, row, room) &&
           !retry_stream_bytes(16385, 8192, row, room) &&
           !retry_stream_bytes(12288, 4096, row, room) &&
           !retry_stream_bytes(14855, 1920, row, room) &&
           !retry_stream_bytes(14855, 0, row, room) &&
           !retry_stream_bytes(14335, 4096, row, room) &&
           retry_stream_bytes(14336, 4096, row, room) == 3 * 4096 * row;
}
static_assert(check_retry_streams());

constexpr bool check_joined_room() {
    constexpr uint64_t needed = (384ull << 20) + 8192;
    for (int n : {-1, 0, 32, 320, 16384, 20480, 20481, 24575, 32767, 32768, 32769, 65536}) {
        const bool fits = n > 20480 && n <= 32768;
        if (joined_update_room(16384, n, 2, needed, 4096) != fits ||
            joined_update_room(16384, n, 1, needed, 4096) ||
            joined_update_room(16384, n, 3, needed, 4096) ||
            joined_update_room(8192, n, 2, needed, 4096) ||
            joined_update_room(16384, n, 2, needed - 256, 4096) ||
            joined_update_room(16384, n, 2, needed + 1, 4096) ||
            joined_update_room(16384, n, 2, needed, 0) ||
            joined_update_room(16384, n, 2, needed, 257) ||
            joined_update_room(16384, n, 2, 0, uint64_t(-256))) return false;
    }
    return joined_update_room(16384, 24575, 2, 542224128, 4096) &&
           joined_update_room(16384, 32767, 2, 595701504, 4096) &&
           !joined_update_room(16384, 32768, 2, 168865536, 4096) &&
           !joined_update_room(16384, 26562, 2, 168865536, 4096);
}
static_assert(check_joined_room());

// Queue every layer once, and never reuse either bank before its previous owner has launched.
constexpr bool check_stage_ahead() {
    for (bool shared : {false, true}) {
        for (bool delayed : {false, true}) {
            const int ahead = prompt_transfers(shared ? 1 : 2, false, delayed ? kSelectiveRows + 1 : kSelectiveRows).ahead;
            if (ahead != (shared || delayed ? 1 : 2)) return false;
            for (int layers : {1, 2, 3, 27, 28}) {
                int bank[2] = {-1, -1};
                for (int l = 0; l < std::min(layers, ahead); ++l) bank[l & 1] = l;
                for (int l = 0; l < layers; ++l) {
                    if (bank[l & 1] != l) return false;
                    bank[l & 1] = -1;
                    const int next = l + ahead;
                    if (next < layers) {
                        if (bank[next & 1] != -1 || (shared && bank[1 - (next & 1)] != -1)) return false;
                        bank[next & 1] = next;
                    }
                }
                if (bank[0] != -1 || bank[1] != -1) return false;
            }
        }
    }
    return true;
}

static_assert(check_stage_ahead());

// Early copies must never alias the previous layer or its read pad.
// The first layer can reach the shared portion before the second is queued.
constexpr bool verify_short_staging() {
    constexpr auto bytes = 3342336ull;
    constexpr int p = ShortStaging::prefix;
    for (int rows = 321; rows <= 1024; ++rows) {
        if (initial_prompt_layers(rows) != 1) return false;
        for (int l = 1; l < 28; ++l)
            if (prompt_ahead(l, rows) > p) return false;
    }
    if (ShortStaging::offset(1, 0, bytes) < p * bytes + ShortStaging::pad) return false;
    if (ShortStaging::offset(0, p, bytes) < ShortStaging::offset(1, p - 1, bytes) + bytes + ShortStaging::pad)
        return false;
    for (int k = p; k < 512; ++k) {
        if (ShortStaging::offset(0, k, bytes) != ShortStaging::offset(1, k, bytes)) return false;
        if (ShortStaging::bytes(k + 1, bytes) != ShortStaging::offset(0, k, bytes) + bytes + ShortStaging::pad)
            return false;
    }
    return true;
}
static_assert(verify_short_staging());
static_assert(!selective_suffix(17000, 129, 129) && !selective_suffix(17000, 320, 320));
static_assert(selective_suffix(17000, 321, 321));

constexpr int piece = 16384, half = piece / 2;

// A peer window tail can follow one or several complete pieces, or be the entire remaining read.
static_assert(prompt_bulk_rows(1024, piece, kPromptChunkFromPeer) == 1024);
static_assert(prompt_bulk_rows(piece + 1024, piece, kPromptChunkFromPeer) == piece);
static_assert(prompt_bulk_rows(2 * piece + 1024, piece, kPromptChunkFromPeer) == 2 * piece);
static_assert(prompt_bulk_rows(piece + 1025, piece, kPromptChunkFromPeer) == piece + 1025);
static_assert(prompt_bulk_rows(piece + 321, piece, kPromptChunkFrom) == piece + 321);
static_assert(prompt_lookahead(piece + 81, piece, true) == piece + 81);

// A peer pass or long RAM read still uses both banks when available, but never queues
// layer one ahead of the first expert products. An external loan leaves only one bank.
constexpr bool check_transfers() {
    for (int banks : {1, 2}) {
        for (int rows : {0, 10240, 10241, 14855, 14856, 16384}) {
            const auto peer = prompt_transfers(banks, true, rows);
            if (peer.ahead != 1 || !peer.at_router) return false;
            const auto ram = prompt_transfers(banks, false, rows);
            if (rows > 10240) {
                if (ram.ahead != 1 || !ram.at_router) return false;
            } else if (ram.ahead != banks || ram.at_router) return false;
        }
    }
    return true;
}
static_assert(check_transfers());

constexpr PromptPass plan(int remaining, int capacity = 5, int width = half, bool alone = true) {
    return prompt_pass(prompt_lookahead(remaining, piece, alone), piece, width, capacity);
}

// A short stream can hold the end of a joined solo read, but not an intervening full chunk.
bool check_rides() {
    const auto take = [](int n, int width, int cap, bool joined, int ride, int available) {
        const int offered = prompt_pass_rows(n, piece, width, cap, joined, available ? ride : 0);
        return std::min(offered, width * pass_chunks(offered, width, cap, available, 16));
    };
    return take(piece + 321, piece, 1, false, 321, 512) == piece + 321 &&
           take(2 * piece + 4096, piece, 2, true, 4096, 4096) == 2 * piece + 4096 &&
           take(2 * piece + 321, half, 4, false, 321, 512) == 2 * piece + 321 &&
           take(4 * piece + 321, half, 8, true, 321, 512) == 4 * piece + 321 &&
           take(3 * piece + 321, piece, 2, true, 321, 512) == 2 * piece &&
           take(piece + 321, piece, 1, false, 321, 0) == piece &&
           take(piece + 513, piece, 1, false, 513, 512) == piece &&
           take(2 * piece, piece, 1, false, 321, 512) == piece &&
           take(piece + 16, piece, 1, false, 0, 512) == piece;
}

static_assert(prompt_capture(9530, 9545, 0, 9545, 8192, 3, 16).rows_in(1) == 1338);
static_assert(prompt_capture(8192, 8210, 0, 8210, 8192, 3, 16).rows_in(0) == 8192);
static_assert(prompt_capture(8193, 8210, 0, 8210, 8192, 3, 16).chunk < 0);
static_assert(prompt_capture(8150, 8210, 0, 8192, 8192, 3, 16).chunk < 0);
static_assert(prompt_capture(42100, 42128, 32768, 9360, 8192, 3, 16).rows_in(1) == 1140);
static_assert(prompt_capture(4050, 4096, 0, 4096, 4096, 17, 16).chunk < 0);

static_assert(preceding_prompt_chunk(16384 + 435, 16384, 2, 320).rows_in(0) == 16384);
static_assert(preceding_prompt_chunk(16384 + 4039, 16384, 2, 320).rows_in(0) == 16384);
static_assert(preceding_prompt_chunk(16384 + 14839, 16384, 2, 320).rows_in(0) == 16384);
static_assert(preceding_prompt_chunk(3 * 8192, 8192, 3, 320).rows_in(1) == 8192);
static_assert(preceding_prompt_chunk(3 * 4096 + 321, 4096, 4, 320).rows_in(2) == 4096);
static_assert(preceding_prompt_chunk(3 * 4096 + 320, 4096, 4, 320).chunk < 0);
static_assert(preceding_prompt_chunk(4096 + 435, 4096, 3, 320).chunk < 0);
static_assert(preceding_prompt_chunk(8192, 8192, 1, 320).chunk < 0);
static_assert(preceding_prompt_chunk(32768, 16384, 1, 320).chunk < 0);
static_assert(preceding_prompt_chunk(32768, 2048, 16, 320).chunk < 0);
static_assert(preceding_prompt_chunk(32768, 0, 0, 320).chunk < 0);
static_assert(preceding_prompt_chunk(32768, 16384, 2, -1).chunk < 0);
static_assert(preceding_prompt_chunk(1, 8192, 2, 320).chunk < 0);

static_assert(prompt_windows(400, 0, true, true, false));
static_assert(!prompt_windows(401, 0, true, true, false));
static_assert(!prompt_windows(321, 0, false, true, false));
static_assert(!prompt_windows(321, 0, true, false, false));
static_assert(prompt_windows(321, 703, true, true, false));
static_assert(!prompt_windows(321, 704, true, true, false));

static_assert(prompt_windows(768, 256, true, true, true));
static_assert(!prompt_windows(769, 0, true, true, true));
static_assert(!prompt_windows(768, 257, true, true, true));
static_assert(!prompt_windows(600, 0, false, true, true));
static_assert(!prompt_windows(600, 0, true, false, true));

// The server holds back the last token for sampling.
static_assert(plan(16465 - 1).chunks == 2);
static_assert(plan(16466 - 1).rows == piece + 81 && plan(16466 - 1).chunks == 3);
static_assert(plan(16559 - 1).rows == piece + 174);
static_assert(plan(24577 - 1).rows == piece + half);
static_assert(plan(32407 - 1, 3).rows == 3 * half && plan(32407 - 1, 4).rows == 32406);
static_assert(plan(2 * piece + 80).rows == 2 * piece && plan(2 * piece + 80).chunks == 4);
static_assert(plan(2 * piece + 81, 4).rows == piece && plan(2 * piece + 81, 5).rows == 2 * piece + 81);
static_assert(plan(32980 - 1).chunks == 5 && plan(32980 - 1).rows == 32979);
static_assert(plan(56018 - 1, 4).rows == 2 * piece && plan(56018 - 1 - 2 * piece, 4).rows == piece + 6865);

// Apply the session's capacity and window limits to either planner.
int taken(int rows, int width, int capacity) {
    if (rows <= 320) return std::min(rows, 16);
    int n = std::min(capacity, (rows + width - 1) / width);
    if (n > 1 && rows - (n - 1) * width <= 16) --n;
    return std::min(rows, n * width);
}

// The previous planner could attach only the final half-piece to an existing pair.
int previous(int remaining, int width, int capacity, bool alone) {
    const bool tail = alone && width == half && remaining > piece + 80 && remaining <= piece + half;
    return taken(tail ? remaining : std::min(remaining, piece), width, capacity);
}

static_assert(plan(5 * half + 80, 6).rows == 2 * piece);
static_assert(plan(5 * half + 81, 5).rows == 2 * piece);
static_assert(plan(5 * half + 81, 6).rows == 5 * half + 81);
static_assert(plan(3 * piece, 6).rows == 3 * piece);
static_assert(plan(3 * piece + 1, 6).rows == 2 * piece);

static_assert(joined_pass(4 * piece, piece, half, 8).rows == 4 * piece);
static_assert(joined_pass(4 * piece, piece, half, 7).rows < 4 * piece);
static_assert(joined_pass(3 * piece + 321, piece, half, 7).rows == 3 * piece + 321);
static_assert(joined_pass(3 * piece + 320, piece, half, 7).rows <= 3 * piece);

constexpr uint64_t pair_stride = 604110848, pair_pad = 4096;
constexpr uint64_t pair_room = 2 * pair_stride + 2 * pair_pad;
static_assert(!pair_prompt_fit(pair_stride - 256, pair_room, pair_pad));
static_assert(!pair_prompt_fit(pair_stride, pair_room, 0));
static_assert(!pair_prompt_fit(pair_stride, pair_room, 255));
static_assert(!pair_prompt_fit(pair_stride, pair_room - 256, pair_pad));
static_assert(!pair_prompt_fit(pair_stride, pair_room + 1, pair_pad));
static_assert(!pair_prompt_fit(pair_stride, pair_room, 1ull << 63));
static_assert(pair_prompt_fit(pair_stride, pair_room, pair_pad));
static_assert(pair_prompt_fit(pair_stride, pair_room + 256, pair_pad));

constexpr int pair_full = 6 * piece + 159;
static_assert(pair_prompt_interior(pair_full, 0, pair_full, piece, 1, piece));
static_assert(pair_prompt_interior(8 * piece + 31, 4 * piece, 4 * piece + 31, piece, 1, piece));
static_assert(!pair_prompt_interior(pair_full, 0, pair_full - 1, piece, 1, piece));
static_assert(!pair_prompt_interior(pair_full, -1, pair_full + 1, piece, 1, piece));
static_assert(!pair_prompt_interior(pair_full, 16, pair_full - 16, piece, 1, piece));
static_assert(!pair_prompt_interior(pair_full, 0, pair_full, half, 1, piece));
static_assert(!pair_prompt_interior(pair_full, 0, pair_full, piece, 2, piece));
static_assert(!pair_prompt_interior(pair_full, 0, pair_full, piece, 1, half));
static_assert(!pair_prompt_interior((1 << 20) + 1, 0, (1 << 20) + 1, piece, 1, piece));

bool check_pair_prefix() {
    for (int full = 1; full < 64; ++full) for (int tail = 0; tail <= 321; ++tail) {
        const int total = full * piece + tail;
        for (int room = 0; room <= 3; ++room) {
            int done = 0, grouped = 0;
            while (done < full * piece) {
                const bool join = pair_prompt_interior(total, done, total - done, piece, 1, piece) &&
                                  pair_prompt_fit(pair_stride, room * pair_stride + 2 * pair_pad, pair_pad);
                if (join && done + 2 * piece > (full - 2) * piece) return false;
                done += (join ? 2 : 1) * piece;
                if (join) ++grouped;
            }
            const int pairs = room < 2 || tail < 1 || tail > 320 || full < 4 ? 0 : (full - 2) / 2;
            if (done != full * piece || total - done != tail || grouped != pairs) return false;
        }
    }
    return true;
}

constexpr int triple_read = 16 * piece + 31;
static_assert(prompt_three_prefix(triple_read, 0, triple_read, half, 3, piece));
static_assert(prompt_three_prefix(triple_read, 27 * half, 5 * half + 31, half, 3, piece));
static_assert(!prompt_three_prefix(triple_read, 30 * half, piece + 31, half, 3, piece));
static_assert(!prompt_three_prefix(triple_read, 0, triple_read - 1, half, 3, piece));
static_assert(!prompt_three_prefix(triple_read, half, triple_read - half, half, 3, piece));
static_assert(!prompt_three_prefix(triple_read, 0, triple_read, 4096, 3, piece));
static_assert(!prompt_three_prefix(triple_read, 0, triple_read, half, 2, piece));
static_assert(!prompt_three_prefix(triple_read, 0, triple_read, half, 4, piece));
static_assert(!prompt_three_prefix(triple_read, 0, triple_read, half, 3, 3 * half));
static_assert(!prompt_three_prefix(4 * piece, 0, 4 * piece, half, 3, piece));
static_assert(!prompt_three_prefix(4 * piece + 321, 0, 4 * piece + 321, half, 3, piece));
static_assert(!prompt_three_prefix(triple_read + half, 0, triple_read + half, half, 3, piece));

// Record exclusive ends of every chunk and every window (negative).
// The final staged pass must also start and stop at the same positions.
bool check_three_prefix() {
    for (int pairs = 1; pairs < 64; ++pairs) {
        for (int tail = 1; tail <= 320; ++tail) {
            const int total = pairs * piece + tail;
            int ends[2][160]{}, count[2]{}, last[2]{}, stop[2]{};
            for (int side : {0, 1}) {
                int sweeps = 0;
                for (int at = 0; at < total;) {
                    const int offer = prompt_lookahead(total - at, piece, true);
                    const bool window = offer <= 320;
                    int take = std::min(offer, 16);
                    if (!window) {
                        int n = prompt_pass_rows(offer, piece, half, 3, false, 0);
                        if (side && prompt_three_prefix(total, at, offer, half, 3, n)) n = 3 * half;
                        take = std::min(n, half * pass_chunks(n, half, 3, 0, 16));
                        ++sweeps;
                        last[side] = at;
                        stop[side] = at + take;
                    }
                    if (take <= 0 || take > offer) return false;
                    for (int n = 0; n < take; n += half) {
                        if (count[side] == 160) return false;
                        const int end = at + std::min(take, n + half);
                        ends[side][count[side]++] = window ? -end : end;
                    }
                    at += take;
                }
                if (sweeps != pairs - side * ((pairs - 1) / 3)) return false;
            }
            if (last[0] != total - tail - piece || stop[0] != (tail <= 80 ? total - tail : total) ||
                last[0] != last[1] || stop[0] != stop[1] || count[0] != count[1] ||
                !std::equal(ends[0], ends[0] + count[0], ends[1])) return false;
        }
    }
    return true;
}

bool refill_check() {
    struct Tier {
        struct Location { const void* dev; };
        uint8_t blob[4]{};
        bool pinned = true;
        bool closed_wanted(int) const { return false; }
        Location locate(int, int e) const { return {e < 4 ? nullptr : blob}; }
        const uint8_t* pinned_blob(int, int e) const { return pinned ? blob + e : nullptr; }
    } tier;
    PromptRefill r;
    if (r.plan(tier, 3) || r.count || !r.plan(tier, 5) || r.count != 4) return false;
    uint8_t first[4]{}, rest[6]{};
    for (int n = 0; n < 10; ++n) {
        auto* p = r.ptr(first, rest, 5, n / 5, n % 5, 1);
        if (p != (n < 4 ? first + n : rest + (n - 4))) return false;
    }
    tier.pinned = false;
    if (r.plan(tier, 5) || r.count) return false;
    return r.final_pass(half, half, half, half + 16, true, 0, 0, 16) &&
           !r.final_pass(half, half, half, half + 17, true, 0, 0, 16) &&
           !r.final_pass(half, half, half, half, false, 1, 0, 16);
}

// A three-buffer pass may regroup whole chunks. Keep all short tails unchanged.
bool check(int remaining, int width, int capacity, bool alone) {
    const PromptPass p = plan(remaining, capacity, width, alone);
    const int first = previous(remaining, width, capacity, alone);
    const int second = previous(remaining - first, width, capacity, alone);
    const int got = taken(p.rows, width, capacity);
    if (alone && width * 4 == piece && remaining >= 2 * piece)
        return got == (capacity >= 8 ? first + second : first);
    const bool eligible = alone && width == half && remaining > piece + half;
    if (eligible && capacity >= 6 && remaining > 5 * half + 80 && remaining <= 3 * piece) {
        const int third = previous(remaining - first - second, width, capacity, alone);
        return got == first + second + third && got == remaining;
    }
    if (eligible && capacity == 3 && (remaining % half == 0 || remaining % half > 320))
        return got == 3 * half;
    if (!eligible || capacity < 4) return got == first;
    const bool fits = first + second <= capacity * width;
    return got == (fits ? first + second : first);
}

// Keep live rows, the guard chunk and any bytes past the aligned end
// outside every temporary buffer.
constexpr int64_t chunk_bytes = 4096LL * (3 * 3072 + 2) * 4;
constexpr int64_t high = 1043037;
constexpr auto offset(int n, int64_t p, int64_t end = high, int64_t stride = 6544) {
    return prompt_tail_offset(4096, n, n * 4096, p, end, high, stride, chunk_bytes);
}
static_assert(offset(3, 36864) > 0 && offset(3, 36864) % 256 == 0);
static_assert(offset(3, 36864) + 3 * chunk_bytes <= high * 6544);
static_assert(offset(3, 966656) == 0 && offset(3, 966656 - 7 * 4096) > 0);
static_assert(!offset(3, 1) && !offset(3, -4096) && !offset(3, high));
static_assert(!offset(3, 0, 524287) && !offset(3, 0, high + 1));
static_assert(!offset(3, 0, high, 0) && !offset(3, 0, high, INT64_MAX));
static_assert(!offset(1, 0) && !offset(5, 0));
static_assert(!prompt_tail_offset(4096, 3, 12287, 0, high, high, 6544, chunk_bytes));
static_assert(!prompt_tail_offset(8192, 2, 16384, 0, high, high, 6544, chunk_bytes));
static_assert(!prompt_tail_offset(4096, 3, 12288, 0, high, high, 6544, chunk_bytes - 1));
static_assert(!prompt_tail_offset(4096, 3, 12288, 0, high, high, 6544, INT64_MAX));

// Cost of the unchanged 4K layout vs the compacted planes. Preserve all
// 32 score rows per million-position key bucket and the original margin.
constexpr bool check_fourth() {
    constexpr uint64_t word = 4, rows = 4096, x = rows * 3072 * word;
    constexpr uint64_t old_bytes = 3 * x + (2 * x + 64 * 1048576);
    constexpr uint64_t packed = 32 * 1048576 * word;
    constexpr uint64_t room = old_bytes + 2 * chunk_bytes;
    return old_bytes - packed == 176 * 1048576 &&
           fourth_stream_fits(room, old_bytes, chunk_bytes, old_bytes, packed) &&
           !fourth_stream_fits(room - 1, old_bytes, chunk_bytes, old_bytes, packed) &&
           !fourth_stream_fits(room, old_bytes, chunk_bytes, old_bytes, old_bytes - chunk_bytes + 1) &&
           !fourth_stream_fits(0, old_bytes, chunk_bytes, old_bytes, packed) &&
           !fourth_stream_fits(room, old_bytes, chunk_bytes, packed, old_bytes);
}
static_assert(check_fourth());
static_assert(prompt_four_prefix(3 * piece) == 0);
static_assert(prompt_four_prefix(3 * piece + 4096) == 0);
static_assert(prompt_four_prefix(3 * piece + 4096 + 320) == 0);
static_assert(prompt_four_prefix(3 * piece + 4096 + 321) == 3 * piece);
static_assert(prompt_four_prefix(6 * piece) == 3 * piece);
static_assert(prompt_four_prefix(6 * piece + 1) == 0);
static_assert(prompt_four_prefix(16 * piece - 993) == 15 * piece);

// Compare the exact (start, length) sequence in chunks, including the
// complete last pass. A spare stream must never change a window tail.
bool check_groups() {
    constexpr int width = 4096, period = 12 * width;
    const auto step = [](int left, int cap) {
        const int n = prompt_lookahead(left, piece, true);
        const int want = prompt_pass_rows(n, piece, width, cap, true, 0);
        return std::min(want, width * pass_chunks(want, width, cap, 0, 16));
    };
    for (int n = 1; n <= 1048576; ++n) {
        const int prefix = prompt_four_prefix(n);
        if (!prefix) continue;
        if (prefix % period || prefix >= n || n - prefix > period ||
            (n % width && n % width <= 320) || (n % piece && n % piece <= width)) return false;
        // Each full period starts at the same chunk. Compare every step
        // of the last such period for each possible suffix length.
        if (prefix != period) continue;
        // Track each boundary and the start of the pass owning the last
        // chunk. The tail can still be a single partly filled chunk.
        int ends[2][24]{};
        int last[2]{};
        for (int arm : {0, 1}) {
            int index = 0;
            for (int at = 0; at < n;) {
                const int cap = arm && at < prefix ? 4 : 3;
                const int got = step(n - at, cap);
                if (got <= 0 || (at < prefix && got != cap * width)) return false;
                last[arm] = at;
                for (int i = 0; i < got; i += width) {
                    if (index == 24) return false;
                    ends[arm][index++] = at + std::min(i + width, got);
                }
                at += got;
            }
        }
        if (last[0] != last[1] || !std::equal(ends[0], ends[0] + 24, ends[1])) return false;
    }
    return true;
}

bool check_tail() {
    for (const int stride : {1040, 5408, 6544, 10768})
        for (int cap = 2; cap <= 4; ++cap)
            for (int end = 524288; end <= high; end += 29) {
                for (int p = 0; p < end; p += cap * 4096) {
                    const auto off = offset(cap, p, end, stride);
                    const auto first = (int64_t) (p + (2 * cap + 1) * 4096) * stride;
                    const auto last = (int64_t) end * stride;
                    if (!off && (first + 255) / 256 * 256 + cap * chunk_bytes <= last) return false;
                    if (off && (off % 256 || off < first || off + cap * chunk_bytes > last)) return false;
                }
            }
    return true;
}

}  // namespace

int main() {
    if (!check_tail() || !refill_check() || !check_rides() || !check_groups()) return 1;
    int32_t bounds[513];
    PromptSet late;
    late.set();
    for (int i = 0; i <= 512; ++i) bounds[i] = i;
    for (int workers : {0, 1, 2, 8, 15, 32, 128}) {
        const auto picked = prompt_cpu_plan(bounds, late, workers);
        const int expected = workers < 2 ? 0 : std::min(kHostRows, 8 * workers);
        if ((int) picked.count() != expected || picked[expected]) return 1;
    }
    // A larger group must stay on device. Omitting the host tiles preserves the following offsets.
    for (int i = 1; i <= 512; ++i) bounds[i] += 2;
    const auto small = prompt_cpu_plan(bounds, late, 4);
    if (small[0] || !small[1] || small.count() != 32) return 1;
    prompt_cpu_omit(small, bounds);
    if (bounds[1] != 3 || bounds[33] != 3 || bounds[512] != 482) return 1;
    if (!check_three_prefix() || !check_pair_prefix()) return 1;
    for (const bool alone : {false, true})
        for (const int width : {512, 4096, 7168, half, piece})
            for (const int capacity : {1, 2, 3, 4, 5, 6, 7, 8, 32})
                for (int n = 1; n <= 4 * piece; ++n)
                    if (!check(n, width, capacity, alone)) {
                        std::printf("failed at %d rows, width %d, capacity %d, alone %d\n", n, width, capacity, (int) alone);
                        return 1;
                    }
    std::puts("Mistral 5 prompt pass checks passed");
    return 0;
}
