// Private launches and the single-session sparse index layout.
#pragma once
#include "basalt/models/mistral5/kernels.hpp"

namespace basalt::models::mistral5 {

// A successor's padding can repeat the preceding scale when it shares
// a sector with that successor's 128th byte. Target successors are even,
// draft successors odd. The 132-byte keys and all K/V rows stay canonical.
// PooledKv::add_cells rounds each field up to 16 bytes.
struct IndexEcho {
    static constexpr int layers = 8;
    static constexpr size_t index = (kIdxRowBytes + 15) & ~size_t{15};
    static constexpr size_t block = kv_row_bytes(KvFmt::Int8) + index;
    static constexpr size_t stride = layers * block + kv_row_bytes(KvFmt::Bf16) + index;
    static_assert(kIdxRowBytes == 132 && index == 144 && block == 672 && stride == 6544);

    static bool target_layer(const SdsaCache& c) {
        return c.fmt == KvFmt::Int8 && c.cs == (int64_t) stride && !c.idx_cs &&
               c.kv && !((uintptr_t) c.kv & 31) && c.idx == c.kv + kv_row_bytes(KvFmt::Int8);
    }
    static bool draft_layer(const SdsaCache& c) {
        return c.fmt == KvFmt::Bf16 && c.cs == (int64_t) stride && !c.idx_cs &&
               c.kv && !((uintptr_t) c.kv & 31) && c.idx == c.kv + kv_row_bytes(KvFmt::Bf16);
    }
    static bool fits(const uint8_t* cells, int64_t cs, const SdsaCache* target, size_t count, const SdsaCache& mtp) {
        if (!cells || cs != (int64_t) stride || !target || count != layers) return false;
        for (int i = 0; i < layers; ++i)
            if (target[i].kv != cells + i * block || !target_layer(target[i])) return false;
        return mtp.kv == cells + layers * block && draft_layer(mtp);
    }
};

class Mistral5Model;
bool index_echo_enabled(const Mistral5Model& m, const uint8_t* cells, int64_t cs, const SdsaCache* target,
                        size_t count, const SdsaCache& mtp);

// Rebuild only the uploaded bytes [held, positions * stride). Existing
// snapshots need no marker, and their padding is never used as input.
bool restore_index_echo(uint8_t* cells, int64_t positions, size_t held, void* stream);

// Private calls require consecutive positions. The public API keeps arbitrary
// position arrays and never reads or writes beyond kIdxRowBytes.
void sdsa_index_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                        const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                        void* stream, bool fragments, bool echo);
void sdsa_index_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                       const SdsaCache& c, int64_t max_keys, float* scores, int64_t ld, void* stream,
                       bool fragments, bool echo);

// One complete narrow window with the original 1M selection workspace.
// A declined launch leaves the output and scratch untouched.
bool sdsa_topk_narrow(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int32_t* sel,
                       void* scratch, void* stream);

// Same contract as idx_panel_select. Optional disjoint storage after the prompt's
// reserved QKV rows can hold four score grids at 256K or just the retry lists at
// 512K and 1M. A null or short reservation keeps the ordinary 32-row loop.
bool idx_panel_select_staged(const float* queries, const float* qw, const int32_t* pos, const uint32_t* keys, int rows,
                             int live, float* scores, int ld, int32_t* sel, void* scratch, void* stream,
                             float* spare, size_t spare_floats);

// A consecutive prompt group starting at position first. A false return
// leaves the group to sdsa_attend_rows with its original position array.
bool sdsa_attend_selected(const float* q, int64_t ld_q, const int32_t* sel, int64_t first, int rows, int heads,
                          int top_k, float scale, const SdsaCache& c, float* out, void* stream);

// Consecutive K and V heads start at kv[r * ld]. KV, index keys, query
// codes and weights occupy disjoint storage. The original strides apply.
void sdsa_window_store(const float* kv, int64_t ld, const float* q, const float* kw, int64_t ld_kw,
                       const float* kn, const float* kb, float eps, const int32_t* pos, int rows, int heads,
                       float head_scale, const SdsaCache& c, float* qf, float* qw, void* stream, bool fragments,
                       bool echo = false);

}  // namespace basalt::models::mistral5
