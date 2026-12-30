// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/deferred_restore.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_pass.hpp"
#include "models/mistral5/prompt_host.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <bitset>
#include <stdexcept>
#include <tuple>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    close_files();
    routed_close();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, pass_ev_[0], pass_ev_[1], link_ev_[0], link_ev_[1], kv_src_ready_, kv_copied_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            if (c < peer_ping_.size() && peer_ping_[c]) {
                cudaFree(peer_ping_[c]);
                peer_ping_[c] = nullptr;
            }
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&kv_copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &kv_src_ready_, &kv_copied_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    routed_measure();
    return open_bounce(err);
}

// Placement budget for the prompt buffers, excluding staging.
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows, bool joined) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum, joined);
    sum += mx::act_bytes(R, wide);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 4 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context, bool solo) {
    return buffer_bytes(g, context, solo ? (int) std::min<int64_t>(context, kStagedRows) : kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows, joined_); }

void* PromptBuffers::take(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t n = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
    if (n > left) return core::device_take(owned, bytes, ok);
    // Carve from the end. The untouched prefix holds the shallowest displaced experts.
    left -= n;
    return base + left;
}

cudaError_t PromptPath::alloc_all(bool piece) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr, joined_, fourth_, piece);
    const auto a = [&](size_t b) { return bufs_.take(b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.split_plan = (int32_t*) a(2 * (size_t) (g.n_expert + 1) * sizeof(int32_t));
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::drain_host() {
    if (host_ && host_->live) host_->join();
}

void PromptPath::free_all() {
    drain_host();
    routed_end();
    // No transfer may outlive the scratch it uses, including the initial clear on an error path.
    if (copy_) cudaStreamSynchronize(copy_);
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    // An allocation can throw between appends, before flush_copies takes the list.
    // Discard any unsent addresses before returning their backing storage.
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
    first_pending_ = false;
    pending_ = -1;
    file_ring_.begin_pass();   // drops what an unfinished pass had read ahead
    file_on_ = false;
    for (void* p : bufs_.owned) cudaFree(p);
    bufs_.owned.clear();
    bufs_.base = nullptr;
    bufs_.left = 0;
    retained_.reset();
    staging_ = nullptr;
    if (draft_stage_) cudaFree(draft_stage_);
    draft_stage_ = nullptr;
    refill_.count = 0;
    refill_last_ = refill_done_ = false;
    host_.reset();
    assisted_ = false;
    host_checked_ = false;
    stage_n_ = 0;
    shared_stage_ = false;
    scan_reported_ = false;
    selective_rows_ = 0;
    free_kv_stage();
    *w_ = Work{};
    eb_ = ExpertBufs{};
    fourth_ = false;
    pass_streams_.clear();
    pass_io_.clear();
    tail_streams_ = nullptr, tail_io_ = nullptr, tail_rows_ = 0;   // (the buffers are in bufs_)
    log_gdp_tc_summary(); gdp_tc_scr_ = nullptr, gdp_tc_bytes_ = 0;
    hold_ = false;
    small_ = false;
}

int PromptPath::pass_rows(int offered) const {
    // A following piece may reuse these buffers. Preserve a two-stream
    // limit if its own short tail could otherwise move between paths.
    // Lookahead can also hide a tail of up to 80 rows at exactly kMaxChunk.
    if (joined_ && rows_ == kStagedRows && m_.context() <= 65536 &&
        (offered == kMaxChunk || (offered % rows_ > 0 && offered % rows_ <= 320)))
        return std::min(offered, 2 * rows_);
    return prompt_pass_rows(offered, kMaxChunk, rows_, pass_cap(), joined_, tail_stream_rows() ? ride_ : 0);
}
int PromptPath::pass_rows() const { return m_.experts()->all_on_card() ? kMaxChunk : room_rows_; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err, bool text, int pass_chunks, bool small,
                       bool complete_text) {
    if (!ping_direct_peers(err)) return false;
    last_peer_ping_ = std::chrono::steady_clock::now();
    rows = std::max(rows, expect_);
    // Require room for the 96-block baseline with two batches of 16 prepared rows
    // and four barriers per block. The 144-block variant on 170 SMs uses less per block.
    const auto& shape = m_.geo().gdp;
    bool compact_card = false;
    scan_batch_ = false;
    if (text && rows >= 2048 && shape.heads == 24 && shape.n == 3 && shape.conv == 4 &&
        m_.slots() == 1 && m_.tier()->peers().empty() && !m_.tier()->spill().experts) {
        int card = 0;
        cudaDeviceProp prop{};
        scan_batch_ = cudaGetDevice(&card) == cudaSuccess && cudaGetDeviceProperties(&prop, card) == cudaSuccess &&
                      prop.major == 12 && prop.minor == 0 && prop.multiProcessorCount >= 96 &&
                      prop.sharedMemPerBlockOptin >= 73760;
        // Preserve the existing scan eligibility on other devices.
        compact_card = scan_batch_ && prop.multiProcessorCount == 170;
    }
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int piece = std::clamp(rows, 1, kMaxChunk);
    const int want = std::min(fit_, (piece + kMinChunk - 1) / kMinChunk * kMinChunk);
    const int total_rows = pass_chunks > 1 ? pass_chunks * want : rows;
    // The compact single-piece layout is private to this pass. No later
    // part may use its convolution tail for long-context index panels.
    const bool private_piece = began_ && w_->combine_early && !joined_;
    if (began_ && !aged_ && !private_piece && (!shared_stage_ || small) && rows_ >= want && (pass_chunks <= 1 || pass_cap() >= pass_chunks) &&
        tier_epoch_ == m_.tier()->backing_epoch() && take_open(st, total_rows)) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    PromptLayers kept;
    const bool loan = m_.vram_loan();
    joined_ = !loan && text && can_join(rows, kMaxChunk) && m_.slots() == 1 && m_.context() == (1 << 20) &&
              g.n_moe == 28 && g.n_expert == 512 && g.n_used == 10 && g.n_embd == 3072 &&
              g.n_latent == 768 && tier->peers().empty() && !tier->spill().experts;
    const bool save_draft = !loan && m_.slots() == 1 && rows <= kMaxChunk && rows <= rows_;
    const bool save_layers = text && save_draft && rows <= kHomeChunk && g.n_moe == 28 && g.n_expert == 512 &&
                             !tier->frozen() && tier->peers().empty() && !tier->spill().experts;
    // Do not change which reads use windows or which experts run on the CPU.
    // The shared layout needs a single chunk and the single-card RAM tier.
    const bool compact = small && save_layers && pass_chunks <= 1 && !core::current_device_unified_memory() &&
                         !m_.flags().kv_host_vmm && rows <= ShortStaging::limit &&
                         g.n_used == 10 && slot == 3342336 && rows_ * g.n_used >= 2 * (NE + 1);
    kept.third = compact;
    PromptLayers* lead = save_layers ? &kept : nullptr;
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err, save_draft, lead, /*drain_restore=*/false) ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle(/*drain_restore=*/false);
    bool shrunk = false;
    bool ext_lent = false;
    struct ExtLoanGuard {
        PromptPath* self = nullptr;
        core::ExpertTier* tier = nullptr;
        cudaStream_t st = nullptr;
        std::string* err = nullptr;
        bool active = false;
        ~ExtLoanGuard() noexcept {
            if (active && tier && tier->ext_lent_bytes() > 0) {
                try {
                    const cudaError_t se = st ? cudaStreamSynchronize(st) : cudaSuccess;
                    const cudaError_t ce = self->copy_ ? cudaStreamSynchronize(self->copy_) : cudaSuccess;
                    self->free_all();
                    std::string rerr;
                    if (se != cudaSuccess || ce != cudaSuccess) {
                        rerr = std::string("stream sync failed during ext loan unwind: ") +
                               cudaGetErrorString(se != cudaSuccess ? se : ce);
                    } else if (!tier->reclaim(rerr, true) && rerr.empty()) {
                        rerr = "failed to reclaim ext loan";
                    }
                    if (!rerr.empty() && err) {
                        if (err->empty()) *err = rerr;
                        else *err += " (" + rerr + ")";
                    }
                } catch (...) {}
            }
        }
    } ext_guard{this, tier, st, &err, false};
    const auto fallback = [&] {
        ext_guard.active = false;
        free_all();
        if (!restore_tier(st, err, boundary_)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        room_rows_ = kMaxChunk;
        return true;
    };
    bool pinned = false;
    const auto most_off = [&] {
        pinned = compact;
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) {
                if (tier->locate(l, e).dev) continue;
                ++n;
                if (pinned && !tier->pinned_blob(l, e)) pinned = false;
            }
            most = std::max(most, n);
        }
        return most;
    };
    // During an external loan the other program can already be using the reserve. Stage one layer at a time
    // and pay for the whole prompt from the remaining copies, counting only segments closed for this prompt.
    boundary_ = loan ? tier->mapped_base() : -1;
    banks_ = loan ? 1 : 2;
    uint64_t own = work_bytes(rows_) + kMargin;
    // Choose chunk width against the original budget. Spend the freed space
    // on extra streams, keeping every established chunk boundary.
    const auto ordinary = [&] { return joined_ && rows_ > kStagedRows ? buffer_bytes(g, m_.context(), rows_) + kMargin : own; };
    uint64_t normal = ordinary();
    int most = most_off();
    off_host_.assign((size_t) NL * NE, nullptr);
    routed_ = !loan && most > 0 && total_rows <= rows_ && routed_pays(total_rows);
    static_assert(ShortStaging::pad == core::ExpertCache::kReadPast);
    const auto share = [&] { return pinned && !routed_ && rows <= rows_ && most >= 256; };
    const auto stage_bytes = [&] {
        return share() ? ShortStaging::bytes(most, slot) : banks_ * (uint64_t) stage_of(most) * slot;
    };
    uint64_t spare_stage = 0;
    // Round the riding stream up for padded tile reads. Positions still start at io + rows_.
    const bool shared = !loan && most > 0;
    int tail_rows = shared && !routed_ && ride_ > 0 ? (ride_ + kMinChunk - 1) / kMinChunk * kMinChunk : 0;
    const auto tail_bytes = [&] { return tail_rows ? (uint64_t) tail_rows * kStreams * g.n_embd * 4 + 2 * rows_ * 4 : 0; };
    const auto bulk = [&] {
        return tail_rows && total_rows > ride_ && total_rows % kMaxChunk == ride_ ? total_rows - ride_ : total_rows;
    };
    rode_ = ride_ > 0;
    const auto whole = [&] {   // the chunks of the read that are not its riding piece, at the buffers' present width
        const int rem = total_rows % rows_;
        return std::max(1, (total_rows + rows_ - 1) / rows_ - (tail_rows > 0 && rem > 0 && rem <= ride_ ? 1 : 0));
    };
    const int chunks = shared ? std::min(pass_limit(), (total_rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    const int full = shared ? std::min(pass_limit(), (bulk() + rows_ - 1) / rows_) : 1;
    uint64_t extra = (full - 1) * rows_ * pass_row_bytes(g) + tail_bytes();
    for (int round = 0;; ++round) {
        const uint64_t staging = stage_bytes();
        const uint64_t need = std::max(own + extra, normal) + staging;
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t lent_b = tier->ext_lent_bytes();
        free_b += lent_b;
        const uint64_t avail = loan ? (uint64_t) (boundary_ - tier->mapped_base())
                                    : free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        // Give back whole routed layers before using any of the draft or workspace reserves.
        if (kept.any() && avail < need + 128 * kMiB) {
            if (!kept.trim(err)) return false;
            --round;
            continue;
        }
        // A saved draft must never reduce staging width, consume the workspace
        // margin or make the tier lend slots. Release and re-query before any of these.
        if (m_.experts()->has_saved_draft() && avail < need + 128 * kMiB) {
            if (!m_.experts()->drop_saved_draft(err)) return false;
            --round;
            continue;
        }
        if (avail >= need) {
            spare_stage = avail - own - staging;
            break;
        }
        const uint64_t base_need = std::max(own + extra, normal);
        const bool can_lend = tier_can_lend_for_prompt(tier->frozen());
        const bool ext_eligible = can_lend && !loan && !ext_lent && !shrunk && !tier->partial_lend() && tier->can_lend_ext();
        bool skip_shrink = false;
        if (ext_eligible) {
            const uint64_t full_free = free_b + (uint64_t) std::max<int64_t>(0, tier->mapped_ext());
            const int most_full = tier->most_off_without_ext(NL);
            const uint64_t staging_full = banks_ * (uint64_t) stage_of(most_full) * slot;
            skip_shrink = full_free < tier->free_floor() + base_need + staging_full;
        }
        if (!loan && m_.reclaim_idle_kv(nullptr, 0, idle_kv_prompt_need_vram(need, lent_b), tier->free_floor(), false)) {
            round = -1;
            continue;
        }
        // without partial_lend (homes on the card, or non-VMM copies), borrow only the needed tail of ext_ as
        // temporary scratch first; fall back to shrinking all ext_ slots if even the full ext_ tail is not enough.
        if (ext_eligible && !skip_shrink) {
            if (tier->lend_ext(base_need, NL, slot, routed_ ? kRoutedStage : 0)) {
                ext_lent = true;
                ext_guard.active = true;
                most = most_off();
                round = -1;
                continue;
            }
            if (tier->tier_failed()) {
                err = "could not borrow the expert copies for the prompt";
                return false;
            }
        }
        if (can_lend && !shrunk && !skip_shrink && !tier->partial_lend()) {
            shrunk = true;
            if (ext_lent) {
                std::string re;
                if (!tier->reclaim(re, false)) {
                    err = re;
                    return false;
                }
                ext_lent = false;
                ext_guard.active = false;
            }
            tier->shrink();
            tier->settle(/*drain_restore=*/false);
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = can_lend && round < 8 && tier->partial_lend() && (loan ? tier->lend_bytes(short_b) : tier->lend(need));
        if (tier->tier_failed()) {
            err = "could not move the expert copies for the prompt";
            return false;
        }
        if (can_lend && !lent && !shrunk && !skip_shrink && boundary_ < 0 && tier->partial_lend() && tier->mapped_ext() > 0) {
            shrunk = true;
            tier->shrink();
            tier->settle(/*drain_restore=*/false);
            most = most_off();
            round = -1;
            continue;
        }
        if (!lent && tail_rows > 0) {   // the riding piece's stream goes first, and the chunks' streams are asked for as a read without
            tail_rows = 0;              // a rider asks: its first pass is the first of the passes the chunks spread over evenly
            const int total = (total_rows + rows_ - 1) / rows_, passes = (total + pass_limit() - 1) / pass_limit();
            extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (total + passes - 1) / passes) - 1) * rows_ * pass_row_bytes(g) : 0;
            round = -1;
            continue;
        }
        if (!lent && routed_) {   // no room even for this: the read takes the way of a longer one
            routed_ = false, round = -1;
            continue;
        }
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them: one chunk fewer
            extra -= std::min<uint64_t>(extra, rows_ * pass_row_bytes(g));
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            normal = ordinary();
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle(/*drain_restore=*/false);
        most = most_off();
    }
    // The optional short stream and the full streams share the room left above the tier's floor.
    int pass = 1;
    asked_ = 1;
    if (!loan && most > 0 && total_rows > rows_) {
        asked_ = pass_chunks > 1 ? pass_chunks :
                 joined_ ? joined_pass(bulk(), kMaxChunk, rows_, kMaxPass).chunks :
                          m_.slots() == 1 ? prompt_pass(bulk(), kMaxChunk, rows_).chunks :
                          whole();
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + (spare_stage - tail_bytes()) / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) asked_});
        // Do not allocate spare streams unless the whole group can use them.
        if (m_.slots() == 1 && asked_ >= 6 && rows_ * 2 == kMaxChunk && pass < asked_)
            pass = std::min(pass, 4);
        // A partial second piece cannot participate. Keep the spare bytes free in that case.
        if (m_.slots() == 1 && rows_ * 4 == kMaxChunk && pass > 4 && pass < 8) pass = 4;
    }
    // On a long solo read the ordinary width and two full streams already
    // fit. Only then try the smaller scratch for one more stream. Keep the
    // same reserve, stage, and chunk boundaries, including the window tail.
    const auto& req = m_.flags();
    if (pass == 2 && !loan && !routed_ && !m_.adapters() && !req.kv_host_vmm &&
        !joined_ && rows_ == kStagedRows && rows > 3 * kMaxChunk &&
        (rows % rows_ == 0 || rows % rows_ > 320) && !tail_rows && !ride_ && text && !small &&
        m_.slots() == 1 && m_.context() <= 65536 && m_.kv_fmt() == KvFmt::Int8 &&
        req.gpus.mode == program::GpuMode::One && req.expert_cache <= 0 && !req.resident_budget &&
        !req.diag_tier_frozen && req.diag_tier_vram < 0 && req.diag_tier_ram < 0 && !req.reproducible &&
        !req.vision && !req.vision_stream && !tier->frozen() && !tier->partial_lend() &&
        tier->main_card_homes() > 0 && tier->peers().empty() && !tier->spill().experts &&
        slot == PromptRefill::bytes && g.n_moe == 28 && g.n_expert == 512 && g.n_embd == 3072 &&
        g.n_used == 10 && g.n_latent == 768 && g.n_ff_exp == 4096 && g.gdp.heads == 24 &&
        g.gdp.n == 3 && g.gdp.conv == 4 && g.n_head == 16 && g.head_dim == 256 &&
        g.idx_heads == 4 && g.idx_dim == 128 && g.top_k == 2048) {
        const uint64_t packed = buffer_bytes(g, m_.context(), rows_, true) + kMargin;
        const uint64_t third = 2 * rows_ * pass_row_bytes(g);
        if (packed < own && spare_stage < third && third - spare_stage <= own - packed) {
            // joined_pass at quarter width uses the ordinary row planner.
            joined_ = true;
            spare_stage += own - packed;
            pass = 3;
        }
    }
    // Lends and shrinks can move an expert even if its slot number did not change.
    if (!m_.experts()->prompt_begin(st, err, save_draft, nullptr, /*drain_restore=*/false) ||
        cudaStreamSynchronize(st) != cudaSuccess) return false;
    stage_n_ = stage_of(most);
    shared_stage_ = share();
    if (ext_lent) {
        // Take the contiguous staging buffer first. The draft bank can outlive the loan,
        // so only independently owned staging may be split off for decode.
        bufs_.base = tier->lent_data();
        bufs_.left = tier->ext_lent_bytes();
        if (most > 0) {
            bool ok = true;
            const size_t bytes = stage_bytes() + (shared_stage_ ? 0 : core::ExpertCache::kReadPast);
            staging_ = (uint8_t*) bufs_.take(bytes, ok);
            if (!ok) {
                const cudaError_t ce = cudaGetLastError();
                if (ce == cudaErrorMemoryAllocation) return fallback();
                err = "cannot prepare the prompt staging buffer";
                return false;
            }
        }
    }
    // Decide only after width, loan, both staging banks and all expert
    // locations are fixed. No extra lending, reserve or change to refill.
    if (full_group_ && ext_lent && joined_ && rows_ == kStagedRows && pass == 3 && asked_ >= 4 &&
        !tail_rows && !ride_ && !routed_ && !small && !pass_chunks && scan_batch_ && !m_.adapters() &&
        !req.kv_host_vmm && m_.kv_fmt() == KvFmt::Int8 && req.gpus.mode == program::GpuMode::One &&
        req.expert_cache <= 0 && !req.resident_budget && !req.diag_tier_frozen && req.diag_tier_vram < 0 &&
        req.diag_tier_ram < 0 && !req.reproducible && slot == PromptRefill::bytes && bufs_.base && staging_) {
        Work w;
        uint64_t before = 0, after = 0;
        if (work_layout(w, g, rows_, m_.context(), nullptr, &before, true) &&
            work_layout(w, g, rows_, m_.context(), nullptr, &after, true, true) &&
            fourth_stream_fits(bufs_.left, own - kMargin, rows_ * pass_row_bytes(g), before, after)) {
            fourth_ = true;
            pass = 4;
        }
    }
    // Placement, workspace reserve and both staging banks are final. Fund
    // extra streams only with savings inside the existing prompt budget.
    const size_t left = bufs_.left;
    uint8_t* streams_in_loan = nullptr;
    // A serial pass can switch to a routed read when it reuses the
    // workspace. Only join fully pinned selective passes that would stay
    // on the same path. With no routed reads the history is unchanged,
    // except for the ordinary cached decisions and price decay.
    const auto rates = std::make_tuple(judged_rows_, judged_, timed_rows_, job_ms_, card_ms_);
    bool priced = false;
    const auto stays_selective = [&] {
        if (pass != 1 || stage_n_ < 256 || core::current_device_unified_memory()) return false;
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e)
                if (!tier->locate(l, e).dev && (!tier->host_blob(l, e) || !tier->pinned_blob(l, e))) return false;
        priced = true;
        timed_rows_ = 0;  // start() clears it and selective groups do not record a pass
        for (int i = 1; i < asked_; ++i)
            if (routed_pays(std::min(rows - i * rows_, rows_))) return false;
        return true;
    };
    if (complete_text && text && rows > kSelectiveRows && rows <= kMaxChunk && rows_ < want &&
        asked_ > pass && (asked_ == 2 || asked_ == 4) && asked_ * rows_ == want &&
        ext_lent && !loan && !joined_ && !fourth_ && !tail_rows && !ride_ && !expect_ && !pass_chunks &&
        !small && !routed_ && !shared_stage_ && !kept.any() && banks_ == 2 && staging_ && compact_card &&
        bufs_.base && bufs_.base == tier->lent_data() && bufs_.owned.empty() && !tier->tier_failed() &&
        tier->main_card_homes() > 0 && !tier->frozen() && !tier->partial_lend() && slot == PromptRefill::bytes &&
        !m_.adapters() && !m_.kv_host_vmm() && !m_.batch_rows() && m_.mtp() && m_.drafts() == 3 &&
        m_.slots() == 1 && m_.context() <= 65536 && m_.kv_fmt() == KvFmt::Int8 &&
        req.gpus.mode == program::GpuMode::One && req.expert_cache <= 0 && !req.resident_budget &&
        !req.diag_tier_frozen && req.diag_tier_vram < 0 && req.diag_tier_ram < 0 &&
        !req.reproducible && !req.vision && !req.vision_stream) {
        Work scratch;
        uint64_t before = 0, after = 0;
        constexpr size_t guard = core::ExpertCache::kReadPast;
        const uint64_t cost = retry_stream_bytes(rows, rows_, pass_row_bytes(g), left);
        if (cost && cost + 2 * guard <= left &&
            work_layout(scratch, g, rows_, m_.context(), nullptr, &before) &&
            work_layout(scratch, g, rows_, m_.context(), nullptr, &after, false, false, true) &&
            after + cost + 2 * guard <= before && stays_selective()) {
            // The serial reader can retry a transient host pin refusal on
            // each chunk. Only group after its first attempt succeeds.
            try {
                host_checked_ = true;
                if (try_host(st, rows_)) {
                    // The mapped cuts must outlive every allocation fallback.
                    require_stage(cudaStreamSynchronize(st));
                    bufs_.left -= cost + 2 * guard;
                    streams_in_loan = bufs_.base + bufs_.left + guard;
                }
            } catch (const std::exception& ex) {
                err = ex.what();
                return false;
            }
        }
    }
    cudaError_t status = alloc_all(streams_in_loan != nullptr);
    if (streams_in_loan && status == cudaErrorMemoryAllocation) {
        // No work has been submitted to these allocations. Keep the loan
        // and staging exactly where they are and retry the usual layout.
        while (!bufs_.owned.empty()) {
            void* p = bufs_.owned.back();
            bufs_.owned.pop_back();
            if (cudaFree(p) != cudaSuccess) {
                err = "cannot release the prompt scratch";
                return false;
            }
        }
        streams_in_loan = nullptr;
        bufs_.left = left;
        status = alloc_all();
    }
    if (streams_in_loan && status == cudaSuccess) pass = asked_;
    else if (priced) std::tie(judged_rows_, judged_, timed_rows_, job_ms_, card_ms_) = rates;
    small_ = routed_;
    if (status == cudaSuccess && most > 0) {
        constexpr size_t pad = core::ExpertCache::kReadPast;
        const size_t bytes = stage_bytes() + (shared_stage_ ? 0 : pad);
        // Split only if both read pads and allocation rounding fit beside the selected pass.
        const uint64_t streams = (uint64_t) (pass - 1) * rows_ * pass_row_bytes(g) + tail_bytes();
        if (!loan && !ext_lent && !routed_ && text && rows >= 8192 && (rows > rows_ || rows > kSelectiveRows) &&
            m_.slots() == 1 && slot == PromptRefill::bytes &&
            spare_stage >= streams + 8 * kMiB && m_.experts()->plan_refill(refill_, most)) {
            const size_t split = refill_.count * slot;
            status = cudaMalloc((void**) &draft_stage_, split + pad);
            if (status == cudaSuccess) status = cudaMalloc((void**) &staging_, bytes - split);
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                if (draft_stage_) status = cudaFree(draft_stage_);
                else status = cudaSuccess;
                draft_stage_ = staging_ = nullptr;
                refill_.count = 0;
            } else if (status == cudaSuccess) {
                status = cudaMemsetAsync(draft_stage_, 0, split + pad, copy_);
            }
        }
        if (status == cudaSuccess && !staging_) status = cudaMalloc((void**) &staging_, bytes);
        if (!ext_lent && staging_) bufs_.owned.push_back(staging_);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes - refill_.count * slot, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation && kept.any()) {
            free_all();
            while (kept.any()) if (!kept.trim(err)) return false;
            return begin(st, rows, windows, err, text, pass_chunks, small, complete_text);
        }
        if (status == cudaErrorMemoryAllocation && m_.experts()->has_saved_draft()) {
            free_all();
            if (!m_.experts()->drop_saved_draft(err)) return false;
            return begin(st, rows, windows, err, text, pass_chunks, small, complete_text);
        }
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass + (tail_rows > 0); ++s) {
        if (streams_in_loan) {
            uint8_t* p = streams_in_loan + (s - 1) * rows_ * pass_row_bytes(g);
            pass_streams_.push_back(reinterpret_cast<float*>(p));
            pass_io_.push_back(reinterpret_cast<int32_t*>(p + (size_t) rows_ * kStreams * g.n_embd * 4));
            continue;
        }
        const int width = s == pass ? tail_rows : rows_;
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) width * kStreams * g.n_embd * 4, ok);
        int32_t* io = (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok);
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        if (s == pass) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else {
            pass_streams_.push_back(sb);
            pass_io_.push_back(io);
        }
    }
    if (fourth_ && pass_streams_.size() < 4) fourth_ = false;
    if (pass_slots() > 1) {
        const std::string tail = fourth_ ? " for full groups of twelve" :
            tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    if (!reserve_kv_stage(err) || (!scan_batch_ && !alloc_gdp_tc_buf(err))) return false;
    int reused = 0, files = 0;
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        // Assign ranks before publishing pointers. This puts each early
        // batch in the private prefix for its layer's parity.
        for (int j = 0; j < NE; ++j) {
            const int e = shared_stage_ ? tier->ranked(l, j) : j;
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            // The third bank can skip transfers, but cannot change the routed CPU/GPU split.
            if (!dev && !(routed_ && kept.prompt_only(l))) {
                dev = kept.get(l, e);
                if (dev) ++reused;
            }
            // Preserve the third bank's host assignment and late-product plan.
            const bool prompt_only = !routed_ && kept.prompt_only(l) && !src.dev;
            if (!dev || prompt_only) {
                const auto* host = off_host_[(size_t) l * NE + e] = tier->host_blob(l, e);
                if (routed_) {
                    if (!host) {
                        free_all();
                        err = "a routed expert has no RAM source";
                        return false;
                    }
                    dev = staging_;   // experts_routed writes the selected entries before each product
                }
            }
            if (!dev || prompt_only) {
                if (!dev) dev = stage_ptr(l % banks_, k);
                Staged x{k++, e, off_host_[(size_t) l * NE + e], m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (x.host && !src.peer && !tier->ram_blob(l, e)) {
                    x.file = true, x.at = m_.pack().experts_range.offset + m_.pack().experts[(size_t) l].offset + (uint64_t) e * x.bytes;
                    ++files;
                }
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    if (shared_stage_) {
        basalt::log::info("basalt mistral5", "prompt path: %d rows, %d shared slots, %d per prefix, %.1f MiB staged",
                          rows, most - ShortStaging::prefix, ShortStaging::prefix, stage_bytes() / 1048576.0);
    }
    if (files) open_files();
    file_on_ = files > 0 && file_ring_.is_open();
    up_h_ = std::move(up), dn_h_ = std::move(dn);
    if (!write_tables(st) || (routed_ && cudaStreamSynchronize(copy_) != cudaSuccess)) {   // (a routed read fills on `st` what `copy_` clears)
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    if (kept.any()) {
        // Keep the allocation and its exact expert mapping together.
        retained_ = std::make_unique<PromptLayers>();
        retained_->bank.swap(kept.bank);
        basalt::log::info("basalt mistral5", "prompt path: reused %d routed copies", reused);
    }
    ext_guard.active = false;
    tier_epoch_ = tier->backing_epoch();
    began_ = true;
    // what a pass held for want of room, until a pass holds as many chunks again as were asked for
    room_rows_ = room_after(room_rows_, pass_cap() * rows_, asked_ * rows_, kMaxChunk, pass_limit() * kMaxChunk);
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err, bool defer_peer) {
    if (!began_) {
        const bool has_def = m_.tier() && m_.tier()->has_deferred_restore();
        return core::drain_deferred_on_end(began_, defer_peer, has_def,
                                           [&] { return restore_tier(st, err, /*boundary=*/-1, /*defer_peer=*/false); });
    }
    began_ = aged_ = false;
    tier_epoch_ = 0;
    const auto on_model = cudaStreamSynchronize(st);
    const auto on_copy = copy_ ? cudaStreamSynchronize(copy_) : cudaSuccess;
    auto kept = std::move(retained_);
    if (refill_done_ && on_model == cudaSuccess && on_copy == cudaSuccess)
        m_.experts()->accept_refill(draft_stage_, refill_);
    free_all();
    if (on_model != cudaSuccess || on_copy != cudaSuccess) {
        err = "cannot finish the prompt streams";
        return false;
    }
    if (kept && m_.tier()->closed_wanted(0)) kept.reset();
    if (!restore_tier(st, err, boundary_, defer_peer)) return false;
    return !kept || m_.experts()->prepare_copies(st, err, kept.get());
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    if (shared_stage_) return work_bytes(rows_) + gdp_tc_bytes_ + ShortStaging::bytes(stage_n_, m_.stage_slot());
    const auto pad = (1 + (draft_stage_ != nullptr)) * core::ExpertCache::kReadPast;
    return work_bytes(rows_) + gdp_tc_bytes_ + (staging_ ? banks_ * (uint64_t) stage_n_ * m_.stage_slot() + pad : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err, int64_t boundary, bool defer_peer) {
    if (!m_.experts()->release_copies(st, err)) return false;
    core::ExpertTier* tier = m_.tier();
    if (boundary >= 0) {
        if (!tier->reclaim_to(boundary, err)) return false;
        defer_peer = false;
    } else {
        // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
        bool no_room = false;
        if (!tier->reclaim(err, true, &no_room, defer_peer)) {
            if (!no_room) return false;
            basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
            err.clear();
        }
        if (!m_.grow_expert_copies(err)) return false;
    }
    if (!m_.experts()->prompt_begin(st, err, boundary < 0, nullptr, /*drain_restore=*/!defer_peer)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::require_stage(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("staging prompt experts: ") + cudaGetErrorString(rc));
}

void PromptPath::issue_initial(cudaStream_t st) {
    for (int l = 0; l < std::min(stage_ahead_, m_.geo().n_moe); ++l) issue(l, st);
    first_pending_ = false;
}

void PromptPath::issue(int l, cudaStream_t st) {
    if (l == 0 && !peer_ping_.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_peer_ping_ >= std::chrono::milliseconds(1500)) {
            std::string err;
            if (!ping_direct_peers(err)) throw std::runtime_error(err);
            last_peer_ping_ = now;
        }
    }
    const int b = l % banks_;
    require_stage(cudaStreamWaitEvent(copy_, done_[b], 0));
    if (shared_stage_) require_stage(cudaStreamWaitEvent(copy_, done_[1 - b], 0));
    const auto& peers = m_.tier()->peers();
    const auto& slots = ram_[(size_t) l];
    std::vector<char> on_card(peers.size(), 0);
    for (const Staged& x : slots)
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // Each peer without a direct link fills its part of the bounce buffer on its own stream.
    for (size_t card = 0; card < peers.size(); ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        core::OnDevice on_peer(peers[card]->device());
        require_stage(cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0));
        for (const Staged& x : slots) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        require_stage(cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]));
    }
    if (file_on_) read_files(l);   // they land while the RAM tier's go over the link
    // Fall back to the mapping when the file ring could not open.
    for (const Staged& x : slots) {
        if (!x.host || (file_on_ && x.file)) continue;
        uint8_t* to = stage_ptr(b, x.k);
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else if (const cudaError_t e = cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_); e != cudaSuccess) {
            pageable_copy_failed(e, on_card);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // overlap RAM copies with the peers' outgoing transfers
    for (size_t card = 0; card < peers.size(); ++card) {
        if (!on_card[card]) continue;
        const bool direct = direct_of(card);
        if (!direct) require_stage(cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0));
        for (const Staged& x : slots) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(stage_ptr(b, x.k));
            batch_src_.push_back(direct ? x.peer : bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(direct ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, copy_);
    }
    if (file_on_) {
        std::string err;
        if (!copy_files(l, st, err)) throw std::runtime_error(err);
    }
    require_stage(cudaEventRecord(copied_[b], copy_));
}

// A selected transfer uses the original slot and device address for every blob. Ranking only
// changes when its bytes travel. A nonempty expert that missed the early batch always follows.
void PromptPath::stage_selected(int l, const int32_t* bounds, bool retry) {
    const int b = l & 1;
    const auto& slots = ram_[(size_t) l];
    const size_t early = std::min(slots.size(), (size_t) prompt_ahead(l, selective_rows_));
    require_stage(cudaStreamWaitEvent(copy_, done_[b], 0));
    // Only prefixes can overlap the preceding reader. The shared region
    // must also wait for its retained copies, including a host retry.
    if (shared_stage_ && bounds) require_stage(cudaStreamWaitEvent(copy_, done_[1 - b], 0));
    for (size_t i = bounds ? early : 0, end = bounds ? slots.size() : early; i < end; ++i) {
        const Staged& x = slots[i];
        if (retained_ && retained_->prompt_only(l) && retained_->get(l, x.expert)) continue;
        if (bounds && bounds[x.expert] == bounds[x.expert + 1]) continue;
        if (bounds && assisted_ && (retry ? !host_->rejected[x.expert] : host_->selected[x.expert])) continue;
        batch_dst_.push_back(stage_ptr(b, x.k));
        batch_src_.push_back(x.host);
        batch_len_.push_back(x.bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    // Record even for an empty prefix. The reader takes the current generation before
    // this event is recorded again for the layer's remaining transfers.
    require_stage(cudaEventRecord(copied_[b], copy_));
}

// A zero increment removes a whole expert from a grid. Both grids read the original
// sorted bounds, token indices and pair destinations, including across 96-row tiles.
static void split_plans(const int32_t* bounds, const std::bitset<512>& late, int32_t* ready, int32_t* pending) {
    ready[0] = pending[0] = 0;
    for (int e = 0; e < 512; ++e) {
        const int n = bounds[e + 1] - bounds[e];
        const int blocks = (n + mx::kBlockTokensW4 - 1) / mx::kBlockTokensW4;
        ready[e + 1] = ready[e] + (late[e] ? 0 : blocks);
        pending[e + 1] = pending[e] + (late[e] ? blocks : 0);
    }
}

int PromptPath::stage_active(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    // The only chunk's token and position uploads precede this copy on st. Reuse their pinned
    // scratch until the host has consumed the 513 offsets. No additional device allocation.
    if (assisted_) {
        auto* h = host_->data;
        const size_t indices = (size_t) rows * 10 * sizeof(int32_t);
        require_stage(cudaMemcpyAsync(h->act, xq_lat_, (size_t) rows * PromptHost::kAct, cudaMemcpyDeviceToHost, st));
        require_stage(cudaMemcpyAsync(h->tokens, eb_.tok, indices, cudaMemcpyDeviceToHost, st));
        require_stage(cudaMemcpyAsync(h->dest, eb_.dst, indices, cudaMemcpyDeviceToHost, st));
    }
    require_stage(cudaMemcpyAsync(io_h_, eb_.bounds, (size_t) (g.n_expert + 1) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, st));
    require_stage(cudaStreamSynchronize(st));
    if (hold_ || rows != selective_rows_ || io_h_[0] || io_h_[g.n_expert] != rows * g.n_used ||
        !std::is_sorted(io_h_, io_h_ + g.n_expert + 1))
        throw std::runtime_error("invalid prompt routing bounds");
    const auto& slots = ram_[(size_t) l];
    std::bitset<512> late;
    for (size_t i = (size_t) prompt_ahead(l, rows); i < slots.size(); ++i) late.set(slots[i].expert);
    const int n = g.n_expert + 1;
    int32_t* ready = io_h_ + n;
    int32_t* second = ready + n;
    split_plans(io_h_, late, ready, second);
    if (assisted_) {
        host_->launch(rows, io_h_, late, slots, m_.tier()->fmt(l).down_sectors);
        if (host_->count) {
            // Retain the complete table for a possible partial or full retry.
            std::copy_n(second, n, second + n);
            prompt_cpu_omit(host_->selected, second);
        }
    }
    // Keep both block tables across the mixer. Only the scratch for hidden planes is shared.
    require_stage(cudaMemcpyAsync(eb_.split_plan, ready, 2 * n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    require_stage(cudaEventRecord(staged_, st));
    // The prefix event must precede either product even in layer zero. A complete
    // prefix needs no second event behind a transfer to the other bank.
    require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    if ((size_t) prompt_ahead(l, rows) < slots.size()) stage_selected(l, io_h_);
    // A batch of CPU rows completes during the ordinary late transfers. Keep a place
    // for its results and possible retries ahead of next layer's unrelated traffic.
    if (!(assisted_ && host_->count) && l + 1 >= initial_prompt_layers(rows) && l + 1 < g.n_moe)
        stage_selected(l + 1, nullptr);
    pending_ = l;
    late_blocks_ = second[g.n_expert];
    return ready[g.n_expert];
}

// The odd bank already has the last target layer queued on copy_. The
// preceding even bank has no further readers once its last chunk finishes.
void PromptPath::refill_draft() {
    require_stage(cudaStreamWaitEvent(copy_, done_[0], 0));
    int i = 0;
    for (const uint8_t* src : refill_.host) {
        if (!src) continue;
        batch_dst_.push_back(draft_stage_ + i++ * PromptRefill::bytes);
        batch_src_.push_back(src);
        batch_len_.push_back(PromptRefill::bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    refill_done_ = true;
}

bool PromptPath::try_host(cudaStream_t st, int rows) {
    const auto& g = m_.geo();
    auto* tier = m_.tier();
    const auto& pack = m_.pack().experts;
    if (tier->sparse_down() || rows > PromptHost::kLimit || g.n_latent != PromptHost::kWidth || g.n_ff_exp != 4096 ||
        g.clamp != 16.f || 2 * kMaxChunk < 4 * 513 ||
        !std::all_of(pack.begin(), pack.end(), [](const ExpertLayer& e) {
            return e.blob_bytes == 3342336 && e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
        })) return false;
    if (!host_) {
        auto h = std::make_unique<PromptHost>();
        if (h->open(tier->pool(), g.clamp, st)) host_ = std::move(h);
    }
    return host_ && host_->pool->active_workers() > 1;
}

void PromptPath::start(cudaStream_t st, int solo_rows, bool last) {
    const bool checked = std::exchange(host_checked_, false);
    first_pending_ = false;
    refill_done_ = false;
    refill_last_ = last && draft_stage_;
    assisted_ = false;
    selective_rows_ = 0;
    pending_ = -1;
    pass_rows_ = 0;
    if (!staging_ || routed_) return;
    timed_rows_ = 0;
    pass_timed_ = pass_ev_[1] && cudaEventRecord(pass_ev_[0], st) == cudaSuccess;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const bool grouped = !solo_rows && w_->combine_early && !joined_ && pass_cap() > 1 &&
                         !shared_stage_ && rows_ <= PromptHost::kLimit;
    if (banks_ == 2 && !core::current_device_unified_memory() &&
        (grouped || (solo_rows > 0 && solo_rows <= rows_ && solo_rows <= kSelectiveRows)) && m_.slots() == 1 &&
        g.n_expert == 512 &&
        g.n_moe == 28 && g.n_used == 10 && rows_ * g.n_used >= 2 * (g.n_expert + 1) &&
        2 * kMaxChunk >= 3 * (g.n_expert + 1) && m_.stage_slot() == 3342336 && stage_n_ >= 256 &&
        !tier->frozen() && tier->peers().empty() && !tier->spill().experts &&
        std::all_of(ram_.begin(), ram_.end(), [](const auto& layer) {
            return std::all_of(layer.begin(), layer.end(), [](const Staged& x) { return x.batch; });
        })) {
        for (int l = 0; !shared_stage_ && l < g.n_moe; ++l) {
            int rank[512] = {};
            for (int j = 0; j < 512; ++j) rank[tier->ranked(l, j)] = j;
            auto& layer = ram_[(size_t) l];
            std::sort(layer.begin(), layer.end(), [&](const Staged& a, const Staged& b) {
                return rank[a.expert] < rank[b.expert];
            });
        }
        selective_rows_ = solo_rows;
        assisted_ = checked ? host_ && host_->pool->active_workers() > 1 : try_host(st, solo_rows);
        if (!grouped) {
            require_stage(cudaEventRecord(done_[0], st));
            require_stage(cudaEventRecord(done_[1], st));
            for (int l = 0; l < initial_prompt_layers(solo_rows); ++l) stage_selected(l, nullptr);
            return;
        }
        // The serial selective path never records a sample for routed_pays.
        pass_timed_ = false;
        if (assisted_) {
            // All pieces use prompt kernels. Their dense products never use
            // the window FFN's dedicated FP32 scratch.
            static_assert(sizeof(PromptCuts) <= size_t(kRows) * 6144 * sizeof(float));
            prompt_cuts(reinterpret_cast<PromptCuts*>(w_->ffh), g.clamp, st);
            require_stage(cudaGetLastError());
        }
    }
    for (int b = 0; b < banks_; ++b) require_stage(cudaEventRecord(done_[b], st));
    const int solo_ram_rows = m_.slots() == 1 && !tier->spill().experts && !joined_ && !draft_stage_ ? solo_rows : 0;
    const auto plan = prompt_transfers(shared_stage_ ? 1 : banks_, !tier->peers().empty(), solo_ram_rows);
    stage_ahead_ = plan.ahead;
    // On a compact piece, queue the first dense feed before the large
    // transfers. Resolve the recurrent scan now so its first launch
    // beside the experts cannot wait behind the same copy queue.
    const bool compact = grouped && assisted_;
    if (compact) prepare_prompt_scan(rows_);
    first_pending_ = plan.at_router || compact;
    if (first_pending_ && solo_rows > kSelectiveRows && m_.slots() == 1 && g.n_embd == 3072 && !m_.adapters()) {
        const auto first = std::find_if(g.blocks.begin(), g.blocks.end(), [](const Block& b) { return b.moe >= 0; });
        if (first != g.blocks.end() && first->kind == Kind::Sdsa) prepare_sdsa_route();
    }
    if (!first_pending_) issue_initial(st);
}

}  // namespace basalt::models::mistral5
