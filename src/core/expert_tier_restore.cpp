// src/core/expert_tier_restore.cpp - expert tier restore queue and deferred peer-homed prompt-lend refills.
#include "basalt/core/deferred_restore.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace basalt::core {

// Take a snapshot only when every logical slot has a known owner and no outstanding work.
// The extension may be depth-interleaved and differently sized at each layer.
bool ExpertTier::prepare_extension_remap() {
    if (tier_failed_ || frozen() || exact_per_layer_ > 0 || lead_on_ || direct_vram_ssd_ || s_.shared_pool ||
        !peers_.empty() || reads_open() || partial_lend() || lent_bytes() || lent_per_layer_ ||
        has_deferred_restore() || refilling() || ext_loan_zero_pending_ || !ext_live_.empty() ||
        homes_.main <= 0 || per_layer_ != homes_.main || closed_wanted(0) ||
        ext_per_layer_ <= 0 || ext_per_layer_ != ext_n_ || any_per_expert() ||
        !base_cap_.empty() || !ext_cap_.empty() || recalled() ||
        !queue_.empty() || !pending_.empty() || claims_ || !bulk_pending_.empty() || !d2d_pending_.empty() ||
        bulk_submit_failed_ || base_zero_pending_ || ext_zero_pending_ || !cache_.valid() || !ext_.valid())
        return false;
    const size_t nb = (size_t) base_slots(), count = (size_t) ext_slots();
    if (!count || ext_.slots() != (int64_t) count || ext_.full_slots() != (int64_t) count ||
        owner_.size() != nb + count || busy_.size() != nb + count || tick_ > UINT64_MAX - count ||
        (!ext_phys_.empty() && ext_phys_.size() != count)) return false;
    for (size_t s = 0; s < nb; ++s)
        if (owner_[s] < 0 || busy_[s]) return false;
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = ext_lo(l), end = lo + ext_n(l);
        for (int64_t i = lo; i < end; ++i) {
            const size_t s = nb + (size_t) i;
            const int e = owner_[s];
            if (e < 0 || e >= n_expert_ || busy_[s] || !pinned(l, e) ||
                res_[(size_t) l * n_expert_ + e] != (int32_t) s) return false;
        }
    }
    try {
        recall_.resize((size_t) n_layers_);
        for (int l = 0; l < n_layers_; ++l) recall_[(size_t) l].reserve((size_t) ext_n(l));
        bulk_pending_.reserve(count);
        ext_prev_.reserve(count);
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

bool ExpertTier::commit_extension_remap(const std::function<bool()>& while_closed) {
    const int64_t n = ext_per_layer_, nb = base_slots();
    try {
        ext_prev_.assign(owner_.begin() + nb, owner_.end());
        for (int l = 0; l < n_layers_; ++l) {
            recall(l, nb + ext_lo(l), ext_n(l));
            for (int64_t i = ext_lo(l), end = i + ext_n(l); i < end; ++i)
                res_[(size_t) l * n_expert_ + ext_prev_[(size_t) i]] = -1;
        }
        owner_.resize((size_t) nb);
        busy_.resize((size_t) nb);
        ext_per_layer_ = 0;
        ++backing_epoch_;
        const bool ok = while_closed();
        ext_per_layer_ = n;
        ext_zero_pending_ = true;  // retire the complete extension if restore fails
        owner_.resize((size_t) slot_total(), -1);
        busy_.resize((size_t) slot_total(), 0);
        restore_enqueue(true, &ext_prev_);
        ext_prev_.clear();
        return finish_bulk() && ok && !tier_failed_;
    } catch (...) {
        tier_failed_ = true;
        return false;
    }
}

void ExpertTier::restore_enqueue(bool ranked_too, const std::vector<int32_t>* previous) {
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    if (!base_ready()) return;   // cache_ may have been zeroed on stream 0, off copy_stream_
    const int64_t nb = base_slots();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_lo(l), xn = ext_live_n(l);
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; s < xlo + xn; ++s) empty += owner_[(size_t) s] < 0;
        // A lead-copies tier places in routing order and stamps the hottest newest, so a lend or partial take-back
        // before any decode keeps and brings back the hottest first. Other tiers keep ascending placement ticks.
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(empty, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t put = 0;
        const auto held = [&](int e) {   // resident, or claimed and not landed yet
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; s < xlo + xn; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            if (!bulk_place(l, e, lead_on_ ? core::policy::seed_stamp(top, put) : 0, previous)) return false;
            if (lead_on_) ++put;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        if (base_cap_.empty() && ext_cap_.empty()) {
            size_t used = 0;
            for (; used < r.size() && empty > 0; ++used)
                if (!place(r[used])) break;
            r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
            for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
                if (!place(ranked(l, k))) break;
        } else {
            // Multi-class slots: sort missing candidates largest-first and relocate smaller resident copies via BFS
            // augmenting paths (copy slots only; main-homed slots are never touched) so oversized kept slots never
            // strand larger experts on CPU.
            const bool allow_base = homes_.main == 0;
            std::vector<int32_t> rec_cands, keep_rem;
            for (int32_t e : r) {
                if (!pinned(l, e) || held(e)) continue;
                if ((int64_t) rec_cands.size() < empty) rec_cands.push_back(e);
                else keep_rem.push_back(e);
            }
            std::stable_sort(rec_cands.begin(), rec_cands.end(), [&](int32_t a, int32_t b) {
                return blob_bytes_at(l, a) > blob_bytes_at(l, b);
            });
            for (int32_t e : rec_cands) {
                if (empty > 0 && place_with_reloc(l, e, allow_base)) --empty;
                else keep_rem.push_back(e);
            }
            const size_t base = (size_t) l * n_expert_;
            std::stable_sort(keep_rem.begin(), keep_rem.end(), [&](int32_t a, int32_t b) {
                return core::policy::copy_first(ram_homed(l, a), stamp_[base + a], ram_homed(l, b), stamp_[base + b]);
            });
            r = std::move(keep_rem);
            if (ranked_too && empty > 0) {
                std::vector<int32_t> rk_cands;
                rk_cands.reserve((size_t) std::min<int64_t>(empty, n_expert_));
                for (int k = 0; k < n_expert_ && (int64_t) rk_cands.size() < empty; ++k) {
                    const int e = ranked(l, k);
                    if (pinned(l, e) && !held(e)) rk_cands.push_back(e);
                }
                std::stable_sort(rk_cands.begin(), rk_cands.end(), [&](int32_t a, int32_t b) {
                    return blob_bytes_at(l, a) > blob_bytes_at(l, b);
                });
                for (int32_t e : rk_cands)
                    if (empty > 0 && place_with_reloc(l, e, allow_base)) --empty;
                for (int k = 0; k < n_expert_ && empty > 0; ++k) {
                    const int e = ranked(l, k);
                    if (pinned(l, e) && !held(e) && place_with_reloc(l, e, allow_base)) --empty;
                }
            }
        }
    }
}

bool ExpertTier::restore(bool ranked_too, bool defer_peer) {
    if (defer_peer) return restore_deferred(ranked_too);
    if (has_deferred_restore() && !finish_deferred_restore(/*cancel_queued=*/false)) return false;
    restore_enqueue(ranked_too);
    return finish_bulk();
}

bool ExpertTier::finish_deferred_restore(bool cancel_queued) {
    if (deferred_queue_.empty()) return !tier_failed_;
    std::vector<uint8_t> touched((size_t) n_layers_, 0);
    const auto recall_entry = [&](const BulkPending& p) {
        if (recall_.empty()) recall_.resize((size_t) n_layers_);
        auto& r = recall_[(size_t) p.layer];
        if (std::find(r.begin(), r.end(), p.expert) == r.end()) r.push_back(p.expert);
        touched[(size_t) p.layer] = 1;
    };
    const auto clear_slot = [&](const BulkPending& p) {
        if (owner_[(size_t) p.slot] == p.expert) owner_[(size_t) p.slot] = -1;
        busy_[(size_t) p.slot] = 0;
    };
    const auto sort_touched = [&] {
        for (int l = 0; l < n_layers_; ++l) {
            if (!touched[(size_t) l]) continue;
            const size_t base = (size_t) l * n_expert_;
            auto& r = recall_[(size_t) l];
            std::stable_sort(r.begin(), r.end(), [&](int32_t a, int32_t b) {
                return core::policy::copy_first(ram_homed(l, a), stamp_[base + a], ram_homed(l, b), stamp_[base + b]);
            });
        }
    };
    if (cancel_queued || tier_failed_ || !base_ready()) {
        cancel_deferred_entries(deferred_queue_, recall_entry, clear_slot, sort_touched);
        return !tier_failed_;
    }
    const bool submit_ok = submit_deferred_entries(
        deferred_queue_,
        [&](const BulkPending& p) {
            return pinned(p.layer, p.expert) && res_[(size_t) p.layer * n_expert_ + p.expert] < 0;
        },
        [&](const BulkPending& p) {
            const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(p.slot)), blob_of(p.layer, p.expert),
                                                   (size_t) blob_bytes_at(p.layer, p.expert), cudaMemcpyHostToDevice,
                                                   copy_stream_);
            if (ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier deferred restore copy: %s", cudaGetErrorString(ce));
                return false;
            }
            bulk_pending_.push_back(p);
            return true;
        },
        recall_entry, clear_slot, sort_touched);
    const bool bulk_ok = finish_bulk();
    return submit_ok && bulk_ok;
}

bool ExpertTier::restore_deferred(bool ranked_too) {
    if (!base_ready()) return false;
    if (!deferred_queue_.empty() && !finish_deferred_restore(/*cancel_queued=*/false)) return false;
    if (!can_defer_peer_restore(!peers_.empty(), homes_.file > 0, !base_cap_.empty() || !ext_cap_.empty())) {
        restore_enqueue(ranked_too);
        return finish_bulk();
    }
    if (recall_.empty()) recall_.resize((size_t) n_layers_);
    const int64_t nb = base_slots();
    size_t sync_n = 0, defer_n = 0;
    for (int l = 0; l < n_layers_ && !bulk_submit_failed_; ++l) {
        const int64_t lo = base_lo_[(size_t) l], xlo = nb + ext_lo(l), xn = ext_live_n(l);
        int64_t empty = 0;
        for (int64_t s = lo; s < lo + live_n(l); ++s) empty += owner_[(size_t) s] < 0;
        for (int64_t s = xlo; s < xlo + xn; ++s) empty += owner_[(size_t) s] < 0;
        const uint64_t top = lead_on_ ? tick_ + (uint64_t) std::max<int64_t>(empty, 0) : 0;
        if (lead_on_) tick_ = top;
        int64_t put = 0;
        const auto held = [&](int e) {
            if (res_[(size_t) l * n_expert_ + e] >= 0) return true;
            for (int64_t s = lo; s < lo + live_n(l); ++s)
                if (owner_[(size_t) s] == e) return true;
            for (int64_t s = xlo; s < xlo + xn; ++s)
                if (owner_[(size_t) s] == e) return true;
            return false;
        };
        const auto place = [&](int e) {
            if (!pinned(l, e) || held(e)) return true;
            const uint64_t st = lead_on_ ? core::policy::seed_stamp(top, put) : 0;
            if (should_defer_slot(ram_homed(l, e), peer_blob(l, e) != nullptr)) {
                uint64_t best = ~0ull;
                const int32_t slot = oldest_slot(l, /*homes_too=*/false, best, blob_bytes_at(l, e));
                if (slot < 0 || owner_[(size_t) slot] >= 0) return false;
                owner_[(size_t) slot] = e;
                busy_[(size_t) slot] = 1;
                stamp_[(size_t) l * n_expert_ + e] = st ? st : ++tick_;
                deferred_queue_.push_back({l, e, slot});
                ++defer_n;
            } else {
                if (!bulk_place(l, e, st)) return false;
                ++sync_n;
            }
            if (lead_on_) ++put;
            --empty;
            return true;
        };
        std::vector<int32_t>& r = recall_[(size_t) l];
        size_t used = 0;
        for (; used < r.size() && empty > 0; ++used)
            if (!place(r[used])) break;
        r.erase(r.begin(), r.begin() + (ptrdiff_t) used);
        if (bulk_submit_failed_) break;
        for (int k = 0; ranked_too && k < n_expert_ && empty > 0; ++k)
            if (!place(ranked(l, k))) break;
    }
    if (!finish_bulk()) {
        finish_deferred_restore(/*cancel_queued=*/true);
        return false;
    }
    if (defer_n > 0)
        basalt::log::info(s_.area.c_str(), "deferred peer-homed tier restore: %zu experts queued (%zu synced first)",
                          defer_n, sync_n);
    return !tier_failed_;
}

}  // namespace basalt::core
