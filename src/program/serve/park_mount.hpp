// src/program/serve/park_mount.hpp - whether a parked image can be mounted on this runtime.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <optional>
#include <utility>

namespace basalt::program::serve {

/// A refused probe cannot measure the layout. A successful probe can legitimately report zero bytes.
inline bool parked_state_sized(std::size_t saved, model::Status status, std::size_t want) {
    return status == model::Status::Refused || (status == model::Status::Ok && saved == want);
}

/// A RAM rewind mounts one checkpoint on this prompt and discards the later state.
/// Reject ambiguity, unmaterialized prefixes and mismatched layouts before changing the session.
inline bool parked_text_rewind(const core::SavedConversation& image, const std::vector<int32_t>& prompt,
                               int64_t through, size_t state_bytes) {
    if (through <= 0 || size_t(through) >= prompt.size() || size_t(through) >= image.live.ids.size() ||
        !state_bytes || image.live.state_a.size() != state_bytes || image.adapter || !image.live.imgs.empty() ||
        !image.live.stage_parts.empty() || !image.stage_images.empty() || image.from_slot || image.recycle_segments ||
        image.kv.size() != 1 || image.kv.front().cells != int64_t(image.live.ids.size())) return false;
    const auto& p = image.kv.front().prefix;
    if (p && (!p->valid || !p->host_copy || p->shared)) return false;
    bool found = false;
    for (const auto& c : image.checkpoints) {
        if (c.ids.size() != size_t(through)) continue;
        if (found || c.state_a.size() != state_bytes || !c.imgs.empty() || !c.stage_parts.empty() ||
            !core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()) ||
            !core::conversation_ids_equal(c.ids.data(), c.ids.size(), image.live.ids.data())) return false;
        found = true;
    }
    return found;
}

/// The caller must fall back to a fresh read even if the cache cannot take the image back.
inline void repark_refused(core::ConversationCache& cache, std::optional<core::SavedConversation>& incoming,
                           std::size_t slots) {
    if (incoming->from_slot) cache.put_slot(std::move(*incoming), slots);
    else (void) cache.put(std::move(*incoming));
    incoming.reset();
}

}  // namespace basalt::program::serve
