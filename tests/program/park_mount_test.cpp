// tests/program/park_mount_test.cpp - a parked image's mount decision (header-only, CPU).
#include "program/serve/park_mount.hpp"

#include <cstdio>

using basalt::program::serve::parked_state_sized;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int run_park_mount_test() {
    using basalt::model::Status;
    {
        using basalt::program::serve::parked_text_rewind;
        basalt::core::SavedConversation image;
        image.live.ids = {10, 11, 12, 13, 14};
        image.live.state_a.assign(8, 1);
        image.kv.resize(1);
        image.kv[0].cells = 5;
        image.checkpoints.resize(2);
        auto& selected = image.checkpoints[1];
        selected.ids = {10, 11, 12};
        selected.state_a.assign(8, 2);
        selected.source = basalt::core::ConversationCheckpoint::kPeriodic;
        image.checkpoints[0].ids = {10, 11};
        image.checkpoints[0].state_a.assign(8, 3);
        std::vector<int32_t> prompt{10, 11, 12, 90};
        auto match = [&] { return parked_text_rewind(image, prompt, 3, 8); };
        check(match(), "an exact stride rewind needs only the earlier running state");
        check(!parked_text_rewind(image, prompt, 0, 8) && !parked_text_rewind(image, prompt, -1, 8) &&
              !parked_text_rewind(image, prompt, 4, 8) && !parked_text_rewind(image, prompt, 5, 8),
              "nonpositive, full prompt and live ends stay on the ordinary route");
        image.live.ids[2] = 88;
        check(!match(), "checkpoint must agree with the saved cells");
        image.live.ids[2] = 12;
        prompt[2] = 13;
        check(!match(), "checkpoint must agree with the current request");
        prompt[2] = 12;
        selected.state_a.pop_back();
        check(!match(), "short selected state");
        selected.state_a.push_back(2);
        image.live.state_a.pop_back();
        check(!match(), "short live state");
        image.live.state_a.push_back(1);
        selected.imgs.emplace_back();
        check(!match(), "no picture inside the checkpoint");
        selected.imgs.clear();
        image.live.imgs.emplace_back();
        check(!match(), "no picture after the checkpoint");
        image.live.imgs.clear();
        image.stage_images.emplace_back();
        check(!match(), "no staged image");
        image.stage_images.clear();
        image.from_slot = true;
        check(!match(), "idle slot parks stay on their original path");
        image.from_slot = false;
        image.recycle_segments = true;
        check(!match(), "no recyclable reserve");
        image.recycle_segments = false;
        image.adapter = 42;
        check(!match(), "no adapter image");
        image.adapter = 0;
        auto& kv = image.kv.front();
        --kv.cells;
        check(!match(), "bad cell count");
        ++kv.cells;
        kv.prefix = std::make_shared<basalt::core::ConversationPrefix>();
        check(!match(), "borrowed prefix");
        kv.prefix->host_copy = true;
        check(match(), "a materialized owner is eligible for subsequent full layout validation");
        kv.prefix->shared = 1;
        check(!match(), "unsettled prefix");
        kv.prefix->shared = 0;
        kv.prefix->valid = false;
        check(!match(), "invalidated owner");
        kv.prefix->valid = true;
        image.checkpoints.front().ids.push_back(12);
        check(!match(), "ambiguous duplicate checkpoints");
        image.checkpoints.front().ids.pop_back();
        check(match(), "valid match after negative controls");
    }
    check(parked_state_sized(100, Status::Ok, 100), "a matching state size mounts");
    check(parked_state_sized(100, Status::Refused, 0), "an unmeasurable size (the pool refused the probe) is not a mismatch");
    check(!parked_state_sized(100, Status::Ok, 50), "a smaller runtime state is a mismatch");
    check(!parked_state_sized(50, Status::Ok, 100), "a larger runtime state is a mismatch");
    check(!parked_state_sized(100, Status::Ok, 0), "zero bytes measured is a different layout");
    check(parked_state_sized(0, Status::Ok, 0), "two empty states match");
    check(!parked_state_sized(0, Status::Error, 0), "a failed probe is not a refusal");
    for (bool slot : {false, true}) {
        basalt::core::ConversationCache cache(1 << 20, 4);
        std::optional<basalt::core::SavedConversation> incoming(std::in_place);
        incoming->live.ids = {1, 2};
        incoming->from_slot = slot;
        basalt::program::serve::repark_refused(cache, incoming, 4);
        check(!incoming, "a refused image cannot be adopted as a successful restore");
        check((slot ? cache.slot_size() : cache.size()) == 1, "the image returned to its tier");
    }
    basalt::core::ConversationCache disabled(0, 0);
    std::optional<basalt::core::SavedConversation> rejected(std::in_place);
    basalt::program::serve::repark_refused(disabled, rejected, 0);
    check(!rejected && disabled.size() == 0, "a failed re-park also leaves no incoming image");
    return failures ? 1 : 0;
}
