// tests/program/resume_yield_test.cpp - a preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
#include "session_runtime.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct Shared {
    int parks = 0;
    int kv_back_calls = 0;
    int room_take_calls = 0;
    int parks_needed = 0;
    int prompt_rows = 0;
    int small_limit = 0;   // >0: kv_back fits only up to this many positions
    std::vector<int> restore_calls;
    int watched_ceilings = 0, watched_encodes = 0, video_groups = 0;
};

struct FakeSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;

    FakeSession(Shared* s, int b) : sh(s), slot(b) {}
    int64_t kv_ceiling() override {
        const auto& p = basalt::core::progress();
        if (p.busy.load() && std::strcmp(p.where.load(), "idle KV ceiling") == 0) ++sh->watched_ceilings;
        return -1;
    }
    std::vector<ImageKvHold> image_holds;
    int image_finishes = 0;
    std::string image_calls;
    bool reverse_first = false;
    void images_begin(const std::vector<ImageKvHold>& holds) override {
        CHECK(image_holds.empty());
        image_holds = holds;
        const auto& p = basalt::core::progress();
        if (p.busy.load() && std::strcmp(p.where.load(), "encode") == 0) ++sh->watched_encodes;
    }
    void images_done() override {
        image_holds.clear();
        ++image_finishes;
    }
    basalt::model::Result encode_images(size_t count, const ImageRead& read, const ImageWrite& write) override {
        CHECK(image_holds.size() == 1 && image_holds[0].active && image_holds[0].positions == 7);
        for (size_t i = 0; i < count; i += 2) {
            const size_t group = count - i < 2 ? 1 : 2;
            std::vector<uint8_t> bytes[2];
            for (size_t j = 0; j < group; ++j) {
                image_calls += 'R';
                if (auto r = read(i + j, bytes[j]); !r.ok()) return r;
                if (bytes[j].size() != 1) return {basalt::model::Status::Error, "expected one byte"};
            }
            for (size_t j = 0; j < group; ++j) {
                image_calls += 'W';
                const float v = bytes[j][0];
                const auto index = reverse_first ? i + group - 1 - j : i + j;
                if (auto r = write(index, {v, -v}, 1, {1, 1}, group); !r.ok()) return r;
            }
        }
        return {};
    }
    // A later input can be the previous output. Its first float must already be on disk.
    basalt::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n,
                                      basalt::model::ImageGrid& grid) override {
        image_calls += 'S';
        float v = 0;
        if (bytes == 1) v = data[0];
        else if (bytes == 5 * sizeof(int32_t) + 2 * sizeof(float)) std::memcpy(&v, data + 5 * sizeof(int32_t), sizeof v);
        else return {basalt::model::Status::Error, "unexpected input"};
        rows = {v, -v};
        n = 1;
        grid = {1, 1};
        return {};
    }
    bool reads_video() const override { return true; }
    basalt::model::Result encode_video(const std::string&, double, int,
                                      const std::function<bool(const std::vector<float>&, int)>& put, int& groups,
                                      basalt::model::ImageGrid& grid, std::vector<double>& times) override {
        grid = {1, 1};
        for (int i = 0; i < 3; ++i) {
            const auto& p = basalt::core::progress();
            CHECK(p.busy.load());
            const auto before = p.beats.load();
            CHECK(put({1.0f}, 1));
            CHECK(p.beats.load() > before);
            times.push_back(i);
            ++sh->video_groups;
        }
        groups = sh->video_groups;
        return {};
    }
    int max_window() const override { return sh->prompt_rows ? 4 : 1; }
    int prompt_fold_rows() const override { return sh->prompt_rows; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        if (sh->small_limit > 0)
            return positions <= sh->small_limit ? basalt::model::Result{}
                                                : basalt::model::Result{basalt::model::Status::Refused, "no room"};
        return sh->parks >= sh->parks_needed ? basalt::model::Result{}
                                            : basalt::model::Result{basalt::model::Status::Refused, "no room"};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0) ++sh->parks;
    }
    void kv_room_take() override { ++sh->room_take_calls; }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        sh->restore_calls.push_back(slot);
        return {basalt::model::Status::Error, "test seam: stop before the device copy"};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();

    explicit Harness(int slots) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 1000;   // keep=false: park drops without touching the RAM/disk tier
        opts.conversation_idle_seconds = 1;
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b)
            started.sessions.push_back(std::make_unique<FakeSession>(sh.get(), b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
    }

    void idle(int b) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids = {1, 2};
        sl.idle_busy = -20.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(20);
    }

    void swapped(int b, int64_t p) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = true;
        sl.swapped = true;
        sl.p = p;
        sl.ids.assign((size_t) p, 1);
        sl.t0 = Clock::now() - std::chrono::seconds(30 - b);
    }
};

// The idle ceiling query and encode commands run outside a generation request.
void test_idle_watchdog() {
    Harness h(1);
    const auto dispatch = [&](const std::string& cmd) {
        h.rt->in_lines.push_back(cmd);
        CHECK(h.rt->dispatch() == Flow::next);
        const auto& p = basalt::core::progress();
        CHECK(!p.busy.load() && std::strcmp(p.where.load(), "idle") == 0);
    };
    const std::string out = basalt::platform::temp_dir() + "/basalt-watchdog-" +
                            std::to_string(basalt::platform::process_id()) + ".part";
    std::ostringstream cmd;
    cmd << "ENCV input.vid " << std::quoted(out);
    dispatch(cmd.str());
    CHECK(h.sh->video_groups == 3);
    CHECK(basalt::platform::remove_file(out));
    dispatch("ENC incomplete");   // failed commands disarm the watchdog too
    dispatch("ENCM incomplete");
    CHECK(h.sh->watched_encodes == 3);
    CHECK(h.sh->watched_ceilings == 3);
    h.rt->asleep = true;
    dispatch("BYIELD 0");
    CHECK(h.sh->watched_ceilings == 3);
}

void test_ordered_image_groups() {
    Harness h(1);
    auto& session = static_cast<FakeSession&>(h.rt->slot_session(0));
    auto& slot = h.rt->bs[0];
    slot.active = true;
    slot.p = 7;
    slot.ids = {1, 2};
    const std::string prefix = basalt::platform::temp_dir() + "/basalt image group " +
                               std::to_string(basalt::platform::process_id()) + "-" +
                               std::to_string(Clock::now().time_since_epoch().count());
    std::string in[3], out[3];
    for (int i = 0; i < 3; ++i) {
        in[i] = prefix + std::to_string(i);
        out[i] = in[i] + ".sve";
        auto* f = basalt::platform::open_file_utf8(in[i], "wb");
        CHECK(f && std::fputc(i + 1, f) == i + 1);
        if (f) CHECK(std::fclose(f) == 0);
    }
    const auto run = [&](const char* command, const char* calls, int first, int second, int third) {
        const int expected[] = {first, second, third};   // zero means no output
        std::ostringstream line;
        line << command;
        for (int i = 0; i < 3; ++i) line << ' ' << std::quoted(in[i]) << ' ' << std::quoted(out[i]);
        const int before = session.image_finishes;
        session.image_calls.clear();
        h.rt->in_lines.push_back(line.str());
        CHECK(h.rt->dispatch() == Flow::next);
        CHECK(session.image_calls == calls);
        CHECK(session.image_finishes == before + 1 && session.image_holds.empty());
        CHECK(slot.active && slot.p == 7 && slot.ids.size() == 2);
        for (int i = 0; i < 3; ++i) {
            auto* f = basalt::platform::open_file_utf8(out[i], "rb");
            CHECK((f != nullptr) == (expected[i] != 0));
            if (!f) continue;
            int32_t header[5]{};
            const int32_t want[] = {kEmbeddingsMagic, 1, 1, 1, 2};
            float rows[2]{};
            CHECK(std::fread(header, sizeof header, 1, f) == 1 && std::memcmp(header, want, sizeof want) == 0);
            const float v = (float) expected[i];
            CHECK(std::fread(rows, sizeof rows, 1, f) == 1 && rows[0] == v && rows[1] == -v);
            CHECK(std::fgetc(f) == EOF);
            std::fclose(f);
            CHECK(basalt::platform::remove_file(out[i]));
        }
    };
    // A one-record cache exposes retention without depending on the random media handle or timing.
    h.rt->media_cache = MediaCache<Block>(2 * sizeof(float));
    Block seed;
    seed.rows = std::make_shared<const std::vector<float>>(2, 0.f);
    const auto key = h.rt->media_cache.put(seed);
    run("ENC", "RRWWRW", 1, 2, 3);
    CHECK(h.rt->media_cache.get(key, seed));
    session.reverse_first = true;
    run("ENCM", "RRW", 0, 0, 0);   // reject publishing image 1 before image 0
    session.reverse_first = false;
    const auto input = in[1], output = out[1];
    in[1] = in[0] + "/missing";
    run("ENCM", "RR", 0, 0, 0);   // read failed before the first pair could be written
    in[1] = input;
    out[1] = in[0] + "/blocked";
    run("ENC", "RRWW", 1, 0, 0);   // the first record survives, the third input is never read
    out[1] = output;
    CHECK(h.rt->media_cache.get(key, seed));
    run("ENCM", "RRWWRW", 1, 2, 3);
    CHECK(!h.rt->media_cache.get(key, seed));
    in[1] = out[0];
    run("ENC", "SSS", 1, 1, 3);
    in[1] = input;
    for (const auto& path : in) CHECK(basalt::platform::remove_file(path));
}

void test_force_yield_no_idle_when_the_back_already_fits() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_force_yield_parks_one_when_one_is_enough() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.rt->bs[2].idle_busy = -10.0;   // slot 1 is the older idle conversation
    h.sh->parks_needed = 1;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 1);
    CHECK(h.sh->kv_back_calls == 2);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached);
    CHECK(h.rt->bs[2].cached);
}

void test_force_yield_parks_two_when_two_are_needed() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 2;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 2);
    CHECK(h.sh->kv_back_calls == 3);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_normal_back_does_not_force_idle_when_experts_want_no_room() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;   // kv_back fits; FakeSession::kv_room_wanted stays 0
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/false);
    CHECK(r.ok());
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit() {
    Harness h(2);
    h.swapped(0, 1000);   // cannot fit
    h.swapped(1, 100);    // smaller: the pool can back it
    h.sh->small_limit = 500;
    const bool ok = h.rt->next_batch_window();
    CHECK(ok);
    CHECK(h.sh->restore_calls == std::vector<int>{1});   // slot 1 was offered the pool; slot 0 was refused
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // both wait through the bounded grace
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);   // grace over: the escape ends the newest
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // slot 0 keeps waiting
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);  // slot 1 could not restore: its request ended with `room`
}

void test_resume_backs_the_next_prompt_window() {
    Harness h(2);
    h.swapped(0, 100);
    h.sh->small_limit = 104;   // enough for decode, short of a full prompt window
    h.sh->prompt_rows = 16;
    auto& sl = h.rt->bs[0];
    sl.pend.assign(16, 1);
    CHECK(h.rt->next_batch_window());
    CHECK(h.sh->restore_calls.empty());
    sl.pend_check = 104;   // this time the read stops exactly at the checkpoint
    CHECK(h.rt->next_batch_window());
    CHECK(h.sh->restore_calls == std::vector<int>{0});
}

void test_swapped_slot_that_cannot_resume_ends_instead_of_spinning() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);   // bounded grace first, not an immediate `room`
    CHECK(h.sh->restore_calls.empty());                  // the pool refused before the device copy
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    CHECK(!h.rt->bs[0].swapped);
    CHECK(h.rt->pool_waiting() == 0);
}

void test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());                     // the first batch starts its grace
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());                     // expired grace: newest slot ends with `room` first
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);   // same batch keeps the expired timer for the cascade
    CHECK(h.rt->next_batch_window());                     // the remaining slot ends with `room` without another grace
    CHECK(!h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // the drained batch leaves no stale timer
    // New batch on the same runtime, already swapped, with a fresh partial holder and a transient PFREE inside its grace.
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;
    h.rt->bs[2].partial_owner = owner;
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // fresh grace, not the previous batch's expired timer
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // the release inside the fresh grace re-offers both slots
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

void test_release_inside_the_grace_offers_the_swapped_slots_again() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;   // a held partial read the pool cannot offer yet
    h.rt->bs[2].partial_owner = owner;
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.sh->restore_calls == std::vector<int>{1});
    // The request that held the partial leaves and its cells free enough room inside the grace.
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));   // both were offered the pool again, not ended with `room`
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

}  // namespace

int main() {
    test_idle_watchdog();
    test_ordered_image_groups();
    test_force_yield_no_idle_when_the_back_already_fits();
    test_force_yield_parks_one_when_one_is_enough();
    test_force_yield_parks_two_when_two_are_needed();
    test_normal_back_does_not_force_idle_when_experts_want_no_room();
    test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit();
    test_resume_backs_the_next_prompt_window();
    test_swapped_slot_that_cannot_resume_ends_instead_of_spinning();
    test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains();
    test_release_inside_the_grace_offers_the_swapped_slots_again();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
