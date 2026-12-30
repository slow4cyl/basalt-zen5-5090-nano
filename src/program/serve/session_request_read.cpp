// src/program/serve/session_request_read.cpp - a session server request's prompt: its room at admission, its images, and
// the read of its windows.
#include "err_line.hpp"
#include "session_runtime.hpp"
#include "prompt_window.hpp"

#include <array>
#include <exception>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

namespace basalt::program::serve {

// The refusal of a request that names pictures a read from `from` on needs the rows of: their places, for the server to
// send them with their rows ("": it has them all). A read can start inside a picture.
std::string SessionRequest::rows_needed(int64_t from) const {
    std::string items;
    int last = -1;
    for (const Block& b : blocks_)
        if (b.at + b.n_rows > from && !b.rows && b.item != last) {
            items += (items.empty() ? "" : ",") + std::to_string(b.item);
            last = b.item;
        }
    return items.empty() ? items : "media rows needed " + items;
}

// Each picture's (or video group's) rows from the request's embeddings file take `hdr[1]` pad tokens in the prompt;
// models without an image-start marker may place adjacent pictures in one contiguous pad run.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? basalt::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    bool manifest = false;
    if (ef != nullptr) {
        char magic[5] = {};
        manifest = std::fread(magic, 1, 5, ef) == 5 && std::memcmp(magic, "SVM1\n", 5) == 0;
        if (!manifest) std::rewind(ef);
    }
    const int64_t vpad = runtime_.o.video_pad_id;
    const int64_t expected_embd = rt_.desc().n_embd;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    MediaHead head;   // of the picture or video the next record belongs to; a bare record has none
    int part = 0, item = -1;
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        Block b;
        bool retained = false;
        int32_t hdr[5] = {};
        if (manifest) {
            std::string handle;
            int c = EOF;
            while ((c = std::fgetc(ef)) != EOF && c != '\n') {
                if (handle.size() >= 256) { bad = "bad media manifest"; break; }
                handle.push_back((char) c);
            }
            if (!bad.empty()) break;
            if (c == EOF && handle.empty()) { bad = "the prompt and its images do not match"; break; }
            if (!rt_.media_cache.get(handle, b)) { bad = "media cache miss"; break; }
            if (b.n_rows < 1) { bad = "bad media manifest"; break; }
            hdr[1] = b.n_rows;
        } else {
            if (part == head.parts) {
                const size_t got = std::fread(hdr, sizeof(int32_t), 1, ef);
                if (got == 0 && std::feof(ef)) { bad = "the prompt and its images do not match"; break; }
                head = {};
                part = 0;
                ++item;
                if (got == 1 && hdr[0] == kMediaHandle) {
                    uint32_t length = 0;
                    if (std::fread(&length, sizeof length, 1, ef) != 1 || length == 0 || length > 256) {
                        bad = "bad media handle"; break;
                    }
                    std::string handle(length, '\0');
                    if (std::fread(handle.data(), 1, length, ef) != length) { bad = "short media handle"; break; }
                    if (!rt_.media_cache.get(handle, b)) { bad = "media rows needed " + std::to_string(item); break; }
                    if (b.n_rows < 1) { bad = "bad media handle"; break; }
                    retained = true;
                    hdr[1] = b.n_rows;
                } else if (got == 1 && hdr[0] == kMediaMagic) {
                    if (std::fread((char*) &head + sizeof head.magic, sizeof head - sizeof head.magic, 1, ef) != 1 ||
                        head.parts < 1 || head.rows < 0) {
                        bad = "bad embeddings file"; break;
                    }
                    hdr[0] = 0;
                }
            }
            b.item = item;
            if (!retained && head.rows > 0) {
                hdr[1] = head.rows;
            } else if (!retained) {
                const int had = hdr[0] != 0 ? 1 : 0;   // a bare record's magic is read already
                if (std::fread(hdr + had, sizeof(int32_t), (size_t) (5 - had), ef) != (size_t) (5 - had) ||
                    hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
                    (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) { bad = "bad embeddings file"; break; }
            }
        }
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run) { bad = "the prompt and its images do not match"; break; }
        b.at = i;
        if (head.parts > 0) b.hash = fnv1a(&part, sizeof part, head.id);
        if (!manifest) b.n_rows = hdr[1];
        if (!manifest && !retained && head.rows == 0) {
            if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
                bad = "bad embeddings file"; break;
            }
            if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
            auto rows = std::make_shared<std::vector<float>>((size_t) hdr[1] * (size_t) hdr[4]);
            if (std::fread(rows->data(), sizeof(float), rows->size(), ef) != rows->size()) { bad = "short embeddings file"; break; }
            if (head.parts == 0) {
                const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
                b.hash = fnv1a(grid, sizeof grid);
                b.hash = fnv1a(rows->data(), rows->size() * sizeof(float), b.hash);
            }
            b.rows = std::move(rows);
        }
        if (head.parts > 0) ++part;
        runtime_.req_imgs.push_back({i, b.hash});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && (part != head.parts || std::fgetc(ef) != EOF))
        bad = manifest ? "extra media manifest records" : "the prompt and its images do not match";
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (bad.empty() && std::any_of(blocks_.begin(), blocks_.end(), [](const Block& b) { return !b.rows; })) {
        ids32.assign(ids.begin(), ids.end());
        bad = rows_needed(held_tokens());   // asked for now: a refusal after the restore would cost the conversation
    }
    if (!bad.empty()) {
        emit_err("%s", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// next_block_ past the pictures read before `at`: with `rows`, those whose last row is; else those that start before it.
void SessionRequest::pass_blocks(bool rows) {
    while (next_block_ < blocks_.size() && blocks_[next_block_].at + (rows ? blocks_[next_block_].n_rows : 1) <= at) ++next_block_;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    const bool as_text = rt_.session().prefill_pictures_as_text();
    if (at == read_from) rt_.prefault_during_prefill(n, rt_.active_slot());
    // The checkpoint this part ends with. A turn checkpoint the model may save behind its read end is read past to the
    // last prompt token: the cut would leave a short part of its own (with the model's own chunking, same rows, same bits).
    int64_t ck_to = part_checkpoint(to) ? to : -1;
    if (rt_.session().prompt_fold_window() <= 1 && !rt_.session().prefill_yieldable() &&
        lag_turn_checkpoint(to, turn_at, n - 1, rt_.session().checkpoint_lag_rows())) {
        ck_to = turn_at;
        to = n - 1;
    }
    rt_.session().prefill_from(at, !blocks_.empty());
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before a parked read resumes,
    // or before a fresh multi-chunk between-rounds read would hold newly admitted slots behind chunk 1. A read also parks
    // at a chunk's end on a model that cannot yield inside one (yield_admission); it resumes on the terms of a fresh read.
    const bool yieldable = rt_.session().prefill_yieldable();
    const bool first_turn_resumed = prompt_first_windows_before_resume(
        at == read_from, resumed_partial, yieldable, rt_.batch_running(), n - 1 - at, rt_.session().prefill_window_rows(),
        rt_.session().prefill_between_min_rows(), rt_.session().prefill_beside_rows());
    const bool first_turn_fresh =
        at == read_from && !resumed_partial &&
        prompt_first_windows_before_read(rt_.batch_running(), n - 1 - at, rt_.session().prefill_window_rows(),
                                         rt_.session().prefill_between_min_rows(), rt_.session().prefill_beside_rows());
    if (first_turn_resumed || first_turn_fresh) {
        mark_first_phase(FirstTokenTiming::Other);
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return prompt_first_turn_takes_lines(first_turn_resumed, yieldable) ? rt_.prompt_window_ready()
                                                                                                   : rt_.read_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        mark_first_phase(FirstTokenTiming::Slots);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from) {
        next_block_ = 0;
        pass_blocks(as_text);
        if (const std::string need = rows_needed(at); !need.empty()) {   // what held those pictures could not be taken
            rt_.session().end_prompt();
            emit_err("%s", need.c_str());
            return Flow::next;
        }
    }
    int fw = rt_.session().prompt_fold_window();
    const bool batch = batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0);
    if (fw > 1 && rt_.session().prompt_fold_with_company()) {   // alone, the prompt reads in one go: sharing windows pays beside other requests
        bool company = runtime_.admit_hold;   // BGEN more=1: the server has another request waiting for admission
        for (const BSlot& sl : rt_.bs) company = company || (sl.active && !sl.pend.empty());
        if (!company || !batch) fw = 1;   // only a request that reads in a batch slot folds
    }
    // the short tail after a turn checkpoint is read by the first decode window itself, not as a part of its own:
    // positions at..n-1 as one window with the rows before the last forced (decode_loop.hpp)
    if (fw <= 1 && !req_decode_only && tail_in_first_window(at, turn_at, to, n, rt_.session().first_window_rows()) &&
        next_block_ >= blocks_.size() && ppl == nullptr && !batch_first) {
        fold_p0 = at;
        at = to;
        return Flow::proceed;
    }
    const int64_t fold_max = std::min<int64_t>(kWindowReadMax, rt_.session().prompt_fold_read_limit());
    if (fw > 1 && to > at && n - 1 - at <= fold_max && next_block_ >= blocks_.size() && ppl == nullptr) {
        // The slot reads the remaining text in batch windows, stopping at its turn checkpoint before the reply header.
        if (batch && !req_decode_only &&
            (to == n - 1 || fold_turn_prefix(at, to, turn_at, rt_.session().prompt_fold_turn_limit(),
                                             runtime_.bs.size(), runtime_.admit_hold || rt_.batch_running()))) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = n - 1;
            return Flow::proceed;
        }
        if (to == n - 1)
            if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    // A fresh picture may have used the first turn to encode. Its short prompt can ask again after that.
    int yield_slot = runtime_.solo_slot;
    if (yield_slot < 0 && geni && resumed_partial) yield_slot = runtime_.admit_slot;
    const bool can_yield = yield_slot >= 0 && runtime_.o.prompt_cache > 0 && ppl == nullptr &&
                           !rt_.bs[(size_t) yield_slot].active && rt_.session().prefill_yieldable();
    const auto yield_requested = [&] {
        std::lock_guard<std::mutex> lock(runtime_.in_mu);
        return prompt_yield_queue(runtime_.in_lines, yield_slot);
    };
    const auto park_prompt = [&](int64_t chunk_rows) {
        rt_.ckd_finish();   // a turn checkpoint's state may still be on its way to the host; the copy below reads it
        BSlot& sl = rt_.bs[(size_t) yield_slot];
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.partial_chunk = chunk_rows;
        sl.partial_prompt = ids32;
        sl.partial_imgs = runtime_.req_imgs;
        sl.partial_owner = held_handle;
        sl.idle_busy = runtime_.busy_now();
        sl.idle_wall = Clock::now();
        sl.adapter = runtime_.adapter_cached;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = share_chain(runtime_.checks);
        runtime_.live = sl.ids;
        runtime_.live_imgs = sl.imgs;
        runtime_.live_ok = true;
        runtime_.pp_reached = at;
        yielded_at = at;
        yielded_slot = yield_slot;
        cancelled = true;
        basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it",
                          (long long) at, (long long) n, yielded_slot);
        return Flow::quit;
    };
    // the read's buffers in memory of its own: idle conversations leave VRAM for them first
    mark_first_phase(FirstTokenTiming::Other);
    if (at < to && !rt_.pool_yield_read(rt_.active_slot(), n - at)) return Flow::error;
    mark_first_phase(FirstTokenTiming::Park);
    bool after_image = false;
    const bool mixed_capable = !as_text && rt_.session().prefill_mixed_images();
    const int64_t mixed_target = rt_.session().prefill_mixed_chunk_rows() > 0
                                     ? (int64_t) rt_.session().prefill_mixed_chunk_rows()
                                     : 16384;
    const auto admission_yieldable = [&] {
        return admission_can_yield(runtime_.admit_slot, rt_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache) &&
               (rt_.batch_running() ? rt_.session().prefill_window_rows() > 0 : rt_.session().prefill_alone_rows() > 0);
    };
    const bool cap_span = can_yield || admission_yieldable() || blocks_.size() > 64;
    const bool one_part = part_end - part_from < rt_.session().prefill_between_min_rows();
    bool on_grid = false, between = false, ran = false;   // the last text chunk's
    Clock::time_point chunk_start{};
    while (at < to) {
        const bool has_block_in_span = next_block_ < blocks_.size() && blocks_[next_block_].at < to &&
                                       blocks_[next_block_].at + blocks_[next_block_].n_rows <= to;
        const bool coalesce_mixed = mixed_capable && has_block_in_span &&
                                    (!cap_span || blocks_[next_block_].at - at < mixed_target);
        bool image = !as_text && !coalesce_mixed && next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        basalt::model::Result r;
        // Every span reports from its own start, even when the model reuses a prompt workspace.
        basalt::model::PrefillRequest pr;
        const int64_t base = at;
        pr.progress = [this, base](int k) {
            runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
            progress_line("PP", base + k);
            basalt::core::progress_beat();
        };
        pr.live = [this, base](int k) {
            basalt::core::progress_beat();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
            live_ms_ = ms;
            progress_line("PL", base + k);
        };
        pr.stop = [this] { return runtime_.halted(); };
        if (coalesce_mixed) {
            std::vector<basalt::model::PrefillImageSpan> spans;
            int64_t last_img_end = at;
            while (next_block_ < blocks_.size()) {
                const Block& b = blocks_[next_block_];
                if (b.at >= to || b.at + b.n_rows > to) break;
                const int64_t b_end = b.at + b.n_rows;
                if (cap_span && !spans.empty() && b_end - at > mixed_target) break;
                spans.push_back({b.at, b.rows ? b.rows->data() : nullptr, b.n_rows, b.grid});
                last_img_end = b_end;
                ++next_block_;
            }
            int64_t end = to;
            if (cap_span) {
                if (next_block_ < blocks_.size() && blocks_[next_block_].at < to) {
                    const int64_t next_at = blocks_[next_block_].at;
                    end = next_at - at <= mixed_target + 256
                              ? next_at
                              : std::min(next_at, std::max(last_img_end, at + mixed_target));
                } else {
                    end = std::min(to, std::max(last_img_end, at + mixed_target));
                }
            }
            image = true;
            after_image = true;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            pr.others = rt_.batch_running();
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (!runtime_.halted()) at = end;
        } else if (image) {
            bool consumed = false;
            if (rt_.session().prefill_image_groups()) {
                std::array<basalt::model::PrefillImageSpan, 3> group;
                std::optional<basalt::model::PrefillTextSpan> text;
                int grouped = 0;
                size_t after = next_block_;
                int64_t group_end = at;
                while (after < blocks_.size() && grouped < (int) group.size()) {
                    const Block& b = blocks_[after];
                    if (b.at != group_end || b.n_rows < 1 || b.n_rows > to - group_end || !b.rows) break;
                    const basalt::model::PrefillImageSpan span{b.at, b.rows->data(), b.n_rows, b.grid};
                    if (grouped && !group[0].same_shape(span)) break;
                    group[(size_t) grouped++] = span;
                    group_end += b.n_rows;
                    ++after;
                }
                // A single complete text span may ride between two complete pictures, but never across this read's
                // checkpoint interval. The model performs the width/resource admission and otherwise leaves these as
                // the original image, text, image calls.
                if (grouped == 1 && after < blocks_.size()) {
                    const Block& b = blocks_[after];
                    const int gap = image_gap_tokens(group_end, b.at, b.n_rows, to);
                    const basalt::model::PrefillImageSpan following{b.at, b.rows ? b.rows->data() : nullptr, b.n_rows, b.grid};
                    const bool stop_before_next = b.at == to;
                    if (gap && b.rows && group[0].same_shape(following)) {
                        text = basalt::model::PrefillTextSpan{group_end, ids32.data() + group_end, gap, stop_before_next};
                        group[1] = following;
                        group_end = stop_before_next ? b.at : b.at + b.n_rows;
                        grouped = 2;
                        if (!stop_before_next) ++after;
                    }
                }
                if (grouped >= 2) {
                    mark_first_phase(FirstTokenTiming::Other);
                    r = text ? rt_.session().prefill_image_text_pair(group.data(), *text, pr)
                             : rt_.session().prefill_image_group(group.data(), grouped, pr);
                    mark_first_phase(FirstTokenTiming::Read);
                    consumed = r.status != basalt::model::Status::NotImplemented;
                    if (consumed && r.ok() && !runtime_.halted()) {
                        next_block_ = after;
                        at = group_end;
                    }
                }
            }
            if (!consumed) {
                const Block& b = blocks_[next_block_++];
                mark_first_phase(FirstTokenTiming::Other);
                r = rt_.session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid, pr);
                mark_first_phase(FirstTokenTiming::Read);
                at += b.n_rows;
            }
        } else {
            const int64_t text_end = !as_text && next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const int cur = rt_.active_slot();
            const bool slot_idle = cur >= 0 && (size_t) cur < rt_.bs.size() && !rt_.bs[(size_t) cur].active;
            const bool gridded = admission_gridded(rt_.batch_on(), runtime_.admit_slot, rt_.bs.size(), slot_idle,
                                                    runtime_.o.prompt_cache);
            const bool batch_running = rt_.batch_running();
            const int alone_rows = gridded && !batch_running ? rt_.session().prefill_alone_rows() : 0;
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end, gridded, batch_running, rt_.session().prefill_window_rows(), alone_rows,
                rt_.session().prefill_beside_rows(), one_part, rt_.session().prefill_alone_min_rows(),
                rt_.session().prefill_running_min_rows());
            const int grid = gs.grid;
            const int64_t end = gs.end;
            on_grid = grid > 0;
            between = gs.between;
            ran = batch_running;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            if (as_text || next_block_ >= blocks_.size()) pr.rows_after = part_end - end;   // a stride does not end the part
            std::vector<basalt::model::PrefillImageSpan> spans;   // the pictures' rows in [at, end)
            for (size_t i = next_block_; as_text && i < blocks_.size() && blocks_[i].at < end; ++i) {
                const Block& b = blocks_[i];
                const int64_t a = std::max(b.at, at), e = std::min(b.at + b.n_rows, end);
                spans.push_back({a, b.rows->data() + (size_t) (a - b.at) * (b.rows->size() / (size_t) b.n_rows), (int) (e - a), b.grid});
            }
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            const bool last_part = at == read_from && end == n - 1;
            const bool renewing = renew_root && n - 1 - read_from <= 832 &&
                                  ((at == read_from && end == root_at) || (at == root_at && end == n - 1));
            const bool resumed_tail = (last_part || renewing) && at >= 1024 &&
                                      n <= 262145 && end - at <= 832 && !resumed_partial;
            const bool solo_text = runtime_.o.batch == 1 && !runtime_.o.reproducible && !geni && !ppl &&
                                   req_score < 0 && runtime_.req_imgs.empty();
            pr.adaptive_copies = solo_text && (n <= 1025 || resumed_tail);
            pr.resumed_text = solo_text && !resumed_partial && at == read_from &&
                              runtime_.live_imgs.empty() && (last_part || renewing);
            if (gs.next_n > 0) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = gs.next_n;
            }
            basalt::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) && yield_requested();
                };
                pr.yield = &give_way;
            }
            const auto start = Clock::now();
            chunk_start = start;
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            basalt::core::RunningState prefix, earlier, nearby;
            // A final part after a long, aligned checkpoint uses absolute
            // positions throughout. Never snapshot an intermediate subread.
            const bool final_part = at >= 32768 && at % 16384 == 0 && at == std::max(read_from, root_at) &&
                                    turn_at > 49152 && turn_at <= 262144 && end - at >= 4096;
            const bool separate = (end == root_at || (final_part && end == document_at)) &&
                                  prefix_at > at && prefix_at < end;
            // Leave space for the current turn. An explicit split captures
            // the document end later and needs just two intermediate views.
            const int64_t limit = !at && turn_at > 262144 && prefix_at > 0 ? kDeepDocumentLimit : 262144;
            const bool appended = pr.resumed_text && !final_part && !separate && end == turn_at &&
                                  at == read_from && prefix_at > at &&
                                  append_checkpoint(at, end, runtime_.checks.size(), runtime_.o.prompt_cache);
            const int64_t distant = appended ? -1 : separate ? prefix_at : prior_document_point(prefix_at, end, limit);
            const bool room = runtime_.o.prompt_cache >= 6 &&
                              runtime_.checks.size() + 4 <= (size_t) runtime_.o.prompt_cache;
            int64_t near = room && distant > at
                ? near_document_point(distant, separate ? end : prefix_at, limit) : -1;
            // A short first document can leave its last complete line just
            // below the normal append threshold. Let a longer first user
            // message save its own final line on the existing staged read.
            const auto short_root_line = [&]() -> int64_t {
                if (at < 640 || at >= 1024 || at != read_from || end - at <= 832 ||
                    end != turn_at || end != n - 1 || ck_to != end || !last_part || !pr.resumed_text ||
                    from_live || root_at >= 0 || document_at >= 0 || prefix_at >= 0 || pre_root_at >= 0 ||
                    edit_at >= 0 || renew_root || resumed_from0 || resumed_partial ||
                    !stride_at.empty() || !shared_at.empty() || !blocks_.empty() || req_adapter ||
                    req_decode_only || beside || batch_running || gridded || pr.yield || pr.between ||
                    pr.others || pr.chunk_rows || pr.more || pr.rows_after || pr.next_n || pr.checkpoint ||
                    n > kDeepDocumentLimit || ids32.size() != size_t(n)) return -1;
                const auto& o = runtime_.o;
                if (o.max_context != kDeepDocumentLimit || o.prompt_cache < 6 || o.prompt_cache_every ||
                    o.prompt_cache_root > 256 || o.turn_token < 0 || o.reply_role_token >= 0 ||
                    o.kv != "int8" || o.batch != 1 || !o.adapters.empty() || runtime_.adapter_cached ||
                    o.gpus.mode != GpuMode::One || o.gpus.cards.size() != 1 || runtime_.integrated_gpu ||
                    runtime_.bs.size() != 1 || runtime_.solo_out || !document_cache_enabled() ||
                    !runtime_.conversations || !runtime_.conversations->enabled() || runtime_.disk.enabled() ||
                    o.conversation_cache_prefault_mib || runtime_.park_prefault_inflight_bytes() ||
                    runtime_.checks_read || !runtime_.check_bytes) return -1;
                const auto& chain = runtime_.checks;
                const size_t held = chain.size() + runtime_.bs.front().checks.size();
                if (held + 2 > size_t(o.prompt_cache) || held + 2 > runtime_.check_pool ||
                    chain.empty() || std::any_of(chain.begin(), chain.end(),
                         [&](const ConvCheckpoint& c) { return is_stride(c) || c.ids.size() > size_t(at); })) return -1;
                const auto& root = chain.back();
                if (root.source != ConvCheckpoint::kRoot || root.ids.size() != size_t(at) ||
                    !root.imgs.empty() || !root.stage_parts.empty() || root.state_a.size() != runtime_.check_bytes ||
                    !std::equal(root.ids.begin(), root.ids.end(), ids32.begin())) return -1;
                const auto bytes = [this](int32_t id) { return runtime_.token_bytes(id); };
                const int64_t hint = end < 4096
                    ? short_document_point(ids32, end, o.turn_token, bytes, held, o.prompt_cache)
                    : document_prefix(ids32, end, o.turn_token, bytes, true, kDeepDocumentLimit);
                if (hint < at + 16 || hint >= end) return -1;
                const uint64_t need = 2 * (runtime_.check_bytes + sizeof(ConvCheckpoint)) + 4 * end * sizeof(int32_t);
                if (!runtime_.capture_admit(need, runtime_.untiered_park_floor())) return -1;
                return at + (hint - at) / 16 * 16;
            };
            const int64_t line = short_root_line();
            const int64_t last = line > at ? line : separate && near > at ? near : prefix_at;
            // A second spare slot can cover an edit to the last few lines.
            const bool small = !at && !separate && end == turn_at && end < 4096 && prefix_at >= 1024;
            int64_t prior = separate && near <= at ? -1 : distant;
            if ((appended || small) && runtime_.checks.size() + 3 <= (size_t) runtime_.o.prompt_cache) {
                prior = appended && end - at > 4096 ? append_fallback(at, prefix_at)
                                                    : near_document_point(small ? 1024 : at, prefix_at, kDeepDocumentLimit);
            }
            int64_t mid = -1;
            if (near > prior && prior > at) {
                if (!at && !separate && end == turn_at)
                    mid = interior_document_point(end, prior, runtime_.checks.size(), runtime_.o.prompt_cache);
                else if (final_part && (end == turn_at || (separate && end == document_at)))
                    mid = final_document_point(at, end, prior, runtime_.checks.size(), runtime_.o.prompt_cache);
            }
            basalt::core::RunningState interior;
            basalt::model::PrefillCheckpoint extra{prior, earlier}, close{near, nearby}, halfway{mid, interior};
            basalt::model::PrefillCheckpoint capture{last, prefix, prior > at ? &extra : nullptr,
                                                     !separate && near > at ? &close : nullptr, mid > at ? &halfway : nullptr};
            if ((line > at || (prefix_at > at && prefix_at < end && (at == 0 || final_part || appended))) &&
                (end == turn_at || separate) &&
                !beside && !batch_running && !gridded && !pr.yield)
                pr.captures = &capture;
            // No extra stop or KV copy. Hold the running state locally until the read succeeds.
            std::optional<ConvCheckpoint> pass;
            const bool explicit_pass = runtime_.o.late_edit_checkpoint && at == 0 && end == document_at &&
                end >= 32768 + 8192 && root_at < 0 && stride_at.empty() && !gridded && !beside &&
                !pr.yield && !pr.others && document_pass_room(runtime_.check_pool, runtime_.o.prompt_cache,
                                    runtime_.conversations->enabled(), runtime_.disk.enabled());
            // A final window suffix takes the scratch normally used for a document
            // checkpoint. Save one settled pass before it, and only replace our
            // own previous cut after the entire read succeeds.
            const auto optional_cut = [](const ConvCheckpoint& c) {
                return c.append_leaf && is_stride(c) && !c.anchor && c.imgs.empty() && c.stage_parts.empty();
            };
            const auto cut_room = [&] {
                if (runtime_.checks_read || runtime_.checks.size() + 2 > runtime_.check_pool) return false;
                return std::none_of(runtime_.checks.begin(), runtime_.checks.end(),
                    [&](const ConvCheckpoint& c) { return is_stride(c) && !optional_cut(c); });
            };
            const bool callback_ok = [&] {
                if (!pr.resumed_text || !last_part || at < 0 || end - at <= 4096 || end != turn_at ||
                    ck_to != end || end >= kDeepDocumentLimit || pr.others || pr.more || pr.rows_after ||
                    pr.next_n || pr.chunk_rows || pr.between || pr.yield || batch_running || beside ||
                    gridded || pr.checkpoint || !shared_at.empty() || !stride_at.empty() || separate ||
                    root_at >= 0 || document_at >= 0 || pre_root_at >= 0 || edit_at >= 0 || renew_root ||
                    resumed_from0 || resumed_partial || req_adapter || req_decode_only || !blocks_.empty() ||
                    runtime_.o.prompt_cache_every || runtime_.disk.enabled() || !document_cache_enabled() ||
                    (int64_t) ids32.size() != n || !cut_room()) return false;
                return true;
            }();
            const bool tail_pass = [&] {
                if (!callback_ok) return false;
                // A first user document already requested its ordinary views.
                // With a short window tail the staged read can finish before
                // those views are available. Only observe its settled boundary.
                if (!at) {
                    const auto tail = end % 16384;
                    if (pr.captures != &capture || prefix_at <= 0 || prefix_at >= end ||
                        tail == 0 || tail > rt_.session().prompt_fold_read_limit()) return false;
                }
                if (appended && pr.captures) return at >= 1024;
                // A short completed turn can precede a large addition too.
                // Require the matching turn snapshot that restore mounted.
                if (at > 0 && at < 1024 && (from_live || std::none_of(runtime_.checks.begin(), runtime_.checks.end(),
                        [&](const ConvCheckpoint& c) {
                            return c.source == ConvCheckpoint::kTurnEnd && (int64_t) c.ids.size() == at &&
                                   c.imgs.empty() && c.stage_parts.empty();
                        }))) return false;
                // A later turn can reuse the last complete chunk before its suffix.
                // Preserve ordinary cuts and reserve room for the reply and turn.
                const auto& o = runtime_.o;
                const auto held = runtime_.checks.size();
                const auto budget = runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new;
                if ((at && (pr.captures || appended || prefix_at >= 0)) || end - at <= 16384 ||
                    o.turn_token < 0 || o.reply_role_token >= 0 || o.prompt_cache < 6 ||
                    o.conversation_cache_prefault_mib || !runtime_.conversations->enabled() ||
                    held + 4 > runtime_.check_pool || held + 4 > (size_t) o.prompt_cache ||
                    budget <= 0 || budget > kDeepDocumentLimit - n) return false;
                // At zero the ordinary document hint already required one
                // marker within the first 256 tokens and none after it.
                if (at) {
                    const auto stop = ids32.begin() + end;
                    const auto first = std::find(ids32.begin(), stop, o.turn_token);
                    if (first == stop || std::find(first + 1, stop, o.turn_token) == stop) return false;
                }
                // The text API settles an open reply to the entire remaining
                // context. Estimate one more prompt length for this optional
                // stride only. Generation keeps its full cap. On park the
                // stride is set aside and must fit alongside the actual turn.
                const bool whole_room = req_clip == 1 && (from_text || held_handle) &&
                    o.batch == 1 && o.max_context == kDeepDocumentLimit && n + budget == kDeepDocumentLimit - 8;
                const int64_t extent = n + (whole_room ? std::min<int64_t>(n, budget) : budget);
                const uint64_t entry = runtime_.check_bytes + sizeof(ConvCheckpoint) + extent * sizeof(int32_t);
                const uint64_t estimate = rt_.session().cells_bytes(extent) + (held + 3) * entry;
                return estimate <= runtime_.conversations->prefault_room();
            }();
            // For an appended turn the final pass may contain a complete
            // chunk before its tail. Let the model report the actual end
            // only when no ordinary capture occupies the scratch.
            basalt::core::RunningState late_state;
            basalt::model::PrefillCheckpoint late_chat{at, late_state};
            late_chat.complete_chunks_only = true;
            if (tail_pass && at > 0 && !pr.captures) pr.captures = &late_chat;
            // A requested earlier document view can fall *before* the last
            // staged pass. Keep a settled boundary near it, never an inferred
            // position. The ordinary document view and final pass win.
            // An unsplit first document may have only very late views.
            // Use a real earlier pass when there is a spare, without
            // changing which rows are read together.
            const bool fresh_pass = callback_ok && !explicit_pass && !tail_pass && at == 0 &&
                !appended && !from_live && pr.captures == &capture && capture.earlier &&
                !capture.interior && end > 262144 && prior > 8192 && prior < last &&
                last == prefix_at && last < end;
            const bool backup_plan = fresh_pass || (appended && tail_pass && !capture.nearby);
            std::optional<ConvCheckpoint> backup;
            // Up to three earlier prefixes in the empty solo chain. With the
            // near-end backup they use the normal four optional stride slots.
            std::array<std::optional<ConvCheckpoint>, 3> interior_cuts;
            const auto discard_cuts = [&] {
                bool held = false;
                for (auto& c : interior_cuts) {
                    if (c) held = true;
                    c.reset();
                }
                return held;
            };
            const auto backup_room = [&](size_t spare, bool replace_leaf = false) {
                const auto& o = runtime_.o;
                if (!backup_plan || pr.captures != &capture || !capture.earlier ||
                    capture.interior || !cut_room() || end != n - 1 ||
                    o.max_context != kDeepDocumentLimit || !o.adapters.empty() || runtime_.adapter_cached ||
                    o.gpus.mode != GpuMode::One || o.gpus.cards.size() != 1 || runtime_.integrated_gpu ||
                    o.kv != "int8" || !rt_.session().document_checkpoints() || !rt_.session().copies_cells() ||
                    rt_.session().reuses_restored_cells() || runtime_.bs.size() != 1 || runtime_.solo_out ||
                    !runtime_.conversations || !runtime_.conversations->enabled() || o.conversation_cache_mib <= 0 ||
                    o.conversation_cache_prefault_mib || runtime_.park_prefault_inflight_bytes() ||
                    !runtime_.check_bytes || o.prompt_cache < 6) return false;
                // Only back up an active image too large to park, even in
                // an empty tier. This adds no new parking allowance.
                const size_t cells = rt_.session().cells_bytes(end);
                if (cells == SIZE_MAX || cells <= (size_t(o.conversation_cache_mib) << 20)) return false;
                const auto single = [&](const ConvCheckpoint& c) {
                    return c.state_a.size() == runtime_.check_bytes && c.state_b.empty() && c.state_c.empty() &&
                           c.state_d.empty() && c.state_e.empty() && c.stage_parts.empty() && c.imgs.empty();
                };
                const auto& chain = runtime_.checks;
                const auto& slot = runtime_.bs.front().checks;
                if (!std::all_of(chain.begin(), chain.end(), single) || !std::all_of(slot.begin(), slot.end(), single) ||
                    std::count_if(chain.begin(), chain.end(), optional_cut) >= int(conv_cache::kStrides) + int(replace_leaf)) return false;
                const size_t held = chain.size() + slot.size();
                return held + spare <= runtime_.check_pool && held + spare <= size_t(o.prompt_cache) &&
                       held + spare <= conv_cache::pool_most(o.prompt_cache, o.batch);
            };
            // An edit restored at an interior pass is now an append. Preserve
            // its normal fallback and, for an oversized image only, the close
            // view covering corrections to the last lines of the new text.
            bool interior_return = false, skip_close = false;
            if (appended && tail_pass && !from_live && !capture.nearby &&
                at >= 81920 && at % 32 == 0 && end > 262144 && prior > at &&
                last > prior && last >= end - 160 && last < end &&
                !runtime_.checks.empty() && backup_room(5) && runtime_.bs.front().checks.empty()) {
                const auto& stop = runtime_.checks.back();
                const int64_t point = near_document_point(prior, last, kDeepDocumentLimit);
                if (stop.interior_leaf && optional_cut(stop) && stop.ids.size() == size_t(at) &&
                    point > prior && runtime_.capture_admit(5 * (runtime_.check_bytes + sizeof(ConvCheckpoint)) +
                            7 * end * sizeof(int32_t), runtime_.untiered_park_floor())) {
                    near = close.pos = point;
                    capture.nearby = &close;
                    interior_return = true;
                }
            }
            const auto offer_backup = [&](int64_t pos, const basalt::core::RunningState& st, std::string& error) {
                // Use an actual settled pass within half a 32K sweep of
                // a quarter boundary. Never request a different read shape.
                int slot = -1;
                if (fresh_pass && runtime_.checks.empty() && runtime_.bs.size() == 1 &&
                    runtime_.bs.front().checks.empty()) {
                    for (int k = 0; k < 3; ++k) {
                        const int64_t target = (k + 1) * end / 4;
                        if (pos > target - 16384 && pos <= target + 16384) slot = k;
                    }
                }
                const bool middle = slot >= 0;
                auto& dest = middle ? interior_cuts[size_t(slot)] : backup;
                const int64_t point = fresh_pass ? std::min(prior - 1, last - 8192) : prior;
                const size_t spare = middle ? 8 : (fresh_pass || (interior_return && !skip_close)) ? 5 : 4;
                if (dest || !backup_plan || pos <= at || pos > point || prior >= last ||
                    (!middle && point - pos >= (fresh_pass ? 24576 : 16384)) || pos - at < 16384 ||
                    st.regions.empty() || !st.peer_regions.empty() || !st.further.empty() ||
                    !backup_room(spare)) return true;
                const uint64_t bytes = st.bytes();
                if (bytes != runtime_.check_bytes || bytes != rt_.session().running_bytes()) return true;
                // Include every ordinary view, the turn and temporary IDs.
                // The optional capture cannot request shedding.
                const uint64_t need = spare * (bytes + sizeof(ConvCheckpoint)) + (spare + 2) * end * sizeof(int32_t);
                if (!runtime_.capture_admit(need, runtime_.untiered_park_floor())) {
                    if (interior_return && !skip_close) {
                        // The ordinary pass needs only four positions. If the
                        // extra view no longer fits, prefer that older stop.
                        skip_close = true;
                        const auto reduced = 4 * (bytes + sizeof(ConvCheckpoint)) + 6 * end * sizeof(int32_t);
                        if (!runtime_.capture_admit(reduced, runtime_.untiered_park_floor())) return true;
                    } else {
                        if (middle || !discard_cuts()) return true;
                        if (!runtime_.capture_admit(need, runtime_.untiered_park_floor())) return true;
                    }
                }
                runtime_.ckd_finish();
                std::vector<basalt::core::SaveSegment> segments;
                for (;;) {
                    try {
                        dest.emplace().ids.assign(ids32.begin(), ids32.begin() + pos);
                        dest->state_a.resize(bytes);
                        // The extra snapshot has a single device and a single stream.
                        // Allocate the descriptor before issuing any device copy.
                        segments.push_back({dest->state_a.data() + st.head.size(), st.regions});
                        break;
                    } catch (const std::bad_alloc&) {
                        dest.reset();
                        if (middle || !discard_cuts()) return true;
                    }
                }
                dest->source = ConvCheckpoint::kPeriodic;
                dest->append_leaf = true;
                dest->interior_leaf = middle;
                std::copy(st.head.begin(), st.head.end(), dest->state_a.begin());
                return basalt::core::checkpoint_copy_out(segments, static_cast<cudaStream_t>(st.stream), error);
            };
            if (explicit_pass || tail_pass || (fresh_pass && backup_room(5))) {
                pr.checkpoint = [&](int64_t pos, const basalt::core::RunningState& st, std::string& error) {
                    if (pass) return true;
                    if (!offer_backup(pos, st, error)) return false;
                    if (fresh_pass) return true;
                    if (tail_pass) {
                        // The engine marks either the whole chunk preceding
                        // the final one or the end of a complete earlier pass.
                        // Unmarked callbacks keep their ordinary short limit.
                        const bool whole = pr.captures == &late_chat && pos == late_chat.pos && pos > at &&
                                           end - pos <= 16384;
                        if ((!at && pos % 16384) || pos <= at || pos >= end ||
                            (!whole && end - pos > rt_.session().prompt_fold_read_limit()) ||
                            st.bytes() != rt_.session().running_bytes()) return true;
                    } else if (!document_pass(pos, end)) return true;
                    const size_t bytes = st.bytes();
                    // Admission without shedding. For a suffix, budget the upcoming
                    // turn snapshot and the temporary ID list in checkpoint_at too.
                    const size_t turn = tail_pass ? bytes + 2 * end * sizeof(int32_t) : 0;
                    const auto fits = [&] {
                        return runtime_.capture_admit(bytes + pos * sizeof(int32_t) + turn,
                                                      runtime_.untiered_park_floor());
                    };
                    if (!fits()) {
                        if (!backup) return true;
                        backup.reset();
                        if (!fits()) return true;
                    }
                    runtime_.ckd_finish();
                    for (;;) {
                        try {
                            pass.emplace().ids.assign(ids32.begin(), ids32.begin() + pos);
                            pass->state_a.resize(bytes);
                            break;
                        } catch (const std::bad_alloc&) {
                            pass.reset();
                            if (!backup) return true;
                            backup.reset();
                        }
                    }
                    pass->source = ConvCheckpoint::kPeriodic;
                    pass->append_leaf = tail_pass;
                    std::copy(st.head.begin(), st.head.end(), pass->state_a.begin());
                    return basalt::core::running_copy_out(st, pass->state_a.data(), error);
                };
            }
            // An independent, optional pass boundary for unmarked documents.
            // Existing chat, image and explicit checkpoint plans always win.
            basalt::model::PrefillText plain{ids32};
            if (plain_text_request && (from_text || held_handle) && !from_live && !resumed_from0 && !resumed_partial &&
                at == read_from && last_part && end == turn_at && end > 32768 && end <= 49152 &&
                !beside && !batch_running && !gridded && !pr.yield && !pr.checkpoint && !pr.captures && !pr.chunk_rows &&
                !pr.more && !pr.rows_after && !pr.next_n && pr.resumed_text && blocks_.empty() &&
                prefix_at < 0 && root_at < 0 && document_at < 0 && pre_root_at < 0 && edit_at < 0 &&
                stride_at.empty() && !separate && !appended && !renew_root && document_cache_enabled() &&
                runtime_.o.prompt_cache >= 6 && runtime_.o.prompt_cache_root <= 256 &&
                runtime_.check_pool >= 4 && runtime_.o.reply_role_token < 0 && runtime_.o.turn_token >= 0 &&
                (int64_t) ids32.size() == n &&
                std::find(ids32.begin(), ids32.end(), runtime_.o.turn_token) == ids32.end() &&
                std::none_of(ids32.begin(), ids32.end(), [&](int32_t id) { return runtime_.token_bytes(id).empty(); })) {
                if (!at && room && runtime_.checks.size() + 2 <= (size_t) runtime_.check_pool) {
                    plain.state = &prefix;
                    pr.plain = &plain;
                } else if (at > 0 && std::any_of(runtime_.checks.begin(), runtime_.checks.end(),
                    [&](const ConvCheckpoint& c) {
                        return c.source == ConvCheckpoint::kPeriodic && c.imgs.empty() &&
                               (int64_t) c.ids.size() == at && std::equal(c.ids.begin(), c.ids.end(), ids32.begin());
                    })) {
                    pr.plain = &plain;
                }
            }
            bool failed = false;
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (failed) return Flow::error;
            if (r.ok() && pr.plain && plain.state && !prefix.regions.empty() && !runtime_.halted()) {
                // A droppable checkpoint in the existing pool, never a pinned root.
                if (plain.boundary <= at || plain.boundary >= end || prefix.bytes() != rt_.session().running_bytes() ||
                    !rt_.checkpoint_at(plain.boundary, ConvCheckpoint::kPeriodic, ids, &prefix)) {
                    emit_err("saving a pass checkpoint failed: %s", runtime_.err.c_str());
                    return Flow::error;
                }
            }
            // The final scratch is borrowed only until the next window.
            // The same one-leaf budget and copy apply to either kind of pass.
            if (tail_pass && pr.captures == &late_chat && !pass && !late_state.regions.empty() &&
                r.ok() && !runtime_.halted() && runtime_.pp_reached >= end && cut_room()) {
                std::string why;
                if (!pr.checkpoint(late_chat.pos, late_state, why)) {
                    emit_err("saving a chat checkpoint failed: %s", why.c_str());
                    return Flow::error;
                }
            }
            if (tail_pass && (!prefix.regions.empty() || runtime_.pp_reached < end || !cut_room())) pass.reset();
            if (!r.ok() || runtime_.halted() || (!fresh_pass && !earlier.regions.empty()) ||
                (!pass && prefix.regions.empty())) backup.reset();
            if (!backup) discard_cuts();
            const size_t primary_rows = pass ? pass->ids.size() : 0;
            if (pass && r.ok() && !runtime_.halted()) {
                if (tail_pass) {
                    auto& chain = runtime_.checks;
                    // A completed later pass replaces the ordinary tail stop.
                    // Earlier interior passes still cover distinct edits.
                    std::erase_if(chain, [&](const ConvCheckpoint& c) {
                        return optional_cut(c) && (!appended || !c.interior_leaf);
                    });
                }
                runtime_.keep_check(std::move(*pass));
            }
            if (r.ok() && pr.captures && !prefix.regions.empty() && !runtime_.halted()) {
                // Keep the chain ordered. All snapshots borrow window scratch and
                // must be copied before any following window can use it.
                const auto save_document = [&](int64_t pos, const basalt::core::RunningState& state, const char* what) {
                    if (state.regions.empty()) return true;
                    if (state.bytes() == rt_.session().running_bytes() &&
                        rt_.checkpoint_at(pos, ConvCheckpoint::kDocument, ids, &state)) return true;
                    emit_err("saving %s failed: %s", what, runtime_.err.c_str());
                    return false;
                };
                if ((mid > at && !save_document(mid, interior, "a document midpoint")) ||
                    (prior > at && !save_document(prior, earlier, "an earlier document checkpoint")))
                    return Flow::error;
                // A declined optional view did not enter the chain. Do not
                // require it when checking the earlier pass for publication.
                if (interior_return && !nearby.regions.empty() &&
                    (skip_close || !runtime_.capture_admit(3 * (runtime_.check_bytes + sizeof(ConvCheckpoint)) +
                            5 * end * sizeof(int32_t), runtime_.untiered_park_floor())))
                    nearby.regions.clear();
                if (capture.nearby && !save_document(near, nearby, "a nearby document checkpoint"))
                    return Flow::error;
                if (prefix.bytes() != rt_.session().running_bytes() ||
                    !rt_.checkpoint_at(last, separate || appended || line > at ? ConvCheckpoint::kDocument : ConvCheckpoint::kRoot, ids, &prefix)) {
                    emit_err("saving a document checkpoint failed: %s", runtime_.err.c_str());
                    return Flow::error;
                }
            }
            if (backup && r.ok() && !runtime_.halted() && runtime_.pp_reached >= end) {
                // A deferred save may remove a failed entry. Drain first, then
                // require the original views in their normal order.
                runtime_.ckd_finish();
                auto& chain = runtime_.checks;
                const size_t cut = backup->ids.size();
                const size_t expected = pass ? primary_rows : size_t(last);
                const auto keep_extra = [&] {
                    if (chain.empty() || chain.back().ids.size() != expected) return;
                    const auto releasable = [&](const ConvCheckpoint& c) { return section_leaf(c, at); };
                    const bool trade = appended && pass &&
                        std::count_if(chain.begin(), chain.end(), optional_cut) == int(conv_cache::kStrides) &&
                        std::any_of(chain.begin(), chain.end(), releasable);
                    if (!backup_room(2, trade)) return;
                    if (pass ? !optional_cut(chain.back())
                             : chain.back().source != (fresh_pass ? ConvCheckpoint::kRoot : ConvCheckpoint::kDocument))
                        return;
                    size_t insert_at = chain.size() - 1;
                    const auto preceding = [&](int64_t offset, const basalt::core::RunningState& state) {
                        if (state.regions.empty()) return true;
                        if (!insert_at || offset <= 0) return false;
                        const auto& c = chain[--insert_at];
                        return c.source == ConvCheckpoint::kDocument && c.ids.size() == size_t(offset);
                    };
                    if (!preceding(near, nearby) || !preceding(prior, earlier) ||
                        chain[insert_at].ids.size() <= cut || (insert_at && chain[insert_at - 1].ids.size() >= cut))
                        return;
                    // One free state now and one for the turn. Both the
                    // individual chain and all holders fit without eviction.
                    static_assert(std::is_nothrow_move_constructible_v<ConvCheckpoint> &&
                                  std::is_nothrow_swappable_v<ConvCheckpoint>);
                    const auto insert = [&](ConvCheckpoint& item) {
                        if (!runtime_.capture_admit(runtime_.check_bytes + 2 * end * sizeof(int32_t),
                                                   runtime_.untiered_park_floor())) return false;
                        try {
                            chain.push_back(std::move(item));
                        } catch (const std::bad_alloc&) {
                            return false;
                        }
                        chain.back().used = ++runtime_.check_clock;
                        // Keep ordinary views later, with their recency order.
                        for (size_t k = chain.size() - 1; k > insert_at; --k) {
                            std::swap(chain[k - 1], chain[k]);
                            std::swap(chain[k - 1].used, chain[k].used);
                        }
                        return true;
                    };
                    if (!insert(*backup)) {
                        if (discard_cuts()) insert(*backup);
                        return;
                    }
                    // No mutation of old interior stops on refusal. A vector
                    // growth above can invalidate all previous iterators.
                    if (trade) {
                        chain.erase(std::find_if(chain.begin(), chain.end(), releasable));
                        return;
                    }
                    if (!fresh_pass || insert_at || !runtime_.bs.front().checks.empty()) return;
                    // Insert latest first at index zero. Existing timestamps
                    // keep the deeper document views ahead of these leaves.
                    for (size_t j = interior_cuts.size(); j > 0; --j) {
                        auto& candidate = interior_cuts[j - 1];
                        if (!candidate) continue;
                        if (!backup_room(2) || candidate->ids.size() >= chain.front().ids.size() ||
                            !insert(*candidate)) break;
                    }
                };
                keep_extra();
                backup.reset();
                discard_cuts();
            }
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                at = end;
                if (as_text) pass_blocks(true);
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                // A lone grid can be withdrawn after its part (for example, if a room check succeeded but the
                // prompt had to borrow expert slots). In that case finish the read without giving way.
                // Once a lagged turn read reaches `ck_to`, finish its remaining <= lag rows so the checkpoint at `ck_to` is saved.
                const bool past_lagged_ck = (ck_to >= 0 && ck_to < to && at >= ck_to) ||
                                            std::any_of(std::begin(late_media_), std::end(late_media_), [&](int64_t c) { return c >= 0 && at >= c; });
                const bool mid_image = as_text && next_block_ < blocks_.size() && blocks_[next_block_].at < at;
                if (r.ok() && grid > 0 && at < text_end && !past_lagged_ck && !mid_image &&
                    (batch_running || rt_.session().prefill_alone_rows() > 0) && yield_admission()) return Flow::quit;
                if (r.ok() && at < text_end && !beside) {
                    mark_first_phase(FirstTokenTiming::Other);
                    if (!prompt_decode_windows(start, [&] { return rt_.read_window_ready(); },
                                               [&] { return rt_.next_batch_window(); })) return Flow::error;
                    if (!rt_.drain_split_pipeline()) return Flow::error;
                    mark_first_phase(FirstTokenTiming::Slots);
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (r.status == basalt::model::Status::Refused) {   // no room for this prompt: the engine serves on
            rt_.session().end_prompt();
            // beside running slots the room comes back when one ends: the admission waits for it (BWAIT, as admit_room's)
            if (runtime_.admit_slot >= 0 && rt_.batch_running()) {
                basalt::log::info("basalt serve", "a request of %lld tokens waits for room at %lld (%s)", (long long) n,
                                  (long long) at, r.message.c_str());
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            emit_err("%s", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            emit_engine_exit(r.message);
            return Flow::error;
        }
        if (runtime_.halted()) {
            // STOP, EOF and critical RAM are otherwise silent: say which one ended the read
            basalt::log::info("basalt serve", "a prompt read was halted: stop %d, stdin lost %d, ram %d",
                              (int) runtime_.stop_req.load(), (int) runtime_.stdin_lost.load(), (int) runtime_.ram_stopped());
            cancelled = true;
            return Flow::quit;
        }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
        const bool image_past_lagged_ck = (ck_to >= 0 && ck_to < to && at >= ck_to) ||
                                          std::any_of(std::begin(late_media_), std::end(late_media_),
                                                      [&](int64_t c) { return c >= 0 && at >= c; });
        if (image && at < to && !image_past_lagged_ck && admission_yieldable() && n - 1 - at > kWindowReadMax &&
            yield_admission())
            return Flow::quit;
    }
    mark_first_phase(FirstTokenTiming::Other);
    // A model with a retained prompt window can save the preceding grid boundary without
    // interrupting the read. An explicit interval owns all periodic checkpoints when set.
    if (runtime_.o.late_edit_checkpoint && runtime_.o.kv_host_vmm && !runtime_.o.kv_host_vmm_auto &&
        !runtime_.o.prompt_cache_every &&
        ck_to > 0 && ck_to == turn_at && ck_to != root_at && at == to && at == n - 1 &&
        runtime_.o.batch == 1 && runtime_.o.prompt_cache > 0 && !runtime_.o.reproducible &&
        !geni && !ppl && req_score < 0 && !reply_drawn() && !req_decode_only && !req_bias_present &&
        runtime_.req_imgs.empty() && runtime_.live_imgs.empty() && !resumed_partial && !resumed_from0 &&
        document_pass_room(runtime_.check_pool, runtime_.o.prompt_cache,
                           runtime_.conversations->enabled(), runtime_.disk.enabled())) {
        const int64_t pos = late_edit_boundary(part_from, at, ck_to, rt_.session().prefill_window_rows(),
                                                rt_.session().checkpoint_lag_rows());
        if (pos > 0 && pos > root_at && !runtime_.halted() &&
            runtime_.capture_admit(runtime_.check_bytes + 2 * pos * sizeof(int32_t), runtime_.untiered_park_floor()) &&
            !rt_.checkpoint_at(pos, ConvCheckpoint::kPeriodic, ids)) {
            emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
            return Flow::error;
        }
    }
    for (int64_t& late : late_media_) {
        if (late < 0 || late > at) continue;
        if (!rt_.checkpoint_at(std::exchange(late, -1), ConvCheckpoint::kTurnEnd, ids)) {
            emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
            return Flow::error;
        }
    }
    if (ck_to >= 0 &&
        !rt_.checkpoint_at(ck_to, part_checkpoint_source(ids, ck_to, root_at, runtime_.o.turn_token,
                                                         stride_checkpoint(ck_to), ck_to == edit_at || ck_to == pre_root_at), ids)) {
        emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
        return Flow::error;
    }
    if (ck_to >= 0 && ck_to == turn_at && ck_to != root_at && turn_anchor) mark_turn_anchor(runtime_.checks, ck_to);
    mark_first_phase(FirstTokenTiming::Checkpoint);
    const bool stride = stride_checkpoint(to);
    if ((after_image || stride) && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
    // the part goes on past a stride: what comes between two of its chunks comes here too
    const bool mid_image = as_text && next_block_ < blocks_.size() && blocks_[next_block_].at < at;
    if (((stride && on_grid && (ran || rt_.session().prefill_alone_rows() > 0)) ||
         (after_image && !runtime_.halted() && admission_yieldable() && n - 1 - at > kWindowReadMax)) &&
        !mid_image && yield_admission())
        return Flow::quit;
    if (stride && between) {
        mark_first_phase(FirstTokenTiming::Other);
        if (!prompt_decode_windows(chunk_start, [&] { return rt_.read_window_ready(); },
                                   [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        mark_first_phase(FirstTokenTiming::Slots);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on
// the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at the greatest), so the
// slots go on decoding and the chunk takes what the card has left. The chunk and the windows share no scratch and no
// session, so every row's bits are those of the same work run alone. `failed`: a window failed (its ERR is out).
basalt::model::Result SessionRequest::read_beside(basalt::model::PrefillRequest& pr, bool& failed) {
    basalt::model::ModelSession& ses = rt_.session();
    basalt::model::PrefillRequest req = pr;
    std::atomic<int64_t> reached{-1};
    const int64_t base = pr.pos;
    req.progress = [&reached, base](int k) { reached.store(base + k); };
    req.live = nullptr;
    req.stop = nullptr;
    req.beside = true;
    std::atomic<bool> done{false};
    basalt::model::Result res;
    auto& credit = basalt::model::beside_credit();
    auto& need = basalt::model::beside_need();
    auto& unpaced = basalt::model::beside_unpaced();
    const auto share = [&, step = ses.beside_step_tokens()] { return basalt::model::step_tokens(rt_.last_round_rows, step); };
    const bool paced = ses.prefill_beside_paced();
    const bool ready0 = paced && !failed && rt_.read_window_ready();
    credit.store(basalt::model::beside_initial_credit(share(), ready0), std::memory_order_release);
    need.store(0, std::memory_order_release);
    unpaced.store(!ready0, std::memory_order_release);
    basalt::model::batch_capture_held().store(true, std::memory_order_release);
    std::exception_ptr worker_error;
    struct BesideScope {
        basalt::model::ModelSession& session;
        std::atomic<bool>& finished;
        std::thread worker;
        ~BesideScope() {
            basalt::model::beside_unpaced().store(true, std::memory_order_release);
            if (worker.joinable()) {
                // If a window throws, the worker may still need the serving thread to return its loan.
                while (!finished.load(std::memory_order_acquire)) {
                    session.beside_service();
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                worker.join();
            }
            basalt::model::beside_unpaced().store(false, std::memory_order_release);
            basalt::model::beside_need().store(0, std::memory_order_release);
            basalt::model::beside_credit().store(0, std::memory_order_release);
            basalt::model::batch_capture_held().store(false, std::memory_order_release);
        }
    } scope{ses, done, {}};
    scope.worker = std::thread([&] {   // (a session makes its own card current for a prompt read, on any thread)
        try {
            res = ses.prefill_chunk(req);
        } catch (...) {
            worker_error = std::current_exception();
        }
        done.store(true, std::memory_order_release);
    });
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    int64_t baseline_round_us = 0;
    auto last_round = Clock::now();
    while (!done.load(std::memory_order_acquire)) {
        ses.beside_service();
        if (!paced) {
            if (!failed && rt_.beside_window_ready()) {
                if (!rt_.next_batch_window()) failed = true;
                basalt::core::progress_beat();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        if (!failed && rt_.read_window_ready()) {
            unpaced.store(false, std::memory_order_release);
            const int64_t s = share();
            const int64_t waited_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - last_round).count();
            if (!basalt::model::beside_should_run_round(credit.load(std::memory_order_acquire), s,
                                                        need.load(std::memory_order_acquire), waited_us,
                                                        basalt::model::beside_wait_budget_us(baseline_round_us))) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            const auto t0 = Clock::now();
            if (!rt_.next_batch_window()) failed = true;
            const auto t1 = Clock::now();
            const int64_t round_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            baseline_round_us = basalt::model::beside_update_round_us(baseline_round_us, round_us);
            last_round = t1;
            basalt::model::beside_grant(share());
            basalt::core::progress_beat();
        } else {
            unpaced.store(true, std::memory_order_release);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    scope.worker.join();
    if (worker_error) std::rethrow_exception(worker_error);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission() {
    runtime_.answer_left();
    const int b = runtime_.admit_slot;
    if (!admission_can_yield(b, runtime_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache)) return false;
    {
        std::lock_guard<std::mutex> lk(runtime_.in_mu);
        const std::string want = "BYIELD " + std::to_string(b);
        auto it = std::find(runtime_.in_lines.begin(), runtime_.in_lines.end(), want);
        if (it == runtime_.in_lines.end()) return false;
        runtime_.in_lines.erase(it);
    }
    runtime_.ckd_finish();
    BSlot& sb = runtime_.bs[(size_t) b];
    auto sfx = std::move(sb.sfx);
    sb = BSlot{};
    sb.sfx = std::move(sfx);
    sb.ids.assign(ids32.begin(), ids32.begin() + at);
    sb.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
    sb.adapter = runtime_.adapter_cached;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.partial_prompt = ids32;
    sb.partial_imgs = runtime_.req_imgs;
    sb.partial_owner = held_handle;
    sb.checks = share_chain(runtime_.checks);
    sb.idle_busy = runtime_.busy_now();
    sb.idle_wall = Clock::now();
    if (b == 0 && runtime_.slot0_solo()) {
        runtime_.live = sb.ids;
        runtime_.live_imgs = sb.imgs;
        runtime_.live_ok = true;
    }
    runtime_.pp_reached = std::max(runtime_.pp_reached, at);
    yielded_at = at;
    yielded_slot = b;
    cancelled = true;
    rt_.session().end_prompt();
    basalt::log::info("basalt serve", "slot %d's read gives way at %lld of %lld tokens", b, (long long) at, (long long) n);
    return true;
}

Flow SessionRequest::complete_begin() {
    if (!basalt::core::diagnostics().decode_timing || windows == 0) return Flow::proceed;
    using Host = basalt::core::DecodeHostTiming;
    const double w = (double) windows;
    const double emit = host_timing_.ms[Host::kEmit];
    const double draft = std::max(0.0, timing_commit_draft_emit_ - timing_commit_ - emit);
    basalt::log::info("basalt decode timing",
                      "%lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window: verify %.2f, commit/emit %.2f, draft %.2f",
                      (long long) windows, timing_rows_ / w, produced_n / w, decode_ms / w,
                      timing_verify_ / w, (timing_commit_ + emit) / w, draft / w);
    const auto adapt = rt_.session().decode_adapt_stats();
    std::string phases;
    for (int i = 0; i < Host::kHostPhases; ++i) {
        char b[80];
        std::snprintf(b, sizeof b, "%s%s %.3f", i == 0 ? "" : ", ", Host::names[i], host_timing_.ms[i] / w);
        phases += b;
    }
    basalt::log::info("basalt decode host", "ms/window: %s; adapt thread %.3f; swaps copied %.1f MiB in, %.1f MiB out",
                      phases.c_str(), (double) (adapt.worker_ns - adapt0_.worker_ns) / (w * 1e6),
                      (double) (adapt.in_bytes - adapt0_.in_bytes) / 1048576.0,
                      (double) (adapt.out_bytes - adapt0_.out_bytes) / 1048576.0);
    return Flow::proceed;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    int32_t pick = 0;
    basalt::model::ModelSession* s = &rt_.session();
    // Return any open prompt-path cache loan before running verifier windows (mirrors slot_read's read_window path),
    // so folded prompt tail tokens run with the full resident expert cache instead of spilling to the doorbell graph.
    mark_first_phase(FirstTokenTiming::Other);
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::PromptEnd);
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        if (join_read_tail(at, to, n, fw, max_new) && !req_decode_only && !batch_first && read_from == 0 &&
            runtime_.o.prompt_cache == 0 && runtime_.o.batch == 1 && req_sp.greedy && req_logprobs < 0 &&
            !ppl && req_score < 0 && !req_bias_present && runtime_.req_imgs.empty() && !script_guard.on && (!gguard || !gguard->on()) &&
            s->fold_read_tail(ids32.data() + at, keep)) {
            // The first decode window will commit these prompt rows and emit only its last pick.
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
        basalt::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        mark_first_phase(FirstTokenTiming::Other);
        basalt::model::Result r = s->decode_window(d);
        mark_first_phase(FirstTokenTiming::Windows);
        if (first_token_timing) ++first_token_timing->windows;
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        mark_first_phase(FirstTokenTiming::Commit);
        if (!r.ok()) {
            emit_engine_exit(r.message);
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
