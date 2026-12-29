// src/models/mistral5/prompt_scan_fork.cpp - find disjoint space for overlapping the recurrent scan and experts.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt_host.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {

bool PromptPath::batched_scan(int rows, bool parallel) {
    if (!scan_batch_ || rows < 2048 || rows > rows_) return false;
    if (!scan_reported_) {
        basalt::log::info("basalt mistral5", "gdp scan fp32: %d rows (%d heads, %s)",
                          rows, m_.geo().gdp.heads, parallel ? "parallel" : "serial");
        scan_reported_ = true;
    }
    return true;
}

float* PromptPath::scan_destination(int rows) const {
    // After the routing and GDP projections, the router plane can hold the gate. The scan
    // still owns conv, so a joined chunk cannot send the expert outputs to ex_rows there.
    // A single, two-bank FP8 read may run its ready group beside GDP.
    // Leave CPU assistance, joined chunks and late rows on their normal paths.
    if (selective_rows_ && (!scan_batch_ || rows != selective_rows_ || rows <= PromptHost::kLimit || assisted_ ||
        w_->combine_early || m_.context() != (1 << 20) || m_.kv_fmt() != KvFmt::Fp8)) return nullptr;
    if (routed_ || rows < 2048 || rows > rows_ || !staging_ || m_.slots() != 1 ||
        !m_.tier()->peers().empty() || m_.tier()->spill().experts) return nullptr;
    const Geometry& g = m_.geo();
    if (g.n_embd != 3072 || g.n_used != 10 || g.n_latent != 768 || g.n_ff_exp != 4096 ||
        g.n_expert != 512 || g.n_moe != 28 || g.gdp.heads != 24 || g.gdp.n != 3 || g.gdp.conv != 4 ||
        eb_.xq_h != w_->proj) return nullptr;
    if (!w_->combine_early) return w_->ex_rows;
    // Both areas fit in the old projection. Round up before the stores of the down product.
    const size_t offset = (ExpertBufs::hidden_bytes(g, rows) + 255) & ~size_t(255);
    const size_t bytes = (size_t) rows * g.n_used * g.n_latent * sizeof(float);
    const size_t room = (size_t) rows * (g.gdp.conv_cols() + g.gdp.out_cols()) * sizeof(float);
    return offset + bytes <= room ? w_->proj + offset / sizeof(float) : nullptr;
}

}  // namespace basalt::models::mistral5
