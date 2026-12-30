// Dense and grouped products for the Mistral 5 prompt path.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "models/mistral5/prompt_host.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/session_internal.hpp"
#include "../../kernels/cuda/sm_count_cache.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = xq_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mlp_ready(up, down, rows, y, st);
}

void PromptPath::feed(const Mx8& up, const Mx8& down, float* streams, const float* update, const float* update2,
                      const float* write, const float* retain, const float* logit, const float* norm, int rows,
                      float* y, cudaStream_t st) {
    stream_feed(streams, update, update2, write, retain, m_.geo().max_forget, logit, norm, m_.geo().rms_eps,
                rows, xq_, st);
    mlp_ready(up, down, rows, y, st);
}

void PromptPath::mlp_ready(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, xq_, rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, xq_, rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    mx8_planes(down, eb_.xq_h, rows, y, st);
    // The first router below also covers a model without a leading MLP.
    if (first_pending_ && assisted_ && !selective_rows_) issue_initial(st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, xb_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y,
                         int64_t ld_y, bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

bool PromptPath::gdp_planes(const Mx8& projection, const float* planes, int rows, float* out, const uint16_t* weights,
                            int64_t n_out, float* ab, int64_t ld, cudaStream_t st, float* gate) {
    const auto* bf = reinterpret_cast<const uint16_t*>(planes);
    const auto* act = bf + (size_t) rows * projection.K;
    bool separate = false;
    // The first 132 tiles keep their original pitch for the convolution and every history cut.
    // Send the last 12 to the router scratch, which is free until the gate is consumed.
    constexpr int C = 16896, O = 1536;
    if (gate && scan_batch_ && rows >= 4096 && rows <= kMaxChunk && rows <= rows_ &&
        gate == w_->xln && out == w_->proj && planes == w_->xa && ab == w_->ab &&
        gate != out && gate != planes && gate != ab && gate != w_->conv && gate != w_->go &&
        m_.context() == (1 << 20) && m_.kv_fmt() == KvFmt::Int8 && projection.w && !projection.paired &&
        projection.rows == C + O && projection.K == 3072 && n_out == 96 && ld == 480 &&
        ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(gate) |
          reinterpret_cast<uintptr_t>(out)) & 15) == 0) {
        static bk::SmCountCache<> cards;
        const int sms = cards.get(m_.device(), [](int dev, int& count) {
            return cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
        });
        const int64_t row_bytes = projection.K / 128 * 132;
        const mx::DenseOut d[2] = {{projection.w, C, out, C + O}, {projection.w + C * row_bytes, O, gate, O}};
        if (sms == 170 && mx::dense_fits(projection.K, d, 2)) {
            mx::dense(d, 2, projection.K, act, rows, false, st);
            separate = true;
        }
    }
    if (!separate) mx8_planes(projection, act, rows, out, st);
    gemm_xb(weights, n_out, projection.K, bf, rows, ab, ld, false, st);
    return separate;
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    if (first_pending_) issue_initial(st);
    if (assisted_ && !selective_rows_ && pending_ >= 0)
        issue(std::exchange(pending_, -1), st);
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

void PromptPath::latent(int l, const float* lat, const int32_t* ids, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    // Start transfers before the mixer as usual. Its fork event publishes
    // the sorted indices, split plan and ready prefix to the side stream.
    if (selective_rows_) {
        if (pending_ != -1) throw std::runtime_error("an expert group is still pending");
        const auto& g = m_.geo();
        bk::moe_sort(ids, rows, g.n_used, g.n_expert, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
        ready_blocks_ = stage_active(l, rows, st);
    }
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (routed_) return experts_routed(l, w_->lat, ids, rows, out, st);
    if (selective_rows_) {
        if (l != pending_ || rows != selective_rows_) throw std::runtime_error("wrong ready expert group");
        run_group(l, rows, out, eb_.split_plan, ready_blocks_, st);
        return;
    } else if (staging_) {
        require_stage(cudaStreamWaitEvent(st, copied_[l % banks_], 0));
    }
    PromptReplay replay{};
    if (assisted_) {
        // This layer has the same ranked slots as the single-chunk path.
        // The late subset changes with the actual row count in the last chunk.
        static_assert(kHostRows == PromptReplay::rows);
        if (!host_ || !w_->combine_early || joined_ || rows < 2048 || rows > PromptHost::kLimit ||
            NE != 512 || g.n_used != 10 || g.n_ff_exp != 4096 || g.n_latent != 768 || !w_->prompt_rows(rows))
            throw std::runtime_error("invalid grouped prompt geometry");
        replay.cuts = reinterpret_cast<const PromptCuts*>(w_->ffh);
        replay.workers = host_->pool->active_workers();
        const auto& slots = ram_[(size_t) l];
        for (size_t i = (size_t) prompt_ahead(l, rows); i < slots.size(); ++i) {
            const int e = slots[i].expert;
            if (unsigned(e) >= 512) throw std::runtime_error("invalid grouped prompt expert");
            replay.late[e >> 5] |= 1u << (e & 31);
        }
    }
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->fmt(l).sparse_down, m_.tier()->fmt(l).down_sectors,
                    nullptr, -1, assisted_ ? &replay : nullptr);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess)
        timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        require_stage(cudaEventRecord(done_[l % banks_], st));
        // Submit the first layer's last projection before filling bank 0
        // again. The next router issues the copy, still fenced by done_[0].
        if (l == 0 && assisted_ && !selective_rows_ && stage_ahead_ == 2) pending_ = 2;
        else if (l + stage_ahead_ < g.n_moe) issue(l + stage_ahead_, st);
        else if (refill_last_ && l + banks_ == g.n_moe) refill_draft();
    }
}

void PromptPath::run_group(int l, int rows, float* out, int32_t* plan, int blocks, cudaStream_t st) {
    if (!blocks) return;
    const Geometry& g = m_.geo();
    const size_t offset = (size_t) l * g.n_expert;
    ExpertBufs group = eb_;
    group.blk = plan;
    expert_products(g, group, reinterpret_cast<const unsigned long long*>(up_ptrs_ + offset),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + offset), xq_lat_, rows, nullptr, rows,
                    (int64_t) rows * g.n_used, out, st, m_.tier()->fmt(l).sparse_down, m_.tier()->fmt(l).down_sectors, nullptr, blocks);
}

void PromptPath::finish_experts(int l, int rows, float* out, cudaStream_t st) {
    if (routed_) return cpu_merge(out, st);
    if (!selective_rows_) return;
    if (l != pending_ || rows != selective_rows_) throw std::runtime_error("wrong pending expert group");
    const int n = m_.geo().n_expert + 1;
    const bool proposed = assisted_ && host_->count;
    if (proposed) host_->join();
    const bool collected = proposed && host_->rejected != host_->selected;
    if (proposed && host_->rejected.any()) {
        // Restore only rejected experts. The original group offsets remain unchanged.
        stage_selected(l, io_h_, true);
        auto* restored = io_h_ + 3 * n;
        prompt_cpu_omit(host_->selected & ~host_->rejected, restored);
        late_blocks_ = restored[n - 1];
        require_stage(cudaMemcpyAsync(eb_.split_plan + n, restored, n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        require_stage(cudaEventRecord(staged_, st));
    }
    if (collected) {
        // The bounds readback completed earlier uses of out. The live GPU groups write
        // disjoint rows. Publish the CPU rows before recording the final copy event.
        for (int i = 0; i < host_->count; ++i) {
            if (host_->rejected[host_->jobs[i].expert]) continue;
            batch_dst_.push_back(out + (size_t) host_->jobs[i].dest * PromptHost::kWidth);
            batch_src_.push_back(host_->data->result[i]);
            batch_len_.push_back(PromptHost::kWidth * sizeof(float));
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        require_stage(cudaEventRecord(copied_[l & 1], copy_));
    }
    if (proposed && l + 1 >= initial_prompt_layers(rows) && l + 1 < m_.geo().n_moe)
        stage_selected(l + 1, nullptr);
    // The next bounds readback on st finishes all result transfers before reuse.
    require_stage(cudaStreamWaitEvent(st, copied_[l & 1], 0));
    run_group(l, rows, out, eb_.split_plan + n, late_blocks_, st);
    require_stage(cudaEventRecord(done_[l & 1], st));
    pending_ = -1;
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw, int blocks, const PromptReplay* replay) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    if (ids) bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    if (blocks < 0) mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = blocks < 0 ? mx::max_blocks_w4(max_pairs, NE) : blocks;
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    if (replay && replay->workers > 1) {
        // Preserve the ordinary product for every refused group. The
        // selected one- and two-row groups need the FP32 up result before
        // the original table's activation. Reuse the unmodified W4A8 MMA.
        auto* scratch = reinterpret_cast<PromptReplayScratch*>(out);
        prompt_replay_plan(*replay, b.bounds, b.tok, b.split_plan, scratch, st);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("cannot plan grouped prompt rows");
        mx::Product subset = up;
        subset.bounds = b.split_plan;
        subset.blk_off = b.split_plan + NE + 1;
        subset.blocks = PromptReplay::rows;
        subset.ids = scratch->token;
        subset.relu2_act = nullptr;
        subset.dst = scratch->up[0];
        subset.ld_dst = F;
        mx::run(subset, st);
        prompt_replay_apply(*replay, b.split_plan, scratch, up_blobs, dn_blobs, down_sectors,
                            xq_lat, rows, b.xq_h, st);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("cannot recover grouped prompt rows");
    }
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.down_sectors = down_sectors;
    dn.colmajor_w4 = colmajor_down;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

}  // namespace basalt::models::mistral5
