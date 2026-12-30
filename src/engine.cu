// engine.cu — Pure-Pascal sm_61 Inkling-2-Mini inference engine implementation.
// Drives all 48 virtual layers (6 prelude + 3x12 looped core + 6 epilogue) across
// NCARD in {1, 2, 4, 8} GP104/GP102 GPUs with CUDA Graphs, BAR1/Host-UVA rings,
// FP16 & KV8 caches, rollback-safe short-conv snapshots, and DSpark speculation.
#include "engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "inkling_attn.cuh"
#include "inkling_kernels.cuh"
#include "inkling_moe.cuh"
#include "peer_ring.cuh"

namespace ink {

namespace {

[[maybe_unused]] constexpr int RING_CLEAR_PERIOD = 96;  // Zero ring buffers every 96 tags (well under 16-bit 256-tag wrap)
constexpr int ATTN_GLOBAL_SPLITS = 8;  // Split-K factor on global attention layers (<= ATTN_SPLIT_MAX)

void eck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("engine cuda ") + what + ": " + cudaGetErrorString(e));
    }
}

void* wmalloc(CardWork& W, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    eck(cudaSetDevice(W.dev), "wmalloc setdev");
    eck(cudaMalloc(&p, bytes), "wmalloc cudaMalloc");
    W.dev_allocs.push_back(p);
    return p;
}

void* whost(CardWork& W, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    eck(cudaSetDevice(W.dev), "whost setdev");
    eck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable), "whost cudaHostAlloc");
    W.host_allocs.push_back(p);
    return p;
}

}  // namespace

InklingEngine::InklingEngine(InklingModel& model, const EngineOpts& opts)
    : m_(model), opts_(opts) {
    if (opts_.max_ctx < 64 || opts_.max_ctx > 1048576) {
        throw std::runtime_error("engine: max_ctx out of range (64..1048576)");
    }
    cards_.resize(NCARD);
    const int n_virt = m_.hp().n_virt();
    const int loop_passes = m_.hp().loop_passes;
    const size_t total_conv_elems = (size_t) n_virt * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
    const size_t xq_dim = (size_t) std::max(2 * N_EMB, Q_DIM_CARD);

    for (int c = 0; c < NCARD; ++c) {
        auto& W = cards_[(size_t) c];
        const auto& cm = m_.card(c);
        W.dev = cm.dev;
        W.card_idx = c;
        W.kv8 = opts_.kv8;
        eck(cudaSetDevice(W.dev), "ctor setdev");
        eck(cudaStreamCreateWithFlags(&W.st, cudaStreamNonBlocking), "ctor stream");

        // Ping-pong activation & AttnRes block buffers
        W.cur        = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.prelude    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.inp_sa     = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.ffn_inp    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.block_bank = reinterpret_cast<float*>(wmalloc(W, 12ull * INK_MAXT * N_EMB * sizeof(float)));
        W.prev_bank  = reinterpret_cast<float*>(wmalloc(W, 4ull * INK_MAXT * N_EMB * sizeof(float)));
        W.loop_msgs  = reinterpret_cast<float*>(wmalloc(W, 4ull * INK_MAXT * N_EMB * sizeof(float)));
        for (int j = 0; j < 3; ++j) {
            W.qkv_inp[j] = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        }
        W.ctrl_tmp = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * 2 * N_EMB * sizeof(float)));
        W.ctrl_mid = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * LOOP_GATE_RANK * sizeof(float)));
        W.ctrl_g   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.ctrl_f   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));

        // Quantized activation twins
        W.xq   = reinterpret_cast<int8_t*>(wmalloc(W, (size_t) INK_MAXT * xq_dim));
        W.xd   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * (xq_dim / 32) * sizeof(float)));
        W.xsum = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * (xq_dim / 32) * sizeof(int)));
        W.xq81 = reinterpret_cast<BlockQ8_1*>(wmalloc(W, (size_t) INK_MAXT * (N_EMB / 32) * sizeof(BlockQ8_1)));

        // Attention scratch
        W.q_buf      = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * Q_DIM_CARD * sizeof(float)));
        W.k_buf      = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * KV_DIM_CARD * sizeof(float)));
        W.v_buf      = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * KV_DIM_CARD * sizeof(float)));
        W.rel_buf    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * REL_DIM_CARD * sizeof(float)));
        W.sink_buf   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * NQ_CARD * sizeof(float)));
        W.rel_tab    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * NQ_CARD * (REL_EXTENT + 1) * sizeof(float)));
        W.gate_buf   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * Q_DIM_CARD * sizeof(float)));
        W.att_out    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * Q_DIM_CARD * sizeof(float)));
        W.att_part   = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * NQ_CARD * ATTN_SPLIT_MAX * (HD + 2) * sizeof(float)));
        W.conv_dyn_k = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * NKV_CARD * SCONV_K * sizeof(float)));
        W.conv_dyn_v = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * NKV_CARD * SCONV_K * sizeof(float)));
        W.tau_buf    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * sizeof(float)));

        // MoE scratch
        W.router_logits = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EXP * sizeof(float)));
        W.top_ids       = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * sizeof(int)));
        W.top_w         = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * sizeof(float)));
        W.moe_gu        = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * 2 * FF_CARD_MAX * sizeof(float)));
        W.moe_hq        = reinterpret_cast<int8_t*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * FF_CARD_MAX));
        W.moe_hd        = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * (FF_CARD_MAX / 32) * sizeof(float)));
        W.moe_hsum      = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * (FF_CARD_MAX / 32) * sizeof(int)));
        W.moe_out       = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * TOP_K * N_EMB * sizeof(float)));
        W.bo_buf        = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.moe_exp_cnt    = reinterpret_cast<int*>(wmalloc(W, (size_t) N_EXP * sizeof(int)));
        W.moe_exp_pairs  = reinterpret_cast<int*>(wmalloc(W, (size_t) N_EXP * MOE_GRP_STRIDE * sizeof(int)));
        W.moe_active_exp = reinterpret_cast<int*>(wmalloc(W, (size_t) N_EXP * sizeof(int)));
        W.moe_n_active   = reinterpret_cast<int*>(wmalloc(W, sizeof(int)));

        // LM head & argmax/top-k/penalty scratch
        W.head_logits = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * (size_t) cm.n_vocab * sizeof(float)));
        if (cm.lm_head_6p2.hi != nullptr) {
            W.head_xq = reinterpret_cast<int8_t*>(wmalloc(W, (size_t) INK_MAXT * N_EMB));
            W.head_xd = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * (N_EMB / 32) * sizeof(float)));
            W.vh_work.max_rows = cm.n_vocab;
            W.vh_work.max_in   = N_EMB;
            W.vh_work.max_T    = INK_MAXT;
            W.vh_work.xd_half  = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * (N_EMB / 32) * sizeof(float)));
            W.vh_work.sx253    = reinterpret_cast<int32_t*>(wmalloc(W, (size_t) INK_MAXT * (N_EMB / 16) * sizeof(int32_t)));
            W.vh_work.act_meta = reinterpret_cast<float2*>(wmalloc(W, (size_t) INK_MAXT * sizeof(float2)));
            W.vh_work.lb       = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * (size_t) cm.n_vocab * sizeof(float)));
            W.vh_work.ub       = W.head_logits;  // reuse head_logits (0 duplicate [INK_MAXT * n_vocab] alloc)
            W.vh_work.cta_max  = reinterpret_cast<float*>(wmalloc(W, vhead_cta_max_floats(cm.n_vocab, INK_MAXT) * sizeof(float)));
            W.vh_work.lcut     = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * sizeof(float)));
            W.vh_work.cand_idx = reinterpret_cast<int32_t*>(wmalloc(W, (size_t) INK_MAXT * (size_t) cm.n_vocab * sizeof(int32_t)));
            W.vh_work.cand_cnt = reinterpret_cast<uint32_t*>(wmalloc(W, (size_t) INK_MAXT * sizeof(uint32_t)));
            W.vh_work.am_keys  = reinterpret_cast<unsigned long long*>(wmalloc(W, (size_t) INK_MAXT * sizeof(unsigned long long)));
            W.vh_work.err      = reinterpret_cast<unsigned*>(wmalloc(W, sizeof(unsigned)));
            eck(cudaMemset(W.vh_work.am_keys, 0, (size_t) INK_MAXT * sizeof(unsigned long long)), "zero vh am_keys");
            eck(cudaMemset(W.vh_work.err, 0, sizeof(unsigned)), "zero vh err");
        }
        W.best_val    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * sizeof(float)));
        W.best_idx    = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * sizeof(int)));
        W.topk_val    = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * INK_TOPK_N * sizeof(float)));
        W.topk_idx    = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * INK_TOPK_N * sizeof(int)));
        W.pen_tok     = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * INK_PEN_MAX_UNIQUE * sizeof(int)));
        W.pen_cnt     = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * INK_PEN_MAX_UNIQUE * sizeof(int)));
        W.pen_n       = reinterpret_cast<int*>(wmalloc(W, (size_t) INK_MAXT * sizeof(int)));
        W.pen_par     = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * 3 * sizeof(float)));

        // KV Cache across all n_virt virtual slots (SWA-1024 circular + global)
        W.kv_cap.assign((size_t) n_virt, 0);
        W.kv_k16.assign((size_t) n_virt, nullptr);
        W.kv_v16.assign((size_t) n_virt, nullptr);
        W.kv_k8.assign((size_t) n_virt, nullptr);
        W.kv_v8.assign((size_t) n_virt, nullptr);
        W.kv_ks.assign((size_t) n_virt, nullptr);
        W.kv_vs.assign((size_t) n_virt, nullptr);
        for (int v = 0; v < n_virt; ++v) {
            const int ip = phys_layer_of_visit(v, loop_passes);
            const bool swa = is_swa_phys(ip);
            const int cap = swa ? (SWA_WINDOW + INK_MAXT) : opts_.max_ctx;
            W.kv_cap[v] = cap;
            if (W.kv8) {
                W.kv_k8[v] = reinterpret_cast<int8_t*>(wmalloc(W, (size_t) cap * KV_DIM_CARD));
                W.kv_v8[v] = reinterpret_cast<int8_t*>(wmalloc(W, (size_t) cap * KV_DIM_CARD));
                W.kv_ks[v] = reinterpret_cast<__half*>(wmalloc(W, (size_t) cap * NKV_CARD * sizeof(__half)));
                W.kv_vs[v] = reinterpret_cast<__half*>(wmalloc(W, (size_t) cap * NKV_CARD * sizeof(__half)));
            } else {
                W.kv_k16[v] = reinterpret_cast<__half*>(wmalloc(W, (size_t) cap * KV_DIM_CARD * sizeof(__half)));
                W.kv_v16[v] = reinterpret_cast<__half*>(wmalloc(W, (size_t) cap * KV_DIM_CARD * sizeof(__half)));
            }
        }

        // Short-conv recurrent state + speculative rollback snapshots
        W.conv_state = reinterpret_cast<float*>(wmalloc(W, total_conv_elems * sizeof(float)));
        W.conv_snap  = reinterpret_cast<float*>(wmalloc(W, (size_t) INK_MAXT * total_conv_elems * sizeof(float)));

        // Control scalars & pinned host staging
        W.ctl_dev       = reinterpret_cast<int*>(wmalloc(W, 2 * sizeof(int)));
        W.tag_dev       = reinterpret_cast<unsigned*>(wmalloc(W, sizeof(unsigned)));
        W.host_emb      = reinterpret_cast<float*>(whost(W, (size_t) INK_MAXT * N_EMB * sizeof(float)));
        W.host_best_val = reinterpret_cast<float*>(whost(W, (size_t) INK_MAXT * sizeof(float)));
        W.host_best_idx = reinterpret_cast<int*>(whost(W, (size_t) INK_MAXT * sizeof(int)));
        W.host_topk_val = reinterpret_cast<float*>(whost(W, (size_t) INK_MAXT * INK_TOPK_N * sizeof(float)));
        W.host_topk_idx = reinterpret_cast<int*>(whost(W, (size_t) INK_MAXT * INK_TOPK_N * sizeof(int)));
        W.host_pen_tok  = reinterpret_cast<int*>(whost(W, (size_t) INK_MAXT * INK_PEN_MAX_UNIQUE * sizeof(int)));
        W.host_pen_cnt  = reinterpret_cast<int*>(whost(W, (size_t) INK_MAXT * INK_PEN_MAX_UNIQUE * sizeof(int)));
        W.host_pen_n    = reinterpret_cast<int*>(whost(W, (size_t) INK_MAXT * sizeof(int)));
        W.host_pen_par  = reinterpret_cast<float*>(whost(W, (size_t) INK_MAXT * 3 * sizeof(float)));

        if (opts_.route_count) {
            W.route_cnt = reinterpret_cast<unsigned*>(wmalloc(W, (size_t) N_PHYS * N_EXP * sizeof(unsigned)));
            eck(cudaMemset(W.route_cnt, 0, (size_t) N_PHYS * N_EXP * sizeof(unsigned)), "zero route_cnt");
        }
    }

    coinflip_f64_enabled_ = env_flag("INK_COINFLIP_F64", true);
    if (const char* mv = std::getenv("INK_COINFLIP_MARGIN"); mv && *mv) {
        const float m = std::strtof(mv, nullptr);
        if (m > 0.0f && m < 10.0f) coinflip_margin_ = m;
    }

    reset();
}

InklingEngine::~InklingEngine() {
    if (ds_ && !ds_states_.empty()) {
        ds_->free_state(ds_states_);
    }
    for (auto& W : cards_) {
        cudaSetDevice(W.dev);
        for (int t = 0; t <= INK_MAXT; ++t) {
            if (W.win_graphs[t]) {
                cudaGraphExecDestroy(W.win_graphs[t]);
                W.win_graphs[t] = nullptr;
            }
            if (W.win_graphs_nohead[t]) {
                cudaGraphExecDestroy(W.win_graphs_nohead[t]);
                W.win_graphs_nohead[t] = nullptr;
            }
        }
        if (W.st) cudaStreamDestroy(W.st);
        for (void* p : W.dev_allocs) cudaFree(p);
        for (void* p : W.host_allocs) cudaFreeHost(p);
    }
}

void InklingEngine::reset() {
    pos_ = 0;
    max_written_pos_ = 0;
    last_T_ = 0;
    uncommitted_ = false;
    last_skipped_head_ = false;
    const size_t total_conv_bytes =
        (size_t) m_.hp().n_virt() * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN * sizeof(float);

    for (int c = 0; c < NCARD; ++c) {
        auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "reset setdev");
        eck(cudaMemsetAsync(W.conv_state, 0, total_conv_bytes, W.st), "reset conv_state");
    }
    if (ds_ && !ds_states_.empty()) {
        std::vector<cudaStream_t> sts(NCARD);
        for (int c = 0; c < NCARD; ++c) sts[(size_t) c] = cards_[(size_t) c].st;
        ds_->reset_state(ds_states_, sts);
    }
    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "reset sync setdev");
        eck(cudaStreamSynchronize(cards_[(size_t) c].st), "reset sync");
    }
}

void InklingEngine::dspark_attach(const DSpark& ds) {
    const int n_virt = m_.hp().n_virt();
    for (int tl : ds.target_layers()) {
        if (tl < 0 || tl > n_virt) {
            throw std::runtime_error(
                "dspark_attach: drafter target_layer=" + std::to_string(tl) +
                " exceeds active n_virt=" + std::to_string(n_virt) +
                " (loop_passes=" + std::to_string(m_.hp().loop_passes) +
                "); omit --dspark when overriding --loop-passes below trained loop count");
        }
    }
    if (ds_ && !ds_states_.empty()) {
        ds_->free_state(ds_states_);
    }
    ds_ = &ds;
    ds_->init_state(ds_states_, opts_.max_ctx);
    max_written_pos_ = 0;
    ds_trace_en_ = opts_.phase_trace || env_flag("INK_DS_TRACE", false);
    ds_trace_ = DSparkTrace{};
    // Invalidate existing CUDA graphs so they recapture with DSpark tap captures enabled
    for (int c = 0; c < NCARD; ++c) {
        auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "dspark_attach setdev");
        for (int t = 0; t <= INK_MAXT; ++t) {
            if (W.win_graphs[t]) {
                cudaGraphExecDestroy(W.win_graphs[t]);
                W.win_graphs[t] = nullptr;
            }
            if (W.win_graphs_nohead[t]) {
                cudaGraphExecDestroy(W.win_graphs_nohead[t]);
                W.win_graphs_nohead[t] = nullptr;
            }
        }
    }
}

void InklingEngine::dspark_inject(int n_rows, int pos0) {
    if (!ds_ || ds_states_.empty() || n_rows <= 0) return;
    std::vector<cudaStream_t> sts(NCARD);
    for (int c = 0; c < NCARD; ++c) sts[(size_t) c] = cards_[(size_t) c].st;
    ds_->inject(m_, ds_states_, sts, pos0, n_rows);
}

void InklingEngine::dspark_draft(int pos0, int anchor_tok, int block_size,
                                 std::vector<int>& out_drafts, float temp, uint64_t* rng_state,
                                 const DSparkStopCfg* stop_opt) {
    if (!ds_ || ds_states_.empty()) {
        out_drafts.clear();
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<cudaStream_t> sts(NCARD);
    for (int c = 0; c < NCARD; ++c) sts[(size_t) c] = cards_[(size_t) c].st;
    ds_->draft(m_, ds_states_, sts, pos0, anchor_tok, block_size, out_drafts, temp, rng_state,
               stop_opt, ds_trace_en_ ? &ds_trace_ : nullptr);
    last_dspark_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

void InklingEngine::dspark_draft_dist(int pos0, int anchor_tok, int block_size,
                                      const SamplingParams& sp, const PenaltyRow* pen_opt,
                                      std::vector<int>& out_drafts, std::vector<Dist>& out_q_dists,
                                      uint64_t* rng_state,
                                      const DSparkStopCfg* stop_opt) {
    if (!ds_ || ds_states_.empty()) {
        out_drafts.clear();
        out_q_dists.clear();
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<cudaStream_t> sts(NCARD);
    for (int c = 0; c < NCARD; ++c) sts[(size_t) c] = cards_[(size_t) c].st;
    ds_->draft_dist(m_, ds_states_, sts, pos0, anchor_tok, block_size, sp, pen_opt,
                    out_drafts, out_q_dists, rng_state, stop_opt, ds_trace_en_ ? &ds_trace_ : nullptr);
    last_dspark_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

PrefixCheckpoint InklingEngine::save_prefix_checkpoint(const std::vector<int>& committed_tokens) const {
    PrefixCheckpoint ckpt;
    if (uncommitted_ || pos_ <= 0 || (int) committed_tokens.size() != pos_) return ckpt;
    ckpt.tokens = committed_tokens;
    ckpt.pos = pos_;
    ckpt.dspark_synced = (ds_ != nullptr && !ds_states_.empty());

    const size_t total_conv_floats =
        (size_t) m_.hp().n_virt() * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
    ckpt.conv_state.resize(NCARD);
    if (ckpt.dspark_synced) ckpt.ds_f_rnn.resize(NCARD);

    for (int c = 0; c < NCARD; ++c) {
        const auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "save_ckpt setdev");
        ckpt.conv_state[(size_t) c].resize(total_conv_floats);
        eck(cudaMemcpyAsync(ckpt.conv_state[(size_t) c].data(), W.conv_state,
                            total_conv_floats * sizeof(float), cudaMemcpyDeviceToHost, W.st),
            "save_ckpt conv_state");
        if (ckpt.dspark_synced && ds_states_[(size_t) c].f_rnn_ring) {
            constexpr size_t kFrnnFloats = (size_t) 64 * N_EMB;
            ckpt.ds_f_rnn[(size_t) c].resize(kFrnnFloats);
            eck(cudaMemcpyAsync(ckpt.ds_f_rnn[(size_t) c].data(), ds_states_[(size_t) c].f_rnn_ring,
                                kFrnnFloats * sizeof(float), cudaMemcpyDeviceToHost, W.st),
                "save_ckpt ds_f_rnn");
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "save_ckpt sync setdev");
        eck(cudaStreamSynchronize(cards_[(size_t) c].st), "save_ckpt sync");
    }
    return ckpt;
}

bool InklingEngine::restore_prefix_checkpoint(const PrefixCheckpoint& ckpt) {
    if (uncommitted_ || ckpt.empty()) return false;
    const bool ds_active = (ds_ != nullptr && !ds_states_.empty());
    if (ckpt.dspark_synced != ds_active) return false;
    if (!is_prefix_rewind_swa_safe(ckpt.pos, max_written_pos_)) return false;
    if ((int) ckpt.conv_state.size() != NCARD) return false;
    const size_t total_conv_floats =
        (size_t) m_.hp().n_virt() * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
    for (int c = 0; c < NCARD; ++c) {
        if (ckpt.conv_state[(size_t) c].size() != total_conv_floats) return false;
        if (ds_active && ((int) ckpt.ds_f_rnn.size() != NCARD ||
                          ckpt.ds_f_rnn[(size_t) c].size() != (size_t) 64 * N_EMB)) {
            return false;
        }
    }

    for (int c = 0; c < NCARD; ++c) {
        auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "restore_ckpt setdev");
        eck(cudaMemcpyAsync(W.conv_state, ckpt.conv_state[(size_t) c].data(),
                            total_conv_floats * sizeof(float), cudaMemcpyHostToDevice, W.st),
            "restore_ckpt conv_state");
        if (ds_active && ds_states_[(size_t) c].f_rnn_ring) {
            eck(cudaMemcpyAsync(ds_states_[(size_t) c].f_rnn_ring, ckpt.ds_f_rnn[(size_t) c].data(),
                                (size_t) 64 * N_EMB * sizeof(float), cudaMemcpyHostToDevice, W.st),
                "restore_ckpt ds_f_rnn");
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "restore_ckpt sync setdev");
        eck(cudaStreamSynchronize(cards_[(size_t) c].st), "restore_ckpt sync");
    }

    pos_ = ckpt.pos;
    last_T_ = 0;
    uncommitted_ = false;
    last_skipped_head_ = false;
    return true;
}

void InklingEngine::maybe_clear_rings(unsigned need_tags) {
#if INK_NCARD > 1
    if (tag_ + need_tags >= (unsigned) RING_CLEAR_PERIOD) {
        for (int c = 0; c < NCARD; ++c) {
            eck(cudaSetDevice(cards_[(size_t) c].dev), "ring clear setdev");
            eck(cudaStreamSynchronize(cards_[(size_t) c].st), "ring clear sync");
            const auto& r = m_.card(c).ring;
            if (r.transport == RingTransport::BAR1_P2P) {
                eck(cudaMemset(r.in,     0, r3_in_words()   * sizeof(unsigned long long)), "clr r3_in");
                eck(cudaMemset(r.ag,     0, r3_ag_words()   * sizeof(unsigned long long)), "clr r3_ag");
                eck(cudaMemset(r.f32_in, 0, rf32_in_words() * sizeof(unsigned long long)), "clr rf32_in");
                eck(cudaMemset(r.f32_ag, 0, rf32_ag_words() * sizeof(unsigned long long)), "clr rf32_ag");
            } else {
                std::memset(r.in,     0, r3_in_words()   * sizeof(unsigned long long));
                std::memset(r.ag,     0, r3_ag_words()   * sizeof(unsigned long long));
                std::memset(r.f32_in, 0, rf32_in_words() * sizeof(unsigned long long));
                std::memset(r.f32_ag, 0, rf32_ag_words() * sizeof(unsigned long long));
            }
            if (ds_ && (int) ds_states_.size() > c && ds_states_[(size_t) c].ring_tag) {
                eck(cudaMemset(ds_states_[(size_t) c].ring_tag, 0, sizeof(unsigned)), "clr ds ring_tag");
            }
        }
        tag_ = 1;
    }
#else
    (void) need_tags;
#endif
}

void InklingEngine::check_ring_errors() const {
#if INK_NCARD > 1
    for (int c = 0; c < NCARD; ++c) {
        const auto& r = m_.card(c).ring;
        if (!r.err) continue;
        unsigned err = 0;
        eck(cudaSetDevice(cards_[(size_t) c].dev), "ring err setdev");
        eck(cudaMemcpy(&err, r.err, sizeof(unsigned), cudaMemcpyDeviceToHost), "ring err read");
        if (err != 0) {
            const std::string kind =
                ((err & 1u) ? "timeout " : "") + std::string((err & 2u) ? "FP16_RING_MAX_overflow " : "");
            throw std::runtime_error(
                "engine: ring error on card " + std::to_string(c) + " (" + kind +
                "; retry with --ring-f32 if FP16 overflow occurred)");
        }
    }
#endif
}

void InklingEngine::launch_card_window(int c, int T, bool save_snaps, bool capture_taps, bool skip_head) {
    auto& W = cards_[(size_t) c];
    const auto& cm = m_.card(c);
    const auto& hp = m_.hp();
    cudaStream_t st = W.st;

    const size_t row_bytes_f32 = (size_t) T * N_EMB * sizeof(float);
    const size_t block_stride  = (size_t) T * N_EMB;
    const int n_virt = hp.n_virt();
    const size_t total_conv_floats =
        (size_t) n_virt * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;

    // 1. Copy pre-normed host embeddings to device and compute dynamic global tau[T]
    eck(cudaMemcpyAsync(W.cur, W.host_emb, row_bytes_f32, cudaMemcpyHostToDevice, st), "win upload emb");
    compute_tau(0, W.ctl_dev, W.tau_buf, T, hp.log_scale_floor, hp.log_scale_alpha, st);

    auto maybe_dump = [&](const char* name, int visit, const float* dev_ptr, int dim) {
        if (!debug_dump || c != 0) return;
        eck(cudaStreamSynchronize(st), "debug sync");
        std::vector<float> tmp((size_t) T * (size_t) dim);
        eck(cudaMemcpy(tmp.data(), dev_ptr, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost), "debug read");
        debug_dump(name, visit, T, tmp);
    };

    auto maybe_capture_tap = [&](int visit) {
        if (!capture_taps || !ds_ || (int) ds_states_.size() <= c) return;
        const auto& tl = ds_->target_layers();
        for (int k = 0; k < DS_NTAP; ++k) {
            if (tl[(size_t) k] == visit) {
                eck(cudaMemcpyAsync(ds_states_[(size_t) c].taps[k], W.cur, row_bytes_f32,
                                    cudaMemcpyDeviceToDevice, st), "win capture tap");
            }
        }
    };

    // Optional eager per-phase timing helper (only active when opts_.phase_trace && c == 0)
    const bool do_trace = (opts_.phase_trace && c == 0);
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;
    if (do_trace) {
        eck(cudaEventCreate(&ev_a), "trace ev_a");
        eck(cudaEventCreate(&ev_b), "trace ev_b");
    }
    auto mark_a = [&]() { if (do_trace) cudaEventRecord(ev_a, st); };
    auto mark_b = [&](double& acc) {
        if (!do_trace) return;
        cudaEventRecord(ev_b, st);
        cudaEventSynchronize(ev_b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_a, ev_b);
        acc += (double) ms;
    };

    int n_blocks = 0;
    int prelude_n_blocks = 0;
    int prev_n_blocks = 0;

    auto run_layer = [&](int vslot, int ip, bool has_loop_msg) {
        const auto& L = cm.layers[(size_t) ip];
        const bool is_swa = L.is_swa;

        // Save layer input (inp_sa) for AttnRes block boundary / residual add
        eck(cudaMemcpyAsync(W.inp_sa, W.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "copy inp_sa");

        // Loop cross-pass message generation (passes 1 & 2)
        const LoopCtrlW* lctrl = nullptr;
        if (has_loop_msg) {
            mark_a();
            lctrl = &cm.loop_ctrls[(size_t) (ip - LOOP_START)];
            const float* prev_out = W.prev_bank + (size_t) prev_n_blocks * block_stride;
            attn_res_mix(W.prev_bank, prev_n_blocks, prev_out, lctrl->msg_query,
                         LOOP_CTRL_N, W.loop_msgs, T, st, hp.rms_eps, block_stride, block_stride);
            mark_b(pstats_.loop_ctrl_ms);
        }

        // AttnRes depth mixing -> qkv_inp[0..2]
        float* in_q = W.cur;
        float* in_k = W.cur;
        float* in_v = W.cur;
        if (L.attn_res_query != nullptr) {
            mark_a();
            if (is_swa) {
                attn_res_mix(W.block_bank, n_blocks, W.cur, L.attn_res_query,
                             1, W.qkv_inp[0], T, st, hp.rms_eps, block_stride, block_stride);
                in_q = in_k = in_v = W.qkv_inp[0];
            } else {
                // Output 3 queries into contiguous buffer (use ctrl_tmp? Wait: qkv_inp[0..2] are separate allocs,
                // so write into W.loop_msgs? No, loop_msgs may be live! Use W.moe_out which holds 8*T*N_EMB!)
                attn_res_mix(W.block_bank, n_blocks, W.cur, L.attn_res_query,
                             3, W.moe_out, T, st, hp.rms_eps, block_stride, block_stride);
                in_q = W.moe_out;
                in_k = W.moe_out + block_stride;
                in_v = W.moe_out + 2 * block_stride;
            }
            mark_b(pstats_.attn_res_ms);
        }

        // Looped-core rank-64 control on Q, K, V inputs (reverse order so SWA shared in_q isn't clobbered!)
        if (has_loop_msg) {
            mark_a();
            float* srcs[3] = {in_q, in_k, in_v};
            for (int j = 2; j >= 0; --j) {
                const float* msg_j = W.loop_msgs + (size_t) j * block_stride;
                loop_control(srcs[j], msg_j,
                             lctrl->ctrl_down[j], lctrl->ctrl_gain[j], lctrl->ctrl_forget[j],
                             W.qkv_inp[j], T, W.ctrl_tmp, W.ctrl_mid, W.ctrl_g, W.ctrl_f,
                             W.xq, W.xd, nullptr, st, hp.rms_eps);
            }
            in_q = W.qkv_inp[0];
            in_k = W.qkv_inp[1];
            in_v = W.qkv_inp[2];
            mark_b(pstats_.loop_ctrl_ms);
        }

        // Input RMSNorm + Attention Projections (Q, K, V, Rel, Sink, Gate + global dynamic conv taps)
        mark_a();
        if (is_swa && !has_loop_msg) {
            const bool need_f32 = (L.wq.type == T_F32 || L.wk.type == T_F32 || L.wv.type == T_F32 ||
                                   L.attn_rel.type == T_F32 || L.attn_sink_proj.type == T_F32 ||
                                   L.wqkv_gate.type == T_F32);
            const bool need_q81 = (L.wq.type == T_Q6_K || L.wk.type == T_Q6_K || L.wv.type == T_Q6_K ||
                                   L.attn_rel.type == T_Q6_K || L.attn_sink_proj.type == T_Q6_K ||
                                   L.wqkv_gate.type == T_Q6_K);
            rms_norm_quant(in_q, L.attn_norm, need_f32 ? W.ctrl_tmp : nullptr,
                           W.xq, W.xd, need_q81 ? W.xq81 : nullptr, T, N_EMB, hp.rms_eps, st);
            dense_matmul(L.wq,             W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.q_buf,    T, st);
            dense_matmul(L.wk,             W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.k_buf,    T, st);
            dense_matmul(L.wv,             W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.v_buf,    T, st);
            dense_matmul(L.attn_rel,       W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.rel_buf,  T, st);
            dense_matmul(L.attn_sink_proj, W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.sink_buf, T, st);
            dense_matmul(L.wqkv_gate,      W.ctrl_tmp, W.xq, W.xd, need_q81 ? W.xq81 : nullptr, W.gate_buf, T, st);
        } else {
            const float* q_nw = is_swa ? L.attn_norm : L.attn_q_inp_norm;
            const float* k_nw = is_swa ? L.attn_norm : L.attn_k_inp_norm;
            const float* v_nw = is_swa ? L.attn_norm : L.attn_v_inp_norm;

            // Q stream
            {
                const bool nf32 = (L.wq.type == T_F32 || L.attn_rel.type == T_F32 ||
                                   L.attn_sink_proj.type == T_F32 || L.wqkv_gate.type == T_F32);
                const bool nq81 = (L.wq.type == T_Q6_K || L.attn_rel.type == T_Q6_K ||
                                   L.attn_sink_proj.type == T_Q6_K || L.wqkv_gate.type == T_Q6_K);
                rms_norm_quant(in_q, q_nw, nf32 ? W.ctrl_tmp : nullptr,
                               W.xq, W.xd, nq81 ? W.xq81 : nullptr, T, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wq,             W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.q_buf,    T, st);
                dense_matmul(L.attn_rel,       W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.rel_buf,  T, st);
                dense_matmul(L.attn_sink_proj, W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.sink_buf, T, st);
                dense_matmul(L.wqkv_gate,      W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.gate_buf, T, st);
            }
            // K stream
            {
                const bool nf32 = (L.wk.type == T_F32 || (!is_swa && L.attn_k_conv_proj.type == T_F32));
                const bool nq81 = (L.wk.type == T_Q6_K || (!is_swa && L.attn_k_conv_proj.type == T_Q6_K));
                rms_norm_quant(in_k, k_nw, nf32 ? W.ctrl_tmp : nullptr,
                               W.xq, W.xd, nq81 ? W.xq81 : nullptr, T, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wk, W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.k_buf, T, st);
                if (!is_swa) {
                    dense_matmul(L.attn_k_conv_proj, W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.conv_dyn_k, T, st);
                }
            }
            // V stream
            {
                const bool nf32 = (L.wv.type == T_F32 || (!is_swa && L.attn_v_conv_proj.type == T_F32));
                const bool nq81 = (L.wv.type == T_Q6_K || (!is_swa && L.attn_v_conv_proj.type == T_Q6_K));
                rms_norm_quant(in_v, v_nw, nf32 ? W.ctrl_tmp : nullptr,
                               W.xq, W.xd, nq81 ? W.xq81 : nullptr, T, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wv, W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.v_buf, T, st);
                if (!is_swa) {
                    dense_matmul(L.attn_v_conv_proj, W.ctrl_tmp, W.xq, W.xd, nq81 ? W.xq81 : nullptr, W.conv_dyn_v, T, st);
                }
            }
        }
        mark_b(pstats_.attn_proj_ms);

        // Recurrent short-conv state & rollback snapshot offsets for virtual slot vslot
        const size_t slot_off = (size_t) vslot * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
        const size_t off_k  = slot_off;
        const size_t off_v  = slot_off + (size_t) KV_DIM_CARD * CardWork::CONV_HIST_LEN;
        const size_t off_ap = slot_off + (size_t) (2 * KV_DIM_CARD) * CardWork::CONV_HIST_LEN;
        const size_t off_fp = slot_off + (size_t) (2 * KV_DIM_CARD + N_EMB) * CardWork::CONV_HIST_LEN;

        mark_a();
        short_conv(W.k_buf, L.attn_k_conv, is_swa ? nullptr : W.conv_dyn_k,
                   W.conv_state + off_k, save_snaps ? (W.conv_snap + off_k) : nullptr,
                   W.k_buf, nullptr, T, KV_DIM_CARD, NKV_CARD, !is_swa, false, st, total_conv_floats);
        short_conv(W.v_buf, L.attn_v_conv, is_swa ? nullptr : W.conv_dyn_v,
                   W.conv_state + off_v, save_snaps ? (W.conv_snap + off_v) : nullptr,
                   W.v_buf, nullptr, T, KV_DIM_CARD, NKV_CARD, !is_swa, false, st, total_conv_floats);
        mark_b(pstats_.short_conv_ms);

        // L2 clipping (+ global tau scaling) & parameter-free V RMSNorm
        mark_a();
        const float* tau_opt = is_swa ? nullptr : W.tau_buf;
        clip_l2(W.q_buf,   L.attn_q_clip,   hp.qk_clip,  HD,    NQ_CARD,  T, st, tau_opt);
        clip_l2(W.k_buf,   nullptr,         hp.qk_clip,  HD,    NKV_CARD, T, st, nullptr);
        rms_norm_per_head(W.v_buf, nullptr, W.v_buf, T, NKV_CARD, HD, hp.rms_eps, st);
        clip_l2(W.rel_buf, L.attn_rel_clip, hp.rel_clip, D_REL, NQ_CARD,  T, st, tau_opt);

        // Relative-bias table + KV store + zero-sink relative-bias attention (with fused sigmoid gate!)
        build_rel_tab(W.rel_buf, L.attn_rel_bias, W.sink_buf, W.rel_tab, T, st, NQ_CARD);
        kv_store(W.k_buf, W.v_buf, W.kv8,
                 W.kv_k16[vslot], W.kv_v16[vslot],
                 W.kv_k8[vslot],  W.kv_v8[vslot],
                 W.kv_ks[vslot],  W.kv_vs[vslot],
                 W.kv_cap[vslot], is_swa, T, 0, W.ctl_dev, st);

        const int splits = (!is_swa && T <= 8) ? ATTN_GLOBAL_SPLITS : 0;
        inkling_attn(W.q_buf, W.rel_tab, W.kv8,
                     W.kv_k16[vslot], W.kv_v16[vslot],
                     W.kv_k8[vslot],  W.kv_v8[vslot],
                     W.kv_ks[vslot],  W.kv_vs[vslot],
                     W.att_out, W.kv_cap[vslot], is_swa, T, 0, W.ctl_dev, st,
                     W.gate_buf, splits > 1 ? W.att_part : nullptr, splits);
        mark_b(pstats_.attn_core_ms);

        // Output projection (col-sharded) + multi-card ring AllReduce
        mark_a();
        if (L.wo.type != T_F32) {
            quantize_split_q8(W.att_out, W.xq, W.xd, nullptr, T, Q_DIM_CARD, st);
        }
        dense_matmul(L.wo, W.att_out, W.xq, W.xd, nullptr, W.bo_buf, T, st);
        mark_b(pstats_.attn_proj_ms);

        mark_a();
        ring_allreduce(cm.ring, W.bo_buf, T, W.tag_dev, 2 * vslot, opts_.ring_f32, st);
        mark_b(pstats_.ring_sync_ms);

        // AttnRes block boundary + attn_post_conv (+ residual add when ip % 6 != 0)
        mark_a();
        if ((ip % ATTN_RES_BLK) == 0) {
            float* blk_dst = W.block_bank + (size_t) n_blocks * block_stride;
            rms_norm(W.inp_sa, nullptr, blk_dst, T, N_EMB, hp.rms_eps, st);
            ++n_blocks;
            short_conv(W.bo_buf, L.attn_post_conv, nullptr,
                       W.conv_state + off_ap, save_snaps ? (W.conv_snap + off_ap) : nullptr,
                       W.ffn_inp, nullptr, T, N_EMB, 1, false, false, st, total_conv_floats);
        } else {
            short_conv(W.bo_buf, L.attn_post_conv, nullptr,
                       W.conv_state + off_ap, save_snaps ? (W.conv_snap + off_ap) : nullptr,
                       W.ffn_inp, W.inp_sa, T, N_EMB, 1, false, true, st, total_conv_floats);
        }
        mark_b(pstats_.short_conv_ms);
        maybe_dump("ffn_inp", vslot, W.ffn_inp, N_EMB);

        // MoE AttnRes depth mix + optional looped-core FFN control
        mark_a();
        attn_res_mix(W.block_bank, n_blocks, W.ffn_inp, L.ffn_res_query,
                     1, W.cur, T, st, hp.rms_eps, block_stride, block_stride);
        mark_b(pstats_.attn_res_ms);

        if (has_loop_msg) {
            mark_a();
            const float* msg_ffn = W.loop_msgs + (size_t) 3 * block_stride;
            loop_control(W.cur, msg_ffn,
                         lctrl->ctrl_down[3], lctrl->ctrl_gain[3], lctrl->ctrl_forget[3],
                         W.cur, T, W.ctrl_tmp, W.ctrl_mid, W.ctrl_g, W.ctrl_f,
                         W.xq, W.xd, nullptr, st, hp.rms_eps);
            mark_b(pstats_.loop_ctrl_ms);
        }

        // FFN RMSNorm -> F32 (for router) + Split-Q8 (+ exact int32 xsum if gate_up is Q4_K/Q4_1/Q4_0; zero BlockQ8_1!)
        mark_a();
        const bool need_xsum_gu = (L.gate_up_exps.type == T_Q4_K ||
                                   L.gate_up_exps.type == T_Q4_1 ||
                                   L.gate_up_exps.type == T_Q4_0);
        rms_norm_quant(W.cur, L.ffn_norm, W.ctrl_tmp, W.xq, W.xd,
                       nullptr, T, N_EMB, hp.rms_eps, st,
                       need_xsum_gu ? W.xsum : nullptr);

        unsigned* rc_layer = W.route_cnt ? (W.route_cnt + (size_t) ip * N_EXP) : nullptr;
        moe_route(L.router, L.exp_probs_b, W.ctrl_tmp, W.router_logits,
                  W.top_ids, W.top_w, T, hp.expert_weights_scale, st, rc_layer);
        if (L.gate_up_exps.ep != nullptr) {
            moe_ecache_update(cm.ecache, ip, W.top_ids, T,
                              L.gate_up_exps.exp_stride, L.down_exps.exp_stride, st);
        }
        mark_b(pstats_.moe_route_ms);

        // Routed MoE gate_up -> fused SiTU + Split-Q8/sum -> routed down + weighted top-8 sum
        mark_a();
        if (T > 1) {
            moe_group_pairs(W.top_ids, T, W.moe_exp_cnt, W.moe_exp_pairs, st,
                            W.moe_active_exp, W.moe_n_active);
        }
        moe_gate_up(L.gate_up_exps, W.top_ids, W.xq, W.xd,
                    nullptr, W.moe_gu, T, st,
                    T > 1 ? W.moe_exp_cnt : nullptr, T > 1 ? W.moe_exp_pairs : nullptr,
                    T > 1 ? W.moe_active_exp : nullptr, T > 1 ? W.moe_n_active : nullptr,
                    need_xsum_gu ? W.xsum : nullptr);
        mark_b(pstats_.moe_gu_ms);

        mark_a();
        moe_situ_quant(W.moe_gu, L.ffs, T, hp.situ_beta, hp.situ_linear_beta,
                       W.moe_hq, W.moe_hd, W.moe_hsum, st);
        moe_down_accum(L.down_exps, W.top_ids, W.top_w, W.moe_hq, W.moe_hd, W.moe_hsum,
                       W.moe_out, W.bo_buf, T, st,
                       T > 1 ? W.moe_exp_cnt : nullptr, T > 1 ? W.moe_exp_pairs : nullptr,
                       T > 1 ? W.moe_active_exp : nullptr, T > 1 ? W.moe_n_active : nullptr);
        mark_b(pstats_.moe_dn_ms);

        // Ring AllReduce + ffn_post_conv + residual add
        mark_a();
        ring_allreduce(cm.ring, W.bo_buf, T, W.tag_dev, 2 * vslot + 1, opts_.ring_f32, st);
        mark_b(pstats_.ring_sync_ms);

        mark_a();
        short_conv(W.bo_buf, L.ffn_post_conv, nullptr,
                   W.conv_state + off_fp, save_snaps ? (W.conv_snap + off_fp) : nullptr,
                   W.cur, W.ffn_inp, T, N_EMB, 1, false, true, st, total_conv_floats);
        mark_b(pstats_.short_conv_ms);
        maybe_dump("l_out", vslot, W.cur, N_EMB);
    };

    // ---- Execute all 48 virtual layers (exact inkling2-loop.cpp visit schedule) ----
    int visit = 0;

    // 1. Prelude: phys layers 0..5 (visits 0..5)
    for (int ip = 0; ip < LOOP_START; ++ip) {
        maybe_capture_tap(visit);
        run_layer(visit, ip, false);
        ++visit;
    }

    // Save prelude state for all 3 loop passes
    eck(cudaMemcpyAsync(W.prelude, W.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "save prelude");
    prelude_n_blocks = n_blocks;  // 1

    // 2. Looped core: hp.loop_passes (default 3, runtime 1..6) over phys layers 6..17
    for (int pass = 0; pass < hp.loop_passes; ++pass) {
        if (pass > 0) {
            const int bank_start = prelude_n_blocks + 1;
            prev_n_blocks = n_blocks - bank_start;  // 1
            if (prev_n_blocks > 0) {
                eck(cudaMemcpyAsync(W.prev_bank,
                                    W.block_bank + (size_t) bank_start * block_stride,
                                    (size_t) prev_n_blocks * row_bytes_f32,
                                    cudaMemcpyDeviceToDevice, st), "save prev_bank");
            }
            eck(cudaMemcpyAsync(W.prev_bank + (size_t) prev_n_blocks * block_stride,
                                W.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "save prev_out");
            eck(cudaMemcpyAsync(W.cur, W.prelude, row_bytes_f32,
                                cudaMemcpyDeviceToDevice, st), "restore prelude");
            n_blocks = prelude_n_blocks;
        }
        for (int ip = LOOP_START; ip < LOOP_END; ++ip) {
            maybe_capture_tap(visit);
            run_layer(visit, ip, pass > 0);
            ++visit;
        }
    }

    // 3. Epilogue: phys layers 18..23 (visits 42..47)
    for (int ip = LOOP_END; ip < N_PHYS; ++ip) {
        maybe_capture_tap(visit);
        run_layer(visit, ip, false);
        ++visit;
    }

    // 4. Final output AttnRes mix + output_norm + DSpark visit-48 tap + sharded LM head + softcap + argmax
    mark_a();
    attn_res_mix(W.block_bank, n_blocks, W.cur, cm.output_res_query,
                 1, W.ffn_inp, T, st, hp.rms_eps, block_stride, block_stride);
    const bool use_6p2 = (cm.lm_head_6p2.hi != nullptr);
    const bool need_q81_head = (!use_6p2 && cm.lm_head.type == T_Q6_K);
    // Always preserve exact F32 post-output_norm hidden vector in W.cur for DSpark tap 48,
    // F32 lm_head, debug dumps, and selective FP64 coin-flip logit tie-breaking (< 1 us SMEM write).
    const bool need_norm_y = true;
    rms_norm_quant(W.ffn_inp, cm.output_norm, need_norm_y ? W.cur : nullptr,
                   use_6p2 ? W.head_xq : W.xq,
                   use_6p2 ? W.head_xd : W.xd,
                   need_q81_head ? W.xq81 : nullptr, T, N_EMB, hp.rms_eps, st);

    if (capture_taps && ds_ && (int) ds_states_.size() > c) {
        const auto& tl = ds_->target_layers();
        for (int k = 0; k < DS_NTAP; ++k) {
            if (tl[(size_t) k] == n_virt) {
                eck(cudaMemcpyAsync(ds_states_[(size_t) c].taps[k], W.cur, row_bytes_f32,
                                    cudaMemcpyDeviceToDevice, st), "capture tap n_virt");
            }
        }
    }
    maybe_dump("result_norm", n_virt, W.cur, N_EMB);

    if (use_6p2) {
        if (!skip_head) {
            vhead_verify_6p2(cm.lm_head_6p2, W.head_xq, W.head_xd,
                             T, cm.vocab0, N_VOCAB_UNPAD, hp.final_logit_softcap,
                             W.best_val, W.best_idx, W.vh_work, st);
            eck(cudaMemcpyAsync(W.host_best_val, W.best_val, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, st), "dl best_val");
            eck(cudaMemcpyAsync(W.host_best_idx, W.best_idx, (size_t) T * sizeof(int),   cudaMemcpyDeviceToHost, st), "dl best_idx");
        }
    } else {
        dense_matmul(cm.lm_head, W.cur, W.xq, W.xd, need_q81_head ? W.xq81 : nullptr, W.head_logits, T, st);
        softcap_and_argmax(W.head_logits, T, cm.n_vocab, cm.vocab0, N_VOCAB_UNPAD,
                           hp.final_logit_softcap, W.best_val, W.best_idx, st);

        eck(cudaMemcpyAsync(W.host_best_val, W.best_val, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, st), "dl best_val");
        eck(cudaMemcpyAsync(W.host_best_idx, W.best_idx, (size_t) T * sizeof(int),   cudaMemcpyDeviceToHost, st), "dl best_idx");
    }
    mark_b(pstats_.lm_head_ms);

    if (do_trace) {
        ++pstats_.steps;
        cudaEventDestroy(ev_a);
        cudaEventDestroy(ev_b);
    }
}

std::vector<int> InklingEngine::run_window_impl(const std::vector<int>& tokens,
                                                bool save_snaps, bool capture_taps, bool skip_head) {
    const int T = (int) tokens.size();
    if (T < 1 || T > INK_MAXT) {
        throw std::runtime_error("engine: window T=" + std::to_string(T) + " out of range 1..16");
    }
    if (pos_ + T > opts_.max_ctx) {
        throw std::runtime_error("engine: context length exceeded (" +
                                 std::to_string(pos_ + T) + " > " + std::to_string(opts_.max_ctx) + ")");
    }
    const auto t0 = std::chrono::steady_clock::now();

    // Prevent 16-bit k_ring3 tag wraparound (zero tiny ring buffers every RING_CLEAR_PERIOD tags)
    maybe_clear_rings(1u);

    // Host-RAM token embeddings + tok_norm (0 MiB VRAM)
    for (int t = 0; t < T; ++t) {
        m_.embed_token(tokens[(size_t) t], cards_[0].host_emb + (size_t) t * N_EMB);
    }
    for (int c = 1; c < NCARD; ++c) {
        std::memcpy(cards_[(size_t) c].host_emb, cards_[0].host_emb, (size_t) T * N_EMB * sizeof(float));
    }

    // Upload dynamic control words (pos0 and ring tag) BEFORE launching graph or eager stream
    const int ctl_h[2] = {pos_, 0};
    const unsigned cur_tag = tag_++;
    for (int c = 0; c < NCARD; ++c) {
        auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "win ctl setdev");
        eck(cudaMemcpyAsync(W.ctl_dev, ctl_h, 2 * sizeof(int), cudaMemcpyHostToDevice, W.st), "win ctl");
        eck(cudaMemcpyAsync(W.tag_dev, &cur_tag, sizeof(unsigned), cudaMemcpyHostToDevice, W.st), "win tag");
    }

    const bool eff_skip_head = skip_head && (m_.card(0).lm_head_6p2.hi != nullptr);
    const bool use_graph = opts_.cuda_graphs && !opts_.phase_trace && (debug_dump == nullptr);

    auto graph_slot = [&](int c) -> cudaGraphExec_t& {
        return eff_skip_head ? cards_[(size_t) c].win_graphs_nohead[T]
                             : cards_[(size_t) c].win_graphs[T];
    };

    if (use_graph && graph_slot(0) == nullptr) {
        // Capture per-card CUDA graphs (always with save_snaps=true & capture_taps=(ds_!=nullptr)
        // so both window() and verify() reuse the exact same captured graph!)
        for (int c = 0; c < NCARD; ++c) {
            auto& W = cards_[(size_t) c];
            eck(cudaSetDevice(W.dev), "cap setdev");
            eck(cudaStreamBeginCapture(W.st, cudaStreamCaptureModeRelaxed), "begin capture");
            launch_card_window(c, T, true, ds_ != nullptr, eff_skip_head);
            cudaGraph_t gr = nullptr;
            eck(cudaStreamEndCapture(W.st, &gr), "end capture");
            eck(cudaGraphInstantiate(&graph_slot(c), gr, nullptr, nullptr, 0), "instantiate graph");
            cudaGraphDestroy(gr);
        }
    }

    if (use_graph) {
        // Launch all cards back-to-back with minimal host skew so BAR1 P2P rings lockstep cleanly
        for (int c = 0; c < NCARD; ++c) {
            eck(cudaSetDevice(cards_[(size_t) c].dev), "graph launch setdev");
            eck(cudaGraphLaunch(graph_slot(c), cards_[(size_t) c].st), "graph launch");
        }
    } else if constexpr (NCARD == 1) {
        eck(cudaSetDevice(cards_[0].dev), "eager setdev");
        launch_card_window(0, T, save_snaps, capture_taps, eff_skip_head);
    } else {
        std::vector<std::exception_ptr> errs(NCARD, nullptr);
        std::vector<std::thread> ths;
        ths.reserve(NCARD);
        for (int c = 0; c < NCARD; ++c) {
            ths.emplace_back([&, c]() {
                try {
                    eck(cudaSetDevice(cards_[(size_t) c].dev), "eager setdev");
                    launch_card_window(c, T, save_snaps, capture_taps, eff_skip_head);
                } catch (...) {
                    errs[(size_t) c] = std::current_exception();
                }
            });
        }
        for (auto& th : ths) th.join();
        for (auto& e : errs) if (e) std::rethrow_exception(e);
    }

    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "win sync setdev");
        eck(cudaStreamSynchronize(cards_[(size_t) c].st), "win sync");
    }
    check_ring_errors();

    last_T_ = T;
    last_skipped_head_ = eff_skip_head;
    max_written_pos_ = std::max(max_written_pos_, pos_ + T);

    std::vector<int> greedy;
    if (!eff_skip_head) {
        // Merge per-card argmax over unpadded vocab; when NCARD > 1 and top-2 card winners are within
        // coinflip_margin_, break the tie in exact FP64 against unquantized F32 output_norm W.cur.
        greedy.assign((size_t) T, 0);
        for (int t = 0; t < T; ++t) {
            std::vector<Cand> card_best;
            card_best.reserve((size_t) NCARD);
            for (int c = 0; c < NCARD; ++c) {
                const float v = cards_[(size_t) c].host_best_val[t];
                const int idx = cards_[(size_t) c].host_best_idx[t];
                if (idx >= 0 && std::isfinite(v)) card_best.push_back({v, idx});
            }
            std::sort(card_best.begin(), card_best.end(), [](const Cand& a, const Cand& b) {
                return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
            });
            if (coinflip_f64_enabled_ && card_best.size() >= 2 &&
                (card_best[0].val - card_best[1].val) < coinflip_margin_) {
                refine_coinflip_row_f64(t, card_best, nullptr);
            }
            greedy[(size_t) t] = card_best.empty() ? 0 : card_best[0].id;
        }
    }

    last_window_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return greedy;
}

std::vector<int> InklingEngine::window(const std::vector<int>& tokens) {
    if (uncommitted_) {
        throw std::runtime_error("engine::window: uncommitted verify() pending; call commit() first");
    }
    auto g = run_window_impl(tokens, false, ds_ != nullptr);
    pos_ += (int) tokens.size();
    return g;
}

std::vector<int> InklingEngine::verify(const std::vector<int>& tokens, bool skip_head) {
    if (uncommitted_) {
        throw std::runtime_error("engine::verify: previous verify() not committed");
    }
    auto g = run_window_impl(tokens, true, ds_ != nullptr, skip_head);
    uncommitted_ = true;
    return g;
}

void InklingEngine::commit(int keep) {
    if (!uncommitted_) {
        throw std::runtime_error("engine::commit: no uncommitted verify() active");
    }
    if (keep < 1 || keep > last_T_) {
        throw std::runtime_error("engine::commit: keep=" + std::to_string(keep) +
                                 " out of range 1.." + std::to_string(last_T_));
    }
    // If keep < last_T_, restore short-conv state from row (keep - 1)'s snapshot!
    // (KV slots at pos_ + keep .. pos_ + last_T_ - 1 are automatically overwritten on next step.)
    if (keep < last_T_) {
        const size_t total_conv_floats =
            (size_t) m_.hp().n_virt() * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
        const size_t bytes = total_conv_floats * sizeof(float);
        for (int c = 0; c < NCARD; ++c) {
            auto& W = cards_[(size_t) c];
            eck(cudaSetDevice(W.dev), "commit setdev");
            eck(cudaMemcpyAsync(W.conv_state,
                                W.conv_snap + (size_t) (keep - 1) * total_conv_floats,
                                bytes, cudaMemcpyDeviceToDevice, W.st), "commit restore conv");
        }
        for (int c = 0; c < NCARD; ++c) {
            eck(cudaSetDevice(cards_[(size_t) c].dev), "commit sync setdev");
            eck(cudaStreamSynchronize(cards_[(size_t) c].st), "commit sync");
        }
    }
    pos_ += keep;
    uncommitted_ = false;
}

void InklingEngine::warm_graphs() {
    if (!opts_.cuda_graphs || opts_.phase_trace || debug_dump != nullptr) return;
    std::vector<int> sizes = {1};
    if (ds_ != nullptr) {
        for (int t = 2; t <= DS_BLK_MAX; ++t) {
            sizes.push_back(t);
        }
    }
    for (int T : sizes) {
        if (T > INK_MAXT || cards_[0].win_graphs[T] != nullptr) continue;
        std::vector<int> dummy((size_t) T, 0);
        // Capture & execute dummy warmup, then reset state cleanly back to pos=0
        verify(dummy);
        commit(1);
    }
    if (ds_ != nullptr && !ds_states_.empty()) {
        std::vector<cudaStream_t> sts(NCARD);
        for (int c = 0; c < NCARD; ++c) sts[(size_t) c] = cards_[(size_t) c].st;
        ds_->warm_graphs(m_, ds_states_, sts);
    }
    coinflip_f64_enabled_ = env_flag("INK_COINFLIP_F64", true);
    if (const char* mv = std::getenv("INK_COINFLIP_MARGIN"); mv && *mv) {
        const float m = std::strtof(mv, nullptr);
        if (m > 0.0f && m < 10.0f) coinflip_margin_ = m;
    }

    reset();
}

std::vector<float> InklingEngine::last_logits(int T) const {
    if (T < 1 || T > last_T_) {
        throw std::runtime_error("engine::last_logits: invalid T");
    }
    // When 6+2 LM head is active, reconstruct exact full softcapped logits from saved head_xq/head_xd.
    for (int c = 0; c < NCARD; ++c) {
        const auto& cm = m_.card(c);
        const auto& W = cards_[(size_t) c];
        if (cm.lm_head_6p2.hi != nullptr) {
            eck(cudaSetDevice(W.dev), "logits 6p2 setdev");
            vhead_all_logits_6p2(cm.lm_head_6p2, W.head_xq, W.head_xd, W.head_logits, T, cm.n_vocab, W.st);
            if (m_.hp().final_logit_softcap > 0.0f) {
                logit_softcap(W.head_logits, T, cm.n_vocab, m_.hp().final_logit_softcap, W.st);
            }
        }
    }
    std::vector<float> out((size_t) T * N_VOCAB_UNPAD, 0.0f);
    for (int c = 0; c < NCARD; ++c) {
        const auto& cm = m_.card(c);
        const auto& W = cards_[(size_t) c];
        if (cm.vocab0 >= N_VOCAB_UNPAD) continue;
        const int n_valid = std::min(cm.n_vocab, N_VOCAB_UNPAD - cm.vocab0);
        std::vector<float> slice((size_t) T * (size_t) cm.n_vocab);
        eck(cudaSetDevice(W.dev), "logits setdev");
        if (cm.lm_head_6p2.hi != nullptr) {
            eck(cudaStreamSynchronize(W.st), "logits 6p2 sync");
        }
        eck(cudaMemcpy(slice.data(), W.head_logits, slice.size() * sizeof(float), cudaMemcpyDeviceToHost), "logits dl");
        for (int t = 0; t < T; ++t) {
            std::memcpy(out.data() + (size_t) t * N_VOCAB_UNPAD + cm.vocab0,
                        slice.data() + (size_t) t * (size_t) cm.n_vocab,
                        (size_t) n_valid * sizeof(float));
        }
    }
    return out;
}

std::vector<std::vector<Cand>> InklingEngine::top_tokens(
    int n_rows, const std::vector<PenaltyRow>& pens, int row0) const {
    if (n_rows <= 0 || row0 < 0 || row0 + n_rows > last_T_) {
        throw std::runtime_error("engine::top_tokens: row range out of bounds");
    }
    const bool any_pen = !pens.empty();
    if (any_pen && (int) pens.size() != n_rows) {
        throw std::runtime_error("engine::top_tokens: pens.size() != n_rows");
    }

    // Launch GPU Top-128 (+ sparse in-place penalties) across all cards in parallel
    for (int c = 0; c < NCARD; ++c) {
        const auto& cm = m_.card(c);
        const auto& W = cards_[(size_t) c];
        eck(cudaSetDevice(W.dev), "top_tokens setdev");

        bool card_has_pen = false;
        if (any_pen) {
            for (int r = 0; r < n_rows; ++r) {
                const auto& pr = pens[(size_t) r];
                const int np = std::min((int) pr.tokens.size(), INK_PEN_MAX_UNIQUE);
                W.host_pen_n[r] = np;
                W.host_pen_par[r * 3 + 0] = pr.repeat;
                W.host_pen_par[r * 3 + 1] = pr.freq;
                W.host_pen_par[r * 3 + 2] = pr.present;
                if (np > 0) {
                    card_has_pen = true;
                    std::memcpy(W.host_pen_tok + (size_t) r * INK_PEN_MAX_UNIQUE,
                                pr.tokens.data(), (size_t) np * sizeof(int));
                    std::memcpy(W.host_pen_cnt + (size_t) r * INK_PEN_MAX_UNIQUE,
                                pr.counts.data(), (size_t) np * sizeof(int));
                    eck(cudaMemcpyAsync(W.pen_tok + (size_t) r * INK_PEN_MAX_UNIQUE,
                                        W.host_pen_tok + (size_t) r * INK_PEN_MAX_UNIQUE,
                                        (size_t) np * sizeof(int), cudaMemcpyHostToDevice, W.st), "pen_tok h2d");
                    eck(cudaMemcpyAsync(W.pen_cnt + (size_t) r * INK_PEN_MAX_UNIQUE,
                                        W.host_pen_cnt + (size_t) r * INK_PEN_MAX_UNIQUE,
                                        (size_t) np * sizeof(int), cudaMemcpyHostToDevice, W.st), "pen_cnt h2d");
                }
            }
            if (card_has_pen) {
                eck(cudaMemcpyAsync(W.pen_n, W.host_pen_n, (size_t) n_rows * sizeof(int),
                                    cudaMemcpyHostToDevice, W.st), "pen_n h2d");
                eck(cudaMemcpyAsync(W.pen_par, W.host_pen_par, (size_t) n_rows * 3 * sizeof(float),
                                    cudaMemcpyHostToDevice, W.st), "pen_par h2d");
            }
        }

        if (cm.lm_head_6p2.hi != nullptr) {
            const int8_t* xq_off = W.head_xq + (size_t) row0 * N_EMB;
            const float* xd_off  = W.head_xd + (size_t) row0 * (N_EMB / 32);
            vhead_top_tokens_6p2(
                cm.lm_head_6p2, xq_off, xd_off, n_rows, cm.vocab0, N_VOCAB_UNPAD,
                m_.hp().final_logit_softcap,
                card_has_pen ? W.pen_tok : nullptr,
                card_has_pen ? W.pen_cnt : nullptr,
                card_has_pen ? W.pen_n   : nullptr,
                INK_PEN_MAX_UNIQUE,
                card_has_pen ? W.pen_par : nullptr,
                W.topk_val, W.topk_idx, W.vh_work, W.st);
        } else {
            float* row_logits = W.head_logits + (size_t) row0 * (size_t) cm.n_vocab;
            topk_rows_penalized(
                row_logits, n_rows, cm.n_vocab, cm.vocab0, N_VOCAB_UNPAD,
                card_has_pen ? W.pen_tok : nullptr,
                card_has_pen ? W.pen_cnt : nullptr,
                card_has_pen ? W.pen_n   : nullptr,
                INK_PEN_MAX_UNIQUE,
                card_has_pen ? W.pen_par : nullptr,
                W.topk_val, W.topk_idx, W.st);
        }

        const size_t k_elems = (size_t) n_rows * INK_TOPK_N;
        eck(cudaMemcpyAsync(W.host_topk_val, W.topk_val, k_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, W.st), "topk_val d2h");
        eck(cudaMemcpyAsync(W.host_topk_idx, W.topk_idx, k_elems * sizeof(int),
                            cudaMemcpyDeviceToHost, W.st), "topk_idx d2h");
    }

    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "top_tokens sync setdev");
        eck(cudaStreamSynchronize(cards_[(size_t) c].st), "top_tokens sync");
    }

    // Merge NCARD sorted Top-128 lists into global Top-128 per row
    std::vector<std::vector<Cand>> out((size_t) n_rows);
    for (int r = 0; r < n_rows; ++r) {
        auto& dst = out[(size_t) r];
        dst.reserve((size_t) NCARD * INK_TOPK_N);
        for (int c = 0; c < NCARD; ++c) {
            const auto& W = cards_[(size_t) c];
            const float* vs = W.host_topk_val + (size_t) r * INK_TOPK_N;
            const int* is   = W.host_topk_idx + (size_t) r * INK_TOPK_N;
            for (int k = 0; k < INK_TOPK_N; ++k) {
                if (is[k] >= 0 && std::isfinite(vs[k])) {
                    dst.push_back({vs[k], is[k]});
                }
            }
        }
        std::sort(dst.begin(), dst.end(), [](const Cand& a, const Cand& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
        });
        if ((int) dst.size() > INK_TOPK_N) dst.resize(INK_TOPK_N);
        if (coinflip_f64_enabled_ && dst.size() >= 2 &&
            (dst[0].val - dst[1].val) < coinflip_margin_) {
            const PenaltyRow* pen_r = any_pen ? &pens[(size_t) r] : nullptr;
            refine_coinflip_row_f64(row0 + r, dst, pen_r);
        }
    }
    return out;
}

void InklingEngine::refine_coinflip_row_f64(int abs_row, std::vector<Cand>& cands,
                                            const PenaltyRow* pen_opt) const {
    if (cands.size() < 2 || abs_row < 0 || abs_row >= last_T_) return;
    constexpr int kMaxRefine = 16;
    const int n_ref = std::min<int>((int) cands.size(), kMaxRefine);

    // Download the single 9 KiB exact F32 output_norm vector for abs_row from Card 0
    std::vector<float> x_f32(N_EMB);
    eck(cudaSetDevice(cards_[0].dev), "coinflip setdev");
    eck(cudaMemcpy(x_f32.data(), cards_[0].cur + (size_t) abs_row * N_EMB,
                   N_EMB * sizeof(float), cudaMemcpyDeviceToHost), "coinflip d2h cur");

    const float cap = m_.hp().final_logit_softcap;
    std::vector<std::pair<double, int>> refined;
    refined.reserve((size_t) n_ref);
    for (int i = 0; i < n_ref; ++i) {
        const int tok = cands[(size_t) i].id;
        double lv = m_.lm_head_logit_f64(tok, x_f32.data(), cap);
        if (pen_opt != nullptr) {
            for (size_t p = 0; p < pen_opt->tokens.size(); ++p) {
                if (pen_opt->tokens[p] == tok && pen_opt->counts[p] > 0) {
                    const double cnt = (double) pen_opt->counts[p];
                    if (pen_opt->repeat != 1.0f) {
                        const double rep = (double) pen_opt->repeat;
                        lv = (lv > 0.0) ? (lv / rep) : (lv * rep);
                    }
                    lv -= (double) pen_opt->freq * cnt + (double) pen_opt->present;
                    break;
                }
            }
        }
        refined.push_back({lv, tok});
    }
    std::sort(refined.begin(), refined.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    for (int i = 0; i < n_ref; ++i) {
        cands[(size_t) i].val = (float) refined[(size_t) i].first;
        cands[(size_t) i].id  = refined[(size_t) i].second;
    }
}

int InklingEngine::sample_row(int row, const SamplingParams& sp,
                              const std::vector<int>& history, uint64_t& rng) const {
    if (row < 0 || row >= last_T_) {
        throw std::runtime_error("engine::sample_row: row out of range");
    }
    const bool neutral_pen = !has_penalties(sp);
    if (sp.temp <= 0.0f && neutral_pen && !last_skipped_head_) {
        std::vector<Cand> card_best;
        card_best.reserve((size_t) NCARD);
        for (int c = 0; c < NCARD; ++c) {
            const float v = cards_[(size_t) c].host_best_val[row];
            const int idx = cards_[(size_t) c].host_best_idx[row];
            if (idx >= 0 && std::isfinite(v)) card_best.push_back({v, idx});
        }
        std::sort(card_best.begin(), card_best.end(), [](const Cand& a, const Cand& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
        });
        if (coinflip_f64_enabled_ && card_best.size() >= 2 &&
            (card_best[0].val - card_best[1].val) < coinflip_margin_) {
            refine_coinflip_row_f64(row, card_best, nullptr);
        }
        return card_best.empty() ? 0 : card_best[0].id;
    }

    std::vector<PenaltyRow> pens;
    if (!neutral_pen) {
        pens.push_back(build_penalty_row(history, sp, N_VOCAB_UNPAD));
    }
    const auto top = top_tokens(1, pens, row);
    const Dist d = make_dist(top[0], sp);
    return draw_dist(d, rng);
}

std::vector<long> InklingEngine::free_vram_mib() const {
    std::vector<long> out(NCARD, 0);
    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "free_vram setdev");
        size_t f = 0, tot = 0;
        eck(cudaMemGetInfo(&f, &tot), "cudaMemGetInfo");
        out[(size_t) c] = (long) (f >> 20);
    }
    return out;
}

std::vector<long> InklingEngine::used_vram_mib() const {
    std::vector<long> out(NCARD, 0);
    for (int c = 0; c < NCARD; ++c) {
        eck(cudaSetDevice(cards_[(size_t) c].dev), "used_vram setdev");
        size_t f = 0, tot = 0;
        eck(cudaMemGetInfo(&f, &tot), "cudaMemGetInfo");
        out[(size_t) c] = (long) ((tot - f) >> 20);
    }
    return out;
}

std::vector<uint32_t> InklingEngine::route_counts() const {
    std::vector<uint32_t> out(N_PHYS * N_EXP, 0);
    if (!cards_[0].route_cnt) return out;
    eck(cudaSetDevice(cards_[0].dev), "route_counts setdev");
    eck(cudaMemcpy(out.data(), cards_[0].route_cnt, out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
        "route_counts dl");
    return out;
}

}  // namespace ink
