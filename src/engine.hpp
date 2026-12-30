// engine.hpp — Pure-Pascal sm_61 Inkling-2-Mini inference engine (48 virtual layers,
// CUDA Graphs, FP16 / KV8 paged KV cache, rollback-safe short-conv snapshots, DSpark speculation).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dspark.hpp"
#include "lm_head_6p2.cuh"
#include "model.hpp"
#include "sampler.hpp"

namespace ink {

struct EngineOpts {
    int max_ctx = 32768;
    bool kv8 = false;               // INT8 per-head KV cache (halves KV VRAM for 8GB/16GB GP104)
    bool ring_f32 = false;          // INK_RING_F32=1: exact FP32 AllReduce wire
    bool cuda_graphs = true;        // capture CUDA Graphs for T=1..8 decode/verify windows
    bool phase_trace = false;       // INK_PHASE_TRACE=1: per-phase CUDA event profiling
    bool route_count = false;       // record [24][128] expert selection histogram
    int prefill_chunk = 128;        // PF_C chunk size (64, 128, or 256)
};

struct PhaseStats {
    double attn_res_ms = 0.0;
    double loop_ctrl_ms = 0.0;
    double attn_proj_ms = 0.0;
    double short_conv_ms = 0.0;
    double attn_core_ms = 0.0;
    double moe_route_ms = 0.0;
    double moe_gu_ms = 0.0;
    double moe_dn_ms = 0.0;
    double ring_sync_ms = 0.0;
    double lm_head_ms = 0.0;
    int steps = 0;
};

// Per-card runtime workspace (allocated once in InklingEngine constructor)
struct CardWork {
    int dev = 0;
    int card_idx = 0;
    cudaStream_t st = nullptr;

    // Ping-pong activation & AttnRes block buffers (replaces llama.cpp's 10.4 GiB static graph!)
    // Max 8 saved AttnRes block outputs: [8, INK_MAXT, N_EMB] (~1.2 MiB)
    float* cur = nullptr;               // [INK_MAXT * N_EMB]
    float* prelude = nullptr;           // [INK_MAXT * N_EMB]
    float* inp_sa = nullptr;            // [INK_MAXT * N_EMB]
    float* ffn_inp = nullptr;           // [INK_MAXT * N_EMB]
    float* block_bank = nullptr;        // [12 * INK_MAXT * N_EMB] (normalized block states)
    float* prev_bank = nullptr;         // [4 * INK_MAXT * N_EMB] (previous loop pass blocks + out)
    float* loop_msgs = nullptr;         // [4 * INK_MAXT * N_EMB]
    float* qkv_inp[3] = {};             // [INK_MAXT * N_EMB] each (Q, K, V normed inputs)
    float* ctrl_tmp = nullptr;          // [INK_MAXT * 2 * N_EMB]
    float* ctrl_mid = nullptr;          // [INK_MAXT * LOOP_GATE_RANK]
    float* ctrl_g = nullptr;            // [INK_MAXT * N_EMB]
    float* ctrl_f = nullptr;            // [INK_MAXT * N_EMB]

    // Quantized activation twins (Split int8 + float scale + exact int32 block sum, reused for every GEMV/MoE)
    int8_t* xq = nullptr;               // [INK_MAXT * 2 * N_EMB]
    float* xd = nullptr;                // [INK_MAXT * (2 * N_EMB / 32)]
    int* xsum = nullptr;                // [INK_MAXT * (2 * N_EMB / 32)] (exact int32 block sums for Q4_K)
    BlockQ8_1* xq81 = nullptr;          // [INK_MAXT * (N_EMB / 32)] (for dense Q6_K kernels)

    // Attention scratch
    float* q_buf = nullptr;             // [INK_MAXT * Q_DIM_CARD]
    float* k_buf = nullptr;             // [INK_MAXT * KV_DIM_CARD]
    float* v_buf = nullptr;             // [INK_MAXT * KV_DIM_CARD]
    float* rel_buf = nullptr;           // [INK_MAXT * REL_DIM_CARD]
    float* sink_buf = nullptr;          // [INK_MAXT * NQ_CARD]
    float* rel_tab = nullptr;           // [INK_MAXT * NQ_CARD * (REL_EXTENT + 1)] (L2-resident!)
    float* gate_buf = nullptr;          // [INK_MAXT * Q_DIM_CARD]
    float* att_out = nullptr;           // [INK_MAXT * Q_DIM_CARD]
    float* att_part = nullptr;          // split-K attention partials
    float* conv_dyn_k = nullptr;        // [INK_MAXT * NKV_CARD * SCONV_K]
    float* conv_dyn_v = nullptr;        // [INK_MAXT * NKV_CARD * SCONV_K]
    float* tau_buf = nullptr;           // [INK_MAXT]

    // MoE scratch
    float* router_logits = nullptr;     // [INK_MAXT * N_EXP]
    int* top_ids = nullptr;             // [INK_MAXT * TOP_K]
    float* top_w = nullptr;             // [INK_MAXT * TOP_K]
    float* moe_gu = nullptr;            // [INK_MAXT * TOP_K * 2 * FF_CARD_MAX]
    int8_t* moe_hq = nullptr;           // [INK_MAXT * TOP_K * FF_CARD_MAX]
    float* moe_hd = nullptr;            // [INK_MAXT * TOP_K * (FF_CARD_MAX / 32)]
    int* moe_hsum = nullptr;            // [INK_MAXT * TOP_K * (FF_CARD_MAX / 32)] (for Q4_0/Q4_1!)
    float* moe_out = nullptr;           // [INK_MAXT * TOP_K * N_EMB]
    float* bo_buf = nullptr;            // [INK_MAXT * N_EMB]
    int* moe_exp_cnt = nullptr;         // [N_EXP] unique-expert counts (T > 1 grouping)
    int* moe_exp_pairs = nullptr;       // [N_EXP * 32] grouped pair indices (verify & prefill)
    int* moe_active_exp = nullptr;      // [N_EXP] compacted active expert IDs (T > 1)
    int* moe_n_active = nullptr;        // [1] active expert count (GPU-side, CUDA-Graph safe)

    // LM head & argmax/top-k/penalty scratch
    float* head_logits = nullptr;       // [INK_MAXT * n_vocab_card] (also aliased as vh_work.ub)
    int8_t* head_xq = nullptr;          // [INK_MAXT * N_EMB] saved output_norm Split-Q8 for 6+2 top_tokens/last_logits
    float* head_xd = nullptr;           // [INK_MAXT * (N_EMB / 32)]
    VHeadWork vh_work;                  // lossless 6+2 interval split-plane scratch (allocated only when 6+2 active)
    float* best_val = nullptr;          // [INK_MAXT]
    int* best_idx = nullptr;            // [INK_MAXT]
    float* topk_val = nullptr;          // [INK_MAXT * INK_TOPK_N]
    int* topk_idx = nullptr;            // [INK_MAXT * INK_TOPK_N]
    int* pen_tok = nullptr;             // [INK_MAXT * INK_PEN_MAX_UNIQUE]
    int* pen_cnt = nullptr;             // [INK_MAXT * INK_PEN_MAX_UNIQUE]
    int* pen_n = nullptr;               // [INK_MAXT]
    float* pen_par = nullptr;           // [INK_MAXT * 3] {repeat, freq, present}

    // KV Cache across all n_virt virtual slots (dynamically sized for hp_.loop_passes in 1..6;
    // default 3 passes = 48 virtual slots: 40 SWA-1024 circular + 8 global).
    // FP16 mode uses kv_k16/kv_v16; KV8 mode uses kv_k8/kv_v8 + kv_ks/kv_vs!
    bool kv8 = false;
    std::vector<int> kv_cap;
    std::vector<__half*> kv_k16;
    std::vector<__half*> kv_v16;
    std::vector<int8_t*> kv_k8;
    std::vector<int8_t*> kv_v8;
    std::vector<__half*> kv_ks;         // per-head fp16 scale [cap * NKV_CARD]
    std::vector<__half*> kv_vs;

    // Short-conv recurrent state across all n_virt virtual slots (3 history tokens per channel):
    // Channels per slot: K (KV_DIM_CARD) + V (KV_DIM_CARD) + attn_post (N_EMB) + ffn_post (N_EMB)
    static constexpr int CONV_HIST_LEN = SCONV_K - 1;  // 3
    static constexpr int CONV_CH_CARD = 2 * KV_DIM_CARD + 2 * N_EMB;
    float* conv_state = nullptr;        // [n_virt * CONV_CH_CARD * CONV_HIST_LEN]
    // Speculative rollback snapshots: stores state after each window token [INK_MAXT][n_virt * CONV_CH_CARD * 3]
    float* conv_snap = nullptr;

    // Control words updated before graph launch: [0]=pos0, [1]=ring_tag
    int* ctl_dev = nullptr;
    unsigned* tag_dev = nullptr;

    // Pinned host staging for token embeddings, output argmax, top-k & sparse penalties
    float* host_emb = nullptr;          // [INK_MAXT * N_EMB]
    float* host_best_val = nullptr;     // [INK_MAXT]
    int* host_best_idx = nullptr;       // [INK_MAXT]
    float* host_topk_val = nullptr;     // [INK_MAXT * INK_TOPK_N]
    int* host_topk_idx = nullptr;       // [INK_MAXT * INK_TOPK_N]
    int* host_pen_tok = nullptr;        // [INK_MAXT * INK_PEN_MAX_UNIQUE]
    int* host_pen_cnt = nullptr;        // [INK_MAXT * INK_PEN_MAX_UNIQUE]
    int* host_pen_n = nullptr;          // [INK_MAXT]
    float* host_pen_par = nullptr;      // [INK_MAXT * 3]

    // CUDA graphs for T = 1..INK_MAXT (full greedy head + no-head variant for single-pass 6+2 top_tokens)
    cudaGraphExec_t win_graphs[INK_MAXT + 1] = {};
    cudaGraphExec_t win_graphs_nohead[INK_MAXT + 1] = {};
    unsigned* route_cnt = nullptr;      // [N_PHYS * N_EXP]

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
};

// Host-side checkpoint for bit-exact multi-turn prefix reuse (KV stays in VRAM,
// tiny ShortConv recurrent state ~3.2 MiB/card + DSpark f_rnn_ring 576 KiB/card saved in host RAM).
struct PrefixCheckpoint {
    std::vector<int> tokens;                      // exact committed token sequence [0..pos-1]
    int pos = 0;                                  // engine pos_ at snapshot time
    bool dspark_synced = false;                   // whether DSpark KV + f_rnn_ring are synchronized
    std::vector<std::vector<float>> conv_state;   // [NCARD][N_VIRT * CONV_CH_CARD * 3]
    std::vector<std::vector<float>> ds_f_rnn;     // [NCARD][64 * N_EMB] (populated when dspark_synced)

    bool empty() const { return pos <= 0 || tokens.empty(); }
    void clear() {
        tokens.clear();
        pos = 0;
        dspark_synced = false;
        conv_state.clear();
        ds_f_rnn.clear();
    }
};

// Bounded N-slot LRU pool of KV-safe PrefixCheckpoints (default 4 slots in host RAM).
// Because GPU KV memory is shared across sequential turns, calling invalidate_after(write_pos)
// before writing new tokens at [write_pos..] guarantees that shared system/tool prefix checkpoints
// (pos <= write_pos) remain 100% live across interleaved clients while any diverged branch
// (pos > write_pos) is immediately invalidated with zero risk of cross-client KV corruption.
class PrefixLruPool {
public:
    struct Entry {
        std::string session_id;
        uint64_t tick = 0;
        PrefixCheckpoint ckpt;
    };

    explicit PrefixLruPool(size_t capacity = 4) : cap_(std::max<size_t>(1, capacity)) {}

    size_t size() const { return slots_.size(); }
    size_t capacity() const { return cap_; }
    void clear() { slots_.clear(); }

    void invalidate_after(int write_pos) {
        slots_.erase(
            std::remove_if(slots_.begin(), slots_.end(),
                           [write_pos](const Entry& e) { return e.ckpt.pos > write_pos; }),
            slots_.end());
    }

    const PrefixCheckpoint* find_best(const std::vector<int>& prompt,
                                      int max_written_pos,
                                      bool dspark_active,
                                      const std::string& session_id,
                                      int* out_match = nullptr,
                                      int min_match = 16) {
        int best_idx = -1;
        int best_m = 0;
        bool best_sess = false;
        uint64_t best_tick = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto& e = slots_[i];
            if (e.ckpt.empty() || e.ckpt.pos != (int) e.ckpt.tokens.size()) continue;
            if (e.ckpt.dspark_synced != dspark_active) continue;
            if (e.ckpt.pos <= 0 || e.ckpt.pos > max_written_pos) continue;
            if (max_written_pos > SWA_WINDOW && (max_written_pos - e.ckpt.pos) >= INK_MAXT) continue;
            if (prompt.size() <= e.ckpt.tokens.size()) continue;
            bool eq = true;
            for (size_t k = 0; k < e.ckpt.tokens.size(); ++k) {
                if (prompt[k] != e.ckpt.tokens[k]) { eq = false; break; }
            }
            if (!eq) continue;
            const int m = e.ckpt.pos;
            if (m < min_match) continue;
            const bool sess_match = !session_id.empty() && e.session_id == session_id;
            if (m > best_m ||
                (m == best_m && sess_match && !best_sess) ||
                (m == best_m && sess_match == best_sess && e.tick > best_tick)) {
                best_idx = (int) i;
                best_m = m;
                best_sess = sess_match;
                best_tick = e.tick;
            }
        }
        if (out_match) *out_match = best_m;
        if (best_idx < 0) return nullptr;
        slots_[(size_t) best_idx].tick = ++clock_;
        return &slots_[(size_t) best_idx].ckpt;
    }

    void put(const std::string& session_id, PrefixCheckpoint ckpt) {
        if (ckpt.empty()) return;
        for (auto& e : slots_) {
            if (e.ckpt.pos == ckpt.pos && e.ckpt.dspark_synced == ckpt.dspark_synced &&
                e.ckpt.tokens == ckpt.tokens) {
                e.session_id = session_id;
                e.tick = ++clock_;
                e.ckpt = std::move(ckpt);
                return;
            }
        }
        if (slots_.size() >= cap_) {
            size_t victim = 0;
            for (size_t i = 1; i < slots_.size(); ++i) {
                if (slots_[i].tick < slots_[victim].tick) victim = i;
            }
            slots_.erase(slots_.begin() + (ptrdiff_t) victim);
        }
        slots_.push_back(Entry{session_id, ++clock_, std::move(ckpt)});
    }

private:
    size_t cap_ = 4;
    uint64_t clock_ = 0;
    std::vector<Entry> slots_;
};

class InklingEngine {
public:
    InklingEngine(InklingModel& model, const EngineOpts& opts = EngineOpts{});
    ~InklingEngine();
    InklingEngine(const InklingEngine&) = delete;
    InklingEngine& operator=(const InklingEngine&) = delete;

    void reset();
    int pos() const { return pos_; }
    int max_written_pos() const { return max_written_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    const EngineOpts& opts() const { return opts_; }

    // Exact SWA circular-ring safety check for rewinding KV cache from max_written_pos back to ckpt_pos:
    // SWA slots [max(0, ckpt_pos - SWA_WINDOW) .. ckpt_pos - 1] remain untouched iff either no circular
    // wrap occurred (max_written_pos <= SWA_WINDOW) or post-checkpoint writes stayed within SWA pad (< INK_MAXT).
    static inline bool is_prefix_rewind_swa_safe(int ckpt_pos, int max_written_pos) {
        if (ckpt_pos <= 0 || ckpt_pos > max_written_pos) return false;
        if (max_written_pos <= SWA_WINDOW) return true;
        return (max_written_pos - ckpt_pos) < INK_MAXT;
    }

    // Returns ckpt.pos if ckpt is a strict, SWA-safe prefix of prompt (leaving >= 1 trailing token
    // to verify/sample) with matching DSpark state; otherwise returns 0.
    static inline int match_prefix_checkpoint(const PrefixCheckpoint& ckpt,
                                              const std::vector<int>& prompt,
                                              int max_written_pos,
                                              bool dspark_active) {
        if (ckpt.empty() || ckpt.pos != (int) ckpt.tokens.size()) return 0;
        if (ckpt.dspark_synced != dspark_active) return 0;
        if (!is_prefix_rewind_swa_safe(ckpt.pos, max_written_pos)) return 0;
        if (prompt.size() <= ckpt.tokens.size()) return 0;
        for (size_t i = 0; i < ckpt.tokens.size(); ++i) {
            if (prompt[i] != ckpt.tokens[i]) return 0;
        }
        return ckpt.pos;
    }

    PrefixCheckpoint save_prefix_checkpoint(const std::vector<int>& committed_tokens) const;
    bool restore_prefix_checkpoint(const PrefixCheckpoint& ckpt);

    // Prefill prompt tokens[0..N-1] via batched chunks (no logits required until final token).
    void prefill(const std::vector<int>& tokens);

    // Run T tokens (1 <= T <= INK_MAXT) and advance pos() by T. Returns greedy next token per row.
    std::vector<int> window(const std::vector<int>& tokens);

    // Speculative verify: runs T tokens without committing pos(); caller must call commit(keep) (1 <= keep <= T).
    // When skip_head=true and 6+2 LM head is active, skips greedy vhead_verify_6p2 (saving output_norm
    // head_xq/head_xd so subsequent top_tokens() runs lm_head only ONCE per round!).
    std::vector<int> verify(const std::vector<int>& tokens, bool skip_head = false);
    void commit(int keep);

    // Read full unpadded logits [T * N_VOCAB_UNPAD] from the last window()/verify() call.
    std::vector<float> last_logits(int T) const;

    // GPU Top-128 candidate extraction across rows [row0 .. row0 + n_rows - 1] with sparse GPU penalties.
    // Mutates head_logits[row0..row0+n_rows-1] in-place when penalties are non-empty; call once per verify().
    std::vector<std::vector<Cand>> top_tokens(int n_rows, const std::vector<PenaltyRow>& pens, int row0 = 0) const;

    // Sample next token from row `row` (0..T-1) of the last window/verify logits using GPU Top-128 + SamplingParams.
    int sample_row(int row, const SamplingParams& sp, const std::vector<int>& history, uint64_t& rng) const;

    // Attach optional DSpark speculative drafter
    void dspark_attach(const DSpark& ds);
    bool has_dspark() const { return ds_ != nullptr; }
    void dspark_inject(int n_rows, int pos0);
    void dspark_draft(int pos0, int anchor_tok, int block_size, std::vector<int>& out_drafts,
                      float temp = 0.0f, uint64_t* rng_state = nullptr,
                      const DSparkStopCfg* stop_opt = nullptr);
    void dspark_draft_dist(int pos0, int anchor_tok, int block_size,
                           const SamplingParams& sp, const PenaltyRow* pen_opt,
                           std::vector<int>& out_drafts, std::vector<Dist>& out_q_dists,
                           uint64_t* rng_state = nullptr,
                           const DSparkStopCfg* stop_opt = nullptr);

    // Warm CUDA graphs for window sizes (T = 1, plus T = 2..8 & DSpark graphs when attached)
    void warm_graphs();

    // Telemetry & diagnostics
    std::vector<long> free_vram_mib() const;
    std::vector<long> used_vram_mib() const;
    std::vector<uint32_t> route_counts() const;
    const PhaseStats& phase_stats() const { return pstats_; }
    const DSparkTrace& dspark_trace() const { return ds_trace_; }
    bool dspark_trace_enabled() const { return ds_trace_en_; }
    void reset_dspark_trace() { ds_trace_ = DSparkTrace{}; }
    double last_window_ms = 0.0;
    double last_prefill_ms = 0.0;
    double last_dspark_ms = 0.0;

    // Optional debug layer tap callback (card 0, called only when non-null, disables graphs)
    std::function<void(const std::string&, int, int, const std::vector<float>&)> debug_dump;

private:
    InklingModel& m_;
    EngineOpts opts_;
    int pos_ = 0;
    int max_written_pos_ = 0;
    unsigned tag_ = 1;
    int last_T_ = 0;
    bool uncommitted_ = false;
    bool last_skipped_head_ = false;
    std::vector<CardWork> cards_;
    const DSpark* ds_ = nullptr;
    std::vector<DSparkState> ds_states_;
    bool ds_trace_en_ = false;
    DSparkTrace ds_trace_;
    PhaseStats pstats_;

    std::vector<int> run_window_impl(const std::vector<int>& tokens, bool save_snaps,
                                     bool capture_taps, bool skip_head = false);
    void launch_card_window(int c, int T, bool save_snaps, bool capture_taps, bool skip_head = false);
    void launch_card_prefill_chunk(int c, int pos0, int C, const float* host_emb, bool capture_taps);
    void refine_coinflip_row_f64(int abs_row, std::vector<Cand>& cands,
                                 const PenaltyRow* pen_opt = nullptr) const;
    void maybe_clear_rings(unsigned need_tags = 1);
    void check_ring_errors() const;

    bool coinflip_f64_enabled_ = true;
    float coinflip_margin_ = 0.05f;
};

}  // namespace ink
