// dspark.hpp — Pure-Pascal sm_61 TP=NCARD DSpark block-diffusion speculative drafter for Inkling-2-Mini.
// Matches dspark-Inkling-2-Mini-Z420-Q8_0.gguf (386 MiB, 0 BF16, 30 Q8_0 + 28 F32 tensors):
//   - 3 transformer layers: 24 Q heads, 8 KV heads, HD=128, FF=9216, RoPE theta=1e6
//   - SWA pattern: [SWA 1025, full, SWA 1025]
//   - Target layer taps: [5, 23, 41, 48] -> per-layer ctx_mix[4] + ctx_norm -> k_ctx/v_ctx
//   - RNN Markov head: markov_ctx_mix[4] + markov_ctx_norm -> f_rnn; mask_embd[7, 2304];
//     markov_w1[256, 200058] (host RAM), joint_proj[768, 5120] (GRU gate/cand/markov),
//     sharded markov_w2[256, n_vocab_card] + bias + 30.0 softcap!
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gguf.hpp"
#include "model.hpp"
#include "sampler.hpp"

namespace ink {

constexpr int DS_NL       = 3;
constexpr int DS_NTAP     = 4;
constexpr int DS_BLK_MAX  = 8;     // anchor + 7 mask slots
constexpr int DS_FF       = 9216;  // 288 * 32 -> exact split for NCARD = 1, 2, 4, 8
constexpr int DS_FF_CARD  = DS_FF / NCARD;
constexpr int DS_RANK     = 256;
constexpr int DS_JOINT_IN = 2 * N_EMB + 2 * DS_RANK;  // 5120
constexpr int DS_SWA      = 1025;
constexpr float DS_ROPE_THETA = 1000000.0f;

struct DSparkLayerW {
    bool is_swa = true;
    const float* ctx_mix = nullptr;         // [4] F32
    const float* ctx_norm = nullptr;        // [N_EMB] F32
    const float* attn_norm = nullptr;       // [N_EMB] F32
    const float* ffn_norm = nullptr;        // [N_EMB] F32
    const float* q_norm = nullptr;          // [HD] F32
    const float* k_norm = nullptr;          // [HD] F32
    const float* k_ctx_norm = nullptr;      // [HD] F32

    DW wq;       // [Q_DIM_CARD, N_EMB] Q8S
    DW wk;       // [KV_DIM_CARD, N_EMB] Q8S
    DW wv;       // [KV_DIM_CARD, N_EMB] Q8S
    DW wk_ctx;   // [KV_DIM_CARD, N_EMB] Q8S
    DW wv_ctx;   // [KV_DIM_CARD, N_EMB] Q8S
    DW wo;       // [N_EMB, Q_DIM_CARD] Q8S
    DW wgate;    // [DS_FF_CARD, N_EMB] Q8S
    DW wup;      // [DS_FF_CARD, N_EMB] Q8S
    DW wdown;    // [N_EMB, DS_FF_CARD] Q8S
};

struct DSparkCard {
    int dev = 0;
    int vocab0 = 0, vocab1 = 0, n_vocab = 0;  // slice over N_VOCAB_UNPAD (200058)
    std::vector<DSparkLayerW> layers;         // size DS_NL (3)

    const float* tok_norm = nullptr;          // [N_EMB] F32
    const float* out_norm = nullptr;          // [N_EMB] F32
    const float* mask_embd = nullptr;         // [7, N_EMB] F32
    const float* markov_ctx_mix = nullptr;    // [4] F32
    const float* markov_ctx_norm = nullptr;   // [N_EMB] F32

    DW joint_proj;                            // [3 * DS_RANK = 768, 5120] Q8S (replicated)
    const float* joint_bias = nullptr;        // [768] F32
    DW markov_w2;                             // [n_vocab, DS_RANK] Q8S (vocab-sharded!)
    const float* markov_w2_b = nullptr;       // [n_vocab] F32 (vocab-sharded!)

    std::vector<void*> dev_allocs;
};

struct DSparkState {
    int max_ctx = 0;
    // Per-card KV caches for the 3 DSpark layers:
    //   layer 0, 2 (SWA 1025): circular [DS_SWA + 16, NKV_CARD * HD] FP16
    //   layer 1 (full):        [max_ctx, NKV_CARD * HD] FP16
    __half* k_cache[DS_NL] = {};
    __half* v_cache[DS_NL] = {};
    int kv_cap[DS_NL] = {};

    // Per-position f_rnn cache: [max_ctx, N_EMB] F32 (only latest committed row needed, keep ring of 64)
    float* f_rnn_ring = nullptr;              // [64 * N_EMB] F32

    // Scratch buffers for inject (up to INK_MAXT rows) and draft (B = DS_BLK_MAX = 8 rows)
    float* taps[DS_NTAP] = {};                // [INK_MAXT * N_EMB] F32 captured from target engine
    float* mix_buf = nullptr;                 // [INK_MAXT * N_EMB] F32
    float* hidden = nullptr;                  // [DS_BLK_MAX * N_EMB] F32
    float* norm_buf = nullptr;                // [DS_BLK_MAX * N_EMB] F32
    float* q_buf = nullptr;                   // [DS_BLK_MAX * Q_DIM_CARD] F32
    float* k_buf = nullptr;                   // [DS_BLK_MAX * KV_DIM_CARD] F32
    float* v_buf = nullptr;                   // [DS_BLK_MAX * KV_DIM_CARD] F32
    float* att_out = nullptr;                 // [DS_BLK_MAX * Q_DIM_CARD] F32
    float* bo_buf = nullptr;                  // [DS_BLK_MAX * N_EMB] F32
    float* gate_buf = nullptr;                // [DS_BLK_MAX * DS_FF_CARD] F32
    float* up_buf = nullptr;                  // [DS_BLK_MAX * DS_FF_CARD] F32
    int8_t* xq = nullptr;                     // quantized scratch int8
    float* xd = nullptr;                      // quantized scratch scales

    // Base logits [DS_BLK_MAX * n_vocab_card] + Markov step scratch
    float* base_logits = nullptr;             // [DS_BLK_MAX * n_vocab_card] F32
    float* rnn_state = nullptr;               // [DS_RANK] F32
    float* joint_in = nullptr;                // [DS_JOINT_IN] F32
    float* joint_out = nullptr;               // [3 * DS_RANK] F32
    float* markov_vec = nullptr;              // [DS_RANK] F32
    float* w1_row_dev = nullptr;              // [DS_RANK] F32
    float* best_val = nullptr;                // [1] F32
    int* best_idx = nullptr;                  // [1] int32
    float* topk_vals = nullptr;               // [64] F32
    int* topk_ids = nullptr;                  // [64] int32
    int* pen_tok = nullptr;                   // [INK_PEN_MAX_UNIQUE] int32
    int* pen_cnt = nullptr;                   // [INK_PEN_MAX_UNIQUE] int32
    unsigned* ring_tag = nullptr;             // [1] u32

    std::vector<void*> dev_allocs;
};

class DSpark {
public:
    DSpark(const InklingModel& target, const std::string& gguf_path);
    ~DSpark();
    DSpark(const DSpark&) = delete;
    DSpark& operator=(const DSpark&) = delete;

    void init_state(std::vector<DSparkState>& states, int max_ctx) const;
    void free_state(std::vector<DSparkState>& states) const;
    void reset_state(std::vector<DSparkState>& states, const std::vector<cudaStream_t>& streams) const;

    // Inject n_rows target taps (already written into states[c].taps[0..3]) at positions pos0..pos0+n_rows-1.
    void inject(const InklingModel& target, std::vector<DSparkState>& states,
                const std::vector<cudaStream_t>& streams, int pos0, int n_rows) const;

    // Run B=block_size (up to 8) DSpark draft forward + 7-step RNN Markov chain starting from anchor_tok at pos0.
    // Populates out_drafts (length block_size - 1 = up to 7 draft tokens).
    void draft(const InklingModel& target, std::vector<DSparkState>& states,
               const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
               int block_size, std::vector<int>& out_drafts,
               float temp = 0.0f, uint64_t* rng_state = nullptr) const;

    // Distribution-returning variant for exact Leviathan/Chen stochastic speculative verification
    // with optional GPU sparse penalties matching target sampler.
    void draft_dist(const InklingModel& target, std::vector<DSparkState>& states,
                    const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
                    int block_size, const SamplingParams& sp, const PenaltyRow* pen_opt,
                    std::vector<int>& out_drafts, std::vector<Dist>& out_q_dists,
                    uint64_t* rng_state = nullptr) const;

    const std::vector<int>& target_layers() const { return target_layers_; }
    int block_size() const { return block_size_; }
    const DSparkCard& card(int c) const { return cards_[(size_t) c]; }

private:
    Gguf g_;
    int block_size_ = 8;
    float eps_ = 1e-6f;
    float softcap_ = 30.0f;
    std::vector<int> target_layers_;          // {5, 23, 41, 48}
    const Tensor* markov_w1_t_ = nullptr;     // [256, 200058] Q8_0 in host RAM (0 MiB VRAM)
    std::vector<DSparkCard> cards_;

    void lookup_w1_host(int token_id, float* out_256) const;
};

}  // namespace ink
