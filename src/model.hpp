// model.hpp — Pure-Pascal Inkling-2-Mini (inkling2_loop) model geometry, sharding, and weight structures.
// Exact architecture constants verified against thinkingmachines/Inkling-2-Mini config.json and GGUFs:
//   - N = 2304 (9 * 256 = 72 * 32)
//   - Physical layers = 24, Looped core [6, 18) x 3 passes -> 48 virtual layers
//   - Attention: 24 Q heads, 8 KV heads, HD = 128, d_rel = 16, rel_extent = 1024, SWA = 1024
//   - Global physical layers: 5, 11, 17, 23 -> 8 global + 40 SWA virtual layers
//   - MoE: 128 routed experts, top-8, 0 shared, FF = 1152 (36 * 32), SiTU (beta=4.0, lb=25.0)
//   - Vocab: 201,024 padded (200,058 unpadded), final logit softcap = 30.0
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "peer_ring.cuh"

namespace ink {

static_assert(NCARD == 1 || NCARD == 2 || NCARD == 4 || NCARD == 8,
              "INK_NCARD must be 1, 2, 4, or 8 (exact 24 Q / 8 KV head splits)");

constexpr int N_EMB          = 2304;
constexpr int N_PHYS         = 24;
constexpr int LOOP_START     = 6;
constexpr int LOOP_END       = 18;
constexpr int LOOP_PASSES    = 3;
constexpr int LOOP_PASSES_MIN = 1;
constexpr int LOOP_PASSES_MAX = 6;
constexpr int LOOP_CORE_LEN  = LOOP_END - LOOP_START;                 // 12
constexpr int N_VIRT         = N_PHYS + (LOOP_PASSES - 1) * LOOP_CORE_LEN; // 48 (default 3 passes)
constexpr int LOOP_GATE_RANK = 64;
constexpr int LOOP_CTRL_N    = 4;  // 0:Q, 1:K, 2:V, 3:FFN

inline constexpr int n_virt_for_passes(int loop_passes) {
    return N_PHYS + (loop_passes - 1) * LOOP_CORE_LEN;
}

constexpr int N_HEAD         = 24;
constexpr int N_HEAD_KV      = 8;
constexpr int HD             = 128;
constexpr int D_REL          = 16;
constexpr int REL_EXTENT     = 1024;
constexpr int SWA_WINDOW     = 1024;
constexpr int SCONV_K        = 4;
constexpr int ATTN_RES_BLK   = 6;

constexpr int N_EXP          = 128;
constexpr int TOP_K          = 8;
constexpr int FF_EXP         = 1152;
constexpr int N_VOCAB_PAD    = 201024;
constexpr int N_VOCAB_UNPAD  = 200058;

// Exact per-card head splits
constexpr int NQ_CARD        = N_HEAD / NCARD;       // 24, 12, 6, 3
constexpr int NKV_CARD       = N_HEAD_KV / NCARD;    // 8, 4, 2, 1
constexpr int Q_PER_KV       = N_HEAD / N_HEAD_KV;   // 3
constexpr int KV_DIM_CARD    = NKV_CARD * HD;        // 1024, 512, 256, 128
constexpr int Q_DIM_CARD     = NQ_CARD * HD;         // 3072, 1536, 768, 384
constexpr int REL_DIM_CARD   = NQ_CARD * D_REL;      // 384, 192, 96, 48

// Exact per-card FF slice in whole 32-element blocks (FF_EXP / 32 = 36 blocks).
// NCARD=1: 1152, NCARD=2: 576, NCARD=4: 288, NCARD=8: 160/160/160/160/128/128/128/128
constexpr int ff_lo(int n, int c) {
    return 32 * (c * ((FF_EXP / 32) / n) + (c < ((FF_EXP / 32) % n) ? c : ((FF_EXP / 32) % n)));
}
constexpr int ff_hi(int n, int c) { return ff_lo(n, c + 1); }
constexpr int FF_CARD_MAX = ((FF_EXP / 32) + NCARD - 1) / NCARD * 32;

// Per-card vocabulary slice (row-sharded over N_VOCAB_PAD)
constexpr int vocab_lo(int n, int c) {
    return (int) (((int64_t) c * N_VOCAB_PAD) / n);
}
constexpr int vocab_hi(int n, int c) {
    return (int) (((int64_t) (c + 1) * N_VOCAB_PAD) / n);
}

// Physical layer mapping for virtual visit [0 .. n_virt_for_passes(loop_passes)-1]
inline constexpr int phys_layer_of_visit(int visit, int loop_passes = LOOP_PASSES) {
    if (visit < LOOP_START) return visit;
    if (visit < LOOP_START + loop_passes * LOOP_CORE_LEN) {
        return LOOP_START + (visit - LOOP_START) % LOOP_CORE_LEN;
    }
    return LOOP_END + (visit - (LOOP_START + loop_passes * LOOP_CORE_LEN));
}

// Physical layer global vs SWA pattern (5, 11, 17, 23 are global full-attention)
inline constexpr bool is_swa_phys(int ip) {
    return (ip % 6) != 5;
}

// ExpertCache hotness score: looped-core physical layers [6..17] execute loop_passes (3x)
// per token vs 1x for prelude [0..5] and epilogue [18..23], so weight them by loop_passes.
inline uint64_t ecache_priority_score(int phys_layer, uint32_t route_cnt, int loop_passes = LOOP_PASSES) {
    const uint64_t mult = (phys_layer >= LOOP_START && phys_layer < LOOP_END)
        ? (uint64_t) (loop_passes > 1 ? loop_passes : 1)
        : 1ull;
    return route_cnt > 0u ? ((uint64_t) route_cnt * mult) : mult;
}

// Split Q8_0 layout on GPU: 100% 128-byte coalesced int8 values + fp16 scales
struct Q8S {
    int8_t* q = nullptr;      // [n_out * n_in]
    uint16_t* d = nullptr;    // [n_out * (n_in / 32)]
};

// Split Q4_0 / Q4_1 layout on GPU (32-element linear 4-bit blocks, exact coalesced loads)
struct Q4S {
    uint8_t* qs = nullptr;    // [n_out * (n_in / 2)] packed nibbles (low = 0..15, high = 16..31)
    uint16_t* d = nullptr;    // [n_out * (n_in / 32)] fp16 scale
    uint16_t* m = nullptr;    // [n_out * (n_in / 32)] fp16 min (nullptr for Q4_0, non-null for Q4_1)
};

// Lossless 6+2 interval split-plane LM head (exact 34 B / 32-elem block = 0 MiB extra weight VRAM)
struct VHead6p2 {
    const uint32_t* hi = nullptr;            // [n_out * row_hi_words] 6-bit upper planes
    const uint32_t* lo = nullptr;            // [n_out * row_lo_words] 2-bit residual plane
    const uint16_t* d = nullptr;             // [n_out * (n_in / 32)] FP16 block scales
    const void* row_meta = nullptr;          // [n_out] float2 {l2_res_bound, dw_l2_bound}
    const int32_t* perm_to_vocab = nullptr;  // [n_out] local row -> card-local vocab offset (nullptr=identity)
    const int32_t* vocab_to_local = nullptr; // [n_out] card-local vocab offset -> local row (nullptr=identity)
    int n_in = 0;
    int n_out = 0;
};

// Host-side spherical k-means cluster partition for one card's output.weight slice.
struct VHeadClusterSlice {
    int n_clusters = 0;
    std::vector<int32_t> perm_to_vocab;      // [n_out] local row -> card-local vocab offset
    std::vector<int32_t> vocab_to_local;     // [n_out] card-local vocab offset -> local row
    std::vector<int32_t> cluster_off;        // [n_clusters + 1] CSR offsets into [0, n_valid)
    std::vector<uint16_t> cent_f16;          // [n_clusters * n_in] FP16 L2-normalized centroids
};

// Fast 12-core Ivy Bridge 2-level spherical k-means builder over raw Q8_0 rows [0, n_valid) of [n_out, n_in].
void build_vhead_spherical_kmeans(const uint8_t* q8_base, size_t row_bytes,
                                  int n_out, int n_valid, int n_in,
                                  int target_k, uint32_t seed,
                                  VHeadClusterSlice& out);

// Device matrix descriptor (supports Q8S, Q6_K, Q4_K, Q4S-Q4_0, Q4S-Q4_1, F32)
struct DW {
    void* p = nullptr;        // raw ggml blocks (Q6_K, Q4_K, F32) OR expert base pointer
    uint32_t type = 0;        // GgmlType
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
    size_t exp_stride = 0;    // bytes per expert (for 3D routed MoE tensors)
    Q8S q8s;                  // populated when dense/expert packed as Split-Q8S
    Q4S q4s;                  // populated when expert down packed as Split-Q4_0 / Split-Q4_1
    bool split_packed = false;
    // Dynamic CLOCK ExpertCache pointer table (device array of [N_EXP] expert base ptrs; nullptr = all VRAM)
    const char* const* ep = nullptr;
};

// Dynamic CLOCK ExpertCache for GP104 8GB / GP102 11GB cards when total experts exceed free VRAM
struct ExpertCache {
    int n_slots = 0;
    size_t slot_bytes = 0;        // max(gu_exp_bytes + dn_exp_bytes) per card
    size_t dn_off = 0;            // offset of down expert within slot
    char* vram_pool = nullptr;    // [n_slots * slot_bytes] in GPU VRAM
    const char** ep_gu = nullptr; // [N_PHYS * N_EXP] device ptrs (VRAM slot or pinned host)
    const char** ep_dn = nullptr; // [N_PHYS * N_EXP] device ptrs
    const char* const* host_gu = nullptr; // [N_PHYS * N_EXP] pinned host copy (UVA)
    const char* const* host_dn = nullptr;
    int* slot_of = nullptr;       // [N_PHYS * N_EXP] slot index or -1
    int* owner = nullptr;         // [n_slots] (layer * N_EXP + exp) or -1
    unsigned char* ref = nullptr; // [n_slots] loop-aware CLOCK ref (3=loop-core 6..17, 1=prelude/epilogue)
    int* hand = nullptr;          // [1] CLOCK hand
    int* miss_idx = nullptr;      // [N_EXP] 2-stage parallel cold-DMA miss expert indices (optional)
    int* miss_slot = nullptr;     // [N_EXP] 2-stage parallel cold-DMA destination slots (optional)
    int* miss_cnt = nullptr;      // [1] number of cold misses planned by k_moe_ecache_plan (optional)
};

struct PinnedSlab {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    bool registered = false;
};

struct LoopCtrlW {
    const float* msg_query = nullptr;  // [4, N_EMB] F32
    DW ctrl_down[LOOP_CTRL_N];         // [LOOP_GATE_RANK, 2 * N_EMB]
    DW ctrl_gain[LOOP_CTRL_N];         // [N_EMB, LOOP_GATE_RANK]
    DW ctrl_forget[LOOP_CTRL_N];       // [N_EMB, LOOP_GATE_RANK]
};

struct LayerW {
    bool is_swa = true;
    // Norms (F32, replicated)
    const float* attn_norm = nullptr;       // SWA only: [N_EMB]
    const float* attn_q_inp_norm = nullptr; // global only: [N_EMB]
    const float* attn_k_inp_norm = nullptr; // global only: [N_EMB]
    const float* attn_v_inp_norm = nullptr; // global only: [N_EMB]
    const float* ffn_norm = nullptr;        // [N_EMB]

    // AttnRes queries (F32, replicated)
    const float* attn_res_query = nullptr;  // layer > 0: [1 or 3, N_EMB]
    const float* ffn_res_query = nullptr;   // [N_EMB]

    // Attention projections (head-sharded per card)
    DW wq;            // [Q_DIM_CARD, N_EMB]
    DW wk;            // [KV_DIM_CARD, N_EMB]
    DW wv;            // [KV_DIM_CARD, N_EMB]
    DW wo;            // [N_EMB, Q_DIM_CARD] (col-sharded -> AllReduce after)
    DW wqkv_gate;     // [Q_DIM_CARD, N_EMB]
    DW attn_rel;      // [REL_DIM_CARD, N_EMB]
    DW attn_sink_proj;// [NQ_CARD, N_EMB]

    // Clipping scales & relative bias (F32)
    const float* attn_q_clip = nullptr;     // [NQ_CARD * HD] (head-sharded)
    const float* attn_rel_clip = nullptr;   // [NQ_CARD * D_REL] (head-sharded)
    const float* attn_rel_bias = nullptr;   // [REL_EXTENT, D_REL] (replicated, 64 KiB)

    // Short convolutions (F32, kernel size 4)
    const float* attn_k_conv = nullptr;     // [KV_DIM_CARD, 4] (head-sharded)
    const float* attn_v_conv = nullptr;     // [KV_DIM_CARD, 4] (head-sharded)
    DW attn_k_conv_proj;                    // global only: [NKV_CARD * 4, N_EMB]
    DW attn_v_conv_proj;                    // global only: [NKV_CARD * 4, N_EMB]
    const float* attn_post_conv = nullptr;  // [N_EMB, 4] (replicated after AllReduce)
    const float* ffn_post_conv = nullptr;   // [N_EMB, 4] (replicated after AllReduce)

    // MoE router (F32, replicated)
    const float* router = nullptr;          // [N_EXP, N_EMB] F32
    const float* exp_probs_b = nullptr;     // [N_EXP] F32 (optional bias)

    // Routed experts (sharded along FF_EXP -> [ff0, ff1), ffs = ff1 - ff0)
    int ff0 = 0, ff1 = 0, ffs = 0;
    DW gate_up_exps;  // [2 * ffs, N_EMB] per expert (Q8S, Q6_K, or Q4_K)
    DW down_exps;     // [N_EMB, ffs] per expert (Q8S, Q4S-Q4_0, or Q4S-Q4_1)
};

struct CardModel {
    int dev = 0;
    int card_idx = 0;
    int sm_count = 0;
    size_t total_vram = 0;
    std::string gpu_name;

    // Early-allocated ring buffers (allocated BEFORE weights so 256 MiB BAR1 works!)
    RingBuf ring;

    // Shared output head & final norms
    const float* tok_norm = nullptr;          // [N_EMB] F32
    const float* output_norm = nullptr;       // [N_EMB] F32
    const float* output_res_query = nullptr;  // [N_EMB] F32
    int vocab0 = 0, vocab1 = 0, n_vocab = 0;
    DW lm_head;                               // [n_vocab, N_EMB] (Q8S fallback when INK_VHEAD_6P2=0, or Q6_K/F32)
    VHead6p2 lm_head_6p2;                     // [n_vocab, N_EMB] lossless 6+2 split-plane LM head (default on Q8_0)
    const uint16_t* out_cent_f16 = nullptr;   // [out_n_clusters * N_EMB] FP16 unit centroids (optional FASTHEAD)
    const int32_t* out_cluster_off = nullptr; // [out_n_clusters + 1] CSR offsets into lm_head_6p2
    int out_n_clusters = 0;

    std::vector<LayerW> layers;               // size N_PHYS (24)
    std::vector<LoopCtrlW> loop_ctrls;        // size LOOP_CORE_LEN (12, for phys layers 6..17)

    ExpertCache ecache;
    bool uses_ecache = false;

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
    std::vector<PinnedSlab> ecache_slabs;
};

struct InklingHparams {
    float rms_eps = 1e-6f;
    float qk_clip = 22.627416997969522f;
    float rel_clip = 8.0f;
    int log_scale_floor = 8192;
    float log_scale_alpha = 0.1f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    float final_logit_softcap = 30.0f;
    int eos_token_id = 200006;
    int loop_passes = LOOP_PASSES;
    int n_virt() const { return n_virt_for_passes(loop_passes); }
};

struct ModelOpts {
    std::vector<int> devs;              // empty -> 0..NCARD-1
    std::string p2p_mode = "auto";      // "auto", "bar1", "host"
    int gpu_reserve_mib = 1024;         // free VRAM reserved per GPU for KV/graphs/display
    int gpu1_reserve_mib = 1536;        // extra display headroom on GPU 1 when present
    double expert_ram_gib = -1.0;       // <0 = auto (100% VRAM if fits, else CLOCK ExpertCache)
    std::string route_profile_path;     // optional [24][128] uint32 hot-expert priority file
    int vhead_6p2 = -1;                 // -1=env INK_VHEAD_6P2 (default 1), 0=Q8S fallback, 1=force 6+2
    bool vhead_clusters = false;        // build/load spherical k-means clusters per card (DSpark FASTHEAD)
    int vhead_n_clusters = 1024;        // target spherical k-means clusters per card
    int loop_passes_override = 0;       // 0=GGUF default (or INK_LOOP_PASSES), 1..6=runtime varloop override
};

class InklingModel {
public:
    explicit InklingModel(const std::string& gguf_path, const ModelOpts& opts = ModelOpts{});
    ~InklingModel();
    InklingModel(const InklingModel&) = delete;
    InklingModel& operator=(const InklingModel&) = delete;

    // Host-RAM token embedding lookup + tok_norm (0 MiB VRAM, supports Q8_0 and Q6_K)
    void embed_token(int token_id, float* out_normed) const;

    // Exact FP64 dot product + softcap for one output.weight vocabulary row against F32 output_norm vector.
    // Used by selective coin-flip logit tie-breaking on borderline candidates (< 20 us, 0 VRAM).
    double lm_head_logit_f64(int token_id, const float* x_f32, float softcap) const;

    // Standalone exact FP64 row dot product helper (supports Q8_0, Q6_K, Q4_1, Q4_0, F32).
    static double eval_row_dot_f64(const uint8_t* row, uint32_t type, int n, const float* x_f32);

    const InklingHparams& hp() const { return hp_; }
    const Gguf& gguf() const { return g_; }
    const CardModel& card(int c) const { return cards_[(size_t) c]; }
    CardModel& card_mut(int c) { return cards_[(size_t) c]; }
    RingTransport transport() const { return transport_; }
    const std::string& driver_info() const { return driver_info_; }

private:
    Gguf g_;
    InklingHparams hp_;
    RingTransport transport_ = RingTransport::NONE;
    std::string driver_info_;
    std::vector<CardModel> cards_;
    const Tensor* tok_embd_t_ = nullptr;
    const Tensor* out_w_t_ = nullptr;
    std::vector<float> tok_norm_host_;  // [N_EMB] F32

    void setup_cards_and_rings(const ModelOpts& opts);
    void load_weights(const ModelOpts& opts);
};

}  // namespace ink
