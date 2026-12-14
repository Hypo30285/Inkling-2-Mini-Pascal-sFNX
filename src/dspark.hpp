// dspark.hpp — Pure-Pascal sm_61 TP=NCARD DSpark block-diffusion speculative drafter for Inkling-2-Mini.
// Matches dspark-Inkling-2-Mini-Z420-Q8_0.gguf (386 MiB, 0 BF16, 30 Q8_0 + 28 F32 tensors):
//   - 3 transformer layers: 24 Q heads, 8 KV heads, HD=128, FF=9216, RoPE theta=1e6
//   - SWA pattern: [SWA 1025, full, SWA 1025]
//   - Target layer taps: [5, 23, 41, 48] -> per-layer ctx_mix[4] + ctx_norm -> k_ctx/v_ctx
//   - RNN Markov head: markov_ctx_mix[4] + markov_ctx_norm -> f_rnn; mask_embd[7, 2304];
//     markov_w1[256, 200058] (auto-VRAM 51.9 MiB Q8_0 or host RAM fallback),
//     joint_proj[768, 5120] (GRU gate/cand/markov),
//     sharded markov_w2[256, n_vocab_card] + bias + 30.0 softcap!
//   - Stage 1+2: adaptive confidence early-stop (full-200K online Milakov-Gimelshein softmax),
//     CUDA-graphed body & Markov chain, pure-sm_61 4-pass radix Top-64, overlapped pinned D2H.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf.hpp"
#include "model.hpp"
#include "platform.hpp"
#include "sampler.hpp"

#if defined(__CUDACC__) && defined(INK_DSPARK_KERNELS_IMPL)
#include "lm_head_6p2.cuh"
#endif

namespace ink {

constexpr int DS_NL            = 3;
constexpr int DS_NTAP          = 4;
constexpr int DS_BLK_MAX       = 8;     // anchor + 7 mask slots
constexpr int DS_FF            = 9216;  // 288 * 32 -> exact split for NCARD = 1, 2, 4, 8
constexpr int DS_FF_CARD       = DS_FF / NCARD;
constexpr int DS_RANK          = 256;
constexpr int DS_JOINT_IN      = 2 * N_EMB + 2 * DS_RANK;  // 5120
constexpr int DS_SWA           = 1025;
constexpr float DS_ROPE_THETA  = 1000000.0f;
constexpr int DS_ARGMAX_BLOCKS = 32;
constexpr int DS_TOP64_N       = 64;
constexpr int DS_FH_MAX_CLUST  = 2048;
constexpr int DS_FH_W2_BLOCKS  = 240;

// Adaptive DSpark draft early-stop configuration (p_min <= 0 && p_cum_min <= 0 disables early-stop).
struct DSparkStopCfg {
    float p_min = 0.0f;
    float p_cum_min = 0.0f;
    int min_drafts = 2;
};

// Runtime DSpark optimization toggles (single-variable A/B controllable via env, CLI, or JSON init).
struct DSparkOpts {
    int w1_vram_mode = -1;       // -1=auto, 0=host RAM, 1=force VRAM
    bool cuda_graphs = true;     // capture body_graphs[B] + markov_graph_{greedy,topk}
    int w1_min_free_mib = 256;   // minimum free headroom above reserve for auto VRAM markov_w1
    int gpu_reserve_mib = 1024;  // per-GPU reserve mirrored from ModelOpts
    int gpu1_reserve_mib = 1536; // display reserve on GPU 1 mirrored from ModelOpts
    int fasthead_k = 0;          // INK_DS_FASTHEAD / --fasthead K: top-K clusters (0 = exact full 6+2 head)
    DSparkStopCfg stop;
};

// Cumulative GPU phase timing breakdown for INK_DS_TRACE=1 / --phase-trace.
struct DSparkTrace {
    double body_ms = 0.0;
    double markov_ms = 0.0;
    int rounds = 0;
    int markov_steps = 0;
};

// 20-byte dynamic control block uploaded to device before body / Markov CUDA Graph launches.
struct DSControl {
    int pos0;        // [0] token position for body graph (qk_norm_rope + attn)
    int step_i;      // [1] Markov step index 1..B-1
    int prev_tok;    // [2] previous token ID (0..N_VOCAB_UNPAD-1) for markov_w1_dev lookup
    int f_rnn_slot;  // [3] (pos0 > 0) ? ((pos0 - 1) & 63) : 0
    int reserved;    // [4] pad to 20 bytes
};
static_assert(sizeof(DSControl) == 20, "DSControl must be 20 bytes");

// 12-byte packed argmax + Milakov-Gimelshein sum_exp readback per card.
struct DSArgmaxOut {
    float val;
    int idx;
    float sum_exp;
};
static_assert(sizeof(DSArgmaxOut) == 12, "DSArgmaxOut must be 12 bytes");

inline int parse_w1_vram_mode(const std::string& s) {
    if (s == "auto" || s == "-1") return -1;
    if (s == "0" || s == "false" || s == "host" || s == "no") return 0;
    if (s == "1" || s == "true" || s == "vram" || s == "yes") return 1;
    throw std::runtime_error("dspark: invalid w1_vram_mode '" + s + "' (expected auto|0|1)");
}

inline DSparkOpts dspark_opts_from_env() {
    DSparkOpts o;
    if (const char* v = std::getenv("INK_DS_PMIN"); v && *v) {
        char* end = nullptr;
        o.stop.p_min = std::strtof(v, &end);
        if (!end || *end != '\0') {
            throw std::runtime_error(std::string("env INK_DS_PMIN: invalid float '") + v + "'");
        }
    }
    if (const char* v = std::getenv("INK_DS_PCUM"); v && *v) {
        char* end = nullptr;
        o.stop.p_cum_min = std::strtof(v, &end);
        if (!end || *end != '\0') {
            throw std::runtime_error(std::string("env INK_DS_PCUM: invalid float '") + v + "'");
        }
    }
    o.stop.min_drafts = (int) env_int("INK_DS_MIN_DRAFTS", o.stop.min_drafts);
    if (const char* v = std::getenv("INK_DS_W1_VRAM"); v && *v) {
        o.w1_vram_mode = parse_w1_vram_mode(v);
    }
    o.cuda_graphs = env_flag("INK_DS_GRAPHS", o.cuda_graphs);
    o.fasthead_k = std::max(0, (int) env_int("INK_DS_FASTHEAD", o.fasthead_k));
    return o;
}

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
    const uint8_t* markov_w1_dev = nullptr;   // [N_VOCAB_UNPAD * 272 B] raw Q8_0 (51.9 MiB) or nullptr (host RAM)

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

    // Per-position f_rnn cache: [64, N_EMB] F32
    float* f_rnn_ring = nullptr;              // [64 * N_EMB] F32

    // Scratch buffers for inject (up to DS_TAP_MAX rows) and draft (B = DS_BLK_MAX = 8 rows)
    float* taps[DS_NTAP] = {};                // [DS_TAP_MAX * N_EMB] F32 captured from target engine
    float* hidden = nullptr;                  // [DS_BLK_MAX * N_EMB] F32
    float* norm_buf = nullptr;                // [DS_BLK_MAX * N_EMB] F32
    float* q_buf = nullptr;                   // [DS_BLK_MAX * Q_DIM_CARD] F32
    float* k_buf = nullptr;                   // [DS_INJ_TILE * KV_DIM_CARD] F32
    float* v_buf = nullptr;                   // [DS_INJ_TILE * KV_DIM_CARD] F32
    float* att_out = nullptr;                 // [DS_BLK_MAX * Q_DIM_CARD] F32
    float* bo_buf = nullptr;                  // [DS_BLK_MAX * N_EMB] F32
    float* gate_buf = nullptr;                // [DS_BLK_MAX * DS_FF_CARD] F32
    float* up_buf = nullptr;                  // [DS_BLK_MAX * DS_FF_CARD] F32
    int8_t* xq = nullptr;                     // quantized scratch int8
    float* xd = nullptr;                      // quantized scratch scales

    // Base logits [DS_BLK_MAX * n_vocab_card] + optional clustered FASTHEAD shortlist + Markov step scratch
    float* base_logits = nullptr;             // [DS_BLK_MAX * n_vocab_card] F32 (compact [i, 0..M-1] in FASTHEAD mode)
    float* fh_cent_scores = nullptr;          // [DS_BLK_MAX * DS_FH_MAX_CLUST] F32 (FASTHEAD only)
    int32_t* fh_cand_idx = nullptr;           // [DS_BLK_MAX * n_vocab_card] int32 card-local vocab offsets (FASTHEAD only)
    uint32_t* fh_cand_cnt = nullptr;          // [DS_BLK_MAX] u32 candidate count per draft slot (FASTHEAD only)
    float* rnn_state = nullptr;               // [DS_RANK] F32
    float* joint_out = nullptr;               // [3 * DS_RANK] F32
    float* w1_row_dev = nullptr;              // [DS_RANK] F32 (host RAM fallback only)
    DSControl* ds_ctl_dev = nullptr;          // [1] 20 B control block on device
    float* argmax_part_val = nullptr;         // [DS_ARGMAX_BLOCKS] F32
    int* argmax_part_idx = nullptr;           // [DS_ARGMAX_BLOCKS] int32
    float* argmax_part_sum = nullptr;         // [DS_ARGMAX_BLOCKS] F32
    DSArgmaxOut* argmax_out_dev = nullptr;    // [1] 12 B packed (val, idx, sum_exp)
    float* topk_vals = nullptr;               // [DS_TOP64_N] F32
    int* topk_ids = nullptr;                  // [DS_TOP64_N] int32
    int* pen_tok = nullptr;                   // [INK_PEN_MAX_UNIQUE] int32
    int* pen_cnt = nullptr;                   // [INK_PEN_MAX_UNIQUE] int32
    unsigned* ring_tag = nullptr;             // [1] u32

    // Pinned host staging buffers for zero-copy overlapped multi-GPU H2D / D2H
    DSControl* ds_ctl_host = nullptr;         // [1] 20 B pinned
    float* anchor_emb_host = nullptr;         // [N_EMB] 9 KB pinned
    float* w1_row_host = nullptr;             // [DS_RANK] 1 KB pinned
    DSArgmaxOut* argmax_out_host = nullptr;   // [1] 12 B pinned
    float* topk_vals_host = nullptr;          // [DS_TOP64_N] 256 B pinned
    int* topk_ids_host = nullptr;             // [DS_TOP64_N] 256 B pinned

    // Per-card CUDA Graph executables
    cudaGraphExec_t body_graphs[DS_BLK_MAX + 1] = {};
    bool body_graph_ring_f32 = false;
    cudaGraphExec_t markov_graph_greedy = nullptr;
    cudaGraphExec_t markov_graph_topk = nullptr;

    // Optional phase-trace CUDA events (created on card 0)
    cudaEvent_t ev_body0 = nullptr;
    cudaEvent_t ev_body1 = nullptr;
    cudaEvent_t ev_markov1 = nullptr;

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;
};

class DSpark {
public:
    DSpark(const InklingModel& target, const std::string& gguf_path,
           const DSparkOpts& opts = DSparkOpts{});
    ~DSpark();
    DSpark(const DSpark&) = delete;
    DSpark& operator=(const DSpark&) = delete;

    void init_state(std::vector<DSparkState>& states, int max_ctx) const;
    void free_state(std::vector<DSparkState>& states) const;
    void reset_state(std::vector<DSparkState>& states, const std::vector<cudaStream_t>& streams) const;

    // Pre-capture DSpark body + Markov CUDA Graphs (no-op when !opts_.cuda_graphs).
    void warm_graphs(const InklingModel& target, std::vector<DSparkState>& states,
                     const std::vector<cudaStream_t>& streams, int block_size = 0) const;

    // Inject n_rows target taps (already written into states[c].taps[0..3]) at positions pos0..pos0+n_rows-1.
    void inject(const InklingModel& target, std::vector<DSparkState>& states,
                const std::vector<cudaStream_t>& streams, int pos0, int n_rows) const;

    // Run B=block_size (up to 8) DSpark draft forward + RNN Markov chain starting from anchor_tok at pos0.
    // Populates out_drafts (up to block_size - 1 draft tokens, subject to adaptive early-stop).
    void draft(const InklingModel& target, std::vector<DSparkState>& states,
               const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
               int block_size, std::vector<int>& out_drafts,
               float temp = 0.0f, uint64_t* rng_state = nullptr,
               const DSparkStopCfg* stop_opt = nullptr,
               DSparkTrace* trace_opt = nullptr) const;

    // Distribution-returning variant for exact Leviathan/Chen stochastic speculative verification
    // with optional GPU sparse penalties matching target sampler and adaptive early-stop.
    void draft_dist(const InklingModel& target, std::vector<DSparkState>& states,
                    const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
                    int block_size, const SamplingParams& sp, const PenaltyRow* pen_opt,
                    std::vector<int>& out_drafts, std::vector<Dist>& out_q_dists,
                    uint64_t* rng_state = nullptr,
                    const DSparkStopCfg* stop_opt = nullptr,
                    DSparkTrace* trace_opt = nullptr) const;

    const std::vector<int>& target_layers() const { return target_layers_; }
    int block_size() const { return block_size_; }
    const DSparkOpts& opts() const { return opts_; }
    const DSparkStopCfg& stop_cfg() const { return opts_.stop; }
    void set_stop_cfg(const DSparkStopCfg& cfg) { opts_.stop = cfg; }
    bool w1_in_vram() const { return w1_in_vram_; }
    const DSparkCard& card(int c) const { return cards_[(size_t) c]; }

private:
    Gguf g_;
    DSparkOpts opts_;
    int block_size_ = 8;
    float eps_ = 1e-6f;
    float softcap_ = 30.0f;
    bool w1_in_vram_ = false;
    std::vector<int> target_layers_;          // {5, 23, 41, 48}
    const Tensor* markov_w1_t_ = nullptr;     // [256, 200058] Q8_0 in host RAM (fallback / upload source)
    std::vector<DSparkCard> cards_;

    void lookup_w1_host(int token_id, float* out_256) const;
    void capture_body_graph(const InklingModel& target, std::vector<DSparkState>& states,
                            const std::vector<cudaStream_t>& streams, int B, bool use_ring_f32) const;
    void capture_markov_graph(std::vector<DSparkState>& states,
                              const std::vector<cudaStream_t>& streams, bool greedy) const;
};

#if defined(__CUDACC__) && defined(INK_DSPARK_KERNELS_IMPL)
namespace ds_detail {

// Online Milakov-Gimelshein merge of (max, argmin_idx, sum_exp) triples (deterministic lower-ID tie-break).
static __device__ __forceinline__ void ds_mg_merge(float& m, int& bi, float& s,
                                                   float mb, int ib, float sb) {
    if (sb == 0.0f && mb == -INFINITY) return;
    if (s == 0.0f && m == -INFINITY) {
        m = mb;
        bi = ib;
        s = sb;
        return;
    }
    if (mb > m) {
        s = fmaf(s, expf(m - mb), sb);
        m = mb;
        bi = ib;
    } else if (mb == m) {
        s += sb;
        if (ib < bi) bi = ib;
    } else {
        s = fmaf(sb, expf(mb - m), s);
    }
}

// Multi-block Stage 1 (32x256): online Milakov-Gimelshein (best_val, best_idx, sum_exp) in 1 pass.
static __global__ void __launch_bounds__(256)
k_ds_argmax_prob_part(const float* __restrict__ logits, int n_vocab,
                      const DSControl* __restrict__ ctl_opt,
                      float* __restrict__ part_val, int* __restrict__ part_idx,
                      float* __restrict__ part_sum) {
    __shared__ float sm[8];
    __shared__ int si[8];
    __shared__ float ss[8];

    const float* L = ctl_opt ? (logits + (size_t) ctl_opt->step_i * (size_t) n_vocab) : logits;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m = -INFINITY;
    int bi = 0x7fffffff;
    float s = 0.0f;

    for (int i = blockIdx.x * 256 + tid; i < n_vocab; i += DS_ARGMAX_BLOCKS * 256) {
        const float v = L[i];
        if (!isfinite(v)) continue;
        if (v > m) {
            s = (s > 0.0f) ? fmaf(s, expf(m - v), 1.0f) : 1.0f;
            m = v;
            bi = i;
        } else if (v == m) {
            s += 1.0f;
            if (i < bi) bi = i;
        } else {
            s += expf(v - m);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        ds_mg_merge(m, bi, s, om, oi, os);
    }

    if (lane == 0) {
        sm[warp] = m;
        si[warp] = bi;
        ss[warp] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = sm[0];
        int fi = si[0];
        float fs = ss[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            ds_mg_merge(fm, fi, fs, sm[w], si[w], ss[w]);
        }
        part_val[blockIdx.x] = fm;
        part_idx[blockIdx.x] = fi;
        part_sum[blockIdx.x] = fs;
    }
}

// Multi-block Stage 2 (1x32): finalize 32 block partials into packed 12 B DSArgmaxOut.
static __global__ void __launch_bounds__(32)
k_ds_argmax_prob_final(const float* __restrict__ part_val,
                       const int* __restrict__ part_idx,
                       const float* __restrict__ part_sum,
                       int n_vocab, int vocab0,
                       DSArgmaxOut* __restrict__ out) {
    const int lane = threadIdx.x;
    float m = part_val[lane];
    int bi = part_idx[lane];
    float s = part_sum[lane];

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        ds_mg_merge(m, bi, s, om, oi, os);
    }

    if (lane == 0) {
        out->val = m;
        out->idx = (bi >= 0 && bi < n_vocab) ? (vocab0 + bi) : vocab0;
        out->sum_exp = s;
    }
}

static __device__ __forceinline__ unsigned ds_tk_key(float v) {
    if (!isfinite(v)) return 0u;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f for deterministic ID tie-break
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pure-Pascal sm_61 4-pass 8-bit radix Top-64 kernel (<= 32 regs, 0 B spills, <= 4 KB SMEM).
// Deterministic tie-break on lower global token ID (matching k_topk_rows in src/inkling_kernels.cuh).
// Grid: 1 block, Block: 512 threads.
static __global__ void __launch_bounds__(512, 4)
k_ds_radix_top64(const float* __restrict__ logits, int n_vocab, int vocab0,
                 const DSControl* __restrict__ ctl_opt,
                 float* __restrict__ out_vals, int* __restrict__ out_ids) {
    constexpr int T_THR = 512;
    constexpr int T_N   = DS_TOP64_N;  // 64
    constexpr int T_CAP = 128;         // power of 2 >= T_N
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (n_vocab <= 0) {
        if (tid < T_N) {
            out_vals[tid] = -INFINITY;
            out_ids[tid]  = -1;
        }
        return;
    }

    const float* L = ctl_opt ? (logits + (size_t) ctl_opt->step_i * (size_t) n_vocab) : logits;
    const int n_keep = (n_vocab < T_N) ? n_vocab : T_N;

    // Shared memory layout <= 1.2 KB total (well under 4 KB budget)
    union SmemBuf {
        unsigned hist[256];
        unsigned long long cand[T_CAP];
    };
    __shared__ SmemBuf sm;
    __shared__ unsigned warp_n[T_THR / 32];
    __shared__ unsigned prefix_s, want_s, n_cand;
    static_assert(sizeof(SmemBuf) + sizeof(warp_n) + 3 * sizeof(unsigned) <= 4096,
                  "k_ds_radix_top64 SMEM exceeds 4 KB");

    // 1. Four-pass 8-bit shared-memory radix select for the n_keep-th highest float key
    unsigned prefix = 0u, mask = 0u, want = (unsigned) n_keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) sm.hist[tid] = 0u;
        __syncthreads();
        for (int j = tid; j < n_vocab; j += T_THR) {
            const unsigned k = ds_tk_key(L[j]);
            if ((k & mask) == prefix) {
                atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + sm.hist[b] >= want) break;
                acc += sm.hist[b];
            }
            prefix_s = prefix | ((unsigned) b << shift);
            want_s   = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want   = want_s;
        mask  |= (255u << shift);
        __syncthreads();
    }

    // 2. Gather candidates at or above threshold (tie-break: lowest local index wins)
    if (tid < T_CAP) sm.cand[tid] = 0ull;
    if (tid == 0) n_cand = 0u;
    __syncthreads();

    for (int j = tid; j < n_vocab; j += T_THR) {
        const unsigned k = ds_tk_key(L[j]);
        if (k >= prefix) {
            const unsigned s = atomicAdd(&n_cand, 1u);
            if (s < (unsigned) T_CAP) {
                sm.cand[s] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
            }
        }
    }
    __syncthreads();

    if (n_cand > (unsigned) T_CAP) {
        if (tid < T_CAP) sm.cand[tid] = 0ull;
        if (tid == 0) n_cand = 0u;
        __syncthreads();
        for (int j = tid; j < n_vocab; j += T_THR) {
            const unsigned k = ds_tk_key(L[j]);
            if (k > prefix) {
                const unsigned s = atomicAdd(&n_cand, 1u);
                if (s < (unsigned) T_CAP) {
                    sm.cand[s] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
                }
            }
        }
        __syncthreads();
        const unsigned base = (unsigned) n_keep - want;
        unsigned taken = 0u;
        for (int jb = 0; jb < n_vocab && taken < want; jb += T_THR) {
            const int j = jb + tid;
            const bool eq = (j < n_vocab) && (ds_tk_key(L[j]) == prefix);
            const unsigned bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) warp_n[warp] = (unsigned) __popc(bal);
            __syncthreads();
            unsigned before = (unsigned) __popc(bal & ((1u << lane) - 1u));
            unsigned total = 0u;
            for (int w = 0; w < T_THR / 32; ++w) {
                if (w < warp) before += warp_n[w];
                total += warp_n[w];
            }
            if (eq && taken + before < want) {
                sm.cand[base + taken + before] =
                    ((unsigned long long) prefix << 32) | (0xffffffffu - (unsigned) j);
            }
            taken += total;
            __syncthreads();
        }
        __syncthreads();
    }

    // 3. Bitonic sort sm.cand[0..T_CAP-1] descending on (key, ~local_id)
    for (int size = 2; size <= T_CAP; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < T_CAP) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = sm.cand[tid];
                    const unsigned long long b = sm.cand[o];
                    if (desc ? (a < b) : (a > b)) {
                        sm.cand[tid] = b;
                        sm.cand[o]   = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < T_N) {
        if (tid < n_keep && sm.cand[tid] != 0ull) {
            const int j = (int) (0xffffffffu - (unsigned) (sm.cand[tid] & 0xffffffffu));
            out_ids[tid]  = vocab0 + j;
            out_vals[tid] = L[j];
        } else {
            out_ids[tid]  = -1;
            out_vals[tid] = -INFINITY;
        }
    }
}

// Host-RAM fallback packer: [rnn_state(256); w1_prev(256); hidden_i(2304); f_rnn(2304)] -> Split-Q8.
// Grid: DS_JOINT_IN / 256 = 20 blocks, Block: 256.
static __global__ void __launch_bounds__(256)
k_ds_pack_joint_q8(const float* __restrict__ rnn_state, const float* __restrict__ w1_prev,
                   const float* __restrict__ hidden_i, const float* __restrict__ f_rnn,
                   int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int bl = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bl >= DS_JOINT_IN / 32) return;
    const int lane = threadIdx.x & 31;
    const int idx = bl * 32 + lane;

    float v;
    if (idx < DS_RANK) {
        v = rnn_state[idx];
    } else if (idx < 2 * DS_RANK) {
        v = w1_prev[idx - DS_RANK];
    } else if (idx < 2 * DS_RANK + N_EMB) {
        v = hidden_i[idx - 2 * DS_RANK];
    } else {
        v = f_rnn[idx - (2 * DS_RANK + N_EMB)];
    }

    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    xq[idx] = (int8_t) q;
    if (lane == 0) xd[bl] = d;
}

// Fused VRAM markov_w1 Q8_0 on-the-fly dequant + Split-Q8 joint packer (CUDA-Graph safe!).
// Reads {step_i, prev_tok, f_rnn_slot} from ds_ctl_dev.
// Grid: DS_JOINT_IN / 256 = 20 blocks, Block: 256.
static __global__ void __launch_bounds__(256)
k_ds_w1_pack_joint_q8(const float* __restrict__ rnn_state,
                      const uint8_t* __restrict__ markov_w1_dev,
                      const float* __restrict__ norm_buf,
                      const float* __restrict__ f_rnn_ring,
                      const DSControl* __restrict__ ctl,
                      int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int bl = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bl >= DS_JOINT_IN / 32) return;
    const int lane = threadIdx.x & 31;
    const int idx = bl * 32 + lane;

    float v;
    if (bl < (DS_RANK / 32)) {
        v = rnn_state[idx];
    } else if (bl < (2 * DS_RANK / 32)) {
        int tok = ctl->prev_tok;
        if (tok < 0 || tok >= N_VOCAB_UNPAD) tok = 0;
        const int q8_b = bl - (DS_RANK / 32);
        const uint8_t* bp = markov_w1_dev
            + (size_t) tok * (size_t) ((DS_RANK / 32) * 34)
            + (size_t) q8_b * 34;
        const uint16_t d16 = *reinterpret_cast<const uint16_t*>(bp);
        const float dw = __half2float(__ushort_as_half(d16));
        const int8_t qw = reinterpret_cast<const int8_t*>(bp + 2)[lane];
        v = dw * (float) qw;
    } else if (bl < (2 * DS_RANK + N_EMB) / 32) {
        const int step_i = ctl->step_i;
        v = norm_buf[(size_t) step_i * N_EMB + (idx - 2 * DS_RANK)];
    } else {
        const int f_slot = ctl->f_rnn_slot & 63;
        v = f_rnn_ring[(size_t) f_slot * N_EMB + (idx - (2 * DS_RANK + N_EMB))];
    }

    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    xq[idx] = (int8_t) q;
    if (lane == 0) xd[bl] = d;
}

static __device__ __forceinline__ float ds_key_to_float(unsigned k) {
    if (k == 0u) return -INFINITY;
    const unsigned u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __uint_as_float(u);
}

// Compact FASTHEAD markov_w2[u, 256] @ markov + bias[u] + base_cand_logits[k] -> softcap in-place.
// Evaluates ONLY the M = cand_cnt[step_i] shortlisted candidates (4x-8x less work than full 100K vocab).
// Fixed grid (DS_FH_W2_BLOCKS x 256) with converged grid-stride loop -> 100% CUDA-Graph safe!
static __global__ void __launch_bounds__(256, 4)
k_ds_markov_w2_cand_softcap(Q8S W, const float* __restrict__ bias_opt,
                            const int8_t* __restrict__ xq, const float* __restrict__ xd,
                            float* __restrict__ logits,
                            const int32_t* __restrict__ cand_idx,
                            const uint32_t* __restrict__ cand_cnt,
                            int cand_stride, float softcap,
                            const DSControl* __restrict__ ctl_opt) {
    const int step_i = ctl_opt ? ctl_opt->step_i : 0;
    const int M = static_cast<int>(cand_cnt[step_i]);
    if (M <= 0) return;

    const int32_t* cands = cand_idx + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);
    float* col_ptr = logits + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = lane & 7;  // 0..7 (DS_RANK / 32 = 8)
    const int row_in_blk = warp * 4 + (lane >> 3);  // 0..31
    const int row_stride = gridDim.x * 32;

    const int4* xp = reinterpret_cast<const int4*>(xq + b * 32);
    const int4 x0 = xp[0];
    const int4 x1 = xp[1];
    const float xdb = xd[b];

    for (int k_base = blockIdx.x * 32; k_base < M; k_base += row_stride) {
        const int k = k_base + row_in_blk;
        float val = 0.0f;
        int u = 0;
        if (k < M) {
            u = cands[k];
            const int4* wp = reinterpret_cast<const int4*>(W.q + static_cast<size_t>(u) * DS_RANK + b * 32);
            const int4 w0 = __ldg(wp);
            const int4 w1 = __ldg(wp + 1);
            int dp = __dp4a(w0.x, x0.x, 0);
            dp = __dp4a(w0.y, x0.y, dp);
            dp = __dp4a(w0.z, x0.z, dp);
            dp = __dp4a(w0.w, x0.w, dp);
            dp = __dp4a(w1.x, x1.x, dp);
            dp = __dp4a(w1.y, x1.y, dp);
            dp = __dp4a(w1.z, x1.z, dp);
            dp = __dp4a(w1.w, x1.w, dp);
            const float wd = __half2float(__ushort_as_half(__ldg(W.d + static_cast<size_t>(u) * 8 + b)));
            val = static_cast<float>(dp) * wd * xdb;
        }
        val += __shfl_xor_sync(0xffffffffu, val, 4);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);

        if (b == 0 && k < M) {
            float col = col_ptr[k] + val + (bias_opt ? __ldg(bias_opt + u) : 0.0f);
            if (softcap > 0.0f) {
                col = softcap * tanhf(col / softcap);
            }
            col_ptr[k] = col;
        }
    }
}

// Sparse GPU penalties over compact FASTHEAD candidate logits[0..M-1] (SMEM-tiled in chunks of 512).
static __global__ void __launch_bounds__(256)
k_ds_cand_apply_pen(float* __restrict__ logits,
                    const int32_t* __restrict__ cand_idx,
                    const uint32_t* __restrict__ cand_cnt,
                    int n_vocab, int vocab0,
                    const int* __restrict__ pen_tok,
                    const int* __restrict__ pen_cnt, int n_pen,
                    float repeat, float freq, float present) {
    const int M = static_cast<int>(cand_cnt[0]);
    if (M <= 0 || n_pen <= 0) return;

    __shared__ int s_u[512];
    __shared__ int s_c[512];
    __shared__ int s_n;

    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;

    for (int p0 = 0; p0 < n_pen; p0 += 512) {
        if (tid == 0) s_n = 0;
        __syncthreads();
        const int p_end = (p0 + 512 < n_pen) ? (p0 + 512) : n_pen;
        for (int i = p0 + tid; i < p_end; i += 256) {
            const int loc = pen_tok[i] - vocab0;
            const int cnt = pen_cnt[i];
            if (loc >= 0 && loc < n_vocab && cnt > 0) {
                const int slot = atomicAdd(&s_n, 1);
                if (slot < 512) {
                    s_u[slot] = loc;
                    s_c[slot] = cnt;
                }
            }
        }
        __syncthreads();
        const int nloc = (s_n < 512) ? s_n : 512;
        if (nloc > 0) {
            for (int k = blockIdx.x * 256 + tid; k < M; k += stride) {
                const int u = cand_idx[k];
                for (int j = 0; j < nloc; ++j) {
                    if (s_u[j] == u) {
                        float l = logits[k];
                        l = (l <= 0.0f) ? (l * repeat) : (l / repeat);
                        logits[k] = l - static_cast<float>(s_c[j]) * freq - present;
                        break;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Compact FASTHEAD Stage-1 argmax + online Milakov-Gimelshein sum_exp over M candidates (32x256).
// Emits card-local vocab offset u = cands[k] into part_idx so existing k_ds_argmax_prob_final works unchanged!
static __global__ void __launch_bounds__(256)
k_ds_cand_argmax_prob_part(const float* __restrict__ logits,
                           const int32_t* __restrict__ cand_idx,
                           const uint32_t* __restrict__ cand_cnt,
                           int cand_stride,
                           const DSControl* __restrict__ ctl_opt,
                           float* __restrict__ part_val,
                           int* __restrict__ part_idx,
                           float* __restrict__ part_sum) {
    __shared__ float sm[8];
    __shared__ int si[8];
    __shared__ float ss[8];

    const int step_i = ctl_opt ? ctl_opt->step_i : 0;
    const int M = static_cast<int>(cand_cnt[step_i]);
    const float* L = logits + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);
    const int32_t* cands = cand_idx + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m = -INFINITY;
    int bi = 0x7fffffff;
    float s = 0.0f;

    for (int k = blockIdx.x * 256 + tid; k < M; k += DS_ARGMAX_BLOCKS * 256) {
        const float v = L[k];
        if (!isfinite(v)) continue;
        const int u = cands[k];
        if (v > m) {
            s = (s > 0.0f) ? fmaf(s, expf(m - v), 1.0f) : 1.0f;
            m = v;
            bi = u;
        } else if (v == m) {
            s += 1.0f;
            if (u < bi) bi = u;
        } else {
            s += expf(v - m);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        ds_mg_merge(m, bi, s, om, oi, os);
    }

    if (lane == 0) {
        sm[warp] = m;
        si[warp] = bi;
        ss[warp] = s;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = sm[0];
        int fi = si[0];
        float fs = ss[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            ds_mg_merge(fm, fi, fs, sm[w], si[w], ss[w]);
        }
        part_val[blockIdx.x] = fm;
        part_idx[blockIdx.x] = fi;
        part_sum[blockIdx.x] = fs;
    }
}

// Compact FASTHEAD pure-Pascal sm_61 4-pass 8-bit radix Top-64 over M candidates (1x512, <= 2 KB SMEM).
// Deterministic lowest-u tie-breaking even on wide ties in arbitrary cluster order; 100% CUDA-Graph safe!
static __global__ void __launch_bounds__(512, 2)
k_ds_cand_radix_top64(const float* __restrict__ logits,
                      const int32_t* __restrict__ cand_idx,
                      const uint32_t* __restrict__ cand_cnt,
                      int cand_stride, int vocab0,
                      const DSControl* __restrict__ ctl_opt,
                      float* __restrict__ out_vals, int* __restrict__ out_ids) {
    constexpr int T_THR = 512;
    constexpr int T_N   = DS_TOP64_N;  // 64
    constexpr int T_CAP = 128;         // power of 2 >= T_N
    const int tid = threadIdx.x;

    const int step_i = ctl_opt ? ctl_opt->step_i : 0;
    const int M = static_cast<int>(cand_cnt[step_i]);
    if (M <= 0) {
        if (tid < T_N) {
            out_vals[tid] = -INFINITY;
            out_ids[tid]  = -1;
        }
        return;
    }

    const float* L = logits + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);
    const int32_t* cands = cand_idx + static_cast<size_t>(step_i) * static_cast<size_t>(cand_stride);
    const int n_keep = (M < T_N) ? M : T_N;

    union SmemBuf {
        unsigned hist[256];
        unsigned long long cand[T_CAP];
    };
    __shared__ SmemBuf sm;
    __shared__ unsigned prefix_s, want_s, n_cand, id_cut_s;
    static_assert(sizeof(SmemBuf) + 4 * sizeof(unsigned) <= 4096,
                  "k_ds_cand_radix_top64 SMEM exceeds 4 KB");

    // 1. Four-pass 8-bit radix select for the n_keep-th highest float key
    unsigned prefix = 0u, mask = 0u, want = static_cast<unsigned>(n_keep);
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) sm.hist[tid] = 0u;
        __syncthreads();
        for (int j = tid; j < M; j += T_THR) {
            const unsigned k = ds_tk_key(L[j]);
            if ((k & mask) == prefix) {
                atomicAdd(&sm.hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + sm.hist[b] >= want) break;
                acc += sm.hist[b];
            }
            prefix_s = prefix | (static_cast<unsigned>(b) << shift);
            want_s   = want - acc;
        }
        __syncthreads();
        prefix = prefix_s;
        want   = want_s;
        mask  |= (255u << shift);
        __syncthreads();
    }

    // 2. Fast gather of candidates at or above threshold (key, ~u)
    if (tid < T_CAP) sm.cand[tid] = 0ull;
    if (tid == 0) n_cand = 0u;
    __syncthreads();

    for (int j = tid; j < M; j += T_THR) {
        const unsigned k = ds_tk_key(L[j]);
        if (k >= prefix) {
            const unsigned s = atomicAdd(&n_cand, 1u);
            if (s < static_cast<unsigned>(T_CAP)) {
                const unsigned u = static_cast<unsigned>(cands[j]);
                sm.cand[s] = (static_cast<unsigned long long>(k) << 32) | (0xffffffffu - u);
            }
        }
    }
    __syncthreads();

    // Wide-tie fallback: 4-pass radix select on ascending u among (k == prefix), then clean gather
    if (n_cand > static_cast<unsigned>(T_CAP)) {
        unsigned id_pref = 0u, id_mask = 0u, id_want = want;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) sm.hist[tid] = 0u;
            __syncthreads();
            for (int j = tid; j < M; j += T_THR) {
                if (ds_tk_key(L[j]) == prefix) {
                    const unsigned u = static_cast<unsigned>(cands[j]);
                    if ((u & id_mask) == id_pref) {
                        atomicAdd(&sm.hist[(u >> shift) & 255u], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                unsigned acc = 0u;
                int b = 0;
                for (; b < 255; ++b) {
                    if (acc + sm.hist[b] >= id_want) break;
                    acc += sm.hist[b];
                }
                id_cut_s = id_pref | (static_cast<unsigned>(b) << shift);
                want_s   = id_want - acc;
            }
            __syncthreads();
            id_pref = id_cut_s;
            id_want = want_s;
            id_mask |= (255u << shift);
            __syncthreads();
        }
        const unsigned id_cut = id_pref;

        if (tid < T_CAP) sm.cand[tid] = 0ull;
        if (tid == 0) n_cand = 0u;
        __syncthreads();

        for (int j = tid; j < M; j += T_THR) {
            const unsigned k = ds_tk_key(L[j]);
            const unsigned u = static_cast<unsigned>(cands[j]);
            if (k > prefix || (k == prefix && u <= id_cut)) {
                const unsigned s = atomicAdd(&n_cand, 1u);
                if (s < static_cast<unsigned>(T_CAP)) {
                    sm.cand[s] = (static_cast<unsigned long long>(k) << 32) | (0xffffffffu - u);
                }
            }
        }
        __syncthreads();
    }

    // 3. Bitonic sort sm.cand[0..T_CAP-1] descending on (key, ~u)
    for (int size = 2; size <= T_CAP; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < T_CAP) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = sm.cand[tid];
                    const unsigned long long b = sm.cand[o];
                    if (desc ? (a < b) : (a > b)) {
                        sm.cand[tid] = b;
                        sm.cand[o]   = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < T_N) {
        if (tid < n_keep && sm.cand[tid] != 0ull) {
            const unsigned key = static_cast<unsigned>(sm.cand[tid] >> 32);
            const int u = static_cast<int>(0xffffffffu - static_cast<unsigned>(sm.cand[tid] & 0xffffffffu));
            out_ids[tid]  = vocab0 + u;
            out_vals[tid] = ds_key_to_float(key);
        } else {
            out_ids[tid]  = -1;
            out_vals[tid] = -INFINITY;
        }
    }
}

}  // namespace ds_detail
#endif  // __CUDACC__ && INK_DSPARK_KERNELS_IMPL

}  // namespace ink
