// prefill.cu — Pure-Pascal sm_61 batched chunked prefill engine for Inkling-2-Mini.
// Implements InklingEngine::prefill() and InklingEngine::launch_card_prefill_chunk():
//   - Batched chunks (C up to opts_.prefill_chunk, auto-fit to free VRAM on 8GB/11GB/16GB/24GB cards)
//   - Exact 48-virtual-layer looped-core execution (prelude [0..5], core [6..17] x 3 passes, epilogue [18..23])
//   - SWA-safe KV store + zero-sink relative-bias attention tiled to <= 16 rows (prevents circular overwrite
//     on 1040-slot SWA caches AND keeps rel_tab L2-resident!)
//   - MoE routed FFN tiled cleanly to <= 32 rows for low temporary VRAM footprint (~30 MiB at C=128)
//   - Automatic DSpark tap capture [5, 23, 41, 48] + DSpark::inject() per chunk when attached
//   - Pure sm_61 ONLY (0 HMMA, 0 HFMA2/HMUL2/HADD2, <= 48 KB SMEM, 0 B stack spills)
#include "engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "inkling_attn.cuh"
#include "inkling_kernels.cuh"
#include "inkling_moe.cuh"
#include "peer_ring.cuh"
#include "platform.hpp"

namespace ink {

namespace {

constexpr int PF_MAX_C     = 256;   // Bounded by DSpark tap buffer capacity (DS_TAP_MAX = 256)
constexpr int PF_ATTN_TILE = INK_MAXT;  // <= 16: safe for SWA kv_cap = SWA_WINDOW + INK_MAXT and L2 rel_tab
constexpr int PF_MOE_TILE  = 32;    // 32 * 8 = 256 expert pairs saturates GP104/GP102 at low scratch VRAM
constexpr int PF_MAX_BLOCKS = 4;    // [norm(emb), norm(prelude), norm(out_11), norm(out_17)]

void pf_ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("prefill cuda ") + what + ": " + cudaGetErrorString(e));
    }
}

__global__ void __launch_bounds__(32) k_pf_inc_tag(unsigned* __restrict__ tagp) {
    if (threadIdx.x == 0) {
        *tagp = *tagp + 1u;
    }
}

inline size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

// Temporary per-card device arena allocated for the duration of InklingEngine::prefill() (0 MiB idle VRAM).
struct PrefillArena {
    int dev = -1;
    int max_C = 0;
    void* raw = nullptr;
    size_t total_bytes = 0;

    float* cur = nullptr;          // [C * N_EMB]
    float* prelude = nullptr;      // [C * N_EMB]
    float* inp_sa = nullptr;       // [C * N_EMB]
    float* ffn_inp = nullptr;      // [C * N_EMB]
    float* block_bank = nullptr;   // [PF_MAX_BLOCKS * C * N_EMB]
    float* prev_bank = nullptr;    // [2 * C * N_EMB] ([0]=norm(out_11), [1]=unnorm(out_17))
    float* loop_msgs = nullptr;    // [4 * C * N_EMB]
    float* qkv_inp = nullptr;      // [3 * C * N_EMB]
    float* ctrl_tmp = nullptr;     // [C * 2 * N_EMB]
    float* ctrl_mid = nullptr;     // [C * LOOP_GATE_RANK]
    float* ctrl_g = nullptr;       // [C * N_EMB]
    float* ctrl_f = nullptr;       // [C * N_EMB]
    float* norm_f32 = nullptr;     // [C * N_EMB]

    int8_t* xq = nullptr;          // [C * max(2*N_EMB, Q_DIM_CARD)]
    float* xd = nullptr;           // [C * (max(2*N_EMB, Q_DIM_CARD) / 32)]
    int* xsum = nullptr;           // [C * (N_EMB / 32)] exact int32 block sums for Q4_K/Q4_1/Q4_0 gate_up

    float* q_buf = nullptr;        // [C * Q_DIM_CARD]
    float* k_buf = nullptr;        // [C * KV_DIM_CARD]
    float* v_buf = nullptr;        // [C * KV_DIM_CARD]
    float* rel_buf = nullptr;      // [C * REL_DIM_CARD]
    float* sink_buf = nullptr;     // [C * NQ_CARD]
    float* rel_tab = nullptr;      // [PF_ATTN_TILE * NQ_CARD * (REL_EXTENT + 1)]
    float* gate_buf = nullptr;     // [C * Q_DIM_CARD]
    float* att_out = nullptr;      // [C * Q_DIM_CARD]
    float* conv_dyn_k = nullptr;   // [C * NKV_CARD * SCONV_K]
    float* conv_dyn_v = nullptr;   // [C * NKV_CARD * SCONV_K]
    float* tau_buf = nullptr;      // [C]
    float* bo_buf = nullptr;       // [C * N_EMB]

    // MoE scratch (router over full C; routed experts tiled over M = min(C, PF_MOE_TILE))
    float* router_logits = nullptr; // [C * N_EXP]
    int* top_ids = nullptr;         // [C * TOP_K]
    float* top_w = nullptr;         // [C * TOP_K]
    float* moe_gu = nullptr;        // [M * TOP_K * 2 * FF_CARD_MAX]
    int8_t* moe_hq = nullptr;       // [M * TOP_K * FF_CARD_MAX]
    float* moe_hd = nullptr;        // [M * TOP_K * (FF_CARD_MAX / 32)]
    int* moe_hsum = nullptr;        // [M * TOP_K * (FF_CARD_MAX / 32)]
    float* moe_out = nullptr;       // [M * TOP_K * N_EMB]

    PrefillArena() = default;
    PrefillArena(const PrefillArena&) = delete;
    PrefillArena& operator=(const PrefillArena&) = delete;
    ~PrefillArena() { release(); }

    void release() noexcept {
        if (raw) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaFree(raw);
            raw = nullptr;
        }
        dev = -1;
        max_C = 0;
        total_bytes = 0;
    }

    static size_t compute_layout(int C, PrefillArena& dst, char* base) {
        const size_t c = (size_t) C;
        const size_t m = (size_t) std::min(C, PF_MOE_TILE);
        const size_t xq_dim = (size_t) std::max(2 * N_EMB, Q_DIM_CARD);
        const size_t attn_tile = (size_t) std::min(C, PF_ATTN_TILE);
        size_t off = 0;
        auto take = [&](auto*& ptr, size_t count) {
            using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            off = align256(off);
            if (base) ptr = reinterpret_cast<Elem*>(base + off);
            off += count * sizeof(Elem);
        };

        take(dst.cur,           c * N_EMB);
        take(dst.prelude,       c * N_EMB);
        take(dst.inp_sa,        c * N_EMB);
        take(dst.ffn_inp,       c * N_EMB);
        take(dst.block_bank,    (size_t) PF_MAX_BLOCKS * c * N_EMB);
        take(dst.prev_bank,     2 * c * N_EMB);
        take(dst.loop_msgs,     4 * c * N_EMB);
        take(dst.qkv_inp,       3 * c * N_EMB);
        take(dst.ctrl_tmp,      c * 2 * N_EMB);
        take(dst.ctrl_mid,      c * LOOP_GATE_RANK);
        take(dst.ctrl_g,        c * N_EMB);
        take(dst.ctrl_f,        c * N_EMB);
        take(dst.norm_f32,      c * N_EMB);

        take(dst.xq,            c * xq_dim);
        take(dst.xd,            c * (xq_dim / 32));
        take(dst.xsum,          c * (N_EMB / 32));

        take(dst.q_buf,         c * Q_DIM_CARD);
        take(dst.k_buf,         c * KV_DIM_CARD);
        take(dst.v_buf,         c * KV_DIM_CARD);
        take(dst.rel_buf,       c * REL_DIM_CARD);
        take(dst.sink_buf,      c * NQ_CARD);
        take(dst.rel_tab,       attn_tile * NQ_CARD * (REL_EXTENT + 1));
        take(dst.gate_buf,      c * Q_DIM_CARD);
        take(dst.att_out,       c * Q_DIM_CARD);
        take(dst.conv_dyn_k,    c * NKV_CARD * SCONV_K);
        take(dst.conv_dyn_v,    c * NKV_CARD * SCONV_K);
        take(dst.tau_buf,       c);
        take(dst.bo_buf,        c * N_EMB);

        take(dst.router_logits, c * N_EXP);
        take(dst.top_ids,       c * TOP_K);
        take(dst.top_w,         c * TOP_K);
        take(dst.moe_gu,        m * TOP_K * 2 * FF_CARD_MAX);
        take(dst.moe_hq,        m * TOP_K * FF_CARD_MAX);
        take(dst.moe_hd,        m * TOP_K * (FF_CARD_MAX / 32));
        take(dst.moe_hsum,      m * TOP_K * (FF_CARD_MAX / 32));
        take(dst.moe_out,       m * TOP_K * N_EMB);
        return align256(off);
    }

    static size_t bytes_for(int C) {
        PrefillArena dummy;
        return compute_layout(C, dummy, nullptr);
    }

    void allocate(int device, int C) {
        release();
        dev = device;
        max_C = C;
        total_bytes = bytes_for(C);
        pf_ck(cudaSetDevice(dev), "arena setdev");
        pf_ck(cudaMalloc(&raw, total_bytes), "arena cudaMalloc");
        compute_layout(C, *this, reinterpret_cast<char*>(raw));
    }
};

// Scoped registry binding per-engine active PrefillArenas during prefill() without altering engine.hpp.
std::mutex g_pf_mu;
std::unordered_map<const InklingEngine*, std::vector<std::unique_ptr<PrefillArena>>*> g_pf_registry;

struct ActiveArenasGuard {
    const InklingEngine* key;
    ActiveArenasGuard(const InklingEngine* eng, std::vector<std::unique_ptr<PrefillArena>>* arenas) : key(eng) {
        std::lock_guard<std::mutex> lk(g_pf_mu);
        g_pf_registry[key] = arenas;
    }
    ~ActiveArenasGuard() {
        std::lock_guard<std::mutex> lk(g_pf_mu);
        g_pf_registry.erase(key);
    }
};

PrefillArena* lookup_active_arena(const InklingEngine* eng, int c) {
    std::lock_guard<std::mutex> lk(g_pf_mu);
    auto it = g_pf_registry.find(eng);
    if (it == g_pf_registry.end() || !it->second || c >= (int) it->second->size()) return nullptr;
    return (*it->second)[(size_t) c].get();
}

void pf_ring_allreduce_chunk(const RingBuf& ring, float* buf, int C, const unsigned* tag_dev,
                             int call_base, bool use_f32, cudaStream_t st) {
#if INK_NCARD > 1
    int call = call_base;
    for (int off = 0; off < C; off += INK_MAXT) {
        const int step = std::min(INK_MAXT, C - off);
        ring_allreduce(ring, buf + (size_t) off * N_EMB, step, tag_dev, call++, use_f32, st);
    }
#else
    (void) ring; (void) buf; (void) C; (void) tag_dev; (void) call_base; (void) use_f32; (void) st;
#endif
}

}  // namespace

// ============================================================================
// InklingEngine::launch_card_prefill_chunk
// ============================================================================

void InklingEngine::launch_card_prefill_chunk(int c, int pos0, int C, const float* host_emb, bool capture_taps) {
    auto& W = cards_[(size_t) c];
    const auto& cm = m_.card(c);
    const auto& hp = m_.hp();
    cudaStream_t st = W.st;

    pf_ck(cudaSetDevice(W.dev), "chunk setdev");

    // Use active prefill arena bound by prefill(), or allocate a local RAII arena if invoked directly.
    PrefillArena local_arena;
    PrefillArena* pfp = lookup_active_arena(this, c);
    if (!pfp || pfp->max_C < C) {
        local_arena.allocate(W.dev, C);
        pfp = &local_arena;
    }
    auto& pf = *pfp;

    const size_t row_bytes_f32 = (size_t) C * N_EMB * sizeof(float);
    const size_t block_stride = (size_t) C * N_EMB;
    const int ring_tiles = (C + INK_MAXT - 1) / INK_MAXT;

    // 1. Upload pre-normed token embeddings [C, N_EMB] and compute global log-scale tau[C].
    pf_ck(cudaMemcpyAsync(pf.cur, host_emb, row_bytes_f32, cudaMemcpyHostToDevice, st), "upload pf emb");
    compute_tau(pos0, nullptr, pf.tau_buf, C, hp.log_scale_floor, hp.log_scale_alpha, st);

    auto maybe_capture_tap = [&](int visit) {
        if (!capture_taps || !ds_ || (int) ds_states_.size() <= c) return;
        const auto& tl = ds_->target_layers();
        for (int k = 0; k < DS_NTAP; ++k) {
            if (tl[(size_t) k] == visit) {
                pf_ck(cudaMemcpyAsync(ds_states_[(size_t) c].taps[k], pf.cur, row_bytes_f32,
                                      cudaMemcpyDeviceToDevice, st), "capture tap");
            }
        }
    };

    int n_blocks = 0;
    int prelude_n_blocks = 0;
    int prev_n_blocks = 0;

    auto run_layer = [&](int vslot, int ip, bool has_loop_msg) {
        const auto& L = cm.layers[(size_t) ip];
        const bool is_swa = L.is_swa;

        if constexpr (NCARD > 1) {
            k_pf_inc_tag<<<1, 32, 0, st>>>(W.tag_dev);
        }

        // Save layer input (inp_sa) for AttnRes block boundary / residual add
        pf_ck(cudaMemcpyAsync(pf.inp_sa, pf.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "copy inp_sa");

        // Loop cross-pass message generation (for looped core passes 1 & 2)
        const LoopCtrlW* lctrl = nullptr;
        if (has_loop_msg) {
            lctrl = &cm.loop_ctrls[(size_t) (ip - LOOP_START)];
            const float* prev_out = pf.prev_bank + (size_t) prev_n_blocks * block_stride;
            attn_res_mix(pf.prev_bank, prev_n_blocks, prev_out, lctrl->msg_query,
                         LOOP_CTRL_N, pf.loop_msgs, C, st, hp.rms_eps, block_stride, block_stride);
        }

        // Attention residual depth mixing -> qkv_inp[0..2]
        float* in_q = pf.cur;
        float* in_k = pf.cur;
        float* in_v = pf.cur;
        float* q0 = pf.qkv_inp;
        float* q1 = pf.qkv_inp + block_stride;
        float* q2 = pf.qkv_inp + 2 * block_stride;

        if (L.attn_res_query != nullptr) {
            if (is_swa) {
                attn_res_mix(pf.block_bank, n_blocks, pf.cur, L.attn_res_query,
                             1, q0, C, st, hp.rms_eps, block_stride, block_stride);
                in_q = in_k = in_v = q0;
            } else {
                attn_res_mix(pf.block_bank, n_blocks, pf.cur, L.attn_res_query,
                             3, pf.qkv_inp, C, st, hp.rms_eps, block_stride, block_stride);
                in_q = q0;
                in_k = q1;
                in_v = q2;
            }
        }

        // Looped-core rank-64 control on Q, K, V inputs (reverse order so SWA shared q0 isn't clobbered!)
        if (has_loop_msg) {
            float* srcs[3] = {in_q, in_k, in_v};
            float* dsts[3] = {q0, q1, q2};
            for (int j = 2; j >= 0; --j) {
                const float* msg_j = pf.loop_msgs + (size_t) j * block_stride;
                loop_control(srcs[j], msg_j,
                             lctrl->ctrl_down[j], lctrl->ctrl_gain[j], lctrl->ctrl_forget[j],
                             dsts[j], C, pf.ctrl_tmp, pf.ctrl_mid, pf.ctrl_g, pf.ctrl_f,
                             pf.xq, pf.xd, nullptr, st, hp.rms_eps);
            }
            in_q = q0;
            in_k = q1;
            in_v = q2;
        }

        // Input RMSNorm + Attention Projections (Q, K, V, Rel, Sink, Gate, + dynamic conv taps on global layers)
        if (is_swa && !has_loop_msg) {
            const bool need_f32 = (L.wq.type == T_F32 || L.wk.type == T_F32 || L.wv.type == T_F32 ||
                                   L.attn_rel.type == T_F32 || L.attn_sink_proj.type == T_F32 ||
                                   L.wqkv_gate.type == T_F32);
            rms_norm_quant(in_q, L.attn_norm, need_f32 ? pf.norm_f32 : nullptr,
                           pf.xq, pf.xd, nullptr, C, N_EMB, hp.rms_eps, st);
            dense_matmul(L.wq,             pf.norm_f32, pf.xq, pf.xd, nullptr, pf.q_buf,    C, st);
            dense_matmul(L.wk,             pf.norm_f32, pf.xq, pf.xd, nullptr, pf.k_buf,    C, st);
            dense_matmul(L.wv,             pf.norm_f32, pf.xq, pf.xd, nullptr, pf.v_buf,    C, st);
            dense_matmul(L.attn_rel,       pf.norm_f32, pf.xq, pf.xd, nullptr, pf.rel_buf,  C, st);
            dense_matmul(L.attn_sink_proj, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.sink_buf, C, st);
            dense_matmul(L.wqkv_gate,      pf.norm_f32, pf.xq, pf.xd, nullptr, pf.gate_buf, C, st);
        } else {
            const float* q_nw = is_swa ? L.attn_norm : L.attn_q_inp_norm;
            const float* k_nw = is_swa ? L.attn_norm : L.attn_k_inp_norm;
            const float* v_nw = is_swa ? L.attn_norm : L.attn_v_inp_norm;

            // Q stream
            {
                const bool need_f32 = (L.wq.type == T_F32 || L.attn_rel.type == T_F32 ||
                                       L.attn_sink_proj.type == T_F32 || L.wqkv_gate.type == T_F32);
                rms_norm_quant(in_q, q_nw, need_f32 ? pf.norm_f32 : nullptr,
                               pf.xq, pf.xd, nullptr, C, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wq,             pf.norm_f32, pf.xq, pf.xd, nullptr, pf.q_buf,    C, st);
                dense_matmul(L.attn_rel,       pf.norm_f32, pf.xq, pf.xd, nullptr, pf.rel_buf,  C, st);
                dense_matmul(L.attn_sink_proj, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.sink_buf, C, st);
                dense_matmul(L.wqkv_gate,      pf.norm_f32, pf.xq, pf.xd, nullptr, pf.gate_buf, C, st);
            }
            // K stream
            {
                const bool need_f32 = (L.wk.type == T_F32 || (!is_swa && L.attn_k_conv_proj.type == T_F32));
                rms_norm_quant(in_k, k_nw, need_f32 ? pf.norm_f32 : nullptr,
                               pf.xq, pf.xd, nullptr, C, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wk, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.k_buf, C, st);
                if (!is_swa) {
                    dense_matmul(L.attn_k_conv_proj, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.conv_dyn_k, C, st);
                }
            }
            // V stream
            {
                const bool need_f32 = (L.wv.type == T_F32 || (!is_swa && L.attn_v_conv_proj.type == T_F32));
                rms_norm_quant(in_v, v_nw, need_f32 ? pf.norm_f32 : nullptr,
                               pf.xq, pf.xd, nullptr, C, N_EMB, hp.rms_eps, st);
                dense_matmul(L.wv, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.v_buf, C, st);
                if (!is_swa) {
                    dense_matmul(L.attn_v_conv_proj, pf.norm_f32, pf.xq, pf.xd, nullptr, pf.conv_dyn_v, C, st);
                }
            }
        }

        // Recurrent short-conv pointers for virtual slot vslot
        float* conv_slot = W.conv_state + (size_t) vslot * CardWork::CONV_CH_CARD * CardWork::CONV_HIST_LEN;
        float* conv_k    = conv_slot;
        float* conv_v    = conv_slot + (size_t) KV_DIM_CARD * CardWork::CONV_HIST_LEN;
        float* conv_ap   = conv_slot + (size_t) (2 * KV_DIM_CARD) * CardWork::CONV_HIST_LEN;
        float* conv_fp   = conv_slot + (size_t) (2 * KV_DIM_CARD + N_EMB) * CardWork::CONV_HIST_LEN;

        // Causal 4-tap K and V short convolutions (in-place safe)
        short_conv(pf.k_buf, L.attn_k_conv, is_swa ? nullptr : pf.conv_dyn_k,
                   conv_k, nullptr, pf.k_buf, nullptr, C, KV_DIM_CARD, NKV_CARD, !is_swa, false, st);
        short_conv(pf.v_buf, L.attn_v_conv, is_swa ? nullptr : pf.conv_dyn_v,
                   conv_v, nullptr, pf.v_buf, nullptr, C, KV_DIM_CARD, NKV_CARD, !is_swa, false, st);

        // Post-conv Q/K/R L2 clipping (+ global tau scaling) & parameter-free V RMSNorm
        const float* tau_opt = is_swa ? nullptr : pf.tau_buf;
        clip_l2(pf.q_buf,   L.attn_q_clip,   hp.qk_clip,  HD,    NQ_CARD,  C, st, tau_opt);
        clip_l2(pf.k_buf,   nullptr,         hp.qk_clip,  HD,    NKV_CARD, C, st, nullptr);
        rms_norm_per_head(pf.v_buf, nullptr, pf.v_buf, C, NKV_CARD, HD, hp.rms_eps, st);
        clip_l2(pf.rel_buf, L.attn_rel_clip, hp.rel_clip, D_REL, NQ_CARD,  C, st, tau_opt);

        // Tile (build_rel_tab + kv_store + inkling_attn) in <= PF_ATTN_TILE (16) steps:
        //   1. Prevents circular SWA ring overwrite (kv_cap = SWA_WINDOW + INK_MAXT = 1040).
        //   2. Keeps rel_tab <= 1.5 MiB and L2-resident on GP104/GP102.
        const int max_sub = is_swa
            ? std::max(1, std::min(PF_ATTN_TILE, W.kv_cap[vslot] - (SWA_WINDOW - 1)))
            : PF_ATTN_TILE;
        for (int off = 0; off < C; off += max_sub) {
            const int sub = std::min(max_sub, C - off);
            build_rel_tab(pf.rel_buf + (size_t) off * REL_DIM_CARD,
                          L.attn_rel_bias,
                          pf.sink_buf + (size_t) off * NQ_CARD,
                          pf.rel_tab, sub, st, NQ_CARD);

            kv_store(pf.k_buf + (size_t) off * KV_DIM_CARD,
                     pf.v_buf + (size_t) off * KV_DIM_CARD,
                     W.kv8,
                     W.kv_k16[vslot], W.kv_v16[vslot],
                     W.kv_k8[vslot],  W.kv_v8[vslot],
                     W.kv_ks[vslot],  W.kv_vs[vslot],
                     W.kv_cap[vslot], is_swa, sub, pos0 + off, nullptr, st);

            inkling_attn(pf.q_buf + (size_t) off * Q_DIM_CARD,
                         pf.rel_tab,
                         W.kv8,
                         W.kv_k16[vslot], W.kv_v16[vslot],
                         W.kv_k8[vslot],  W.kv_v8[vslot],
                         W.kv_ks[vslot],  W.kv_vs[vslot],
                         pf.att_out + (size_t) off * Q_DIM_CARD,
                         W.kv_cap[vslot], is_swa, sub, pos0 + off, nullptr, st,
                         pf.gate_buf + (size_t) off * Q_DIM_CARD);
        }

        // Attention output projection (col-sharded) + multi-card ring AllReduce
        if (L.wo.type != T_F32) {
            quantize_split_q8(pf.att_out, pf.xq, pf.xd, nullptr, C, Q_DIM_CARD, st);
        }
        dense_matmul(L.wo, pf.att_out, pf.xq, pf.xd, nullptr, pf.bo_buf, C, st);
        pf_ring_allreduce_chunk(cm.ring, pf.bo_buf, C, W.tag_dev, 0, opts_.ring_f32, st);

        // AttnRes block boundary + attn_post_conv (+ residual add when ip % 6 != 0)
        if ((ip % ATTN_RES_BLK) == 0) {
            float* blk_dst = pf.block_bank + (size_t) n_blocks * block_stride;
            rms_norm(pf.inp_sa, nullptr, blk_dst, C, N_EMB, hp.rms_eps, st);
            ++n_blocks;
            short_conv(pf.bo_buf, L.attn_post_conv, nullptr,
                       conv_ap, nullptr, pf.ffn_inp, nullptr, C, N_EMB, 1, false, false, st);
        } else {
            short_conv(pf.bo_buf, L.attn_post_conv, nullptr,
                       conv_ap, nullptr, pf.ffn_inp, pf.inp_sa, C, N_EMB, 1, false, true, st);
        }

        // MoE AttnRes depth mix + optional looped-core FFN control + FFN RMSNorm
        attn_res_mix(pf.block_bank, n_blocks, pf.ffn_inp, L.ffn_res_query,
                     1, pf.cur, C, st, hp.rms_eps, block_stride, block_stride);
        if (has_loop_msg) {
            const float* msg_ffn = pf.loop_msgs + (size_t) 3 * block_stride;
            loop_control(pf.cur, msg_ffn,
                         lctrl->ctrl_down[3], lctrl->ctrl_gain[3], lctrl->ctrl_forget[3],
                         pf.cur, C, pf.ctrl_tmp, pf.ctrl_mid, pf.ctrl_g, pf.ctrl_f,
                         pf.xq, pf.xd, nullptr, st, hp.rms_eps);
        }

        // FFN RMSNorm -> write norm_f32 (for F32 router) + Split-Q8 (+ int32 xsum for Q4_K/Q4_1/Q4_0 gate_up)
        const bool need_xsum_gu = (L.gate_up_exps.type == T_Q4_K ||
                                   L.gate_up_exps.type == T_Q4_1 ||
                                   L.gate_up_exps.type == T_Q4_0);
        rms_norm_quant(pf.cur, L.ffn_norm, pf.norm_f32, pf.xq, pf.xd, nullptr, C, N_EMB, hp.rms_eps, st,
                       need_xsum_gu ? pf.xsum : nullptr);

        // Router over all C tokens
        unsigned* rc_layer = W.route_cnt ? (W.route_cnt + (size_t) ip * N_EXP) : nullptr;
        moe_route(L.router, L.exp_probs_b, pf.norm_f32, pf.router_logits,
                  pf.top_ids, pf.top_w, C, hp.expert_weights_scale, st, rc_layer);

        // Update CLOCK ExpertCache once for all routed experts in this chunk if active
        if (L.gate_up_exps.ep != nullptr) {
            moe_ecache_update(cm.ecache, ip, pf.top_ids, C,
                              L.gate_up_exps.exp_stride, L.down_exps.exp_stride, st);
        }

        // Routed MoE gate_up -> SiTU -> down -> weighted sum tiled in <= PF_MOE_TILE (32) tokens
        for (int off = 0; off < C; off += PF_MOE_TILE) {
            const int sub = std::min(PF_MOE_TILE, C - off);
            const int* sub_ids = pf.top_ids + (size_t) off * TOP_K;
            const float* sub_w = pf.top_w + (size_t) off * TOP_K;
            const int8_t* sub_xq = pf.xq + (size_t) off * N_EMB;
            const float* sub_xd = pf.xd + (size_t) off * (N_EMB / 32);
            const int* sub_xsum = need_xsum_gu ? (pf.xsum + (size_t) off * (N_EMB / 32)) : nullptr;

            if (sub > 1) {
                moe_group_pairs(sub_ids, sub, W.moe_exp_cnt, W.moe_exp_pairs, st);
            }
            moe_gate_up(L.gate_up_exps, sub_ids, sub_xq, sub_xd, nullptr, pf.moe_gu, sub, st,
                        sub > 1 ? W.moe_exp_cnt : nullptr, sub > 1 ? W.moe_exp_pairs : nullptr,
                        nullptr, nullptr, sub_xsum);
            moe_situ_quant(pf.moe_gu, L.ffs, sub, hp.situ_beta, hp.situ_linear_beta,
                           pf.moe_hq, pf.moe_hd, pf.moe_hsum, st);
            moe_down_accum(L.down_exps, sub_ids, sub_w, pf.moe_hq, pf.moe_hd, pf.moe_hsum,
                           pf.moe_out, pf.bo_buf + (size_t) off * N_EMB, sub, st,
                           sub > 1 ? W.moe_exp_cnt : nullptr, sub > 1 ? W.moe_exp_pairs : nullptr);
        }

        // Multi-card ring AllReduce on MoE output + ffn_post_conv + residual add
        pf_ring_allreduce_chunk(cm.ring, pf.bo_buf, C, W.tag_dev, ring_tiles, opts_.ring_f32, st);
        short_conv(pf.bo_buf, L.ffn_post_conv, nullptr,
                   conv_fp, nullptr, pf.cur, pf.ffn_inp, C, N_EMB, 1, false, true, st);
    };

    // ---- 48 Virtual Layers (exact inkling2-loop.cpp schedule) ----
    int visit = 0;

    // 1. Prelude: phys layers 0..5 (visits 0..5)
    for (int ip = 0; ip < LOOP_START; ++ip) {
        maybe_capture_tap(visit);
        run_layer(visit, ip, false);
        ++visit;
    }

    // Save prelude state for all 3 loop passes
    pf_ck(cudaMemcpyAsync(pf.prelude, pf.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "save prelude");
    prelude_n_blocks = n_blocks;  // 1 (block_bank[0] = norm(emb))

    // 2. Looped core: hp.loop_passes (default 3, runtime 1..6) over phys layers 6..17
    for (int pass = 0; pass < hp.loop_passes; ++pass) {
        if (pass > 0) {
            // Bank of previous pass: blocks after the first core block + unnormalized pass output
            const int bank_start = prelude_n_blocks + 1;
            prev_n_blocks = n_blocks - bank_start;  // 1 (norm(out_11_prev))
            if (prev_n_blocks > 0) {
                pf_ck(cudaMemcpyAsync(pf.prev_bank,
                                      pf.block_bank + (size_t) bank_start * block_stride,
                                      (size_t) prev_n_blocks * row_bytes_f32,
                                      cudaMemcpyDeviceToDevice, st), "save prev_bank");
            }
            pf_ck(cudaMemcpyAsync(pf.prev_bank + (size_t) prev_n_blocks * block_stride,
                                  pf.cur, row_bytes_f32, cudaMemcpyDeviceToDevice, st), "save prev_out");
            pf_ck(cudaMemcpyAsync(pf.cur, pf.prelude, row_bytes_f32,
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

    // 4. Final output_norm tap (visit n_virt) when DSpark is attached
    const int n_virt = hp.n_virt();
    if (capture_taps && ds_ && (int) ds_states_.size() > c) {
        const auto& tl = ds_->target_layers();
        for (int k = 0; k < DS_NTAP; ++k) {
            if (tl[(size_t) k] == n_virt) {
                attn_res_mix(pf.block_bank, n_blocks, pf.cur, cm.output_res_query,
                             1, pf.ffn_inp, C, st, hp.rms_eps, block_stride, block_stride);
                rms_norm(pf.ffn_inp, cm.output_norm, ds_states_[(size_t) c].taps[k],
                         C, N_EMB, hp.rms_eps, st);
            }
        }
    }
}

// ============================================================================
// InklingEngine::prefill
// ============================================================================

void InklingEngine::prefill(const std::vector<int>& tokens) {
    if (tokens.empty()) return;
    if (uncommitted_) {
        throw std::runtime_error("prefill: uncommitted verify window pending; call commit() first");
    }
    const int total = (int) tokens.size();
    if (pos_ + total > opts_.max_ctx) {
        throw std::runtime_error("prefill: prompt length (" + std::to_string(pos_ + total) +
                                 ") exceeds max_ctx (" + std::to_string(opts_.max_ctx) + ")");
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Pick maximum chunk size <= min(opts_.prefill_chunk, PF_MAX_C, total) that fits free VRAM across all cards.
    int chunk_cap = std::max(1, std::min({opts_.prefill_chunk, PF_MAX_C, total}));
    size_t min_free = SIZE_MAX;
    for (int c = 0; c < NCARD; ++c) {
        pf_ck(cudaSetDevice(cards_[(size_t) c].dev), "prefill meminfo setdev");
        size_t f = 0, tot = 0;
        pf_ck(cudaMemGetInfo(&f, &tot), "prefill cudaMemGetInfo");
        min_free = std::min(min_free, f);
    }
    constexpr size_t kVramHeadroom = 64ull << 20;  // Keep >= 64 MiB free headroom
    while (chunk_cap > 16 && (PrefillArena::bytes_for(chunk_cap) + kVramHeadroom) > min_free) {
        chunk_cap = std::max(16, chunk_cap / 2);
    }

    // Allocate temporary RAII prefill scratch arenas on all cards (freed automatically on return).
    std::vector<std::unique_ptr<PrefillArena>> arenas;
    arenas.reserve(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        auto a = std::make_unique<PrefillArena>();
        a->allocate(cards_[(size_t) c].dev, chunk_cap);
        arenas.push_back(std::move(a));
    }
    ActiveArenasGuard guard(this, &arenas);

    // Pinned host staging buffer for chunk embeddings [chunk_cap, N_EMB]
    float* host_emb = nullptr;
    pf_ck(cudaHostAlloc(&host_emb, (size_t) chunk_cap * N_EMB * sizeof(float), cudaHostAllocPortable),
          "prefill host_emb alloc");
    struct HostEmbGuard {
        float* p;
        ~HostEmbGuard() { if (p) cudaFreeHost(p); }
    } host_guard{host_emb};

    const bool capture_taps = (ds_ != nullptr && !ds_states_.empty());
    std::vector<cudaStream_t> streams(NCARD);
    for (int c = 0; c < NCARD; ++c) streams[(size_t) c] = cards_[(size_t) c].st;

    const int n_virt = m_.hp().n_virt();
    for (int off = 0; off < total; off += chunk_cap) {
        maybe_clear_rings((unsigned) n_virt + 4u);
        const int C = std::min(chunk_cap, total - off);
        const int chunk_pos0 = pos_;

        // Host embedding lookup + tok_norm (0 MiB VRAM)
        for (int r = 0; r < C; ++r) {
            m_.embed_token(tokens[(size_t) (off + r)], host_emb + (size_t) r * N_EMB);
        }

        // Sync ring tag base across all cards before launching chunk
        if constexpr (NCARD > 1) {
            const unsigned base_tag = tag_;
            for (int c = 0; c < NCARD; ++c) {
                pf_ck(cudaSetDevice(cards_[(size_t) c].dev), "prefill tag setdev");
                pf_ck(cudaMemcpyAsync(cards_[(size_t) c].tag_dev, &base_tag, sizeof(unsigned),
                                      cudaMemcpyHostToDevice, cards_[(size_t) c].st), "prefill upload tag");
            }
        }

        if constexpr (NCARD == 1) {
            launch_card_prefill_chunk(0, chunk_pos0, C, host_emb, capture_taps);
        } else {
            std::vector<std::exception_ptr> errs(NCARD, nullptr);
            std::vector<std::thread> ths;
            ths.reserve(NCARD);
            for (int c = 0; c < NCARD; ++c) {
                ths.emplace_back([&, c]() {
                    try {
                        launch_card_prefill_chunk(c, chunk_pos0, C, host_emb, capture_taps);
                    } catch (...) {
                        errs[(size_t) c] = std::current_exception();
                    }
                });
            }
            for (auto& th : ths) th.join();
            for (auto& e : errs) {
                if (e) std::rethrow_exception(e);
            }
        }

        // Inject captured chunk taps into DSpark KV cache & f_rnn_ring before next chunk overwrites taps!
        if (capture_taps) {
            ds_->inject(m_, ds_states_, streams, chunk_pos0, C);
        }

        for (int c = 0; c < NCARD; ++c) {
            pf_ck(cudaSetDevice(cards_[(size_t) c].dev), "prefill sync setdev");
            pf_ck(cudaStreamSynchronize(cards_[(size_t) c].st), "prefill stream sync");
        }

        if constexpr (NCARD > 1) {
            tag_ += (unsigned) n_virt + 1u;
            check_ring_errors();
        }

        pos_ += C;
        max_written_pos_ = std::max(max_written_pos_, pos_);
    }

    last_prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

}  // namespace ink
