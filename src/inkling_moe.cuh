// inkling_moe.cuh — Pure-Pascal sm_61 MoE kernels for Inkling-2-Mini.
// Features:
//   - Exact F32 router + unbiased sigmoid top-8 weights + optional biased selection (exp_probs_b) + scale=8.0
//   - CUDA-Graph-safe CLOCK ExpertCache touch + UVA DMA copy kernel (when L.gate_up_exps.ep != nullptr)
//   - Routed gate_up GEMV/GEMM for N_EMB=2304 (9*256 = 72*32):
//       * Split-Q8S (4 x 512 int4 steps + exact 256-weight tail)
//       * Raw Q6_K (LPR=4, 64 rows/block, exact 9 groups/lane, zero idle lanes)
//       * Raw Q4_K (LPR=4, 64 rows/block, exact 9 groups/lane in 2 passes 5+4, zero idle lanes)
//   - Fused SiTU -> Split-Q8 activation quantizer (writes moe_hq, moe_hd, exact int32 moe_hsum)
//   - Routed down GEMV/GEMM for ffs in {1152, 576, 288, 160, 128} (Split-Q8S, Split-Q4_0, Split-Q4_1)
//     + deterministic weighted top-8 accumulation into bo_buf[T, N_EMB]
// Strictly sm_61 ONLY: zero sm_70+, zero WMMA, zero FP16x2 arithmetic, <= 48 KB SMEM, 0 B spills.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "inkling_kernels.cuh"
#include "model.hpp"
#include "platform.hpp"
#include "sm61_ops.cuh"

namespace ink {

constexpr int MOE_GRP_STRIDE = 32;  // Max tokens per MoE tile (covers INK_MAXT=16 and PF_MOE_TILE=32)

namespace detail {

// -----------------------------------------------------------------------------
// 1. MoE Router: F32 logits + Sigmoid Top-8 Selection (unbiased weights, optional bias)
// -----------------------------------------------------------------------------
template <int TB>
static __global__ void __launch_bounds__(256) k_moe_router_logits(
    const float* __restrict__ router, const float* __restrict__ x,
    float* __restrict__ logits, int T) {
    static_assert(N_EMB == 2304 && (N_EMB % 4) == 0, "N_EMB must be divisible by 4");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int exp_id = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * TB;
    if (exp_id >= N_EXP || t0 >= T) return;

    const int nt = min(TB, T - t0);
    const float4* w4 = reinterpret_cast<const float4*>(router + (size_t) exp_id * N_EMB);

    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;

    constexpr int N4 = N_EMB / 4;  // 576 = 18 * 32 exact!
    for (int c = lane; c < N4; c += 32) {
        const float4 wv = __ldg(w4 + c);
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const float4 xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + tt) * N_EMB)[c];
            acc[tt] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[tt]))));
        }
    }

#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        const float v = warp_sum(acc[tt]);
        if (lane == 0) logits[(size_t) (t0 + tt) * N_EXP + exp_id] = v;
    }
}

template <bool HAS_BIAS, bool COUNT_ROUTES>
static __global__ void __launch_bounds__(256) k_moe_topk_sigmoid(
    const float* __restrict__ logits, const float* __restrict__ exp_probs_b,
    int* __restrict__ top_ids, float* __restrict__ top_w,
    unsigned* __restrict__ route_cnt, float weights_scale, int T) {
    static_assert(N_EXP == 128 && TOP_K == 8, "Inkling-2 MoE routing geometry (128 experts, top-8)");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= T) return;

    const float* lt = logits + (size_t) t * N_EXP;
    float p[4], s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + 32 * i;
        const float lval = lt[e];
        const float prob = 1.0f / (1.0f + expf(-lval));
        p[i] = prob;
        s[i] = HAS_BIAS ? (prob + __ldg(exp_probs_b + e)) : prob;
    }

    unsigned taken = 0u;
    float my_w = 0.0f;
    int my_id = 0;
    float w_sum = 0.0f;

#pragma unroll 1
    for (int k = 0; k < TOP_K; ++k) {
        float bs = -INFINITY;
        float bp = 0.0f;
        int bi = N_EXP;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = lane + 32 * i;
            if (!((taken >> i) & 1u) && (s[i] > bs || (s[i] == bs && e < bi))) {
                bs = s[i];
                bp = p[i];
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (os > bs || (os == bs && oi < bi)) {
                bs = os;
                bp = op;
                bi = oi;
            }
        }
        if ((bi & 31) == lane) taken |= (1u << (bi >> 5));
        w_sum += bp;
        if (lane == k) {
            my_w = bp;
            my_id = bi;
        }
    }

    if (lane < TOP_K) {
        top_ids[(size_t) t * TOP_K + lane] = my_id;
        top_w[(size_t) t * TOP_K + lane] = (my_w / (w_sum + 1e-20f)) * weights_scale;
        if constexpr (COUNT_ROUTES) {
            atomicAdd(&route_cnt[my_id], 1u);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Loop-Aware CLOCK ExpertCache Touch + Parallel Multi-CTA Cold-Expert UVA DMA
// -----------------------------------------------------------------------------
// Looped-core physical layers [6..17] run 3x per token (75% of all virtual layers), so they
// receive ref=3 (3 CLOCK sweeps before eviction) vs ref=1 for prelude/epilogue [0..5, 18..23].
static constexpr unsigned char EC_PIN_REF = 255u;

__device__ __forceinline__ int ecache_plan_clock_t0(
    const ExpertCache& ec, int phys_layer, const unsigned* seen,
    int* uniq_exp, int* out_miss_idx, int* out_miss_slot) {
    const int base = phys_layer * N_EXP;
    const unsigned char init_ref = (phys_layer >= LOOP_START && phys_layer < LOOP_END) ? 3u : 1u;
    int ucnt = 0;
    for (int w = 0; w < (N_EXP / 32); ++w) {
        unsigned mask = seen[w];
        while (mask) {
            const int bit = __ffs(mask) - 1;
            mask &= (mask - 1u);
            uniq_exp[ucnt++] = w * 32 + bit;
        }
    }

    // Pass 1: pin all currently resident hits (EC_PIN_REF) so this batch cannot evict itself
    for (int i = 0; i < ucnt; ++i) {
        const int idx = base + uniq_exp[i];
        const int s = ec.slot_of[idx];
        if (s >= 0) ec.ref[s] = EC_PIN_REF;
    }

    // Pass 2: multi-level CLOCK eviction (up to 4 sweeps to decrement ref=3 -> 2 -> 1 -> 0)
    int hand = ec.hand[0];
    if (hand < 0 || hand >= ec.n_slots) hand = 0;
    int mcnt = 0;

    for (int i = 0; i < ucnt; ++i) {
        const int idx = base + uniq_exp[i];
        if (ec.slot_of[idx] >= 0) continue;

        int victim = -1;
        const int max_scan = 4 * ec.n_slots;
        for (int step = 0; step < max_scan; ++step) {
            const unsigned char r = ec.ref[hand];
            if (r == 0u) {
                victim = hand;
                hand = (hand + 1 == ec.n_slots) ? 0 : (hand + 1);
                break;
            }
            if (r != EC_PIN_REF) ec.ref[hand] = (unsigned char) (r - 1u);
            hand = (hand + 1 == ec.n_slots) ? 0 : (hand + 1);
        }
        if (victim < 0) {
            // All slots pinned by current batch; leave expert pointing at UVA host_gu/host_dn safely
            continue;
        }
        const int old = ec.owner[victim];
        if (old >= 0) {
            ec.slot_of[old] = -1;
            ec.ep_gu[old] = ec.host_gu[old];
            ec.ep_dn[old] = ec.host_dn[old];
        }
        ec.owner[victim] = idx;
        ec.slot_of[idx] = victim;
        ec.ref[victim] = EC_PIN_REF;
        out_miss_idx[mcnt] = idx;
        out_miss_slot[mcnt] = victim;
        ++mcnt;
    }

    ec.hand[0] = hand;

    // Pass 3: release batch pin to loop-aware retention weight (3 for loop-core 6..17, 1 otherwise)
    for (int i = 0; i < ucnt; ++i) {
        const int s = ec.slot_of[base + uniq_exp[i]];
        if (s >= 0) ec.ref[s] = init_ref;
    }
    return mcnt;
}

// Stage 1 (2-stage parallel path): plan CLOCK evictions into ec.miss_idx / ec.miss_slot / ec.miss_cnt.
static __global__ void __launch_bounds__(256) k_moe_ecache_plan(
    ExpertCache ec, int phys_layer, const int* __restrict__ top_ids, int n_pairs) {
    __shared__ unsigned seen[N_EXP / 32];
    __shared__ int uniq_exp[N_EXP];
    static_assert((sizeof(seen) + sizeof(uniq_exp)) <= 49152, "k_moe_ecache_plan SMEM <= 48 KB");

    const int tid = threadIdx.x;
    if (tid < (N_EXP / 32)) seen[tid] = 0u;
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < N_EXP) atomicOr(&seen[e >> 5], 1u << (e & 31));
    }
    __syncthreads();

    if (tid == 0) {
        ec.miss_cnt[0] = ecache_plan_clock_t0(ec, phys_layer, seen, uniq_exp, ec.miss_idx, ec.miss_slot);
    }
}

// Stage 2 (2-stage parallel path): multi-CTA parallel 16-byte UVA host -> VRAM copy across up to 32 SMs.
// Instant no-op (< 2 us) when *ec.miss_cnt == 0; saturates PCIe 3.0 x16 read queues on multi-expert misses.
static __global__ void __launch_bounds__(256) k_moe_ecache_copy(
    ExpertCache ec, size_t gu_bytes, size_t dn_bytes) {
    const int mcnt = ec.miss_cnt[0];
    if ((int) blockIdx.x >= mcnt) return;

    const int tid = threadIdx.x;
    const size_t gu_v16 = gu_bytes >> 4;
    const size_t dn_v16 = dn_bytes >> 4;

    for (int m = (int) blockIdx.x; m < mcnt; m += (int) gridDim.x) {
        const int idx = ec.miss_idx[m];
        const int slot = ec.miss_slot[m];
        const char* src_gu = ec.host_gu[idx];
        const char* src_dn = ec.host_dn[idx];
        char* dst_gu = ec.vram_pool + (size_t) slot * ec.slot_bytes;
        char* dst_dn = dst_gu + ec.dn_off;

        const uint4* sg4 = reinterpret_cast<const uint4*>(src_gu);
        uint4* dg4 = reinterpret_cast<uint4*>(dst_gu);
        for (size_t k = (size_t) tid; k < gu_v16; k += 256) dg4[k] = sg4[k];
        for (size_t b = (gu_v16 << 4) + (size_t) tid; b < gu_bytes; b += 256) dst_gu[b] = src_gu[b];

        const uint4* sd4 = reinterpret_cast<const uint4*>(src_dn);
        uint4* dd4 = reinterpret_cast<uint4*>(dst_dn);
        for (size_t k = (size_t) tid; k < dn_v16; k += 256) dd4[k] = sd4[k];
        for (size_t b = (dn_v16 << 4) + (size_t) tid; b < dn_bytes; b += 256) dst_dn[b] = src_dn[b];

        __syncthreads();
        if (tid == 0) {
            ec.ep_gu[idx] = dst_gu;
            ec.ep_dn[idx] = dst_dn;
        }
        __syncthreads();
    }
}

// Single-CTA combined fallback (used when ec.miss_cnt == nullptr or INK_COLD_DMA_MULTI_CTA=0).
static __global__ void __launch_bounds__(256) k_moe_ecache_update(
    ExpertCache ec, int phys_layer, const int* __restrict__ top_ids,
    int n_pairs, size_t gu_bytes, size_t dn_bytes) {
    __shared__ unsigned seen[N_EXP / 32];
    __shared__ int uniq_exp[N_EXP];
    __shared__ int miss_idx[N_EXP];
    __shared__ int miss_slot[N_EXP];
    __shared__ int n_miss;
    static_assert((sizeof(seen) + sizeof(uniq_exp) + sizeof(miss_idx) + sizeof(miss_slot) + 4) <= 49152,
                  "k_moe_ecache_update SMEM <= 48 KB");

    const int tid = threadIdx.x;
    if (tid < (N_EXP / 32)) seen[tid] = 0u;
    if (tid == 0) n_miss = 0;
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < N_EXP) {
            atomicOr(&seen[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    if (tid == 0) {
        n_miss = ecache_plan_clock_t0(ec, phys_layer, seen, uniq_exp, miss_idx, miss_slot);
    }
    __syncthreads();

    // Cooperative 16-byte vectorized UVA host -> VRAM copy for each missed expert
    const int mcnt = n_miss;
    const size_t gu_v16 = gu_bytes >> 4;
    const size_t dn_v16 = dn_bytes >> 4;
    for (int m = 0; m < mcnt; ++m) {
        const int idx = miss_idx[m];
        const int slot = miss_slot[m];
        const char* src_gu = ec.host_gu[idx];
        const char* src_dn = ec.host_dn[idx];
        char* dst_gu = ec.vram_pool + (size_t) slot * ec.slot_bytes;
        char* dst_dn = dst_gu + ec.dn_off;

        const uint4* sg4 = reinterpret_cast<const uint4*>(src_gu);
        uint4* dg4 = reinterpret_cast<uint4*>(dst_gu);
        for (size_t k = (size_t) tid; k < gu_v16; k += 256) dg4[k] = sg4[k];
        for (size_t b = (gu_v16 << 4) + (size_t) tid; b < gu_bytes; b += 256) dst_gu[b] = src_gu[b];

        const uint4* sd4 = reinterpret_cast<const uint4*>(src_dn);
        uint4* dd4 = reinterpret_cast<uint4*>(dst_dn);
        for (size_t k = (size_t) tid; k < dn_v16; k += 256) dd4[k] = sd4[k];
        for (size_t b = (dn_v16 << 4) + (size_t) tid; b < dn_bytes; b += 256) dst_dn[b] = src_dn[b];
    }
    __syncthreads();

    // Publish VRAM pointers ONLY after copies finish
    if (tid < mcnt) {
        const int idx = miss_idx[tid];
        const int slot = miss_slot[tid];
        char* dst_gu = ec.vram_pool + (size_t) slot * ec.slot_bytes;
        ec.ep_gu[idx] = dst_gu;
        ec.ep_dn[idx] = dst_gu + ec.dn_off;
    }
}

// -----------------------------------------------------------------------------
// 3. Routed gate_up GEMV/GEMM for N_EMB = 2304 (9 * 256 = 72 * 32)
// -----------------------------------------------------------------------------
__device__ __forceinline__ const char* moe_exp_base(const char* p, const char* const* ep,
                                                    size_t exp_stride, int exp_id) {
    return ep ? ep[exp_id] : (p + (size_t) exp_id * exp_stride);
}

// (3a) Split-Q8S gate_up: 4 x 512 int4 steps + exact 256-weight tail!
static __global__ void __launch_bounds__(256) k_moe_gu_q8s(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int n_out, const int* __restrict__ top_ids,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    static_assert(N_EMB == 2304, "Inkling-2 N_EMB = 4*512 + 256");
    constexpr int NB = N_EMB / 32;  // 72
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int pair = blockIdx.y;
    if (row >= n_out) return;

    const int t = pair / TOP_K;
    const int exp_id = top_ids[pair];
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * N_EMB;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) n_out * N_EMB) + (size_t) row * NB;

    const int8_t* xqt = xq + (size_t) t * N_EMB;
    const float* xdt = xd + (size_t) t * NB;

    float acc = 0.0f;

    // 4 full 512-weight steps (columns 0..2047)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = k * 512 + lane * 16;
        const int b = c >> 5;
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
        const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
        const int4 av = *reinterpret_cast<const int4*>(xqt + c);
        const float da = xdt[b];
        int s = __dp4a(wv.x, av.x, 0);
        s = __dp4a(wv.y, av.y, s);
        s = __dp4a(wv.z, av.z, s);
        s = __dp4a(wv.w, av.w, s);
        acc = fmaf(dw * da, (float) s, acc);
    }

    // Exact 256-weight tail (columns 2048..2303: lanes 0..15)
    if (lane < 16) {
        const int c = 2048 + lane * 16;
        const int b = c >> 5;
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
        const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
        const int4 av = *reinterpret_cast<const int4*>(xqt + c);
        const float da = xdt[b];
        int s = __dp4a(wv.x, av.x, 0);
        s = __dp4a(wv.y, av.y, s);
        s = __dp4a(wv.z, av.z, s);
        s = __dp4a(wv.w, av.w, s);
        acc = fmaf(dw * da, (float) s, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0) moe_gu[(size_t) pair * n_out + row] = acc;
}

// (3b) Raw Q6_K gate_up: LPR = 4 (64 rows/block, exact 2304 / 64 / 4 = 9 groups/lane, zero idle lanes!)
template <bool USE_Q81>
static __global__ void __launch_bounds__(256) k_moe_gu_q6k(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ top_ids,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    static_assert(N_EMB == 2304, "Q6_K gate_up requires N_EMB = 9 * 256");
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;  // 64
    constexpr int NBLK = N_EMB / 256;        // 9 exact groups per lane!
    constexpr int NB32 = N_EMB / 32;         // 72

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    const int pair = blockIdx.y;
    if (row >= n_out) return;

    const int t = pair / TOP_K;
    const int exp_id = top_ids[pair];
    const char* wrow = moe_exp_base(w_p, w_ep, exp_stride, exp_id) + (size_t) row * row_bytes;

    const int h = (lane4 >> 1) & 1;  // 128-weight half
    const int is = lane4 & 1;        // 16-weight sub-half
    float acc = 0.0f;

#pragma unroll 1
    for (int b = 0; b < NBLK; ++b) {
        const char* blk = wrow + (size_t) b * 210;
        const char* ql0_p = blk + 64 * h + 16 * is;
        const char* ql1_p = blk + 64 * h + 32 + 16 * is;
        const char* qh_p  = blk + 128 + 32 * h + 16 * is;
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + is);

        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const float sc0 = (float) __ldg(sc_p + 0);
        const float sc1 = (float) __ldg(sc_p + 2);
        const float sc2 = (float) __ldg(sc_p + 4);
        const float sc3 = (float) __ldg(sc_p + 6);

        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float d8_0, d8_1, d8_2, d8_3;
        const int q8_base = b * 8 + h * 4;

        if constexpr (USE_Q81) {
            const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
            const int aoff = is * 4;
            const int* a0 = reinterpret_cast<const int*>(yb[0].qs) + aoff;
            const int* a1 = reinterpret_cast<const int*>(yb[1].qs) + aoff;
            const int* a2 = reinterpret_cast<const int*>(yb[2].qs) + aoff;
            const int* a3 = reinterpret_cast<const int*>(yb[3].qs) + aoff;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const unsigned vl0 = q6k_u32(ql0_p + 4 * w);
                const unsigned vl1 = q6k_u32(ql1_p + 4 * w);
                const unsigned vh  = q6k_u32(qh_p  + 4 * w);
                d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), a0[w], d0);
                d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)), a1[w], d1);
                d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), a2[w], d2);
                d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)), a3[w], d3);
            }
            d8_0 = __half2float(__ushort_as_half(yb[0].d));
            d8_1 = __half2float(__ushort_as_half(yb[1].d));
            d8_2 = __half2float(__ushort_as_half(yb[2].d));
            d8_3 = __half2float(__ushort_as_half(yb[3].d));
        } else {
            const int8_t* xqt = xq + (size_t) t * N_EMB + b * 256 + h * 128 + is * 16;
            const int4 a0 = *reinterpret_cast<const int4*>(xqt + 0);
            const int4 a1 = *reinterpret_cast<const int4*>(xqt + 32);
            const int4 a2 = *reinterpret_cast<const int4*>(xqt + 64);
            const int4 a3 = *reinterpret_cast<const int4*>(xqt + 96);
            auto step_w = [&](int w, int x0, int x1, int x2, int x3) {
                const unsigned vl0 = q6k_u32(ql0_p + 4 * w);
                const unsigned vl1 = q6k_u32(ql1_p + 4 * w);
                const unsigned vh  = q6k_u32(qh_p  + 4 * w);
                d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), x0, d0);
                d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)), x1, d1);
                d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), x2, d2);
                d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)), x3, d3);
            };
            step_w(0, a0.x, a1.x, a2.x, a3.x);
            step_w(1, a0.y, a1.y, a2.y, a3.y);
            step_w(2, a0.z, a1.z, a2.z, a3.z);
            step_w(3, a0.w, a1.w, a2.w, a3.w);
            const float* xdt = xd + (size_t) t * NB32 + q8_base;
            d8_0 = xdt[0];
            d8_1 = xdt[1];
            d8_2 = xdt[2];
            d8_3 = xdt[3];
        }

        const float sum_g = fmaf(d8_0 * sc0, (float) d0,
                            fmaf(d8_1 * sc1, (float) d1,
                            fmaf(d8_2 * sc2, (float) d2, (d8_3 * sc3) * (float) d3)));
        acc = fmaf(d, sum_g, acc);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane4 == 0) moe_gu[(size_t) pair * n_out + row] = acc;
}

// Q4_K 6-bit scale/min unpack helpers (exact GGML get_scale_min_k4)
__device__ __forceinline__ unsigned q4k_sbyte(const uint4& h, int k) {
    const unsigned word = (k < 4) ? h.y : ((k < 8) ? h.z : h.w);
    return (word >> (8 * (k & 3))) & 0xFFu;
}

__device__ __forceinline__ void q4k_scale_min(const uint4& h, int j, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (q4k_sbyte(h, j) & 63u);
        m  = (float) (q4k_sbyte(h, j + 4) & 63u);
    } else {
        sc = (float) ((q4k_sbyte(h, j + 4) & 0xFu) | ((q4k_sbyte(h, j - 4) >> 6) << 4));
        m  = (float) ((q4k_sbyte(h, j + 4) >> 4)   | ((q4k_sbyte(h, j)     >> 6) << 4));
    }
}

template <bool USE_Q81, bool HAS_XSUM>
__device__ __forceinline__ float q4k_group_dot_one(
    const char* blk, int jg, int b, int t,
    const BlockQ8_1* xq81, const int8_t* xq, const float* xd, const int* xsum) {
    constexpr int NB32 = N_EMB / 32;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
    const uint4 q0  = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
    const uint4 q1  = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));

    const float d    = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
    float sc0, m0, sc1, m1;
    q4k_scale_min(hdr, 2 * jg, sc0, m0);
    q4k_scale_min(hdr, 2 * jg + 1, sc1, m1);

    int dl = 0, dh = 0;
    float d8l, d8h, suml, sumh;
    const int q8_base = b * 8 + jg * 2;

    if constexpr (USE_Q81) {
        int sl = 0, sh = 0;
        const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
        const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
        const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
        auto step4 = [&](unsigned q, int al, int ah) {
            dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
            dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
            sl = __dp4a(0x01010101, al, sl);
            sh = __dp4a(0x01010101, ah, sh);
        };
        step4(q0.x, a0[0], a1[0]);
        step4(q0.y, a0[1], a1[1]);
        step4(q0.z, a0[2], a1[2]);
        step4(q0.w, a0[3], a1[3]);
        step4(q1.x, a0[4], a1[4]);
        step4(q1.y, a0[5], a1[5]);
        step4(q1.z, a0[6], a1[6]);
        step4(q1.w, a0[7], a1[7]);
        d8l  = __half2float(__ushort_as_half(yb[0].d));
        d8h  = __half2float(__ushort_as_half(yb[1].d));
        suml = d8l * (float) sl;
        sumh = d8h * (float) sh;
    } else {
        int sl = 0, sh = 0;
        const int8_t* xqt = xq + (size_t) t * N_EMB + b * 256 + jg * 64;
        const int4 al0 = *reinterpret_cast<const int4*>(xqt + 0);
        const int4 al1 = *reinterpret_cast<const int4*>(xqt + 16);
        const int4 ah0 = *reinterpret_cast<const int4*>(xqt + 32);
        const int4 ah1 = *reinterpret_cast<const int4*>(xqt + 48);
        auto step4 = [&](unsigned q, int al, int ah) {
            dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
            dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
            if constexpr (!HAS_XSUM) {
                sl = __dp4a(0x01010101, al, sl);
                sh = __dp4a(0x01010101, ah, sh);
            }
        };
        step4(q0.x, al0.x, ah0.x);
        step4(q0.y, al0.y, ah0.y);
        step4(q0.z, al0.z, ah0.z);
        step4(q0.w, al0.w, ah0.w);
        step4(q1.x, al1.x, ah1.x);
        step4(q1.y, al1.y, ah1.y);
        step4(q1.z, al1.z, ah1.z);
        step4(q1.w, al1.w, ah1.w);
        const float* xdt = xd + (size_t) t * NB32 + q8_base;
        d8l = xdt[0];
        d8h = xdt[1];
        if constexpr (HAS_XSUM) {
            const int* xst = xsum + (size_t) t * NB32 + q8_base;
            suml = d8l * (float) xst[0];
            sumh = d8h * (float) xst[1];
        } else {
            suml = d8l * (float) sl;
            sumh = d8h * (float) sh;
        }
    }

    return d * fmaf(d8l * sc0, (float) dl, (d8h * sc1) * (float) dh)
         - dmin * fmaf(m0, suml, m1 * sumh);
}

// (3c) Raw Q4_K gate_up: LPR = 4 (64 rows/block, exact 2304 / 64 / 4 = 9 groups/lane in 2 passes 5 + 4!)
template <bool USE_Q81, bool HAS_XSUM>
static __global__ void __launch_bounds__(256) k_moe_gu_q4k(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ top_ids,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const int* __restrict__ xsum, float* __restrict__ moe_gu) {
    static_assert(N_EMB == 2304, "Q4_K gate_up requires N_EMB = 9 * 256");
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;  // 64

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    const int pair = blockIdx.y;
    if (row >= n_out) return;

    const int t = pair / TOP_K;
    const int exp_id = top_ids[pair];
    const char* wrow = moe_exp_base(w_p, w_ep, exp_stride, exp_id) + (size_t) row * row_bytes;

    float acc = 0.0f;
    // Pass 1: blocks 0..4 (5 groups)
#pragma unroll 1
    for (int b = 0; b < 5; ++b) {
        acc += q4k_group_dot_one<USE_Q81, HAS_XSUM>(wrow + (size_t) b * 144, lane4, b, t, xq81, xq, xd, xsum);
    }
    asm volatile("" ::: "memory");
    // Pass 2: blocks 5..8 (4 groups)
#pragma unroll 1
    for (int b = 5; b < 9; ++b) {
        acc += q4k_group_dot_one<USE_Q81, HAS_XSUM>(wrow + (size_t) b * 144, lane4, b, t, xq81, xq, xd, xsum);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane4 == 0) moe_gu[(size_t) pair * n_out + row] = acc;
}

// (3d) Split-Q4_0 / Split-Q4_1 gate_up: 8 lanes/row (32 rows/block), NB=72 = 8*9 exact 0 tail waste!
template <bool IS_Q4_1, bool HAS_XSUM>
static __global__ void __launch_bounds__(256) k_moe_gu_q4s(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int n_out, const int* __restrict__ top_ids,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ xsum,
    float* __restrict__ moe_gu) {
    static_assert(N_EMB == 2304, "Q4S gate_up requires N_EMB = 72 * 32 = 8 * 9 * 32");
    constexpr int NB = N_EMB / 32;            // 72
    constexpr int ROW_QBYTES = N_EMB / 2;     // 1152 (exact 16B aligned)
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    const int pair = blockIdx.y;
    if (row >= n_out) return;

    const int t = pair / TOP_K;
    const int exp_id = top_ids[pair];
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);

    const uint8_t* wqs = reinterpret_cast<const uint8_t*>(we) + (size_t) row * ROW_QBYTES;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(we + (size_t) n_out * ROW_QBYTES);
    const uint16_t* wd = wd_base + (size_t) row * NB;
    const uint16_t* wm = IS_Q4_1 ? (wd_base + (size_t) n_out * NB + (size_t) row * NB) : nullptr;

    const int8_t* xqt = xq + (size_t) t * N_EMB;
    const float* xdt = xd + (size_t) t * NB;
    const int* xst = HAS_XSUM ? (xsum + (size_t) t * NB) : nullptr;

    float acc = 0.0f;
#pragma unroll 1
    for (int b = lane8; b < NB; b += 8) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(wqs + (size_t) b * 16));
        const int4 al = *reinterpret_cast<const int4*>(xqt + b * 32);
        const int4 ah = *reinterpret_cast<const int4*>(xqt + b * 32 + 16);

        int s = __dp4a((int) (qv.x & 0x0F0F0F0Fu), al.x, 0);
        s = __dp4a((int) (qv.y & 0x0F0F0F0Fu), al.y, s);
        s = __dp4a((int) (qv.z & 0x0F0F0F0Fu), al.z, s);
        s = __dp4a((int) (qv.w & 0x0F0F0F0Fu), al.w, s);
        s = __dp4a((int) ((qv.x >> 4) & 0x0F0F0F0Fu), ah.x, s);
        s = __dp4a((int) ((qv.y >> 4) & 0x0F0F0F0Fu), ah.y, s);
        s = __dp4a((int) ((qv.z >> 4) & 0x0F0F0F0Fu), ah.z, s);
        s = __dp4a((int) ((qv.w >> 4) & 0x0F0F0F0Fu), ah.w, s);

        int asum;
        if constexpr (HAS_XSUM) {
            asum = xst[b];
        } else {
            asum = __dp4a(0x01010101, al.x, 0);
            asum = __dp4a(0x01010101, al.y, asum);
            asum = __dp4a(0x01010101, al.z, asum);
            asum = __dp4a(0x01010101, al.w, asum);
            asum = __dp4a(0x01010101, ah.x, asum);
            asum = __dp4a(0x01010101, ah.y, asum);
            asum = __dp4a(0x01010101, ah.z, asum);
            asum = __dp4a(0x01010101, ah.w, asum);
        }

        const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
        const float da = xdt[b];
        if constexpr (IS_Q4_1) {
            const float mw = __half2float(__ushort_as_half(__ldg(wm + b)));
            acc = fmaf(dw * da, (float) s, fmaf(mw * da, (float) asum, acc));
        } else {
            acc = fmaf(dw * da, (float) (s - 8 * asum), acc);
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane8 == 0) moe_gu[(size_t) pair * n_out + row] = acc;
}

// -----------------------------------------------------------------------------
// 4. Fused SiTU -> Split-Q8 Activation Quantization (+ exact int32 block sum!)
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) k_moe_situ_quant(
    const float* __restrict__ moe_gu, int ffs, int n_pairs,
    float situ_beta, float situ_linear_beta,
    int8_t* __restrict__ moe_hq, float* __restrict__ moe_hd, int* __restrict__ moe_hsum) {
    const int nb = ffs >> 5;
    const int q = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (q >= n_pairs * nb) return;

    const int p = q / nb;
    const int b = q % nb;
    const float* gp = moe_gu + (size_t) p * (2 * ffs);
    const float g = gp[b * 32 + lane];
    const float u = gp[ffs + b * 32 + lane];
    const float h = ink_situ(g, u, situ_beta, situ_linear_beta);

    const float amax = warp_max(fabsf(h));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = quant_i8_elem(h, inv_d);
    const int qsum = warp_sum_i32(qi);

    moe_hq[(size_t) p * ffs + b * 32 + lane] = (int8_t) qi;
    if (lane == 0) {
        moe_hd[(size_t) p * nb + b] = d;
        moe_hsum[(size_t) p * nb + b] = qsum;
    }
}

// -----------------------------------------------------------------------------
// 5. Routed down GEMV/GEMM (Split-Q8S, Split-Q4_0, Split-Q4_1) + Weighted Sum
// -----------------------------------------------------------------------------

// (5a) Split-Q8S down: 16 lanes/row (16 rows/block), works for ffs in {1152, 576, 288, 160, 128}
static __global__ void __launch_bounds__(256) k_moe_down_q8s(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ top_ids,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    float* __restrict__ moe_out) {
    const int hw = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int row = blockIdx.x * 16 + hw;
    const int pair = blockIdx.y;
    if (row >= N_EMB) return;

    const int nb = ffs >> 5;
    const int exp_id = top_ids[pair];
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * ffs;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) N_EMB * ffs) + (size_t) row * nb;

    const int8_t* hqp = moe_hq + (size_t) pair * ffs;
    const float* hdp = moe_hd + (size_t) pair * nb;

    float acc = 0.0f;
    for (int c = lane16 * 16; c < ffs; c += 256) {
        const int b = c >> 5;
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
        const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
        const int4 av = *reinterpret_cast<const int4*>(hqp + c);
        const float da = hdp[b];
        int s = __dp4a(wv.x, av.x, 0);
        s = __dp4a(wv.y, av.y, s);
        s = __dp4a(wv.z, av.z, s);
        s = __dp4a(wv.w, av.w, s);
        acc = fmaf(dw * da, (float) s, acc);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane16 == 0) moe_out[(size_t) pair * N_EMB + row] = acc;
}

// (5b) Split-Q4_0 and Split-Q4_1 down:
// 1 uint4 load = full 32-elem block! low nibble = elems 0..15, high nibble = elems 16..31.
//   Q4_0: dot = (d * da) * (dot(q, a) - 8 * sum(a))
//   Q4_1: dot = (d * da) * dot(q, a) + (m * da) * sum(a)
// 8 lanes/row (32 rows/block), 100% 128-byte coalesced uint4 loads!
template <bool IS_Q4_1>
static __global__ void __launch_bounds__(256) k_moe_down_q4s(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ top_ids,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    const int* __restrict__ moe_hsum, float* __restrict__ moe_out) {
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    const int pair = blockIdx.y;
    if (row >= N_EMB) return;

    const int nb = ffs >> 5;
    const int row_qbytes = ffs >> 1;  // ffs / 2 (always multiple of 16!)
    const int exp_id = top_ids[pair];
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);

    const uint8_t* wqs = reinterpret_cast<const uint8_t*>(we) + (size_t) row * row_qbytes;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(we + (size_t) N_EMB * row_qbytes);
    const uint16_t* wd = wd_base + (size_t) row * nb;
    const uint16_t* wm = IS_Q4_1 ? (wd_base + (size_t) N_EMB * nb + (size_t) row * nb) : nullptr;

    const int8_t* hqp = moe_hq + (size_t) pair * ffs;
    const float* hdp = moe_hd + (size_t) pair * nb;
    const int* hsump = moe_hsum + (size_t) pair * nb;

    float acc = 0.0f;
    for (int b = lane8; b < nb; b += 8) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(wqs + (size_t) b * 16));
        const int4 al = *reinterpret_cast<const int4*>(hqp + b * 32);
        const int4 ah = *reinterpret_cast<const int4*>(hqp + b * 32 + 16);

        int s = __dp4a((int) (qv.x & 0x0F0F0F0Fu), al.x, 0);
        s = __dp4a((int) (qv.y & 0x0F0F0F0Fu), al.y, s);
        s = __dp4a((int) (qv.z & 0x0F0F0F0Fu), al.z, s);
        s = __dp4a((int) (qv.w & 0x0F0F0F0Fu), al.w, s);
        s = __dp4a((int) ((qv.x >> 4) & 0x0F0F0F0Fu), ah.x, s);
        s = __dp4a((int) ((qv.y >> 4) & 0x0F0F0F0Fu), ah.y, s);
        s = __dp4a((int) ((qv.z >> 4) & 0x0F0F0F0Fu), ah.z, s);
        s = __dp4a((int) ((qv.w >> 4) & 0x0F0F0F0Fu), ah.w, s);

        const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
        const float da = hdp[b];
        const int hsum = hsump[b];
        if constexpr (IS_Q4_1) {
            const float mw = __half2float(__ushort_as_half(__ldg(wm + b)));
            acc = fmaf(dw * da, (float) s, fmaf(mw * da, (float) hsum, acc));
        } else {
            acc = fmaf(dw * da, (float) (s - 8 * hsum), acc);
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane8 == 0) moe_out[(size_t) pair * N_EMB + row] = acc;
}

// Deterministic weighted top-8 accumulation (float4 vectorized, bit-identical fmaf order across k=0..7):
// bo_buf[t, i] = sum_{k=0..7} top_w[t, k] * moe_out[(t*8+k), i]
static __global__ void __launch_bounds__(256) k_moe_weighted_sum(
    const float* __restrict__ moe_out, const float* __restrict__ top_w,
    float* __restrict__ bo_buf, int T) {
    static_assert((N_EMB % 4) == 0, "k_moe_weighted_sum float4 requires N_EMB % 4 == 0");
    constexpr int N4 = N_EMB / 4;  // 576 -> 3 blocks of 256 threads per T
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (i4 >= N4 || t >= T) return;

    const float* wt = top_w + (size_t) t * TOP_K;
    const float4* base = reinterpret_cast<const float4*>(moe_out + (size_t) (t * TOP_K) * N_EMB) + i4;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const float w = wt[k];
        const float4 v = base[(size_t) k * N4];
        sx = fmaf(w, v.x, sx);
        sy = fmaf(w, v.y, sy);
        sz = fmaf(w, v.z, sz);
        sw = fmaf(w, v.w, sw);
    }
    reinterpret_cast<float4*>(bo_buf + (size_t) t * N_EMB)[i4] = make_float4(sx, sy, sz, sw);
}

// -----------------------------------------------------------------------------
// 6. Unique-Expert Grouping Kernels for T > 1 (DSpark Verify & Prefill)
//    Reads each active expert weight matrix ONCE across all routed tokens sharing it!
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) k_moe_group_pairs(
    const int* __restrict__ top_ids, int n_pairs,
    int* __restrict__ exp_cnt, int* __restrict__ exp_pairs,
    int* __restrict__ active_exp, int* __restrict__ n_active) {
    static_assert(N_EXP == 128, "k_moe_group_pairs compaction assumes N_EXP == 128 (4 warps)");
    const int tid = threadIdx.x;
    if (tid < N_EXP) exp_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        const int e = top_ids[p];
        const int s = atomicAdd(&exp_cnt[e], 1);
        if (s < MOE_GRP_STRIDE) exp_pairs[e * MOE_GRP_STRIDE + s] = p;
    }
    if (active_exp != nullptr && n_active != nullptr) {
        __syncthreads();
        __shared__ int s_warp_cnt[4];
        const int warp = tid >> 5;
        const int lane = tid & 31;
        unsigned mask = 0u;
        bool active = false;
        if (tid < N_EXP) {  // warps 0..3 cover all 128 experts uniformly
            active = (exp_cnt[tid] > 0);
            mask = __ballot_sync(0xffffffffu, active);
            if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        }
        __syncthreads();
        if (tid < N_EXP) {
            int off = 0;
            if (warp > 0) off += s_warp_cnt[0];
            if (warp > 1) off += s_warp_cnt[1];
            if (warp > 2) off += s_warp_cnt[2];
            if (active) {
                const int pos = off + __popc(mask & ((1u << lane) - 1u));
                active_exp[pos] = tid;
            }
            if (tid == 0) {
                *n_active = s_warp_cnt[0] + s_warp_cnt[1] + s_warp_cnt[2] + s_warp_cnt[3];
            }
        }
    }
}

// Grouped Split-Q8S gate_up (TB=4 register accumulators, 1 warp/row, 8 rows/block)
static __global__ void __launch_bounds__(256) k_moe_gu_q8s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int n_out, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    constexpr int NB = N_EMB / 32;
    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    __shared__ int s_toks[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) {
        const int p = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_toks[threadIdx.x] = p / TOP_K;
    }
    __syncthreads();
    if (row >= n_out) return;

    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * N_EMB;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) n_out * N_EMB) + (size_t) row * NB;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const int t0 = s_toks[j0];
        const int t1 = (m > 1) ? s_toks[j0 + 1] : t0;
        const int t2 = (m > 2) ? s_toks[j0 + 2] : t0;
        const int t3 = (m > 3) ? s_toks[j0 + 3] : t0;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = k * 512 + lane * 16;
            const int b = c >> 5;
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
            auto dot_t = [&](int t) -> float {
                const int4 av = *reinterpret_cast<const int4*>(xq + (size_t) t * N_EMB + c);
                int s = __dp4a(wv.x, av.x, 0);
                s = __dp4a(wv.y, av.y, s);
                s = __dp4a(wv.z, av.z, s);
                s = __dp4a(wv.w, av.w, s);
                return (dw * xd[(size_t) t * NB + b]) * (float) s;
            };
            a0 += dot_t(t0);
            if (m > 1) a1 += dot_t(t1);
            if (m > 2) a2 += dot_t(t2);
            if (m > 3) a3 += dot_t(t3);
        }
        if (lane < 16) {
            const int c = 2048 + lane * 16;
            const int b = c >> 5;
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
            auto dot_t = [&](int t) -> float {
                const int4 av = *reinterpret_cast<const int4*>(xq + (size_t) t * N_EMB + c);
                int s = __dp4a(wv.x, av.x, 0);
                s = __dp4a(wv.y, av.y, s);
                s = __dp4a(wv.z, av.z, s);
                s = __dp4a(wv.w, av.w, s);
                return (dw * xd[(size_t) t * NB + b]) * (float) s;
            };
            a0 += dot_t(t0);
            if (m > 1) a1 += dot_t(t1);
            if (m > 2) a2 += dot_t(t2);
            if (m > 3) a3 += dot_t(t3);
        }
        a0 = warp_sum(a0); if (lane == 0) moe_gu[(size_t) s_pairs[j0 + 0] * n_out + row] = a0;
        if (m > 1) { a1 = warp_sum(a1); if (lane == 0) moe_gu[(size_t) s_pairs[j0 + 1] * n_out + row] = a1; }
        if (m > 2) { a2 = warp_sum(a2); if (lane == 0) moe_gu[(size_t) s_pairs[j0 + 2] * n_out + row] = a2; }
        if (m > 3) { a3 = warp_sum(a3); if (lane == 0) moe_gu[(size_t) s_pairs[j0 + 3] * n_out + row] = a3; }
    }
}

// Grouped Raw Q6_K gate_up (TB=4 register accumulators, LPR=4, 64 rows/block, hoisted 1x unpack, 0 spills!)
template <bool USE_Q81>
static __global__ void __launch_bounds__(256, 4) k_moe_gu_q6k_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int NBLK = N_EMB / 256;
    constexpr int NB32 = N_EMB / 32;

    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    __shared__ int s_toks[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) {
        const int p = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_toks[threadIdx.x] = p / TOP_K;
    }
    __syncthreads();

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (row >= n_out) return;

    const char* wrow = moe_exp_base(w_p, w_ep, exp_stride, exp_id) + (size_t) row * row_bytes;
    const int h = (lane4 >> 1) & 1;
    const int is = lane4 & 1;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        const int t0 = s_toks[j0];
        const int t1 = (m > 1) ? s_toks[j0 + 1] : t0;
        const int t2 = (m > 2) ? s_toks[j0 + 2] : t0;
        const int t3 = (m > 3) ? s_toks[j0 + 3] : t0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#pragma unroll 1
        for (int b = 0; b < NBLK; ++b) {
            const char* blk = wrow + (size_t) b * 210;
            const char* ql0_p = blk + 64 * h + 16 * is;
            const char* ql1_p = blk + 64 * h + 32 + 16 * is;
            const char* qh_p  = blk + 128 + 32 * h + 16 * is;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + is);
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const int q8_base = b * 8 + h * 4;
            const int x_off = b * 256 + h * 128 + is * 16;

            // Load high 2-bit plane ONCE across both phases and all m tokens
            const unsigned vh0 = q6k_u32(qh_p + 0);
            const unsigned vh1 = q6k_u32(qh_p + 4);
            const unsigned vh2 = q6k_u32(qh_p + 8);
            const unsigned vh3 = q6k_u32(qh_p + 12);

            // Phase 1: unpack ql0 (sub-blocks 0 and 2) ONCE across all m tokens
            {
                const unsigned vl0_0 = q6k_u32(ql0_p + 0);
                const unsigned vl0_1 = q6k_u32(ql0_p + 4);
                const unsigned vl0_2 = q6k_u32(ql0_p + 8);
                const unsigned vl0_3 = q6k_u32(ql0_p + 12);

                const int w0_0 = q6k_signed4((vl0_0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u));
                const int w0_1 = q6k_signed4((vl0_1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u));
                const int w0_2 = q6k_signed4((vl0_2 & 0x0F0F0F0Fu) | ((vh2 << 4) & 0x30303030u));
                const int w0_3 = q6k_signed4((vl0_3 & 0x0F0F0F0Fu) | ((vh3 << 4) & 0x30303030u));

                const int w2_0 = q6k_signed4(((vl0_0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u));
                const int w2_1 = q6k_signed4(((vl0_1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u));
                const int w2_2 = q6k_signed4(((vl0_2 >> 4) & 0x0F0F0F0Fu) | (vh2 & 0x30303030u));
                const int w2_3 = q6k_signed4(((vl0_3 >> 4) & 0x0F0F0F0Fu) | (vh3 & 0x30303030u));

                const float ds0 = d * (float) __ldg(sc_p + 0);
                const float ds2 = d * (float) __ldg(sc_p + 4);

                auto acc_p1 = [&](int t, float& acc) {
                    int d0, d2;
                    float d8_0, d8_2;
                    if constexpr (USE_Q81) {
                        const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                        const int aoff = is * 4;
                        const int* p0 = reinterpret_cast<const int*>(yb[0].qs) + aoff;
                        const int* p2 = reinterpret_cast<const int*>(yb[2].qs) + aoff;
                        d0 = __dp4a(w0_0, p0[0], __dp4a(w0_1, p0[1], __dp4a(w0_2, p0[2], __dp4a(w0_3, p0[3], 0))));
                        d2 = __dp4a(w2_0, p2[0], __dp4a(w2_1, p2[1], __dp4a(w2_2, p2[2], __dp4a(w2_3, p2[3], 0))));
                        d8_0 = __half2float(__ushort_as_half(yb[0].d));
                        d8_2 = __half2float(__ushort_as_half(yb[2].d));
                    } else {
                        const int8_t* xqt = xq + (size_t) t * N_EMB + x_off;
                        const int4 x0 = *reinterpret_cast<const int4*>(xqt + 0);
                        d0 = __dp4a(w0_0, x0.x, __dp4a(w0_1, x0.y, __dp4a(w0_2, x0.z, __dp4a(w0_3, x0.w, 0))));
                        const int4 x2 = *reinterpret_cast<const int4*>(xqt + 64);
                        d2 = __dp4a(w2_0, x2.x, __dp4a(w2_1, x2.y, __dp4a(w2_2, x2.z, __dp4a(w2_3, x2.w, 0))));
                        const float* xdt = xd + (size_t) t * NB32 + q8_base;
                        d8_0 = xdt[0];
                        d8_2 = xdt[2];
                    }
                    acc = fmaf(d8_0 * ds0, (float) d0, fmaf(d8_2 * ds2, (float) d2, acc));
                };
                acc_p1(t0, a0);
                if (m > 1) acc_p1(t1, a1);
                if (m > 2) acc_p1(t2, a2);
                if (m > 3) acc_p1(t3, a3);
            }

            // Phase 2: unpack ql1 (sub-blocks 1 and 3) ONCE across all m tokens
            {
                const unsigned vl1_0 = q6k_u32(ql1_p + 0);
                const unsigned vl1_1 = q6k_u32(ql1_p + 4);
                const unsigned vl1_2 = q6k_u32(ql1_p + 8);
                const unsigned vl1_3 = q6k_u32(ql1_p + 12);

                const int w1_0 = q6k_signed4((vl1_0 & 0x0F0F0F0Fu) | ((vh0 << 2) & 0x30303030u));
                const int w1_1 = q6k_signed4((vl1_1 & 0x0F0F0F0Fu) | ((vh1 << 2) & 0x30303030u));
                const int w1_2 = q6k_signed4((vl1_2 & 0x0F0F0F0Fu) | ((vh2 << 2) & 0x30303030u));
                const int w1_3 = q6k_signed4((vl1_3 & 0x0F0F0F0Fu) | ((vh3 << 2) & 0x30303030u));

                const int w3_0 = q6k_signed4(((vl1_0 >> 4) & 0x0F0F0F0Fu) | ((vh0 >> 2) & 0x30303030u));
                const int w3_1 = q6k_signed4(((vl1_1 >> 4) & 0x0F0F0F0Fu) | ((vh1 >> 2) & 0x30303030u));
                const int w3_2 = q6k_signed4(((vl1_2 >> 4) & 0x0F0F0F0Fu) | ((vh2 >> 2) & 0x30303030u));
                const int w3_3 = q6k_signed4(((vl1_3 >> 4) & 0x0F0F0F0Fu) | ((vh3 >> 2) & 0x30303030u));

                const float ds1 = d * (float) __ldg(sc_p + 2);
                const float ds3 = d * (float) __ldg(sc_p + 6);

                auto acc_p2 = [&](int t, float& acc) {
                    int d1, d3;
                    float d8_1, d8_3;
                    if constexpr (USE_Q81) {
                        const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                        const int aoff = is * 4;
                        const int* p1 = reinterpret_cast<const int*>(yb[1].qs) + aoff;
                        const int* p3 = reinterpret_cast<const int*>(yb[3].qs) + aoff;
                        d1 = __dp4a(w1_0, p1[0], __dp4a(w1_1, p1[1], __dp4a(w1_2, p1[2], __dp4a(w1_3, p1[3], 0))));
                        d3 = __dp4a(w3_0, p3[0], __dp4a(w3_1, p3[1], __dp4a(w3_2, p3[2], __dp4a(w3_3, p3[3], 0))));
                        d8_1 = __half2float(__ushort_as_half(yb[1].d));
                        d8_3 = __half2float(__ushort_as_half(yb[3].d));
                    } else {
                        const int8_t* xqt = xq + (size_t) t * N_EMB + x_off;
                        const int4 x1 = *reinterpret_cast<const int4*>(xqt + 32);
                        d1 = __dp4a(w1_0, x1.x, __dp4a(w1_1, x1.y, __dp4a(w1_2, x1.z, __dp4a(w1_3, x1.w, 0))));
                        const int4 x3 = *reinterpret_cast<const int4*>(xqt + 96);
                        d3 = __dp4a(w3_0, x3.x, __dp4a(w3_1, x3.y, __dp4a(w3_2, x3.z, __dp4a(w3_3, x3.w, 0))));
                        const float* xdt = xd + (size_t) t * NB32 + q8_base;
                        d8_1 = xdt[1];
                        d8_3 = xdt[3];
                    }
                    acc = fmaf(d8_1 * ds1, (float) d1, fmaf(d8_3 * ds3, (float) d3, acc));
                };
                acc_p2(t0, a0);
                if (m > 1) acc_p2(t1, a1);
                if (m > 2) acc_p2(t2, a2);
                if (m > 3) acc_p2(t3, a3);
            }
        }
        auto finish = [&](float v, int idx) {
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane4 == 0) moe_gu[(size_t) s_pairs[idx] * n_out + row] = v;
        };
        finish(a0, j0 + 0);
        if (m > 1) finish(a1, j0 + 1);
        if (m > 2) finish(a2, j0 + 2);
        if (m > 3) finish(a3, j0 + 3);
    }
}

// Grouped Raw Q4_K gate_up (TB=4 register accumulators, LPR=4, pre-unpacked nibbles, Split-Q8+xsum, 0 spills!)
template <bool USE_Q81, bool HAS_XSUM>
static __global__ void __launch_bounds__(256, 4) k_moe_gu_q4k_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const int* __restrict__ xsum, float* __restrict__ moe_gu) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int NB32 = N_EMB / 32;

    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    __shared__ int s_toks[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) {
        const int p = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_toks[threadIdx.x] = p / TOP_K;
    }
    __syncthreads();

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (row >= n_out) return;

    const char* wrow = moe_exp_base(w_p, w_ep, exp_stride, exp_id) + (size_t) row * row_bytes;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        const int t0 = s_toks[j0];
        const int t1 = (m > 1) ? s_toks[j0 + 1] : t0;
        const int t2 = (m > 2) ? s_toks[j0 + 2] : t0;
        const int t3 = (m > 3) ? s_toks[j0 + 3] : t0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#pragma unroll 1
        for (int b = 0; b < 9; ++b) {
            const char* blk = wrow + (size_t) b * 144;
            const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
            const uint4 q0  = __ldg(reinterpret_cast<const uint4*>(blk + 16 + 32 * lane4));
            const uint4 q1  = __ldg(reinterpret_cast<const uint4*>(blk + 32 + 32 * lane4));

            const float d    = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
            float sc0, m0, sc1, m1;
            q4k_scale_min(hdr, 2 * lane4, sc0, m0);
            q4k_scale_min(hdr, 2 * lane4 + 1, sc1, m1);
            const float d_sc0 = d * sc0, d_sc1 = d * sc1;
            const float dm_m0 = dmin * m0, dm_m1 = dmin * m1;
            const int q8_base = b * 8 + lane4 * 2;
            const int x_off = b * 256 + lane4 * 64;

            // Phase 1: pre-unpack LOW nibbles (sub-block 2*lane4) ONCE across all m tokens
            {
                const int ql0 = (int) (q0.x & 0x0F0F0F0Fu), ql1 = (int) (q0.y & 0x0F0F0F0Fu);
                const int ql2 = (int) (q0.z & 0x0F0F0F0Fu), ql3 = (int) (q0.w & 0x0F0F0F0Fu);
                const int ql4 = (int) (q1.x & 0x0F0F0F0Fu), ql5 = (int) (q1.y & 0x0F0F0F0Fu);
                const int ql6 = (int) (q1.z & 0x0F0F0F0Fu), ql7 = (int) (q1.w & 0x0F0F0F0Fu);

                auto acc_lo = [&](int t, float& acc) {
                    if constexpr (USE_Q81) {
                        const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                        const int* pa0 = reinterpret_cast<const int*>(yb[0].qs);
                        int dl = __dp4a(ql0, pa0[0], 0);
                        dl = __dp4a(ql1, pa0[1], dl); dl = __dp4a(ql2, pa0[2], dl); dl = __dp4a(ql3, pa0[3], dl);
                        dl = __dp4a(ql4, pa0[4], dl); dl = __dp4a(ql5, pa0[5], dl); dl = __dp4a(ql6, pa0[6], dl);
                        dl = __dp4a(ql7, pa0[7], dl);
                        const float d8l  = __half2float(__ushort_as_half(yb[0].d));
                        const float suml = __half2float(__ushort_as_half(yb[0].s));
                        acc = fmaf(d8l * d_sc0, (float) dl, fmaf(-dm_m0, suml, acc));
                    } else {
                        const int8_t* xqt = xq + (size_t) t * N_EMB + x_off;
                        const int4 al0 = *reinterpret_cast<const int4*>(xqt + 0);
                        int dl = __dp4a(ql0, al0.x, 0);
                        dl = __dp4a(ql1, al0.y, dl); dl = __dp4a(ql2, al0.z, dl); dl = __dp4a(ql3, al0.w, dl);
                        int sl = 0;
                        if constexpr (!HAS_XSUM) {
                            sl = __dp4a(0x01010101, al0.x, sl); sl = __dp4a(0x01010101, al0.y, sl);
                            sl = __dp4a(0x01010101, al0.z, sl); sl = __dp4a(0x01010101, al0.w, sl);
                        }
                        const int4 al1 = *reinterpret_cast<const int4*>(xqt + 16);
                        dl = __dp4a(ql4, al1.x, dl); dl = __dp4a(ql5, al1.y, dl);
                        dl = __dp4a(ql6, al1.z, dl); dl = __dp4a(ql7, al1.w, dl);
                        if constexpr (!HAS_XSUM) {
                            sl = __dp4a(0x01010101, al1.x, sl); sl = __dp4a(0x01010101, al1.y, sl);
                            sl = __dp4a(0x01010101, al1.z, sl); sl = __dp4a(0x01010101, al1.w, sl);
                        } else {
                            sl = xsum[(size_t) t * NB32 + q8_base];
                        }
                        const float d8l = xd[(size_t) t * NB32 + q8_base];
                        acc = fmaf(d8l, fmaf(d_sc0, (float) dl, -dm_m0 * (float) sl), acc);
                    }
                };
                acc_lo(t0, a0);
                if (m > 1) acc_lo(t1, a1);
                if (m > 2) acc_lo(t2, a2);
                if (m > 3) acc_lo(t3, a3);
            }

            // Phase 2: pre-unpack HIGH nibbles (sub-block 2*lane4 + 1) ONCE across all m tokens
            {
                const int qh0 = (int) ((q0.x >> 4) & 0x0F0F0F0Fu), qh1 = (int) ((q0.y >> 4) & 0x0F0F0F0Fu);
                const int qh2 = (int) ((q0.z >> 4) & 0x0F0F0F0Fu), qh3 = (int) ((q0.w >> 4) & 0x0F0F0F0Fu);
                const int qh4 = (int) ((q1.x >> 4) & 0x0F0F0F0Fu), qh5 = (int) ((q1.y >> 4) & 0x0F0F0F0Fu);
                const int qh6 = (int) ((q1.z >> 4) & 0x0F0F0F0Fu), qh7 = (int) ((q1.w >> 4) & 0x0F0F0F0Fu);

                auto acc_hi = [&](int t, float& acc) {
                    if constexpr (USE_Q81) {
                        const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                        const int* pa1 = reinterpret_cast<const int*>(yb[1].qs);
                        int dh = __dp4a(qh0, pa1[0], 0);
                        dh = __dp4a(qh1, pa1[1], dh); dh = __dp4a(qh2, pa1[2], dh); dh = __dp4a(qh3, pa1[3], dh);
                        dh = __dp4a(qh4, pa1[4], dh); dh = __dp4a(qh5, pa1[5], dh); dh = __dp4a(qh6, pa1[6], dh);
                        dh = __dp4a(qh7, pa1[7], dh);
                        const float d8h  = __half2float(__ushort_as_half(yb[1].d));
                        const float sumh = __half2float(__ushort_as_half(yb[1].s));
                        acc = fmaf(d8h * d_sc1, (float) dh, fmaf(-dm_m1, sumh, acc));
                    } else {
                        const int8_t* xqt = xq + (size_t) t * N_EMB + x_off;
                        const int4 ah0 = *reinterpret_cast<const int4*>(xqt + 32);
                        int dh = __dp4a(qh0, ah0.x, 0);
                        dh = __dp4a(qh1, ah0.y, dh); dh = __dp4a(qh2, ah0.z, dh); dh = __dp4a(qh3, ah0.w, dh);
                        int sh = 0;
                        if constexpr (!HAS_XSUM) {
                            sh = __dp4a(0x01010101, ah0.x, sh); sh = __dp4a(0x01010101, ah0.y, sh);
                            sh = __dp4a(0x01010101, ah0.z, sh); sh = __dp4a(0x01010101, ah0.w, sh);
                        }
                        const int4 ah1 = *reinterpret_cast<const int4*>(xqt + 48);
                        dh = __dp4a(qh4, ah1.x, dh); dh = __dp4a(qh5, ah1.y, dh);
                        dh = __dp4a(qh6, ah1.z, dh); dh = __dp4a(qh7, ah1.w, dh);
                        if constexpr (!HAS_XSUM) {
                            sh = __dp4a(0x01010101, ah1.x, sh); sh = __dp4a(0x01010101, ah1.y, sh);
                            sh = __dp4a(0x01010101, ah1.z, sh); sh = __dp4a(0x01010101, ah1.w, sh);
                        } else {
                            sh = xsum[(size_t) t * NB32 + q8_base + 1];
                        }
                        const float d8h = xd[(size_t) t * NB32 + q8_base + 1];
                        acc = fmaf(d8h, fmaf(d_sc1, (float) dh, -dm_m1 * (float) sh), acc);
                    }
                };
                acc_hi(t0, a0);
                if (m > 1) acc_hi(t1, a1);
                if (m > 2) acc_hi(t2, a2);
                if (m > 3) acc_hi(t3, a3);
            }
        }
        auto finish = [&](float v, int idx) {
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane4 == 0) moe_gu[(size_t) s_pairs[idx] * n_out + row] = v;
        };
        finish(a0, j0 + 0);
        if (m > 1) finish(a1, j0 + 1);
        if (m > 2) finish(a2, j0 + 2);
        if (m > 3) finish(a3, j0 + 3);
    }
}

// Grouped Split-Q4_0 / Split-Q4_1 gate_up (TB=4 register accumulators, LPR=8, 32 rows/block, hoisted 1x unpack, 0 spills!)
template <bool IS_Q4_1, bool HAS_XSUM>
static __global__ void __launch_bounds__(256, 4) k_moe_gu_q4s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int n_out, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const int8_t* __restrict__ xq, const float* __restrict__ xd, const int* __restrict__ xsum,
    float* __restrict__ moe_gu) {
    constexpr int NB = N_EMB / 32;            // 72
    constexpr int ROW_QBYTES = N_EMB / 2;     // 1152

    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    __shared__ int s_toks[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) {
        const int p = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_toks[threadIdx.x] = p / TOP_K;
    }
    __syncthreads();

    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    if (row >= n_out) return;

    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const uint8_t* wqs = reinterpret_cast<const uint8_t*>(we) + (size_t) row * ROW_QBYTES;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(we + (size_t) n_out * ROW_QBYTES);
    const uint16_t* wd = wd_base + (size_t) row * NB;
    const uint16_t* wm = IS_Q4_1 ? (wd_base + (size_t) n_out * NB + (size_t) row * NB) : nullptr;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        const int t0 = s_toks[j0];
        const int t1 = (m > 1) ? s_toks[j0 + 1] : t0;
        const int t2 = (m > 2) ? s_toks[j0 + 2] : t0;
        const int t3 = (m > 3) ? s_toks[j0 + 3] : t0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#pragma unroll 1
        for (int b = lane8; b < NB; b += 8) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(wqs + (size_t) b * 16));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
            const float mw = IS_Q4_1 ? __half2float(__ushort_as_half(__ldg(wm + b))) : 0.0f;
            const int qxl = (int) (qv.x & 0x0F0F0F0Fu), qxh = (int) ((qv.x >> 4) & 0x0F0F0F0Fu);
            const int qyl = (int) (qv.y & 0x0F0F0F0Fu), qyh = (int) ((qv.y >> 4) & 0x0F0F0F0Fu);
            const int qzl = (int) (qv.z & 0x0F0F0F0Fu), qzh = (int) ((qv.z >> 4) & 0x0F0F0F0Fu);
            const int qwl = (int) (qv.w & 0x0F0F0F0Fu), qwh = (int) ((qv.w >> 4) & 0x0F0F0F0Fu);

            auto dot_t = [&](int t) -> float {
                const int8_t* xqt = xq + (size_t) t * N_EMB + b * 32;
                const int4 al = *reinterpret_cast<const int4*>(xqt);
                const int4 ah = *reinterpret_cast<const int4*>(xqt + 16);
                int s = __dp4a(qxl, al.x, 0);
                s = __dp4a(qyl, al.y, s);
                s = __dp4a(qzl, al.z, s);
                s = __dp4a(qwl, al.w, s);
                s = __dp4a(qxh, ah.x, s);
                s = __dp4a(qyh, ah.y, s);
                s = __dp4a(qzh, ah.z, s);
                s = __dp4a(qwh, ah.w, s);

                int asum;
                if constexpr (HAS_XSUM) {
                    asum = xsum[(size_t) t * NB + b];
                } else {
                    asum = __dp4a(0x01010101, al.x, 0);
                    asum = __dp4a(0x01010101, al.y, asum);
                    asum = __dp4a(0x01010101, al.z, asum);
                    asum = __dp4a(0x01010101, al.w, asum);
                    asum = __dp4a(0x01010101, ah.x, asum);
                    asum = __dp4a(0x01010101, ah.y, asum);
                    asum = __dp4a(0x01010101, ah.z, asum);
                    asum = __dp4a(0x01010101, ah.w, asum);
                }

                const float da = xd[(size_t) t * NB + b];
                if constexpr (IS_Q4_1) {
                    return fmaf(dw * da, (float) s, (mw * da) * (float) asum);
                } else {
                    return (dw * da) * (float) (s - 8 * asum);
                }
            };
            a0 += dot_t(t0);
            if (m > 1) a1 += dot_t(t1);
            if (m > 2) a2 += dot_t(t2);
            if (m > 3) a3 += dot_t(t3);
        }
        auto finish = [&](float v, int idx) {
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane8 == 0) moe_gu[(size_t) s_pairs[idx] * n_out + row] = v;
        };
        finish(a0, j0 + 0);
        if (m > 1) finish(a1, j0 + 1);
        if (m > 2) finish(a2, j0 + 2);
        if (m > 3) finish(a3, j0 + 3);
    }
}

// Grouped Split-Q8S down (TB=4 register accumulators, LPR in {4, 8, 16}, zero-tail-waste at LPR=4 for ffs=576!)
template <int LPR>
static __global__ void __launch_bounds__(256, 4) k_moe_down_q8s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    float* __restrict__ moe_out) {
    static_assert(LPR == 4 || LPR == 8 || LPR == 16, "k_moe_down_q8s_grp LPR must be 4, 8, or 16");
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int SHIFT = (LPR == 4) ? 2 : ((LPR == 8) ? 3 : 4);

    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> SHIFT);
    const int lane = threadIdx.x & (LPR - 1);
    if (row >= N_EMB) return;

    const int nb = ffs >> 5;
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const int8_t* wq = reinterpret_cast<const int8_t*>(we) + (size_t) row * ffs;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(we + (size_t) N_EMB * ffs) + (size_t) row * nb;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        const int p0 = s_pairs[j0];
        const int p1 = (m > 1) ? s_pairs[j0 + 1] : p0;
        const int p2 = (m > 2) ? s_pairs[j0 + 2] : p0;
        const int p3 = (m > 3) ? s_pairs[j0 + 3] : p0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int c = lane * 16; c < ffs; c += LPR * 16) {
            const int b = c >> 5;
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
            auto dot_p = [&](int p) -> float {
                const int4 av = *reinterpret_cast<const int4*>(moe_hq + (size_t) p * ffs + c);
                int s = __dp4a(wv.x, av.x, 0);
                s = __dp4a(wv.y, av.y, s);
                s = __dp4a(wv.z, av.z, s);
                s = __dp4a(wv.w, av.w, s);
                return (dw * moe_hd[(size_t) p * nb + b]) * (float) s;
            };
            a0 += dot_p(p0);
            if (m > 1) a1 += dot_p(p1);
            if (m > 2) a2 += dot_p(p2);
            if (m > 3) a3 += dot_p(p3);
        }
        auto finish = [&](float v, int p) {
            if constexpr (LPR >= 16) v += __shfl_xor_sync(0xffffffffu, v, 8);
            if constexpr (LPR >= 8)  v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) moe_out[(size_t) p * N_EMB + row] = v;
        };
        finish(a0, p0);
        if (m > 1) finish(a1, p1);
        if (m > 2) finish(a2, p2);
        if (m > 3) finish(a3, p3);
    }
}

// Grouped Split-Q4_0 / Split-Q4_1 down (TB=4 register accumulators, LPR in {2, 4, 8}, zero-tail-waste at LPR=2 for ffs=576!)
template <bool IS_Q4_1, int LPR>
static __global__ void __launch_bounds__(256, 4) k_moe_down_q4s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int* __restrict__ active_exp, const int* __restrict__ n_active,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    const int* __restrict__ moe_hsum, float* __restrict__ moe_out) {
    static_assert(LPR == 2 || LPR == 4 || LPR == 8, "k_moe_down_q4s_grp LPR must be 2, 4, or 8");
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int SHIFT = (LPR == 2) ? 1 : ((LPR == 4) ? 2 : 3);

    int exp_id = blockIdx.y;
    if (active_exp != nullptr && n_active != nullptr) {
        if ((int) blockIdx.y >= *n_active) return;
        exp_id = active_exp[blockIdx.y];
    }
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> SHIFT);
    const int lane = threadIdx.x & (LPR - 1);
    if (row >= N_EMB) return;

    const int nb = ffs >> 5;
    const int row_qbytes = ffs >> 1;
    const char* we = moe_exp_base(w_p, w_ep, exp_stride, exp_id);
    const uint8_t* wqs = reinterpret_cast<const uint8_t*>(we) + (size_t) row * row_qbytes;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(we + (size_t) N_EMB * row_qbytes);
    const uint16_t* wd = wd_base + (size_t) row * nb;
    const uint16_t* wm = IS_Q4_1 ? (wd_base + (size_t) N_EMB * nb + (size_t) row * nb) : nullptr;

    for (int j0 = 0; j0 < cnt; j0 += 4) {
        const int m = min(4, cnt - j0);
        const int p0 = s_pairs[j0];
        const int p1 = (m > 1) ? s_pairs[j0 + 1] : p0;
        const int p2 = (m > 2) ? s_pairs[j0 + 2] : p0;
        const int p3 = (m > 3) ? s_pairs[j0 + 3] : p0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int b = lane; b < nb; b += LPR) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(wqs + (size_t) b * 16));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
            const float mw = IS_Q4_1 ? __half2float(__ushort_as_half(__ldg(wm + b))) : 0.0f;
            const int qxl = (int) (qv.x & 0x0F0F0F0Fu), qxh = (int) ((qv.x >> 4) & 0x0F0F0F0Fu);
            const int qyl = (int) (qv.y & 0x0F0F0F0Fu), qyh = (int) ((qv.y >> 4) & 0x0F0F0F0Fu);
            const int qzl = (int) (qv.z & 0x0F0F0F0Fu), qzh = (int) ((qv.z >> 4) & 0x0F0F0F0Fu);
            const int qwl = (int) (qv.w & 0x0F0F0F0Fu), qwh = (int) ((qv.w >> 4) & 0x0F0F0F0Fu);

            auto dot_p = [&](int p) -> float {
                const int8_t* hqp = moe_hq + (size_t) p * ffs + b * 32;
                const int4 al = *reinterpret_cast<const int4*>(hqp);
                const int4 ah = *reinterpret_cast<const int4*>(hqp + 16);
                int s = __dp4a(qxl, al.x, 0);
                s = __dp4a(qyl, al.y, s);
                s = __dp4a(qzl, al.z, s);
                s = __dp4a(qwl, al.w, s);
                s = __dp4a(qxh, ah.x, s);
                s = __dp4a(qyh, ah.y, s);
                s = __dp4a(qzh, ah.z, s);
                s = __dp4a(qwh, ah.w, s);
                const float da = moe_hd[(size_t) p * nb + b];
                const int hsum = moe_hsum[(size_t) p * nb + b];
                if constexpr (IS_Q4_1) {
                    return fmaf(dw * da, (float) s, (mw * da) * (float) hsum);
                } else {
                    return (dw * da) * (float) (s - 8 * hsum);
                }
            };
            a0 += dot_p(p0);
            if (m > 1) a1 += dot_p(p1);
            if (m > 2) a2 += dot_p(p2);
            if (m > 3) a3 += dot_p(p3);
        }
        auto finish = [&](float v, int p) {
            if constexpr (LPR >= 8) v += __shfl_xor_sync(0xffffffffu, v, 4);
            if constexpr (LPR >= 4) v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) moe_out[(size_t) p * N_EMB + row] = v;
        };
        finish(a0, p0);
        if (m > 1) finish(a1, p1);
        if (m > 2) finish(a2, p2);
        if (m > 3) finish(a3, p3);
    }
}

}  // namespace detail

// =============================================================================
// Public Host Launch Wrappers (namespace ink)
// =============================================================================

// Router: computes F32 logits, sigmoid probs, optional biased top-8 selection,
// unbiased renormalized weights scaled by expert_weights_scale (8.0f).
inline void moe_route(const float* router, const float* exp_probs_b_opt,
                      const float* x, float* router_logits,
                      int* top_ids, float* top_w, int T,
                      float expert_weights_scale, cudaStream_t st,
                      unsigned* route_cnt_layer_opt = nullptr) {
    if (T <= 0) return;
    // 1. Router logits [T, 128]
    const int gx = (N_EXP + 7) / 8;  // 16
    if (T == 1) {
        detail::k_moe_router_logits<1><<<dim3(gx, 1), 256, 0, st>>>(router, x, router_logits, T);
    } else if (T == 2) {
        detail::k_moe_router_logits<2><<<dim3(gx, 1), 256, 0, st>>>(router, x, router_logits, T);
    } else {
        detail::k_moe_router_logits<4><<<dim3(gx, (T + 3) / 4), 256, 0, st>>>(router, x, router_logits, T);
    }

    // 2. Sigmoid + optional bias top-8 selection + unbiased weight normalization
    const int g_sel = (T + 7) / 8;
    const bool hb = (exp_probs_b_opt != nullptr);
    const bool cr = (route_cnt_layer_opt != nullptr);
    if (hb && cr)       detail::k_moe_topk_sigmoid<true, true><<<g_sel, 256, 0, st>>>(router_logits, exp_probs_b_opt, top_ids, top_w, route_cnt_layer_opt, expert_weights_scale, T);
    else if (hb && !cr) detail::k_moe_topk_sigmoid<true, false><<<g_sel, 256, 0, st>>>(router_logits, exp_probs_b_opt, top_ids, top_w, nullptr, expert_weights_scale, T);
    else if (!hb && cr) detail::k_moe_topk_sigmoid<false, true><<<g_sel, 256, 0, st>>>(router_logits, nullptr, top_ids, top_w, route_cnt_layer_opt, expert_weights_scale, T);
    else                detail::k_moe_topk_sigmoid<false, false><<<g_sel, 256, 0, st>>>(router_logits, nullptr, top_ids, top_w, nullptr, expert_weights_scale, T);
}

inline bool cold_dma_multi_cta_enabled() {
    static const bool en = env_flag("INK_COLD_DMA_MULTI_CTA", true);
    return en;
}

// Loop-aware CLOCK ExpertCache touch & cold-expert UVA DMA copy (call before moe_gate_up when ep != nullptr).
// Uses 2-stage parallel multi-CTA copy (up to 32 SMs saturating PCIe 3.0 x16) when ec.miss_cnt is allocated.
inline void moe_ecache_update(const ExpertCache& ec, int phys_layer,
                              const int* top_ids, int T,
                              size_t gu_bytes, size_t dn_bytes, cudaStream_t st) {
    if (T <= 0 || ec.n_slots <= 0) return;
    const int n_pairs = T * TOP_K;
    if (ec.miss_idx && ec.miss_slot && ec.miss_cnt && cold_dma_multi_cta_enabled()) {
        detail::k_moe_ecache_plan<<<1, 256, 0, st>>>(ec, phys_layer, top_ids, n_pairs);
        const int n_ctas = std::min(32, std::max(8, n_pairs));
        detail::k_moe_ecache_copy<<<n_ctas, 256, 0, st>>>(ec, gu_bytes, dn_bytes);
    } else {
        detail::k_moe_ecache_update<<<1, 256, 0, st>>>(ec, phys_layer, top_ids, n_pairs, gu_bytes, dn_bytes);
    }
}

// Cached runtime tunables for Stage 3 single-variable RSI A/B sweeps
inline bool moe_compact_enabled() {
    static const bool enabled = env_flag("INK_MOE_COMPACT", true);
    return enabled;
}

inline int moe_down_lpr_env() {
    static const int v = (int) env_int("INK_MOE_DN_LPR", 0);
    return v;
}

// Group routed (token, k) pairs by unique expert ID for T > 1 (DSpark verify & prefill),
// optionally compacting active experts into active_exp[0..*n_active-1] with zero host sync.
inline void moe_group_pairs(const int* top_ids, int T,
                            int* exp_cnt, int* exp_pairs, cudaStream_t st,
                            int* active_exp_opt = nullptr, int* n_active_opt = nullptr) {
    if (T <= 1 || !exp_cnt || !exp_pairs) return;
    const bool use_compact = (active_exp_opt != nullptr && n_active_opt != nullptr && moe_compact_enabled());
    detail::k_moe_group_pairs<<<1, 256, 0, st>>>(
        top_ids, T * TOP_K, exp_cnt, exp_pairs,
        use_compact ? active_exp_opt : nullptr,
        use_compact ? n_active_opt : nullptr);
}

// Routed gate_up GEMV/GEMM (dispatches Split-Q8S, Raw Q6_K, Raw Q4_K; unique-expert grouped for T > 1).
inline void moe_gate_up(const DW& gate_up_exps, const int* top_ids,
                        const int8_t* xq, const float* xd, const BlockQ8_1* xq81_opt,
                        float* moe_gu, int T, cudaStream_t st,
                        const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr,
                        const int* active_exp_opt = nullptr, const int* n_active_opt = nullptr,
                        const int* xsum_opt = nullptr) {
    if (T <= 0) return;
    const int n_pairs = T * TOP_K;
    const char* wp = reinterpret_cast<const char*>(gate_up_exps.p);
    const bool use_grp = (T > 1 && T <= MOE_GRP_STRIDE && exp_cnt_opt && exp_pairs_opt);
    const bool use_compact = (use_grp && active_exp_opt && n_active_opt && moe_compact_enabled());
    const int grp_gy = use_compact ? std::min(N_EXP, n_pairs) : N_EXP;
    const int* aexp = use_compact ? active_exp_opt : nullptr;
    const int* nact = use_compact ? n_active_opt : nullptr;

    if (gate_up_exps.type == T_Q8_0) {
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 7) / 8, grp_gy);
            detail::k_moe_gu_q8s_grp<<<grid, 256, 0, st>>>(
                wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                exp_cnt_opt, exp_pairs_opt, aexp, nact, xq, xd, moe_gu);
        } else {
            const dim3 grid((gate_up_exps.n_out + 7) / 8, n_pairs);
            detail::k_moe_gu_q8s<<<grid, 256, 0, st>>>(
                wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                top_ids, xq, xd, moe_gu);
        }
    } else if (gate_up_exps.type == T_Q6_K) {
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, grp_gy);
            if (xq81_opt) {
                detail::k_moe_gu_q6k_grp<true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, aexp, nact,
                    xq81_opt, nullptr, nullptr, moe_gu);
            } else {
                detail::k_moe_gu_q6k_grp<false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, aexp, nact,
                    nullptr, xq, xd, moe_gu);
            }
        } else {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, n_pairs);
            if (xq81_opt) {
                detail::k_moe_gu_q6k<true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, xq81_opt, nullptr, nullptr, moe_gu);
            } else {
                detail::k_moe_gu_q6k<false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, nullptr, xq, xd, moe_gu);
            }
        }
    } else if (gate_up_exps.type == T_Q4_K) {
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, grp_gy);
            if (xq81_opt) {
                detail::k_moe_gu_q4k_grp<true, false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, aexp, nact,
                    xq81_opt, nullptr, nullptr, nullptr, moe_gu);
            } else if (xsum_opt) {
                detail::k_moe_gu_q4k_grp<false, true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, aexp, nact,
                    nullptr, xq, xd, xsum_opt, moe_gu);
            } else {
                detail::k_moe_gu_q4k_grp<false, false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, aexp, nact,
                    nullptr, xq, xd, nullptr, moe_gu);
            }
        } else {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, n_pairs);
            if (xq81_opt) {
                detail::k_moe_gu_q4k<true, false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, xq81_opt, nullptr, nullptr, nullptr, moe_gu);
            } else if (xsum_opt) {
                detail::k_moe_gu_q4k<false, true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, nullptr, xq, xd, xsum_opt, moe_gu);
            } else {
                detail::k_moe_gu_q4k<false, false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, nullptr, xq, xd, nullptr, moe_gu);
            }
        }
    } else if (gate_up_exps.type == T_Q4_0 || gate_up_exps.type == T_Q4_1) {
        const bool is_q4_1 = (gate_up_exps.type == T_Q4_1);
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 31) / 32, grp_gy);
            if (is_q4_1) {
                if (xsum_opt) {
                    detail::k_moe_gu_q4s_grp<true, true><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, xq, xd, xsum_opt, moe_gu);
                } else {
                    detail::k_moe_gu_q4s_grp<true, false><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, xq, xd, nullptr, moe_gu);
                }
            } else {
                if (xsum_opt) {
                    detail::k_moe_gu_q4s_grp<false, true><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, xq, xd, xsum_opt, moe_gu);
                } else {
                    detail::k_moe_gu_q4s_grp<false, false><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, xq, xd, nullptr, moe_gu);
                }
            }
        } else {
            const dim3 grid((gate_up_exps.n_out + 31) / 32, n_pairs);
            if (is_q4_1) {
                if (xsum_opt) {
                    detail::k_moe_gu_q4s<true, true><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        top_ids, xq, xd, xsum_opt, moe_gu);
                } else {
                    detail::k_moe_gu_q4s<true, false><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        top_ids, xq, xd, nullptr, moe_gu);
                }
            } else {
                if (xsum_opt) {
                    detail::k_moe_gu_q4s<false, true><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        top_ids, xq, xd, xsum_opt, moe_gu);
                } else {
                    detail::k_moe_gu_q4s<false, false><<<grid, 256, 0, st>>>(
                        wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                        top_ids, xq, xd, nullptr, moe_gu);
                }
            }
        }
    } else {
        throw std::runtime_error("moe_gate_up: unsupported gate_up_exps type " + std::to_string(gate_up_exps.type));
    }
}

// Fused SiTU + Split-Q8 activation quantizer (+ exact int32 block sums for Q4_0/Q4_1).
inline void moe_situ_quant(const float* moe_gu, int ffs, int T,
                           float situ_beta, float situ_linear_beta,
                           int8_t* moe_hq, float* moe_hd, int* moe_hsum,
                           cudaStream_t st) {
    if (T <= 0 || ffs <= 0) return;
    if ((ffs & 31) != 0) throw std::invalid_argument("moe_situ_quant: ffs must be divisible by 32");
    const int n_pairs = T * TOP_K;
    const int total_blks = n_pairs * (ffs >> 5);
    detail::k_moe_situ_quant<<<(total_blks + 7) / 8, 256, 0, st>>>(
        moe_gu, ffs, n_pairs, situ_beta, situ_linear_beta, moe_hq, moe_hd, moe_hsum);
}

// Routed down GEMV/GEMM -> moe_out[T * TOP_K, N_EMB] (dispatches Split-Q8S, Split-Q4_0, Split-Q4_1; grouped for T > 1).
inline void moe_down(const DW& down_exps, const int* top_ids,
                     const int8_t* moe_hq, const float* moe_hd, const int* moe_hsum,
                     float* moe_out, int T, cudaStream_t st,
                     const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr,
                     const int* active_exp_opt = nullptr, const int* n_active_opt = nullptr,
                     int lpr_override = -1) {
    if (T <= 0) return;
    const int n_pairs = T * TOP_K;
    const char* wp = reinterpret_cast<const char*>(down_exps.p);
    const int ffs = down_exps.n_in;
    const bool use_grp = (T > 1 && T <= MOE_GRP_STRIDE && exp_cnt_opt && exp_pairs_opt);
    const bool use_compact = (use_grp && active_exp_opt && n_active_opt && moe_compact_enabled());
    const int grp_gy = use_compact ? std::min(N_EXP, n_pairs) : N_EXP;
    const int* aexp = use_compact ? active_exp_opt : nullptr;
    const int* nact = use_compact ? n_active_opt : nullptr;
    const int lpr_req = (lpr_override >= 0) ? lpr_override : moe_down_lpr_env();

    if (down_exps.type == T_Q8_0) {
        if (use_grp) {
            int lpr = (lpr_req == 0) ? ((ffs % 64 == 0) ? 8 : 16) : lpr_req;
            if (lpr <= 4) {
                const dim3 grid((N_EMB + 63) / 64, grp_gy);
                detail::k_moe_down_q8s_grp<4><<<grid, 256, 0, st>>>(
                    wp, down_exps.ep, down_exps.exp_stride, ffs,
                    exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_out);
            } else if (lpr == 8) {
                const dim3 grid((N_EMB + 31) / 32, grp_gy);
                detail::k_moe_down_q8s_grp<8><<<grid, 256, 0, st>>>(
                    wp, down_exps.ep, down_exps.exp_stride, ffs,
                    exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_out);
            } else {
                const dim3 grid((N_EMB + 15) / 16, grp_gy);
                detail::k_moe_down_q8s_grp<16><<<grid, 256, 0, st>>>(
                    wp, down_exps.ep, down_exps.exp_stride, ffs,
                    exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_out);
            }
        } else {
            const dim3 grid((N_EMB + 15) / 16, n_pairs);
            detail::k_moe_down_q8s<<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, ffs,
                top_ids, moe_hq, moe_hd, moe_out);
        }
    } else if (down_exps.type == T_Q4_0 || down_exps.type == T_Q4_1) {
        const bool is_q4_1 = (down_exps.type == T_Q4_1);
        if (use_grp) {
            int lpr = (lpr_req == 0) ? ((ffs % 64 == 0) ? 4 : 8) : lpr_req;
            auto launch_q4 = [&](auto q41_tag) {
                constexpr bool Q41 = decltype(q41_tag)::value;
                if (lpr == 2) {
                    const dim3 grid((N_EMB + 127) / 128, grp_gy);
                    detail::k_moe_down_q4s_grp<Q41, 2><<<grid, 256, 0, st>>>(
                        wp, down_exps.ep, down_exps.exp_stride, ffs,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_hsum, moe_out);
                } else if (lpr == 4) {
                    const dim3 grid((N_EMB + 63) / 64, grp_gy);
                    detail::k_moe_down_q4s_grp<Q41, 4><<<grid, 256, 0, st>>>(
                        wp, down_exps.ep, down_exps.exp_stride, ffs,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_hsum, moe_out);
                } else {
                    const dim3 grid((N_EMB + 31) / 32, grp_gy);
                    detail::k_moe_down_q4s_grp<Q41, 8><<<grid, 256, 0, st>>>(
                        wp, down_exps.ep, down_exps.exp_stride, ffs,
                        exp_cnt_opt, exp_pairs_opt, aexp, nact, moe_hq, moe_hd, moe_hsum, moe_out);
                }
            };
            if (is_q4_1) launch_q4(std::true_type{});
            else         launch_q4(std::false_type{});
        } else {
            const dim3 grid((N_EMB + 31) / 32, n_pairs);
            if (is_q4_1) {
                detail::k_moe_down_q4s<true><<<grid, 256, 0, st>>>(
                    wp, down_exps.ep, down_exps.exp_stride, ffs,
                    top_ids, moe_hq, moe_hd, moe_hsum, moe_out);
            } else {
                detail::k_moe_down_q4s<false><<<grid, 256, 0, st>>>(
                    wp, down_exps.ep, down_exps.exp_stride, ffs,
                    top_ids, moe_hq, moe_hd, moe_hsum, moe_out);
            }
        }
    } else {
        throw std::runtime_error("moe_down: unsupported down_exps type " + std::to_string(down_exps.type));
    }
}

// Deterministic weighted top-8 accumulation into bo_buf[T, N_EMB] (float4 vectorized).
inline void moe_weighted_sum(const float* moe_out, const float* top_w,
                             float* bo_buf, int T, cudaStream_t st) {
    if (T <= 0) return;
    constexpr int N4 = N_EMB / 4;  // 576 -> 3 blocks of 256 threads per T
    const dim3 grid((N4 + 255) / 256, T);
    detail::k_moe_weighted_sum<<<grid, 256, 0, st>>>(moe_out, top_w, bo_buf, T);
}

// Convenience combined routed down + weighted top-8 sum into bo_buf[T, N_EMB].
inline void moe_down_accum(const DW& down_exps, const int* top_ids, const float* top_w,
                           const int8_t* moe_hq, const float* moe_hd, const int* moe_hsum,
                           float* moe_out, float* bo_buf, int T, cudaStream_t st,
                           const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr,
                           const int* active_exp_opt = nullptr, const int* n_active_opt = nullptr,
                           int lpr_override = -1) {
    moe_down(down_exps, top_ids, moe_hq, moe_hd, moe_hsum, moe_out, T, st,
             exp_cnt_opt, exp_pairs_opt, active_exp_opt, n_active_opt, lpr_override);
    moe_weighted_sum(moe_out, top_w, bo_buf, T, st);
}

}  // namespace ink
