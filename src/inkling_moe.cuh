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

#include <cstdint>
#include <stdexcept>
#include <string>

#include "inkling_kernels.cuh"
#include "model.hpp"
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
// 2. CLOCK ExpertCache Touch + Cold-Expert UVA DMA Copy Kernel
// -----------------------------------------------------------------------------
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
    if (tid == 0) {
        n_miss = 0;
    }
    __syncthreads();

    for (int p = tid; p < n_pairs; p += 256) {
        const int e = top_ids[p];
        if (e >= 0 && e < N_EXP) {
            atomicOr(&seen[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int base = phys_layer * N_EXP;
        int ucnt = 0;
        for (int w = 0; w < (N_EXP / 32); ++w) {
            unsigned mask = seen[w];
            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= (mask - 1u);
                uniq_exp[ucnt++] = w * 32 + bit;
            }
        }

        // Pass 1: pin all currently resident hits (ref = 2) so this batch cannot evict itself
        for (int i = 0; i < ucnt; ++i) {
            const int idx = base + uniq_exp[i];
            const int s = ec.slot_of[idx];
            if (s >= 0) ec.ref[s] = 2;
        }

        // Pass 2: CLOCK eviction + slot allocation for cold misses
        int hand = ec.hand[0];
        if (hand < 0 || hand >= ec.n_slots) hand = 0;
        int mcnt = 0;

        for (int i = 0; i < ucnt; ++i) {
            const int idx = base + uniq_exp[i];
            if (ec.slot_of[idx] >= 0) continue;

            int victim = -1;
            const int max_scan = 2 * ec.n_slots;
            for (int step = 0; step < max_scan; ++step) {
                const unsigned char r = ec.ref[hand];
                if (r == 0) {
                    victim = hand;
                    hand = (hand + 1 == ec.n_slots) ? 0 : (hand + 1);
                    break;
                }
                if (r == 1) ec.ref[hand] = 0;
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
            ec.ref[victim] = 2;
            miss_idx[mcnt] = idx;
            miss_slot[mcnt] = victim;
            ++mcnt;
        }

        ec.hand[0] = hand;
        n_miss = mcnt;

        // Release pin (2 -> 1) on all resident experts touched by this batch
        for (int i = 0; i < ucnt; ++i) {
            const int s = ec.slot_of[base + uniq_exp[i]];
            if (s >= 0) ec.ref[s] = 1;
        }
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
            const int* a0 = reinterpret_cast<const int*>(xqt + 0);
            const int* a1 = reinterpret_cast<const int*>(xqt + 32);
            const int* a2 = reinterpret_cast<const int*>(xqt + 64);
            const int* a3 = reinterpret_cast<const int*>(xqt + 96);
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

template <bool USE_Q81>
__device__ __forceinline__ float q4k_group_dot_one(
    const char* blk, int jg, int b, int t,
    const BlockQ8_1* xq81, const int8_t* xq, const float* xd) {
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
            sl = __dp4a(0x01010101, al, sl);
            sh = __dp4a(0x01010101, ah, sh);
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
        d8l  = xdt[0];
        d8h  = xdt[1];
        suml = d8l * (float) sl;
        sumh = d8h * (float) sh;
    }

    return d * fmaf(d8l * sc0, (float) dl, (d8h * sc1) * (float) dh)
         - dmin * fmaf(m0, suml, m1 * sumh);
}

// (3c) Raw Q4_K gate_up: LPR = 4 (64 rows/block, exact 2304 / 64 / 4 = 9 groups/lane in 2 passes 5 + 4!)
template <bool USE_Q81>
static __global__ void __launch_bounds__(256) k_moe_gu_q4k(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ top_ids,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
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
        acc += q4k_group_dot_one<USE_Q81>(wrow + (size_t) b * 144, lane4, b, t, xq81, xq, xd);
    }
    asm volatile("" ::: "memory");
    // Pass 2: blocks 5..8 (4 groups)
#pragma unroll 1
    for (int b = 5; b < 9; ++b) {
        acc += q4k_group_dot_one<USE_Q81>(wrow + (size_t) b * 144, lane4, b, t, xq81, xq, xd);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane4 == 0) moe_gu[(size_t) pair * n_out + row] = acc;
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

// Deterministic weighted top-8 accumulation: bo_buf[t, i] = sum_{k=0..7} top_w[t, k] * moe_out[(t*8+k), i]
static __global__ void __launch_bounds__(256) k_moe_weighted_sum(
    const float* __restrict__ moe_out, const float* __restrict__ top_w,
    float* __restrict__ bo_buf, int T) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= N_EMB || t >= T) return;

    const float* wt = top_w + (size_t) t * TOP_K;
    const float* base = moe_out + (size_t) (t * TOP_K) * N_EMB + i;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        sum = fmaf(wt[k], base[(size_t) k * N_EMB], sum);
    }
    bo_buf[(size_t) t * N_EMB + i] = sum;
}

// -----------------------------------------------------------------------------
// 6. Unique-Expert Grouping Kernels for T > 1 (DSpark Verify & Prefill)
//    Reads each active expert weight matrix ONCE across all routed tokens sharing it!
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) k_moe_group_pairs(
    const int* __restrict__ top_ids, int n_pairs,
    int* __restrict__ exp_cnt, int* __restrict__ exp_pairs) {
    const int tid = threadIdx.x;
    if (tid < N_EXP) exp_cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < n_pairs; p += 256) {
        const int e = top_ids[p];
        const int s = atomicAdd(&exp_cnt[e], 1);
        if (s < MOE_GRP_STRIDE) exp_pairs[e * MOE_GRP_STRIDE + s] = p;
    }
}

// Grouped Split-Q8S gate_up (TB=4 register accumulators, 1 warp/row, 8 rows/block)
static __global__ void __launch_bounds__(256) k_moe_gu_q8s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int n_out, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    constexpr int NB = N_EMB / 32;
    const int exp_id = blockIdx.y;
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

// Grouped Raw Q6_K gate_up (TB=4 register accumulators, LPR=4, 64 rows/block, 0 spills!)
template <bool USE_Q81>
static __global__ void __launch_bounds__(256, 4) k_moe_gu_q6k_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int NBLK = N_EMB / 256;
    constexpr int NB32 = N_EMB / 32;

    const int exp_id = blockIdx.y;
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
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NBLK; ++b) {
            const char* blk = wrow + (size_t) b * 210;
            const char* ql0_p = blk + 64 * h + 16 * is;
            const char* ql1_p = blk + 64 * h + 32 + 16 * is;
            const char* qh_p  = blk + 128 + 32 * h + 16 * is;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + is);
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const float ds0 = d * (float) __ldg(sc_p + 0);
            const float ds1 = d * (float) __ldg(sc_p + 2);
            const float ds2 = d * (float) __ldg(sc_p + 4);
            const float ds3 = d * (float) __ldg(sc_p + 6);
            const int q8_base = b * 8 + h * 4;

#pragma unroll 1
            for (int jj = 0; jj < m; ++jj) {
                const int t = s_toks[j0 + jj];
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                float d8_0, d8_1, d8_2, d8_3;
                if constexpr (USE_Q81) {
                    const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                    const int aoff = is * 4;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const unsigned vl0 = q6k_u32(ql0_p + 4 * w);
                        const unsigned vl1 = q6k_u32(ql1_p + 4 * w);
                        const unsigned vh  = q6k_u32(qh_p  + 4 * w);
                        d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), reinterpret_cast<const int*>(yb[0].qs)[aoff + w], d0);
                        d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)), reinterpret_cast<const int*>(yb[1].qs)[aoff + w], d1);
                        d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), reinterpret_cast<const int*>(yb[2].qs)[aoff + w], d2);
                        d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)), reinterpret_cast<const int*>(yb[3].qs)[aoff + w], d3);
                    }
                    d8_0 = __half2float(__ushort_as_half(yb[0].d));
                    d8_1 = __half2float(__ushort_as_half(yb[1].d));
                    d8_2 = __half2float(__ushort_as_half(yb[2].d));
                    d8_3 = __half2float(__ushort_as_half(yb[3].d));
                } else {
                    const int8_t* xqt = xq + (size_t) t * N_EMB + b * 256 + h * 128 + is * 16;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const unsigned vl0 = q6k_u32(ql0_p + 4 * w);
                        const unsigned vl1 = q6k_u32(ql1_p + 4 * w);
                        const unsigned vh  = q6k_u32(qh_p  + 4 * w);
                        d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), reinterpret_cast<const int*>(xqt + 0)[w], d0);
                        d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)), reinterpret_cast<const int*>(xqt + 32)[w], d1);
                        d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), reinterpret_cast<const int*>(xqt + 64)[w], d2);
                        d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)), reinterpret_cast<const int*>(xqt + 96)[w], d3);
                    }
                    const float* xdt = xd + (size_t) t * NB32 + q8_base;
                    d8_0 = xdt[0]; d8_1 = xdt[1]; d8_2 = xdt[2]; d8_3 = xdt[3];
                }
                const float gsum = fmaf(d8_0 * ds0, (float) d0,
                                   fmaf(d8_1 * ds1, (float) d1,
                                   fmaf(d8_2 * ds2, (float) d2, (d8_3 * ds3) * (float) d3)));
                if (jj == 0)      a0 += gsum;
                else if (jj == 1) a1 += gsum;
                else if (jj == 2) a2 += gsum;
                else              a3 += gsum;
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

// Grouped Raw Q4_K gate_up (TB=4 register accumulators, LPR=4, weights read ONCE per block, 0 spills!)
template <bool USE_Q81>
static __global__ void __launch_bounds__(256, 4) k_moe_gu_q4k_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep,
    size_t exp_stride, size_t row_bytes, int n_out,
    const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ moe_gu) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;
    constexpr int NB32 = N_EMB / 32;

    const int exp_id = blockIdx.y;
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

#pragma unroll 1
            for (int jj = 0; jj < m; ++jj) {
                const int t = s_toks[j0 + jj];
                int dl = 0, dh = 0;
                float d8l, d8h, suml, sumh;
                if constexpr (USE_Q81) {
                    const BlockQ8_1* yb = xq81 + (size_t) t * NB32 + q8_base;
                    const int* pa0 = reinterpret_cast<const int*>(yb[0].qs);
                    const int* pa1 = reinterpret_cast<const int*>(yb[1].qs);
                    auto s4 = [&](unsigned q, int al, int ah) {
                        dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
                        dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
                    };
                    s4(q0.x, pa0[0], pa1[0]); s4(q0.y, pa0[1], pa1[1]);
                    s4(q0.z, pa0[2], pa1[2]); s4(q0.w, pa0[3], pa1[3]);
                    s4(q1.x, pa0[4], pa1[4]); s4(q1.y, pa0[5], pa1[5]);
                    s4(q1.z, pa0[6], pa1[6]); s4(q1.w, pa0[7], pa1[7]);
                    d8l  = __half2float(__ushort_as_half(yb[0].d));
                    d8h  = __half2float(__ushort_as_half(yb[1].d));
                    suml = __half2float(__ushort_as_half(yb[0].s));
                    sumh = __half2float(__ushort_as_half(yb[1].s));
                } else {
                    int sl = 0, sh = 0;
                    const int8_t* xqt = xq + (size_t) t * N_EMB + b * 256 + lane4 * 64;
                    const int4 al0 = *reinterpret_cast<const int4*>(xqt + 0);
                    const int4 al1 = *reinterpret_cast<const int4*>(xqt + 16);
                    const int4 ah0 = *reinterpret_cast<const int4*>(xqt + 32);
                    const int4 ah1 = *reinterpret_cast<const int4*>(xqt + 48);
                    auto s4 = [&](unsigned q, int al, int ah) {
                        dl = __dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
                        dh = __dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
                        sl = __dp4a(0x01010101, al, sl);
                        sh = __dp4a(0x01010101, ah, sh);
                    };
                    s4(q0.x, al0.x, ah0.x); s4(q0.y, al0.y, ah0.y);
                    s4(q0.z, al0.z, ah0.z); s4(q0.w, al0.w, ah0.w);
                    s4(q1.x, al1.x, ah1.x); s4(q1.y, al1.y, ah1.y);
                    s4(q1.z, al1.z, ah1.z); s4(q1.w, al1.w, ah1.w);
                    const float* xdt = xd + (size_t) t * NB32 + q8_base;
                    d8l = xdt[0]; d8h = xdt[1];
                    suml = d8l * (float) sl; sumh = d8h * (float) sh;
                }
                const float gsum = fmaf(d8l * d_sc0, (float) dl, (d8h * d_sc1) * (float) dh)
                                 - fmaf(dm_m0, suml, dm_m1 * sumh);
                if (jj == 0)      a0 += gsum;
                else if (jj == 1) a1 += gsum;
                else if (jj == 2) a2 += gsum;
                else              a3 += gsum;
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

// Grouped Split-Q8S down (TB=4 register accumulators, 16 lanes/row, 16 rows/block)
static __global__ void __launch_bounds__(256) k_moe_down_q8s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    float* __restrict__ moe_out) {
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
    __syncthreads();

    const int hw = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int row = blockIdx.x * 16 + hw;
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

        for (int c = lane16 * 16; c < ffs; c += 256) {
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
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane16 == 0) moe_out[(size_t) p * N_EMB + row] = v;
        };
        finish(a0, p0);
        if (m > 1) finish(a1, p1);
        if (m > 2) finish(a2, p2);
        if (m > 3) finish(a3, p3);
    }
}

// Grouped Split-Q4_0 / Split-Q4_1 down (TB=4 register accumulators, 8 lanes/row, 32 rows/block)
template <bool IS_Q4_1>
static __global__ void __launch_bounds__(256) k_moe_down_q4s_grp(
    const char* __restrict__ w_p, const char* const* __restrict__ w_ep, size_t exp_stride,
    int ffs, const int* __restrict__ exp_cnt, const int* __restrict__ exp_pairs,
    const int8_t* __restrict__ moe_hq, const float* __restrict__ moe_hd,
    const int* __restrict__ moe_hsum, float* __restrict__ moe_out) {
    const int exp_id = blockIdx.y;
    const int cnt = exp_cnt[exp_id];
    if (cnt <= 0) return;

    __shared__ int s_pairs[MOE_GRP_STRIDE];
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = exp_pairs[exp_id * MOE_GRP_STRIDE + threadIdx.x];
    __syncthreads();

    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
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

        for (int b = lane8; b < nb; b += 8) {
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
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane8 == 0) moe_out[(size_t) p * N_EMB + row] = v;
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

// CLOCK ExpertCache touch & cold-expert copy (call before moe_gate_up when L.gate_up_exps.ep != nullptr).
inline void moe_ecache_update(const ExpertCache& ec, int phys_layer,
                              const int* top_ids, int T,
                              size_t gu_bytes, size_t dn_bytes, cudaStream_t st) {
    if (T <= 0 || ec.n_slots <= 0) return;
    detail::k_moe_ecache_update<<<1, 256, 0, st>>>(ec, phys_layer, top_ids, T * TOP_K, gu_bytes, dn_bytes);
}

// Group routed (token, k) pairs by unique expert ID for T > 1 (DSpark verify & prefill).
inline void moe_group_pairs(const int* top_ids, int T,
                            int* exp_cnt, int* exp_pairs, cudaStream_t st) {
    if (T <= 1 || !exp_cnt || !exp_pairs) return;
    detail::k_moe_group_pairs<<<1, 256, 0, st>>>(top_ids, T * TOP_K, exp_cnt, exp_pairs);
}

// Routed gate_up GEMV/GEMM (dispatches Split-Q8S, Raw Q6_K, Raw Q4_K; unique-expert grouped for T > 1).
inline void moe_gate_up(const DW& gate_up_exps, const int* top_ids,
                        const int8_t* xq, const float* xd, const BlockQ8_1* xq81_opt,
                        float* moe_gu, int T, cudaStream_t st,
                        const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr) {
    if (T <= 0) return;
    const int n_pairs = T * TOP_K;
    const char* wp = reinterpret_cast<const char*>(gate_up_exps.p);
    const bool use_grp = (T > 1 && T <= MOE_GRP_STRIDE && exp_cnt_opt && exp_pairs_opt);

    if (gate_up_exps.type == T_Q8_0) {
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 7) / 8, N_EXP);
            detail::k_moe_gu_q8s_grp<<<grid, 256, 0, st>>>(
                wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                exp_cnt_opt, exp_pairs_opt, xq, xd, moe_gu);
        } else {
            const dim3 grid((gate_up_exps.n_out + 7) / 8, n_pairs);
            detail::k_moe_gu_q8s<<<grid, 256, 0, st>>>(
                wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.n_out,
                top_ids, xq, xd, moe_gu);
        }
    } else if (gate_up_exps.type == T_Q6_K) {
        if (use_grp) {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, N_EXP);
            if (xq81_opt) {
                detail::k_moe_gu_q6k_grp<true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, xq81_opt, nullptr, nullptr, moe_gu);
            } else {
                detail::k_moe_gu_q6k_grp<false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, nullptr, xq, xd, moe_gu);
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
            const dim3 grid((gate_up_exps.n_out + 63) / 64, N_EXP);
            if (xq81_opt) {
                detail::k_moe_gu_q4k_grp<true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, xq81_opt, nullptr, nullptr, moe_gu);
            } else {
                detail::k_moe_gu_q4k_grp<false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, exp_cnt_opt, exp_pairs_opt, nullptr, xq, xd, moe_gu);
            }
        } else {
            const dim3 grid((gate_up_exps.n_out + 63) / 64, n_pairs);
            if (xq81_opt) {
                detail::k_moe_gu_q4k<true><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, xq81_opt, nullptr, nullptr, moe_gu);
            } else {
                detail::k_moe_gu_q4k<false><<<grid, 256, 0, st>>>(
                    wp, gate_up_exps.ep, gate_up_exps.exp_stride, gate_up_exps.row_bytes,
                    gate_up_exps.n_out, top_ids, nullptr, xq, xd, moe_gu);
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
                     const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr) {
    if (T <= 0) return;
    const int n_pairs = T * TOP_K;
    const char* wp = reinterpret_cast<const char*>(down_exps.p);
    const bool use_grp = (T > 1 && T <= MOE_GRP_STRIDE && exp_cnt_opt && exp_pairs_opt);

    if (down_exps.type == T_Q8_0) {
        if (use_grp) {
            const dim3 grid((N_EMB + 15) / 16, N_EXP);
            detail::k_moe_down_q8s_grp<<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                exp_cnt_opt, exp_pairs_opt, moe_hq, moe_hd, moe_out);
        } else {
            const dim3 grid((N_EMB + 15) / 16, n_pairs);
            detail::k_moe_down_q8s<<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                top_ids, moe_hq, moe_hd, moe_out);
        }
    } else if (down_exps.type == T_Q4_0) {
        if (use_grp) {
            const dim3 grid((N_EMB + 31) / 32, N_EXP);
            detail::k_moe_down_q4s_grp<false><<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                exp_cnt_opt, exp_pairs_opt, moe_hq, moe_hd, moe_hsum, moe_out);
        } else {
            const dim3 grid((N_EMB + 31) / 32, n_pairs);
            detail::k_moe_down_q4s<false><<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                top_ids, moe_hq, moe_hd, moe_hsum, moe_out);
        }
    } else if (down_exps.type == T_Q4_1) {
        if (use_grp) {
            const dim3 grid((N_EMB + 31) / 32, N_EXP);
            detail::k_moe_down_q4s_grp<true><<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                exp_cnt_opt, exp_pairs_opt, moe_hq, moe_hd, moe_hsum, moe_out);
        } else {
            const dim3 grid((N_EMB + 31) / 32, n_pairs);
            detail::k_moe_down_q4s<true><<<grid, 256, 0, st>>>(
                wp, down_exps.ep, down_exps.exp_stride, down_exps.n_in,
                top_ids, moe_hq, moe_hd, moe_hsum, moe_out);
        }
    } else {
        throw std::runtime_error("moe_down: unsupported down_exps type " + std::to_string(down_exps.type));
    }
}

// Deterministic weighted top-8 accumulation into bo_buf[T, N_EMB].
inline void moe_weighted_sum(const float* moe_out, const float* top_w,
                             float* bo_buf, int T, cudaStream_t st) {
    if (T <= 0) return;
    const dim3 grid((N_EMB + 255) / 256, T);
    detail::k_moe_weighted_sum<<<grid, 256, 0, st>>>(moe_out, top_w, bo_buf, T);
}

// Convenience combined routed down + weighted top-8 sum into bo_buf[T, N_EMB].
inline void moe_down_accum(const DW& down_exps, const int* top_ids, const float* top_w,
                           const int8_t* moe_hq, const float* moe_hd, const int* moe_hsum,
                           float* moe_out, float* bo_buf, int T, cudaStream_t st,
                           const int* exp_cnt_opt = nullptr, const int* exp_pairs_opt = nullptr) {
    moe_down(down_exps, top_ids, moe_hq, moe_hd, moe_hsum, moe_out, T, st, exp_cnt_opt, exp_pairs_opt);
    moe_weighted_sum(moe_out, top_w, bo_buf, T, st);
}

}  // namespace ink
