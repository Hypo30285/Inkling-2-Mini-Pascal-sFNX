// inkling_attn.cuh — Pure-Pascal sm_61 Inkling-2-Mini attention kernels.
// Features:
//   - L2-resident relative bias table rel_tab[T, NQ_CARD, REL_EXTENT + 1] (with zero-padded 1025th row)
//   - FP16 KV and KV8 (INT8 per-head + FP16 scale) KV cache store & attention
//   - SWA (circular ring, [max(0, q_pos-1023)..q_pos]) and Global (linear [0..q_pos])
//   - Exact zero-sink online softmax: exp(s) / (1 + sum exp(s)) with zero extra passes
//   - Optional fused sigmoid output gate + standalone attn_sigmoid_gate
// Strictly sm_61 ONLY: zero sm_70+, zero WMMA, zero FP16x2 arithmetic, <= 48 KB SMEM, 0 B spills.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "model.hpp"
#include "sm61_ops.cuh"

namespace ink {

constexpr int ATTN_SPLIT_MAX = 32;
constexpr float ATTN_SCALE = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)

namespace detail {

// -----------------------------------------------------------------------------
// 1. L2-Resident Relative Bias Table: rel_tab[T, nq_card, REL_EXTENT + 1]
// -----------------------------------------------------------------------------
// For d in [0..1023]: dot(Rcur[t, h, 0..15], attn_rel_bias[d, 0..15]) - sink[t, h]
// For d == 1024:      -sink[t, h] (zero-padded 1025th row)
static __global__ void __launch_bounds__(128) k_build_rel_tab(
    const float* __restrict__ Rcur, const float* __restrict__ attn_rel_bias,
    const float* __restrict__ sink, float* __restrict__ rel_tab,
    int nq_card) {
    static_assert(D_REL == 16 && REL_EXTENT == 1024, "Inkling-2 relative bias geometry");
    const int d_blk = blockIdx.x;  // 0..7 (8 * 128 = 1024)
    const int h = blockIdx.y;      // 0..nq_card-1
    const int t = blockIdx.z;      // 0..T-1
    const int tid = threadIdx.x;   // 0..127

    __shared__ float s_r[D_REL];
    __shared__ float s_sink;
    static_assert((D_REL + 1) * sizeof(float) <= 49152, "k_build_rel_tab SMEM <= 48 KB");

    const int th = t * nq_card + h;
    if (tid < D_REL) {
        s_r[tid] = Rcur[(size_t) th * D_REL + tid];
    }
    if (tid == 0) {
        s_sink = sink[th];
    }
    __syncthreads();

    const int d = d_blk * 128 + tid;
    const float4* bp = reinterpret_cast<const float4*>(attn_rel_bias + (size_t) d * D_REL);
    const float4 b0 = __ldg(bp + 0);
    const float4 b1 = __ldg(bp + 1);
    const float4 b2 = __ldg(bp + 2);
    const float4 b3 = __ldg(bp + 3);

    float dot = fmaf(s_r[0],  b0.x, fmaf(s_r[1],  b0.y, fmaf(s_r[2],  b0.z, s_r[3]  * b0.w)));
    dot = fmaf(s_r[4],  b1.x, fmaf(s_r[5],  b1.y, fmaf(s_r[6],  b1.z, fmaf(s_r[7],  b1.w, dot))));
    dot = fmaf(s_r[8],  b2.x, fmaf(s_r[9],  b2.y, fmaf(s_r[10], b2.z, fmaf(s_r[11], b2.w, dot))));
    dot = fmaf(s_r[12], b3.x, fmaf(s_r[13], b3.y, fmaf(s_r[14], b3.z, fmaf(s_r[15], b3.w, dot))));

    const size_t tab_base = (size_t) th * (REL_EXTENT + 1);
    rel_tab[tab_base + d] = dot - s_sink;
    if (d_blk == 7 && tid == 0) {
        rel_tab[tab_base + REL_EXTENT] = -s_sink;
    }
}

// -----------------------------------------------------------------------------
// 2. KV Cache Store (FP16 and KV8 per-head INT8 + FP16 scale)
// -----------------------------------------------------------------------------
template <bool IS_SWA>
static __global__ void __launch_bounds__(128) k_kv_store_fp16(
    const float* __restrict__ K, const float* __restrict__ V,
    __half* __restrict__ kv_k16, __half* __restrict__ kv_v16,
    int kv_cap, int pos0_imm, const int* __restrict__ pos0_dev) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;  // 0..127

    const int pos = (pos0_dev ? *pos0_dev : pos0_imm) + t;
    const int slot = IS_SWA ? (pos % kv_cap) : pos;

    const size_t src_off = ((size_t) t * NKV_CARD + kvh) * HD + d;
    const size_t dst_off = ((size_t) slot * NKV_CARD + kvh) * HD + d;
    kv_k16[dst_off] = __float2half_rn(K[src_off]);
    kv_v16[dst_off] = __float2half_rn(V[src_off]);
}

__device__ __forceinline__ float block_max_128(float v, float* s_w) {
    v = warp_max(v);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    const float mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    __syncthreads();
    return mx;
}

template <bool IS_SWA>
static __global__ void __launch_bounds__(128) k_kv_store_kv8(
    const float* __restrict__ K, const float* __restrict__ V,
    int8_t* __restrict__ kv_k8, int8_t* __restrict__ kv_v8,
    __half* __restrict__ kv_ks, __half* __restrict__ kv_vs,
    int kv_cap, int pos0_imm, const int* __restrict__ pos0_dev) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;  // 0..127

    __shared__ float s_w[4];
    const int pos = (pos0_dev ? *pos0_dev : pos0_imm) + t;
    const int slot = IS_SWA ? (pos % kv_cap) : pos;

    const size_t src_off = ((size_t) t * NKV_CARD + kvh) * HD + d;
    const size_t dst_off = ((size_t) slot * NKV_CARD + kvh) * HD + d;
    const size_t sc_off  = (size_t) slot * NKV_CARD + kvh;

    // Quantize K head
    {
        const float kv = K[src_off];
        const float amax = block_max_128(fabsf(kv), s_w);
        const __half sh = __float2half_rn(amax * (1.0f / 127.0f));
        const float sf = __half2float(sh);
        int q = (sf > 0.0f) ? __float2int_rn(kv / sf) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        kv_k8[dst_off] = (int8_t) q;
        if (d == 0) kv_ks[sc_off] = sh;
    }

    // Quantize V head
    {
        const float vv = V[src_off];
        const float amax = block_max_128(fabsf(vv), s_w);
        const __half sh = __float2half_rn(amax * (1.0f / 127.0f));
        const float sf = __half2float(sh);
        int q = (sf > 0.0f) ? __float2int_rn(vv / sf) : 0;
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        kv_v8[dst_off] = (int8_t) q;
        if (d == 0) kv_vs[sc_off] = sh;
    }
}

// -----------------------------------------------------------------------------
// 3. Zero-Sink Relative-Bias Attention (FP16 KV and KV8 KV)
// -----------------------------------------------------------------------------

// Scalar FP16->FP32 unpack of 4 halfs from 64-bit uint2 (ZERO FP16x2 arithmetic!).
__device__ __forceinline__ void load_4_f16(const __half* ptr, float out[4]) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
    out[0] = __half2float(__ushort_as_half((unsigned short) (u.x & 0xFFFFu)));
    out[1] = __half2float(__ushort_as_half((unsigned short) (u.x >> 16)));
    out[2] = __half2float(__ushort_as_half((unsigned short) (u.y & 0xFFFFu)));
    out[3] = __half2float(__ushort_as_half((unsigned short) (u.y >> 16)));
}

// Unpack 4 signed int8s from one 32-bit coalesced load.
__device__ __forceinline__ void load_4_i8(const int8_t* ptr, float out[4]) {
    const int v = __ldg(reinterpret_cast<const int*>(ptr));
    out[0] = (float) (int8_t) (v & 0xFF);
    out[1] = (float) (int8_t) ((v >> 8) & 0xFF);
    out[2] = (float) (int8_t) ((v >> 16) & 0xFF);
    out[3] = (float) (int8_t) ((v >> 24) & 0xFF);
}

// Direct 1-stage attention kernel: 1 block (256 threads = 8 warps) per (kvh, t).
// Processes all Q_PER_KV = 3 query heads sharing the same KV head in registers!
// Exact zero-sink softmax merged at end of block (virtual sink: logit=0, V=0).
template <bool KV8, bool IS_SWA, bool HAS_GATE>
static __global__ void __launch_bounds__(256) k_ink_attn_direct(
    const float* __restrict__ Q, const float* __restrict__ rel_tab,
    const __half* __restrict__ kv_k16, const __half* __restrict__ kv_v16,
    const int8_t* __restrict__ kv_k8, const int8_t* __restrict__ kv_v8,
    const __half* __restrict__ kv_ks, const __half* __restrict__ kv_vs,
    const float* __restrict__ gate, float* __restrict__ att_out,
    int kv_cap, int pos0_imm, const int* __restrict__ pos0_dev) {
    static_assert(HD == 128 && Q_PER_KV == 3, "Inkling-2 GQA geometry");
    constexpr int NWARPS = 8;
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos = (pos0_dev ? *pos0_dev : pos0_imm) + t;
    const int k_start = IS_SWA ? max(0, q_pos - (SWA_WINDOW - 1)) : 0;
    const int h0 = kvh * Q_PER_KV;

    // Load all 3 query heads for this KV group into registers (4 dims/lane, pre-scaled by 1/sqrt(128))
    float q_reg[Q_PER_KV][4];
#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        const float4 qv = *reinterpret_cast<const float4*>(
            Q + ((size_t) t * NQ_CARD + (h0 + hh)) * HD + lane * 4);
        q_reg[hh][0] = qv.x * ATTN_SCALE;
        q_reg[hh][1] = qv.y * ATTN_SCALE;
        q_reg[hh][2] = qv.z * ATTN_SCALE;
        q_reg[hh][3] = qv.w * ATTN_SCALE;
    }

    float m[Q_PER_KV];
    float l[Q_PER_KV];
    float acc[Q_PER_KV][4];
#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        m[hh] = -1e38f;
        l[hh] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[hh][j] = 0.0f;
    }

    const size_t tab_row_base = (size_t) (t * NQ_CARD + h0) * (REL_EXTENT + 1);

    for (int kp = k_start + warp; kp <= q_pos; kp += NWARPS) {
        const int slot = IS_SWA ? (kp % kv_cap) : kp;
        const size_t kv_off = ((size_t) slot * NKV_CARD + kvh) * HD + lane * 4;
        const int dist = min(q_pos - kp, REL_EXTENT);

        float kf[4], vf[4];
        float ks = 1.0f, vs = 1.0f;
        if constexpr (KV8) {
            load_4_i8(kv_k8 + kv_off, kf);
            load_4_i8(kv_v8 + kv_off, vf);
            const size_t sc_off = (size_t) slot * NKV_CARD + kvh;
            ks = __half2float(__ldg(kv_ks + sc_off));
            vs = __half2float(__ldg(kv_vs + sc_off));
        } else {
            load_4_f16(kv_k16 + kv_off, kf);
            load_4_f16(kv_v16 + kv_off, vf);
        }

#pragma unroll
        for (int hh = 0; hh < Q_PER_KV; ++hh) {
            float dot = fmaf(q_reg[hh][0], kf[0],
                        fmaf(q_reg[hh][1], kf[1],
                        fmaf(q_reg[hh][2], kf[2], q_reg[hh][3] * kf[3])));
            dot = warp_sum(dot);
            if constexpr (KV8) dot *= ks;
            const float score = dot + __ldg(rel_tab + tab_row_base + (size_t) hh * (REL_EXTENT + 1) + dist);

            const float mn = (l[hh] > 0.0f) ? fmaxf(m[hh], score) : score;
            const float alpha = (l[hh] > 0.0f) ? expf(m[hh] - mn) : 0.0f;
            const float beta = expf(score - mn);
            const float beta_v = KV8 ? (beta * vs) : beta;
            l[hh] = fmaf(l[hh], alpha, beta);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = fmaf(acc[hh][j], alpha, beta_v * vf[j]);
            }
            m[hh] = mn;
        }
    }

    // Merge 8 warps + single virtual zero-sink (logit = 0.0f, V = 0)
    __shared__ float s_wm[NWARPS];
    __shared__ float s_wl[NWARPS];
    __shared__ float s_wa[NWARPS][HD];
    static_assert((2 * NWARPS + NWARPS * HD) * sizeof(float) <= 49152, "k_ink_attn_direct SMEM <= 48 KB");

#pragma unroll 1
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        __syncthreads();
        if (lane == 0) {
            s_wm[warp] = m[hh];
            s_wl[warp] = l[hh];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_wa[warp][lane * 4 + j] = acc[hh][j];
        }
        __syncthreads();

        if (tid < HD) {
            // Initialize global max M = 0.0f for the virtual zero-logit sink!
            float M = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (s_wl[w] > 0.0f) M = fmaxf(M, s_wm[w]);
            }
            // Virtual sink contributes exp(0 - M) to denominator and 0 to numerator!
            float L = expf(-M);
            float A = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (s_wl[w] > 0.0f) {
                    const float e = expf(s_wm[w] - M);
                    L = fmaf(s_wl[w], e, L);
                    A = fmaf(s_wa[w][tid], e, A);
                }
            }
            float out_val = A / L;
            const size_t out_off = ((size_t) t * NQ_CARD + (h0 + hh)) * HD + tid;
            if constexpr (HAS_GATE) {
                const float g = gate[out_off];
                out_val *= 1.0f / (1.0f + expf(-g));
            }
            att_out[out_off] = out_val;
        }
    }
}

// Split-K Stage 1: grid(n_splits, T, NKV_CARD), block(128 = 4 warps).
// Writes per-split partial (acc[0..127], m, l) WITHOUT sink into att_part.
template <bool KV8, bool IS_SWA>
static __global__ void __launch_bounds__(128) k_ink_attn_split(
    const float* __restrict__ Q, const float* __restrict__ rel_tab,
    const __half* __restrict__ kv_k16, const __half* __restrict__ kv_v16,
    const int8_t* __restrict__ kv_k8, const int8_t* __restrict__ kv_v8,
    const __half* __restrict__ kv_ks, const __half* __restrict__ kv_vs,
    float* __restrict__ att_part, int n_splits,
    int kv_cap, int pos0_imm, const int* __restrict__ pos0_dev) {
    constexpr int NWARPS = 4;
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int kvh = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q_pos = (pos0_dev ? *pos0_dev : pos0_imm) + t;
    const int k_start = IS_SWA ? max(0, q_pos - (SWA_WINDOW - 1)) : 0;
    const int total_len = q_pos - k_start + 1;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int p0 = k_start + s * chunk;
    const int p1 = min(q_pos + 1, p0 + chunk);
    const int h0 = kvh * Q_PER_KV;

    if (p0 >= p1) {
#pragma unroll
        for (int hh = 0; hh < Q_PER_KV; ++hh) {
            float* dst = att_part + (((size_t) t * NQ_CARD + (h0 + hh)) * n_splits + s) * (HD + 2);
            dst[tid] = 0.0f;
            if (tid == 0) {
                dst[HD] = -1e38f;
                dst[HD + 1] = 0.0f;
            }
        }
        return;
    }

    float q_reg[Q_PER_KV][4];
#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        const float4 qv = *reinterpret_cast<const float4*>(
            Q + ((size_t) t * NQ_CARD + (h0 + hh)) * HD + lane * 4);
        q_reg[hh][0] = qv.x * ATTN_SCALE;
        q_reg[hh][1] = qv.y * ATTN_SCALE;
        q_reg[hh][2] = qv.z * ATTN_SCALE;
        q_reg[hh][3] = qv.w * ATTN_SCALE;
    }

    float m[Q_PER_KV];
    float l[Q_PER_KV];
    float acc[Q_PER_KV][4];
#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        m[hh] = -1e38f;
        l[hh] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[hh][j] = 0.0f;
    }

    const size_t tab_row_base = (size_t) (t * NQ_CARD + h0) * (REL_EXTENT + 1);

    for (int kp = p0 + warp; kp < p1; kp += NWARPS) {
        const int slot = IS_SWA ? (kp % kv_cap) : kp;
        const size_t kv_off = ((size_t) slot * NKV_CARD + kvh) * HD + lane * 4;
        const int dist = min(q_pos - kp, REL_EXTENT);

        float kf[4], vf[4];
        float ks = 1.0f, vs = 1.0f;
        if constexpr (KV8) {
            load_4_i8(kv_k8 + kv_off, kf);
            load_4_i8(kv_v8 + kv_off, vf);
            const size_t sc_off = (size_t) slot * NKV_CARD + kvh;
            ks = __half2float(__ldg(kv_ks + sc_off));
            vs = __half2float(__ldg(kv_vs + sc_off));
        } else {
            load_4_f16(kv_k16 + kv_off, kf);
            load_4_f16(kv_v16 + kv_off, vf);
        }

#pragma unroll
        for (int hh = 0; hh < Q_PER_KV; ++hh) {
            float dot = fmaf(q_reg[hh][0], kf[0],
                        fmaf(q_reg[hh][1], kf[1],
                        fmaf(q_reg[hh][2], kf[2], q_reg[hh][3] * kf[3])));
            dot = warp_sum(dot);
            if constexpr (KV8) dot *= ks;
            const float score = dot + __ldg(rel_tab + tab_row_base + (size_t) hh * (REL_EXTENT + 1) + dist);

            const float mn = (l[hh] > 0.0f) ? fmaxf(m[hh], score) : score;
            const float alpha = (l[hh] > 0.0f) ? expf(m[hh] - mn) : 0.0f;
            const float beta = expf(score - mn);
            const float beta_v = KV8 ? (beta * vs) : beta;
            l[hh] = fmaf(l[hh], alpha, beta);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = fmaf(acc[hh][j], alpha, beta_v * vf[j]);
            }
            m[hh] = mn;
        }
    }

    __shared__ float s_wm[NWARPS];
    __shared__ float s_wl[NWARPS];
    __shared__ float s_wa[NWARPS][HD];
    static_assert((2 * NWARPS + NWARPS * HD) * sizeof(float) <= 49152, "k_ink_attn_split SMEM <= 48 KB");

#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        __syncthreads();
        if (lane == 0) {
            s_wm[warp] = m[hh];
            s_wl[warp] = l[hh];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_wa[warp][lane * 4 + j] = acc[hh][j];
        }
        __syncthreads();

        float* dst = att_part + (((size_t) t * NQ_CARD + (h0 + hh)) * n_splits + s) * (HD + 2);
        float M = -1e38f;
        bool any = false;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (s_wl[w] > 0.0f) {
                M = any ? fmaxf(M, s_wm[w]) : s_wm[w];
                any = true;
            }
        }
        float A = 0.0f;
        float L = 0.0f;
        if (any) {
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                if (s_wl[w] > 0.0f) {
                    const float e = expf(s_wm[w] - M);
                    A = fmaf(s_wa[w][tid], e, A);
                    L = fmaf(s_wl[w], e, L);
                }
            }
        }
        dst[tid] = A;
        if (tid == 0) {
            dst[HD] = M;
            dst[HD + 1] = L;
        }
    }
}

// Split-K Stage 2: merge n_splits + ONE virtual zero-sink (logit = 0.0f, V = 0).
template <bool HAS_GATE>
static __global__ void __launch_bounds__(128) k_ink_attn_merge(
    const float* __restrict__ att_part, const float* __restrict__ gate,
    float* __restrict__ att_out, int n_splits) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;

    const float* ps = att_part + ((size_t) t * NQ_CARD + h) * n_splits * (HD + 2);

    // Virtual zero-sink sets initial max M = 0.0f
    float M = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = ps[(size_t) s * (HD + 2) + HD + 1];
        if (ls > 0.0f) M = fmaxf(M, ps[(size_t) s * (HD + 2) + HD]);
    }

    float L = expf(-M);
    float A = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* p = ps + (size_t) s * (HD + 2);
        const float ls = p[HD + 1];
        if (ls > 0.0f) {
            const float e = expf(p[HD] - M);
            A = fmaf(p[d], e, A);
            L = fmaf(ls, e, L);
        }
    }

    float out_val = A / L;
    const size_t out_off = ((size_t) t * NQ_CARD + h) * HD + d;
    if constexpr (HAS_GATE) {
        const float g = gate[out_off];
        out_val *= 1.0f / (1.0f + expf(-g));
    }
    att_out[out_off] = out_val;
}

// -----------------------------------------------------------------------------
// 4. Standalone Sigmoid Output Gate: att_out[i] *= sigmoid(gate[i])
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) k_attn_sigmoid_gate(
    float* __restrict__ att_out, const float* __restrict__ gate, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    att_out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

}  // namespace detail

// =============================================================================
// Public Host Launch Wrappers (namespace ink)
// =============================================================================

inline void build_rel_tab(const float* Rcur, const float* attn_rel_bias,
                          const float* sink, float* rel_tab, int T,
                          cudaStream_t st, int nq_card = NQ_CARD) {
    if (T <= 0 || nq_card <= 0) return;
    const dim3 grid(8, nq_card, T);
    detail::k_build_rel_tab<<<grid, 128, 0, st>>>(Rcur, attn_rel_bias, sink, rel_tab, nq_card);
}

inline void kv_store_fp16(const float* K, const float* V,
                          __half* kv_k16, __half* kv_v16,
                          int kv_cap, bool is_swa, int T,
                          int pos0_imm, const int* pos0_dev, cudaStream_t st) {
    if (T <= 0) return;
    const dim3 grid(NKV_CARD, T);
    if (is_swa) detail::k_kv_store_fp16<true><<<grid, 128, 0, st>>>(K, V, kv_k16, kv_v16, kv_cap, pos0_imm, pos0_dev);
    else        detail::k_kv_store_fp16<false><<<grid, 128, 0, st>>>(K, V, kv_k16, kv_v16, kv_cap, pos0_imm, pos0_dev);
}

inline void kv_store_kv8(const float* K, const float* V,
                         int8_t* kv_k8, int8_t* kv_v8,
                         __half* kv_ks, __half* kv_vs,
                         int kv_cap, bool is_swa, int T,
                         int pos0_imm, const int* pos0_dev, cudaStream_t st) {
    if (T <= 0) return;
    const dim3 grid(NKV_CARD, T);
    if (is_swa) detail::k_kv_store_kv8<true><<<grid, 128, 0, st>>>(K, V, kv_k8, kv_v8, kv_ks, kv_vs, kv_cap, pos0_imm, pos0_dev);
    else        detail::k_kv_store_kv8<false><<<grid, 128, 0, st>>>(K, V, kv_k8, kv_v8, kv_ks, kv_vs, kv_cap, pos0_imm, pos0_dev);
}

// Unified KV store dispatcher (selects FP16 or KV8 based on kv8 flag).
inline void kv_store(const float* K, const float* V, bool kv8,
                     __half* kv_k16, __half* kv_v16,
                     int8_t* kv_k8, int8_t* kv_v8,
                     __half* kv_ks, __half* kv_vs,
                     int kv_cap, bool is_swa, int T,
                     int pos0_imm, const int* pos0_dev, cudaStream_t st) {
    if (kv8) {
        kv_store_kv8(K, V, kv_k8, kv_v8, kv_ks, kv_vs, kv_cap, is_swa, T, pos0_imm, pos0_dev, st);
    } else {
        kv_store_fp16(K, V, kv_k16, kv_v16, kv_cap, is_swa, T, pos0_imm, pos0_dev, st);
    }
}

// Unified Zero-Sink Relative-Bias Attention (supports FP16 KV and KV8 KV, SWA & Global,
// optional fused sigmoid gate, and automatic Split-K when att_part != nullptr on Global decode).
inline void inkling_attn(const float* Q, const float* rel_tab, bool kv8,
                         const __half* kv_k16, const __half* kv_v16,
                         const int8_t* kv_k8, const int8_t* kv_v8,
                         const __half* kv_ks, const __half* kv_vs,
                         float* att_out, int kv_cap, bool is_swa, int T,
                         int pos0_imm, const int* pos0_dev, cudaStream_t st,
                         const float* gate_opt = nullptr,
                         float* att_part_opt = nullptr, int n_splits = 0) {
    if (T <= 0) return;
    const bool has_gate = (gate_opt != nullptr);
    const bool use_split = (att_part_opt != nullptr && n_splits > 1 && n_splits <= ATTN_SPLIT_MAX);

    if (use_split) {
        const dim3 g1(n_splits, T, NKV_CARD);
        if (kv8) {
            if (is_swa) detail::k_ink_attn_split<true, true><<<g1, 128, 0, st>>>(Q, rel_tab, kv_k16, kv_v16, kv_k8, kv_v8, kv_ks, kv_vs, att_part_opt, n_splits, kv_cap, pos0_imm, pos0_dev);
            else        detail::k_ink_attn_split<true, false><<<g1, 128, 0, st>>>(Q, rel_tab, kv_k16, kv_v16, kv_k8, kv_v8, kv_ks, kv_vs, att_part_opt, n_splits, kv_cap, pos0_imm, pos0_dev);
        } else {
            if (is_swa) detail::k_ink_attn_split<false, true><<<g1, 128, 0, st>>>(Q, rel_tab, kv_k16, kv_v16, kv_k8, kv_v8, kv_ks, kv_vs, att_part_opt, n_splits, kv_cap, pos0_imm, pos0_dev);
            else        detail::k_ink_attn_split<false, false><<<g1, 128, 0, st>>>(Q, rel_tab, kv_k16, kv_v16, kv_k8, kv_v8, kv_ks, kv_vs, att_part_opt, n_splits, kv_cap, pos0_imm, pos0_dev);
        }
        const dim3 g2(NQ_CARD, T);
        if (has_gate) detail::k_ink_attn_merge<true><<<g2, 128, 0, st>>>(att_part_opt, gate_opt, att_out, n_splits);
        else          detail::k_ink_attn_merge<false><<<g2, 128, 0, st>>>(att_part_opt, nullptr, att_out, n_splits);
        return;
    }

    const dim3 gd(NKV_CARD, T);
#define INK_LAUNCH_ATTN(KV8V, SWAV, GATEV) \
    detail::k_ink_attn_direct<KV8V, SWAV, GATEV><<<gd, 256, 0, st>>>( \
        Q, rel_tab, kv_k16, kv_v16, kv_k8, kv_v8, kv_ks, kv_vs, gate_opt, att_out, kv_cap, pos0_imm, pos0_dev)

    if (kv8) {
        if (is_swa) {
            if (has_gate) INK_LAUNCH_ATTN(true, true, true);
            else          INK_LAUNCH_ATTN(true, true, false);
        } else {
            if (has_gate) INK_LAUNCH_ATTN(true, false, true);
            else          INK_LAUNCH_ATTN(true, false, false);
        }
    } else {
        if (is_swa) {
            if (has_gate) INK_LAUNCH_ATTN(false, true, true);
            else          INK_LAUNCH_ATTN(false, true, false);
        } else {
            if (has_gate) INK_LAUNCH_ATTN(false, false, true);
            else          INK_LAUNCH_ATTN(false, false, false);
        }
    }
#undef INK_LAUNCH_ATTN
}

inline void attn_sigmoid_gate(float* att_out, const float* gate, int T, int dim, cudaStream_t st) {
    if (T <= 0 || dim <= 0) return;
    const int n = T * dim;
    detail::k_attn_sigmoid_gate<<<(n + 255) / 256, 256, 0, st>>>(att_out, gate, n);
}

}  // namespace ink
