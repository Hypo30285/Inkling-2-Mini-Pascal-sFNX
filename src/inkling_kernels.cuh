// inkling_kernels.cuh — Pure-Pascal sm_61 core compute kernels for Inkling-2-Mini & DSpark.
// Strictly Pascal sm_61 ONLY: zero sm_70+, zero WMMA/MMA, zero FP16x2 arithmetic, zero BF16.
// Every kernel enforces <= 48 KB SMEM (static_assert), <= 64 regs/thread, 0 B local spills.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model.hpp"
#include "sm61_ops.cuh"

namespace ink {

namespace detail {

// Block-wide FP64 sum reduction for 256 threads (8 warps) using 64 B SMEM.
__device__ __forceinline__ double block_sum_256_f64(double v, double* s_warp) {
    v = warp_sum_f64(v);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    double sum = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_warp[w];
    __syncthreads();
    return sum;
}

// Block-wide sum reduction for 256 threads (8 warps) using 32 B SMEM.
__device__ __forceinline__ float block_sum_256(float v, float* s_warp) {
    v = warp_sum(v);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_warp[w];
    __syncthreads();
    return sum;
}

// Alignment-safe 32-bit load from 2-byte aligned block_q6_K via read-only cache.
__device__ __forceinline__ unsigned q6k_u32(const char* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (unsigned) __ldg(p16) | ((unsigned) __ldg(p16 + 1) << 16);
}

// Borrow-free 4-byte SIMD subtraction of 32 from four 6-bit unsigned values [0..63] -> [-32..+31].
__device__ __forceinline__ int q6k_signed4(unsigned u) {
    return (int) ((u + 0x60606060u) ^ 0x80808080u);
}

// Quantize one float into [-127, 127] int8 given amax and d = amax / 127.0f.
__device__ __forceinline__ int quant_i8_elem(float v, float inv_d) {
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// -----------------------------------------------------------------------------
// 1. RMSNorm (F32, optional weight) + Fused Quantize (Split-Q8 + BlockQ8_1)
// -----------------------------------------------------------------------------
constexpr int RMS_SMEM_MAX_DIM = 4608;
static_assert(RMS_SMEM_MAX_DIM * sizeof(float) + 64 <= 49152, "RMSNorm SMEM must stay <= 48 KB");

static __global__ void __launch_bounds__(256) k_rms_norm_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xt = x + (size_t) t * dim;
    float* yt = y + (size_t) t * dim;

    __shared__ double s_warp[8];
    double ss = 0.0;
    for (int i = tid; i < dim; i += 256) {
        const double v = (double) xt[i];
        ss = fma(v, v, ss);
    }
    const float inv = (float) rsqrt(block_sum_256_f64(ss, s_warp) / (double) dim + (double) eps);
    if (w) {
        for (int i = tid; i < dim; i += 256) yt[i] = xt[i] * inv * __ldg(w + i);
    } else {
        for (int i = tid; i < dim; i += 256) yt[i] = xt[i] * inv;
    }
}

// Single-read SMEM-buffered fused RMSNorm + Split-Q8 (+ optional F32 out + optional BlockQ8_1 + optional int32 xsum).
template <bool HAS_W, bool WRITE_Y, bool WRITE_Q81, bool WRITE_XSUM>
static __global__ void __launch_bounds__(256) k_rms_norm_quant_smem(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int8_t* __restrict__ xq, float* __restrict__ xd,
    BlockQ8_1* __restrict__ xq81, int* __restrict__ xsum, int dim, float eps) {
    static_assert(RMS_SMEM_MAX_DIM * sizeof(float) + 64 <= 49152, "k_rms_norm_quant_smem SMEM <= 48 KB");
    __shared__ float sx[RMS_SMEM_MAX_DIM];
    __shared__ double s_warp[8];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = dim >> 5;

    const float* xt = x + (size_t) t * dim;
    double ss = 0.0;
    for (int i = tid; i < dim; i += 256) {
        const float v = xt[i];
        sx[i] = v;
        const double vd = (double) v;
        ss = fma(vd, vd, ss);
    }
    const float inv = (float) rsqrt(block_sum_256_f64(ss, s_warp) / (double) dim + (double) eps);

    float* yt = WRITE_Y ? (y + (size_t) t * dim) : nullptr;
    int8_t* xqt = xq + (size_t) t * dim;
    float* xdt = xd + (size_t) t * nb;
    BlockQ8_1* q81t = WRITE_Q81 ? (xq81 + (size_t) t * nb) : nullptr;
    int* xsumt = WRITE_XSUM ? (xsum + (size_t) t * nb) : nullptr;

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float val = sx[idx] * inv;
        if constexpr (HAS_W) val *= __ldg(w + idx);
        if constexpr (WRITE_Y) yt[idx] = val;

        const float amax = warp_max(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = quant_i8_elem(val, inv_d);
        xqt[idx] = (int8_t) q;
        if (lane == 0) xdt[b] = d;
        if constexpr (WRITE_Q81 || WRITE_XSUM) {
            const int qsum = warp_sum_i32(q);
            if constexpr (WRITE_XSUM) {
                if (lane == 0) xsumt[b] = qsum;
            }
            if constexpr (WRITE_Q81) {
                BlockQ8_1* dst = q81t + b;
                dst->qs[lane] = (int8_t) q;
                if (lane == 0) {
                    dst->d = __half_as_ushort(__float2half_rn(d));
                    dst->s = __half_as_ushort(__float2half_rn(d * (float) qsum));
                }
            }
        }
    }
}

// Fallback for dim > RMS_SMEM_MAX_DIM (reads x twice from L2, zero large SMEM).
template <bool HAS_W, bool WRITE_Y, bool WRITE_Q81, bool WRITE_XSUM>
static __global__ void __launch_bounds__(256) k_rms_norm_quant_large(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int8_t* __restrict__ xq, float* __restrict__ xd,
    BlockQ8_1* __restrict__ xq81, int* __restrict__ xsum, int dim, float eps) {
    __shared__ double s_warp[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = dim >> 5;

    const float* xt = x + (size_t) t * dim;
    double ss = 0.0;
    for (int i = tid; i < dim; i += 256) {
        const double v = (double) xt[i];
        ss = fma(v, v, ss);
    }
    const float inv = (float) rsqrt(block_sum_256_f64(ss, s_warp) / (double) dim + (double) eps);

    float* yt = WRITE_Y ? (y + (size_t) t * dim) : nullptr;
    int8_t* xqt = xq + (size_t) t * dim;
    float* xdt = xd + (size_t) t * nb;
    BlockQ8_1* q81t = WRITE_Q81 ? (xq81 + (size_t) t * nb) : nullptr;
    int* xsumt = WRITE_XSUM ? (xsum + (size_t) t * nb) : nullptr;

    for (int b = warp; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        float val = xt[idx] * inv;
        if constexpr (HAS_W) val *= __ldg(w + idx);
        if constexpr (WRITE_Y) yt[idx] = val;

        const float amax = warp_max(fabsf(val));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = quant_i8_elem(val, inv_d);
        xqt[idx] = (int8_t) q;
        if (lane == 0) xdt[b] = d;
        if constexpr (WRITE_Q81 || WRITE_XSUM) {
            const int qsum = warp_sum_i32(q);
            if constexpr (WRITE_XSUM) {
                if (lane == 0) xsumt[b] = qsum;
            }
            if constexpr (WRITE_Q81) {
                BlockQ8_1* dst = q81t + b;
                dst->qs[lane] = (int8_t) q;
                if (lane == 0) {
                    dst->d = __half_as_ushort(__float2half_rn(d));
                    dst->s = __half_as_ushort(__float2half_rn(d * (float) qsum));
                }
            }
        }
    }
}

// Standalone Split-Q8 (+ optional BlockQ8_1) activation quantizer.
template <bool WRITE_Q81>
static __global__ void __launch_bounds__(256) k_quant_split_q8(
    const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xd,
    BlockQ8_1* __restrict__ xq81, int total_blocks) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    const float val = x[(size_t) blk * 32 + lane];
    const float amax = warp_max(fabsf(val));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = quant_i8_elem(val, inv_d);
    xq[(size_t) blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[blk] = d;
    if constexpr (WRITE_Q81) {
        const int qsum = warp_sum_i32(q);
        BlockQ8_1* dst = xq81 + blk;
        dst->qs[lane] = (int8_t) q;
        if (lane == 0) {
            dst->d = __half_as_ushort(__float2half_rn(d));
            dst->s = __half_as_ushort(__float2half_rn(d * (float) qsum));
        }
    }
}

// Per-head RMSNorm (supports parameter-free V RMSNorm with w==nullptr and DSpark Q/K norm).
// 1 block of 128 threads per (head, token) when hd == 128 (in-place safe).
template <bool HAS_W>
static __global__ void __launch_bounds__(128) k_rms_norm_head128(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int n_heads, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t off = ((size_t) t * n_heads + h) * 128 + d;
    const float v = x[off];

    double ss = warp_sum_f64((double) v * (double) v);
    __shared__ double s_w[4];
    if ((d & 31) == 0) s_w[d >> 5] = ss;
    __syncthreads();
    const double total_ss = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float inv = (float) rsqrt(total_ss * (1.0 / 128.0) + (double) eps);
    float out = v * inv;
    if constexpr (HAS_W) out *= __ldg(w + d);
    y[off] = out;
}

template <bool HAS_W>
static __global__ void __launch_bounds__(128) k_rms_norm_head_gen(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int n_heads, int hd, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * n_heads + h) * hd;

    float ss = 0.0f;
    for (int d = tid; d < hd; d += 128) {
        const float v = x[base + d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float) hd + eps);
    for (int d = tid; d < hd; d += 128) {
        float out = x[base + d] * inv;
        if constexpr (HAS_W) out *= __ldg(w + d);
        y[base + d] = out;
    }
}

// -----------------------------------------------------------------------------
// 2. AttnRes Depth Mixer (exact inkling2.cpp lines 176-206)
// -----------------------------------------------------------------------------
// blocks holds n_blocks already-RMS-normed [T, N_EMB] vectors at stride block_stride;
// cur is unnormalized [T, N_EMB]; query is [n_queries, N_EMB].
// Computes states = [blocks[0..n_blocks-1], rms_norm(cur)], scores = dot(states, query)/sqrt(N_EMB),
// w = softmax(scores), out[q, t, :] = sum_m w[m] * states[m, t, :].
constexpr int ATTN_RES_MAX_M = 32;
static_assert(N_EMB * sizeof(float) + (2 * ATTN_RES_MAX_M + 8) * sizeof(double) <= 49152, "AttnRes SMEM <= 48 KB");

static __global__ void __launch_bounds__(256) k_attn_res_mix(
    const float* __restrict__ blocks, int n_blocks, size_t block_stride,
    const float* __restrict__ cur, const float* __restrict__ query,
    float* __restrict__ out, size_t out_q_stride, int T, float eps) {
    const int q = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float s_q[N_EMB];
    __shared__ double s_warp[8];
    __shared__ double s_score[ATTN_RES_MAX_M];
    __shared__ double s_w[ATTN_RES_MAX_M];

    const float* qv = query + (size_t) q * N_EMB;
    const float* ct = cur + (size_t) t * N_EMB;

    // Pass 0: cache query[q] in SMEM + compute FP64 cur dot and sum-of-squares simultaneously
    double cur_dot = 0.0;
    double cur_ss = 0.0;
    for (int i = tid; i < N_EMB; i += 256) {
        const float qi = __ldg(qv + i);
        const float ci = ct[i];
        s_q[i] = qi;
        cur_dot = fma((double) ci, (double) qi, cur_dot);
        cur_ss  = fma((double) ci, (double) ci, cur_ss);
    }
    const double total_cur_dot = block_sum_256_f64(cur_dot, s_warp);
    const double total_cur_ss = block_sum_256_f64(cur_ss, s_warp);
    const double cur_inv = rsqrt(total_cur_ss * (1.0 / (double) N_EMB) + (double) eps);
    const double inv_sqrt_n = rsqrt((double) N_EMB);

    if (tid == 0) {
        s_score[n_blocks] = (total_cur_dot * cur_inv) * inv_sqrt_n;
    }

    // Score each pre-normed block against s_q in FP64
    for (int b = 0; b < n_blocks; ++b) {
        const float* bt = blocks + (size_t) b * block_stride + (size_t) t * N_EMB;
        double dot = 0.0;
        for (int i = tid; i < N_EMB; i += 256) {
            dot = fma((double) bt[i], (double) s_q[i], dot);
        }
        const double total_dot = block_sum_256_f64(dot, s_warp);
        if (tid == 0) s_score[b] = total_dot * inv_sqrt_n;
    }
    __syncthreads();

    // FP64 Softmax over M = n_blocks + 1 states (zero pass-over-pass softmax drift across 3 loops)
    if (tid == 0) {
        const int M = n_blocks + 1;
        double mx = s_score[0];
        for (int m = 1; m < M; ++m) mx = fmax(mx, s_score[m]);
        double z = 0.0;
        for (int m = 0; m < M; ++m) {
            const double e = exp(s_score[m] - mx);
            s_w[m] = e;
            z += e;
        }
        const double inv_z = 1.0 / z;
        for (int m = 0; m < n_blocks; ++m) s_w[m] *= inv_z;
        s_w[n_blocks] = (s_w[n_blocks] * inv_z) * cur_inv;
    }
    __syncthreads();

    // FP64 weighted sum into out[q, t, :]
    float* ot = out + (size_t) q * out_q_stride + (size_t) t * N_EMB;
    const double w_cur = s_w[n_blocks];
    for (int i = tid; i < N_EMB; i += 256) {
        double acc = w_cur * (double) ct[i];
        for (int b = 0; b < n_blocks; ++b) {
            acc = fma(s_w[b], (double) blocks[(size_t) b * block_stride + (size_t) t * N_EMB + i], acc);
        }
        ot[i] = (float) acc;
    }
}

// -----------------------------------------------------------------------------
// 3. Looped Core Rank-64 Control Helpers (exact inkling2.cpp lines 263-273)
// -----------------------------------------------------------------------------
// Builds gate_in[t, 0..4607] = [rms_norm(cur[t], eps) ; rms_norm(message[t], eps)]
// and optionally quantizes directly to Split-Q8 (xq, xd).
template <bool WRITE_Q8>
static __global__ void __launch_bounds__(256) k_loop_ctrl_gate_in(
    const float* __restrict__ cur, const float* __restrict__ msg,
    float* __restrict__ gate_in, int8_t* __restrict__ xq, float* __restrict__ xd,
    float eps) {
    const int t = blockIdx.x;
    const int half = blockIdx.y;  // 0 = cur, 1 = msg
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    static_assert(N_EMB * sizeof(float) + 64 <= 49152, "loop_ctrl_gate_in SMEM <= 48 KB");
    __shared__ float sx[N_EMB];
    __shared__ double s_warp[8];

    const float* src = (half == 0 ? cur : msg) + (size_t) t * N_EMB;
    double ss = 0.0;
    for (int i = tid; i < N_EMB; i += 256) {
        const float v = src[i];
        sx[i] = v;
        const double vd = (double) v;
        ss = fma(vd, vd, ss);
    }
    const float inv = (float) rsqrt(block_sum_256_f64(ss, s_warp) / (double) N_EMB + (double) eps);

    constexpr int NB = N_EMB / 32;
    const size_t out_base = (size_t) t * (2 * N_EMB) + (size_t) half * N_EMB;
    const size_t blk_base = (size_t) t * (2 * NB) + (size_t) half * NB;

    if constexpr (!WRITE_Q8) {
        for (int i = tid; i < N_EMB; i += 256) {
            gate_in[out_base + i] = sx[i] * inv;
        }
    } else {
        for (int b = warp; b < NB; b += 8) {
            const int idx = b * 32 + lane;
            const float val = sx[idx] * inv;
            const float amax = warp_max(fabsf(val));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = quant_i8_elem(val, inv_d);
            xq[out_base + idx] = (int8_t) q;
            if (lane == 0) xd[blk_base + b] = d;
        }
    }
}

static __global__ void __launch_bounds__(256) k_loop_ctrl_combine(
    const float* __restrict__ cur, const float* __restrict__ msg,
    const float* __restrict__ gain_raw, const float* __restrict__ forget_raw,
    float* __restrict__ out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const double c = (double) cur[i];
    const double m = (double) msg[i];
    const double g = tanh((double) gain_raw[i]);
    const double f = tanh((double) forget_raw[i]);
    out[i] = (float) fma(g, m, (1.0 - f) * c);
}

// -----------------------------------------------------------------------------
// 4. Causal 4-Tap Short Convolution (exact inkling2.cpp:210-260, inkling2.cu:58-120)
// -----------------------------------------------------------------------------
template <bool HAS_DYN, bool HAS_RES, bool HAS_SNAP>
static __global__ void __launch_bounds__(128) k_short_conv4(
    const float* __restrict__ cur, const float* __restrict__ weight,
    const float* __restrict__ dyn, float* __restrict__ state,
    float* __restrict__ snap, size_t snap_stride,
    float* __restrict__ out, const float* __restrict__ res,
    int T, int C, int head_dim) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= C) return;

    const float4 wv = __ldg(reinterpret_cast<const float4*>(weight + (size_t) c * 4));
    float* st = state + (size_t) c * 3;
    float h0 = st[0];
    float h1 = st[1];
    float h2 = st[2];

    const int head = HAS_DYN ? (c / head_dim) : 0;
    const int n_heads = HAS_DYN ? (C / head_dim) : 1;
    // 1 / sqrt(5) static, 1 / sqrt(9) = 1/3 dynamic (exact FP64 recurrent convolution accumulation)
    const double scale = HAS_DYN ? (1.0 / 3.0) : 0.44721359549995793928;

    for (int t = 0; t < T; ++t) {
        const size_t idx = (size_t) t * C + c;
        const float x3 = cur[idx];
        double sum = fma((double) h0, (double) wv.x,
                     fma((double) h1, (double) wv.y,
                     fma((double) h2, (double) wv.z, (double) x3 * (double) wv.w)));

        if constexpr (HAS_DYN) {
            const float* dp = dyn + ((size_t) t * n_heads + head) * 4;
            // Exact inkling2.cu line 111: lag=0 -> x[3]=cur[t], lag=1 -> x[2]=h2, lag=2 -> x[1]=h1, lag=3 -> x[0]=h0
            sum = fma((double) x3, (double) dp[0], sum);
            sum = fma((double) h2, (double) dp[1], sum);
            sum = fma((double) h1, (double) dp[2], sum);
            sum = fma((double) h0, (double) dp[3], sum);
        }

        double y = scale * ((double) x3 + sum);
        if constexpr (HAS_RES) {
            y += (double) res[idx];
        }
        out[idx] = (float) y;

        // Shift recurrent history: [h0, h1, h2] -> [h1, h2, x3]
        h0 = h1;
        h1 = h2;
        h2 = x3;

        if constexpr (HAS_SNAP) {
            float* sp = snap + (size_t) t * snap_stride + (size_t) c * 3;
            sp[0] = h0;
            sp[1] = h1;
            sp[2] = h2;
        }
    }

    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
}

// -----------------------------------------------------------------------------
// 5. L2 Norm Clip (exact inkling2.cpp line 171) + Global Tau Scale
// -----------------------------------------------------------------------------
// Specialized dim == 16 (Rcur: half-warp = 16 lanes per head, zero SMEM).
template <bool HAS_SCALE, bool HAS_TAU>
static __global__ void __launch_bounds__(256) k_clip_l2_dim16(
    float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ tau, float threshold, int n_heads, int T) {
    const int hw = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    if (hw >= T * n_heads) return;

    const int t = hw / n_heads;
    const int h = hw % n_heads;
    const size_t off = (size_t) hw * 16 + lane16;

    float v = x[off];
    if constexpr (HAS_SCALE) v *= __ldg(scale + h * 16 + lane16);

    double ss = (double) v * (double) v;
    ss += shfl_xor_f64(ss, 8);
    ss += shfl_xor_f64(ss, 4);
    ss += shfl_xor_f64(ss, 2);
    ss += shfl_xor_f64(ss, 1);

    const double norm = sqrt(ss);
    double f = fmin(1.0, (double) threshold / fmax(norm, 1e-12));
    if constexpr (HAS_TAU) f *= (double) tau[t];
    x[off] = (float) ((double) v * f);
}

// Specialized dim == 128 (Qcur, Kcur: 1 warp per head, 4 elements/lane in registers, zero SMEM).
template <bool HAS_SCALE, bool HAS_TAU>
static __global__ void __launch_bounds__(256) k_clip_l2_dim128(
    float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ tau, float threshold, int n_heads, int T) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= T * n_heads) return;

    const int t = row / n_heads;
    const int h = row % n_heads;
    float* xp = x + (size_t) row * 128;

    float v0 = xp[lane + 0];
    float v1 = xp[lane + 32];
    float v2 = xp[lane + 64];
    float v3 = xp[lane + 96];
    if constexpr (HAS_SCALE) {
        const float* sp = scale + h * 128;
        v0 *= __ldg(sp + lane + 0);
        v1 *= __ldg(sp + lane + 32);
        v2 *= __ldg(sp + lane + 64);
        v3 *= __ldg(sp + lane + 96);
    }

    const double ss = warp_sum_f64(fma((double) v0, (double) v0,
                                   fma((double) v1, (double) v1,
                                   fma((double) v2, (double) v2, (double) v3 * (double) v3))));
    const double norm = sqrt(ss);
    double f = fmin(1.0, (double) threshold / fmax(norm, 1e-12));
    if constexpr (HAS_TAU) f *= (double) tau[t];
    const float ff = (float) f;

    xp[lane + 0] = v0 * ff;
    xp[lane + 32] = v1 * ff;
    xp[lane + 64] = v2 * ff;
    xp[lane + 96] = v3 * ff;
}

// General dim fallback (1 warp per head).
template <bool HAS_SCALE, bool HAS_TAU>
static __global__ void __launch_bounds__(256) k_clip_l2_gen(
    float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ tau, float threshold, int dim, int n_heads, int T) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= T * n_heads) return;

    const int t = row / n_heads;
    const int h = row % n_heads;
    float* xp = x + (size_t) row * dim;

    float ss = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float v = xp[d];
        if constexpr (HAS_SCALE) v *= __ldg(scale + h * dim + d);
        ss = fmaf(v, v, ss);
    }
    const float norm = sqrtf(warp_sum(ss));
    float f = fminf(1.0f, threshold / fmaxf(norm, 1e-12f));
    if constexpr (HAS_TAU) f *= tau[t];

    for (int d = lane; d < dim; d += 32) {
        float v = xp[d];
        if constexpr (HAS_SCALE) v *= __ldg(scale + h * dim + d);
        xp[d] = v * f;
    }
}

// Global tau(pos) = 1.0f + alpha * logf(fmaxf(1.0f, (float)(pos + 1) / (float)floor_val))
static __global__ void __launch_bounds__(128) k_compute_tau(
    int pos0_imm, const int* __restrict__ pos0_dev, float* __restrict__ tau_out,
    int T, float inv_floor, float alpha) {
    const int t = blockIdx.x * 128 + threadIdx.x;
    if (t >= T) return;
    const int pos = (pos0_dev ? *pos0_dev : pos0_imm) + t;
    const float ratio = fmaxf(1.0f, (float) (pos + 1) * inv_floor);
    tau_out[t] = fmaf(alpha, logf(ratio), 1.0f);
}

static __global__ void __launch_bounds__(256) k_apply_tau(
    float* __restrict__ x, const float* __restrict__ tau, int T, int row_dim) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= row_dim || t >= T) return;
    x[(size_t) t * row_dim + i] *= tau[t];
}

// -----------------------------------------------------------------------------
// 6. Dense __dp4a GEMV / Batched GEMM (Split-Q8S, Raw Q6_K, F32)
// -----------------------------------------------------------------------------

// Split-Q8S dense GEMV/GEMM: handles ANY n_in divisible by 32 and ANY T (1..4096).
// Each warp computes R_WARP output rows across up to TB tokens per blockIdx.y tile.
template <int R_WARP, int TB, bool HAS_BIAS, bool ADD_OUT>
static __global__ void __launch_bounds__(256) k_dense_q8s(
    const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const float* __restrict__ bias, float* __restrict__ out,
    int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R_WARP;
    const int t0 = blockIdx.y * TB;
    if (row0 >= n_out || t0 >= T) return;

    const int nb = n_in >> 5;
    const int nt = min(TB, T - t0);

    float acc[R_WARP][TB];
#pragma unroll
    for (int r = 0; r < R_WARP; ++r)
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) acc[r][tt] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        int4 wv[R_WARP];
        float dw[R_WARP];
#pragma unroll
        for (int r = 0; r < R_WARP; ++r) {
            const int row = min(row0 + r, n_out - 1);
            wv[r] = __ldg(reinterpret_cast<const int4*>(wq + (size_t) row * n_in + c));
            dw[r] = __half2float(__ushort_as_half(__ldg(wd + (size_t) row * nb + b)));
        }

#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const int t = t0 + tt;
            const int4 av = *reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c);
            const float da = xd[(size_t) t * nb + b];
#pragma unroll
            for (int r = 0; r < R_WARP; ++r) {
                int s = __dp4a(wv[r].x, av.x, 0);
                s = __dp4a(wv[r].y, av.y, s);
                s = __dp4a(wv[r].z, av.z, s);
                s = __dp4a(wv[r].w, av.w, s);
                acc[r][tt] = fmaf(dw[r] * da, (float) s, acc[r][tt]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R_WARP; ++r) {
        const int row = row0 + r;
        if (row >= n_out) break;
        const float bval = HAS_BIAS ? __ldg(bias + row) : 0.0f;
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const float v = warp_sum(acc[r][tt]) + bval;
            if (lane == 0) {
                float* dst = out + (size_t) (t0 + tt) * n_out + row;
                if constexpr (ADD_OUT) *dst += v;
                else *dst = v;
            }
        }
    }
}

// Split-Q4S (Q4_0 / Q4_1) dense GEMV/GEMM: handles ANY n_in divisible by 32 and ANY T.
// 8 lanes per output row (32 rows per 256-thread CTA): 1 uint4 load = full 32-elem block.
// On Inkling N_EMB=2304 (72 blocks = 8 * 9), achieves 100% lane utilization and 0 B spills.
template <int TB, bool IS_Q4_1, bool HAS_BIAS, bool ADD_OUT>
static __global__ void __launch_bounds__(256, 4) k_dense_q4s(
    const uint8_t* __restrict__ wqs, const uint16_t* __restrict__ wd, const uint16_t* __restrict__ wm,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const float* __restrict__ bias, float* __restrict__ out,
    int n_out, int n_in, int T) {
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int lane8 = threadIdx.x & 7;
    const int t0 = blockIdx.y * TB;
    if (row >= n_out || t0 >= T) return;

    const int nb = n_in >> 5;
    const int row_qbytes = n_in >> 1;
    const int nt = min(TB, T - t0);

    const uint8_t* r_qs = wqs + (size_t) row * row_qbytes;
    const uint16_t* r_d = wd + (size_t) row * nb;
    const uint16_t* r_m = IS_Q4_1 ? (wm + (size_t) row * nb) : nullptr;

    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;

#pragma unroll 1
    for (int b = lane8; b < nb; b += 8) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(r_qs + (size_t) b * 16));
        const float dw = __half2float(__ushort_as_half(__ldg(r_d + b)));
        const float mw = IS_Q4_1 ? __half2float(__ushort_as_half(__ldg(r_m + b))) : 0.0f;
        const int qxl = (int) (qv.x & 0x0F0F0F0Fu), qxh = (int) ((qv.x >> 4) & 0x0F0F0F0Fu);
        const int qyl = (int) (qv.y & 0x0F0F0F0Fu), qyh = (int) ((qv.y >> 4) & 0x0F0F0F0Fu);
        const int qzl = (int) (qv.z & 0x0F0F0F0Fu), qzh = (int) ((qv.z >> 4) & 0x0F0F0F0Fu);
        const int qwl = (int) (qv.w & 0x0F0F0F0Fu), qwh = (int) ((qv.w >> 4) & 0x0F0F0F0Fu);

#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const int t = t0 + tt;
            const int8_t* xqt = xq + (size_t) t * n_in + b * 32;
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

            int asum = __dp4a(0x01010101, al.x, 0);
            asum = __dp4a(0x01010101, al.y, asum);
            asum = __dp4a(0x01010101, al.z, asum);
            asum = __dp4a(0x01010101, al.w, asum);
            asum = __dp4a(0x01010101, ah.x, asum);
            asum = __dp4a(0x01010101, ah.y, asum);
            asum = __dp4a(0x01010101, ah.z, asum);
            asum = __dp4a(0x01010101, ah.w, asum);

            const float da = xd[(size_t) t * nb + b];
            if constexpr (IS_Q4_1) {
                acc[tt] = fmaf(dw * da, (float) s, fmaf(mw * da, (float) asum, acc[tt]));
            } else {
                acc[tt] = fmaf(dw * da, (float) (s - 8 * asum), acc[tt]);
            }
        }
    }

    const float bval = HAS_BIAS ? __ldg(bias + row) : 0.0f;
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        float v = acc[tt];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane8 == 0) {
            float* dst = out + (size_t) (t0 + tt) * n_out + row;
            if constexpr (ADD_OUT) *dst += (v + bval);
            else *dst = (v + bval);
        }
    }
}

// Raw Q6_K dense GEMV/GEMM (n_in divisible by 256).
// LPR = 4 lanes per output row -> 64 rows per 256-thread block, zero idle lanes!
// Supports BOTH BlockQ8_1 activations (USE_Q81=true) and Split-Q8 (USE_Q81=false).
// Strict <= 64 regs/thread and 0 B spills via sequential quarter-block dots & rolled token tile.
template <int TB, bool USE_Q81, bool HAS_BIAS, bool ADD_OUT>
static __global__ void __launch_bounds__(256, 4) k_dense_q6k(
    const char* __restrict__ wp, size_t row_bytes,
    const BlockQ8_1* __restrict__ xq81, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    const float* __restrict__ bias, float* __restrict__ out,
    int n_out, int n_in, int T) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;  // 64
    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    const int t0 = blockIdx.y * TB;
    if (row >= n_out || t0 >= T) return;

    const int nt = min(TB, T - t0);
    const int n_blk = n_in >> 8;     // n_in / 256
    const int nb32 = n_in >> 5;      // n_in / 32
    const int h = (lane4 >> 1) & 1;  // 0 or 1 (128-weight half)
    const int is = lane4 & 1;        // 0 or 1 (16-weight sub-half)
    const char* wrow = wp + (size_t) row * row_bytes;
    const int ql_off = 64 * h + 16 * is;
    const int qh_off = 128 + 32 * h + 16 * is;
    const int sc_off = 192 + 8 * h + is;

    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;

#pragma unroll 1
    for (int b = 0; b < n_blk; ++b) {
        const char* blk = wrow + (size_t) b * 210;
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + sc_off);
        const float d_sc0 = d * (float) __ldg(sc_p + 0);
        const float d_sc1 = d * (float) __ldg(sc_p + 2);
        const float d_sc2 = d * (float) __ldg(sc_p + 4);
        const float d_sc3 = d * (float) __ldg(sc_p + 6);

        const int q8_base = b * 8 + h * 4;
        const int x_base = b * 256 + h * 128 + is * 16;

        // Process 4 weights per word step across all nt tokens: keeps live registers <= 56 with 0 spills!
#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const int t = t0 + tt;
            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            float d8_0, d8_1, d8_2, d8_3;

            if constexpr (USE_Q81) {
                const BlockQ8_1* yb = xq81 + (size_t) t * nb32 + q8_base;
                const int aoff = is * 4;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned vl0 = q6k_u32(blk + ql_off + 4 * w);
                    const unsigned vl1 = q6k_u32(blk + ql_off + 32 + 4 * w);
                    const unsigned vh  = q6k_u32(blk + qh_off + 4 * w);
                    d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)),
                                reinterpret_cast<const int*>(yb[0].qs)[aoff + w], d0);
                    d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)),
                                reinterpret_cast<const int*>(yb[1].qs)[aoff + w], d1);
                    d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)),
                                reinterpret_cast<const int*>(yb[2].qs)[aoff + w], d2);
                    d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)),
                                reinterpret_cast<const int*>(yb[3].qs)[aoff + w], d3);
                }
                d8_0 = __half2float(__ushort_as_half(yb[0].d));
                d8_1 = __half2float(__ushort_as_half(yb[1].d));
                d8_2 = __half2float(__ushort_as_half(yb[2].d));
                d8_3 = __half2float(__ushort_as_half(yb[3].d));
            } else {
                const int8_t* xqt = xq + (size_t) t * n_in + x_base;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const unsigned vl0 = q6k_u32(blk + ql_off + 4 * w);
                    const unsigned vl1 = q6k_u32(blk + ql_off + 32 + 4 * w);
                    const unsigned vh  = q6k_u32(blk + qh_off + 4 * w);
                    d0 = __dp4a(q6k_signed4((vl0 & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)),
                                reinterpret_cast<const int*>(xqt + 0)[w], d0);
                    d1 = __dp4a(q6k_signed4((vl1 & 0x0F0F0F0Fu) | ((vh << 2) & 0x30303030u)),
                                reinterpret_cast<const int*>(xqt + 32)[w], d1);
                    d2 = __dp4a(q6k_signed4(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)),
                                reinterpret_cast<const int*>(xqt + 64)[w], d2);
                    d3 = __dp4a(q6k_signed4(((vl1 >> 4) & 0x0F0F0F0Fu) | ((vh >> 2) & 0x30303030u)),
                                reinterpret_cast<const int*>(xqt + 96)[w], d3);
                }
                const float* xdt = xd + (size_t) t * nb32 + q8_base;
                d8_0 = xdt[0];
                d8_1 = xdt[1];
                d8_2 = xdt[2];
                d8_3 = xdt[3];
            }
            const float gsum = fmaf(d8_0 * d_sc0, (float) d0,
                               fmaf(d8_1 * d_sc1, (float) d1,
                               fmaf(d8_2 * d_sc2, (float) d2, (d8_3 * d_sc3) * (float) d3)));
            if constexpr (TB == 1) {
                acc[0] += gsum;
            } else if constexpr (TB == 2) {
                if (tt == 0) acc[0] += gsum;
                else         acc[1] += gsum;
            } else {
                if (tt == 0)      acc[0] += gsum;
                else if (tt == 1) acc[1] += gsum;
                else if (tt == 2) acc[2] += gsum;
                else              acc[3] += gsum;
            }
        }
    }

    const float bval = HAS_BIAS ? __ldg(bias + row) : 0.0f;
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        float v = acc[tt];
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane4 == 0) {
            float* dst = out + (size_t) (t0 + tt) * n_out + row;
            if constexpr (ADD_OUT) *dst += (v + bval);
            else *dst = (v + bval);
        }
    }
}

// F32 dense GEMV/GEMM (1 warp per output row, float4 vectorized when n_in % 4 == 0).
template <int TB, bool HAS_BIAS, bool ADD_OUT>
static __global__ void __launch_bounds__(256) k_dense_f32(
    const float* __restrict__ W, const float* __restrict__ x,
    const float* __restrict__ bias, float* __restrict__ out,
    int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * TB;
    if (row >= n_out || t0 >= T) return;

    const int nt = min(TB, T - t0);
    const float* wr = W + (size_t) row * n_in;

    float acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0f;

    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        for (int c = lane; c < n4; c += 32) {
            const float4 wv = __ldg(w4 + c);
#pragma unroll
            for (int tt = 0; tt < TB; ++tt) {
                if (tt >= nt) break;
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + tt) * n_in)[c];
                acc[tt] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[tt]))));
            }
        }
    } else {
        for (int c = lane; c < n_in; c += 32) {
            const float wv = __ldg(wr + c);
#pragma unroll
            for (int tt = 0; tt < TB; ++tt) {
                if (tt >= nt) break;
                acc[tt] = fmaf(wv, x[(size_t) (t0 + tt) * n_in + c], acc[tt]);
            }
        }
    }

    const float bval = HAS_BIAS ? __ldg(bias + row) : 0.0f;
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        const float v = warp_sum(acc[tt]) + bval;
        if (lane == 0) {
            float* dst = out + (size_t) (t0 + tt) * n_out + row;
            if constexpr (ADD_OUT) *dst += v;
            else *dst = v;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Final Logit Softcap + Per-Card Argmax + Elementwise Add
// -----------------------------------------------------------------------------
static __global__ void __launch_bounds__(256) k_logit_softcap(
    float* __restrict__ logits, int total, float cap, float inv_cap) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    logits[i] = cap * tanhf(logits[i] * inv_cap);
}

// 1 block of 256 threads (8 warps) per token row t -> exact deterministic argmax over valid unpadded vocab.
static __global__ void __launch_bounds__(256) k_argmax_rows(
    const float* __restrict__ logits, int n_vocab_card, int vocab0, int n_valid,
    float* __restrict__ best_val, int* __restrict__ best_idx) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + (size_t) t * n_vocab_card;
    float bv = -INFINITY;
    int bi = -1;

    for (int i = tid; i < n_valid; i += 256) {
        const float v = row[i];
        if (v > bv || (v == bv && (bi < 0 || i < bi))) {
            bv = v;
            bi = i;
        }
    }

    // Warp reduction (lower index breaks ties)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if (lane == 0) {
        s_v[warp] = bv;
        s_i[warp] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = -INFINITY;
        int fi = -1;
        for (int w = 0; w < 8; ++w) {
            const float wv = s_v[w];
            const int wi = s_i[w];
            if (wi >= 0 && (wv > fv || (wv == fv && (fi < 0 || wi < fi)))) {
                fv = wv;
                fi = wi;
            }
        }
        best_val[t] = fv;
        best_idx[t] = (fi >= 0) ? (vocab0 + fi) : -1;
    }
}

static __device__ __forceinline__ unsigned tk_key(float v) {
    if (!isfinite(v)) return 0u;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f for deterministic ID tie-break
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pure-Pascal sm_61 GPU Top-128 selector with sparse in-place repetition/presence/frequency penalties.
// One CTA (512 threads) per verify row; zero Volta __match_any_sync, zero register spills.
static __global__ void __launch_bounds__(512) k_topk_rows(
    float* __restrict__ logits,
    int n_vocab_card,
    int vocab0,
    int n_valid,
    const int* __restrict__ pen_tok,
    const int* __restrict__ pen_cnt,
    const int* __restrict__ pen_n,
    int pen_stride,
    const float* __restrict__ pen_par,
    float* __restrict__ out_v,
    int* __restrict__ out_i) {
    constexpr int T_THR = 512;
    constexpr int T_N   = 128;
    constexpr int T_CAP = 256;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (n_valid <= 0) {
        if (tid < T_N) {
            out_v[row * T_N + tid] = -INFINITY;
            out_i[row * T_N + tid] = -1;
        }
        return;
    }

    float* L = logits + (size_t) row * (size_t) n_vocab_card;

    // 1. Sparse in-place penalties on this card's vocabulary slice (O(penalty_last_n), zero full-vocab scan)
    if (pen_n != nullptr && pen_par != nullptr) {
        const int np = pen_n[row];
        if (np > 0) {
            const float repeat  = pen_par[row * 3 + 0];
            const float freq    = pen_par[row * 3 + 1];
            const float present = pen_par[row * 3 + 2];
            const int* rtok = pen_tok + (size_t) row * (size_t) pen_stride;
            const int* rcnt = pen_cnt + (size_t) row * (size_t) pen_stride;
            for (int i = tid; i < np; i += T_THR) {
                const int loc = rtok[i] - vocab0;
                const int cnt = rcnt[i];
                if (loc < 0 || loc >= n_valid || cnt <= 0) continue;
                float l = L[loc];
                l = (l <= 0.0f) ? (l * repeat) : (l / repeat);
                L[loc] = l - (float) cnt * freq - present;
            }
            __syncthreads();
        }
    }

    const int n_keep = (n_valid < T_N) ? n_valid : T_N;

    // 2. Four-pass 8-bit shared-memory radix select for the n_keep-th highest float key
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0u, mask = 0u, want = (unsigned) n_keep;

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        for (int j = tid; j < n_valid; j += T_THR) {
            const unsigned k = tk_key(L[j]);
            if ((k & mask) == prefix) {
                atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            int b = 255;
            for (; b > 0; --b) {
                if (acc + hist[b] >= want) break;
                acc += hist[b];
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

    // 3. Gather candidates at or above threshold (tie-break: lowest token ID wins)
    __shared__ unsigned long long cand[T_CAP];
    __shared__ unsigned n_cand;
    if (tid < T_CAP) cand[tid] = 0ull;
    if (tid == 0) n_cand = 0u;
    __syncthreads();

    for (int j = tid; j < n_valid; j += T_THR) {
        const unsigned k = tk_key(L[j]);
        if (k >= prefix) {
            const unsigned s = atomicAdd(&n_cand, 1u);
            if (s < (unsigned) T_CAP) {
                cand[s] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
            }
        }
    }
    __syncthreads();

    const bool wide = (n_cand > (unsigned) T_CAP);
    __syncthreads();
    if (wide) {
        __shared__ unsigned warp_n[T_THR / 32];
        if (tid < T_CAP) cand[tid] = 0ull;
        if (tid == 0) n_cand = 0u;
        __syncthreads();
        for (int j = tid; j < n_valid; j += T_THR) {
            const unsigned k = tk_key(L[j]);
            if (k > prefix) {
                const unsigned s = atomicAdd(&n_cand, 1u);
                if (s < (unsigned) T_CAP) {
                    cand[s] = ((unsigned long long) k << 32) | (0xffffffffu - (unsigned) j);
                }
            }
        }
        const unsigned base = (unsigned) n_keep - want;
        unsigned taken = 0u;
        for (int jb = 0; jb < n_valid && taken < want; jb += T_THR) {
            const int j = jb + tid;
            const bool eq = (j < n_valid) && (tk_key(L[j]) == prefix);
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
                cand[base + taken + before] =
                    ((unsigned long long) prefix << 32) | (0xffffffffu - (unsigned) j);
            }
            taken += total;
            __syncthreads();
        }
        __syncthreads();
    }

    // 4. Bitonic sort cand[0..T_CAP-1] descending on (key, ~local_id)
    for (int size = 2; size <= T_CAP; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < T_CAP) {
                const int o = tid ^ stride;
                if (o > tid) {
                    const bool desc = (tid & size) == 0;
                    const unsigned long long a = cand[tid];
                    const unsigned long long b = cand[o];
                    if (desc ? (a < b) : (a > b)) {
                        cand[tid] = b;
                        cand[o]   = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < T_N) {
        if (tid < n_keep && cand[tid] != 0ull) {
            const int j = (int) (0xffffffffu - (unsigned) (cand[tid] & 0xffffffffu));
            out_i[row * T_N + tid] = vocab0 + j;
            out_v[row * T_N + tid] = L[j];
        } else {
            out_i[row * T_N + tid] = -1;
            out_v[row * T_N + tid] = -INFINITY;
        }
    }
}

static __global__ void __launch_bounds__(256) k_vec_add(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

}  // namespace detail

// =============================================================================
// Public Host Launch Wrappers (namespace ink)
// =============================================================================

inline void rms_norm(const float* x, const float* w_opt, float* y, int T, int dim,
                     float eps, cudaStream_t st) {
    if (T <= 0 || dim <= 0) return;
    detail::k_rms_norm_f32<<<T, 256, 0, st>>>(x, w_opt, y, dim, eps);
}

inline void rms_norm_quant(const float* x, const float* w_opt, float* y_opt,
                           int8_t* xq, float* xd, BlockQ8_1* xq81_opt,
                           int T, int dim, float eps, cudaStream_t st,
                           int* xsum_opt = nullptr) {
    if (T <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("rms_norm_quant: dim must be divisible by 32");
    const bool has_w = (w_opt != nullptr);
    const bool write_y = (y_opt != nullptr);
    const bool write_q81 = (xq81_opt != nullptr);
    const bool write_xsum = (xsum_opt != nullptr);
    const bool use_smem = (dim <= detail::RMS_SMEM_MAX_DIM);

    auto launch = [&](auto hw_tag, auto wy_tag, auto wq_tag) {
        constexpr bool HW = decltype(hw_tag)::value;
        constexpr bool WY = decltype(wy_tag)::value;
        constexpr bool WQ = decltype(wq_tag)::value;
        if (write_xsum) {
            if (use_smem) detail::k_rms_norm_quant_smem<HW, WY, WQ, true><<<T, 256, 0, st>>>(x, w_opt, y_opt, xq, xd, xq81_opt, xsum_opt, dim, eps);
            else          detail::k_rms_norm_quant_large<HW, WY, WQ, true><<<T, 256, 0, st>>>(x, w_opt, y_opt, xq, xd, xq81_opt, xsum_opt, dim, eps);
        } else {
            if (use_smem) detail::k_rms_norm_quant_smem<HW, WY, WQ, false><<<T, 256, 0, st>>>(x, w_opt, y_opt, xq, xd, xq81_opt, nullptr, dim, eps);
            else          detail::k_rms_norm_quant_large<HW, WY, WQ, false><<<T, 256, 0, st>>>(x, w_opt, y_opt, xq, xd, xq81_opt, nullptr, dim, eps);
        }
    };

    if (has_w) {
        if (write_y) {
            if (write_q81) launch(std::true_type{}, std::true_type{}, std::true_type{});
            else           launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (write_q81) launch(std::true_type{}, std::false_type{}, std::true_type{});
            else           launch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (write_y) {
            if (write_q81) launch(std::false_type{}, std::true_type{}, std::true_type{});
            else           launch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (write_q81) launch(std::false_type{}, std::false_type{}, std::true_type{});
            else           launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
}

inline void quantize_split_q8(const float* x, int8_t* xq, float* xd, BlockQ8_1* xq81_opt,
                              int T, int dim, cudaStream_t st) {
    if (T <= 0 || dim <= 0) return;
    if ((dim & 31) != 0) throw std::invalid_argument("quantize_split_q8: dim must be divisible by 32");
    const int total_blocks = T * (dim >> 5);
    const int grid = (total_blocks + 7) / 8;
    if (xq81_opt) detail::k_quant_split_q8<true><<<grid, 256, 0, st>>>(x, xq, xd, xq81_opt, total_blocks);
    else          detail::k_quant_split_q8<false><<<grid, 256, 0, st>>>(x, xq, xd, nullptr, total_blocks);
}

inline void rms_norm_per_head(const float* x, const float* w_opt, float* y,
                              int T, int n_heads, int hd, float eps, cudaStream_t st) {
    if (T <= 0 || n_heads <= 0) return;
    const dim3 grid(n_heads, T);
    if (hd == 128) {
        if (w_opt) detail::k_rms_norm_head128<true><<<grid, 128, 0, st>>>(x, w_opt, y, n_heads, eps);
        else       detail::k_rms_norm_head128<false><<<grid, 128, 0, st>>>(x, nullptr, y, n_heads, eps);
    } else {
        if (w_opt) detail::k_rms_norm_head_gen<true><<<grid, 128, 0, st>>>(x, w_opt, y, n_heads, hd, eps);
        else       detail::k_rms_norm_head_gen<false><<<grid, 128, 0, st>>>(x, nullptr, y, n_heads, hd, eps);
    }
}

// AttnRes depth mixer.
// block_stride_floats == 0 defaults to (size_t)T * N_EMB.
// out_q_stride_floats == 0 defaults to (size_t)T * N_EMB.
inline void attn_res_mix(const float* blocks, int n_blocks, const float* cur,
                         const float* query, int n_queries, float* out, int T,
                         cudaStream_t st, float eps = 1e-6f,
                         size_t block_stride_floats = 0, size_t out_q_stride_floats = 0) {
    if (T <= 0 || n_queries <= 0) return;
    if (n_blocks < 0 || n_blocks >= detail::ATTN_RES_MAX_M)
        throw std::invalid_argument("attn_res_mix: n_blocks out of range");
    const size_t bs = block_stride_floats ? block_stride_floats : (size_t) T * N_EMB;
    const size_t os = out_q_stride_floats ? out_q_stride_floats : (size_t) T * N_EMB;
    const dim3 grid(n_queries, T);
    detail::k_attn_res_mix<<<grid, 256, 0, st>>>(blocks, n_blocks, bs, cur, query, out, os, T, eps);
}

// Causal 4-tap short convolution.
// snap_stride_floats == 0 defaults to (size_t)C * 3.
inline void short_conv(const float* cur, const float* weight, const float* dyn_opt,
                       float* state, float* snap_opt, float* out, const float* res_opt,
                       int T, int C, int n_heads, bool has_dyn, bool has_res,
                       cudaStream_t st, size_t snap_stride_floats = 0) {
    if (T <= 0 || C <= 0) return;
    const int head_dim = (has_dyn && n_heads > 0) ? (C / n_heads) : C;
    const size_t ss = snap_stride_floats ? snap_stride_floats : (size_t) C * 3;
    const bool has_snap = (snap_opt != nullptr);
    const int grid = (C + 127) / 128;

#define INK_LAUNCH_SCONV(HD, HR, HS) \
    detail::k_short_conv4<HD, HR, HS><<<grid, 128, 0, st>>>( \
        cur, weight, dyn_opt, state, snap_opt, ss, out, res_opt, T, C, head_dim)

    if (has_dyn) {
        if (has_res) {
            if (has_snap) INK_LAUNCH_SCONV(true, true, true);
            else          INK_LAUNCH_SCONV(true, true, false);
        } else {
            if (has_snap) INK_LAUNCH_SCONV(true, false, true);
            else          INK_LAUNCH_SCONV(true, false, false);
        }
    } else {
        if (has_res) {
            if (has_snap) INK_LAUNCH_SCONV(false, true, true);
            else          INK_LAUNCH_SCONV(false, true, false);
        } else {
            if (has_snap) INK_LAUNCH_SCONV(false, false, true);
            else          INK_LAUNCH_SCONV(false, false, false);
        }
    }
#undef INK_LAUNCH_SCONV
}

// L2 norm clip (optional per-(head, dim) scale and optional global tau[t] scale).
inline void clip_l2(float* x, const float* scale_opt, float threshold,
                    int dim, int n_heads, int T, cudaStream_t st,
                    const float* tau_opt = nullptr) {
    if (T <= 0 || n_heads <= 0 || dim <= 0) return;
    const bool hs = (scale_opt != nullptr);
    const bool ht = (tau_opt != nullptr);
    if (dim == 16) {
        const int grid = (T * n_heads + 15) / 16;
        if (hs && ht)       detail::k_clip_l2_dim16<true, true><<<grid, 256, 0, st>>>(x, scale_opt, tau_opt, threshold, n_heads, T);
        else if (hs && !ht) detail::k_clip_l2_dim16<true, false><<<grid, 256, 0, st>>>(x, scale_opt, nullptr, threshold, n_heads, T);
        else if (!hs && ht) detail::k_clip_l2_dim16<false, true><<<grid, 256, 0, st>>>(x, nullptr, tau_opt, threshold, n_heads, T);
        else                detail::k_clip_l2_dim16<false, false><<<grid, 256, 0, st>>>(x, nullptr, nullptr, threshold, n_heads, T);
    } else if (dim == 128) {
        const int grid = (T * n_heads + 7) / 8;
        if (hs && ht)       detail::k_clip_l2_dim128<true, true><<<grid, 256, 0, st>>>(x, scale_opt, tau_opt, threshold, n_heads, T);
        else if (hs && !ht) detail::k_clip_l2_dim128<true, false><<<grid, 256, 0, st>>>(x, scale_opt, nullptr, threshold, n_heads, T);
        else if (!hs && ht) detail::k_clip_l2_dim128<false, true><<<grid, 256, 0, st>>>(x, nullptr, tau_opt, threshold, n_heads, T);
        else                detail::k_clip_l2_dim128<false, false><<<grid, 256, 0, st>>>(x, nullptr, nullptr, threshold, n_heads, T);
    } else {
        const int grid = (T * n_heads + 7) / 8;
        if (hs && ht)       detail::k_clip_l2_gen<true, true><<<grid, 256, 0, st>>>(x, scale_opt, tau_opt, threshold, dim, n_heads, T);
        else if (hs && !ht) detail::k_clip_l2_gen<true, false><<<grid, 256, 0, st>>>(x, scale_opt, nullptr, threshold, dim, n_heads, T);
        else if (!hs && ht) detail::k_clip_l2_gen<false, true><<<grid, 256, 0, st>>>(x, nullptr, tau_opt, threshold, dim, n_heads, T);
        else                detail::k_clip_l2_gen<false, false><<<grid, 256, 0, st>>>(x, nullptr, nullptr, threshold, dim, n_heads, T);
    }
}

inline void compute_tau(int pos0_imm, const int* pos0_dev, float* tau_out,
                        int T, int floor_val, float alpha, cudaStream_t st) {
    if (T <= 0) return;
    const int grid = (T + 127) / 128;
    detail::k_compute_tau<<<grid, 128, 0, st>>>(pos0_imm, pos0_dev, tau_out, T, 1.0f / (float) floor_val, alpha);
}

inline void apply_tau(float* x, const float* tau, int T, int row_dim, cudaStream_t st) {
    if (T <= 0 || row_dim <= 0) return;
    const dim3 grid((row_dim + 255) / 256, T);
    detail::k_apply_tau<<<grid, 256, 0, st>>>(x, tau, T, row_dim);
}

}  // namespace ink
#include "inkling_dense_opt.cuh"
namespace ink {

// Dense Split-Q8S GEMV / batched GEMM.
inline void dense_gemv_q8s(const Q8S& w, int n_out, int n_in,
                           const int8_t* xq, const float* xd, float* out, int T,
                           cudaStream_t st, const float* bias_opt = nullptr, bool add_to_out = false) {
    if (T <= 0 || n_out <= 0) return;
    if ((n_in & 31) != 0) throw std::invalid_argument("dense_gemv_q8s: n_in must be divisible by 32");
    const bool hb = (bias_opt != nullptr);

#define INK_LAUNCH_Q8S(RW, TBV, HB, AO) \
    do { \
        const int gx = (n_out + (8 * (RW)) - 1) / (8 * (RW)); \
        const int gy = (T + (TBV) - 1) / (TBV); \
        detail::k_dense_q8s<RW, TBV, HB, AO><<<dim3(gx, gy), 256, 0, st>>>( \
            w.q, w.d, xq, xd, bias_opt, out, n_out, n_in, T); \
    } while (0)

    auto dispatch = [&](auto rw_tag, auto tb_tag) {
        constexpr int RW = decltype(rw_tag)::value;
        constexpr int TBV = decltype(tb_tag)::value;
        if (hb && add_to_out)        INK_LAUNCH_Q8S(RW, TBV, true, true);
        else if (hb && !add_to_out)  INK_LAUNCH_Q8S(RW, TBV, true, false);
        else if (!hb && add_to_out)  INK_LAUNCH_Q8S(RW, TBV, false, true);
        else                         INK_LAUNCH_Q8S(RW, TBV, false, false);
    };

    if (T == 1) {
        if (n_out >= 8192)      dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        else if (n_out >= 1024) dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        else                    dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (T == 2) {
        if (n_out >= 2048)      dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        else                    dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
    } else if (T >= 5 && detail::dense_tb8_enabled()) {
        dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
    } else {
        if (n_out >= 2048)      dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        else                    dispatch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    }
#undef INK_LAUNCH_Q8S
}

// Dense Split-Q4S (Q4_0 / Q4_1) GEMV / batched GEMM.
inline void dense_gemv_q4s(const Q4S& w, bool is_q4_1, int n_out, int n_in,
                           const int8_t* xq, const float* xd, float* out, int T,
                           cudaStream_t st, const float* bias_opt = nullptr, bool add_to_out = false) {
    if (T <= 0 || n_out <= 0) return;
    if ((n_in & 31) != 0) throw std::invalid_argument("dense_gemv_q4s: n_in must be divisible by 32");
    const bool hb = (bias_opt != nullptr);
    const int gx = (n_out + 31) / 32;

#define INK_LAUNCH_Q4S(TBV, Q41, HB, AO) \
    detail::k_dense_q4s<TBV, Q41, HB, AO><<<dim3(gx, (T + (TBV) - 1) / (TBV)), 256, 0, st>>>( \
        w.qs, w.d, w.m, xq, xd, bias_opt, out, n_out, n_in, T)

    auto dispatch = [&](auto tb_tag) {
        constexpr int TBV = decltype(tb_tag)::value;
        if (is_q4_1) {
            if (hb && add_to_out)        INK_LAUNCH_Q4S(TBV, true, true, true);
            else if (hb && !add_to_out)  INK_LAUNCH_Q4S(TBV, true, true, false);
            else if (!hb && add_to_out)  INK_LAUNCH_Q4S(TBV, true, false, true);
            else                         INK_LAUNCH_Q4S(TBV, true, false, false);
        } else {
            if (hb && add_to_out)        INK_LAUNCH_Q4S(TBV, false, true, true);
            else if (hb && !add_to_out)  INK_LAUNCH_Q4S(TBV, false, true, false);
            else if (!hb && add_to_out)  INK_LAUNCH_Q4S(TBV, false, false, true);
            else                         INK_LAUNCH_Q4S(TBV, false, false, false);
        }
    };

    if (T == 1)      dispatch(std::integral_constant<int, 1>{});
    else if (T == 2) dispatch(std::integral_constant<int, 2>{});
    else             dispatch(std::integral_constant<int, 4>{});
#undef INK_LAUNCH_Q4S
}

// Dense Raw Q6_K GEMV / batched GEMM (accepts either xq81 or split xq/xd).
inline void dense_gemv_q6k(const void* wp, size_t row_bytes, int n_out, int n_in,
                           const BlockQ8_1* xq81_opt, const int8_t* xq_opt, const float* xd_opt,
                           float* out, int T, cudaStream_t st,
                           const float* bias_opt = nullptr, bool add_to_out = false) {
    if (T <= 0 || n_out <= 0) return;
    if ((n_in & 255) != 0) throw std::invalid_argument("dense_gemv_q6k: n_in must be divisible by 256");
    const bool use_q81 = (xq81_opt != nullptr);
    const bool hb = (bias_opt != nullptr);
    const char* wc = reinterpret_cast<const char*>(wp);
    const int gx = (n_out + 63) / 64;

#define INK_LAUNCH_Q6K(TBV, U81, HB, AO) \
    detail::k_dense_q6k<TBV, U81, HB, AO><<<dim3(gx, (T + (TBV) - 1) / (TBV)), 256, 0, st>>>( \
        wc, row_bytes, xq81_opt, xq_opt, xd_opt, bias_opt, out, n_out, n_in, T)

    auto dispatch = [&](auto tb_tag) {
        constexpr int TBV = decltype(tb_tag)::value;
        if (use_q81) {
            if (hb && add_to_out)        INK_LAUNCH_Q6K(TBV, true, true, true);
            else if (hb && !add_to_out)  INK_LAUNCH_Q6K(TBV, true, true, false);
            else if (!hb && add_to_out)  INK_LAUNCH_Q6K(TBV, true, false, true);
            else                         INK_LAUNCH_Q6K(TBV, true, false, false);
        } else {
            if (hb && add_to_out)        INK_LAUNCH_Q6K(TBV, false, true, true);
            else if (hb && !add_to_out)  INK_LAUNCH_Q6K(TBV, false, true, false);
            else if (!hb && add_to_out)  INK_LAUNCH_Q6K(TBV, false, false, true);
            else                         INK_LAUNCH_Q6K(TBV, false, false, false);
        }
    };

    if (T == 1)      dispatch(std::integral_constant<int, 1>{});
    else if (T == 2) dispatch(std::integral_constant<int, 2>{});
    else             dispatch(std::integral_constant<int, 4>{});
#undef INK_LAUNCH_Q6K
}

// Dense F32 GEMV / batched GEMM.
inline void dense_gemv_f32(const float* W, int n_out, int n_in,
                           const float* x, float* out, int T, cudaStream_t st,
                           const float* bias_opt = nullptr, bool add_to_out = false) {
    if (T <= 0 || n_out <= 0) return;
    const bool hb = (bias_opt != nullptr);
    const int gx = (n_out + 7) / 8;

#define INK_LAUNCH_F32(TBV, HB, AO) \
    detail::k_dense_f32<TBV, HB, AO><<<dim3(gx, (T + (TBV) - 1) / (TBV)), 256, 0, st>>>( \
        W, x, bias_opt, out, n_out, n_in, T)

    auto dispatch = [&](auto tb_tag) {
        constexpr int TBV = decltype(tb_tag)::value;
        if (hb && add_to_out)        INK_LAUNCH_F32(TBV, true, true);
        else if (hb && !add_to_out)  INK_LAUNCH_F32(TBV, true, false);
        else if (!hb && add_to_out)  INK_LAUNCH_F32(TBV, false, true);
        else                         INK_LAUNCH_F32(TBV, false, false);
    };

    if (T == 1)      dispatch(std::integral_constant<int, 1>{});
    else if (T == 2) dispatch(std::integral_constant<int, 2>{});
    else             dispatch(std::integral_constant<int, 4>{});
#undef INK_LAUNCH_F32
}

// Unified DW dense matrix-vector / matrix-matrix multiply dispatcher.
inline void dense_matmul(const DW& W, const float* x_f32, const int8_t* xq,
                         const float* xd, const BlockQ8_1* xq81, float* out,
                         int T, cudaStream_t st,
                         const float* bias_opt = nullptr, bool add_to_out = false) {
    if (W.type == T_Q8_0 && W.split_packed) {
        dense_gemv_q8s(W.q8s, W.n_out, W.n_in, xq, xd, out, T, st, bias_opt, add_to_out);
    } else if ((W.type == T_Q4_1 || W.type == T_Q4_0) && W.split_packed) {
        dense_gemv_q4s(W.q4s, W.type == T_Q4_1, W.n_out, W.n_in, xq, xd, out, T, st, bias_opt, add_to_out);
    } else if (W.type == T_Q6_K) {
        dense_gemv_q6k(W.p, W.row_bytes, W.n_out, W.n_in, xq81, xq, xd, out, T, st, bias_opt, add_to_out);
    } else if (W.type == T_F32) {
        dense_gemv_f32(reinterpret_cast<const float*>(W.p), W.n_out, W.n_in, x_f32, out, T, st, bias_opt, add_to_out);
    } else {
        throw std::runtime_error("dense_matmul: unsupported DW type " + std::to_string(W.type));
    }
}

// Complete looped-core rank-64 control block (exact inkling2.cpp lines 263-273).
// Scratch buffers: ctrl_tmp [T * 2*N_EMB], ctrl_mid [T * 64], ctrl_g [T * N_EMB], ctrl_f [T * N_EMB],
// xq [T * 2*N_EMB], xd [T * (2*N_EMB/32)], xq81_opt (optional for Q6_K ctrl_down).
inline void loop_control(const float* cur, const float* message,
                         const DW& ctrl_down, const DW& ctrl_gain, const DW& ctrl_forget,
                         float* out, int T,
                         float* ctrl_tmp, float* ctrl_mid, float* ctrl_g, float* ctrl_f,
                         int8_t* xq, float* xd, BlockQ8_1* xq81_opt,
                         cudaStream_t st, float eps = 1e-6f) {
    if (T <= 0) return;

    // Fused float4 F32 fast-path (INK_CTRL_FUSE != 0, default 1):
    // eliminates ctrl_g/ctrl_f DRAM round-trips, saturates all 30 SMs on ctrl_down,
    // and achieves 100% lane utilization on ctrl_gain/ctrl_forget/combine.
    const bool all_f32 = (ctrl_down.type == T_F32 &&
                          ctrl_gain.type == T_F32 &&
                          ctrl_forget.type == T_F32 &&
                          ctrl_down.n_out == LOOP_GATE_RANK &&
                          ctrl_down.n_in == 2 * N_EMB &&
                          ctrl_gain.n_out == N_EMB &&
                          ctrl_gain.n_in == LOOP_GATE_RANK &&
                          ctrl_forget.n_out == N_EMB &&
                          ctrl_forget.n_in == LOOP_GATE_RANK);
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(cur) |
           reinterpret_cast<uintptr_t>(message) |
           reinterpret_cast<uintptr_t>(out) |
           reinterpret_cast<uintptr_t>(ctrl_tmp) |
           reinterpret_cast<uintptr_t>(ctrl_mid) |
           reinterpret_cast<uintptr_t>(ctrl_down.p) |
           reinterpret_cast<uintptr_t>(ctrl_gain.p) |
           reinterpret_cast<uintptr_t>(ctrl_forget.p)) & 15u) == 0u);
    if (all_f32 && aligned16 && detail::ctrl_fuse_enabled()) {
        (void) ctrl_g;
        (void) ctrl_f;
        (void) xq;
        (void) xd;
        (void) xq81_opt;
        detail::loop_control_f32_fused(
            cur, message,
            reinterpret_cast<const float*>(ctrl_down.p),
            reinterpret_cast<const float*>(ctrl_gain.p),
            reinterpret_cast<const float*>(ctrl_forget.p),
            out, T, ctrl_tmp, ctrl_mid, st, eps);
        return;
    }

    // 1. Build gate_in = [rms_norm(cur); rms_norm(message)] (+ Split-Q8 twin for Q8S/Q6_K ctrl_down;
    //    note CardWork::xq/xd are sized for 2*N_EMB while CardWork::xq81 is sized for N_EMB only).
    const bool down_f32 = (ctrl_down.type == T_F32);
    const dim3 g_in(T, 2);
    if (down_f32) {
        detail::k_loop_ctrl_gate_in<false><<<g_in, 256, 0, st>>>(
            cur, message, ctrl_tmp, nullptr, nullptr, eps);
    } else {
        detail::k_loop_ctrl_gate_in<true><<<g_in, 256, 0, st>>>(
            cur, message, nullptr, xq, xd, eps);
    }

    // 2. mid[T, 64] = ctrl_down @ gate_in (Q6_K uses Split-Q8 xq/xd cleanly)
    (void) xq81_opt;
    dense_matmul(ctrl_down, ctrl_tmp, xq, xd, nullptr, ctrl_mid, T, st);

    // 3. Quantize mid if ctrl_gain or ctrl_forget is quantized
    if (ctrl_gain.type != T_F32 || ctrl_forget.type != T_F32) {
        quantize_split_q8(ctrl_mid, xq, xd, nullptr, T, LOOP_GATE_RANK, st);
    }

    // 4. gain_raw = ctrl_gain @ mid, forget_raw = ctrl_forget @ mid
    dense_matmul(ctrl_gain, ctrl_mid, xq, xd, nullptr, ctrl_g, T, st);
    dense_matmul(ctrl_forget, ctrl_mid, xq, xd, nullptr, ctrl_f, T, st);

    // 5. out = (1 - tanh(forget)) * cur + tanh(gain) * message
    const int n = T * N_EMB;
    detail::k_loop_ctrl_combine<<<(n + 255) / 256, 256, 0, st>>>(cur, message, ctrl_g, ctrl_f, out, n);
}

inline void logit_softcap(float* logits, int T, int n_vocab_card, float cap, cudaStream_t st) {
    if (T <= 0 || n_vocab_card <= 0 || cap <= 0.0f) return;
    const int total = T * n_vocab_card;
    detail::k_logit_softcap<<<(total + 255) / 256, 256, 0, st>>>(logits, total, cap, 1.0f / cap);
}

inline void argmax_rows(const float* logits, int T, int n_vocab_card, int vocab0,
                        int n_vocab_unpad, float* best_val, int* best_idx, cudaStream_t st) {
    if (T <= 0 || n_vocab_card <= 0) return;
    int n_valid = n_vocab_card;
    if (vocab0 >= n_vocab_unpad) {
        n_valid = 0;
    } else if (vocab0 + n_vocab_card > n_vocab_unpad) {
        n_valid = n_vocab_unpad - vocab0;
    }
    detail::k_argmax_rows<<<T, 256, 0, st>>>(logits, n_vocab_card, vocab0, n_valid, best_val, best_idx);
}

inline void softcap_and_argmax(float* logits, int T, int n_vocab_card, int vocab0,
                               int n_vocab_unpad, float cap, float* best_val,
                               int* best_idx, cudaStream_t st) {
    if (cap > 0.0f) logit_softcap(logits, T, n_vocab_card, cap, st);
    argmax_rows(logits, T, n_vocab_card, vocab0, n_vocab_unpad, best_val, best_idx, st);
}

inline void topk_rows_penalized(float* logits, int T, int n_vocab_card, int vocab0,
                                int n_vocab_unpad,
                                const int* pen_tok, const int* pen_cnt, const int* pen_n,
                                int pen_stride, const float* pen_par,
                                float* out_v, int* out_i, cudaStream_t st) {
    if (T <= 0 || n_vocab_card <= 0) return;
    int n_valid = n_vocab_card;
    if (vocab0 >= n_vocab_unpad) {
        n_valid = 0;
    } else if (vocab0 + n_vocab_card > n_vocab_unpad) {
        n_valid = n_vocab_unpad - vocab0;
    }
    detail::k_topk_rows<<<T, 512, 0, st>>>(
        logits, n_vocab_card, vocab0, n_valid,
        pen_tok, pen_cnt, pen_n, pen_stride, pen_par,
        out_v, out_i);
}

inline void vec_add(const float* a, const float* b, float* out, int n, cudaStream_t st) {
    if (n <= 0) return;
    detail::k_vec_add<<<(n + 255) / 256, 256, 0, st>>>(a, b, out, n);
}

}  // namespace ink
