// inkling_dense_opt.cuh — Pure-Pascal sm_61 Stage 3b optimizations:
//   1. Runtime toggles for TB=8 Split-Q8S dense GEMM (INK_DENSE_TB8, default 1)
//      and fused float4 F32 loop_control fast-path (INK_CTRL_FUSE, default 1).
//   2. Vectorized float4 loop_control kernels:
//      - k_loop_ctrl_gate_in_f32: register-cached float4 RMSNorm concat (32 B SMEM)
//      - k_loop_ctrl_down_f32<TB>: 64-CTA float4 down-proj (fills all 30 P6000 SMs, 1-sync reduce)
//      - k_loop_ctrl_up_combine_f32<TB>: LPR=4, SMEM s_mid[TB][64], coalesced float4 gain+forget
//        fused directly with tanh + combine store (eliminates ctrl_g/ctrl_f round-trips).
// Strictly Pascal sm_61 ONLY: zero sm_70+, zero FP16x2, <= 64 regs/thread, 0 B spills, <= 48 KB SMEM.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "model.hpp"
#include "sm61_ops.cuh"

namespace ink {

namespace detail {

inline bool parse_opt_env_default_on(const char* key) {
    const char* v = std::getenv(key);
    if (!v || !*v) return true;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "NO") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return true;
}

// Runtime toggle overrides (-1 = defer to env var, 0 = force off, 1 = force on).
// Used by unit_tests to compare fused/TB=8 vs unfused/TB=4 in a single process.
inline int& dense_tb8_override() {
    static int ov = -1;
    return ov;
}

inline bool dense_tb8_enabled() {
    const int ov = dense_tb8_override();
    if (ov >= 0) return ov != 0;
    static const bool env_on = parse_opt_env_default_on("INK_DENSE_TB8");
    return env_on;
}

inline int& ctrl_fuse_override() {
    static int ov = -1;
    return ov;
}

inline bool ctrl_fuse_enabled() {
    const int ov = ctrl_fuse_override();
    if (ov >= 0) return ov != 0;
    static const bool env_on = parse_opt_env_default_on("INK_CTRL_FUSE");
    return env_on;
}

__device__ __forceinline__ double opt_block_sum_256_f64(double v, double* s_warp) {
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

// Register-cached float4 RMSNorm concat for F32 loop_control with FP64 sum-of-squares reduction:
//   gate_in[t, 0..N_EMB-1]       = rms_norm(cur[t], eps)
//   gate_in[t, N_EMB..2*N_EMB-1] = rms_norm(msg[t], eps)
// Uses 64 B SMEM (zero 9 KB SMEM staging) and coalesced 128-bit LDG/STG.
static __global__ void __launch_bounds__(256) k_loop_ctrl_gate_in_f32(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    float* __restrict__ gate_in,
    float eps) {
    constexpr int N4 = N_EMB / 4;  // 576 = 2 * 256 + 64
    static_assert((N_EMB & 3) == 0 && N4 >= 512 && N4 <= 768,
                  "k_loop_ctrl_gate_in_f32 requires N_EMB divisible by 4 and in [2048, 3072]");

    const int t = blockIdx.x;
    const int half = blockIdx.y;  // 0 = cur, 1 = msg
    const int tid = threadIdx.x;

    const float4* src4 = reinterpret_cast<const float4*>(
        (half == 0 ? cur : msg) + (size_t) t * N_EMB);
    float4* dst4 = reinterpret_cast<float4*>(
        gate_in + (size_t) t * (2 * N_EMB) + (size_t) half * N_EMB);

    const float4 v0 = src4[tid];
    const float4 v1 = src4[tid + 256];
    float4 v2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool has2 = (tid + 512 < N4);
    if (has2) v2 = src4[tid + 512];

    auto sq4 = [](const float4& v) -> double {
        const double x = (double) v.x, y = (double) v.y, z = (double) v.z, w = (double) v.w;
        return fma(x, x, fma(y, y, fma(z, z, w * w)));
    };
    double ss = sq4(v0) + sq4(v1);
    if (has2) ss += sq4(v2);

    __shared__ double s_warp[8];
    const float inv = (float) rsqrt(opt_block_sum_256_f64(ss, s_warp) / (double) N_EMB + (double) eps);

    dst4[tid]       = make_float4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
    dst4[tid + 256] = make_float4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
    if (has2) {
        dst4[tid + 512] = make_float4(v2.x * inv, v2.y * inv, v2.z * inv, v2.w * inv);
    }
}

// Vectorized float4 F32 ctrl_down projection with FP64 dot accumulators:
//   [64 x 4608] @ gate_in[T x 4608]^T -> ctrl_mid[T x 64].
// Grid = (64, ceil(T / TB)), Block = 256 (TB <= 4 keeps 0 B spills with FP64 accumulators).
template <int TB>
static __global__ void __launch_bounds__(256, 2) k_loop_ctrl_down_f32(
    const float* __restrict__ W,
    const float* __restrict__ gate_in,
    float* __restrict__ ctrl_mid,
    int T) {
    constexpr int D_IN = 2 * N_EMB;  // 4608
    constexpr int D_IN4 = D_IN / 4;  // 1152
    static_assert((D_IN & 3) == 0, "k_loop_ctrl_down_f32 requires 2*N_EMB divisible by 4");
    static_assert(TB >= 1 && TB <= 4, "k_loop_ctrl_down_f32 supports TB in 1..4");
    static_assert(TB * 8 * sizeof(double) <= 49152, "k_loop_ctrl_down_f32 SMEM must stay <= 48 KB");

    const int row = blockIdx.x;
    const int t0 = blockIdx.y * TB;
    const int tid = threadIdx.x;
    if (row >= LOOP_GATE_RANK || t0 >= T) return;

    const int nt = min(TB, T - t0);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * D_IN);

    double acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) acc[tt] = 0.0;

    for (int c = tid; c < D_IN4; c += 256) {
        const float4 wv = __ldg(w4 + c);
        const double wx = (double) wv.x, wy = (double) wv.y, wz = (double) wv.z, ww = (double) wv.w;
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                gate_in + (size_t) (t0 + tt) * D_IN) + c);
            acc[tt] = fma(wx, (double) xv.x,
                      fma(wy, (double) xv.y,
                      fma(wz, (double) xv.z,
                      fma(ww, (double) xv.w, acc[tt]))));
        }
    }

    __shared__ double s_warp[TB][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        const double ws = warp_sum_f64(acc[tt]);
        if (lane == 0) s_warp[tt][warp] = ws;
    }
    __syncthreads();

    if (tid < nt) {
        double sum = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_warp[tid][w];
        ctrl_mid[(size_t) (t0 + tid) * LOOP_GATE_RANK + row] = (float) sum;
    }
}

// Fused float4 F32 ctrl_gain + ctrl_forget + tanh combine with FP64 dot & gate arithmetic:
//   g = tanh((w_gain @ ctrl_mid)[t, row])
//   f = tanh((w_forget @ ctrl_mid)[t, row])
//   out[t, row] = (1 - f) * cur[t, row] + g * msg[t, row]
// LPR = 4 lanes/row -> 64 rows/CTA -> grid = (36, ceil(T / TB)), block = 256 (TB <= 4, 0 spills).
template <int TB>
static __global__ void __launch_bounds__(256, 2) k_loop_ctrl_up_combine_f32(
    const float* __restrict__ w_gain,
    const float* __restrict__ w_forget,
    const float* __restrict__ ctrl_mid,
    const float* cur,
    const float* msg,
    float* out,
    int T) {
    constexpr int LPR = 4;
    constexpr int ROWS_PER_BLK = 256 / LPR;    // 64
    constexpr int RANK4 = LOOP_GATE_RANK / 4;  // 16
    static_assert(LOOP_GATE_RANK == 64 && (N_EMB % ROWS_PER_BLK) == 0,
                  "k_loop_ctrl_up_combine_f32 requires LOOP_GATE_RANK==64 and N_EMB%64==0");
    static_assert(TB >= 1 && TB <= 4 && TB * RANK4 <= 256,
                  "k_loop_ctrl_up_combine_f32 supports TB in 1..4");
    static_assert(TB * LOOP_GATE_RANK * sizeof(float) <= 49152,
                  "k_loop_ctrl_up_combine_f32 SMEM must stay <= 48 KB");

    const int t0 = blockIdx.y * TB;
    if (t0 >= T) return;
    const int nt = min(TB, T - t0);

    __shared__ alignas(16) float s_mid[TB][LOOP_GATE_RANK];  // <= 1024 B
    const int total_mid4 = nt * RANK4;
    if (threadIdx.x < total_mid4) {
        const int tt = threadIdx.x >> 4;
        const int k4 = threadIdx.x & 15;
        reinterpret_cast<float4*>(s_mid[tt])[k4] =
            __ldg(reinterpret_cast<const float4*>(ctrl_mid + (size_t) (t0 + tt) * LOOP_GATE_RANK) + k4);
    }
    __syncthreads();

    const int row = blockIdx.x * ROWS_PER_BLK + (threadIdx.x >> 2);
    const int lane4 = threadIdx.x & 3;
    if (row >= N_EMB) return;

    const float4* wg4 = reinterpret_cast<const float4*>(w_gain + (size_t) row * LOOP_GATE_RANK);
    const float4* wf4 = reinterpret_cast<const float4*>(w_forget + (size_t) row * LOOP_GATE_RANK);

    double g_acc[TB];
    double f_acc[TB];
#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        g_acc[tt] = 0.0;
        f_acc[tt] = 0.0;
    }

#pragma unroll 1
    for (int j = 0; j < RANK4 / LPR; ++j) {
        const int k4 = j * LPR + lane4;
        const float4 wg = __ldg(wg4 + k4);
        const float4 wf = __ldg(wf4 + k4);
#pragma unroll
        for (int tt = 0; tt < TB; ++tt) {
            if (tt >= nt) break;
            const float4 mv = reinterpret_cast<const float4*>(s_mid[tt])[k4];
            const double mx = (double) mv.x, my = (double) mv.y, mz = (double) mv.z, mw = (double) mv.w;
            g_acc[tt] = fma((double) wg.x, mx,
                        fma((double) wg.y, my,
                        fma((double) wg.z, mz,
                        fma((double) wg.w, mw, g_acc[tt]))));
            f_acc[tt] = fma((double) wf.x, mx,
                        fma((double) wf.y, my,
                        fma((double) wf.z, mz,
                        fma((double) wf.w, mw, f_acc[tt]))));
        }
    }

#pragma unroll
    for (int tt = 0; tt < TB; ++tt) {
        if (tt >= nt) break;
        double gv = g_acc[tt];
        double fv = f_acc[tt];
        gv += shfl_xor_f64(gv, 2);
        gv += shfl_xor_f64(gv, 1);
        fv += shfl_xor_f64(fv, 2);
        fv += shfl_xor_f64(fv, 1);
        if (lane4 == 0) {
            const size_t off = (size_t) (t0 + tt) * N_EMB + row;
            const double c = (double) cur[off];
            const double m = (double) msg[off];
            const double g = tanh(gv);
            const double f = tanh(fv);
            out[off] = (float) fma(g, m, (1.0 - f) * c);
        }
    }
}

inline void loop_control_f32_fused(
    const float* cur, const float* message,
    const float* w_down, const float* w_gain, const float* w_forget,
    float* out, int T,
    float* ctrl_tmp, float* ctrl_mid,
    cudaStream_t st, float eps) {
    // 1. Vectorized float4 RMSNorm concat -> ctrl_tmp[T, 2*N_EMB]
    k_loop_ctrl_gate_in_f32<<<dim3(T, 2), 256, 0, st>>>(cur, message, ctrl_tmp, eps);

    // 2 + 3. Vectorized float4 FP64-accumulated ctrl_down + fused SMEM ctrl_gain/ctrl_forget/combine
    auto launch = [&](auto tb_tag) {
        constexpr int TBV = decltype(tb_tag)::value;
        const int gy = (T + TBV - 1) / TBV;
        k_loop_ctrl_down_f32<TBV><<<dim3(LOOP_GATE_RANK, gy), 256, 0, st>>>(
            w_down, ctrl_tmp, ctrl_mid, T);
        k_loop_ctrl_up_combine_f32<TBV><<<dim3(N_EMB / 64, gy), 256, 0, st>>>(
            w_gain, w_forget, ctrl_mid, cur, message, out, T);
    };

    if (T == 1)      launch(std::integral_constant<int, 1>{});
    else if (T == 2) launch(std::integral_constant<int, 2>{});
    else             launch(std::integral_constant<int, 4>{});
}

}  // namespace detail

}  // namespace ink
