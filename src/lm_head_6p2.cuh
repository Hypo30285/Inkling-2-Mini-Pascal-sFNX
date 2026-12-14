// lm_head_6p2.cuh — Pure-Pascal sm_61 Lossless 6+2 Interval Split-Plane LM Head
// + Clustered DSpark FASTHEAD Base-Logit Kernels for Inkling-2-Mini (N_EMB = 2304).
//
// Key Inkling-2-Mini adaptations:
//   1. Native cols % 256 == 0 support (N_EMB = 2304 = 4*512 + 256):
//      4 full 512-col stripes (96 hi u32 + 32 lo u32) + 1 half-stripe tail (48 hi u32 + 16 lo u32)
//      = exact 34 B / 32-elem block = 0 MiB extra weight VRAM vs Split-Q8S!
//   2. Strictly monotonic final logit softcap (cap * tanhf(x / cap)) applied to [lb, ub]
//      and Stage-2 exact logits -> 100% mathematically airtight interval pruning even under
//      FP32 tanh saturation, with exact unpadded vocab guard (vocab0 + vr >= n_vocab_unpad).
//   3. Pure Pascal sm_61 ONLY: zero sm_70+, zero HFMA2/HMUL2/HADD2, zero HMMA,
//      >0 IDP4A, <= 64 regs/thread, 0 B spills, <= 48 KB SMEM.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "model.hpp"
#include "sampler.hpp"

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>

#include "sm61_ops.cuh"
#endif

namespace ink {

// Per-row 32-bit word counts for cols % 256 == 0 (zero padding waste!)
inline constexpr int vhead_row_hi_words(int cols) {
    return (cols >> 9) * 96 + ((cols & 511) ? 48 : 0);
}

inline constexpr int vhead_row_lo_words(int cols) {
    return (cols >> 9) * 32 + ((cols & 511) ? 16 : 0);
}

// Upper bound on Stage-1 X-grid CTAs (min R_ROWS = 2 -> 16 rows/CTA)
inline constexpr int vhead_max_cta_upper(int rows) {
    return (rows + 15) / 16;
}

inline constexpr size_t vhead_cta_max_floats(int rows, int max_T) {
    return static_cast<size_t>(vhead_max_cta_upper(rows)) * static_cast<size_t>(max_T);
}

// Per-card scratch buffers for lossless 6+2 verify & top-128 extraction.
// `ub` aliases `CardWork::head_logits` to avoid duplicating the [INK_MAXT * n_vocab] float buffer.
struct VHeadWork {
    float* xd_half = nullptr;              // [max_T * (max_in / 32)]
    int32_t* sx253 = nullptr;              // [max_T * (max_in / 16)]
    float2* act_meta = nullptr;            // [max_T] {act_l2, act_blk_l1}
    float* lb = nullptr;                   // [max_T * max_rows]
    float* ub = nullptr;                   // [max_T * max_rows] (aliased to head_logits)
    float* cta_max = nullptr;              // [vhead_cta_max_floats(max_rows, max_T)]
    float* lcut = nullptr;                 // [max_T]
    int32_t* cand_idx = nullptr;           // [max_T * max_rows]
    uint32_t* cand_cnt = nullptr;          // [max_T]
    unsigned long long* am_keys = nullptr; // [max_T] (zero-initialized, reset by k_vh_argmax_fin)
    unsigned* err = nullptr;               // [1] (bit 4 set on non-finite Stage-2 logit)
    int max_rows = 0;
    int max_in = 0;
    int max_T = 0;
};

namespace vh_host_detail {

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((frac & 0x400u) == 0) {
                frac <<= 1;
                --e;
            }
            frac &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint32_t pack4_u8(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    return a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
}

inline void pack_half_q80(const int8_t* w, double dw, double& sum_sq_res,
                          uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& lo_w) {
    uint32_t u[16], r2[16];
    for (int j = 0; j < 16; ++j) {
        const uint32_t wb = static_cast<uint32_t>(static_cast<uint8_t>(w[j])) ^ 0x80u;
        u[j] = wb >> 2;
        r2[j] = wb & 3u;
        const double delta = static_cast<double>(r2[j]) - 1.5;
        const double scaled = dw * delta;
        sum_sq_res += scaled * scaled;
    }
    const uint32_t b0_lo = pack4_u8(u[0] & 0xFu, u[1] & 0xFu, u[2] & 0xFu, u[3] & 0xFu);
    const uint32_t b1_lo = pack4_u8(u[4] & 0xFu, u[5] & 0xFu, u[6] & 0xFu, u[7] & 0xFu);
    const uint32_t b2_lo = pack4_u8(u[8] & 0xFu, u[9] & 0xFu, u[10] & 0xFu, u[11] & 0xFu);
    const uint32_t b3_lo = pack4_u8(u[12] & 0xFu, u[13] & 0xFu, u[14] & 0xFu, u[15] & 0xFu);
    const uint32_t b0_hi = pack4_u8(u[0] >> 4, u[1] >> 4, u[2] >> 4, u[3] >> 4);
    const uint32_t b1_hi = pack4_u8(u[4] >> 4, u[5] >> 4, u[6] >> 4, u[7] >> 4);
    const uint32_t b2_hi = pack4_u8(u[8] >> 4, u[9] >> 4, u[10] >> 4, u[11] >> 4);
    const uint32_t b3_hi = pack4_u8(u[12] >> 4, u[13] >> 4, u[14] >> 4, u[15] >> 4);

    h0 = b0_lo | (b1_lo << 4);
    h1 = b2_lo | (b3_lo << 4);
    h2 = b0_hi | (b1_hi << 2) | (b2_hi << 4) | (b3_hi << 6);
    lo_w = pack4_u8(r2[0], r2[1], r2[2], r2[3])
         | (pack4_u8(r2[4], r2[5], r2[6], r2[7]) << 2)
         | (pack4_u8(r2[8], r2[9], r2[10], r2[11]) << 4)
         | (pack4_u8(r2[12], r2[13], r2[14], r2[15]) << 6);
}

}  // namespace vh_host_detail

// Losslessly packs raw Q8_0 rows [rows x cols] (cols % 256 == 0) into 6+2 split planes + interval bounds.
// perm_to_vocab (optional): local row r receives source row perm_to_vocab[r].
inline void pack_q80_to_6p2_host(const void* q8_src, size_t row_bytes, int rows, int cols,
                                 const int32_t* perm_to_vocab,
                                 uint32_t* hi_out, uint32_t* lo_out, uint16_t* d_out,
                                 float2* row_meta_out, int max_threads = 12) {
    if (rows <= 0 || cols <= 0 || (cols & 255) != 0) {
        throw std::invalid_argument("pack_q80_to_6p2_host: rows must be >0 and cols a positive multiple of 256");
    }
    const int S_full = cols >> 9;
    const bool has_tail = (cols & 511) != 0;
    const int nb = cols >> 5;
    const size_t row_hi_w = static_cast<size_t>(vhead_row_hi_words(cols));
    const size_t row_lo_w = static_cast<size_t>(vhead_row_lo_words(cols));
    if (row_bytes < static_cast<size_t>(nb) * 34) {
        throw std::invalid_argument("pack_q80_to_6p2_host: row_bytes smaller than packed Q8_0 row");
    }
    const uint8_t* src_base = static_cast<const uint8_t*>(q8_src);

    auto worker = [&](int r_begin, int r_end) {
        for (int r = r_begin; r < r_end; ++r) {
            const int src_r = perm_to_vocab ? perm_to_vocab[r] : r;
            const uint8_t* src_row = src_base + static_cast<size_t>(src_r) * row_bytes;
            uint32_t* hi_row = hi_out + static_cast<size_t>(r) * row_hi_w;
            uint32_t* lo_row = lo_out + static_cast<size_t>(r) * row_lo_w;
            uint16_t* d_row  = d_out  + static_cast<size_t>(r) * nb;
            double sum_sq_res = 0.0;
            double sum_sq_dw = 0.0;

            for (int s = 0; s < S_full; ++s) {
                for (int b_local = 0; b_local < 16; ++b_local) {
                    const int blk_idx = s * 16 + b_local;
                    const uint8_t* blk = src_row + static_cast<size_t>(blk_idx) * 34;
                    uint16_t d_bits;
                    std::memcpy(&d_bits, blk, 2);
                    d_row[blk_idx] = d_bits;
                    const double dw = static_cast<double>(vh_host_detail::f16_to_f32_host(d_bits));
                    sum_sq_dw += dw * dw;

                    for (int half = 0; half < 2; ++half) {
                        const int lane = (b_local << 1) | half;
                        const int8_t* w = reinterpret_cast<const int8_t*>(blk + 2 + half * 16);
                        uint32_t h0, h1, h2, lo_w;
                        vh_host_detail::pack_half_q80(w, dw, sum_sq_res, h0, h1, h2, lo_w);
                        const size_t hbase = static_cast<size_t>(s) * 96 + lane;
                        hi_row[hbase]      = h0;
                        hi_row[hbase + 32] = h1;
                        hi_row[hbase + 64] = h2;
                        lo_row[static_cast<size_t>(s) * 32 + lane] = lo_w;
                    }
                }
            }

            if (has_tail) {
                for (int b_local = 0; b_local < 8; ++b_local) {
                    const int blk_idx = S_full * 16 + b_local;
                    const uint8_t* blk = src_row + static_cast<size_t>(blk_idx) * 34;
                    uint16_t d_bits;
                    std::memcpy(&d_bits, blk, 2);
                    d_row[blk_idx] = d_bits;
                    const double dw = static_cast<double>(vh_host_detail::f16_to_f32_host(d_bits));
                    sum_sq_dw += dw * dw;

                    for (int half = 0; half < 2; ++half) {
                        const int lane = (b_local << 1) | half;
                        const int8_t* w = reinterpret_cast<const int8_t*>(blk + 2 + half * 16);
                        uint32_t h0, h1, h2, lo_w;
                        vh_host_detail::pack_half_q80(w, dw, sum_sq_res, h0, h1, h2, lo_w);
                        const size_t hbase = static_cast<size_t>(S_full) * 96 + lane;
                        hi_row[hbase]      = h0;
                        hi_row[hbase + 16] = h1;
                        hi_row[hbase + 32] = h2;
                        lo_row[static_cast<size_t>(S_full) * 32 + lane] = lo_w;
                    }
                }
            }

            if (row_meta_out) {
                row_meta_out[r] = make_float2(
                    static_cast<float>(std::sqrt(sum_sq_res) * 1.0001 + 1.0e-6),
                    static_cast<float>(std::sqrt(sum_sq_dw) * 1.0001 + 1.0e-6));
            }
        }
    };

    const int cap_thr = std::max(1, max_threads);
    const int n_threads = (rows >= 2048 && cap_thr > 1)
        ? static_cast<int>(std::min<unsigned>(static_cast<unsigned>(cap_thr),
                                              std::max<unsigned>(1u, std::thread::hardware_concurrency())))
        : 1;
    if (n_threads <= 1) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    const int chunk = (rows + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        const int b = t * chunk;
        const int e = std::min(rows, b + chunk);
        if (b < e) pool.emplace_back(worker, b, e);
    }
    for (auto& th : pool) th.join();
}

#ifdef __CUDACC__
namespace vh_detail {

constexpr int VH_WARPS = 4;
constexpr int VH_THREADS = VH_WARPS * 32;
constexpr int VH_S1_WARPS = 8;
constexpr int VH_S1_THREADS = VH_S1_WARPS * 32;

inline void vh_ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline int vh_card_valid_rows(int n_out, int v0, int n_vocab_unpad) {
    if (v0 >= n_vocab_unpad) return 0;
    const int rem = n_vocab_unpad - v0;
    return (rem < n_out) ? rem : n_out;
}

__device__ __forceinline__ float vh_half_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void vh_unpack_hi(uint32_t hi0, uint32_t hi1, uint32_t hi2,
                                             int32_t& b0, int32_t& b1, int32_t& b2, int32_t& b3) {
    b0 = static_cast<int32_t>((hi0 & 0x0F0F0F0Fu) | ((hi2 & 0x03030303u) << 4));
    b1 = static_cast<int32_t>(((hi0 >> 4) & 0x0F0F0F0Fu) | ((hi2 & 0x0C0C0C0Cu) << 2));
    b2 = static_cast<int32_t>((hi1 & 0x0F0F0F0Fu) | (hi2 & 0x30303030u));
    b3 = static_cast<int32_t>(((hi1 >> 4) & 0x0F0F0F0Fu) | ((hi2 & 0xC0C0C0C0u) >> 2));
}

__device__ __forceinline__ int32_t vh_recon_i8x4(int32_t b, uint32_t r2) {
    // Biased u = ((uint8_t)w ^ 0x80) >> 2 has 0..63 per byte, so (b << 2) has zero cross-byte carry.
    return static_cast<int32_t>(((static_cast<uint32_t>(b) << 2) | r2) ^ 0x80808080u);
}

// Monotonic float <-> uint32 order key matching k_topk_rows::tk_key (canonicalizes -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t vh_float_to_ord(float f) {
    if (!isfinite(f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float vh_ord_to_float(uint32_t k) {
    if (k == 0u) return -INFINITY;
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ unsigned long long vh_fkey(float v, int idx) {
    const uint32_t ord = vh_float_to_ord(v);
    if (ord == 0u) return 0ull;
    const uint32_t inv_id = ~static_cast<uint32_t>(idx);
    return (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(inv_id);
}

// Matches k_topk_rows in src/inkling_kernels.cuh
__device__ __forceinline__ float vh_apply_pen_scalar(float l, int cnt, float rpt, float freq, float pres) {
    if (!isfinite(l)) return l;
    const float lp = (l <= 0.0f) ? (l * rpt) : (l / rpt);
    return lp - static_cast<float>(cnt) * freq - pres;
}

__device__ __forceinline__ int vh_abs_i8(int32_t w, int shift) {
    const int32_t v = static_cast<int8_t>((w >> shift) & 0xFF);
    return v < 0 ? -v : v;
}

// Stage 0: precompute xd_half (0.5*da), sx253 (253*sum16(xq)), and act_meta ({act_l2, act_blk_l1})
// directly from Split-Q8 (xq, xd) produced by output_norm. Works for any n_in % 32 == 0.
static __global__ void __launch_bounds__(256)
k_vh_stage0_split(const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in,
                  float* __restrict__ xd_half, int32_t* __restrict__ sx253,
                  float2* __restrict__ act_meta) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = n_in >> 5;
    const int nhb = n_in >> 4;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int8_t* xq_t = xq + static_cast<size_t>(t) * n_in;
    const float* xd_t  = xd + static_cast<size_t>(t) * nb;
    float* xdh_t       = xd_half + static_cast<size_t>(t) * nb;
    int32_t* s253_t    = sx253 + static_cast<size_t>(t) * nhb;

    float l2_sum = 0.0f;
    float blk_l1_sq = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        const int4 v0 = *reinterpret_cast<const int4*>(xq_t + b * 32);
        const int4 v1 = *reinterpret_cast<const int4*>(xq_t + b * 32 + 16);
        const float da = xd_t[b];
        xdh_t[b] = 0.5f * da;

        const int32_t x[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int sx0 = 0, sx1 = 0, ax_blk = 0, xx_blk = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sx0 = __dp4a(x[i], 0x01010101, sx0);
            sx1 = __dp4a(x[4 + i], 0x01010101, sx1);
            xx_blk = __dp4a(x[i], x[i], xx_blk);
            xx_blk = __dp4a(x[4 + i], x[4 + i], xx_blk);
#pragma unroll
            for (int sh = 0; sh < 32; sh += 8) {
                ax_blk += vh_abs_i8(x[i], sh) + vh_abs_i8(x[4 + i], sh);
            }
        }
        s253_t[2 * b]     = 253 * sx0;
        s253_t[2 * b + 1] = 253 * sx1;
        l2_sum = fmaf(da * da, static_cast<float>(xx_blk), l2_sum);
        const float bl1 = 1.5f * fabsf(da) * static_cast<float>(ax_blk);
        blk_l1_sq = fmaf(bl1, bl1, blk_l1_sq);
    }

    l2_sum = warp_sum(l2_sum);
    blk_l1_sq = warp_sum(blk_l1_sq);

    __shared__ float sm2[8];
    __shared__ float sm1[8];
    if (lane == 0) {
        sm2[warp] = l2_sum;
        sm1[warp] = blk_l1_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float v2 = (lane < 8) ? sm2[lane] : 0.0f;
        float v1 = (lane < 8) ? sm1[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
            v2 += __shfl_xor_sync(0xffffffffu, v2, o);
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
        }
        if (lane == 0) act_meta[t] = make_float2(sqrtf(v2), sqrtf(v1));
    }
}

// Stage 1: 6-bit upper-plane interval scan with SMEM-cached activation stripes (reads hi weights ONCE across TN tokens!).
// Handles S_full 512-col stripes + optional 256-col tail half-stripe (lane < 16), unpadded vocab guard, and monotonic softcap.
template <int TN, int R_ROWS, bool WRITE_MAX>
static __global__ void __launch_bounds__(VH_S1_THREADS, 4)
k_vh_stage1(const uint32_t* __restrict__ hi, const uint16_t* __restrict__ wd,
            const float2* __restrict__ row_meta, const int32_t* __restrict__ perm_to_vocab,
            int n_in, int n_out, int n_valid, float softcap, float inv_cap,
            const int8_t* __restrict__ xq, const float* __restrict__ xd_half,
            const int32_t* __restrict__ sx253, const float2* __restrict__ act_meta,
            float* __restrict__ lb_out, float* __restrict__ ub_out,
            float* __restrict__ cta_max, int n_cta_x, int T_total) {
    static_assert(TN >= 1 && TN <= 8 && R_ROWS >= 1 && R_ROWS <= 4, "bad Stage-1 tile");
    static_assert(R_ROWS * TN <= 16, "Stage-1 accumulator budget exceeds 16 regs");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (blockIdx.x * VH_S1_WARPS + warp) * R_ROWS;
    const int t_base = blockIdx.y * 8;
    const int S_full = n_in >> 9;
    const bool has_tail = (n_in & 511) != 0;
    const int nb = n_in >> 5;
    const int nhb = n_in >> 4;
    const int row_hi_w = S_full * 96 + (has_tail ? 48 : 0);

    // Precompute valid row bitmask (guards n_out and unpadded vocab N_VOCAB_UNPAD)
    unsigned ok_mask = 0u;
#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
        const int r = r0 + ri;
        if (r < n_out) {
            const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
            if (vr < n_valid) ok_mask |= (1u << ri);
        }
    }

    float mid[R_ROWS][TN];
#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
#pragma unroll
        for (int ti = 0; ti < TN; ++ti) mid[ri][ti] = 0.0f;
    }

    __shared__ int4 sm_x[TN][32];
    __shared__ int32_t sm_s253[TN][32];
    __shared__ float sm_dah[TN][16];

#pragma unroll 1
    for (int s = 0; s < S_full; ++s) {
        if (tid < TN * 32) {
            const int ti = tid >> 5;
            const int ln = tid & 31;
            const int t = t_base + ti;
            if (t < T_total) {
                sm_x[ti][ln] = __ldg(reinterpret_cast<const int4*>(
                    xq + static_cast<size_t>(t) * n_in + (s << 9) + (ln << 4)));
                sm_s253[ti][ln] = __ldg(sx253 + static_cast<size_t>(t) * nhb + (s << 5) + ln);
                if ((ln & 1) == 0) {
                    sm_dah[ti][ln >> 1] = __ldg(xd_half + static_cast<size_t>(t) * nb + (s << 4) + (ln >> 1));
                }
            } else {
                sm_x[ti][ln] = make_int4(0, 0, 0, 0);
                sm_s253[ti][ln] = 0;
                if ((ln & 1) == 0) sm_dah[ti][ln >> 1] = 0.0f;
            }
        }
        __syncthreads();

        const int blk = (s << 4) + (lane >> 1);
#pragma unroll
        for (int ri = 0; ri < R_ROWS; ++ri) {
            if ((ok_mask >> ri) & 1u) {
                const int r = r0 + ri;
                const size_t hbase = static_cast<size_t>(r) * row_hi_w + static_cast<size_t>(s) * 96 + lane;
                const uint32_t hi0 = __ldg(hi + hbase);
                const uint32_t hi1 = __ldg(hi + hbase + 32);
                const uint32_t hi2 = __ldg(hi + hbase + 64);
                int32_t b0, b1, b2, b3;
                vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
                const float dw = vh_half_bits_to_f32(__ldg(wd + static_cast<size_t>(r) * nb + blk));
#pragma unroll
                for (int ti = 0; ti < TN; ++ti) {
                    const int4 xv = sm_x[ti][lane];
                    int du = __dp4a(b0, xv.x, 0);
                    du = __dp4a(b1, xv.y, du);
                    du = __dp4a(b2, xv.z, du);
                    du = __dp4a(b3, xv.w, du);
                    const int q2 = (du << 3) - sm_s253[ti][lane];
                    mid[ri][ti] = fmaf(dw * sm_dah[ti][lane >> 1], static_cast<float>(q2), mid[ri][ti]);
                }
            }
        }
        __syncthreads();
    }

    if (has_tail) {
        if (tid < TN * 16) {
            const int ti = tid >> 4;
            const int ln = tid & 15;
            const int t = t_base + ti;
            if (t < T_total) {
                sm_x[ti][ln] = __ldg(reinterpret_cast<const int4*>(
                    xq + static_cast<size_t>(t) * n_in + (S_full << 9) + (ln << 4)));
                sm_s253[ti][ln] = __ldg(sx253 + static_cast<size_t>(t) * nhb + (S_full << 5) + ln);
                if ((ln & 1) == 0) {
                    sm_dah[ti][ln >> 1] = __ldg(xd_half + static_cast<size_t>(t) * nb + (S_full << 4) + (ln >> 1));
                }
            } else {
                sm_x[ti][ln] = make_int4(0, 0, 0, 0);
                sm_s253[ti][ln] = 0;
                if ((ln & 1) == 0) sm_dah[ti][ln >> 1] = 0.0f;
            }
        }
        __syncthreads();

        if (lane < 16) {
            const int blk = (S_full << 4) + (lane >> 1);
#pragma unroll
            for (int ri = 0; ri < R_ROWS; ++ri) {
                if ((ok_mask >> ri) & 1u) {
                    const int r = r0 + ri;
                    const size_t hbase = static_cast<size_t>(r) * row_hi_w + static_cast<size_t>(S_full) * 96 + lane;
                    const uint32_t hi0 = __ldg(hi + hbase);
                    const uint32_t hi1 = __ldg(hi + hbase + 16);
                    const uint32_t hi2 = __ldg(hi + hbase + 32);
                    int32_t b0, b1, b2, b3;
                    vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
                    const float dw = vh_half_bits_to_f32(__ldg(wd + static_cast<size_t>(r) * nb + blk));
#pragma unroll
                    for (int ti = 0; ti < TN; ++ti) {
                        const int4 xv = sm_x[ti][lane];
                        int du = __dp4a(b0, xv.x, 0);
                        du = __dp4a(b1, xv.y, du);
                        du = __dp4a(b2, xv.z, du);
                        du = __dp4a(b3, xv.w, du);
                        const int q2 = (du << 3) - sm_s253[ti][lane];
                        mid[ri][ti] = fmaf(dw * sm_dah[ti][lane >> 1], static_cast<float>(q2), mid[ri][ti]);
                    }
                }
            }
        }
    }

    __shared__ float sm_max[VH_S1_WARPS][TN];
    if constexpr (WRITE_MAX) {
        if (lane == 0) {
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) sm_max[warp][ti] = -1.0e30f;
        }
    }

#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
        const int r = r0 + ri;
        if (r < n_out) {
            const bool is_valid = ((ok_mask >> ri) & 1u) != 0u;
            const float2 rm = (is_valid && row_meta) ? __ldg(row_meta + r) : make_float2(1.0e30f, 1.0e30f);
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) {
                const int t = t_base + ti;
                if (t >= T_total) continue;
                const float m = warp_sum(mid[ri][ti]);
                if (lane == 0) {
                    const size_t idx = static_cast<size_t>(t) * n_out + r;
                    if (!is_valid) {
                        ub_out[idx] = -INFINITY;
                        if constexpr (!WRITE_MAX) lb_out[idx] = -INFINITY;
                    } else {
                        const float2 am = act_meta[t];
                        const float e1_ub = rm.y * am.y;
                        const float e2_ub = rm.x * am.x;
                        const float hw = fminf(e1_ub, e2_ub) + fmaf(1.0e-3f, e1_ub, 1.0e-5f);
                        float lb = m - hw;
                        float ub = m + hw;
                        if (softcap > 0.0f) {
                            lb = softcap * tanhf(lb * inv_cap);
                            ub = softcap * tanhf(ub * inv_cap);
                            if (ub < lb) ub = lb;
                        }
                        if constexpr (WRITE_MAX) {
                            const bool ok = isfinite(lb) && isfinite(ub);
                            ub_out[idx] = ok ? ub : NAN;
                            const float lf = ok ? lb : -1.0e30f;
                            if (lf > sm_max[warp][ti]) sm_max[warp][ti] = lf;
                        } else {
                            lb_out[idx] = lb;
                            ub_out[idx] = ub;
                        }
                    }
                }
            }
        }
    }

    if constexpr (WRITE_MAX) {
        __syncthreads();
        if (tid < TN && t_base + tid < T_total) {
            float mv = -1.0e30f;
#pragma unroll
            for (int w = 0; w < VH_S1_WARPS; ++w) {
                if (sm_max[w][tid] > mv) mv = sm_max[w][tid];
            }
            cta_max[static_cast<size_t>(t_base + tid) * n_cta_x + blockIdx.x] = mv;
        }
    }
}

static __global__ void __launch_bounds__(256)
k_vh_max_reduce(const float* __restrict__ cta_max, int n_cta_x,
                float* __restrict__ lcut, uint32_t* __restrict__ cand_cnt) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = cta_max + static_cast<size_t>(t) * n_cta_x;
    float best = -1.0e30f;
    for (int i = tid; i < n_cta_x; i += blockDim.x) {
        const float v = row[i];
        if (v > best) best = v;
    }
    best = warp_max(best);

    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = best;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -1.0e30f;
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, v, o);
            if (other > v) v = other;
        }
        if (lane == 0) {
            lcut[t] = v;
            cand_cnt[t] = 0u;
        }
    }
}

// Sparse penalty interval update on softcapped [lb, ub] (monotonic for repeat > 0).
static __global__ void __launch_bounds__(256)
k_vh_apply_pen_bounds(float* __restrict__ lb, float* __restrict__ ub,
                      int n_out, int v0, int n_valid,
                      const int32_t* __restrict__ vocab_to_local,
                      const int* __restrict__ pen_tok, const int* __restrict__ pen_cnt,
                      const int* __restrict__ pen_n, int pen_stride,
                      const float* __restrict__ pen_par) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pn = pen_n ? pen_n[t] : 0;
    if (pn <= 0) return;

    const float rpt  = pen_par[t * 3 + 0];
    const float freq = pen_par[t * 3 + 1];
    const float pres = pen_par[t * 3 + 2];
    const int* pt = pen_tok + static_cast<size_t>(t) * pen_stride;
    const int* pc = pen_cnt + static_cast<size_t>(t) * pen_stride;
    float* lb_t = lb + static_cast<size_t>(t) * n_out;
    float* ub_t = ub + static_cast<size_t>(t) * n_out;

    for (int i = tid; i < pn; i += blockDim.x) {
        const int u = pt[i] - v0;
        const int cnt = pc[i];
        if (u < 0 || u >= n_valid || cnt <= 0) continue;
        const int r = vocab_to_local ? vocab_to_local[u] : u;
        if (rpt > 0.0f) {
            lb_t[r] = vh_apply_pen_scalar(lb_t[r], cnt, rpt, freq, pres);
            ub_t[r] = vh_apply_pen_scalar(ub_t[r], cnt, rpt, freq, pres);
        } else {
            lb_t[r] = -1.0e30f;
            ub_t[r] = 1.0e30f;
        }
    }
}

// Select the INK_TOPK_N-th (128th) highest lower bound among valid unpadded rows.
static __global__ void __launch_bounds__(256)
k_vh_select_lcut128(const float* __restrict__ lb, const float* __restrict__ ub,
                    const int32_t* __restrict__ perm_to_vocab,
                    int n_out, int n_valid, float* __restrict__ lcut,
                    uint32_t* __restrict__ cand_cnt) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lb_t = lb + static_cast<size_t>(t) * n_out;
    const float* ub_t = ub + static_cast<size_t>(t) * n_out;

    if (n_valid <= 0) {
        if (tid == 0) {
            lcut[t] = 1.0e30f;
            cand_cnt[t] = 0u;
        }
        return;
    }
    if (n_valid <= INK_TOPK_N) {
        if (tid == 0) {
            lcut[t] = -1.0e30f;
            cand_cnt[t] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = INK_TOPK_N;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int r = tid; r < n_out; r += blockDim.x) {
            const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
            if (vr >= n_valid) continue;
            const float lf = lb_t[r];
            const float uf = ub_t[r];
            const float val = (isfinite(lf) && isfinite(uf)) ? lf : -1.0e30f;
            const uint32_t ord = vh_float_to_ord(val);
            if ((ord & pref_mask) == (pref & pref_mask)) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int rem = s_rem;
            uint32_t sum = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (static_cast<int>(sum + c) >= rem || b == 0) {
                    s_rem = rem - static_cast<int>(sum);
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    break;
                }
                sum += c;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        lcut[t] = vh_ord_to_float(s_prefix);
        cand_cnt[t] = 0u;
    }
}

template <bool CHECK_LB>
static __global__ void __launch_bounds__(256)
k_vh_filter(const float* __restrict__ lb, const float* __restrict__ ub,
            const int32_t* __restrict__ perm_to_vocab,
            const float* __restrict__ lcut, int n_out, int n_valid,
            int32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_cnt) {
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const float cut = lcut[t];
    bool pass = false;
    if (r < n_out) {
        const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
        if (vr < n_valid) {
            const size_t idx = static_cast<size_t>(t) * n_out + r;
            const float uf = ub[idx];
            if constexpr (CHECK_LB) {
                const float lf = lb[idx];
                pass = (!isfinite(lf) || !isfinite(uf) || uf >= cut);
            } else {
                pass = (!isfinite(uf) || uf >= cut);
            }
        }
    }

    const unsigned mask = __ballot_sync(0xffffffffu, pass);
    if (!mask) return;
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    uint32_t base = 0;
    if (lane == leader) {
        base = atomicAdd(&cand_cnt[t], static_cast<uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    if (pass) {
        const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        cand_idx[static_cast<size_t>(t) * n_out + base + rank] = r;
    }
}

// Exact Stage-2 row dot product (reconstructs lossless int8 from hi + lo planes; handles full stripes + 256 tail).
__device__ __forceinline__ float vh_stage2_row(const uint32_t* __restrict__ hi, const uint32_t* __restrict__ lo,
                                               const uint16_t* __restrict__ wd, int n_in, int r,
                                               const int8_t* __restrict__ xq_t, const float* __restrict__ xd_t) {
    const int lane = threadIdx.x & 31;
    const int S_full = n_in >> 9;
    const bool has_tail = (n_in & 511) != 0;
    const int nb = n_in >> 5;
    const int row_hi_w = S_full * 96 + (has_tail ? 48 : 0);
    const int row_lo_w = S_full * 32 + (has_tail ? 16 : 0);
    const uint32_t* hi_r = hi + static_cast<size_t>(r) * row_hi_w;
    const uint32_t* lo_r = lo + static_cast<size_t>(r) * row_lo_w;
    const uint16_t* wd_r = wd + static_cast<size_t>(r) * nb;
    float acc = 0.0f;

    for (int s = 0; s < S_full; ++s) {
        const int hbase = s * 96 + lane;
        const uint32_t hi0 = __ldg(hi_r + hbase);
        const uint32_t hi1 = __ldg(hi_r + hbase + 32);
        const uint32_t hi2 = __ldg(hi_r + hbase + 64);
        const uint32_t lo0 = __ldg(lo_r + s * 32 + lane);
        int32_t b0, b1, b2, b3;
        vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
        const int32_t w0 = vh_recon_i8x4(b0, lo0 & 0x03030303u);
        const int32_t w1 = vh_recon_i8x4(b1, (lo0 >> 2) & 0x03030303u);
        const int32_t w2 = vh_recon_i8x4(b2, (lo0 >> 4) & 0x03030303u);
        const int32_t w3 = vh_recon_i8x4(b3, (lo0 >> 6) & 0x03030303u);

        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq_t + (s << 9) + (lane << 4)));
        const int blk = (s << 4) + (lane >> 1);
        const float dw = vh_half_bits_to_f32(__ldg(wd_r + blk));
        const float da = __ldg(xd_t + blk);

        int isum = __dp4a(w0, xv.x, 0);
        isum = __dp4a(w1, xv.y, isum);
        isum = __dp4a(w2, xv.z, isum);
        isum = __dp4a(w3, xv.w, isum);
        acc = fmaf(dw * da, static_cast<float>(isum), acc);
    }

    if (has_tail && lane < 16) {
        const int hbase = S_full * 96 + lane;
        const uint32_t hi0 = __ldg(hi_r + hbase);
        const uint32_t hi1 = __ldg(hi_r + hbase + 16);
        const uint32_t hi2 = __ldg(hi_r + hbase + 32);
        const uint32_t lo0 = __ldg(lo_r + S_full * 32 + lane);
        int32_t b0, b1, b2, b3;
        vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
        const int32_t w0 = vh_recon_i8x4(b0, lo0 & 0x03030303u);
        const int32_t w1 = vh_recon_i8x4(b1, (lo0 >> 2) & 0x03030303u);
        const int32_t w2 = vh_recon_i8x4(b2, (lo0 >> 4) & 0x03030303u);
        const int32_t w3 = vh_recon_i8x4(b3, (lo0 >> 6) & 0x03030303u);

        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq_t + (S_full << 9) + (lane << 4)));
        const int blk = (S_full << 4) + (lane >> 1);
        const float dw = vh_half_bits_to_f32(__ldg(wd_r + blk));
        const float da = __ldg(xd_t + blk);

        int isum = __dp4a(w0, xv.x, 0);
        isum = __dp4a(w1, xv.y, isum);
        isum = __dp4a(w2, xv.z, isum);
        isum = __dp4a(w3, xv.w, isum);
        acc = fmaf(dw * da, static_cast<float>(isum), acc);
    }

    return warp_sum(acc);
}

static __global__ void __launch_bounds__(VH_THREADS)
k_vh_stage2_verify(const uint32_t* __restrict__ hi, const uint32_t* __restrict__ lo,
                   const uint16_t* __restrict__ wd, const int32_t* __restrict__ perm_to_vocab,
                   int n_in, int n_out, float softcap, float inv_cap,
                   const int8_t* __restrict__ xq, const float* __restrict__ xd,
                   const int32_t* __restrict__ cand_idx, const uint32_t* __restrict__ cand_cnt,
                   unsigned long long* __restrict__ keys, unsigned* __restrict__ err) {
    const int t = blockIdx.y;
    const int cnt = static_cast<int>(cand_cnt[t]);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int8_t* xq_t = xq + static_cast<size_t>(t) * n_in;
    const float* xd_t  = xd + static_cast<size_t>(t) * nb;
    const int32_t* cands = cand_idx + static_cast<size_t>(t) * n_out;

    unsigned long long best_k = 0ull;
    const int stride = gridDim.x * VH_WARPS;
    for (int k = blockIdx.x * VH_WARPS + warp; k < cnt; k += stride) {
        const int r = cands[k];
        float acc = vh_stage2_row(hi, lo, wd, n_in, r, xq_t, xd_t);
        if (lane == 0) {
            if (!isfinite(acc)) {
                if (err) atomicOr(err, 16u);
            } else {
                if (softcap > 0.0f) acc = softcap * tanhf(acc * inv_cap);
                const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
                const unsigned long long cand_k = vh_fkey(acc, vr);
                if (cand_k > best_k) best_k = cand_k;
            }
        }
    }

    if (lane == 0 && best_k > 0ull) {
        atomicMax(&keys[t], best_k);
    }
}

static __global__ void __launch_bounds__(32)
k_vh_argmax_fin(int T, int v0, unsigned long long* __restrict__ keys,
                float* __restrict__ best_v, int* __restrict__ best_i) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const unsigned long long k = keys[t];
    if (k == 0ull) {
        best_v[t] = -INFINITY;
        best_i[t] = -1;
    } else {
        best_v[t] = vh_ord_to_float(static_cast<uint32_t>(k >> 32));
        best_i[t] = static_cast<int>(~static_cast<uint32_t>(k & 0xFFFFFFFFu)) + v0;
    }
    keys[t] = 0ull;
}

static __global__ void __launch_bounds__(VH_THREADS)
k_vh_stage2_top(const uint32_t* __restrict__ hi, const uint32_t* __restrict__ lo,
                const uint16_t* __restrict__ wd, int n_in, int n_out,
                float softcap, float inv_cap,
                const int8_t* __restrict__ xq, const float* __restrict__ xd,
                const int32_t* __restrict__ cand_idx, const uint32_t* __restrict__ cand_cnt,
                float* __restrict__ ub_logits, unsigned* __restrict__ err) {
    const int t = blockIdx.y;
    const int cnt = static_cast<int>(cand_cnt[t]);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int8_t* xq_t = xq + static_cast<size_t>(t) * n_in;
    const float* xd_t  = xd + static_cast<size_t>(t) * nb;
    const int32_t* cands = cand_idx + static_cast<size_t>(t) * n_out;
    float* dst_t = ub_logits + static_cast<size_t>(t) * n_out;

    const int stride = gridDim.x * VH_WARPS;
    for (int k = blockIdx.x * VH_WARPS + warp; k < cnt; k += stride) {
        const int r = cands[k];
        float acc = vh_stage2_row(hi, lo, wd, n_in, r, xq_t, xd_t);
        if (lane == 0) {
            if (!isfinite(acc)) {
                if (err) atomicOr(err, 16u);
            } else if (softcap > 0.0f) {
                acc = softcap * tanhf(acc * inv_cap);
            }
            dst_t[r] = acc;
        }
    }
}

static __global__ void __launch_bounds__(256)
k_vh_repen_logits(float* __restrict__ ub_logits, int n_out, int v0, int n_valid,
                  const int32_t* __restrict__ vocab_to_local,
                  const int* __restrict__ pen_tok, const int* __restrict__ pen_cnt,
                  const int* __restrict__ pen_n, int pen_stride,
                  const float* __restrict__ pen_par) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pn = pen_n ? pen_n[t] : 0;
    if (pn <= 0) return;

    const float rpt  = pen_par[t * 3 + 0];
    const float freq = pen_par[t * 3 + 1];
    const float pres = pen_par[t * 3 + 2];
    const int* pt = pen_tok + static_cast<size_t>(t) * pen_stride;
    const int* pc = pen_cnt + static_cast<size_t>(t) * pen_stride;
    float* dst_t = ub_logits + static_cast<size_t>(t) * n_out;

    for (int i = tid; i < pn; i += blockDim.x) {
        const int u = pt[i] - v0;
        const int cnt = pc[i];
        if (u < 0 || u >= n_valid || cnt <= 0) continue;
        const int r = vocab_to_local ? vocab_to_local[u] : u;
        dst_t[r] = vh_apply_pen_scalar(dst_t[r], cnt, rpt, freq, pres);
    }
}

// Exact Top-128 extraction over Stage-2 candidates with deterministic lowest-gid tie-breaking.
static __global__ void __launch_bounds__(256)
k_vh_topk_cand(const float* __restrict__ ub_logits, const int32_t* __restrict__ perm_to_vocab,
               int n_out, int v0,
               const int32_t* __restrict__ cand_idx, const uint32_t* __restrict__ cand_cnt,
               float* __restrict__ out_v, int* __restrict__ out_i) {
    constexpr int K = INK_TOPK_N;  // 128
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int M = static_cast<int>(cand_cnt[t]);
    const int32_t* cands = cand_idx + static_cast<size_t>(t) * n_out;
    const float* vals_t  = ub_logits + static_cast<size_t>(t) * n_out;
    const int K_eff = (M < K) ? M : K;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ uint32_t s_id_cut;
    __shared__ int s_out_cnt;
    __shared__ float sh_v[K];
    __shared__ int sh_i[K];

    if (M <= 0) {
        if (tid < K) {
            out_v[t * K + tid] = -INFINITY;
            out_i[t * K + tid] = -1;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = K_eff;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int k = tid; k < M; k += blockDim.x) {
            const uint32_t ord = vh_float_to_ord(vals_t[cands[k]]);
            if ((ord & pref_mask) == (pref & pref_mask)) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int rem = s_rem;
            uint32_t sum = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (static_cast<int>(sum + c) >= rem || b == 0) {
                    s_rem = rem - static_cast<int>(sum);
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    break;
                }
                sum += c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh_ord = s_prefix;
    if (tid == 0) {
        s_out_cnt = 0;
        s_id_cut = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (int k = tid; k < M; k += blockDim.x) {
        const int r = cands[k];
        const float f = vals_t[r];
        const uint32_t ord = vh_float_to_ord(f);
        if (ord > thresh_ord) {
            const int slot = atomicAdd(&s_out_cnt, 1);
            if (slot < K_eff) {
                const int gid = v0 + (perm_to_vocab ? __ldg(perm_to_vocab + r) : r);
                sh_v[slot] = f;
                sh_i[slot] = gid;
            }
        }
    }
    __syncthreads();

    const int strict_cnt = (s_out_cnt < K_eff) ? s_out_cnt : K_eff;
    const int need_ties = K_eff - strict_cnt;

    if (need_ties > 0) {
        if (tid == 0) {
            s_prefix = 0u;
            s_rem = need_ties;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
            for (int k = tid; k < M; k += blockDim.x) {
                const int r = cands[k];
                const uint32_t ord = vh_float_to_ord(vals_t[r]);
                if (ord == thresh_ord) {
                    const uint32_t gid = static_cast<uint32_t>(v0 + (perm_to_vocab ? __ldg(perm_to_vocab + r) : r));
                    if ((gid & pref_mask) == (pref & pref_mask)) {
                        atomicAdd(&hist[(gid >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                const int rem = s_rem;
                uint32_t sum = 0;
                for (int b = 0; b < 256; ++b) {
                    const uint32_t c = hist[b];
                    if (static_cast<int>(sum + c) >= rem || b == 255) {
                        s_rem = rem - static_cast<int>(sum);
                        s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                        break;
                    }
                    sum += c;
                }
            }
            __syncthreads();
        }
        if (tid == 0) s_id_cut = s_prefix;
        __syncthreads();

        const uint32_t id_cut = s_id_cut;
        for (int k = tid; k < M; k += blockDim.x) {
            const int r = cands[k];
            const float f = vals_t[r];
            if (vh_float_to_ord(f) == thresh_ord) {
                const int gid = v0 + (perm_to_vocab ? __ldg(perm_to_vocab + r) : r);
                if (static_cast<uint32_t>(gid) <= id_cut) {
                    const int slot = atomicAdd(&s_out_cnt, 1);
                    if (slot < K_eff) {
                        sh_v[slot] = f;
                        sh_i[slot] = gid;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid < K && tid >= K_eff) {
        sh_v[tid] = -INFINITY;
        sh_i[tid] = -1;
    }
    __syncthreads();

    for (int size = 2; size <= K; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < K) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool asc_dir = ((tid & size) == 0);
                    const float va = sh_v[tid];
                    const float vb = sh_v[ixj];
                    const int ia = sh_i[tid];
                    const int ib = sh_i[ixj];
                    const uint32_t oka = vh_float_to_ord(va);
                    const uint32_t okb = vh_float_to_ord(vb);
                    const bool a_better = (oka > okb) || (oka == okb && ia >= 0 && (ib < 0 || ia < ib));
                    if (asc_dir ? (!a_better) : a_better) {
                        sh_v[tid] = vb;
                        sh_i[tid] = ib;
                        sh_v[ixj] = va;
                        sh_i[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < K) {
        const float fv = sh_v[tid];
        const int fi = sh_i[tid];
        const bool valid_out = (tid < K_eff) && (fi >= 0) && isfinite(fv);
        out_v[t * K + tid] = valid_out ? fv : -INFINITY;
        out_i[t * K + tid] = valid_out ? fi : -1;
    }
}

// Exact full-logits kernel from 6+2 planes (used by DSpark non-FASTHEAD and Engine::last_logits).
// Reads hi+lo weights ONCE across TN tokens using SMEM-cached activation stripes.
// Writes logits[t * n_out_write + vr] for vr < n_out_write (unpermuted card-local vocab order!).
template <int TN, int R_ROWS>
static __global__ void __launch_bounds__(VH_S1_THREADS, 4)
k_vh_all_logits(const uint32_t* __restrict__ hi, const uint32_t* __restrict__ lo,
                const uint16_t* __restrict__ wd, const int32_t* __restrict__ perm_to_vocab,
                int n_in, int n_out, int n_out_write,
                const int8_t* __restrict__ xq, const float* __restrict__ xd,
                float* __restrict__ logits, int T_total) {
    static_assert(TN >= 1 && TN <= 8 && R_ROWS >= 1 && R_ROWS <= 4, "bad all_logits tile");
    static_assert(R_ROWS * TN <= 16, "all_logits accumulator budget exceeds 16 regs");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (blockIdx.x * VH_S1_WARPS + warp) * R_ROWS;
    const int t0_base = blockIdx.y * 8;
    const int S_full = n_in >> 9;
    const bool has_tail = (n_in & 511) != 0;
    const int nb = n_in >> 5;
    const int row_hi_w = S_full * 96 + (has_tail ? 48 : 0);
    const int row_lo_w = S_full * 32 + (has_tail ? 16 : 0);

    unsigned ok_mask = 0u;
#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
        const int r = r0 + ri;
        if (r < n_out) {
            const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
            if (vr < n_out_write) ok_mask |= (1u << ri);
        }
    }

    float acc[R_ROWS][TN];
#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
#pragma unroll
        for (int ti = 0; ti < TN; ++ti) acc[ri][ti] = 0.0f;
    }

    __shared__ int4 sm_x[TN][32];
    __shared__ float sm_da[TN][16];

#pragma unroll 1
    for (int s = 0; s < S_full; ++s) {
        if (tid < TN * 32) {
            const int ti = tid >> 5;
            const int ln = tid & 31;
            const int t = t0_base + ti;
            if (t < T_total) {
                sm_x[ti][ln] = __ldg(reinterpret_cast<const int4*>(
                    xq + static_cast<size_t>(t) * n_in + (s << 9) + (ln << 4)));
                if ((ln & 1) == 0) {
                    sm_da[ti][ln >> 1] = __ldg(xd + static_cast<size_t>(t) * nb + (s << 4) + (ln >> 1));
                }
            } else {
                sm_x[ti][ln] = make_int4(0, 0, 0, 0);
                if ((ln & 1) == 0) sm_da[ti][ln >> 1] = 0.0f;
            }
        }
        __syncthreads();

        const int blk = (s << 4) + (lane >> 1);
#pragma unroll
        for (int ri = 0; ri < R_ROWS; ++ri) {
            if ((ok_mask >> ri) & 1u) {
                const int r = r0 + ri;
                const size_t hbase = static_cast<size_t>(r) * row_hi_w + static_cast<size_t>(s) * 96 + lane;
                const uint32_t hi0 = __ldg(hi + hbase);
                const uint32_t hi1 = __ldg(hi + hbase + 32);
                const uint32_t hi2 = __ldg(hi + hbase + 64);
                const uint32_t lo0 = __ldg(lo + static_cast<size_t>(r) * row_lo_w + static_cast<size_t>(s) * 32 + lane);
                int32_t b0, b1, b2, b3;
                vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
                const int32_t w0 = vh_recon_i8x4(b0, lo0 & 0x03030303u);
                const int32_t w1 = vh_recon_i8x4(b1, (lo0 >> 2) & 0x03030303u);
                const int32_t w2 = vh_recon_i8x4(b2, (lo0 >> 4) & 0x03030303u);
                const int32_t w3 = vh_recon_i8x4(b3, (lo0 >> 6) & 0x03030303u);
                const float dw = vh_half_bits_to_f32(__ldg(wd + static_cast<size_t>(r) * nb + blk));
#pragma unroll
                for (int ti = 0; ti < TN; ++ti) {
                    const int4 xv = sm_x[ti][lane];
                    int isum = __dp4a(w0, xv.x, 0);
                    isum = __dp4a(w1, xv.y, isum);
                    isum = __dp4a(w2, xv.z, isum);
                    isum = __dp4a(w3, xv.w, isum);
                    acc[ri][ti] = fmaf(dw * sm_da[ti][lane >> 1], static_cast<float>(isum), acc[ri][ti]);
                }
            }
        }
        __syncthreads();
    }

    if (has_tail) {
        if (tid < TN * 16) {
            const int ti = tid >> 4;
            const int ln = tid & 15;
            const int t = t0_base + ti;
            if (t < T_total) {
                sm_x[ti][ln] = __ldg(reinterpret_cast<const int4*>(
                    xq + static_cast<size_t>(t) * n_in + (S_full << 9) + (ln << 4)));
                if ((ln & 1) == 0) {
                    sm_da[ti][ln >> 1] = __ldg(xd + static_cast<size_t>(t) * nb + (S_full << 4) + (ln >> 1));
                }
            } else {
                sm_x[ti][ln] = make_int4(0, 0, 0, 0);
                if ((ln & 1) == 0) sm_da[ti][ln >> 1] = 0.0f;
            }
        }
        __syncthreads();

        if (lane < 16) {
            const int blk = (S_full << 4) + (lane >> 1);
#pragma unroll
            for (int ri = 0; ri < R_ROWS; ++ri) {
                if ((ok_mask >> ri) & 1u) {
                    const int r = r0 + ri;
                    const size_t hbase = static_cast<size_t>(r) * row_hi_w + static_cast<size_t>(S_full) * 96 + lane;
                    const uint32_t hi0 = __ldg(hi + hbase);
                    const uint32_t hi1 = __ldg(hi + hbase + 16);
                    const uint32_t hi2 = __ldg(hi + hbase + 32);
                    const uint32_t lo0 = __ldg(lo + static_cast<size_t>(r) * row_lo_w + static_cast<size_t>(S_full) * 32 + lane);
                    int32_t b0, b1, b2, b3;
                    vh_unpack_hi(hi0, hi1, hi2, b0, b1, b2, b3);
                    const int32_t w0 = vh_recon_i8x4(b0, lo0 & 0x03030303u);
                    const int32_t w1 = vh_recon_i8x4(b1, (lo0 >> 2) & 0x03030303u);
                    const int32_t w2 = vh_recon_i8x4(b2, (lo0 >> 4) & 0x03030303u);
                    const int32_t w3 = vh_recon_i8x4(b3, (lo0 >> 6) & 0x03030303u);
                    const float dw = vh_half_bits_to_f32(__ldg(wd + static_cast<size_t>(r) * nb + blk));
#pragma unroll
                    for (int ti = 0; ti < TN; ++ti) {
                        const int4 xv = sm_x[ti][lane];
                        int isum = __dp4a(w0, xv.x, 0);
                        isum = __dp4a(w1, xv.y, isum);
                        isum = __dp4a(w2, xv.z, isum);
                        isum = __dp4a(w3, xv.w, isum);
                        acc[ri][ti] = fmaf(dw * sm_da[ti][lane >> 1], static_cast<float>(isum), acc[ri][ti]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int ri = 0; ri < R_ROWS; ++ri) {
        if ((ok_mask >> ri) & 1u) {
            const int r = r0 + ri;
            const int vr = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
#pragma unroll
            for (int ti = 0; ti < TN; ++ti) {
                const int t = t0_base + ti;
                if (t >= T_total) continue;
                const float a = warp_sum(acc[ri][ti]);
                if (lane == 0) logits[static_cast<size_t>(t) * n_out_write + vr] = a;
            }
        }
    }
}

// Batched FP16 centroid scorer (reads & unpacks each centroid ONCE across TN tokens -> 7x less DRAM & FP16 conv!).
// Supports cols % 256 == 0 (full 512-col stripes + optional 256-col tail half-stripe). Zero FP16x2 arithmetic.
template <int TN>
static __global__ void __launch_bounds__(VH_THREADS, 8)
k_vh_score_centroids(const uint16_t* __restrict__ cent_f16, int n_clusters, int n_in,
                     const int8_t* __restrict__ xq, const float* __restrict__ xd,
                     float* __restrict__ scores) {
    static_assert(TN >= 1 && TN <= 8, "k_vh_score_centroids supports TN in 1..8");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * VH_WARPS + warp;
    if (c >= n_clusters) return;

    const int S_full = n_in >> 9;
    const bool has_tail = (n_in & 511) != 0;
    const int nb = n_in >> 5;
    const uint16_t* c_ptr = cent_f16 + static_cast<size_t>(c) * n_in;

    float acc[TN];
#pragma unroll
    for (int ti = 0; ti < TN; ++ti) acc[ti] = 0.0f;

    auto eval_16 = [&](int off, int blk) {
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const uint2 c2 = __ldg(reinterpret_cast<const uint2*>(c_ptr + off + k * 4));
            const float f0 = vh_half_bits_to_f32(static_cast<uint16_t>(c2.x & 0xFFFFu));
            const float f1 = vh_half_bits_to_f32(static_cast<uint16_t>(c2.x >> 16));
            const float f2 = vh_half_bits_to_f32(static_cast<uint16_t>(c2.y & 0xFFFFu));
            const float f3 = vh_half_bits_to_f32(static_cast<uint16_t>(c2.y >> 16));
#pragma unroll
            for (int t = 0; t < TN; ++t) {
                const float da = __ldg(xd + static_cast<size_t>(t) * nb + blk);
                const int32_t xi = __ldg(reinterpret_cast<const int32_t*>(
                    xq + static_cast<size_t>(t) * n_in + off + k * 4));
                float bsum = f0 * static_cast<float>(static_cast<int8_t>(xi & 0xFF));
                bsum = fmaf(f1, static_cast<float>(static_cast<int8_t>((xi >> 8) & 0xFF)), bsum);
                bsum = fmaf(f2, static_cast<float>(static_cast<int8_t>((xi >> 16) & 0xFF)), bsum);
                bsum = fmaf(f3, static_cast<float>(static_cast<int8_t>((xi >> 24) & 0xFF)), bsum);
                acc[t] = fmaf(da, bsum, acc[t]);
            }
        }
    };

#pragma unroll 1
    for (int s = 0; s < S_full; ++s) {
        eval_16((s << 9) + (lane << 4), (s << 4) + (lane >> 1));
    }
    if (has_tail && lane < 16) {
        eval_16((S_full << 9) + (lane << 4), (S_full << 4) + (lane >> 1));
    }

#pragma unroll
    for (int t = 0; t < TN; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) scores[static_cast<size_t>(t) * n_clusters + c] = v;
    }
}

// Expands top_clusters highest-scoring clusters into contiguous local row indices cand_idx[t, 0..M-1].
static __global__ void __launch_bounds__(256)
k_vh_expand_clusters(const float* __restrict__ scores, const int32_t* __restrict__ cluster_off,
                     int n_clusters, int top_clusters, int cand_stride,
                     int32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_cnt) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* sc = scores + static_cast<size_t>(t) * n_clusters;
    const int K = (top_clusters < n_clusters) ? top_clusters : n_clusters;
    int32_t* dst = cand_idx + static_cast<size_t>(t) * cand_stride;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ int s_tie_budget;
    __shared__ uint32_t s_write_pos;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = K;
        s_tie_budget = 0;
        s_write_pos = 0u;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int c = tid; c < n_clusters; c += blockDim.x) {
            const float f = sc[c];
            const uint32_t ord = vh_float_to_ord(isfinite(f) ? f : -1.0e30f);
            if ((ord & pref_mask) == (pref & pref_mask)) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int rem = s_rem;
            uint32_t sum = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = hist[b];
                if (static_cast<int>(sum + cnt) >= rem || b == 0) {
                    s_rem = rem - static_cast<int>(sum);
                    s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                    break;
                }
                sum += cnt;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_tie_budget = s_rem;
        s_write_pos = 0u;
    }
    __syncthreads();

    __shared__ int sh_eq_w[8], sh_tk_w[8], sh_nsel, sh_chunk_tie;
    __shared__ int sh_rb[256], sh_re[256];
    const uint32_t thresh_ord = s_prefix;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int c_base = 0; c_base < n_clusters; c_base += 256) {
        const int c = c_base + tid;
        bool gt = false, eq = false;
        if (c < n_clusters) {
            const float f = sc[c];
            const uint32_t ord = vh_float_to_ord(isfinite(f) ? f : -1.0e30f);
            gt = (ord > thresh_ord);
            eq = (ord == thresh_ord);
        }
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) sh_eq_w[warp] = __popc(eq_mask);
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                const int cnt = sh_eq_w[w];
                sh_eq_w[w] = acc;
                acc += cnt;
            }
            const int bud = s_tie_budget;
            sh_chunk_tie = bud;
            s_tie_budget = (bud > acc) ? (bud - acc) : 0;
        }
        __syncthreads();

        const int eq_rank = sh_eq_w[warp] + __popc(eq_mask & ((1u << lane) - 1u));
        const bool take = gt || (eq && eq_rank < sh_chunk_tie);
        const uint32_t tk_mask = __ballot_sync(0xffffffffu, take);
        if (lane == 0) sh_tk_w[warp] = __popc(tk_mask);
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                const int cnt = sh_tk_w[w];
                sh_tk_w[w] = acc;
                acc += cnt;
            }
            sh_nsel = acc;
        }
        __syncthreads();

        if (take) {
            const int slot = sh_tk_w[warp] + __popc(tk_mask & ((1u << lane) - 1u));
            sh_rb[slot] = cluster_off[c];
            sh_re[slot] = cluster_off[c + 1];
        }
        __syncthreads();

        const int nsel = sh_nsel;
        uint32_t base = s_write_pos;
        for (int i = 0; i < nsel; ++i) {
            const int rb = sh_rb[i];
            const int len = sh_re[i] - rb;
            for (int j = tid; j < len; j += blockDim.x) {
                const uint32_t pos = base + static_cast<uint32_t>(j);
                if (pos < static_cast<uint32_t>(cand_stride)) dst[pos] = rb + j;
            }
            base += static_cast<uint32_t>(len > 0 ? len : 0);
        }
        if (tid == 0) s_write_pos = base;
        __syncthreads();
    }

    if (tid == 0) {
        cand_cnt[t] = (s_write_pos < static_cast<uint32_t>(cand_stride))
            ? s_write_pos : static_cast<uint32_t>(cand_stride);
    }
}

// Compact DSpark Stage-2 base-logit evaluator:
// Reads local permuted row r = cand_idx[t, k], computes exact 6+2 dot product,
// writes base_cand_logits[t, k] = dot and replaces cand_idx[t, k] in-place with
// unpermuted card-local vocab offset u = perm_to_vocab[r] for compact markov_w2!
static __global__ void __launch_bounds__(VH_THREADS)
k_vh_stage2_fast_base(const uint32_t* __restrict__ hi, const uint32_t* __restrict__ lo,
                      const uint16_t* __restrict__ wd, const int32_t* __restrict__ perm_to_vocab,
                      int n_in, int cand_stride,
                      const int8_t* __restrict__ xq, const float* __restrict__ xd,
                      int32_t* __restrict__ cand_idx, const uint32_t* __restrict__ cand_cnt,
                      float* __restrict__ base_cand_logits) {
    const int t = blockIdx.y;
    const int cnt = static_cast<int>(cand_cnt[t]);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_in >> 5;
    const int8_t* xq_t = xq + static_cast<size_t>(t) * n_in;
    const float* xd_t  = xd + static_cast<size_t>(t) * nb;
    int32_t* cands = cand_idx + static_cast<size_t>(t) * cand_stride;
    float* dst_t   = base_cand_logits + static_cast<size_t>(t) * cand_stride;

    const int stride = gridDim.x * VH_WARPS;
    for (int k = blockIdx.x * VH_WARPS + warp; k < cnt; k += stride) {
        const int r = cands[k];
        const float acc = vh_stage2_row(hi, lo, wd, n_in, r, xq_t, xd_t);
        if (lane == 0) {
            dst_t[k] = acc;
            cands[k] = perm_to_vocab ? __ldg(perm_to_vocab + r) : r;
        }
    }
}

inline int launch_stage1(const VHead6p2& w, const int8_t* xq, int T, int n_valid,
                         float softcap, bool write_max, const VHeadWork& work, cudaStream_t stream) {
    const float2* row_meta = static_cast<const float2*>(w.row_meta);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    int n_cta_x = 0;

    auto go = [&](auto tn_c, auto rr_c, int ny) {
        constexpr int TN = decltype(tn_c)::value;
        constexpr int RR = decltype(rr_c)::value;
        const int rpc = VH_S1_WARPS * RR;
        n_cta_x = (w.n_out + rpc - 1) / rpc;
        const dim3 grid(n_cta_x, ny);
        if (write_max) {
            k_vh_stage1<TN, RR, true><<<grid, VH_S1_THREADS, 0, stream>>>(
                w.hi, w.d, row_meta, w.perm_to_vocab, w.n_in, w.n_out, n_valid, softcap, inv_cap,
                xq, work.xd_half, work.sx253, work.act_meta, work.lb, work.ub,
                work.cta_max, n_cta_x, T);
        } else {
            k_vh_stage1<TN, RR, false><<<grid, VH_S1_THREADS, 0, stream>>>(
                w.hi, w.d, row_meta, w.perm_to_vocab, w.n_in, w.n_out, n_valid, softcap, inv_cap,
                xq, work.xd_half, work.sx253, work.act_meta, work.lb, work.ub,
                work.cta_max, n_cta_x, T);
        }
    };

    switch (T) {
        case 1: go(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, 1); break;
        case 2: go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, 1); break;
        case 3: go(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, 1); break;
        case 4: go(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1); break;
        case 5: go(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, 1); break;
        case 6: go(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, 1); break;
        case 7: go(std::integral_constant<int, 7>{}, std::integral_constant<int, 2>{}, 1); break;
        case 8: go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, 1); break;
        default: go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, (T + 7) / 8); break;
    }
    return n_cta_x;
}

}  // namespace vh_detail

// =============================================================================
// Public Launch Wrappers (namespace ink)
// =============================================================================

// Exact full-row logits from 6+2 split planes into unpermuted logits[T * n_out_write].
inline void vhead_all_logits_6p2(const VHead6p2& w, const int8_t* xq, const float* xd,
                                 float* logits, int T, int n_out_write, cudaStream_t stream) {
    if (T <= 0 || T > INK_MAXT) throw std::invalid_argument("vhead_all_logits_6p2: bad T");
    if (n_out_write <= 0 || n_out_write > w.n_out) {
        throw std::invalid_argument("vhead_all_logits_6p2: bad n_out_write");
    }
    auto go = [&](auto tn_c, auto rr_c, int ny) {
        constexpr int TN = decltype(tn_c)::value;
        constexpr int RR = decltype(rr_c)::value;
        const int rpc = vh_detail::VH_S1_WARPS * RR;
        const int n_cta_x = (w.n_out + rpc - 1) / rpc;
        const dim3 grid(n_cta_x, ny);
        vh_detail::k_vh_all_logits<TN, RR><<<grid, vh_detail::VH_S1_THREADS, 0, stream>>>(
            w.hi, w.lo, w.d, w.perm_to_vocab, w.n_in, w.n_out, n_out_write, xq, xd, logits, T);
    };
    switch (T) {
        case 1: go(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, 1); break;
        case 2: go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, 1); break;
        case 3: go(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, 1); break;
        case 4: go(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1); break;
        case 5: go(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, 1); break;
        case 6: go(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, 1); break;
        case 7: go(std::integral_constant<int, 7>{}, std::integral_constant<int, 2>{}, 1); break;
        case 8: go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, 1); break;
        default: go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, (T + 7) / 8); break;
    }
    vh_detail::vh_ck("vhead_all_logits_6p2");
}

// Lossless 6+2 greedy verifier with monotonic softcap and unpadded vocab guard.
inline void vhead_verify_6p2(const VHead6p2& w, const int8_t* xq, const float* xd,
                             int T, int v0, int n_vocab_unpad, float softcap,
                             float* best_v, int* best_i,
                             const VHeadWork& work, cudaStream_t stream) {
    if (T <= 0 || T > work.max_T) throw std::invalid_argument("vhead_verify_6p2: bad T");
    if (w.n_out > work.max_rows || w.n_in > work.max_in) {
        throw std::invalid_argument("vhead_verify_6p2: work buffer too small");
    }
    const int n_valid = vh_detail::vh_card_valid_rows(w.n_out, v0, n_vocab_unpad);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    vh_detail::k_vh_stage0_split<<<T, 256, 0, stream>>>(
        xq, xd, w.n_in, work.xd_half, work.sx253, work.act_meta);

    const int n_cta_x = vh_detail::launch_stage1(w, xq, T, n_valid, softcap, true, work, stream);
    vh_detail::k_vh_max_reduce<<<T, 256, 0, stream>>>(
        work.cta_max, n_cta_x, work.lcut, work.cand_cnt);

    const dim3 fgrid((w.n_out + 255) / 256, T);
    vh_detail::k_vh_filter<false><<<fgrid, 256, 0, stream>>>(
        work.lb, work.ub, w.perm_to_vocab, work.lcut, w.n_out, n_valid,
        work.cand_idx, work.cand_cnt);

    const dim3 s2grid(240, T);
    vh_detail::k_vh_stage2_verify<<<s2grid, vh_detail::VH_THREADS, 0, stream>>>(
        w.hi, w.lo, w.d, w.perm_to_vocab, w.n_in, w.n_out, softcap, inv_cap,
        xq, xd, work.cand_idx, work.cand_cnt, work.am_keys, work.err);
    vh_detail::k_vh_argmax_fin<<<1, T, 0, stream>>>(T, v0, work.am_keys, best_v, best_i);
    vh_detail::vh_ck("vhead_verify_6p2");
}

// Lossless 6+2 Top-128 extraction with monotonic softcap, sparse penalties, and unpadded vocab guard.
inline void vhead_top_tokens_6p2(const VHead6p2& w, const int8_t* xq, const float* xd,
                                 int T, int v0, int n_vocab_unpad, float softcap,
                                 const int* pen_tok, const int* pen_cnt, const int* pen_n,
                                 int pen_stride, const float* pen_par,
                                 float* out_v, int* out_i,
                                 const VHeadWork& work, cudaStream_t stream) {
    if (T <= 0 || T > work.max_T) throw std::invalid_argument("vhead_top_tokens_6p2: bad T");
    if (w.n_out > work.max_rows || w.n_in > work.max_in) {
        throw std::invalid_argument("vhead_top_tokens_6p2: work buffer too small");
    }
    const int n_valid = vh_detail::vh_card_valid_rows(w.n_out, v0, n_vocab_unpad);
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    vh_detail::k_vh_stage0_split<<<T, 256, 0, stream>>>(
        xq, xd, w.n_in, work.xd_half, work.sx253, work.act_meta);

    vh_detail::launch_stage1(w, xq, T, n_valid, softcap, false, work, stream);

    if (pen_tok && pen_cnt && pen_n && pen_par) {
        vh_detail::k_vh_apply_pen_bounds<<<T, 256, 0, stream>>>(
            work.lb, work.ub, w.n_out, v0, n_valid, w.vocab_to_local,
            pen_tok, pen_cnt, pen_n, pen_stride, pen_par);
    }

    vh_detail::k_vh_select_lcut128<<<T, 256, 0, stream>>>(
        work.lb, work.ub, w.perm_to_vocab, w.n_out, n_valid, work.lcut, work.cand_cnt);

    const dim3 fgrid((w.n_out + 255) / 256, T);
    vh_detail::k_vh_filter<true><<<fgrid, 256, 0, stream>>>(
        work.lb, work.ub, w.perm_to_vocab, work.lcut, w.n_out, n_valid,
        work.cand_idx, work.cand_cnt);

    const dim3 s2grid(240, T);
    vh_detail::k_vh_stage2_top<<<s2grid, vh_detail::VH_THREADS, 0, stream>>>(
        w.hi, w.lo, w.d, w.n_in, w.n_out, softcap, inv_cap,
        xq, xd, work.cand_idx, work.cand_cnt, work.ub, work.err);

    if (pen_tok && pen_cnt && pen_n && pen_par) {
        vh_detail::k_vh_repen_logits<<<T, 256, 0, stream>>>(
            work.ub, w.n_out, v0, n_valid, w.vocab_to_local,
            pen_tok, pen_cnt, pen_n, pen_stride, pen_par);
    }

    vh_detail::k_vh_topk_cand<<<T, 256, 0, stream>>>(
        work.ub, w.perm_to_vocab, w.n_out, v0, work.cand_idx, work.cand_cnt, out_v, out_i);
    vh_detail::vh_ck("vhead_top_tokens_6p2");
}

// Clustered DSpark FASTHEAD base-logit shortlist:
//   1. k_vh_score_centroids (batched across T <= 8)
//   2. k_vh_expand_clusters -> top_clusters local row ranges
//   3. k_vh_stage2_fast_base -> compact base_cand_logits[t, 0..M-1] + unpermuted vocab offsets cand_idx[t, 0..M-1]
inline void vhead_ds_fast_base_6p2(const VHead6p2& w, const uint16_t* cent_f16,
                                   const int32_t* cluster_off, int n_clusters, int top_clusters,
                                   const int8_t* xq, const float* xd, int T, int cand_stride,
                                   float* cent_scores, float* base_cand_logits,
                                   int32_t* cand_idx, uint32_t* cand_cnt, cudaStream_t stream) {
    if (T <= 0 || T > 8) throw std::invalid_argument("vhead_ds_fast_base_6p2: T must be in 1..8");
    if (n_clusters <= 0 || top_clusters <= 0) {
        throw std::invalid_argument("vhead_ds_fast_base_6p2: bad cluster counts");
    }
    const int k_eff = (top_clusters < n_clusters) ? top_clusters : n_clusters;
    const int cgrid = (n_clusters + vh_detail::VH_WARPS - 1) / vh_detail::VH_WARPS;
    auto launch_cent = [&](auto tn_c) {
        constexpr int TN = decltype(tn_c)::value;
        vh_detail::k_vh_score_centroids<TN><<<cgrid, vh_detail::VH_THREADS, 0, stream>>>(
            cent_f16, n_clusters, w.n_in, xq, xd, cent_scores);
    };
    switch (T) {
        case 1: launch_cent(std::integral_constant<int, 1>{}); break;
        case 2: launch_cent(std::integral_constant<int, 2>{}); break;
        case 3: launch_cent(std::integral_constant<int, 3>{}); break;
        case 4: launch_cent(std::integral_constant<int, 4>{}); break;
        case 5: launch_cent(std::integral_constant<int, 5>{}); break;
        case 6: launch_cent(std::integral_constant<int, 6>{}); break;
        case 7: launch_cent(std::integral_constant<int, 7>{}); break;
        default: launch_cent(std::integral_constant<int, 8>{}); break;
    }

    vh_detail::k_vh_expand_clusters<<<T, 256, 0, stream>>>(
        cent_scores, cluster_off, n_clusters, k_eff, cand_stride, cand_idx, cand_cnt);

    const dim3 s2grid(240, T);
    vh_detail::k_vh_stage2_fast_base<<<s2grid, vh_detail::VH_THREADS, 0, stream>>>(
        w.hi, w.lo, w.d, w.perm_to_vocab, w.n_in, cand_stride, xq, xd,
        cand_idx, cand_cnt, base_cand_logits);
    vh_detail::vh_ck("vhead_ds_fast_base_6p2");
}

#endif  // __CUDACC__

}  // namespace ink
