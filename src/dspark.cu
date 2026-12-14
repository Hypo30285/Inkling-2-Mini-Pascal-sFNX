// dspark.cu — Pure-Pascal sm_61 TP=NCARD DSpark block-diffusion speculative drafter for Inkling-2-Mini.
// Matches llama.cpp dspark.cpp / dflash.cpp and dspark-Inkling-2-Mini-Z420-Q8_0.gguf:
//   - Target layer taps [5, 23, 41, 48] -> per-layer ctx_mix/ctx_norm -> k_ctx/v_ctx + f_rnn
//   - 3 transformer layers: 24 Q heads, 8 KV heads, HD=128, FF=9216, NeoX RoPE theta=1e6
//   - Block-uniform SWA pattern [SWA 1025, full, SWA 1025], non-causal over block [0..B-1]
//   - Shared target lm_head (Q8S / Q6_K / F32, unpadded slice) + RNN Markov head + 30.0 softcap
//   - Stage 1+2: adaptive early-stop via online Milakov-Gimelshein full-200K softmax,
//     auto-VRAM markov_w1 (51.9 MiB Q8_0) + fused k_ds_w1_pack_joint_q8, CUDA-graphed body &
//     Markov chain, pure-sm_61 4-pass radix Top-64, and overlapped pinned multi-GPU D2H.
//   - Pure sm_61 ONLY (0 HMMA, 0 HFMA2/HMUL2/HADD2, <= 48 KB SMEM, 0 B stack spills)
#define INK_DSPARK_KERNELS_IMPL
#include "dspark.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "peer_ring.cuh"
#include "platform.hpp"
#include "sm61_ops.cuh"

namespace ink {

namespace {

constexpr int DS_TAP_MAX  = 256;   // Max rows captured per prefill chunk or verify window
constexpr int DS_INJ_TILE = 16;    // Tile height for inject() scratch buffers (>= DS_BLK_MAX)
constexpr int DS_RING_CALL_BASE = 200;  // Disjoint from InklingEngine ring calls [0..191]
constexpr float DS_KQ_SCALE = 0.08838834764831845f;  // 1.0f / sqrtf(128.0f)

static_assert(DS_INJ_TILE >= DS_BLK_MAX, "DS_INJ_TILE must cover DS_BLK_MAX");
static_assert(N_EMB == 2304 && (N_EMB % 256) == 0, "DSpark assumes N_EMB = 2304");
static_assert(HD == 128, "DSpark assumes HD = 128");
static_assert(Q_PER_KV == 3, "DSpark assumes 24 Q / 8 KV = 3 Q heads per KV head");
static_assert((DS_FF_CARD % 32) == 0, "DS_FF_CARD must divide by 32");
static_assert((Q_DIM_CARD % 32) == 0, "Q_DIM_CARD must divide by 32");
static_assert((KV_DIM_CARD % 32) == 0, "KV_DIM_CARD must divide by 32");
static_assert((DS_RANK % 32) == 0 && DS_RANK == 256, "DS_RANK must be 256");
static_assert((DS_JOINT_IN % 32) == 0 && DS_JOINT_IN == 5120, "DS_JOINT_IN must be 5120");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("dspark cuda ") + what + ": " + cudaGetErrorString(e));
    }
}

inline float h2f_host(uint16_t h) {
    const uint32_t s = ((uint32_t) (h >> 15)) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | (0xFFu << 23) | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &u, sizeof out);
    return out;
}

void dequant_q8_0_host(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + (size_t) b * 34;
        uint16_t d16;
        std::memcpy(&d16, p, 2);
        const float d = h2f_host(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) {
            dst[b * 32 + j] = d * (float) qs[j];
        }
    }
}

void dequant_q6_k_host(const uint8_t* src, float* dst, int n) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d16;
        std::memcpy(&d16, blk + 208, 2);
        const float d = h2f_host(d16);
        float* y = dst + b * 256;
        for (int n0 = 0; n0 < 256; n0 += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l + 0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l + 0]  = d * (float) sc[is + 0] * (float) q1;
                y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                y[l + 96] = d * (float) sc[is + 6] * (float) q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void* card_alloc(DSparkCard& dc, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "card cudaMalloc");
    dc.dev_allocs.push_back(p);
    return p;
}

void* state_alloc(DSparkState& st, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "state cudaMalloc");
    st.dev_allocs.push_back(p);
    return p;
}

void* state_host_alloc(DSparkState& st, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    ck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable), "state cudaHostAlloc");
    st.host_allocs.push_back(p);
    return p;
}

const float* upload_f32_slice(DSparkCard& dc, const Tensor& t, size_t off_elems = 0, size_t count = 0) {
    if (t.type != T_F32) {
        throw std::runtime_error("dspark: expected F32 tensor '" + t.name + "'");
    }
    const size_t total = t.nbytes / sizeof(float);
    const size_t n = count ? count : (total - off_elems);
    float* p = reinterpret_cast<float*>(card_alloc(dc, n * sizeof(float)));
    ck(cudaMemcpy(p, reinterpret_cast<const float*>(t.data) + off_elems,
                  n * sizeof(float), cudaMemcpyHostToDevice), "upload f32");
    return p;
}

DW upload_q8s_slice(DSparkCard& dc, const Tensor& t, int r0, int r1, int c0, int c1) {
    if (t.type != T_Q8_0) {
        throw std::runtime_error("dspark: expected Q8_0 tensor '" + t.name + "'");
    }
    const int n_out = r1 - r0;
    const int n_in = c1 - c0;
    if ((c0 % 32) != 0 || (n_in % 32) != 0) {
        throw std::runtime_error("dspark: Q8_0 col slice not 32-aligned on '" + t.name + "'");
    }
    const size_t src_rb = t.row_bytes();
    const int nb = n_in / 32;
    const int b0 = c0 / 32;

    std::vector<int8_t> hq((size_t) n_out * n_in);
    std::vector<uint16_t> hd((size_t) n_out * nb);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* row = t.data + (size_t) (r0 + r) * src_rb + (size_t) b0 * 34;
        int8_t* dq = hq.data() + (size_t) r * n_in;
        uint16_t* dd = hd.data() + (size_t) r * nb;
        for (int b = 0; b < nb; ++b) {
            std::memcpy(&dd[b], row + (size_t) b * 34, 2);
            std::memcpy(dq + b * 32, row + (size_t) b * 34 + 2, 32);
        }
    }

    DW w;
    w.type = T_Q8_0;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_bytes = (size_t) nb * 34;
    w.split_packed = true;
    w.q8s.q = reinterpret_cast<int8_t*>(card_alloc(dc, hq.size()));
    w.q8s.d = reinterpret_cast<uint16_t*>(card_alloc(dc, hd.size() * sizeof(uint16_t)));
    ck(cudaMemcpy(w.q8s.q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "upload Q8S q");
    ck(cudaMemcpy(w.q8s.d, hd.data(), hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload Q8S d");
    return w;
}

std::string ds_layer_name(int l, const char* suffix) {
    return "blk." + std::to_string(l) + "." + suffix;
}

// ============================================================================
// Pure-Pascal sm_61 CUDA Kernels (0 HMMA, 0 HFMA2/HMUL2/HADD2, 0 B spills)
// ============================================================================

__device__ __forceinline__ float ds_block_sum256(float v, float* sh8) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh8[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sh8[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float ds_block_sum128(float v, float* sh4) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh4[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) s += sh4[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ uint32_t ds_load_u32_2b(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

#if INK_NCARD > 1
__global__ void __launch_bounds__(32) k_ds_inc_tag(unsigned* __restrict__ tagp) {
    if (threadIdx.x == 0) {
        *tagp = *tagp + 1u;
    }
}
#endif

__global__ void __launch_bounds__(256) k_ds_zero_f32(float* __restrict__ dst, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// Mix 4 target taps -> RMSNorm -> store into f_rnn_ring[(pos0 + off + r) & 63].
// Grid: step blocks, Block: 256 threads (8 warps x 9 Q8-blocks = 72 blocks = 2304).
__global__ void __launch_bounds__(256)
k_ds_ctx_mix_frnn(const float* __restrict__ t0, const float* __restrict__ t1,
                  const float* __restrict__ t2, const float* __restrict__ t3,
                  const float* __restrict__ mix_w, const float* __restrict__ norm_w,
                  float* __restrict__ f_rnn_ring, int off, int pos0, float eps) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row_off = (size_t) (off + r) * N_EMB;

    const float m0 = mix_w[0], m1 = mix_w[1], m2 = mix_w[2], m3 = mix_w[3];
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = (warp + k * 8) * 32 + lane;
        const float x = m0 * t0[row_off + idx] + m1 * t1[row_off + idx]
                      + m2 * t2[row_off + idx] + m3 * t3[row_off + idx];
        v[k] = x;
        ss = fmaf(x, x, ss);
    }
    const float inv = rsqrtf(ds_block_sum256(ss, sh) / (float) N_EMB + eps);
    float* dst = f_rnn_ring + (size_t) ((pos0 + off + r) & 63) * N_EMB;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = (warp + k * 8) * 32 + lane;
        dst[idx] = v[k] * inv * norm_w[idx];
    }
}

// Mix 4 target taps -> RMSNorm -> fused Split-Q8 (xq, xd) for wk_ctx / wv_ctx.
// Grid: step blocks, Block: 256 threads.
__global__ void __launch_bounds__(256)
k_ds_ctx_mix_norm_q8(const float* __restrict__ t0, const float* __restrict__ t1,
                     const float* __restrict__ t2, const float* __restrict__ t3,
                     const float* __restrict__ mix_w, const float* __restrict__ norm_w,
                     int8_t* __restrict__ xq, float* __restrict__ xd, int off, float eps) {
    __shared__ float sh[8];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t row_off = (size_t) (off + r) * N_EMB;

    const float m0 = mix_w[0], m1 = mix_w[1], m2 = mix_w[2], m3 = mix_w[3];
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = (warp + k * 8) * 32 + lane;
        const float x = m0 * t0[row_off + idx] + m1 * t1[row_off + idx]
                      + m2 * t2[row_off + idx] + m3 * t3[row_off + idx];
        v[k] = x;
        ss = fmaf(x, x, ss);
    }
    const float inv = rsqrtf(ds_block_sum256(ss, sh) / (float) N_EMB + eps);
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int bl = warp + k * 8;
        const int idx = bl * 32 + lane;
        const float y = v[k] * inv * norm_w[idx];
        const float amax = warp_max(fabsf(y));
        const float d = amax / 127.0f;
        const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(y / d))) : 0;
        xq[(size_t) r * N_EMB + idx] = (int8_t) q;
        if (lane == 0) xd[(size_t) r * (N_EMB / 32) + bl] = d;
    }
}

// Per-head K RMSNorm + NeoX RoPE (theta=1e6, HD=128) and FP16 store to DSpark KV cache.
// Grid: dim3(NKV_CARD, step), Block: 128.
__global__ void __launch_bounds__(128)
k_ds_inject_kv(const float* __restrict__ k_buf, const float* __restrict__ v_buf,
               const float* __restrict__ k_ctx_norm,
               __half* __restrict__ k_cache, __half* __restrict__ v_cache,
               int pos0, int kv_cap, bool is_swa, float eps) {
    __shared__ float sh[4];
    __shared__ float sk[HD];
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int i = threadIdx.x;
    const int pos = pos0 + r;
    const int slot = is_swa ? (pos % kv_cap) : pos;
    if (slot < 0 || slot >= kv_cap) return;

    const size_t src_off = (size_t) r * KV_DIM_CARD + (size_t) h * HD + i;
    const size_t dst_off = (size_t) slot * KV_DIM_CARD + (size_t) h * HD + i;

    v_cache[dst_off] = __float2half_rn(v_buf[src_off]);

    const float kv = k_buf[src_off];
    const float inv = rsqrtf(ds_block_sum128(kv * kv, sh) / (float) HD + eps);
    sk[i] = kv * inv * k_ctx_norm[i];
    __syncthreads();

    if (i < HD / 2) {
        const float angle = (float) pos * powf(DS_ROPE_THETA, -2.0f * (float) i / (float) HD);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float x0 = sk[i];
        const float x1 = sk[i + HD / 2];
        sk[i]          = x0 * cs - x1 * sn;
        sk[i + HD / 2] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    k_cache[dst_off] = __float2half_rn(sk[i]);
}

// Optional residual add (hidden += bo) + RMSNorm(hidden, w) -> optional F32 dst + optional Split-Q8 (xq, xd).
// Vectorized float4 loads/stores (N_EMB = 2304 = 576 float4s = 72 Q8 blocks) + packed 4B int8 stores.
// Grid: B blocks, Block: 256 threads (8 warps, 8 lanes per 32-elem Q8 block -> 32 blocks/pass).
__global__ void __launch_bounds__(256)
k_ds_res_rms_norm_q8(float* __restrict__ hidden, const float* __restrict__ bo,
                     const float* __restrict__ w, float* __restrict__ dst_opt,
                     int8_t* __restrict__ xq_opt, float* __restrict__ xd_opt, float eps) {
    static_assert((N_EMB % 128) == 0 && (N_EMB / 32) <= 96,
                  "k_ds_res_rms_norm_q8 assumes N_EMB <= 3072 divisible by 128");
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;               // 0..7 (4 contiguous floats per lane = 32 floats / 8 lanes)
    const int bl0 = warp * 4 + (lane >> 3); // 0..31
    const size_t row_off = (size_t) t * N_EMB;

    float4 v[3];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int bl = k * 32 + bl0;
        if (k < 2 || bl < (N_EMB / 32)) {
            const int idx4 = bl * 32 + sub * 4;
            float4 x = *reinterpret_cast<const float4*>(hidden + row_off + idx4);
            if (bo) {
                const float4 b4 = __ldg(reinterpret_cast<const float4*>(bo + row_off + idx4));
                x.x += b4.x;
                x.y += b4.y;
                x.z += b4.z;
                x.w += b4.w;
                *reinterpret_cast<float4*>(hidden + row_off + idx4) = x;
            }
            v[k] = x;
            ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
        }
    }
    const float inv = rsqrtf(ds_block_sum256(ss, sh) / (float) N_EMB + eps);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int bl = k * 32 + bl0;
        if (k < 2 || bl < (N_EMB / 32)) {
            const int idx4 = bl * 32 + sub * 4;
            const float4 w4 = __ldg(reinterpret_cast<const float4*>(w + idx4));
            float4 y;
            y.x = v[k].x * inv * w4.x;
            y.y = v[k].y * inv * w4.y;
            y.z = v[k].z * inv * w4.z;
            y.w = v[k].w * inv * w4.w;
            if (dst_opt) {
                *reinterpret_cast<float4*>(dst_opt + row_off + idx4) = y;
            }
            if (xq_opt) {
                float a = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
                const float d = a / 127.0f;
                const float inv_d = (a > 0.0f) ? (127.0f / a) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(y.x * inv_d)));
                const int q1 = max(-127, min(127, __float2int_rn(y.y * inv_d)));
                const int q2 = max(-127, min(127, __float2int_rn(y.z * inv_d)));
                const int q3 = max(-127, min(127, __float2int_rn(y.w * inv_d)));
                const uint32_t packed = (uint32_t) (q0 & 0xFF)
                                      | ((uint32_t) (q1 & 0xFF) << 8)
                                      | ((uint32_t) (q2 & 0xFF) << 16)
                                      | ((uint32_t) (q3 & 0xFF) << 24);
                *reinterpret_cast<uint32_t*>(xq_opt + row_off + idx4) = packed;
                if (sub == 0) xd_opt[(size_t) t * (N_EMB / 32) + bl] = d;
            }
        }
    }
}

// Quantize T rows of n_in floats (n_in % 32 == 0) to Split-Q8 (xq, xd).
// Grid: dim3((n_in/32 + 7) / 8, T), Block: 256.
__global__ void __launch_bounds__(256)
k_ds_f32_to_q8(const float* __restrict__ src, int8_t* __restrict__ xq,
               float* __restrict__ xd, int n_in) {
    const int nb = n_in >> 5;
    const int bl = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bl >= nb) return;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int idx = bl * 32 + lane;
    const float y = __ldg(src + (size_t) t * n_in + idx);
    const float amax = warp_max(fabsf(y));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * inv_d)));
    xq[(size_t) t * n_in + idx] = (int8_t) q;
    if (lane == 0) xd[(size_t) t * nb + bl] = d;
}

// Fused SwiGLU (silu(gate) * up) -> Split-Q8 (xq, xd).
// Grid: dim3((ff_card/32 + 7) / 8, B), Block: 256.
__global__ void __launch_bounds__(256)
k_ds_swiglu_q8(const float* __restrict__ gate, const float* __restrict__ up,
               int8_t* __restrict__ xq, float* __restrict__ xd, int ff_card) {
    const int nb = ff_card >> 5;
    const int bl = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bl >= nb) return;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int idx = bl * 32 + lane;
    const size_t off = (size_t) t * ff_card + idx;
    const float g = __ldg(gate + off);
    const float u = __ldg(up + off);
    const float y = (g / (1.0f + expf(-g))) * u;
    const float amax = warp_max(fabsf(y));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * inv_d)));
    xq[off] = (int8_t) q;
    if (lane == 0) xd[(size_t) t * nb + bl] = d;
}

// Per-head Q and K RMSNorm + NeoX RoPE (theta=1e6, HD=128) in-place on q_buf / k_buf.
// Reads pos0 dynamically from pos0_dev (when non-null) for CUDA-Graph compatibility.
// Grid: dim3(NQ_CARD + NKV_CARD, B), Block: 128.
__global__ void __launch_bounds__(128)
k_ds_qk_norm_rope(float* __restrict__ q_buf, float* __restrict__ k_buf,
                  const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                  int pos0_imm, const int* __restrict__ pos0_dev, float eps) {
    __shared__ float sh[4];
    __shared__ float sx[HD];
    const int hb = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const int pos0 = pos0_dev ? pos0_dev[0] : pos0_imm;
    const int pos = pos0 + t;

    const bool is_q = (hb < NQ_CARD);
    float* row = is_q ? (q_buf + (size_t) t * Q_DIM_CARD + (size_t) hb * HD)
                      : (k_buf + (size_t) t * KV_DIM_CARD + (size_t) (hb - NQ_CARD) * HD);
    const float* nw = is_q ? q_norm : k_norm;

    const float v = row[i];
    const float inv = rsqrtf(ds_block_sum128(v * v, sh) / (float) HD + eps);
    sx[i] = v * inv * nw[i];
    __syncthreads();

    if (i < HD / 2) {
        const float angle = (float) pos * powf(DS_ROPE_THETA, -2.0f * (float) i / (float) HD);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float x0 = sx[i];
        const float x1 = sx[i + HD / 2];
        sx[i]          = x0 * cs - x1 * sn;
        sx[i + HD / 2] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    row[i] = sx[i];
}

// Non-causal GQA attention for DSpark block [0..B-1] attending to injected KV cache [ctx_lo..pos0-1] + block K/V [0..B-1].
// Block-uniform SWA anchored at pos0: ctx_lo = is_swa ? max(0, pos0 - (DS_SWA - 1)) : 0.
// Reads pos0 dynamically from pos0_dev (when non-null) for CUDA-Graph compatibility.
// Grid: dim3(NKV_CARD, B), Block: 256 (8 warps, 4 dims/lane, Q_PER_KV = 3).
__global__ void __launch_bounds__(256)
k_ds_attn(const float* __restrict__ q_buf,
          const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
          const float* __restrict__ k_buf, const float* __restrict__ v_buf,
          float* __restrict__ att_out, int pos0_imm, const int* __restrict__ pos0_dev,
          int B, int kv_cap, bool is_swa) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = pos0_dev ? pos0_dev[0] : pos0_imm;
    const int ctx_lo = is_swa ? max(0, pos0 - (DS_SWA - 1)) : 0;
    const int n_ctx = max(0, pos0 - ctx_lo);
    const int total = n_ctx + B;

    union SmemLayout {
        float sq[Q_PER_KV][4][32];
        struct {
            float wm[8];
            float wl[8];
            float wa[8][HD];
        } red;
    };
    static_assert(sizeof(SmemLayout) <= 48 * 1024, "k_ds_attn SMEM exceeds 48 KB");
    __shared__ SmemLayout smem;

    const float* qrow = q_buf + (size_t) t * Q_DIM_CARD + (size_t) (kvh * Q_PER_KV) * HD;
    if (tid < HD) {
#pragma unroll
        for (int hh = 0; hh < Q_PER_KV; ++hh) {
            smem.sq[hh][tid & 3][tid >> 2] = qrow[(size_t) hh * HD + tid] * DS_KQ_SCALE;
        }
    }
    __syncthreads();

    float m[Q_PER_KV];
    float l[Q_PER_KV];
    float acc[Q_PER_KV][4];
#pragma unroll
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[hh][j] = 0.0f;
    }

    for (int idx = warp; idx < total; idx += 8) {
        float kf[4], vf[4];
        if (idx < n_ctx) {
            const int k_pos = ctx_lo + idx;
            const int slot = is_swa ? (k_pos % kv_cap) : k_pos;
            const size_t off = (size_t) slot * KV_DIM_CARD + (size_t) kvh * HD + lane * 4;
            const uint2 kr = *reinterpret_cast<const uint2*>(k_cache + off);
            const uint2 vr = *reinterpret_cast<const uint2*>(v_cache + off);
            const __half* kh = reinterpret_cast<const __half*>(&kr);
            const __half* vh = reinterpret_cast<const __half*>(&vr);
            kf[0] = __half2float(kh[0]); kf[1] = __half2float(kh[1]);
            kf[2] = __half2float(kh[2]); kf[3] = __half2float(kh[3]);
            vf[0] = __half2float(vh[0]); vf[1] = __half2float(vh[1]);
            vf[2] = __half2float(vh[2]); vf[3] = __half2float(vh[3]);
        } else {
            const int bt = idx - n_ctx;
            const size_t off = (size_t) bt * KV_DIM_CARD + (size_t) kvh * HD + lane * 4;
            const float4 k4 = *reinterpret_cast<const float4*>(k_buf + off);
            const float4 v4 = *reinterpret_cast<const float4*>(v_buf + off);
            kf[0] = k4.x; kf[1] = k4.y; kf[2] = k4.z; kf[3] = k4.w;
            vf[0] = v4.x; vf[1] = v4.y; vf[2] = v4.z; vf[3] = v4.w;
        }

#pragma unroll
        for (int hh = 0; hh < Q_PER_KV; ++hh) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot = fmaf(smem.sq[hh][j][lane], kf[j], dot);
            }
            dot = warp_sum(dot);
            const float mn = fmaxf(m[hh], dot);
            const float c = (l[hh] > 0.0f) ? expf(m[hh] - mn) : 0.0f;
            const float e = expf(dot - mn);
            l[hh] = l[hh] * c + e;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[hh][j] = fmaf(acc[hh][j], c, e * vf[j]);
            }
            m[hh] = mn;
        }
    }

    float* orow = att_out + (size_t) t * Q_DIM_CARD + (size_t) (kvh * Q_PER_KV) * HD;
    for (int hh = 0; hh < Q_PER_KV; ++hh) {
        __syncthreads();
        if (lane == 0) {
            smem.red.wm[warp] = m[hh];
            smem.red.wl[warp] = l[hh];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            smem.red.wa[warp][lane * 4 + j] = acc[hh][j];
        }
        __syncthreads();
        if (tid < HD) {
            float gm = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.red.wl[w] > 0.0f) gm = fmaxf(gm, smem.red.wm[w]);
            }
            float gl = 0.0f;
            float ga = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float lw = smem.red.wl[w];
                if (lw > 0.0f) {
                    const float sc = expf(smem.red.wm[w] - gm);
                    gl += lw * sc;
                    ga = fmaf(smem.red.wa[w][tid], sc, ga);
                }
            }
            orow[(size_t) hh * HD + tid] = (gl > 0.0f) ? (ga / gl) : 0.0f;
        }
    }
}

// Pure-Pascal sm_61 __dp4a Split-Q8S T=1 GEMV (R_WARP=2 rows/warp, 2 warps/CTA = 4 rows/CTA).
// 16-byte int4 __ldg loads (512 B/warp step) + 4x __dp4a per fmaf + 2x activation reuse & SM wave balance
// (192 CTAs for joint_proj [768, 5120] and 128 CTAs for wk_ctx/wv_ctx [512, 2304] across 30 SMs).
// Grid: (n_out + 2 * R_WARP - 1) / (2 * R_WARP), Block: 64.
template <int R_WARP>
__global__ void __launch_bounds__(64, 24)
k_ds_gemm_q8s_t1(Q8S W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                 float* __restrict__ out, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 2 + warp) * R_WARP;
    if (row0 >= n_out) return;

    const int nb = n_in >> 5;
    const int8_t* wq_r[R_WARP];
    const uint16_t* wd_r[R_WARP];
    float acc[R_WARP];
#pragma unroll
    for (int r = 0; r < R_WARP; ++r) {
        const int row = min(row0 + r, n_out - 1);
        wq_r[r] = W.q + (size_t) row * n_in;
        wd_r[r] = W.d + (size_t) row * nb;
        acc[r] = 0.0f;
    }

#pragma unroll 2
    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
        const float da = __ldg(xd + b);
        int4 wv[R_WARP];
        float dw[R_WARP];
#pragma unroll
        for (int r = 0; r < R_WARP; ++r) {
            wv[r] = __ldg(reinterpret_cast<const int4*>(wq_r[r] + c));
            dw[r] = __half2float(__ushort_as_half(__ldg(wd_r[r] + b)));
        }
#pragma unroll
        for (int r = 0; r < R_WARP; ++r) {
            int dp = __dp4a(wv[r].x, av.x, 0);
            dp = __dp4a(wv[r].y, av.y, dp);
            dp = __dp4a(wv[r].z, av.z, dp);
            dp = __dp4a(wv[r].w, av.w, dp);
            acc[r] = fmaf(dw[r] * da, (float) dp, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R_WARP; ++r) {
        const int row = row0 + r;
        if (row >= n_out) break;
        const float s = warp_sum(acc[r]);
        if (lane == 0) out[row] = s;
    }
}

// Pure-Pascal sm_61 __dp4a Split-Q8S Batched GEMM (1 warp per output row, T <= TMAX rows).
// 16-byte int4 __ldg loads (32 lanes = 512 B/step; tail lane < (n_in%512)/16 handled cleanly for
// N_EMB=2304, Q_DIM_CARD, DS_FF_CARD, DS_JOINT_IN) + 4x __dp4a per fmaf + compile-time unrolled T!
// Grid: (n_out + 7) / 8, Block: 256 (8 warps = 8 rows).
template <int TMAX, bool EXACT_T = false>
__global__ void __launch_bounds__(256)
k_ds_gemm_q8s(Q8S W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
              float* __restrict__ out, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= n_out) return;
    if constexpr (!EXACT_T) {
        if (T <= 0) return;
    }

    const int nb = n_in >> 5;
    const int8_t* wq_row = W.q + (size_t) r * n_in;
    const uint16_t* wd_row = W.d + (size_t) r * nb;

    float acc[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) acc[t] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wq_row + c));
        const float dw = __half2float(__ushort_as_half(__ldg(wd_row + b)));
#pragma unroll
        for (int t = 0; t < TMAX; ++t) {
            if constexpr (!EXACT_T) {
                if (t >= T) break;
            }
            const int4 av = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
            const float da = __ldg(xd + (size_t) t * nb + b);
            int dp = __dp4a(wv.x, av.x, 0);
            dp = __dp4a(wv.y, av.y, dp);
            dp = __dp4a(wv.z, av.z, dp);
            dp = __dp4a(wv.w, av.w, dp);
            acc[t] = fmaf(dw * da, (float) dp, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if constexpr (!EXACT_T) {
            if (t >= T) break;
        }
        const float s = warp_sum(acc[t]);
        if (lane == 0) out[(size_t) t * n_out + r] = s;
    }
}

// Pure-Pascal sm_61 __dp4a Q6_K Batched GEMM (for Q6_K target lm_head, n_in divisible by 256).
// 16 lanes per 256-element superblock -> 32 lanes = 2 superblocks/step.
// Uses Split-Q8 (xq, xd) directly via __dp4a(q_u8, x4, 0) - 32 * __dp4a(0x01010101, x4, 0).
template <int TMAX>
__global__ void __launch_bounds__(256)
k_ds_gemm_q6k(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq,
              const float* __restrict__ xd, float* __restrict__ out,
              int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= n_out) return;

    const int nb256 = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t row_bytes = (size_t) nb256 * 210;
    const uint8_t* wrow = W + (size_t) r * row_bytes;

    const int sb_off = lane >> 4;          // 0 or 1
    const int half_id = (lane >> 3) & 1;   // 0 (n0=0) or 1 (n0=128)
    const int l_base = (lane & 7) * 4;     // 0, 4, 8, 12, 16, 20, 24, 28
    const int is = l_base >> 4;            // 0 or 1

    float acc[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb256; b0 += 2) {
        const int sb = b0 + sb_off;
        if (sb < nb256) {
            const uint8_t* blk = wrow + (size_t) sb * 210;
            const uint8_t* ql_h = blk + half_id * 64;
            const uint8_t* qh_h = blk + 128 + half_id * 32;
            const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_id * 8);
            const uint16_t d16 = *reinterpret_cast<const uint16_t*>(blk + 208);
            const float dw = __half2float(__ushort_as_half(d16));

            const uint32_t ql0 = ds_load_u32_2b(ql_h + l_base);
            const uint32_t ql1 = ds_load_u32_2b(ql_h + l_base + 32);
            const uint32_t qh0 = ds_load_u32_2b(qh_h + l_base);

            const int w1 = (int) ((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4));
            const int w2 = (int) ((ql1 & 0x0F0F0F0Fu) | ((qh0 & 0x0C0C0C0Cu) << 2));
            const int w3 = (int) (((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
            const int w4 = (int) (((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh0 >> 2) & 0x30303030u));

            const float s1 = dw * (float) sc_h[is + 0];
            const float s2 = dw * (float) sc_h[is + 2];
            const float s3 = dw * (float) sc_h[is + 4];
            const float s4 = dw * (float) sc_h[is + 6];

            const int x_base = sb * 256 + half_id * 128 + l_base;
            const int qb0 = sb * 8 + half_id * 4;

            for (int t = 0; t < T; ++t) {
                const int8_t* xt = xq + (size_t) t * n_in + x_base;
                const float* xdt = xd + (size_t) t * nb32 + qb0;

                const int x1 = *reinterpret_cast<const int*>(xt + 0);
                const int x2 = *reinterpret_cast<const int*>(xt + 32);
                const int x3 = *reinterpret_cast<const int*>(xt + 64);
                const int x4 = *reinterpret_cast<const int*>(xt + 96);

                const int dp1 = __dp4a(w1, x1, 0) - (__dp4a(0x01010101, x1, 0) << 5);
                const int dp2 = __dp4a(w2, x2, 0) - (__dp4a(0x01010101, x2, 0) << 5);
                const int dp3 = __dp4a(w3, x3, 0) - (__dp4a(0x01010101, x3, 0) << 5);
                const int dp4 = __dp4a(w4, x4, 0) - (__dp4a(0x01010101, x4, 0) << 5);

                float sum = fmaf((float) dp1, s1 * xdt[0], 0.0f);
                sum = fmaf((float) dp2, s2 * xdt[1], sum);
                sum = fmaf((float) dp3, s3 * xdt[2], sum);
                sum = fmaf((float) dp4, s4 * xdt[3], sum);
                acc[t] += sum;
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) out[(size_t) t * n_out + r] = s;
    }
}

// F32 fallback GEMM (in case target lm_head is F32).
__global__ void __launch_bounds__(256)
k_ds_gemm_f32(const float* __restrict__ W, const float* __restrict__ X,
              float* __restrict__ out, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= n_out) return;
    const float* wrow = W + (size_t) r * n_in;
    for (int t = 0; t < T; ++t) {
        const float* xrow = X + (size_t) t * n_in;
        float acc = 0.0f;
        for (int i = lane; i < n_in; i += 32) {
            acc = fmaf(wrow[i], xrow[i], acc);
        }
        const float s = warp_sum(acc);
        if (lane == 0) out[(size_t) t * n_out + r] = s;
    }
}

// GRU Markov head step:
//   gate   = sigmoid(joint_out[0..255] + joint_bias[0..255])
//   cand   = tanh(joint_out[256..511] + joint_bias[256..511])
//   state  = cand + gate * (state - cand)
//   markov = tanh(joint_out[512..767] + joint_bias[512..767]) -> quantize to Split-Q8 (xq, xd)
// Grid: 1 block, Block: 256 (8 warps = 8 blocks of 32 = 256).
__global__ void __launch_bounds__(256)
k_ds_gru_step_q8(const float* __restrict__ joint_out, const float* __restrict__ joint_bias,
                 float* __restrict__ rnn_state, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int tid = threadIdx.x;
    const int bl = tid >> 5;
    const int lane = tid & 31;

    const float g_in = joint_out[tid] + joint_bias[tid];
    const float c_in = joint_out[DS_RANK + tid] + joint_bias[DS_RANK + tid];
    const float m_in = joint_out[2 * DS_RANK + tid] + joint_bias[2 * DS_RANK + tid];

    const float gate = 1.0f / (1.0f + expf(-g_in));
    const float cand = tanhf(c_in);
    const float st_old = rnn_state[tid];
    rnn_state[tid] = cand + gate * (st_old - cand);

    const float mk = tanhf(m_in);
    const float amax = warp_max(fabsf(mk));
    const float d = amax / 127.0f;
    const int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(mk / d))) : 0;
    xq[tid] = (int8_t) q;
    if (lane == 0) xd[bl] = d;
}

// Fused markov_w2[n_vocab, 256] @ markov + markov_w2_b + base_logits -> softcap (30.0f) in-place on logits.
// When ctl_opt != nullptr, selects row ctl_opt->step_i of logits (CUDA-Graph safe!).
// 8 lanes per row (1 block of 32 per lane -> 2 int4 loads = 8 __dp4a), 4 rows per warp, 32 rows per block.
// Grid: (n_vocab + 31) / 32, Block: 256.
__global__ void __launch_bounds__(256)
k_ds_markov_w2_softcap(Q8S W, const float* __restrict__ bias_opt,
                       const int8_t* __restrict__ xq, const float* __restrict__ xd,
                       float* __restrict__ logits, int n_vocab, float softcap,
                       const DSControl* __restrict__ ctl_opt) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * 8 + warp) * 4 + (lane >> 3);
    if (r >= n_vocab) return;

    const int b = lane & 7;  // 0..7 (DS_RANK / 32 = 8)
    const int4* wp = reinterpret_cast<const int4*>(W.q + (size_t) r * DS_RANK + b * 32);
    const int4* xp = reinterpret_cast<const int4*>(xq + b * 32);
    const int4 w0 = wp[0], w1 = wp[1];
    const int4 x0 = xp[0], x1 = xp[1];

    int dp = __dp4a(w0.x, x0.x, 0);
    dp = __dp4a(w0.y, x0.y, dp);
    dp = __dp4a(w0.z, x0.z, dp);
    dp = __dp4a(w0.w, x0.w, dp);
    dp = __dp4a(w1.x, x1.x, dp);
    dp = __dp4a(w1.y, x1.y, dp);
    dp = __dp4a(w1.z, x1.z, dp);
    dp = __dp4a(w1.w, x1.w, dp);

    const float wd = __half2float(__ushort_as_half(W.d[(size_t) r * 8 + b]));
    float val = (float) dp * wd * xd[b];

    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);

    if (b == 0) {
        float* col_ptr = ctl_opt ? (logits + (size_t) ctl_opt->step_i * (size_t) n_vocab) : logits;
        float col = col_ptr[r] + val + (bias_opt ? bias_opt[r] : 0.0f);
        if (softcap > 0.0f) {
            col = softcap * tanhf(col / softcap);
        }
        col_ptr[r] = col;
    }
}

// Sparse GPU penalty pass on DSpark per-card logits slice before argmax / top-64.
__global__ void __launch_bounds__(256) k_ds_apply_pen(
    float* __restrict__ logits, int n_vocab, int vocab0,
    const int* __restrict__ pen_tok, const int* __restrict__ pen_cnt, int n_pen,
    float repeat, float freq, float present) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_pen) return;
    const int loc = pen_tok[i] - vocab0;
    const int cnt = pen_cnt[i];
    if (loc < 0 || loc >= n_vocab || cnt <= 0) return;
    float l = logits[loc];
    l = (l <= 0.0f) ? (l * repeat) : (l / repeat);
    logits[loc] = l - (float) cnt * freq - present;
}

void launch_gemm_q8s(const DW& w, const int8_t* xq, const float* xd,
                     float* out, int T, cudaStream_t st) {
    auto launch_tile = [&](const int8_t* xqt, const float* xdt, float* outt, int cur) {
        if (cur == 1) {
            const int grid1 = (w.n_out + 3) / 4;
            k_ds_gemm_q8s_t1<2><<<grid1, 64, 0, st>>>(w.q8s, xqt, xdt, outt, w.n_out, w.n_in);
        } else if (cur == 8) {
            const int grid = (w.n_out + 7) / 8;
            k_ds_gemm_q8s<8, true><<<grid, 256, 0, st>>>(w.q8s, xqt, xdt, outt, w.n_out, w.n_in, 8);
        } else if (cur == 7) {
            const int grid = (w.n_out + 7) / 8;
            k_ds_gemm_q8s<7, true><<<grid, 256, 0, st>>>(w.q8s, xqt, xdt, outt, w.n_out, w.n_in, 7);
        } else {
            const int grid = (w.n_out + 7) / 8;
            k_ds_gemm_q8s<8, false><<<grid, 256, 0, st>>>(w.q8s, xqt, xdt, outt, w.n_out, w.n_in, cur);
        }
    };

    if (T <= 8) {
        launch_tile(xq, xd, out, T);
    } else {
        for (int off = 0; off < T; off += 8) {
            const int cur = std::min(8, T - off);
            launch_tile(xq + (size_t) off * w.n_in,
                        xd + (size_t) off * (w.n_in / 32),
                        out + (size_t) off * w.n_out, cur);
        }
    }
}

void launch_target_lm_head(const DW& lm_head, int n_vocab_unpad_card,
                           const float* norm_f32, const int8_t* xq, const float* xd,
                           float* out, int T, cudaStream_t st) {
    const int grid = (n_vocab_unpad_card + 7) / 8;
    if (lm_head.type == T_Q8_0 && lm_head.split_packed) {
        k_ds_gemm_q8s<8><<<grid, 256, 0, st>>>(
            lm_head.q8s, xq, xd, out, n_vocab_unpad_card, lm_head.n_in, T);
    } else if (lm_head.type == T_Q6_K) {
        k_ds_gemm_q6k<8><<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint8_t*>(lm_head.p), xq, xd, out,
            n_vocab_unpad_card, lm_head.n_in, T);
    } else if (lm_head.type == T_F32) {
        k_ds_gemm_f32<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float*>(lm_head.p), norm_f32, out,
            n_vocab_unpad_card, lm_head.n_in, T);
    } else {
        throw std::runtime_error("dspark: unsupported target lm_head type " + std::to_string(lm_head.type));
    }
}

}  // namespace

// ============================================================================
// DSpark Implementation
// ============================================================================

DSpark::DSpark(const InklingModel& target, const std::string& gguf_path, const DSparkOpts& opts)
    : g_(gguf_path), opts_(opts) {
    const std::string arch = g_.s("general.architecture");
    if (arch != "dflash") {
        throw std::runtime_error("dspark: expected general.architecture='dflash', got '" + arch + "'");
    }
    if (g_.i("dflash.block_count") != DS_NL ||
        g_.i("dflash.embedding_length") != N_EMB ||
        g_.i("dflash.feed_forward_length") != DS_FF ||
        g_.i("dflash.attention.head_count") != N_HEAD ||
        g_.i("dflash.attention.head_count_kv") != N_HEAD_KV ||
        g_.i("dflash.attention.key_length") != HD) {
        throw std::runtime_error("dspark: GGUF geometry does not match Inkling-2-Mini DSpark");
    }

    if (g_.has("dflash.block_size")) {
        block_size_ = (int) g_.i("dflash.block_size");
    }
    if (block_size_ < 2 || block_size_ > DS_BLK_MAX) {
        throw std::runtime_error("dspark: unsupported block_size " + std::to_string(block_size_));
    }
    if (g_.has("dflash.attention.layer_norm_rms_epsilon")) {
        eps_ = (float) g_.num("dflash.attention.layer_norm_rms_epsilon");
    }
    if (g_.has("dflash.final_logit_softcapping")) {
        softcap_ = (float) g_.num("dflash.final_logit_softcapping");
    } else {
        softcap_ = target.hp().final_logit_softcap;
    }

    const auto tl = g_.ia("dflash.target_layers");
    if ((int) tl.size() != DS_NTAP) {
        throw std::runtime_error("dspark: expected 4 target_layers, got " + std::to_string(tl.size()));
    }
    target_layers_.clear();
    for (int64_t v : tl) target_layers_.push_back((int) v);

    std::vector<bool> swa_pat = {true, false, true};
    if (g_.has("dflash.attention.sliding_window_pattern")) {
        swa_pat = g_.ba("dflash.attention.sliding_window_pattern");
        if ((int) swa_pat.size() != DS_NL) {
            throw std::runtime_error("dspark: sliding_window_pattern length mismatch");
        }
    }

    markov_w1_t_ = &g_.t("markov_w1.weight");
    if (markov_w1_t_->ne[0] != DS_RANK || markov_w1_t_->ne[1] != N_VOCAB_UNPAD) {
        throw std::runtime_error("dspark: unexpected markov_w1.weight shape");
    }

    cards_.resize(NCARD);
    std::vector<std::exception_ptr> errs(NCARD, nullptr);
    std::vector<std::thread> ths;
    for (int c = 0; c < NCARD; ++c) {
        ths.emplace_back([&, c]() {
            try {
                auto& dc = cards_[c];
                const auto& tc = target.card(c);
                dc.dev = tc.dev;
                ck(cudaSetDevice(dc.dev), "cudaSetDevice");

                // Match target.lm_head unpadded vocab slice [vocab0, min(vocab1, 200058))
                dc.vocab0 = std::min(tc.vocab0, N_VOCAB_UNPAD);
                dc.vocab1 = std::min(tc.vocab1, N_VOCAB_UNPAD);
                dc.n_vocab = dc.vocab1 - dc.vocab0;
                if (dc.n_vocab <= 0) {
                    throw std::runtime_error("dspark: empty vocab slice on card " + std::to_string(c));
                }

                if (const Tensor* tn = g_.find("token_embd_norm.weight")) {
                    dc.tok_norm = upload_f32_slice(dc, *tn);
                }
                dc.out_norm        = upload_f32_slice(dc, g_.t("output_norm.weight"));
                dc.mask_embd       = upload_f32_slice(dc, g_.t("mask_embd.weight"));
                dc.markov_ctx_mix  = upload_f32_slice(dc, g_.t("markov_ctx_mix.weight"));
                dc.markov_ctx_norm = upload_f32_slice(dc, g_.t("markov_ctx_norm.weight"));

                dc.joint_proj = upload_q8s_slice(dc, g_.t("joint_proj.weight"), 0, 3 * DS_RANK, 0, DS_JOINT_IN);
                dc.joint_bias = upload_f32_slice(dc, g_.t("joint_proj.bias"));

                dc.markov_w2 = upload_q8s_slice(dc, g_.t("markov_w2.weight"), dc.vocab0, dc.vocab1, 0, DS_RANK);
                if (const Tensor* wb = g_.find("markov_w2.bias")) {
                    dc.markov_w2_b = upload_f32_slice(dc, *wb, (size_t) dc.vocab0, (size_t) dc.n_vocab);
                }

                const int qh0 = c * NQ_CARD;
                const int kvh0 = c * NKV_CARD;
                const int ff0 = c * DS_FF_CARD;

                dc.layers.resize(DS_NL);
                for (int l = 0; l < DS_NL; ++l) {
                    auto& L = dc.layers[l];
                    L.is_swa     = swa_pat[l];
                    L.ctx_mix    = upload_f32_slice(dc, g_.t(ds_layer_name(l, "ctx_mix.weight")));
                    L.ctx_norm   = upload_f32_slice(dc, g_.t(ds_layer_name(l, "ctx_norm.weight")));
                    L.attn_norm  = upload_f32_slice(dc, g_.t(ds_layer_name(l, "attn_norm.weight")));
                    L.ffn_norm   = upload_f32_slice(dc, g_.t(ds_layer_name(l, "ffn_norm.weight")));
                    L.q_norm     = upload_f32_slice(dc, g_.t(ds_layer_name(l, "attn_q_norm.weight")));
                    L.k_norm     = upload_f32_slice(dc, g_.t(ds_layer_name(l, "attn_k_norm.weight")));
                    L.k_ctx_norm = upload_f32_slice(dc, g_.t(ds_layer_name(l, "attn_k_ctx_norm.weight")));

                    L.wq     = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_q.weight")),
                                                qh0 * HD, (qh0 + NQ_CARD) * HD, 0, N_EMB);
                    L.wk     = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_k.weight")),
                                                kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wv     = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_v.weight")),
                                                kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wk_ctx = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_k_ctx.weight")),
                                                kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wv_ctx = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_v_ctx.weight")),
                                                kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wo     = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "attn_output.weight")),
                                                0, N_EMB, qh0 * HD, (qh0 + NQ_CARD) * HD);
                    L.wgate  = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "ffn_gate.weight")),
                                                ff0, ff0 + DS_FF_CARD, 0, N_EMB);
                    L.wup    = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "ffn_up.weight")),
                                                ff0, ff0 + DS_FF_CARD, 0, N_EMB);
                    L.wdown  = upload_q8s_slice(dc, g_.t(ds_layer_name(l, "ffn_down.weight")),
                                                0, N_EMB, ff0, ff0 + DS_FF_CARD);
                }
            } catch (...) {
                errs[c] = std::current_exception();
            }
        });
    }
    for (auto& th : ths) th.join();
    for (auto& e : errs) {
        if (e) std::rethrow_exception(e);
    }

    // Auto-VRAM decision for markov_w1.weight (51.9 MiB raw Q8_0 per card)
    const bool w1_is_q8 = (markov_w1_t_->type == T_Q8_0 &&
                           markov_w1_t_->row_bytes() == (size_t) (DS_RANK / 32) * 34);
    long min_free_after_res = std::numeric_limits<long>::max();
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards_[c].dev), "w1 vram check setdev");
        size_t free_b = 0, tot_b = 0;
        ck(cudaMemGetInfo(&free_b, &tot_b), "w1 cudaMemGetInfo");
        const long res_mib = (c == 1 && NCARD > 1)
            ? (long) std::max(opts_.gpu_reserve_mib, opts_.gpu1_reserve_mib)
            : (long) opts_.gpu_reserve_mib;
        const long free_after_res = (long) (free_b >> 20) - res_mib;
        min_free_after_res = std::min(min_free_after_res, free_after_res);
    }

    bool want_w1_vram = false;
    if (w1_is_q8) {
        if (opts_.w1_vram_mode == 1) {
            want_w1_vram = true;
        } else if (opts_.w1_vram_mode < 0) {
            want_w1_vram = (min_free_after_res >= (long) opts_.w1_min_free_mib);
        }
    }

    if (want_w1_vram) {
        for (int c = 0; c < NCARD; ++c) {
            auto& dc = cards_[c];
            ck(cudaSetDevice(dc.dev), "upload markov_w1 setdev");
            uint8_t* p = reinterpret_cast<uint8_t*>(card_alloc(dc, markov_w1_t_->nbytes));
            ck(cudaMemcpy(p, markov_w1_t_->data, markov_w1_t_->nbytes, cudaMemcpyHostToDevice),
               "upload markov_w1_dev");
            dc.markov_w1_dev = p;
        }
        w1_in_vram_ = true;
    }

    std::fprintf(stderr,
                 "dspark: loaded %s (3 layers, TP=%d, block=%d, taps=[%d,%d,%d,%d], "
                 "markov_w1=%s [free_after_res=%ld MiB], graphs=%s, stop={p_min=%.3f,p_cum=%.3f,min=%d})\n",
                 gguf_path.c_str(), NCARD, block_size_,
                 target_layers_[0], target_layers_[1], target_layers_[2], target_layers_[3],
                 w1_in_vram_ ? "VRAM (51.9 MiB Q8_0)" : "host RAM",
                 min_free_after_res,
                 opts_.cuda_graphs ? "on" : "off",
                 opts_.stop.p_min, opts_.stop.p_cum_min, opts_.stop.min_drafts);
}

DSpark::~DSpark() {
    for (auto& dc : cards_) {
        cudaSetDevice(dc.dev);
        for (void* p : dc.dev_allocs) {
            cudaFree(p);
        }
        dc.dev_allocs.clear();
    }
}

void DSpark::init_state(std::vector<DSparkState>& states, int max_ctx) const {
    free_state(states);
    states.resize(NCARD);

    const size_t xq_elems = std::max<size_t>({
        (size_t) DS_INJ_TILE * N_EMB,
        (size_t) DS_BLK_MAX * DS_FF_CARD,
        (size_t) DS_BLK_MAX * Q_DIM_CARD,
        (size_t) DS_JOINT_IN
    });

    for (int c = 0; c < NCARD; ++c) {
        const auto& dc = cards_[c];
        auto& st = states[c];
        st.max_ctx = max_ctx;
        ck(cudaSetDevice(dc.dev), "init_state cudaSetDevice");

        for (int l = 0; l < DS_NL; ++l) {
            st.kv_cap[l] = dc.layers[l].is_swa ? (DS_SWA + 16) : max_ctx;
            const size_t kv_bytes = (size_t) st.kv_cap[l] * KV_DIM_CARD * sizeof(__half);
            st.k_cache[l] = reinterpret_cast<__half*>(state_alloc(st, kv_bytes));
            st.v_cache[l] = reinterpret_cast<__half*>(state_alloc(st, kv_bytes));
            ck(cudaMemset(st.k_cache[l], 0, kv_bytes), "memset k_cache");
            ck(cudaMemset(st.v_cache[l], 0, kv_bytes), "memset v_cache");
        }

        st.f_rnn_ring = reinterpret_cast<float*>(state_alloc(st, 64ull * N_EMB * sizeof(float)));
        ck(cudaMemset(st.f_rnn_ring, 0, 64ull * N_EMB * sizeof(float)), "memset f_rnn_ring");

        for (int k = 0; k < DS_NTAP; ++k) {
            st.taps[k] = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_TAP_MAX * N_EMB * sizeof(float)));
        }
        st.hidden   = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * N_EMB * sizeof(float)));
        st.norm_buf = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * N_EMB * sizeof(float)));
        st.q_buf    = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * Q_DIM_CARD * sizeof(float)));
        st.k_buf    = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_INJ_TILE * KV_DIM_CARD * sizeof(float)));
        st.v_buf    = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_INJ_TILE * KV_DIM_CARD * sizeof(float)));
        st.att_out  = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * Q_DIM_CARD * sizeof(float)));
        st.bo_buf   = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * N_EMB * sizeof(float)));
        st.gate_buf = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * DS_FF_CARD * sizeof(float)));
        st.up_buf   = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * DS_FF_CARD * sizeof(float)));
        st.xq       = reinterpret_cast<int8_t*>(state_alloc(st, xq_elems));
        st.xd       = reinterpret_cast<float*>(state_alloc(st, (xq_elems / 32) * sizeof(float)));

        st.base_logits     = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * dc.n_vocab * sizeof(float)));
        if (opts_.fasthead_k > 0) {
            st.fh_cent_scores = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_BLK_MAX * DS_FH_MAX_CLUST * sizeof(float)));
            st.fh_cand_idx    = reinterpret_cast<int32_t*>(state_alloc(st, (size_t) DS_BLK_MAX * dc.n_vocab * sizeof(int32_t)));
            st.fh_cand_cnt    = reinterpret_cast<uint32_t*>(state_alloc(st, (size_t) DS_BLK_MAX * sizeof(uint32_t)));
            ck(cudaMemset(st.fh_cand_cnt, 0, (size_t) DS_BLK_MAX * sizeof(uint32_t)), "memset fh_cand_cnt");
        }
        st.rnn_state       = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_RANK * sizeof(float)));
        st.joint_out       = reinterpret_cast<float*>(state_alloc(st, (size_t) (3 * DS_RANK) * sizeof(float)));
        if (!w1_in_vram_) {
            st.w1_row_dev  = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_RANK * sizeof(float)));
            st.w1_row_host = reinterpret_cast<float*>(state_host_alloc(st, (size_t) DS_RANK * sizeof(float)));
        }
        st.ds_ctl_dev      = reinterpret_cast<DSControl*>(state_alloc(st, sizeof(DSControl)));
        st.argmax_part_val = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_ARGMAX_BLOCKS * sizeof(float)));
        st.argmax_part_idx = reinterpret_cast<int*>(state_alloc(st, (size_t) DS_ARGMAX_BLOCKS * sizeof(int)));
        st.argmax_part_sum = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_ARGMAX_BLOCKS * sizeof(float)));
        st.argmax_out_dev  = reinterpret_cast<DSArgmaxOut*>(state_alloc(st, sizeof(DSArgmaxOut)));
        st.topk_vals       = reinterpret_cast<float*>(state_alloc(st, (size_t) DS_TOP64_N * sizeof(float)));
        st.topk_ids        = reinterpret_cast<int*>(state_alloc(st, (size_t) DS_TOP64_N * sizeof(int)));
        st.pen_tok         = reinterpret_cast<int*>(state_alloc(st, (size_t) INK_PEN_MAX_UNIQUE * sizeof(int)));
        st.pen_cnt         = reinterpret_cast<int*>(state_alloc(st, (size_t) INK_PEN_MAX_UNIQUE * sizeof(int)));
        st.ring_tag        = reinterpret_cast<unsigned*>(state_alloc(st, sizeof(unsigned)));
        ck(cudaMemset(st.ring_tag, 0, sizeof(unsigned)), "memset ring_tag");

        // Pinned host staging for overlapped multi-GPU H2D/D2H
        st.ds_ctl_host     = reinterpret_cast<DSControl*>(state_host_alloc(st, sizeof(DSControl)));
        st.anchor_emb_host = reinterpret_cast<float*>(state_host_alloc(st, (size_t) N_EMB * sizeof(float)));
        st.argmax_out_host = reinterpret_cast<DSArgmaxOut*>(state_host_alloc(st, sizeof(DSArgmaxOut)));
        st.topk_vals_host  = reinterpret_cast<float*>(state_host_alloc(st, (size_t) DS_TOP64_N * sizeof(float)));
        st.topk_ids_host   = reinterpret_cast<int*>(state_host_alloc(st, (size_t) DS_TOP64_N * sizeof(int)));

        if (c == 0) {
            ck(cudaEventCreate(&st.ev_body0), "create ev_body0");
            ck(cudaEventCreate(&st.ev_body1), "create ev_body1");
            ck(cudaEventCreate(&st.ev_markov1), "create ev_markov1");
        }
    }
}

void DSpark::free_state(std::vector<DSparkState>& states) const {
    for (size_t c = 0; c < states.size(); ++c) {
        auto& st = states[c];
        if (c < cards_.size()) cudaSetDevice(cards_[c].dev);
        for (int b = 0; b <= DS_BLK_MAX; ++b) {
            if (st.body_graphs[b]) {
                cudaGraphExecDestroy(st.body_graphs[b]);
                st.body_graphs[b] = nullptr;
            }
        }
        if (st.markov_graph_greedy) {
            cudaGraphExecDestroy(st.markov_graph_greedy);
            st.markov_graph_greedy = nullptr;
        }
        if (st.markov_graph_topk) {
            cudaGraphExecDestroy(st.markov_graph_topk);
            st.markov_graph_topk = nullptr;
        }
        if (st.ev_body0)   { cudaEventDestroy(st.ev_body0);   st.ev_body0 = nullptr; }
        if (st.ev_body1)   { cudaEventDestroy(st.ev_body1);   st.ev_body1 = nullptr; }
        if (st.ev_markov1) { cudaEventDestroy(st.ev_markov1); st.ev_markov1 = nullptr; }
        for (void* p : st.dev_allocs) {
            cudaFree(p);
        }
        st.dev_allocs.clear();
        for (void* p : st.host_allocs) {
            cudaFreeHost(p);
        }
        st.host_allocs.clear();
    }
    states.clear();
}

void DSpark::reset_state(std::vector<DSparkState>& states, const std::vector<cudaStream_t>& streams) const {
    if ((int) states.size() != NCARD) return;
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards_[c].dev), "reset_state cudaSetDevice");
        // Zero f_rnn_ring; do NOT reset ring_tag so ring tags stay strictly monotonic across resets (Mistake #29).
        ck(cudaMemsetAsync(states[c].f_rnn_ring, 0, 64ull * N_EMB * sizeof(float), streams[c]),
           "reset f_rnn_ring");
    }
}

void DSpark::lookup_w1_host(int token_id, float* out_256) const {
    if (token_id < 0 || token_id >= N_VOCAB_UNPAD) token_id = 0;
    const uint8_t* row = markov_w1_t_->data + (size_t) token_id * markov_w1_t_->row_bytes();
    if (markov_w1_t_->type == T_Q8_0) {
        dequant_q8_0_host(row, out_256, DS_RANK);
    } else if (markov_w1_t_->type == T_F32) {
        std::memcpy(out_256, row, DS_RANK * sizeof(float));
    } else {
        throw std::runtime_error("dspark: unsupported markov_w1 type");
    }
}

void DSpark::capture_body_graph(const InklingModel& target, std::vector<DSparkState>& states,
                                const std::vector<cudaStream_t>& streams, int B, bool use_ring_f32) const {
    const int n_pred = B - 1;
    for (int c = 0; c < NCARD; ++c) {
        const auto& dc = cards_[c];
        const auto& tc = target.card(c);
        auto& st = states[c];
        cudaStream_t s = streams[c];
        ck(cudaSetDevice(dc.dev), "cap body setdev");
        ck(cudaStreamSynchronize(s), "cap body pre-sync");

        if (st.body_graphs[B]) {
            cudaGraphExecDestroy(st.body_graphs[B]);
            st.body_graphs[B] = nullptr;
        }

        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "cap body begin");
#if INK_NCARD > 1
        k_ds_inc_tag<<<1, 32, 0, s>>>(st.ring_tag);
#endif
        ck(cudaMemcpyAsync(st.hidden + N_EMB, dc.mask_embd,
                           (size_t) n_pred * N_EMB * sizeof(float), cudaMemcpyDeviceToDevice, s),
           "cap body mask_embd");

        for (int l = 0; l < DS_NL; ++l) {
            const auto& L = dc.layers[l];
            // Mistake #29: preserve (l > 0) ? st.bo_buf : nullptr so Layer 0 & Layer 1 FFN residuals add cleanly!
            k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
                st.hidden, (l > 0) ? st.bo_buf : nullptr, L.attn_norm, nullptr, st.xq, st.xd, eps_);

            launch_gemm_q8s(L.wq, st.xq, st.xd, st.q_buf, B, s);
            launch_gemm_q8s(L.wk, st.xq, st.xd, st.k_buf, B, s);
            launch_gemm_q8s(L.wv, st.xq, st.xd, st.v_buf, B, s);

            k_ds_qk_norm_rope<<<dim3(NQ_CARD + NKV_CARD, B), HD, 0, s>>>(
                st.q_buf, st.k_buf, L.q_norm, L.k_norm, 0, &st.ds_ctl_dev->pos0, eps_);

            k_ds_attn<<<dim3(NKV_CARD, B), 256, 0, s>>>(
                st.q_buf, st.k_cache[l], st.v_cache[l], st.k_buf, st.v_buf,
                st.att_out, 0, &st.ds_ctl_dev->pos0, B, st.kv_cap[l], L.is_swa);

            k_ds_f32_to_q8<<<dim3((Q_DIM_CARD / 32 + 7) / 8, B), 256, 0, s>>>(
                st.att_out, st.xq, st.xd, Q_DIM_CARD);

            launch_gemm_q8s(L.wo, st.xq, st.xd, st.bo_buf, B, s);
            ring_allreduce(tc.ring, st.bo_buf, B, st.ring_tag,
                           DS_RING_CALL_BASE + 2 * l, use_ring_f32, s);

            k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
                st.hidden, st.bo_buf, L.ffn_norm, nullptr, st.xq, st.xd, eps_);

            launch_gemm_q8s(L.wgate, st.xq, st.xd, st.gate_buf, B, s);
            launch_gemm_q8s(L.wup, st.xq, st.xd, st.up_buf, B, s);

            k_ds_swiglu_q8<<<dim3((DS_FF_CARD / 32 + 7) / 8, B), 256, 0, s>>>(
                st.gate_buf, st.up_buf, st.xq, st.xd, DS_FF_CARD);

            launch_gemm_q8s(L.wdown, st.xq, st.xd, st.bo_buf, B, s);
            ring_allreduce(tc.ring, st.bo_buf, B, st.ring_tag,
                           DS_RING_CALL_BASE + 2 * l + 1, use_ring_f32, s);
        }

        // Layer 2 FFN residual add + output_norm -> norm_buf[0..B-1] + Split-Q8
        k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
            st.hidden, st.bo_buf, dc.out_norm, st.norm_buf, st.xq, st.xd, eps_);

        // Project rows 1..B-1 into base_logits + 1 * dc.n_vocab (6+2 exact, 6+2 clustered FASTHEAD, or legacy Q8S/Q6_K)
        if (tc.lm_head_6p2.hi != nullptr) {
            if (opts_.fasthead_k > 0) {
                if (!tc.out_cent_f16 || !tc.out_cluster_off ||
                    tc.out_n_clusters <= 0 || tc.out_n_clusters > DS_FH_MAX_CLUST) {
                    throw std::runtime_error(
                        "dspark: --fasthead / INK_DS_FASTHEAD requires INK_VHEAD_6P2=1 and VHead clusters");
                }
                vhead_ds_fast_base_6p2(
                    tc.lm_head_6p2, tc.out_cent_f16, tc.out_cluster_off, tc.out_n_clusters,
                    std::min(opts_.fasthead_k, tc.out_n_clusters),
                    st.xq + N_EMB, st.xd + (N_EMB / 32), n_pred, dc.n_vocab,
                    st.fh_cent_scores, st.base_logits + (size_t) dc.n_vocab,
                    st.fh_cand_idx + (size_t) dc.n_vocab, st.fh_cand_cnt + 1, s);
            } else {
                vhead_all_logits_6p2(
                    tc.lm_head_6p2, st.xq + N_EMB, st.xd + (N_EMB / 32),
                    st.base_logits + (size_t) dc.n_vocab, n_pred, dc.n_vocab, s);
            }
        } else {
            if (opts_.fasthead_k > 0) {
                throw std::runtime_error(
                    "dspark: --fasthead / INK_DS_FASTHEAD requires INK_VHEAD_6P2=1 and VHead clusters");
            }
            launch_target_lm_head(
                tc.lm_head, dc.n_vocab,
                st.norm_buf + N_EMB,
                st.xq + N_EMB,
                st.xd + (N_EMB / 32),
                st.base_logits + (size_t) dc.n_vocab,
                n_pred, s);
        }

        // Zero RNN state before Markov chain
        k_ds_zero_f32<<<1, DS_RANK, 0, s>>>(st.rnn_state, DS_RANK);

        cudaGraph_t gr = nullptr;
        ck(cudaStreamEndCapture(s, &gr), "cap body end");
        ck(cudaGraphInstantiate(&st.body_graphs[B], gr, nullptr, nullptr, 0), "cap body instantiate");
        cudaGraphDestroy(gr);
        st.body_graph_ring_f32 = use_ring_f32;
    }
}

void DSpark::capture_markov_graph(std::vector<DSparkState>& states,
                                  const std::vector<cudaStream_t>& streams, bool greedy) const {
    if (!w1_in_vram_) return;
    for (int c = 0; c < NCARD; ++c) {
        const auto& dc = cards_[c];
        auto& st = states[c];
        cudaStream_t s = streams[c];
        ck(cudaSetDevice(dc.dev), "cap markov setdev");
        ck(cudaStreamSynchronize(s), "cap markov pre-sync");

        cudaGraphExec_t& dst = greedy ? st.markov_graph_greedy : st.markov_graph_topk;
        if (dst) {
            cudaGraphExecDestroy(dst);
            dst = nullptr;
        }

        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "cap markov begin");

        ds_detail::k_ds_w1_pack_joint_q8<<<DS_JOINT_IN / 256, 256, 0, s>>>(
            st.rnn_state, dc.markov_w1_dev, st.norm_buf, st.f_rnn_ring,
            st.ds_ctl_dev, st.xq, st.xd);

        launch_gemm_q8s(dc.joint_proj, st.xq, st.xd, st.joint_out, 1, s);

        k_ds_gru_step_q8<<<1, 256, 0, s>>>(
            st.joint_out, dc.joint_bias, st.rnn_state, st.xq, st.xd);

        if (opts_.fasthead_k > 0) {
            ds_detail::k_ds_markov_w2_cand_softcap<<<DS_FH_W2_BLOCKS, 256, 0, s>>>(
                dc.markov_w2.q8s, dc.markov_w2_b, st.xq, st.xd,
                st.base_logits, st.fh_cand_idx, st.fh_cand_cnt,
                dc.n_vocab, softcap_, st.ds_ctl_dev);

            if (greedy) {
                ds_detail::k_ds_cand_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, s>>>(
                    st.base_logits, st.fh_cand_idx, st.fh_cand_cnt,
                    dc.n_vocab, st.ds_ctl_dev,
                    st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum);
                ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, s>>>(
                    st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum,
                    dc.n_vocab, dc.vocab0, st.argmax_out_dev);
                ck(cudaMemcpyAsync(st.argmax_out_host, st.argmax_out_dev, sizeof(DSArgmaxOut),
                                   cudaMemcpyDeviceToHost, s), "cap markov fh argmax d2h");
            } else {
                ds_detail::k_ds_cand_radix_top64<<<1, 512, 0, s>>>(
                    st.base_logits, st.fh_cand_idx, st.fh_cand_cnt,
                    dc.n_vocab, dc.vocab0, st.ds_ctl_dev,
                    st.topk_vals, st.topk_ids);
                ck(cudaMemcpyAsync(st.topk_vals_host, st.topk_vals, (size_t) DS_TOP64_N * sizeof(float),
                                   cudaMemcpyDeviceToHost, s), "cap markov fh top64 vals d2h");
                ck(cudaMemcpyAsync(st.topk_ids_host, st.topk_ids, (size_t) DS_TOP64_N * sizeof(int),
                                   cudaMemcpyDeviceToHost, s), "cap markov fh top64 ids d2h");
            }
        } else {
            k_ds_markov_w2_softcap<<<(dc.n_vocab + 31) / 32, 256, 0, s>>>(
                dc.markov_w2.q8s, dc.markov_w2_b, st.xq, st.xd,
                st.base_logits, dc.n_vocab, softcap_, st.ds_ctl_dev);

            if (greedy) {
                ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, s>>>(
                    st.base_logits, dc.n_vocab, st.ds_ctl_dev,
                    st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum);
                ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, s>>>(
                    st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum,
                    dc.n_vocab, dc.vocab0, st.argmax_out_dev);
                ck(cudaMemcpyAsync(st.argmax_out_host, st.argmax_out_dev, sizeof(DSArgmaxOut),
                                   cudaMemcpyDeviceToHost, s), "cap markov argmax d2h");
            } else {
                ds_detail::k_ds_radix_top64<<<1, 512, 0, s>>>(
                    st.base_logits, dc.n_vocab, dc.vocab0, st.ds_ctl_dev,
                    st.topk_vals, st.topk_ids);
                ck(cudaMemcpyAsync(st.topk_vals_host, st.topk_vals, (size_t) DS_TOP64_N * sizeof(float),
                                   cudaMemcpyDeviceToHost, s), "cap markov top64 vals d2h");
                ck(cudaMemcpyAsync(st.topk_ids_host, st.topk_ids, (size_t) DS_TOP64_N * sizeof(int),
                                   cudaMemcpyDeviceToHost, s), "cap markov top64 ids d2h");
            }
        }

        cudaGraph_t gr = nullptr;
        ck(cudaStreamEndCapture(s, &gr), "cap markov end");
        ck(cudaGraphInstantiate(&dst, gr, nullptr, nullptr, 0), "cap markov instantiate");
        cudaGraphDestroy(gr);
    }
}

void DSpark::warm_graphs(const InklingModel& target, std::vector<DSparkState>& states,
                         const std::vector<cudaStream_t>& streams, int block_size) const {
    if (!opts_.cuda_graphs || (int) states.size() != NCARD) return;
    const int B = (block_size >= 2 && block_size <= block_size_) ? block_size : block_size_;
    const bool use_ring_f32 = env_flag("INK_RING_F32", false);
    if (states[0].body_graphs[B] == nullptr || states[0].body_graph_ring_f32 != use_ring_f32) {
        capture_body_graph(target, states, streams, B, use_ring_f32);
    }
    if (w1_in_vram_) {
        if (states[0].markov_graph_greedy == nullptr) {
            capture_markov_graph(states, streams, true);
        }
        if (states[0].markov_graph_topk == nullptr) {
            capture_markov_graph(states, streams, false);
        }
    }
}

void DSpark::inject(const InklingModel& target, std::vector<DSparkState>& states,
                    const std::vector<cudaStream_t>& streams, int pos0, int n_rows) const {
    (void) target;
    if (n_rows <= 0) return;
    if (n_rows > DS_TAP_MAX) {
        throw std::runtime_error("dspark::inject: n_rows=" + std::to_string(n_rows) +
                                 " exceeds DS_TAP_MAX=" + std::to_string(DS_TAP_MAX));
    }

    for (int c = 0; c < NCARD; ++c) {
        const auto& dc = cards_[c];
        auto& st = states[c];
        cudaStream_t s = streams[c];
        ck(cudaSetDevice(dc.dev), "inject cudaSetDevice");

        for (int off = 0; off < n_rows; off += DS_INJ_TILE) {
            const int step = std::min(DS_INJ_TILE, n_rows - off);

            // 1. Update f_rnn_ring[(pos0 + off + r) & 63]
            k_ds_ctx_mix_frnn<<<step, 256, 0, s>>>(
                st.taps[0], st.taps[1], st.taps[2], st.taps[3],
                dc.markov_ctx_mix, dc.markov_ctx_norm, st.f_rnn_ring, off, pos0, eps_);

            // 2. Per-layer context mix -> wk_ctx / wv_ctx -> K RMSNorm + NeoX RoPE -> FP16 KV cache
            for (int l = 0; l < DS_NL; ++l) {
                const auto& L = dc.layers[l];
                k_ds_ctx_mix_norm_q8<<<step, 256, 0, s>>>(
                    st.taps[0], st.taps[1], st.taps[2], st.taps[3],
                    L.ctx_mix, L.ctx_norm, st.xq, st.xd, off, eps_);

                launch_gemm_q8s(L.wk_ctx, st.xq, st.xd, st.k_buf, step, s);
                launch_gemm_q8s(L.wv_ctx, st.xq, st.xd, st.v_buf, step, s);

                k_ds_inject_kv<<<dim3(NKV_CARD, step), HD, 0, s>>>(
                    st.k_buf, st.v_buf, L.k_ctx_norm,
                    st.k_cache[l], st.v_cache[l], pos0 + off, st.kv_cap[l], L.is_swa, eps_);
            }
        }
    }
}

void DSpark::draft(const InklingModel& target, std::vector<DSparkState>& states,
                   const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
                   int block_size, std::vector<int>& out_drafts,
                   float temp, uint64_t* rng_state,
                   const DSparkStopCfg* stop_opt,
                   DSparkTrace* trace_opt) const {
    SamplingParams sp;
    sp.temp = temp;
    sp.top_p = 1.0f;
    sp.top_k = DS_TOP64_N;
    std::vector<Dist> unused_q;
    draft_dist(target, states, streams, pos0, anchor_tok, block_size, sp, nullptr,
               out_drafts, unused_q, rng_state, stop_opt, trace_opt);
}

void DSpark::draft_dist(const InklingModel& target, std::vector<DSparkState>& states,
                        const std::vector<cudaStream_t>& streams, int pos0, int anchor_tok,
                        int block_size, const SamplingParams& sp, const PenaltyRow* pen_opt,
                        std::vector<int>& out_drafts, std::vector<Dist>& out_q_dists,
                        uint64_t* rng_state,
                        const DSparkStopCfg* stop_opt,
                        DSparkTrace* trace_opt) const {
    out_drafts.clear();
    out_q_dists.clear();
    const int B = std::min(block_size, std::min(block_size_, DS_BLK_MAX));
    if (B < 2) return;

    const DSparkStopCfg& stop = stop_opt ? *stop_opt : opts_.stop;
    const bool early_stop = (stop.p_min > 0.0f || stop.p_cum_min > 0.0f);
    const bool greedy_mode = (sp.temp <= 0.0f);
    const bool use_ring_f32 = env_flag("INK_RING_F32", false);
    const int n_pen = (pen_opt != nullptr)
        ? std::min((int) pen_opt->tokens.size(), INK_PEN_MAX_UNIQUE)
        : 0;
    const bool use_body_graph = opts_.cuda_graphs;
    const bool use_markov_graph = opts_.cuda_graphs && w1_in_vram_ && (n_pen == 0);
    const bool do_trace = (trace_opt != nullptr && states[0].ev_body0 != nullptr);

    // Ensure required CUDA graphs are captured before launching any stream work
    if (use_body_graph &&
        (states[0].body_graphs[B] == nullptr || states[0].body_graph_ring_f32 != use_ring_f32)) {
        capture_body_graph(target, states, streams, B, use_ring_f32);
    }
    if (use_markov_graph) {
        if (greedy_mode && states[0].markov_graph_greedy == nullptr) {
            capture_markov_graph(states, streams, true);
        } else if (!greedy_mode && states[0].markov_graph_topk == nullptr) {
            capture_markov_graph(states, streams, false);
        }
    }

    // 1. Build anchor embedding directly into pinned anchor_emb_host[0] using raw target token_embd + DSpark tok_norm.
    {
        float* anchor_emb = states[0].anchor_emb_host;
        const Tensor& te = target.gguf().t("token_embd.weight");
        int tid = anchor_tok;
        if (tid < 0 || tid >= N_VOCAB_PAD) tid = 0;
        const uint8_t* row = te.data + (size_t) tid * te.row_bytes();
        if (te.type == T_Q8_0) {
            dequant_q8_0_host(row, anchor_emb, N_EMB);
        } else if (te.type == T_Q6_K) {
            dequant_q6_k_host(row, anchor_emb, N_EMB);
        } else if (te.type == T_F32) {
            std::memcpy(anchor_emb, row, N_EMB * sizeof(float));
        } else {
            throw std::runtime_error("dspark::draft: unsupported target token_embd type");
        }
        if (const Tensor* tn = g_.find("token_embd_norm.weight")) {
            const float* nw = reinterpret_cast<const float*>(tn->data);
            double ss = 0.0;
            for (int i = 0; i < N_EMB; ++i) ss += (double) anchor_emb[i] * (double) anchor_emb[i];
            const float inv = 1.0f / std::sqrt((float) (ss / (double) N_EMB) + eps_);
            for (int i = 0; i < N_EMB; ++i) anchor_emb[i] = anchor_emb[i] * inv * nw[i];
        }
        for (int c = 1; c < NCARD; ++c) {
            std::memcpy(states[c].anchor_emb_host, anchor_emb, N_EMB * sizeof(float));
        }
    }

    const int f_rnn_slot = (pos0 > 0) ? ((pos0 - 1) & 63) : 0;
    const int n_pred = B - 1;

    if (do_trace) {
        ck(cudaSetDevice(cards_[0].dev), "trace body0 setdev");
        ck(cudaEventRecord(states[0].ev_body0, streams[0]), "trace ev_body0");
    }

    // Upload pinned 9 KB anchor_emb + 20 B ds_ctl (plus optional penalties) to all cards.
    for (int c = 0; c < NCARD; ++c) {
        const auto& dc = cards_[c];
        auto& st = states[c];
        cudaStream_t s = streams[c];
        ck(cudaSetDevice(dc.dev), "draft setup cudaSetDevice");

        st.ds_ctl_host->pos0       = pos0;
        st.ds_ctl_host->step_i     = 1;
        st.ds_ctl_host->prev_tok   = anchor_tok;
        st.ds_ctl_host->f_rnn_slot = f_rnn_slot;
        st.ds_ctl_host->reserved   = 0;

        ck(cudaMemcpyAsync(st.hidden, st.anchor_emb_host, N_EMB * sizeof(float),
                           cudaMemcpyHostToDevice, s), "draft upload anchor");
        ck(cudaMemcpyAsync(st.ds_ctl_dev, st.ds_ctl_host, sizeof(DSControl),
                           cudaMemcpyHostToDevice, s), "draft upload ds_ctl");
        if (n_pen > 0) {
            ck(cudaMemcpyAsync(st.pen_tok, pen_opt->tokens.data(), (size_t) n_pen * sizeof(int),
                               cudaMemcpyHostToDevice, s), "draft upload pen_tok");
            ck(cudaMemcpyAsync(st.pen_cnt, pen_opt->counts.data(), (size_t) n_pen * sizeof(int),
                               cudaMemcpyHostToDevice, s), "draft upload pen_cnt");
        }
    }

    // 2+3. Run 3-layer DSpark transformer + out_norm + target lm_head + rnn_state zero.
    if (use_body_graph) {
        // Launch all cards back-to-back in 1 cudaGraphLaunch/card for minimal ring skew
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cards_[c].dev), "draft body graph setdev");
            ck(cudaGraphLaunch(states[c].body_graphs[B], streams[c]), "draft body graph launch");
        }
    } else {
        // Eager fallback (interleaved across cards so ring_allreduce sees zero launch skew)
        for (int c = 0; c < NCARD; ++c) {
            const auto& dc = cards_[c];
            auto& st = states[c];
            cudaStream_t s = streams[c];
            ck(cudaSetDevice(dc.dev), "draft eager setup setdev");
#if INK_NCARD > 1
            k_ds_inc_tag<<<1, 32, 0, s>>>(st.ring_tag);
#endif
            ck(cudaMemcpyAsync(st.hidden + N_EMB, dc.mask_embd,
                               (size_t) n_pred * N_EMB * sizeof(float), cudaMemcpyDeviceToDevice, s),
               "draft copy mask_embd");
        }

        for (int l = 0; l < DS_NL; ++l) {
            for (int c = 0; c < NCARD; ++c) {
                const auto& dc = cards_[c];
                const auto& L = dc.layers[l];
                auto& st = states[c];
                cudaStream_t s = streams[c];
                ck(cudaSetDevice(dc.dev), "draft attn cudaSetDevice");

                // Mistake #29: preserve (l > 0) ? st.bo_buf : nullptr!
                k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
                    st.hidden, (l > 0) ? st.bo_buf : nullptr, L.attn_norm, nullptr, st.xq, st.xd, eps_);

                launch_gemm_q8s(L.wq, st.xq, st.xd, st.q_buf, B, s);
                launch_gemm_q8s(L.wk, st.xq, st.xd, st.k_buf, B, s);
                launch_gemm_q8s(L.wv, st.xq, st.xd, st.v_buf, B, s);

                k_ds_qk_norm_rope<<<dim3(NQ_CARD + NKV_CARD, B), HD, 0, s>>>(
                    st.q_buf, st.k_buf, L.q_norm, L.k_norm, pos0, nullptr, eps_);

                k_ds_attn<<<dim3(NKV_CARD, B), 256, 0, s>>>(
                    st.q_buf, st.k_cache[l], st.v_cache[l], st.k_buf, st.v_buf,
                    st.att_out, pos0, nullptr, B, st.kv_cap[l], L.is_swa);

                k_ds_f32_to_q8<<<dim3((Q_DIM_CARD / 32 + 7) / 8, B), 256, 0, s>>>(
                    st.att_out, st.xq, st.xd, Q_DIM_CARD);

                launch_gemm_q8s(L.wo, st.xq, st.xd, st.bo_buf, B, s);
                ring_allreduce(target.card(c).ring, st.bo_buf, B, st.ring_tag,
                               DS_RING_CALL_BASE + 2 * l, use_ring_f32, s);
            }

            for (int c = 0; c < NCARD; ++c) {
                const auto& dc = cards_[c];
                const auto& L = dc.layers[l];
                auto& st = states[c];
                cudaStream_t s = streams[c];
                ck(cudaSetDevice(dc.dev), "draft ffn cudaSetDevice");

                k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
                    st.hidden, st.bo_buf, L.ffn_norm, nullptr, st.xq, st.xd, eps_);

                launch_gemm_q8s(L.wgate, st.xq, st.xd, st.gate_buf, B, s);
                launch_gemm_q8s(L.wup, st.xq, st.xd, st.up_buf, B, s);

                k_ds_swiglu_q8<<<dim3((DS_FF_CARD / 32 + 7) / 8, B), 256, 0, s>>>(
                    st.gate_buf, st.up_buf, st.xq, st.xd, DS_FF_CARD);

                launch_gemm_q8s(L.wdown, st.xq, st.xd, st.bo_buf, B, s);
                ring_allreduce(target.card(c).ring, st.bo_buf, B, st.ring_tag,
                               DS_RING_CALL_BASE + 2 * l + 1, use_ring_f32, s);
            }
        }

        for (int c = 0; c < NCARD; ++c) {
            const auto& dc = cards_[c];
            const auto& tc = target.card(c);
            auto& st = states[c];
            cudaStream_t s = streams[c];
            ck(cudaSetDevice(dc.dev), "draft lm_head cudaSetDevice");

            k_ds_res_rms_norm_q8<<<B, 256, 0, s>>>(
                st.hidden, st.bo_buf, dc.out_norm, st.norm_buf, st.xq, st.xd, eps_);

            if (tc.lm_head_6p2.hi != nullptr) {
                if (opts_.fasthead_k > 0) {
                    if (!tc.out_cent_f16 || !tc.out_cluster_off ||
                        tc.out_n_clusters <= 0 || tc.out_n_clusters > DS_FH_MAX_CLUST) {
                        throw std::runtime_error(
                            "dspark: --fasthead / INK_DS_FASTHEAD requires INK_VHEAD_6P2=1 and VHead clusters");
                    }
                    vhead_ds_fast_base_6p2(
                        tc.lm_head_6p2, tc.out_cent_f16, tc.out_cluster_off, tc.out_n_clusters,
                        std::min(opts_.fasthead_k, tc.out_n_clusters),
                        st.xq + N_EMB, st.xd + (N_EMB / 32), n_pred, dc.n_vocab,
                        st.fh_cent_scores, st.base_logits + (size_t) dc.n_vocab,
                        st.fh_cand_idx + (size_t) dc.n_vocab, st.fh_cand_cnt + 1, s);
                } else {
                    vhead_all_logits_6p2(
                        tc.lm_head_6p2, st.xq + N_EMB, st.xd + (N_EMB / 32),
                        st.base_logits + (size_t) dc.n_vocab, n_pred, dc.n_vocab, s);
                }
            } else {
                if (opts_.fasthead_k > 0) {
                    throw std::runtime_error(
                        "dspark: --fasthead / INK_DS_FASTHEAD requires INK_VHEAD_6P2=1 and VHead clusters");
                }
                launch_target_lm_head(
                    tc.lm_head, dc.n_vocab,
                    st.norm_buf + N_EMB,
                    st.xq + N_EMB,
                    st.xd + (N_EMB / 32),
                    st.base_logits + (size_t) dc.n_vocab,
                    n_pred, s);
            }

            k_ds_zero_f32<<<1, DS_RANK, 0, s>>>(st.rnn_state, DS_RANK);
        }
    }

    if (do_trace) {
        ck(cudaSetDevice(cards_[0].dev), "trace body1 setdev");
        ck(cudaEventRecord(states[0].ev_body1, streams[0]), "trace ev_body1");
    }

    // 4. RNN Markov Chain for i = 1 .. B - 1 (m = 0 .. B - 2) with optional adaptive early-stop.
    int prev = anchor_tok;
    uint64_t local_rng = rng_state ? *rng_state : 0x9e3779b97f4a7c15ULL;
    double p_cum = 1.0;
    int markov_steps_run = 0;
    out_drafts.reserve((size_t) n_pred);
    out_q_dists.reserve((size_t) n_pred);

    for (int i = 1; i < B; ++i) {
        const int m = i - 1;
        ++markov_steps_run;

        if (use_markov_graph) {
            // 1 cudaGraphLaunch per card (includes w1_pack_joint -> joint_proj -> gru -> markov_w2_softcap -> argmax/top64 -> pinned D2H)
            for (int c = 0; c < NCARD; ++c) {
                const auto& dc = cards_[c];
                auto& st = states[c];
                cudaStream_t s = streams[c];
                ck(cudaSetDevice(dc.dev), "draft markov graph setdev");
                if (i > 1) {
                    st.ds_ctl_host->step_i   = i;
                    st.ds_ctl_host->prev_tok = prev;
                    ck(cudaMemcpyAsync(st.ds_ctl_dev, st.ds_ctl_host, sizeof(DSControl),
                                       cudaMemcpyHostToDevice, s), "markov ctl h2d");
                }
                cudaGraphExec_t g_mk = greedy_mode ? st.markov_graph_greedy : st.markov_graph_topk;
                ck(cudaGraphLaunch(g_mk, s), "draft markov graph launch");
            }
        } else {
            // Eager fallback (used when markov_w1_dev == nullptr, n_pen > 0, or !cuda_graphs)
            if (!w1_in_vram_) {
                lookup_w1_host(prev, states[0].w1_row_host);
                for (int c = 1; c < NCARD; ++c) {
                    std::memcpy(states[c].w1_row_host, states[0].w1_row_host, DS_RANK * sizeof(float));
                }
            }

            for (int c = 0; c < NCARD; ++c) {
                const auto& dc = cards_[c];
                auto& st = states[c];
                cudaStream_t s = streams[c];
                ck(cudaSetDevice(dc.dev), "draft markov eager setdev");

                if (dc.markov_w1_dev != nullptr) {
                    if (i > 1) {
                        st.ds_ctl_host->step_i   = i;
                        st.ds_ctl_host->prev_tok = prev;
                        ck(cudaMemcpyAsync(st.ds_ctl_dev, st.ds_ctl_host, sizeof(DSControl),
                                           cudaMemcpyHostToDevice, s), "markov eager ctl h2d");
                    }
                    ds_detail::k_ds_w1_pack_joint_q8<<<DS_JOINT_IN / 256, 256, 0, s>>>(
                        st.rnn_state, dc.markov_w1_dev, st.norm_buf, st.f_rnn_ring,
                        st.ds_ctl_dev, st.xq, st.xd);
                } else {
                    ck(cudaMemcpyAsync(st.w1_row_dev, st.w1_row_host, DS_RANK * sizeof(float),
                                       cudaMemcpyHostToDevice, s), "upload w1_prev");
                    const float* hidden_i = st.norm_buf + (size_t) i * N_EMB;
                    const float* f_rnn = st.f_rnn_ring + (size_t) f_rnn_slot * N_EMB;
                    ds_detail::k_ds_pack_joint_q8<<<DS_JOINT_IN / 256, 256, 0, s>>>(
                        st.rnn_state, st.w1_row_dev, hidden_i, f_rnn, st.xq, st.xd);
                }

                launch_gemm_q8s(dc.joint_proj, st.xq, st.xd, st.joint_out, 1, s);

                k_ds_gru_step_q8<<<1, 256, 0, s>>>(
                    st.joint_out, dc.joint_bias, st.rnn_state, st.xq, st.xd);

                float* col_i = st.base_logits + (size_t) i * dc.n_vocab;
                if (opts_.fasthead_k > 0) {
                    const int32_t* cands_i = st.fh_cand_idx + (size_t) i * dc.n_vocab;
                    const uint32_t* cnt_i  = st.fh_cand_cnt + i;
                    ds_detail::k_ds_markov_w2_cand_softcap<<<DS_FH_W2_BLOCKS, 256, 0, s>>>(
                        dc.markov_w2.q8s, dc.markov_w2_b, st.xq, st.xd,
                        col_i, cands_i, cnt_i, dc.n_vocab, softcap_, nullptr);

                    if (n_pen > 0) {
                        ds_detail::k_ds_cand_apply_pen<<<128, 256, 0, s>>>(
                            col_i, cands_i, cnt_i, dc.n_vocab, dc.vocab0,
                            st.pen_tok, st.pen_cnt, n_pen,
                            pen_opt->repeat, pen_opt->freq, pen_opt->present);
                    }

                    if (greedy_mode) {
                        ds_detail::k_ds_cand_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, s>>>(
                            col_i, cands_i, cnt_i, dc.n_vocab, nullptr,
                            st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum);
                        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, s>>>(
                            st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum,
                            dc.n_vocab, dc.vocab0, st.argmax_out_dev);
                        ck(cudaMemcpyAsync(st.argmax_out_host, st.argmax_out_dev, sizeof(DSArgmaxOut),
                                           cudaMemcpyDeviceToHost, s), "fh argmax_prob d2h");
                    } else {
                        ds_detail::k_ds_cand_radix_top64<<<1, 512, 0, s>>>(
                            col_i, cands_i, cnt_i, dc.n_vocab, dc.vocab0, nullptr,
                            st.topk_vals, st.topk_ids);
                        ck(cudaMemcpyAsync(st.topk_vals_host, st.topk_vals, (size_t) DS_TOP64_N * sizeof(float),
                                           cudaMemcpyDeviceToHost, s), "fh top64 vals d2h");
                        ck(cudaMemcpyAsync(st.topk_ids_host, st.topk_ids, (size_t) DS_TOP64_N * sizeof(int),
                                           cudaMemcpyDeviceToHost, s), "fh top64 ids d2h");
                    }
                } else {
                    k_ds_markov_w2_softcap<<<(dc.n_vocab + 31) / 32, 256, 0, s>>>(
                        dc.markov_w2.q8s, dc.markov_w2_b, st.xq, st.xd, col_i, dc.n_vocab, softcap_, nullptr);

                    if (n_pen > 0) {
                        k_ds_apply_pen<<<(n_pen + 255) / 256, 256, 0, s>>>(
                            col_i, dc.n_vocab, dc.vocab0, st.pen_tok, st.pen_cnt, n_pen,
                            pen_opt->repeat, pen_opt->freq, pen_opt->present);
                    }

                    if (greedy_mode) {
                        ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, s>>>(
                            col_i, dc.n_vocab, nullptr,
                            st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum);
                        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, s>>>(
                            st.argmax_part_val, st.argmax_part_idx, st.argmax_part_sum,
                            dc.n_vocab, dc.vocab0, st.argmax_out_dev);
                        ck(cudaMemcpyAsync(st.argmax_out_host, st.argmax_out_dev, sizeof(DSArgmaxOut),
                                           cudaMemcpyDeviceToHost, s), "argmax_prob d2h");
                    } else {
                        ds_detail::k_ds_radix_top64<<<1, 512, 0, s>>>(
                            col_i, dc.n_vocab, dc.vocab0, nullptr, st.topk_vals, st.topk_ids);
                        ck(cudaMemcpyAsync(st.topk_vals_host, st.topk_vals, (size_t) DS_TOP64_N * sizeof(float),
                                           cudaMemcpyDeviceToHost, s), "top64 vals d2h");
                        ck(cudaMemcpyAsync(st.topk_ids_host, st.topk_ids, (size_t) DS_TOP64_N * sizeof(int),
                                           cudaMemcpyDeviceToHost, s), "top64 ids d2h");
                    }
                }
            }
        }

        // Overlapped multi-GPU sync: all cards already have their pinned D2H enqueued!
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cards_[c].dev), "draft markov sync setdev");
            ck(cudaStreamSynchronize(streams[c]), "draft markov sync");
        }

        int next_tok = 0;
        double p_step = 1.0;
        Dist q_i;
        if (greedy_mode) {
            float global_best_v = -std::numeric_limits<float>::infinity();
            int global_best_id = 0;
            for (int c = 0; c < NCARD; ++c) {
                const DSArgmaxOut r = *states[c].argmax_out_host;
                if (r.val > global_best_v || (r.val == global_best_v && r.idx < global_best_id)) {
                    global_best_v = r.val;
                    global_best_id = r.idx;
                }
            }
            double Z = 0.0;
            if (std::isfinite(global_best_v)) {
                for (int c = 0; c < NCARD; ++c) {
                    const DSArgmaxOut r = *states[c].argmax_out_host;
                    if (r.sum_exp > 0.0f && std::isfinite(r.val)) {
                        Z += (double) r.sum_exp * std::exp((double) r.val - (double) global_best_v);
                    }
                }
            }
            next_tok = global_best_id;
            p_step = (Z > 0.0 && std::isfinite(Z)) ? std::min(1.0, std::max(0.0, 1.0 / Z)) : 1.0;
        } else {
            std::vector<Cand> cands;
            cands.reserve((size_t) NCARD * DS_TOP64_N);
            for (int c = 0; c < NCARD; ++c) {
                const float* h_vals = states[c].topk_vals_host;
                const int* h_ids = states[c].topk_ids_host;
                for (int k = 0; k < DS_TOP64_N; ++k) {
                    if (std::isfinite(h_vals[k]) && h_ids[k] >= 0 && h_ids[k] < N_VOCAB_UNPAD) {
                        cands.push_back({h_vals[k], h_ids[k]});
                    }
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
            });
            if (cands.size() > (size_t) DS_TOP64_N) cands.resize((size_t) DS_TOP64_N);
            q_i = make_dist(cands, sp);
            next_tok = draw_dist(q_i, local_rng);
            p_step = q_i.prob(next_tok);
        }

        if (early_stop) {
            p_cum *= p_step;
            if (m >= stop.min_drafts &&
                ((stop.p_min > 0.0f && p_step < (double) stop.p_min) ||
                 (stop.p_cum_min > 0.0f && p_cum < (double) stop.p_cum_min))) {
                break;
            }
        }

        out_drafts.push_back(next_tok);
        out_q_dists.push_back(std::move(q_i));
        prev = next_tok;
    }

    if (do_trace) {
        ck(cudaSetDevice(cards_[0].dev), "trace markov1 setdev");
        ck(cudaEventRecord(states[0].ev_markov1, streams[0]), "trace ev_markov1");
        ck(cudaEventSynchronize(states[0].ev_markov1), "trace sync");
        float b_ms = 0.0f, m_ms = 0.0f;
        ck(cudaEventElapsedTime(&b_ms, states[0].ev_body0, states[0].ev_body1), "trace body_ms");
        ck(cudaEventElapsedTime(&m_ms, states[0].ev_body1, states[0].ev_markov1), "trace markov_ms");
        trace_opt->body_ms += (double) b_ms;
        trace_opt->markov_ms += (double) m_ms;
        trace_opt->rounds += 1;
        trace_opt->markov_steps += markov_steps_run;
    }

    if (rng_state) *rng_state = local_rng;
}

}  // namespace ink
