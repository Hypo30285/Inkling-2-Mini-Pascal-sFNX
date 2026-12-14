// peer_ring.cuh — Intra-CUDA-Graph AllReduce ring for Pascal sm_61 (GP104 & GP102).
// Supports:
//   - NCARD == 1: compiled out (zero overhead)
//   - Direct BAR1 P2P (primary on Quadro P4000/P5000/P6000, Tesla P40, and GeForce GTX via nvdriver)
//   - Automatic Pinned-Host UVA Ring fallback (when P2P is unavailable on stock proprietary GTX drivers)
//   - Both packed 3xFP16+16b-tag (k_ring3, exact 768 triples for N=2304!) and exact FP32 wire (k_ring_f32)
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "sm61_ops.cuh"

namespace ink {

#ifndef INK_NCARD
#error "INK_NCARD must be defined via Makefile (1, 2, 4, or 8)"
#endif

constexpr int NCARD = INK_NCARD;
constexpr int INK_N = 2304;
constexpr int INK_MAXT = 16;
constexpr float RING_MAX = 65000.0f;

// N = 2304 divides by 3 with ZERO remainder: 2304 / 3 = 768 triples!
constexpr int R3_NT = INK_N / 3;
static_assert(INK_N % 3 == 0, "INK_N must divide by 3 for zero-pad k_ring3");
constexpr int R3_CH = (NCARD > 1) ? (R3_NT / NCARD + 1) : 1;
constexpr int R3_STEPS = (NCARD > 1) ? (NCARD - 1) : 1;
constexpr int R3_BLOCKS = 32;  // scales cleanly on 14..30 SM GP104/GP102 cards

// FP32 exact wire: 1 float + 32-bit tag per 64-bit volatile word
constexpr int RF32_CH = (NCARD > 1) ? (INK_N / NCARD + 1) : 1;

enum class RingTransport : int {
    NONE = 0,
    BAR1_P2P = 1,
    HOST_UVA = 2,
};

struct RingBuf {
    int card = 0;
    RingTransport transport = RingTransport::NONE;
    // Packed 3xFP16 ring buffers (device BAR1 or pinned-host UVA pointers)
    unsigned long long *in = nullptr, *ag = nullptr;
    unsigned long long *next_in = nullptr, *next_ag = nullptr;
    // Exact FP32 wire buffers (when INK_RING_F32=1)
    unsigned long long *f32_in = nullptr, *f32_ag = nullptr;
    unsigned long long *f32_next_in = nullptr, *f32_next_ag = nullptr;
    unsigned* err = nullptr;  // bit 0: timeout, bit 1: FP16 overflow (> RING_MAX)
};

inline size_t r3_in_words()   { return (size_t) 2 * R3_STEPS * INK_MAXT * R3_CH; }
inline size_t r3_ag_words()   { return (size_t) 2 * INK_MAXT * R3_NT; }
inline size_t rf32_in_words() { return (size_t) 2 * R3_STEPS * INK_MAXT * RF32_CH; }
inline size_t rf32_ag_words() { return (size_t) 2 * INK_MAXT * INK_N; }

#ifdef __CUDACC__

__device__ __forceinline__ int r3_lo(int k) { return k * R3_NT / NCARD; }
__device__ __forceinline__ int rf32_lo(int k) { return k * INK_N / NCARD; }

__device__ __forceinline__ void r3_put(unsigned long long* p, float a, float b, float c,
                                       unsigned tag, unsigned* err, bool sys_fence) {
    if (!(fabsf(a) <= RING_MAX && fabsf(b) <= RING_MAX && fabsf(c) <= RING_MAX)) {
        atomicOr(err, 2u);
    }
    const unsigned long long w =
        (unsigned long long) __half_as_ushort(__float2half_rn(a)) |
        ((unsigned long long) __half_as_ushort(__float2half_rn(b)) << 16) |
        ((unsigned long long) __half_as_ushort(__float2half_rn(c)) << 32) |
        ((unsigned long long) (tag & 0xffffu) << 48);
    if (sys_fence) {
        sm61_store_sys_u64(p, w);
    } else {
        *(volatile unsigned long long*) p = w;
    }
}

__device__ __forceinline__ float3 r3_take(const unsigned long long* p, unsigned tag,
                                          unsigned* err, bool sys_fence) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
        w = sys_fence ? sm61_load_cv_u64(p) : *(const volatile unsigned long long*) p;
        if ((unsigned) (w >> 48) == (tag & 0xffffu)) break;
        if (sys_fence) sm61_membar_sys();
        if (clock64() - t0 > 6000000000LL) {
            atomicOr(err, 1u);
            break;
        }
    }
    return make_float3(
        __half2float(__ushort_as_half((unsigned short) w)),
        __half2float(__ushort_as_half((unsigned short) (w >> 16))),
        __half2float(__ushort_as_half((unsigned short) (w >> 32))));
}

__device__ __forceinline__ void rf32_put(unsigned long long* p, float v, unsigned tag, bool sys_fence) {
    const unsigned bits = __float_as_uint(v);
    const unsigned long long w = (unsigned long long) bits | ((unsigned long long) tag << 32);
    if (sys_fence) sm61_store_sys_u64(p, w);
    else *(volatile unsigned long long*) p = w;
}

__device__ __forceinline__ float rf32_take(const unsigned long long* p, unsigned tag,
                                           unsigned* err, bool sys_fence) {
    const long long t0 = clock64();
    unsigned long long w;
    for (;;) {
        w = sys_fence ? sm61_load_cv_u64(p) : *(const volatile unsigned long long*) p;
        if ((unsigned) (w >> 32) == tag) break;
        if (sys_fence) sm61_membar_sys();
        if (clock64() - t0 > 6000000000LL) {
            atomicOr(err, 1u);
            break;
        }
    }
    return __uint_as_float((unsigned) w);
}

#if INK_NCARD > 1

// Packed 3xFP16 + 16-bit tag ring AllReduce (works identically for BAR1 P2P and Pinned-Host UVA).
template <bool SYS_FENCE>
static __global__ void __launch_bounds__(256) k_ring3(RingBuf r, float* __restrict__ x, int T,
                                                      const unsigned* __restrict__ tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = r.card;
    const int set = (int) (tag & 1u);
    const size_t in_set = (size_t) R3_STEPS * INK_MAXT * R3_CH;
    const size_t ag_set = (size_t) INK_MAXT * R3_NT;
    unsigned long long* in  = r.in + set * in_set;
    unsigned long long* nin = r.next_in + set * in_set;
    unsigned long long* ag  = r.ag + set * ag_set;
    unsigned long long* nag = r.next_ag + set * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) {
        return b + ((size_t) s * INK_MAXT + t) * R3_CH + i;
    };

    {   // Step 0: send my chunk g to g + 1
        const int lo = r3_lo(g), len = r3_lo(g + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            r3_put(slot(nin, 0, t, i), x[(size_t) t * INK_N + j], x[(size_t) t * INK_N + j + 1],
                   x[(size_t) t * INK_N + j + 2], tag, r.err, SYS_FENCE);
        }
    }
    if constexpr (SYS_FENCE) sm61_membar_sys();

#pragma unroll
    for (int s = 1; s < R3_STEPS; ++s) {
        const int c = (g + NCARD - s) % NCARD, lo = r3_lo(c), len = r3_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, s - 1, t, i), tag, r.err, SYS_FENCE);
            r3_put(slot(nin, s, t, i), a.x + x[(size_t) t * INK_N + j],
                   a.y + x[(size_t) t * INK_N + j + 1], a.z + x[(size_t) t * INK_N + j + 2],
                   tag, r.err, SYS_FENCE);
        }
        if constexpr (SYS_FENCE) sm61_membar_sys();
    }

    {   // Final reduce step: finish chunk (g + 1) % NCARD and broadcast to next card
        const int c = (g + 1) % NCARD, lo = r3_lo(c), len = r3_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len, j = 3 * (lo + i);
            const float3 a = r3_take(slot(in, R3_STEPS - 1, t, i), tag, r.err, SYS_FENCE);
            const float v0 = a.x + x[(size_t) t * INK_N + j];
            const float v1 = a.y + x[(size_t) t * INK_N + j + 1];
            const float v2 = a.z + x[(size_t) t * INK_N + j + 2];
            r3_put(ag  + (size_t) t * R3_NT + lo + i, v0, v1, v2, tag, r.err, SYS_FENCE);
            r3_put(nag + (size_t) t * R3_NT + lo + i, v0, v1, v2, tag, r.err, SYS_FENCE);
        }
    }
    if constexpr (SYS_FENCE) sm61_membar_sys();

#pragma unroll
    for (int f = 1; f < R3_STEPS; ++f) {
        const int c = (g + NCARD - f + 1) % NCARD, lo = r3_lo(c), len = r3_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float3 v = r3_take(ag + (size_t) t * R3_NT + lo + i, tag, r.err, SYS_FENCE);
            r3_put(nag + (size_t) t * R3_NT + lo + i, v.x, v.y, v.z, tag, r.err, SYS_FENCE);
        }
        if constexpr (SYS_FENCE) sm61_membar_sys();
    }

    for (int e = tid; e < T * R3_NT; e += n) {
        const int t = e / R3_NT, j = 3 * (e % R3_NT);
        const float3 v = r3_take(ag + e, tag, r.err, SYS_FENCE);
        x[(size_t) t * INK_N + j]     = v.x;
        x[(size_t) t * INK_N + j + 1] = v.y;
        x[(size_t) t * INK_N + j + 2] = v.z;
    }
}

// Exact FP32 wire AllReduce (INK_RING_F32=1, zero FP16 range/rounding error).
template <bool SYS_FENCE>
static __global__ void __launch_bounds__(256) k_ring_f32(RingBuf r, float* __restrict__ x, int T,
                                                         const unsigned* __restrict__ tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = r.card;
    const int set = (int) (tag & 1u);
    const size_t in_set = (size_t) R3_STEPS * INK_MAXT * RF32_CH;
    const size_t ag_set = (size_t) INK_MAXT * INK_N;
    unsigned long long* in  = r.f32_in + set * in_set;
    unsigned long long* nin = r.f32_next_in + set * in_set;
    unsigned long long* ag  = r.f32_ag + set * ag_set;
    unsigned long long* nag = r.f32_next_ag + set * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) {
        return b + ((size_t) s * INK_MAXT + t) * RF32_CH + i;
    };

    {
        const int lo = rf32_lo(g), len = rf32_lo(g + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            rf32_put(slot(nin, 0, t, i), x[(size_t) t * INK_N + lo + i], tag, SYS_FENCE);
        }
    }
    if constexpr (SYS_FENCE) sm61_membar_sys();

#pragma unroll
    for (int s = 1; s < R3_STEPS; ++s) {
        const int c = (g + NCARD - s) % NCARD, lo = rf32_lo(c), len = rf32_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float a = rf32_take(slot(in, s - 1, t, i), tag, r.err, SYS_FENCE);
            rf32_put(slot(nin, s, t, i), a + x[(size_t) t * INK_N + lo + i], tag, SYS_FENCE);
        }
        if constexpr (SYS_FENCE) sm61_membar_sys();
    }

    {
        const int c = (g + 1) % NCARD, lo = rf32_lo(c), len = rf32_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float a = rf32_take(slot(in, R3_STEPS - 1, t, i), tag, r.err, SYS_FENCE);
            const float v = a + x[(size_t) t * INK_N + lo + i];
            rf32_put(ag  + (size_t) t * INK_N + lo + i, v, tag, SYS_FENCE);
            rf32_put(nag + (size_t) t * INK_N + lo + i, v, tag, SYS_FENCE);
        }
    }
    if constexpr (SYS_FENCE) sm61_membar_sys();

#pragma unroll
    for (int f = 1; f < R3_STEPS; ++f) {
        const int c = (g + NCARD - f + 1) % NCARD, lo = rf32_lo(c), len = rf32_lo(c + 1) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float v = rf32_take(ag + (size_t) t * INK_N + lo + i, tag, r.err, SYS_FENCE);
            rf32_put(nag + (size_t) t * INK_N + lo + i, v, tag, SYS_FENCE);
        }
        if constexpr (SYS_FENCE) sm61_membar_sys();
    }

    for (int e = tid; e < T * INK_N; e += n) {
        x[e] = rf32_take(ag + e, tag, r.err, SYS_FENCE);
    }
}

#endif  // INK_NCARD > 1

inline void ring_allreduce(const RingBuf& r, float* x, int T, const unsigned* tagp,
                           int call, bool use_f32, cudaStream_t st) {
#if INK_NCARD > 1
    const bool host_uva = (r.transport == RingTransport::HOST_UVA);
    if (use_f32) {
        if (host_uva) k_ring_f32<true><<<R3_BLOCKS, 256, 0, st>>>(r, x, T, tagp, call);
        else          k_ring_f32<false><<<R3_BLOCKS, 256, 0, st>>>(r, x, T, tagp, call);
    } else {
        if (host_uva) k_ring3<true><<<R3_BLOCKS, 256, 0, st>>>(r, x, T, tagp, call);
        else          k_ring3<false><<<R3_BLOCKS, 256, 0, st>>>(r, x, T, tagp, call);
    }
#else
    (void) r; (void) x; (void) T; (void) tagp; (void) call; (void) use_f32; (void) st;
#endif
}

#endif  // __CUDACC__

}  // namespace ink
