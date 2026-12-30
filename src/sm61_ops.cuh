// sm61_ops.cuh — Pure Pascal sm_61 (GP104 / GP102) CUDA primitives.
// Zero sm_70+ (Volta/Turing/Ampere/Hopper/Blackwell) instructions, zero WMMA/MMA,
// zero FP16x2 arithmetic, zero BF16 tensor paths.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 610)
#error "sfnx-inkling2-pascal is strictly pure Pascal sm_61 (GP104/GP102): compile with -gencode arch=compute_61,code=sm_61"
#endif

namespace ink {

#ifdef __CUDACC__

// Clock-based backoff spin on sm_61 (replaces sm_70+ __nanosleep).
__device__ __forceinline__ void sm61_backoff(unsigned cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < (long long) cycles) {
    }
}

// System-scope acquire/release primitives for BAR1 P2P and Pinned-Host UVA rings.
__device__ __forceinline__ void sm61_store_sys_u64(unsigned long long* p, unsigned long long v) {
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long sm61_load_cv_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned sm61_load_acquire_sys_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.cv.u32 %0, [%1];\n\tmembar.sys;" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void sm61_membar_sys() {
    asm volatile("membar.sys;" ::: "memory");
}

// Full-warp FP64 reduction via pure sm_61 32-bit shuffle pairs (for recurrent loop stability)
__device__ __forceinline__ double shfl_xor_f64(double v, int lane_mask) {
    int lo = __double2loint(v);
    int hi = __double2hiint(v);
    lo = __shfl_xor_sync(0xffffffffu, lo, lane_mask);
    hi = __shfl_xor_sync(0xffffffffu, hi, lane_mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    v += shfl_xor_f64(v, 16);
    v += shfl_xor_f64(v, 8);
    v += shfl_xor_f64(v, 4);
    v += shfl_xor_f64(v, 2);
    v += shfl_xor_f64(v, 1);
    return v;
}

// Full-warp reductions (FP32, zero FP16x2)
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Inkling-2 SiTU activation:
//   situ(g, u) = beta * tanh(g / beta) * sigmoid(g) * lb * tanh(u / lb)
// where beta = 4.0f, lb = 25.0f.
__device__ __forceinline__ float ink_situ(float g, float u, float beta, float lb) {
    const float act = beta * tanhf(g / beta);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float lin = lb * tanhf(u / lb);
    return (act * sig) * lin;
}

#endif  // __CUDACC__

// Exact GGML block_q8_1 layout (36 bytes: half2 ds + int8_t qs[32])
struct alignas(4) BlockQ8_1 {
    uint16_t d;     // fp16 scale
    uint16_t s;     // fp16 sum(x) = d * sum(qs)
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

// Exact GGML block_q8_0 layout (34 bytes: uint16_t d + int8_t qs[32])
struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// Exact GGML block_q4_0 layout (18 bytes: uint16_t d + uint8_t qs[16])
struct alignas(2) BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// Exact GGML block_q4_1 layout (20 bytes: uint16_t d + uint16_t m + uint8_t qs[16])
struct alignas(4) BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");

}  // namespace ink
