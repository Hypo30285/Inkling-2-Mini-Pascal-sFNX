// peer_probe.cu — Live directed store/watch probe on early-allocated Pascal sm_61 ring buffers.
#include "peer_probe.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "sm61_ops.cuh"

namespace ink {

namespace {

constexpr size_t PROBE_WORDS = 8192;  // 64 KiB (fits easily inside early-allocated r3_ag buffers)

__device__ __forceinline__ unsigned long long probe_word(size_t i, unsigned long long tag) {
    return (tag << 32) | (unsigned long long) i;
}

template <bool SYS_FENCE>
__global__ void k_probe_write(unsigned long long* dst, size_t n, unsigned long long tag) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned long long w = probe_word(i, tag);
        if constexpr (SYS_FENCE) sm61_store_sys_u64(dst + i, w);
        else *(volatile unsigned long long*) (dst + i) = w;
    }
    if constexpr (SYS_FENCE) sm61_membar_sys();
}

template <bool SYS_FENCE>
__global__ void k_probe_watch(const unsigned long long* src, size_t n, unsigned long long tag,
                              long long timeout_cycles, unsigned* missing) {
    const long long t0 = clock64();
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const unsigned long long want = probe_word(i, tag);
        for (;;) {
            const unsigned long long v = SYS_FENCE ? sm61_load_cv_u64(src + i)
                                                   : *(const volatile unsigned long long*) (src + i);
            if (v == want) break;
            if constexpr (SYS_FENCE) sm61_membar_sys();
            if (clock64() - t0 > timeout_cycles) {
                atomicAdd(missing, 1u);
                break;
            }
        }
    }
}

bool wait_stream_timeout(int dev, cudaStream_t st, int timeout_ms) {
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const cudaError_t e = cudaStreamQuery(st);
        if (e == cudaSuccess) return true;
        if (e != cudaErrorNotReady) return false;
        if (std::chrono::steady_clock::now() > deadline) return false;
    }
}

}  // namespace

PeerProbeResult probe_ring_buffers(const std::vector<int>& devs,
                                   const std::vector<RingBuf>& rings,
                                   RingTransport transport) {
    PeerProbeResult res;
    const int n = (int) devs.size();
    if (n <= 1) {
        res.ok = true;
        res.detail = "single-card (no ring sync)";
        return res;
    }
    const size_t words = std::min<size_t>(PROBE_WORDS, r3_ag_words());
    const bool sys_fence = (transport == RingTransport::HOST_UVA);

    std::vector<cudaStream_t> sts(n, nullptr);
    std::vector<unsigned*> miss_d(n, nullptr);
    std::vector<unsigned*> miss_h(n, nullptr);

    auto cleanup = [&]() {
        for (int i = 0; i < n; ++i) {
            cudaSetDevice(devs[i]);
            if (sts[i]) cudaStreamDestroy(sts[i]);
            if (miss_d[i]) cudaFree(miss_d[i]);
            if (miss_h[i]) cudaFreeHost(miss_h[i]);
        }
    };

    for (int i = 0; i < n; ++i) {
        if (cudaSetDevice(devs[i]) != cudaSuccess ||
            cudaStreamCreateWithFlags(&sts[i], cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&miss_d[i], sizeof(unsigned)) != cudaSuccess ||
            cudaMallocHost(&miss_h[i], sizeof(unsigned)) != cudaSuccess) {
            res.detail = "probe setup failed on card " + std::to_string(devs[i]);
            cleanup();
            return res;
        }
    }

    static unsigned long long tag_seq = 100;
    std::vector<double> hop_us;
    const long long timeout_cycles = 1500000000LL;  // ~1.0s at 1.5 GHz

    for (int g = 0; g < n; ++g) {
        const int nxt = (g + 1) % n;
        std::vector<double> samples;
        for (int rep = 0; rep < 8; ++rep) {
            ++tag_seq;
            // Launch watcher on receiver's ring.ag
            cudaSetDevice(devs[nxt]);
            cudaMemsetAsync(miss_d[nxt], 0, sizeof(unsigned), sts[nxt]);
            if (sys_fence)
                k_probe_watch<true><<<16, 256, 0, sts[nxt]>>>(rings[nxt].ag, words, tag_seq, timeout_cycles, miss_d[nxt]);
            else
                k_probe_watch<false><<<16, 256, 0, sts[nxt]>>>(rings[nxt].ag, words, tag_seq, timeout_cycles, miss_d[nxt]);

            // Launch writer on sender targeting rings[g].next_ag
            cudaSetDevice(devs[g]);
            const auto t0 = std::chrono::steady_clock::now();
            if (sys_fence)
                k_probe_write<true><<<16, 256, 0, sts[g]>>>(rings[g].next_ag, words, tag_seq);
            else
                k_probe_write<false><<<16, 256, 0, sts[g]>>>(rings[g].next_ag, words, tag_seq);

            if (!wait_stream_timeout(devs[nxt], sts[nxt], 2000) ||
                !wait_stream_timeout(devs[g], sts[g], 2000)) {
                res.detail = "timeout on hop " + std::to_string(g) + "->" + std::to_string(nxt);
                cleanup();
                return res;
            }
            const auto t1 = std::chrono::steady_clock::now();

            cudaSetDevice(devs[nxt]);
            cudaMemcpyAsync(miss_h[nxt], miss_d[nxt], sizeof(unsigned), cudaMemcpyDeviceToHost, sts[nxt]);
            cudaStreamSynchronize(sts[nxt]);
            if (*miss_h[nxt] != 0) {
                res.detail = "missing " + std::to_string(*miss_h[nxt]) + "/" + std::to_string(words) +
                             " words on hop " + std::to_string(g) + "->" + std::to_string(nxt);
                cleanup();
                return res;
            }
            if (rep >= 2) {
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        std::sort(samples.begin(), samples.end());
        hop_us.push_back(samples[samples.size() / 2]);
    }

    // Zero ring buffers after probe so initial tag=0 state is spotless
    for (int i = 0; i < n; ++i) {
        cudaSetDevice(devs[i]);
        if (transport == RingTransport::BAR1_P2P) {
            cudaMemsetAsync(rings[i].ag, 0, r3_ag_words() * sizeof(unsigned long long), sts[i]);
            cudaMemsetAsync(rings[i].in, 0, r3_in_words() * sizeof(unsigned long long), sts[i]);
        } else {
            std::memset(rings[i].ag, 0, r3_ag_words() * sizeof(unsigned long long));
            std::memset(rings[i].in, 0, r3_in_words() * sizeof(unsigned long long));
        }
        cudaStreamSynchronize(sts[i]);
    }
    cleanup();

    std::sort(hop_us.begin(), hop_us.end());
    res.ok = true;
    res.median_us = hop_us[hop_us.size() / 2];
    const double bytes = (double) words * sizeof(unsigned long long);
    res.gbps = (res.median_us > 0.0) ? (bytes / (res.median_us * 1e-6) / 1e9) : 0.0;
    std::ostringstream oss;
    oss << (transport == RingTransport::BAR1_P2P ? "BAR1 P2P" : "Pinned-Host UVA")
        << " (" << n << " cards, 64 KiB hop median " << res.median_us << " us, "
        << res.gbps << " GB/s, 0 missing words)";
    res.detail = oss.str();
    return res;
}

}  // namespace ink
