// vram_balloon.cu — Physical VRAM capper for Pascal GP104 / GP102 simulation on Dual P6000.
// Allocates pinned device cudaMalloc() buffers on each specified GPU until free VRAM
// matches the requested target (e.g., 8192 MiB for GTX 1070/1080/P4000, 11264 MiB for
// GTX 1080 Ti, 16384 MiB for Quadro P5000), prints "READY" to stdout once locked, and
// holds the allocations cleanly until SIGINT or SIGTERM.
//
// Usage:
//   ./bin/vram_balloon <target_free_mib_gpu0> [target_free_mib_gpu1 ...]
//   Pass -1 for any GPU index you wish to leave untouched.
#include <cuda_runtime.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) {
    g_stop = 1;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s <target_free_mib_gpu0> [target_free_mib_gpu1 ...]\n"
        "  Holds physical cudaMalloc() buffers so each GPU exposes target_free_mib free VRAM.\n"
        "  Examples:\n"
        "    %s 8192 8192     # Simulate 2x 8 GiB GP104 (GTX 1070 / GTX 1080 / P4000)\n"
        "    %s 11264 11264   # Simulate 2x 11 GiB GP102 (GTX 1080 Ti)\n"
        "    %s 16384 16384   # Simulate 2x 16 GiB GP104 (Quadro P5000)\n"
        "    %s -1 8192       # Leave GPU 0 untouched, cap GPU 1 at 8 GiB free\n"
        "  Prints 'READY' to stdout once all GPUs are locked; send SIGINT/SIGTERM to release.\n",
        prog, prog, prog, prog, prog);
}

struct GpuLock {
    int dev = 0;
    std::vector<void*> ptrs;
    size_t locked_bytes = 0;
};

bool alloc_balloon_bytes(GpuLock& gl, size_t need_bytes) {
    constexpr size_t kMinChunk = 1ull << 20;  // 1 MiB granularity
    size_t rem = (need_bytes / kMinChunk) * kMinChunk;
    if (rem == 0) return true;

    // Try a single contiguous allocation first for minimal fragmentation.
    void* p = nullptr;
    if (cudaMalloc(&p, rem) == cudaSuccess) {
        gl.ptrs.push_back(p);
        gl.locked_bytes += rem;
        return true;
    }
    cudaGetLastError();

    // Fall back to descending power-of-two chunk allocations.
    size_t chunk = 256ull << 20;
    while (rem >= kMinChunk && chunk >= kMinChunk) {
        if (chunk > rem) {
            chunk >>= 1;
            continue;
        }
        p = nullptr;
        if (cudaMalloc(&p, chunk) == cudaSuccess) {
            gl.ptrs.push_back(p);
            gl.locked_bytes += chunk;
            rem -= chunk;
        } else {
            cudaGetLastError();
            chunk >>= 1;
        }
    }
    return rem < (4ull << 20);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
        print_usage(argv[0]);
        return (argc < 2) ? 2 : 0;
    }

    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "vram_balloon: cudaGetDeviceCount failed: %s\n", cudaGetErrorString(ce));
        return 1;
    }

    std::vector<long long> targets;
    targets.reserve((size_t) (argc - 1));
    for (int i = 1; i < argc; ++i) {
        char* end = nullptr;
        const long long v = std::strtoll(argv[i], &end, 10);
        if (!end || *end != '\0') {
            std::fprintf(stderr, "vram_balloon: invalid target MiB '%s'\n", argv[i]);
            return 2;
        }
        targets.push_back(v);
    }

    if ((int) targets.size() > dev_count) {
        std::fprintf(stderr, "vram_balloon: %zu GPU targets specified, but only %d CUDA devices found\n",
                     targets.size(), dev_count);
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::vector<GpuLock> locks;
    locks.reserve(targets.size());

    auto cleanup = [&]() {
        for (auto& gl : locks) {
            cudaSetDevice(gl.dev);
            for (void* p : gl.ptrs) {
                cudaFree(p);
            }
            gl.ptrs.clear();
        }
    };

    for (size_t i = 0; i < targets.size(); ++i) {
        const int dev = (int) i;
        const long long target_mib = targets[i];
        if (target_mib < 0) {
            std::fprintf(stderr, "vram_balloon: GPU %d skipped (target=%lld)\n", dev, target_mib);
            continue;
        }

        ce = cudaSetDevice(dev);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "vram_balloon: cudaSetDevice(%d) failed: %s\n", dev, cudaGetErrorString(ce));
            cleanup();
            return 1;
        }
        // Materialize primary CUDA context before measuring free memory.
        ce = cudaFree(0);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "vram_balloon: cudaFree(0) on GPU %d failed: %s\n", dev, cudaGetErrorString(ce));
            cleanup();
            return 1;
        }

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);

        size_t free_b = 0, total_b = 0;
        ce = cudaMemGetInfo(&free_b, &total_b);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "vram_balloon: cudaMemGetInfo(%d) failed: %s\n", dev, cudaGetErrorString(ce));
            cleanup();
            return 1;
        }

        const size_t target_b = (size_t) target_mib << 20;
        GpuLock gl;
        gl.dev = dev;

        if (free_b > target_b) {
            const size_t need_b = free_b - target_b;
            if (!alloc_balloon_bytes(gl, need_b)) {
                std::fprintf(stderr, "vram_balloon: GPU %d failed to allocate full %zu MiB balloon\n",
                             dev, need_b >> 20);
                locks.push_back(std::move(gl));
                cleanup();
                return 1;
            }
            // Fine-tune in case allocator rounding left extra MiB free.
            size_t free_after = 0;
            if (cudaMemGetInfo(&free_after, &total_b) == cudaSuccess && free_after > target_b + (2ull << 20)) {
                alloc_balloon_bytes(gl, free_after - target_b);
            }
        } else {
            std::fprintf(stderr, "vram_balloon: GPU %d already has %zu MiB free <= target %lld MiB (0 MiB locked)\n",
                         dev, free_b >> 20, target_mib);
        }

        size_t final_free = 0;
        cudaMemGetInfo(&final_free, &total_b);
        std::fprintf(stderr,
                     "vram_balloon: GPU %d (%s, sm_%d%d): total=%zu MiB, locked=%zu MiB, free=%zu MiB (target=%lld MiB)\n",
                     dev, prop.name, prop.major, prop.minor,
                     total_b >> 20, gl.locked_bytes >> 20, final_free >> 20, target_mib);
        locks.push_back(std::move(gl));
    }

    std::fflush(stderr);
    std::printf("READY\n");
    std::fflush(stdout);

    while (!g_stop) {
#if defined(_WIN32)
        Sleep(100);
#else
        usleep(100000);
#endif
    }

    std::fprintf(stderr, "vram_balloon: signal received, releasing %zu GPU lock(s)\n", locks.size());
    cleanup();
    return 0;
}
