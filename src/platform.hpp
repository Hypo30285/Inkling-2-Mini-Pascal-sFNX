// platform.hpp — Minimal POSIX / Win32 portability layer for sfnx-inkling2-pascal.
// Allows native Linux (Ivy Bridge Xeon v2+) and native Windows (MSVC + CUDA 12.8/12.9)
// builds without external runtime dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ink {

struct MappedFile {
    void* base = nullptr;
    size_t size = 0;
    std::string path;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE;
    HANDLE hmap = nullptr;
#else
    int fd = -1;
#endif

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept { *this = std::move(o); }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            close();
            base = o.base; size = o.size; path = std::move(o.path);
#ifdef _WIN32
            hfile = o.hfile; hmap = o.hmap;
            o.hfile = INVALID_HANDLE_VALUE; o.hmap = nullptr;
#else
            fd = o.fd; o.fd = -1;
#endif
            o.base = nullptr; o.size = 0;
        }
        return *this;
    }
    ~MappedFile() { close(); }

    void open_ro(const std::string& p) {
        close();
        path = p;
#ifdef _WIN32
        hfile = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hfile == INVALID_HANDLE_VALUE)
            throw std::runtime_error("platform: cannot open '" + p + "'");
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hfile, &li) || li.QuadPart <= 0) {
            close();
            throw std::runtime_error("platform: invalid size for '" + p + "'");
        }
        size = (size_t) li.QuadPart;
        hmap = CreateFileMappingA(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap) {
            close();
            throw std::runtime_error("platform: CreateFileMapping failed for '" + p + "'");
        }
        base = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            close();
            throw std::runtime_error("platform: MapViewOfFile failed for '" + p + "'");
        }
#else
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("platform: cannot open '" + p + "'");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            close();
            throw std::runtime_error("platform: invalid size for '" + p + "'");
        }
        size = (size_t) st.st_size;
        base = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
            close();
            throw std::runtime_error("platform: mmap failed for '" + p + "'");
        }
        ::madvise(base, size, MADV_SEQUENTIAL);
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (hmap) { CloseHandle(hmap); hmap = nullptr; }
        if (hfile != INVALID_HANDLE_VALUE) { CloseHandle(hfile); hfile = INVALID_HANDLE_VALUE; }
#else
        if (base) { ::munmap(base, size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }
};

inline std::string env_str(const char* key, const std::string& def = "") {
    const char* v = std::getenv(key);
    return (v && *v) ? std::string(v) : def;
}

inline int64_t env_int(const char* key, int64_t def) {
    const char* v = std::getenv(key);
    if (!v || !*v) return def;
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (!end || *end != '\0')
        throw std::runtime_error(std::string("env ") + key + ": invalid integer '" + v + "'");
    return (int64_t) x;
}

inline bool env_flag(const char* key, bool def = false) {
    const char* v = std::getenv(key);
    if (!v || !*v) return def;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0) return true;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0) return false;
    throw std::runtime_error(std::string("env ") + key + ": expected 0/1, got '" + v + "'");
}

inline double env_double(const char* key, double def) {
    const char* v = std::getenv(key);
    if (!v || !*v) return def;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (!end || *end != '\0' || !std::isfinite(x))
        throw std::runtime_error(std::string("env ") + key + ": invalid float '" + v + "'");
    return x;
}

// Cross-platform 4096-byte page-aligned host allocation (required for cudaHostRegister DMA slabs).
inline void* aligned_alloc_4k(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
    const size_t aligned = (bytes + 4095ull) & ~4095ull;
#ifdef _WIN32
    return _aligned_malloc(aligned, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, aligned) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_4k(void* p) noexcept {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline uint64_t host_mem_total_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullTotalPhys : 0ull;
#else
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t kb = 0;
    while (f >> k >> kb) {
        if (k == "MemTotal:") return kb * 1024ull;
        std::string rest;
        std::getline(f, rest);
    }
    return 0ull;
#endif
}

inline uint64_t host_mem_available_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullAvailPhys : 0ull;
#else
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t kb = 0;
    while (f >> k >> kb) {
        if (k == "MemAvailable:") return kb * 1024ull;
        std::string rest;
        std::getline(f, rest);
    }
    return 0ull;
#endif
}

// Guard against pinning so much host RAM that the OS / display / GPU driver OOM-kills the desktop.
// Reserves min(24 GiB, max(4 GiB, total_ram / 4)) by default (matches Z420 24 GiB reserve on 128 GiB
// workstations while scaling proportionally on 16-32 GiB consumer Pascal rigs). Override via INK_PIN_RESERVE_GIB.
inline bool can_safely_pin_host_bytes(uint64_t req_bytes,
                                      uint64_t* out_avail = nullptr,
                                      uint64_t* out_reserve = nullptr) noexcept {
    const uint64_t avail = host_mem_available_bytes();
    const uint64_t total = host_mem_total_bytes();
    uint64_t reserve = 4ull << 30;
    if (total > 0) {
        reserve = std::min<uint64_t>(24ull << 30, std::max<uint64_t>(4ull << 30, total / 4ull));
    }
    if (const char* v = std::getenv("INK_PIN_RESERVE_GIB"); v && *v) {
        char* end = nullptr;
        const long long gib = std::strtoll(v, &end, 10);
        if (end && *end == '\0' && gib >= 0) reserve = (uint64_t) gib << 30;
    }
    if (out_avail) *out_avail = avail;
    if (out_reserve) *out_reserve = reserve;
    if (avail == 0) return true;  // Unknown platform telemetry -> do not falsely block
    return (avail > reserve) && (req_bytes <= (avail - reserve));
}

}  // namespace ink
