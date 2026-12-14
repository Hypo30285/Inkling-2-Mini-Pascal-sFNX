// platform.hpp — Minimal POSIX / Win32 portability layer for sfnx-inkling2-pascal.
// Allows native Linux (Ivy Bridge Xeon v2+) and native Windows (MSVC + CUDA 12.8/12.9)
// builds without external runtime dependencies.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

}  // namespace ink
