// model.cpp — Pure-Pascal Inkling-2-Mini weight loader, early BAR1/Host-UVA ring setup,
// Split-Q8S / Split-Q4S / Q6_K / Q4_K sharding, host-RAM embeddings, and CLOCK ExpertCache.
#include "model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#else
#include <direct.h>
#include <process.h>
#endif

#include "card_check.hpp"
#include "lm_head_6p2.cuh"
#include "peer_probe.hpp"
#include "platform.hpp"

namespace ink {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("cuda ") + what + ": " + cudaGetErrorString(e));
}

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t s = ((uint32_t) (h >> 15)) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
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

inline uint16_t f32_to_f16_host(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, sizeof u);
    return u;
}

void dequant_q8_0_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + (size_t) b * 34;
        uint16_t d16;
        std::memcpy(&d16, p, 2);
        const float d = f16_to_f32_host(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float) qs[j];
    }
}

void dequant_q6_k_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + (size_t) b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d16;
        std::memcpy(&d16, blk + 208, 2);
        const float d = f16_to_f32_host(d16);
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
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequant_q4_0_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + (size_t) b * 18;
        uint16_t d16;
        std::memcpy(&d16, p, 2);
        const float d = f16_to_f32_host(d16);
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j]      = d * (float) ((int) (qs[j] & 0xFu) - 8);
            dst[b * 32 + 16 + j] = d * (float) ((int) (qs[j] >> 4) - 8);
        }
    }
}

void dequant_q4_1_row(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + (size_t) b * 20;
        uint16_t d16, m16;
        std::memcpy(&d16, p, 2);
        std::memcpy(&m16, p + 2, 2);
        const float d = f16_to_f32_host(d16);
        const float m = f16_to_f32_host(m16);
        const uint8_t* qs = p + 4;
        for (int j = 0; j < 16; ++j) {
            dst[b * 32 + j]      = d * (float) (qs[j] & 0xFu) + m;
            dst[b * 32 + 16 + j] = d * (float) (qs[j] >> 4) + m;
        }
    }
}

void quantize_q8_0_row(const float* src, int8_t* q_out, uint16_t* d_out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const float d = amax / 127.0f;
        d_out[b] = f32_to_f16_host(d);
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int v = (int) std::lrintf(src[b * 32 + j] * id);
            q_out[b * 32 + j] = (int8_t) std::max(-127, std::min(127, v));
        }
    }
}

void* dev_alloc(CardModel& cm, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    ck(cudaSetDevice(cm.dev), "cudaSetDevice");
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    cm.dev_allocs.push_back(p);
    return p;
}

float* upload_f32(CardModel& cm, const float* src, size_t count) {
    float* p = reinterpret_cast<float*>(dev_alloc(cm, count * sizeof(float)));
    ck(cudaMemcpy(p, src, count * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return p;
}

float* upload_f32_tensor(CardModel& cm, const Tensor& t, size_t off_elems = 0, size_t count = 0) {
    if (t.type != T_F32)
        throw std::runtime_error("model: expected F32 tensor '" + t.name + "'");
    const size_t total = t.nbytes / sizeof(float);
    const size_t n = count ? count : (total - off_elems);
    return upload_f32(cm, reinterpret_cast<const float*>(t.data) + off_elems, n);
}

// Pack a 2D slice of rows [r0, r1) and columns [c0, c1) from a GGUF tensor into GPU DW.
// Supports Q8_0 -> Split-Q8S, Q4_1/Q4_0 -> Split-Q4S, Q6_K (raw if 256-aligned, else repacked to Q8S), F32.
DW upload_dense_slice(CardModel& cm, const Tensor& t, int r0, int r1, int c0, int c1) {
    DW w;
    const int n_out = r1 - r0;
    const int n_in = c1 - c0;
    w.n_in = n_in;
    w.n_out = n_out;
    const size_t src_rb = t.row_bytes();

    if (t.type == T_Q8_0) {
        if (c0 % 32 != 0 || n_in % 32 != 0)
            throw std::runtime_error("model: Q8_0 col slice not 32-aligned on '" + t.name + "'");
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
        w.type = T_Q8_0;
        w.split_packed = true;
        w.row_bytes = (size_t) nb * 34;
        w.q8s.q = reinterpret_cast<int8_t*>(dev_alloc(cm, hq.size()));
        w.q8s.d = reinterpret_cast<uint16_t*>(dev_alloc(cm, hd.size() * sizeof(uint16_t)));
        ck(cudaMemcpy(w.q8s.q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "upload Q8S q");
        ck(cudaMemcpy(w.q8s.d, hd.data(), hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload Q8S d");
        return w;
    }

    if (t.type == T_Q4_0 || t.type == T_Q4_1) {
        if (c0 % 32 != 0 || n_in % 32 != 0)
            throw std::runtime_error("model: Q4_0/Q4_1 col slice not 32-aligned on '" + t.name + "'");
        const bool is_q4_1 = (t.type == T_Q4_1);
        const int nb = n_in / 32;
        const int b0 = c0 / 32;
        const size_t blk_bytes = is_q4_1 ? 20 : 18;
        const size_t row_qbytes = (size_t) n_in / 2;
        std::vector<uint8_t> hqs((size_t) n_out * row_qbytes);
        std::vector<uint16_t> hd((size_t) n_out * nb);
        std::vector<uint16_t> hm(is_q4_1 ? ((size_t) n_out * nb) : 0);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* row = t.data + (size_t) (r0 + r) * src_rb + (size_t) b0 * blk_bytes;
            uint8_t* dqs = hqs.data() + (size_t) r * row_qbytes;
            uint16_t* dd = hd.data() + (size_t) r * nb;
            uint16_t* dm = is_q4_1 ? (hm.data() + (size_t) r * nb) : nullptr;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t) b * blk_bytes;
                std::memcpy(&dd[b], blk, 2);
                if (is_q4_1) {
                    std::memcpy(&dm[b], blk + 2, 2);
                    std::memcpy(dqs + b * 16, blk + 4, 16);
                } else {
                    std::memcpy(dqs + b * 16, blk + 2, 16);
                }
            }
        }
        w.type = t.type;
        w.split_packed = true;
        w.row_bytes = (size_t) nb * blk_bytes;
        w.q4s.qs = reinterpret_cast<uint8_t*>(dev_alloc(cm, hqs.size()));
        w.q4s.d  = reinterpret_cast<uint16_t*>(dev_alloc(cm, hd.size() * sizeof(uint16_t)));
        ck(cudaMemcpy(w.q4s.qs, hqs.data(), hqs.size(), cudaMemcpyHostToDevice), "upload Q4S qs");
        ck(cudaMemcpy(w.q4s.d, hd.data(), hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload Q4S d");
        if (is_q4_1) {
            w.q4s.m = reinterpret_cast<uint16_t*>(dev_alloc(cm, hm.size() * sizeof(uint16_t)));
            ck(cudaMemcpy(w.q4s.m, hm.data(), hm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload Q4S m");
        }
        return w;
    }

    if (t.type == T_Q6_K) {
        if (c0 % 256 == 0 && n_in % 256 == 0) {
            const size_t dst_rb = (size_t) (n_in / 256) * 210;
            const size_t off_b = (size_t) (c0 / 256) * 210;
            std::vector<uint8_t> host((size_t) n_out * dst_rb);
            for (int r = 0; r < n_out; ++r) {
                std::memcpy(host.data() + (size_t) r * dst_rb,
                            t.data + (size_t) (r0 + r) * src_rb + off_b, dst_rb);
            }
            w.type = T_Q6_K;
            w.split_packed = false;
            w.row_bytes = dst_rb;
            w.p = dev_alloc(cm, host.size());
            ck(cudaMemcpy(w.p, host.data(), host.size(), cudaMemcpyHostToDevice), "upload Q6_K");
            return w;
        }
        // Unaligned col slice (e.g., NCARD=8 on Q6_K wo with 384 cols): lossless repack to Split-Q8S
        const int nb = n_in / 32;
        std::vector<float> tmp((size_t) t.ne[0]);
        std::vector<int8_t> hq((size_t) n_out * n_in);
        std::vector<uint16_t> hd((size_t) n_out * nb);
        for (int r = 0; r < n_out; ++r) {
            dequant_q6_k_row(t.data + (size_t) (r0 + r) * src_rb, tmp.data(), (int) t.ne[0]);
            quantize_q8_0_row(tmp.data() + c0, hq.data() + (size_t) r * n_in, hd.data() + (size_t) r * nb, n_in);
        }
        w.type = T_Q8_0;
        w.split_packed = true;
        w.row_bytes = (size_t) nb * 34;
        w.q8s.q = reinterpret_cast<int8_t*>(dev_alloc(cm, hq.size()));
        w.q8s.d = reinterpret_cast<uint16_t*>(dev_alloc(cm, hd.size() * sizeof(uint16_t)));
        ck(cudaMemcpy(w.q8s.q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "upload Q6K->Q8S q");
        ck(cudaMemcpy(w.q8s.d, hd.data(), hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload Q6K->Q8S d");
        return w;
    }

    if (t.type == T_F32) {
        std::vector<float> host((size_t) n_out * n_in);
        for (int r = 0; r < n_out; ++r) {
            std::memcpy(host.data() + (size_t) r * n_in,
                        reinterpret_cast<const float*>(t.data) + (size_t) (r0 + r) * t.ne[0] + c0,
                        (size_t) n_in * sizeof(float));
        }
        w.type = T_F32;
        w.row_bytes = (size_t) n_in * sizeof(float);
        w.p = dev_alloc(cm, host.size() * sizeof(float));
        ck(cudaMemcpy(w.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "upload F32 dense");
        return w;
    }

    throw std::runtime_error("model: unsupported dense tensor type on '" + t.name + "'");
}

// Pack ONE routed expert's gate_up slice [gate ff0..ff1; up FF_EXP+ff0..FF_EXP+ff1] into dst buffer.
// Layouts:
//   - T_Q8_0 -> Split-Q8S per expert: [int8 q[2*ffs * N_EMB] | uint16 d[2*ffs * (N_EMB/32)]]
//   - T_Q4_0 -> Split-Q4S per expert: [uint8 qs[2*ffs * (N_EMB/2)] | uint16 d[2*ffs * (N_EMB/32)]]
//   - T_Q4_1 -> Split-Q4S per expert: [uint8 qs[2*ffs * (N_EMB/2)] | uint16 d[2*ffs * (N_EMB/32)] | uint16 m[2*ffs * (N_EMB/32)]]
//   - T_Q6_K -> raw block_q6_K rows:  [2*ffs * (N_EMB/256 * 210)]
//   - T_Q4_K -> raw block_q4_K rows:  [2*ffs * (N_EMB/256 * 144)]
size_t pack_expert_gu_bytes(uint32_t type, int ffs) {
    const int nb = N_EMB / 32;
    if (type == T_Q8_0) return (size_t) (2 * ffs) * ((size_t) N_EMB + (size_t) nb * 2);
    if (type == T_Q4_0) return (size_t) (2 * ffs) * ((size_t) (N_EMB / 2) + (size_t) nb * 2);
    if (type == T_Q4_1) return (size_t) (2 * ffs) * ((size_t) (N_EMB / 2) + (size_t) nb * 4);
    if (type == T_Q6_K) return (size_t) (2 * ffs) * (size_t) (N_EMB / 256) * 210;
    if (type == T_Q4_K) return (size_t) (2 * ffs) * (size_t) (N_EMB / 256) * 144;
    throw std::runtime_error("model: unsupported gate_up_exps type " + std::to_string(type));
}

void pack_expert_gu(const Tensor& t, int exp_id, int ff0, int ffs, uint8_t* dst) {
    const size_t src_rb = t.row_bytes();
    const size_t exp_src_bytes = (size_t) (2 * FF_EXP) * src_rb;
    const uint8_t* exp_base = t.data + (size_t) exp_id * exp_src_bytes;

    if (t.type == T_Q8_0) {
        const int nrows = 2 * ffs;
        const int nb = N_EMB / 32;
        int8_t* dq_base = reinterpret_cast<int8_t*>(dst);
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) nrows * N_EMB);
        for (int half = 0; half < 2; ++half) {
            const int src_r0 = half * FF_EXP + ff0;
            for (int r = 0; r < ffs; ++r) {
                const uint8_t* row = exp_base + (size_t) (src_r0 + r) * src_rb;
                const int dr = half * ffs + r;
                int8_t* dq = dq_base + (size_t) dr * N_EMB;
                uint16_t* dd = dd_base + (size_t) dr * nb;
                for (int b = 0; b < nb; ++b) {
                    std::memcpy(&dd[b], row + (size_t) b * 34, 2);
                    std::memcpy(dq + b * 32, row + (size_t) b * 34 + 2, 32);
                }
            }
        }
    } else if (t.type == T_Q4_0) {
        const int nrows = 2 * ffs;
        const int nb = N_EMB / 32;
        const size_t row_qbytes = N_EMB / 2;
        uint8_t* qs_base = dst;
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) nrows * row_qbytes);
        for (int half = 0; half < 2; ++half) {
            const int src_r0 = half * FF_EXP + ff0;
            for (int r = 0; r < ffs; ++r) {
                const uint8_t* row = exp_base + (size_t) (src_r0 + r) * src_rb;
                const int dr = half * ffs + r;
                uint8_t* dqs = qs_base + (size_t) dr * row_qbytes;
                uint16_t* dd = dd_base + (size_t) dr * nb;
                for (int b = 0; b < nb; ++b) {
                    std::memcpy(&dd[b], row + (size_t) b * 18, 2);
                    std::memcpy(dqs + b * 16, row + (size_t) b * 18 + 2, 16);
                }
            }
        }
    } else if (t.type == T_Q4_1) {
        const int nrows = 2 * ffs;
        const int nb = N_EMB / 32;
        const size_t row_qbytes = N_EMB / 2;
        uint8_t* qs_base = dst;
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) nrows * row_qbytes);
        uint16_t* dm_base = dd_base + (size_t) nrows * nb;
        for (int half = 0; half < 2; ++half) {
            const int src_r0 = half * FF_EXP + ff0;
            for (int r = 0; r < ffs; ++r) {
                const uint8_t* row = exp_base + (size_t) (src_r0 + r) * src_rb;
                const int dr = half * ffs + r;
                uint8_t* dqs = qs_base + (size_t) dr * row_qbytes;
                uint16_t* dd = dd_base + (size_t) dr * nb;
                uint16_t* dm = dm_base + (size_t) dr * nb;
                for (int b = 0; b < nb; ++b) {
                    std::memcpy(&dd[b], row + (size_t) b * 20, 2);
                    std::memcpy(&dm[b], row + (size_t) b * 20 + 2, 2);
                    std::memcpy(dqs + b * 16, row + (size_t) b * 20 + 4, 16);
                }
            }
        }
    } else if (t.type == T_Q6_K || t.type == T_Q4_K) {
        const size_t half_bytes = (size_t) ffs * src_rb;
        std::memcpy(dst, exp_base + (size_t) ff0 * src_rb, half_bytes);
        std::memcpy(dst + half_bytes, exp_base + (size_t) (FF_EXP + ff0) * src_rb, half_bytes);
    }
}

// Pack ONE routed expert's down slice (cols [ff0, ff0+ffs), all N_EMB rows) into dst buffer.
// Layouts (all exact 32-element coalesced split formats):
//   - T_Q8_0 -> [int8 q[N_EMB * ffs] | uint16 d[N_EMB * (ffs/32)]]
//   - T_Q4_0 -> [uint8 qs[N_EMB * (ffs/2)] | uint16 d[N_EMB * (ffs/32)]]
//   - T_Q4_1 -> [uint8 qs[N_EMB * (ffs/2)] | uint16 d[N_EMB * (ffs/32)] | uint16 m[N_EMB * (ffs/32)]]
size_t pack_expert_dn_bytes(uint32_t type, int ffs) {
    const int nb = ffs / 32;
    if (type == T_Q8_0) return (size_t) N_EMB * ((size_t) ffs + (size_t) nb * 2);
    if (type == T_Q4_0) return (size_t) N_EMB * ((size_t) (ffs / 2) + (size_t) nb * 2);
    if (type == T_Q4_1) return (size_t) N_EMB * ((size_t) (ffs / 2) + (size_t) nb * 4);
    throw std::runtime_error("model: unsupported down_exps type " + std::to_string(type));
}

void pack_expert_dn(const Tensor& t, int exp_id, int ff0, int ffs, uint8_t* dst) {
    const size_t src_rb = t.row_bytes();
    const size_t exp_src_bytes = (size_t) N_EMB * src_rb;
    const uint8_t* exp_base = t.data + (size_t) exp_id * exp_src_bytes;
    const int b0 = ff0 / 32;
    const int nb = ffs / 32;

    if (t.type == T_Q8_0) {
        int8_t* dq_base = reinterpret_cast<int8_t*>(dst);
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * ffs);
        for (int r = 0; r < N_EMB; ++r) {
            const uint8_t* row = exp_base + (size_t) r * src_rb + (size_t) b0 * 34;
            int8_t* dq = dq_base + (size_t) r * ffs;
            uint16_t* dd = dd_base + (size_t) r * nb;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&dd[b], row + (size_t) b * 34, 2);
                std::memcpy(dq + b * 32, row + (size_t) b * 34 + 2, 32);
            }
        }
    } else if (t.type == T_Q4_0) {
        uint8_t* qs_base = dst;
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2));
        for (int r = 0; r < N_EMB; ++r) {
            const uint8_t* row = exp_base + (size_t) r * src_rb + (size_t) b0 * 18;
            uint8_t* dqs = qs_base + (size_t) r * (ffs / 2);
            uint16_t* dd = dd_base + (size_t) r * nb;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&dd[b], row + (size_t) b * 18, 2);
                std::memcpy(dqs + b * 16, row + (size_t) b * 18 + 2, 16);
            }
        }
    } else if (t.type == T_Q4_1) {
        uint8_t* qs_base = dst;
        uint16_t* dd_base = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2));
        uint16_t* dm_base = dd_base + (size_t) N_EMB * nb;
        for (int r = 0; r < N_EMB; ++r) {
            const uint8_t* row = exp_base + (size_t) r * src_rb + (size_t) b0 * 20;
            uint8_t* dqs = qs_base + (size_t) r * (ffs / 2);
            uint16_t* dd = dd_base + (size_t) r * nb;
            uint16_t* dm = dm_base + (size_t) r * nb;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&dd[b], row + (size_t) b * 20, 2);
                std::memcpy(&dm[b], row + (size_t) b * 20 + 2, 2);
                std::memcpy(dqs + b * 16, row + (size_t) b * 20 + 4, 16);
            }
        }
    }
}

std::string layer_name(int il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

inline uint32_t vh_rng_next(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// 4-centroid register-blocked FP32 dot product (auto-vectorizes to pure Ivy Bridge AVX1 vmulps+vaddps).
inline void dot_x_4c(const float* __restrict__ x,
                     const float* __restrict__ c0, const float* __restrict__ c1,
                     const float* __restrict__ c2, const float* __restrict__ c3,
                     int n_in, float& s0, float& s1, float& s2, float& s3) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < n_in; ++j) {
        const float xv = x[j];
        a0 += xv * c0[j];
        a1 += xv * c1[j];
        a2 += xv * c2[j];
        a3 += xv * c3[j];
    }
    s0 = a0; s1 = a1; s2 = a2; s3 = a3;
}

inline float dot_x_1c(const float* __restrict__ x, const float* __restrict__ c, int n_in) {
    float a = 0.0f;
    for (int j = 0; j < n_in; ++j) a += x[j] * c[j];
    return a;
}

void run_flat_spherical_kmeans(const float* X, const std::vector<int>& rows, int n_in,
                               int K, int iters, uint32_t seed, int n_threads,
                               std::vector<int>& assign) {
    const int M = static_cast<int>(rows.size());
    assign.assign(static_cast<size_t>(M), 0);
    if (M == 0 || K <= 1) return;
    if (K >= M) {
        for (int i = 0; i < M; ++i) assign[static_cast<size_t>(i)] = i;
        return;
    }

    // Deterministic Fisher-Yates prefix shuffle to seed K distinct unit centroids
    std::vector<int> perm(static_cast<size_t>(M));
    std::iota(perm.begin(), perm.end(), 0);
    uint32_t rng = seed ? seed : 0x494E4B32u;
    for (int k = 0; k < K; ++k) {
        const int j = k + static_cast<int>(vh_rng_next(rng) % static_cast<uint32_t>(M - k));
        std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(j)]);
    }

    std::vector<float> C(static_cast<size_t>(K) * static_cast<size_t>(n_in), 0.0f);
    for (int k = 0; k < K; ++k) {
        const int r = rows[static_cast<size_t>(perm[static_cast<size_t>(k)])];
        std::memcpy(C.data() + static_cast<size_t>(k) * n_in,
                    X + static_cast<size_t>(r) * n_in,
                    static_cast<size_t>(n_in) * sizeof(float));
    }

    std::vector<float> best_sc(static_cast<size_t>(M), -1.0e30f);
    std::vector<int> counts(static_cast<size_t>(K), 0);
    std::vector<std::vector<int>> buckets(static_cast<size_t>(K));
    const int use_thr = (n_threads > 1 && M >= 512) ? std::min(n_threads, 12) : 1;

    for (int it = 0; it < iters; ++it) {
        auto assign_range = [&](int i0, int i1) {
            const float* cbase = C.data();
            for (int i = i0; i < i1; ++i) {
                const float* xr = X + static_cast<size_t>(rows[static_cast<size_t>(i)]) * n_in;
                float bv = -1.0e30f;
                int bk = 0;
                int k = 0;
                for (; k + 3 < K; k += 4) {
                    float s0, s1, s2, s3;
                    dot_x_4c(xr,
                             cbase + static_cast<size_t>(k + 0) * n_in,
                             cbase + static_cast<size_t>(k + 1) * n_in,
                             cbase + static_cast<size_t>(k + 2) * n_in,
                             cbase + static_cast<size_t>(k + 3) * n_in,
                             n_in, s0, s1, s2, s3);
                    if (s0 > bv) { bv = s0; bk = k + 0; }
                    if (s1 > bv) { bv = s1; bk = k + 1; }
                    if (s2 > bv) { bv = s2; bk = k + 2; }
                    if (s3 > bv) { bv = s3; bk = k + 3; }
                }
                for (; k < K; ++k) {
                    const float s = dot_x_1c(xr, cbase + static_cast<size_t>(k) * n_in, n_in);
                    if (s > bv) { bv = s; bk = k; }
                }
                assign[static_cast<size_t>(i)] = bk;
                best_sc[static_cast<size_t>(i)] = bv;
            }
        };

        if (use_thr <= 1) {
            assign_range(0, M);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(use_thr));
            for (int t = 0; t < use_thr; ++t) {
                const int i0 = static_cast<int>((static_cast<size_t>(M) * t) / use_thr);
                const int i1 = static_cast<int>((static_cast<size_t>(M) * (t + 1)) / use_thr);
                if (i0 < i1) pool.emplace_back(assign_range, i0, i1);
            }
            for (auto& th : pool) th.join();
        }

        std::fill(counts.begin(), counts.end(), 0);
        for (int i = 0; i < M; ++i) ++counts[static_cast<size_t>(assign[static_cast<size_t>(i)])];

        // Repair any empty cluster by stealing the worst-aligned member of a cluster with >1 member
        for (int k = 0; k < K; ++k) {
            if (counts[static_cast<size_t>(k)] > 0) continue;
            float worst_v = 1.0e30f;
            int worst_i = -1;
            for (int i = 0; i < M; ++i) {
                const int cur = assign[static_cast<size_t>(i)];
                if (counts[static_cast<size_t>(cur)] > 1 && best_sc[static_cast<size_t>(i)] < worst_v) {
                    worst_v = best_sc[static_cast<size_t>(i)];
                    worst_i = i;
                }
            }
            if (worst_i >= 0) {
                --counts[static_cast<size_t>(assign[static_cast<size_t>(worst_i)])];
                assign[static_cast<size_t>(worst_i)] = k;
                best_sc[static_cast<size_t>(worst_i)] = 1.0f;
                ++counts[static_cast<size_t>(k)];
            }
        }

        if (it + 1 == iters) break;

        for (int k = 0; k < K; ++k) {
            buckets[static_cast<size_t>(k)].clear();
            buckets[static_cast<size_t>(k)].reserve(static_cast<size_t>(counts[static_cast<size_t>(k)]));
        }
        for (int i = 0; i < M; ++i) {
            buckets[static_cast<size_t>(assign[static_cast<size_t>(i)])].push_back(rows[static_cast<size_t>(i)]);
        }

        auto update_range = [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                float* dst = C.data() + static_cast<size_t>(k) * n_in;
                std::memset(dst, 0, static_cast<size_t>(n_in) * sizeof(float));
                for (int r : buckets[static_cast<size_t>(k)]) {
                    const float* xr = X + static_cast<size_t>(r) * n_in;
                    for (int j = 0; j < n_in; ++j) dst[j] += xr[j];
                }
                double ss = 0.0;
                for (int j = 0; j < n_in; ++j) ss += static_cast<double>(dst[j]) * static_cast<double>(dst[j]);
                if (ss > 0.0) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss));
                    for (int j = 0; j < n_in; ++j) dst[j] *= inv;
                } else {
                    dst[0] = 1.0f;
                }
            }
        };

        if (use_thr <= 1 || K < 4) {
            update_range(0, K);
        } else {
            const int ut = std::min(use_thr, K);
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(ut));
            for (int t = 0; t < ut; ++t) {
                const int k0 = (K * t) / ut;
                const int k1 = (K * (t + 1)) / ut;
                if (k0 < k1) pool.emplace_back(update_range, k0, k1);
            }
            for (auto& th : pool) th.join();
        }
    }
}

uint64_t fnv1a_update(uint64_t h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string resolve_vhead_cache_path(const Tensor& out_t, int target_k) {
    std::string dir = env_str("INK_VHEAD_CACHE_DIR", "");
    if (dir.empty() || dir == "none") return "";
    uint64_t h = 14695981039346656037ULL;
    const uint64_t meta[7] = {
        static_cast<uint64_t>(NCARD),
        static_cast<uint64_t>(N_VOCAB_PAD),
        static_cast<uint64_t>(N_VOCAB_UNPAD),
        static_cast<uint64_t>(N_EMB),
        static_cast<uint64_t>(target_k),
        static_cast<uint64_t>(out_t.type),
        static_cast<uint64_t>(out_t.nbytes)
    };
    h = fnv1a_update(h, meta, sizeof(meta));
    if (out_t.data && out_t.nbytes > 0) {
        const size_t n = out_t.nbytes;
        const size_t offs[4] = {0, n / 3, (2 * n) / 3, (n > 64) ? (n - 64) : 0};
        for (size_t off : offs) {
            const size_t len = std::min<size_t>(64, n - off);
            h = fnv1a_update(h, out_t.data + off, len);
        }
    }
    char fname[128];
    std::snprintf(fname, sizeof(fname), "ink2_vhead_nc%d_k%d_%016llx.vhc1",
                  NCARD, target_k, static_cast<unsigned long long>(h));
    return dir + "/" + fname;
}

bool try_load_vhead_cache(const std::string& path, int target_k,
                          std::vector<VHeadClusterSlice>& out_cards) {
    if (path.empty()) return false;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    auto rd = [&](void* p, size_t b) -> bool {
        return b == 0 || std::fread(p, 1, b, f) == b;
    };
    char magic[4] = {};
    int32_t hdr[4] = {};
    if (!rd(magic, 4) || !rd(hdr, sizeof(hdr)) || std::memcmp(magic, "VHC1", 4) != 0 ||
        hdr[0] != NCARD || hdr[1] != N_VOCAB_PAD || hdr[2] != N_EMB || hdr[3] != target_k) {
        std::fclose(f);
        return false;
    }
    std::vector<VHeadClusterSlice> slices(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        const int exp_v0 = vocab_lo(NCARD, c);
        const int exp_v1 = vocab_hi(NCARD, c);
        const int exp_nout = exp_v1 - exp_v0;
        const int exp_nvalid = (exp_v0 < N_VOCAB_UNPAD) ? std::min(exp_nout, N_VOCAB_UNPAD - exp_v0) : 0;
        int32_t ch[4] = {};
        if (!rd(ch, sizeof(ch)) || ch[0] != exp_v0 || ch[1] != exp_v1 || ch[2] != exp_nvalid ||
            ch[3] <= 0 || ch[3] > std::max(1, exp_nvalid)) {
            std::fclose(f);
            return false;
        }
        const int k = ch[3];
        auto& s = slices[static_cast<size_t>(c)];
        s.n_clusters = k;
        s.perm_to_vocab.resize(static_cast<size_t>(exp_nout));
        s.vocab_to_local.resize(static_cast<size_t>(exp_nout));
        s.cluster_off.resize(static_cast<size_t>(k) + 1);
        s.cent_f16.resize(static_cast<size_t>(k) * N_EMB);
        if (!rd(s.perm_to_vocab.data(), s.perm_to_vocab.size() * 4) ||
            !rd(s.vocab_to_local.data(), s.vocab_to_local.size() * 4) ||
            !rd(s.cluster_off.data(), s.cluster_off.size() * 4) ||
            !rd(s.cent_f16.data(), s.cent_f16.size() * 2)) {
            std::fclose(f);
            return false;
        }
        if (s.cluster_off[0] != 0 || s.cluster_off[static_cast<size_t>(k)] != exp_nvalid) {
            std::fclose(f);
            return false;
        }
        for (int i = 0; i < k; ++i) {
            if (s.cluster_off[static_cast<size_t>(i + 1)] < s.cluster_off[static_cast<size_t>(i)]) {
                std::fclose(f);
                return false;
            }
        }
        for (int i = 0; i < exp_nout; ++i) {
            const int p = s.vocab_to_local[static_cast<size_t>(i)];
            if (p < 0 || p >= exp_nout || s.perm_to_vocab[static_cast<size_t>(p)] != i) {
                std::fclose(f);
                return false;
            }
            if (i < exp_nvalid && p >= exp_nvalid) {
                std::fclose(f);
                return false;
            }
        }
    }
    std::fclose(f);
    out_cards = std::move(slices);
    return true;
}

void try_save_vhead_cache(const std::string& path, int target_k,
                          const std::vector<VHeadClusterSlice>& cards) {
    if (path.empty()) return;
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        const std::string dir = path.substr(0, slash);
#ifndef _WIN32
        ::mkdir(dir.c_str(), 0755);
#else
        _mkdir(dir.c_str());
#endif
    }
#ifndef _WIN32
    const long pid = static_cast<long>(::getpid());
#else
    const long pid = static_cast<long>(_getpid());
#endif
    const std::string tmp = path + ".tmp." + std::to_string(pid);
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = true;
    auto wr = [&](const void* p, size_t b) {
        if (ok && b && std::fwrite(p, 1, b, f) != b) ok = false;
    };
    const char magic[4] = {'V', 'H', 'C', '1'};
    const int32_t hdr[4] = {NCARD, N_VOCAB_PAD, N_EMB, target_k};
    wr(magic, 4);
    wr(hdr, sizeof(hdr));
    for (int c = 0; c < NCARD; ++c) {
        const int v0 = vocab_lo(NCARD, c);
        const int v1 = vocab_hi(NCARD, c);
        const int n_valid = (v0 < N_VOCAB_UNPAD) ? std::min(v1 - v0, N_VOCAB_UNPAD - v0) : 0;
        const auto& s = cards[static_cast<size_t>(c)];
        const int32_t ch[4] = {v0, v1, n_valid, s.n_clusters};
        wr(ch, sizeof(ch));
        wr(s.perm_to_vocab.data(), s.perm_to_vocab.size() * 4);
        wr(s.vocab_to_local.data(), s.vocab_to_local.size() * 4);
        wr(s.cluster_off.data(), s.cluster_off.size() * 4);
        wr(s.cent_f16.data(), s.cent_f16.size() * 2);
    }
    if (std::fclose(f) != 0) ok = false;
    if (ok) {
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
        }
    } else {
        std::remove(tmp.c_str());
    }
}

void upload_vhead_6p2(CardModel& cm, const Tensor& out_t,
                      const VHeadClusterSlice* cluster_opt, int max_pack_threads) {
    const int rows = cm.n_vocab;
    const int cols = N_EMB;
    const size_t rb = out_t.row_bytes();
    const uint8_t* src_slice = out_t.data + static_cast<size_t>(cm.vocab0) * rb;
    const int32_t* perm = (cluster_opt && !cluster_opt->perm_to_vocab.empty())
        ? cluster_opt->perm_to_vocab.data() : nullptr;
    const int32_t* inv = (cluster_opt && !cluster_opt->vocab_to_local.empty())
        ? cluster_opt->vocab_to_local.data() : nullptr;

    const size_t row_hi_w = static_cast<size_t>(vhead_row_hi_words(cols));
    const size_t row_lo_w = static_cast<size_t>(vhead_row_lo_words(cols));
    const int nb = cols >> 5;

    std::vector<uint32_t> hi(static_cast<size_t>(rows) * row_hi_w);
    std::vector<uint32_t> lo(static_cast<size_t>(rows) * row_lo_w);
    std::vector<uint16_t> d(static_cast<size_t>(rows) * nb);
    std::vector<float2> row_meta(static_cast<size_t>(rows));

    pack_q80_to_6p2_host(src_slice, rb, rows, cols, perm,
                         hi.data(), lo.data(), d.data(), row_meta.data(), max_pack_threads);

    auto put_bytes = [&](const void* src, size_t bytes, const char* tag) -> void* {
        void* p = dev_alloc(cm, bytes);
        ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), tag);
        return p;
    };

    cm.lm_head = DW{};
    cm.lm_head.type = T_Q8_0;
    cm.lm_head.n_in = cols;
    cm.lm_head.n_out = rows;
    cm.lm_head.row_bytes = rb;

    cm.lm_head_6p2 = VHead6p2{};
    cm.lm_head_6p2.n_in = cols;
    cm.lm_head_6p2.n_out = rows;
    cm.lm_head_6p2.hi = reinterpret_cast<const uint32_t*>(
        put_bytes(hi.data(), hi.size() * sizeof(uint32_t), "upload 6p2 hi"));
    cm.lm_head_6p2.lo = reinterpret_cast<const uint32_t*>(
        put_bytes(lo.data(), lo.size() * sizeof(uint32_t), "upload 6p2 lo"));
    cm.lm_head_6p2.d = reinterpret_cast<const uint16_t*>(
        put_bytes(d.data(), d.size() * sizeof(uint16_t), "upload 6p2 d"));
    cm.lm_head_6p2.row_meta = put_bytes(row_meta.data(), row_meta.size() * sizeof(float2), "upload 6p2 meta");

    if (perm && inv && cluster_opt && cluster_opt->n_clusters > 0) {
        cm.lm_head_6p2.perm_to_vocab = reinterpret_cast<const int32_t*>(
            put_bytes(perm, static_cast<size_t>(rows) * sizeof(int32_t), "upload 6p2 perm"));
        cm.lm_head_6p2.vocab_to_local = reinterpret_cast<const int32_t*>(
            put_bytes(inv, static_cast<size_t>(rows) * sizeof(int32_t), "upload 6p2 inv"));
        cm.out_cent_f16 = reinterpret_cast<const uint16_t*>(
            put_bytes(cluster_opt->cent_f16.data(),
                      cluster_opt->cent_f16.size() * sizeof(uint16_t), "upload 6p2 cent_f16"));
        cm.out_cluster_off = reinterpret_cast<const int32_t*>(
            put_bytes(cluster_opt->cluster_off.data(),
                      cluster_opt->cluster_off.size() * sizeof(int32_t), "upload 6p2 cluster_off"));
        cm.out_n_clusters = cluster_opt->n_clusters;
    }
}

}  // namespace

void build_vhead_spherical_kmeans(const uint8_t* q8_base, size_t row_bytes,
                                  int n_out, int n_valid, int n_in,
                                  int target_k, uint32_t seed,
                                  VHeadClusterSlice& out) {
    if (n_out <= 0 || n_valid <= 0 || n_valid > n_out || n_in <= 0 || (n_in & 31) != 0) {
        throw std::invalid_argument("build_vhead_spherical_kmeans: invalid dimensions");
    }
    const int K = std::min(std::max(1, target_k), n_valid);
    const int nth = static_cast<int>(std::min<unsigned>(12u, std::max<unsigned>(1u, std::thread::hardware_concurrency())));

    // 1. Parallel dequantize + L2-normalize valid rows [0, n_valid)
    std::vector<float> X(static_cast<size_t>(n_valid) * static_cast<size_t>(n_in));
    {
        auto deq_worker = [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                float* dst = X.data() + static_cast<size_t>(r) * n_in;
                dequant_q8_0_row(q8_base + static_cast<size_t>(r) * row_bytes, dst, n_in);
                double ss = 0.0;
                for (int j = 0; j < n_in; ++j) ss += static_cast<double>(dst[j]) * static_cast<double>(dst[j]);
                if (ss > 0.0) {
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss));
                    for (int j = 0; j < n_in; ++j) dst[j] *= inv;
                } else {
                    std::memset(dst, 0, static_cast<size_t>(n_in) * sizeof(float));
                    dst[0] = 1.0f;
                }
            }
        };
        if (nth <= 1 || n_valid < 512) {
            deq_worker(0, n_valid);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(nth));
            for (int t = 0; t < nth; ++t) {
                const int r0 = static_cast<int>((static_cast<size_t>(n_valid) * t) / nth);
                const int r1 = static_cast<int>((static_cast<size_t>(n_valid) * (t + 1)) / nth);
                if (r0 < r1) pool.emplace_back(deq_worker, r0, r1);
            }
            for (auto& th : pool) th.join();
        }
    }

    // 2. 2-level hierarchical spherical k-means (flat when K <= 64)
    std::vector<std::vector<int32_t>> final_buckets(static_cast<size_t>(K));
    if (K <= 64) {
        std::vector<int> all_rows(static_cast<size_t>(n_valid));
        std::iota(all_rows.begin(), all_rows.end(), 0);
        std::vector<int> assign;
        run_flat_spherical_kmeans(X.data(), all_rows, n_in, K, 12, seed, nth, assign);
        for (int r = 0; r < n_valid; ++r) {
            final_buckets[static_cast<size_t>(assign[static_cast<size_t>(r)])].push_back(r);
        }
    } else {
        const int K1 = std::min(32, std::max(2, K / 16));
        std::vector<int> all_rows(static_cast<size_t>(n_valid));
        std::iota(all_rows.begin(), all_rows.end(), 0);
        std::vector<int> c_assign;
        run_flat_spherical_kmeans(X.data(), all_rows, n_in, K1, 8, seed, nth, c_assign);

        std::vector<std::vector<int>> coarse(static_cast<size_t>(K1));
        for (int r = 0; r < n_valid; ++r) {
            coarse[static_cast<size_t>(c_assign[static_cast<size_t>(r)])].push_back(r);
        }

        // Proportional subcluster budget k2[c] >= 1, <= coarse[c].size(), sum(k2) == K
        std::vector<int> k2(static_cast<size_t>(K1), 1);
        int rem = K - K1;
        for (int c = 0; c < K1 && rem > 0; ++c) {
            const int cap = static_cast<int>(coarse[static_cast<size_t>(c)].size()) - 1;
            const int share = static_cast<int>((static_cast<int64_t>(K - K1) *
                                                static_cast<int64_t>(coarse[static_cast<size_t>(c)].size())) / n_valid);
            const int add = std::min(rem, std::min(cap, std::max(0, share)));
            k2[static_cast<size_t>(c)] += add;
            rem -= add;
        }
        while (rem > 0) {
            int best_c = -1;
            double best_ratio = -1.0;
            for (int c = 0; c < K1; ++c) {
                const int sz = static_cast<int>(coarse[static_cast<size_t>(c)].size());
                if (k2[static_cast<size_t>(c)] < sz) {
                    const double ratio = static_cast<double>(sz) / static_cast<double>(k2[static_cast<size_t>(c)]);
                    if (ratio > best_ratio) { best_ratio = ratio; best_c = c; }
                }
            }
            if (best_c < 0) break;
            ++k2[static_cast<size_t>(best_c)];
            --rem;
        }

        std::vector<int> k2_off(static_cast<size_t>(K1) + 1, 0);
        for (int c = 0; c < K1; ++c) {
            k2_off[static_cast<size_t>(c + 1)] = k2_off[static_cast<size_t>(c)] + k2[static_cast<size_t>(c)];
        }

        std::atomic<int> next_c{0};
        auto fine_worker = [&]() {
            while (true) {
                const int c = next_c.fetch_add(1, std::memory_order_relaxed);
                if (c >= K1) break;
                const auto& bucket = coarse[static_cast<size_t>(c)];
                const int kc = k2[static_cast<size_t>(c)];
                const int base = k2_off[static_cast<size_t>(c)];
                std::vector<int> sub_assign;
                run_flat_spherical_kmeans(X.data(), bucket, n_in, kc, 10,
                                          seed ^ static_cast<uint32_t>((c + 1) * 2654435761u), 1, sub_assign);
                for (size_t i = 0; i < bucket.size(); ++i) {
                    final_buckets[static_cast<size_t>(base + sub_assign[i])].push_back(bucket[i]);
                }
            }
        };
        const int ft = std::min(nth, K1);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(ft));
        for (int t = 0; t < ft; ++t) pool.emplace_back(fine_worker);
        for (auto& th : pool) th.join();
    }

    // 3. Build contiguous permutation (valid rows [0, n_valid) grouped by cluster; padded [n_valid, n_out) identity)
    out.n_clusters = K;
    out.perm_to_vocab.assign(static_cast<size_t>(n_out), 0);
    out.vocab_to_local.assign(static_cast<size_t>(n_out), -1);
    out.cluster_off.assign(static_cast<size_t>(K) + 1, 0);
    int pos = 0;
    for (int k = 0; k < K; ++k) {
        out.cluster_off[static_cast<size_t>(k)] = pos;
        for (int32_t u : final_buckets[static_cast<size_t>(k)]) {
            out.perm_to_vocab[static_cast<size_t>(pos)] = u;
            out.vocab_to_local[static_cast<size_t>(u)] = pos;
            ++pos;
        }
    }
    out.cluster_off[static_cast<size_t>(K)] = pos;
    if (pos != n_valid) {
        throw std::runtime_error("build_vhead_spherical_kmeans: cluster count mismatch");
    }
    for (int r = n_valid; r < n_out; ++r) {
        out.perm_to_vocab[static_cast<size_t>(r)] = r;
        out.vocab_to_local[static_cast<size_t>(r)] = r;
    }
    for (int i = 0; i < n_out; ++i) {
        const int p = out.vocab_to_local[static_cast<size_t>(i)];
        if (p < 0 || p >= n_out || out.perm_to_vocab[static_cast<size_t>(p)] != i) {
            throw std::runtime_error("build_vhead_spherical_kmeans: permutation bijection failed");
        }
    }

    // 4. Deterministic FP64-accumulated L2-normalized FP16 centroids
    out.cent_f16.assign(static_cast<size_t>(K) * static_cast<size_t>(n_in), 0);
    auto cent_worker = [&](int k0, int k1) {
        std::vector<double> acc(static_cast<size_t>(n_in));
        for (int k = k0; k < k1; ++k) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int32_t u : final_buckets[static_cast<size_t>(k)]) {
                const float* xr = X.data() + static_cast<size_t>(u) * n_in;
                for (int j = 0; j < n_in; ++j) acc[static_cast<size_t>(j)] += static_cast<double>(xr[j]);
            }
            double ss = 0.0;
            for (int j = 0; j < n_in; ++j) ss += acc[static_cast<size_t>(j)] * acc[static_cast<size_t>(j)];
            uint16_t* dst = out.cent_f16.data() + static_cast<size_t>(k) * n_in;
            if (ss > 0.0) {
                const double inv = 1.0 / std::sqrt(ss);
                for (int j = 0; j < n_in; ++j) {
                    dst[j] = f32_to_f16_host(static_cast<float>(acc[static_cast<size_t>(j)] * inv));
                }
            } else {
                dst[0] = f32_to_f16_host(1.0f);
            }
        }
    };
    if (nth <= 1 || K < 8) {
        cent_worker(0, K);
    } else {
        const int ct = std::min(nth, K);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(ct));
        for (int t = 0; t < ct; ++t) {
            const int k0 = (K * t) / ct;
            const int k1 = (K * (t + 1)) / ct;
            if (k0 < k1) pool.emplace_back(cent_worker, k0, k1);
        }
        for (auto& th : pool) th.join();
    }
}

namespace {

void load_or_build_vhead_clusters(const Tensor& out_t, int target_k,
                                  std::vector<VHeadClusterSlice>& out_cards) {
    const std::string cache_path = resolve_vhead_cache_path(out_t, target_k);
    const auto t0 = std::chrono::steady_clock::now();
    if (try_load_vhead_cache(cache_path, target_k, out_cards)) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "ink: VHead6p2 clusters loaded from cache (%d clusters/card, %.1f ms): %s\n",
                     out_cards[0].n_clusters, ms, cache_path.c_str());
        return;
    }

    out_cards.resize(NCARD);
    const size_t rb = out_t.row_bytes();
    for (int c = 0; c < NCARD; ++c) {
        const int v0 = vocab_lo(NCARD, c);
        const int v1 = vocab_hi(NCARD, c);
        const int n_out = v1 - v0;
        const int n_valid = (v0 < N_VOCAB_UNPAD) ? std::min(n_out, N_VOCAB_UNPAD - v0) : 0;
        if (n_valid > 0) {
            build_vhead_spherical_kmeans(out_t.data + static_cast<size_t>(v0) * rb, rb,
                                         n_out, n_valid, N_EMB, target_k,
                                         0x494E4B32u + static_cast<uint32_t>(c) * 1009u,
                                         out_cards[static_cast<size_t>(c)]);
        }
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    try_save_vhead_cache(cache_path, target_k, out_cards);
    std::fprintf(stderr, "ink: VHead6p2 clusters built in %.2f s (%d clusters/card%s%s)\n",
                 s, out_cards[0].n_clusters,
                 cache_path.empty() ? "" : ", cached -> ",
                 cache_path.empty() ? "" : cache_path.c_str());
}

}  // namespace

InklingModel::InklingModel(const std::string& gguf_path, const ModelOpts& opts) : g_(gguf_path) {
    // Validate architecture metadata
    const std::string arch = g_.s("general.architecture");
    if (arch != "inkling2_loop")
        throw std::runtime_error("model: expected general.architecture='inkling2_loop', got '" + arch + "'");
    if (g_.i("inkling2_loop.embedding_length") != N_EMB ||
        g_.i("inkling2_loop.block_count") != N_PHYS ||
        g_.i("inkling2_loop.expert_count") != N_EXP ||
        g_.i("inkling2_loop.expert_used_count") != TOP_K ||
        g_.i("inkling2_loop.expert_feed_forward_length") != FF_EXP ||
        g_.i("inkling2_loop.loop.start") != LOOP_START ||
        g_.i("inkling2_loop.loop.end") != LOOP_END) {
        throw std::runtime_error("model: GGUF dimensions do not match Inkling-2-Mini geometry");
    }
    const int gguf_loops = (int) g_.i("inkling2_loop.loop.count");
    if (gguf_loops < LOOP_PASSES_MIN || gguf_loops > LOOP_PASSES_MAX) {
        throw std::runtime_error("model: GGUF inkling2_loop.loop.count=" + std::to_string(gguf_loops) +
                                 " out of supported range 1..6");
    }
    int eff_loops = gguf_loops;
    if (opts.loop_passes_override > 0) {
        eff_loops = opts.loop_passes_override;
    } else if (const int env_lp = (int) env_int("INK_LOOP_PASSES", 0); env_lp > 0) {
        eff_loops = env_lp;
    }
    if (eff_loops < LOOP_PASSES_MIN || eff_loops > LOOP_PASSES_MAX) {
        throw std::runtime_error("model: loop_passes=" + std::to_string(eff_loops) +
                                 " out of supported range 1..6");
    }
    hp_.loop_passes = eff_loops;
    std::fprintf(stderr, "ink: loop schedule -> %d pass(es) over blk.%d..%d (%d virtual layers%s)\n",
                 hp_.loop_passes, LOOP_START, LOOP_END - 1, hp_.n_virt(),
                 hp_.loop_passes != gguf_loops ? ", runtime override" : "");

    hp_.rms_eps             = (float) g_.num("inkling2_loop.attention.layer_norm_rms_epsilon");
    hp_.qk_clip             = (float) g_.num("inkling2_loop.attention.qk_clip");
    hp_.rel_clip            = (float) g_.num("inkling2_loop.attention.relative_clip");
    hp_.log_scale_floor     = (int) g_.i("inkling2_loop.attention.log_scale_floor");
    hp_.log_scale_alpha     = (float) g_.num("inkling2_loop.attention.log_scale_alpha");
    hp_.situ_beta           = (float) g_.num("inkling2_loop.activation.situ_beta");
    hp_.situ_linear_beta    = (float) g_.num("inkling2_loop.activation.situ_linear_beta");
    hp_.expert_weights_scale= (float) g_.num("inkling2_loop.expert_weights_scale");
    if (g_.has("inkling2_loop.final_logit_softcapping"))
        hp_.final_logit_softcap = (float) g_.num("inkling2_loop.final_logit_softcapping");
    if (g_.has("tokenizer.ggml.eos_token_id"))
        hp_.eos_token_id = (int) g_.i("tokenizer.ggml.eos_token_id");

    // Host-RAM token embeddings + tok_norm (0 MiB VRAM) + mmap output.weight handle for FP64 tie-breaks
    tok_embd_t_ = &g_.t("token_embd.weight");
    out_w_t_ = &g_.t("output.weight");
    const Tensor& tn = g_.t("token_embd_norm.weight");
    if (tn.type != T_F32 || tn.ne[0] != N_EMB)
        throw std::runtime_error("model: invalid token_embd_norm.weight");
    tok_norm_host_.resize(N_EMB);
    std::memcpy(tok_norm_host_.data(), tn.data, N_EMB * sizeof(float));

    driver_info_ = detect_linux_driver_summary();
    setup_cards_and_rings(opts);
    load_weights(opts);
}

InklingModel::~InklingModel() {
    for (auto& cm : cards_) {
        cudaSetDevice(cm.dev);
        for (void* p : cm.dev_allocs) cudaFree(p);
        for (void* p : cm.host_allocs) cudaFreeHost(p);
        for (auto& s : cm.ecache_slabs) {
            if (!s.base) continue;
            if (s.registered) {
                if (cudaHostUnregister(s.base) != cudaSuccess) (void) cudaGetLastError();
                s.registered = false;
            }
            aligned_free_4k(s.base);
            s.base = nullptr;
            s.bytes = 0;
        }
        cm.ecache_slabs.clear();
    }
}

void InklingModel::embed_token(int token_id, float* out_normed) const {
    if (token_id < 0 || token_id >= N_VOCAB_PAD) token_id = 0;
    const uint8_t* row = tok_embd_t_->data + (size_t) token_id * tok_embd_t_->row_bytes();
    if (tok_embd_t_->type == T_Q8_0) {
        dequant_q8_0_row(row, out_normed, N_EMB);
    } else if (tok_embd_t_->type == T_Q6_K) {
        dequant_q6_k_row(row, out_normed, N_EMB);
    } else if (tok_embd_t_->type == T_Q4_1) {
        dequant_q4_1_row(row, out_normed, N_EMB);
    } else if (tok_embd_t_->type == T_Q4_0) {
        dequant_q4_0_row(row, out_normed, N_EMB);
    } else if (tok_embd_t_->type == T_F32) {
        std::memcpy(out_normed, row, N_EMB * sizeof(float));
    } else {
        throw std::runtime_error("model: unsupported token_embd type");
    }
    // Apply token_embd_norm (RMSNorm)
    double ss = 0.0;
    for (int i = 0; i < N_EMB; ++i) ss += (double) out_normed[i] * (double) out_normed[i];
    const float inv = 1.0f / std::sqrt((float) (ss / (double) N_EMB) + hp_.rms_eps);
    for (int i = 0; i < N_EMB; ++i) out_normed[i] = out_normed[i] * inv * tok_norm_host_[i];
}

double InklingModel::eval_row_dot_f64(const uint8_t* row, uint32_t type, int n, const float* x_f32) {
    if (type == T_Q8_0) {
        const int nb = n / 32;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 34;
            uint16_t d16;
            std::memcpy(&d16, p, 2);
            const double d = (double) f16_to_f32_host(d16);
            const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
            double bs = 0.0;
            for (int j = 0; j < 32; ++j) bs += (double) qs[j] * (double) x_f32[b * 32 + j];
            acc += d * bs;
        }
        return acc;
    }
    if (type == T_F32) {
        const float* w = reinterpret_cast<const float*>(row);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double) w[i] * (double) x_f32[i];
        return acc;
    }
    if (type == T_Q4_1) {
        const int nb = n / 32;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 20;
            uint16_t d16, m16;
            std::memcpy(&d16, p, 2);
            std::memcpy(&m16, p + 2, 2);
            const double d = (double) f16_to_f32_host(d16);
            const double m = (double) f16_to_f32_host(m16);
            const uint8_t* qs = p + 4;
            double ds = 0.0, xs = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = qs[j];
                const double xl = (double) x_f32[b * 32 + j];
                const double xh = (double) x_f32[b * 32 + 16 + j];
                ds += (double) (byte & 0xFu) * xl + (double) (byte >> 4) * xh;
                xs += xl + xh;
            }
            acc += d * ds + m * xs;
        }
        return acc;
    }
    if (type == T_Q4_0) {
        const int nb = n / 32;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t) b * 18;
            uint16_t d16;
            std::memcpy(&d16, p, 2);
            const double d = (double) f16_to_f32_host(d16);
            const uint8_t* qs = p + 2;
            double bs = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = qs[j];
                bs += (double) ((int) (byte & 0xFu) - 8) * (double) x_f32[b * 32 + j];
                bs += (double) ((int) (byte >> 4) - 8) * (double) x_f32[b * 32 + 16 + j];
            }
            acc += d * bs;
        }
        return acc;
    }
    if (type == T_Q6_K) {
        std::vector<float> tmp((size_t) n);
        dequant_q6_k_row(row, tmp.data(), n);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double) tmp[(size_t) i] * (double) x_f32[i];
        return acc;
    }
    throw std::runtime_error("model: eval_row_dot_f64 unsupported tensor type " + std::to_string(type));
}

double InklingModel::lm_head_logit_f64(int token_id, const float* x_f32, float softcap) const {
    if (!out_w_t_ || token_id < 0 || token_id >= N_VOCAB_UNPAD) return -1e30;
    const uint8_t* row = out_w_t_->data + (size_t) token_id * out_w_t_->row_bytes();
    const double dot = eval_row_dot_f64(row, out_w_t_->type, N_EMB, x_f32);
    if (softcap > 0.0f) {
        const double cap = (double) softcap;
        return cap * std::tanh(dot / cap);
    }
    return dot;
}

void InklingModel::setup_cards_and_rings(const ModelOpts& opts) {
    int dev_count = 0;
    ck(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    std::vector<int> devs = opts.devs;
    if (devs.empty()) {
        for (int i = 0; i < NCARD; ++i) devs.push_back(i);
    }
    if ((int) devs.size() != NCARD)
        throw std::runtime_error("model: binary built for INK_NCARD=" + std::to_string(NCARD) +
                                 ", but got " + std::to_string(devs.size()) + " GPUs");

    cards_.resize(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        if (devs[c] < 0 || devs[c] >= dev_count)
            throw std::runtime_error("model: GPU index " + std::to_string(devs[c]) + " out of range");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, devs[c]), "cudaGetDeviceProperties");
        require_pascal_sm61(devs[c], prop.name, prop.major, prop.minor, prop.multiProcessorCount);
        auto& cm = cards_[c];
        cm.dev = devs[c];
        cm.card_idx = c;
        cm.sm_count = prop.multiProcessorCount;
        cm.total_vram = prop.totalGlobalMem;
        cm.gpu_name = prop.name;
        cm.ring.card = c;
        std::fprintf(stderr, "ink: card %d -> GPU %d: %s (sm_%d%d, %d SMs, %zu MiB VRAM)\n",
                     c, cm.dev, cm.gpu_name.c_str(), prop.major, prop.minor, cm.sm_count,
                     cm.total_vram >> 20);
    }

    if constexpr (NCARD == 1) {
        transport_ = RingTransport::NONE;
        cards_[0].ring.transport = RingTransport::NONE;
        std::fprintf(stderr, "ink: single-card sm_61 mode (NCARD=1, zero ring overhead)\n");
        return;
    }

    // Multi-GPU: allocate tiny (< 4 MiB) ring buffers FIRST before any weights so 256 MiB BAR1 works!
    const std::string mode = opts.p2p_mode.empty() ? env_str("INK_P2P_MODE", "auto") : opts.p2p_mode;
    bool try_bar1 = (mode == "auto" || mode == "bar1");
    bool bar1_ok = false;

    if (try_bar1) {
        bool all_can = true;
        for (int a = 0; a < NCARD && all_can; ++a) {
            for (int b = 0; b < NCARD && all_can; ++b) {
                if (a == b) continue;
                int can = 0;
                ck(cudaDeviceCanAccessPeer(&can, devs[a], devs[b]), "cudaDeviceCanAccessPeer");
                if (!can) {
                    all_can = false;
                    std::fprintf(stderr, "ink: WARNING: GPU %d <-> GPU %d cudaDeviceCanAccessPeer=0\n",
                                 devs[a], devs[b]);
                }
            }
        }
        if (all_can) {
            for (int a = 0; a < NCARD; ++a) {
                ck(cudaSetDevice(devs[a]), "cudaSetDevice");
                for (int b = 0; b < NCARD; ++b) {
                    if (a == b) continue;
                    const cudaError_t e = cudaDeviceEnablePeerAccess(devs[b], 0);
                    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
                        ck(e, "cudaDeviceEnablePeerAccess");
                    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                }
            }
            // Early-allocate BAR1 ring buffers (< 4 MiB per card)
            std::vector<RingBuf> cand(NCARD);
            std::vector<std::vector<void*>> tmp_allocs(NCARD);
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(devs[c]), "cudaSetDevice");
                auto dmalloc = [&](size_t bytes) -> unsigned long long* {
                    void* p = nullptr;
                    ck(cudaMalloc(&p, bytes), "cudaMalloc ring");
                    ck(cudaMemset(p, 0, bytes), "cudaMemset ring");
                    tmp_allocs[c].push_back(p);
                    return reinterpret_cast<unsigned long long*>(p);
                };
                cand[c].card = c;
                cand[c].transport = RingTransport::BAR1_P2P;
                cand[c].in     = dmalloc(r3_in_words() * sizeof(unsigned long long));
                cand[c].ag     = dmalloc(r3_ag_words() * sizeof(unsigned long long));
                cand[c].f32_in = dmalloc(rf32_in_words() * sizeof(unsigned long long));
                cand[c].f32_ag = dmalloc(rf32_ag_words() * sizeof(unsigned long long));
                void* ep = nullptr;
                ck(cudaMalloc(&ep, sizeof(unsigned)), "cudaMalloc ring err");
                ck(cudaMemset(ep, 0, sizeof(unsigned)), "cudaMemset ring err");
                tmp_allocs[c].push_back(ep);
                cand[c].err = reinterpret_cast<unsigned*>(ep);
            }
            for (int c = 0; c < NCARD; ++c) {
                const int nxt = (c + 1) % NCARD;
                cand[c].next_in     = cand[nxt].in;
                cand[c].next_ag     = cand[nxt].ag;
                cand[c].f32_next_in = cand[nxt].f32_in;
                cand[c].f32_next_ag = cand[nxt].f32_ag;
            }
            const PeerProbeResult pr = probe_ring_buffers(devs, cand, RingTransport::BAR1_P2P);
            if (pr.ok) {
                bar1_ok = true;
                transport_ = RingTransport::BAR1_P2P;
                for (int c = 0; c < NCARD; ++c) {
                    cards_[c].ring = cand[c];
                    cards_[c].dev_allocs.insert(cards_[c].dev_allocs.end(),
                                                tmp_allocs[c].begin(), tmp_allocs[c].end());
                }
                std::fprintf(stderr, "ink: ring transport locked -> %s [driver: %s]\n",
                             pr.detail.c_str(), driver_info_.c_str());
            } else {
                std::fprintf(stderr, "ink: WARNING: BAR1 P2P probe failed (%s)\n", pr.detail.c_str());
                for (int c = 0; c < NCARD; ++c) {
                    cudaSetDevice(devs[c]);
                    for (void* p : tmp_allocs[c]) cudaFree(p);
                }
            }
        }
    }

    if (!bar1_ok) {
        const std::string hint = pascal_driver_hint(true, cards_[0].gpu_name);
        std::fprintf(stderr, "ink: %s\n", hint.c_str());
        if (mode == "bar1") {
            throw std::runtime_error("ink: INK_P2P_MODE=bar1 requested, but BAR1 P2P is unavailable. " + hint);
        }
        // Fallback: Pinned-Host UVA Ring (works on stock drivers without crashing)
        std::vector<RingBuf> host_rings(NCARD);
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(devs[c]), "cudaSetDevice");
            auto hmalloc = [&](size_t bytes) -> unsigned long long* {
                void* p = nullptr;
                ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc ring");
                std::memset(p, 0, bytes);
                cards_[c].host_allocs.push_back(p);
                return reinterpret_cast<unsigned long long*>(p);
            };
            host_rings[c].card = c;
            host_rings[c].transport = RingTransport::HOST_UVA;
            host_rings[c].in     = hmalloc(r3_in_words() * sizeof(unsigned long long));
            host_rings[c].ag     = hmalloc(r3_ag_words() * sizeof(unsigned long long));
            host_rings[c].f32_in = hmalloc(rf32_in_words() * sizeof(unsigned long long));
            host_rings[c].f32_ag = hmalloc(rf32_ag_words() * sizeof(unsigned long long));
            void* ep = dev_alloc(cards_[c], sizeof(unsigned));
            ck(cudaMemset(ep, 0, sizeof(unsigned)), "cudaMemset ring err");
            host_rings[c].err = reinterpret_cast<unsigned*>(ep);
        }
        for (int c = 0; c < NCARD; ++c) {
            const int nxt = (c + 1) % NCARD;
            host_rings[c].next_in     = host_rings[nxt].in;
            host_rings[c].next_ag     = host_rings[nxt].ag;
            host_rings[c].f32_next_in = host_rings[nxt].f32_in;
            host_rings[c].f32_next_ag = host_rings[nxt].f32_ag;
        }
        const PeerProbeResult pr = probe_ring_buffers(devs, host_rings, RingTransport::HOST_UVA);
        if (!pr.ok) {
            throw std::runtime_error("ink: Pinned-Host UVA ring probe failed (" + pr.detail + "). " + hint);
        }
        transport_ = RingTransport::HOST_UVA;
        for (int c = 0; c < NCARD; ++c) cards_[c].ring = host_rings[c];
        std::fprintf(stderr, "ink: ring transport fallback -> %s\n", pr.detail.c_str());
    }
}

void InklingModel::load_weights(const ModelOpts& opts) {
    // Load optional route frequency profile [24][128] uint32 for ExpertCache hot ordering
    std::vector<uint32_t> route_prio(N_PHYS * N_EXP, 0);
    if (!opts.route_profile_path.empty()) {
        std::ifstream rf(opts.route_profile_path, std::ios::binary);
        if (rf) {
            rf.read(reinterpret_cast<char*>(route_prio.data()),
                    (std::streamsize) (route_prio.size() * sizeof(uint32_t)));
        }
    }

    // Decide lossless 6+2 LM head mode (default ON on Q8_0 output.weight; INK_VHEAD_6P2=0 falls back to Q8S)
    const Tensor& out_t = g_.t("output.weight");
    const bool want_6p2 = (opts.vhead_6p2 >= 0) ? (opts.vhead_6p2 != 0) : env_flag("INK_VHEAD_6P2", true);
    const bool use_6p2 = want_6p2 && (out_t.type == T_Q8_0) && ((N_EMB & 255) == 0);
    const bool want_clusters = use_6p2 &&
        (opts.vhead_clusters || env_flag("INK_VHEAD_CLUSTERS", false) || env_int("INK_DS_FASTHEAD", 0) > 0);
    const int target_clusters = std::max(1, opts.vhead_n_clusters);
    std::vector<VHeadClusterSlice> card_clusters;
    if (want_clusters) {
        load_or_build_vhead_clusters(out_t, target_clusters, card_clusters);
    }
    std::fprintf(stderr, "ink: lm_head mode -> %s%s%s\n",
                 use_6p2 ? "VHead6p2 lossless 6+2 split-plane (0 MiB extra weight VRAM)" : "dense ",
                 use_6p2 ? "" : type_info(out_t.type).name,
                 want_clusters ? " + spherical k-means clusters" : "");

    // Parallel load per card (non-MoE weights first so we measure exact free VRAM before ExpertCache!)
    std::vector<std::exception_ptr> errs(NCARD, nullptr);
    std::vector<std::thread> ths;
    const int pack_thr_per_card = std::max(1, 12 / NCARD);
    for (int c = 0; c < NCARD; ++c) {
        ths.emplace_back([&, c]() {
            try {
                auto& cm = cards_[c];
                ck(cudaSetDevice(cm.dev), "cudaSetDevice");

                // Output & global norms
                cm.tok_norm         = upload_f32_tensor(cm, g_.t("token_embd_norm.weight"));
                cm.output_norm      = upload_f32_tensor(cm, g_.t("output_norm.weight"));
                cm.output_res_query = upload_f32_tensor(cm, g_.t("output_res_query.weight"));

                // Sharded LM head (output.weight: [N_EMB, N_VOCAB_PAD])
                cm.vocab0  = vocab_lo(NCARD, c);
                cm.vocab1  = vocab_hi(NCARD, c);
                cm.n_vocab = cm.vocab1 - cm.vocab0;
                if (use_6p2) {
                    const VHeadClusterSlice* cs = want_clusters ? &card_clusters[static_cast<size_t>(c)] : nullptr;
                    upload_vhead_6p2(cm, out_t, cs, pack_thr_per_card);
                } else {
                    cm.lm_head = upload_dense_slice(cm, out_t, cm.vocab0, cm.vocab1, 0, N_EMB);
                }

                // Looped core controllers (phys layers 6..17, replicated)
                cm.loop_ctrls.resize(LOOP_CORE_LEN);
                const char* ctrl_names[LOOP_CTRL_N] = {"q", "k", "v", "ffn"};
                for (int li = 0; li < LOOP_CORE_LEN; ++li) {
                    const int ip = LOOP_START + li;
                    auto& lc = cm.loop_ctrls[li];
                    lc.msg_query = upload_f32_tensor(cm, g_.t(layer_name(ip, "loop_msg_query.weight")));
                    for (int k = 0; k < LOOP_CTRL_N; ++k) {
                        const std::string pfx = "blk." + std::to_string(ip) + ".loop_" + ctrl_names[k] + "_ctrl_";
                        lc.ctrl_down[k]   = upload_dense_slice(cm, g_.t(pfx + "down.weight"),   0, LOOP_GATE_RANK, 0, 2 * N_EMB);
                        lc.ctrl_gain[k]   = upload_dense_slice(cm, g_.t(pfx + "gain.weight"),   0, N_EMB, 0, LOOP_GATE_RANK);
                        lc.ctrl_forget[k] = upload_dense_slice(cm, g_.t(pfx + "forget.weight"), 0, N_EMB, 0, LOOP_GATE_RANK);
                    }
                }

                // 24 physical layers: attention, norms, convs, routers
                cm.layers.resize(N_PHYS);
                const int qh0 = c * NQ_CARD;
                const int kvh0 = c * NKV_CARD;
                const int ff0_c = ff_lo(NCARD, c);
                const int ff1_c = ff_hi(NCARD, c);
                const int ffs_c = ff1_c - ff0_c;

                for (int ip = 0; ip < N_PHYS; ++ip) {
                    auto& L = cm.layers[ip];
                    L.is_swa = is_swa_phys(ip);
                    L.ff0 = ff0_c; L.ff1 = ff1_c; L.ffs = ffs_c;

                    if (L.is_swa) {
                        L.attn_norm = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_norm.weight")));
                    } else {
                        L.attn_q_inp_norm = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_q_inp_norm.weight")));
                        L.attn_k_inp_norm = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_k_inp_norm.weight")));
                        L.attn_v_inp_norm = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_v_inp_norm.weight")));
                        L.attn_k_conv_proj = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_k_conv_proj.weight")),
                                                                kvh0 * SCONV_K, (kvh0 + NKV_CARD) * SCONV_K, 0, N_EMB);
                        L.attn_v_conv_proj = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_v_conv_proj.weight")),
                                                                kvh0 * SCONV_K, (kvh0 + NKV_CARD) * SCONV_K, 0, N_EMB);
                    }
                    L.ffn_norm = upload_f32_tensor(cm, g_.t(layer_name(ip, "ffn_norm.weight")));
                    if (ip > 0) {
                        L.attn_res_query = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_res_query.weight")));
                    }
                    L.ffn_res_query = upload_f32_tensor(cm, g_.t(layer_name(ip, "ffn_res_query.weight")));

                    // Head-sharded attention weights
                    L.wq        = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_q.weight")),    qh0 * HD, (qh0 + NQ_CARD) * HD, 0, N_EMB);
                    L.wk        = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_k.weight")),    kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wv        = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_v.weight")),    kvh0 * HD, (kvh0 + NKV_CARD) * HD, 0, N_EMB);
                    L.wo        = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_output.weight")), 0, N_EMB, qh0 * HD, (qh0 + NQ_CARD) * HD);
                    L.wqkv_gate = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_gate.weight")), qh0 * HD, (qh0 + NQ_CARD) * HD, 0, N_EMB);
                    L.attn_rel  = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_rel.weight")),  qh0 * D_REL, (qh0 + NQ_CARD) * D_REL, 0, N_EMB);
                    L.attn_sink_proj = upload_dense_slice(cm, g_.t(layer_name(ip, "attn_sink_proj.weight")), qh0, qh0 + NQ_CARD, 0, N_EMB);

                    L.attn_q_clip   = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_q_clip.weight")), (size_t) qh0 * HD, (size_t) NQ_CARD * HD);
                    L.attn_rel_clip = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_rel_clip.weight")), (size_t) qh0 * D_REL, (size_t) NQ_CARD * D_REL);
                    L.attn_rel_bias = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_rel_bias.weight")));

                    L.attn_k_conv    = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_k_conv.weight")), (size_t) kvh0 * HD * SCONV_K, (size_t) KV_DIM_CARD * SCONV_K);
                    L.attn_v_conv    = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_v_conv.weight")), (size_t) kvh0 * HD * SCONV_K, (size_t) KV_DIM_CARD * SCONV_K);
                    L.attn_post_conv = upload_f32_tensor(cm, g_.t(layer_name(ip, "attn_post_conv.weight")));
                    L.ffn_post_conv  = upload_f32_tensor(cm, g_.t(layer_name(ip, "ffn_post_conv.weight")));

                    L.router = upload_f32_tensor(cm, g_.t(layer_name(ip, "ffn_gate_inp.weight")));
                    if (const Tensor* eb = g_.find(layer_name(ip, "exp_probs_b.bias"))) {
                        L.exp_probs_b = upload_f32_tensor(cm, *eb);
                    }
                }
            } catch (...) {
                errs[c] = std::current_exception();
            }
        });
    }
    for (auto& th : ths) th.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);

    // Measure minimum free VRAM across cards after non-MoE weights to decide 100% VRAM vs CLOCK ExpertCache
    size_t min_avail_moe = SIZE_MAX;
    size_t total_moe_bytes_max = 0;
    size_t max_slot_bytes = 0;
    size_t max_gu_bytes = 0;

    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards_[c].dev), "cudaSetDevice");
        size_t free_b = 0, tot_b = 0;
        ck(cudaMemGetInfo(&free_b, &tot_b), "cudaMemGetInfo");
        const size_t res_mib = (c == 1 && NCARD > 1) ? (size_t) std::max(opts.gpu_reserve_mib, opts.gpu1_reserve_mib)
                                                     : (size_t) opts.gpu_reserve_mib;
        const size_t res_b = res_mib << 20;
        const size_t avail = (free_b > res_b) ? (free_b - res_b) : 0;
        min_avail_moe = std::min(min_avail_moe, avail);

        size_t card_moe = 0;
        const int ffs_c = ff_hi(NCARD, c) - ff_lo(NCARD, c);
        for (int ip = 0; ip < N_PHYS; ++ip) {
            const size_t gub = pack_expert_gu_bytes(g_.t(layer_name(ip, "ffn_gate_up_exps.weight")).type, ffs_c);
            const size_t dnb = pack_expert_dn_bytes(g_.t(layer_name(ip, "ffn_down_exps.weight")).type, ffs_c);
            card_moe += (size_t) N_EXP * (gub + dnb);
            max_gu_bytes = std::max(max_gu_bytes, gub);
            max_slot_bytes = std::max<size_t>(max_slot_bytes, (size_t) (((gub + 255) & ~size_t(255)) + ((dnb + 255) & ~size_t(255))));
        }
        total_moe_bytes_max = std::max(total_moe_bytes_max, card_moe);
    }

    bool use_ecache = false;
    int ecache_slots = N_PHYS * N_EXP;
    if (opts.expert_ram_gib > 0.0) {
        use_ecache = true;
        const size_t ram_shift = (size_t) (opts.expert_ram_gib * (1024.0 * 1024.0 * 1024.0)) / (size_t) NCARD;
        const size_t vram_budget = (total_moe_bytes_max > ram_shift) ? std::min(min_avail_moe, total_moe_bytes_max - ram_shift) : 0;
        ecache_slots = std::max(N_PHYS * TOP_K, (int) (vram_budget / max_slot_bytes));
    } else if (total_moe_bytes_max > min_avail_moe) {
        use_ecache = true;
        ecache_slots = std::max(N_PHYS * TOP_K, (int) (min_avail_moe / max_slot_bytes));
    }
    ecache_slots = std::min(ecache_slots, N_PHYS * N_EXP);

    if (!use_ecache) {
        std::fprintf(stderr, "ink: MoE residency -> 100%% VRAM (%.2f GiB/card, min free headroom >= %.2f GiB)\n",
                     (double) total_moe_bytes_max / (1024.0 * 1024.0 * 1024.0),
                     (double) (min_avail_moe - total_moe_bytes_max) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::fprintf(stderr, "ink: MoE residency -> CLOCK ExpertCache (%d / %d hot slots = %.1f%% VRAM, %.2f GiB/card)\n",
                     ecache_slots, N_PHYS * N_EXP, 100.0 * (double) ecache_slots / (double) (N_PHYS * N_EXP),
                     (double) ((size_t) ecache_slots * max_slot_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    // Build global hotness order for ExpertCache pre-fill:
    // weight looped-core layers [6..17] by loop_passes (default 3x = 75% of virtual depth).
    std::vector<int> exp_order(N_PHYS * N_EXP);
    std::iota(exp_order.begin(), exp_order.end(), 0);
    std::stable_sort(exp_order.begin(), exp_order.end(), [&](int a, int b) {
        const uint64_t sa = ecache_priority_score(a / N_EXP, route_prio[a], hp_.loop_passes);
        const uint64_t sb = ecache_priority_score(b / N_EXP, route_prio[b], hp_.loop_passes);
        return sa > sb;
    });

    // Load MoE weights per card in parallel
    std::fill(errs.begin(), errs.end(), nullptr);
    ths.clear();
    for (int c = 0; c < NCARD; ++c) {
        ths.emplace_back([&, c]() {
            try {
                auto& cm = cards_[c];
                ck(cudaSetDevice(cm.dev), "cudaSetDevice");
                const int ff0_c = ff_lo(NCARD, c);
                const int ffs_c = ff_hi(NCARD, c) - ff0_c;
                const size_t dn_off_aligned = (max_gu_bytes + 255) & ~255ull;

                if (!use_ecache) {
                    cm.uses_ecache = false;
                    // Reusable page-aligned pinned host staging buffer + async H2D DMA stream
                    size_t max_stage_bytes = 0;
                    for (int ip = 0; ip < N_PHYS; ++ip) {
                        const size_t gub = pack_expert_gu_bytes(g_.t(layer_name(ip, "ffn_gate_up_exps.weight")).type, ffs_c);
                        const size_t dnb = pack_expert_dn_bytes(g_.t(layer_name(ip, "ffn_down_exps.weight")).type, ffs_c);
                        max_stage_bytes = std::max(max_stage_bytes, (size_t) N_EXP * std::max(gub, dnb));
                    }
                    const size_t stage_alloc = (max_stage_bytes + 4095ull) & ~4095ull;
                    uint8_t* h_stage_gu = nullptr;
                    uint8_t* h_stage_dn = nullptr;
                    bool gu_pinned = false, dn_pinned = false;
                    auto alloc_stage = [&](uint8_t*& ptr, bool& pinned) {
                        if (stage_alloc == 0) return;
                        void* p = aligned_alloc_4k(stage_alloc);
                        if (p) {
                            ptr = reinterpret_cast<uint8_t*>(p);
                            if (can_safely_pin_host_bytes((uint64_t) stage_alloc * (uint64_t) (2 * NCARD)) &&
                                cudaHostRegister(ptr, stage_alloc, cudaHostRegisterDefault) == cudaSuccess) {
                                pinned = true;
                            } else {
                                (void) cudaGetLastError();
                            }
                        }
                    };
                    alloc_stage(h_stage_gu, gu_pinned);
                    alloc_stage(h_stage_dn, dn_pinned);
                    cudaStream_t upload_st = nullptr;
                    ck(cudaStreamCreateWithFlags(&upload_st, cudaStreamNonBlocking), "create moe upload stream");

                    auto cleanup_stage = [&]() {
                        if (upload_st) {
                            (void) cudaStreamSynchronize(upload_st);
                            (void) cudaStreamDestroy(upload_st);
                            upload_st = nullptr;
                        }
                        if (h_stage_gu) {
                            if (gu_pinned) { (void) cudaHostUnregister(h_stage_gu); (void) cudaGetLastError(); }
                            aligned_free_4k(h_stage_gu);
                            h_stage_gu = nullptr;
                        }
                        if (h_stage_dn) {
                            if (dn_pinned) { (void) cudaHostUnregister(h_stage_dn); (void) cudaGetLastError(); }
                            aligned_free_4k(h_stage_dn);
                            h_stage_dn = nullptr;
                        }
                    };
                    try {
                        std::vector<uint8_t> fb_gu, fb_dn;
                        for (int ip = 0; ip < N_PHYS; ++ip) {
                            auto& L = cm.layers[ip];
                            const Tensor& t_gu = g_.t(layer_name(ip, "ffn_gate_up_exps.weight"));
                            const Tensor& t_dn = g_.t(layer_name(ip, "ffn_down_exps.weight"));
                            const size_t gub = pack_expert_gu_bytes(t_gu.type, ffs_c);
                            const size_t dnb = pack_expert_dn_bytes(t_dn.type, ffs_c);
                            const size_t gu_tot = (size_t) N_EXP * gub;
                            const size_t dn_tot = (size_t) N_EXP * dnb;
                            // Wait for prior layer's async H2D DMA before refilling the reusable pinned staging buffers
                            if (ip > 0) ck(cudaStreamSynchronize(upload_st), "sync prior moe upload");
                            uint8_t* gu_buf = h_stage_gu;
                            uint8_t* dn_buf = h_stage_dn;
                            if (!gu_buf) { fb_gu.resize(gu_tot); gu_buf = fb_gu.data(); }
                            if (!dn_buf) { fb_dn.resize(dn_tot); dn_buf = fb_dn.data(); }
                            {
                                constexpr int NW = 4;
                                std::vector<std::thread> pw;
                                pw.reserve(NW);
                                for (int w = 0; w < NW; ++w) {
                                    const int e0 = (w * N_EXP) / NW;
                                    const int e1 = ((w + 1) * N_EXP) / NW;
                                    pw.emplace_back([&, e0, e1]() {
                                        for (int e = e0; e < e1; ++e) {
                                            pack_expert_gu(t_gu, e, ff0_c, ffs_c, gu_buf + (size_t) e * gub);
                                            pack_expert_dn(t_dn, e, ff0_c, ffs_c, dn_buf + (size_t) e * dnb);
                                        }
                                    });
                                }
                                for (auto& wt : pw) wt.join();
                            }
                            L.gate_up_exps.type = t_gu.type;
                            L.gate_up_exps.n_in = N_EMB;
                            L.gate_up_exps.n_out = 2 * ffs_c;
                            L.gate_up_exps.row_bytes = t_gu.row_bytes();
                            L.gate_up_exps.exp_stride = gub;
                            L.gate_up_exps.split_packed = (t_gu.type == T_Q8_0 || t_gu.type == T_Q4_0 || t_gu.type == T_Q4_1);
                            L.gate_up_exps.p = dev_alloc(cm, gu_tot);
                            ck(cudaMemcpyAsync(L.gate_up_exps.p, gu_buf, gu_tot, cudaMemcpyHostToDevice, upload_st), "upload gu_exps");

                            L.down_exps.type = t_dn.type;
                            L.down_exps.n_in = ffs_c;
                            L.down_exps.n_out = N_EMB;
                            L.down_exps.row_bytes = t_dn.row_bytes();
                            L.down_exps.exp_stride = dnb;
                            L.down_exps.split_packed = true;
                            L.down_exps.p = dev_alloc(cm, dn_tot);
                            ck(cudaMemcpyAsync(L.down_exps.p, dn_buf, dn_tot, cudaMemcpyHostToDevice, upload_st), "upload dn_exps");
                        }
                        ck(cudaStreamSynchronize(upload_st), "sync final moe upload");
                    } catch (...) {
                        cleanup_stage();
                        throw;
                    }
                    cleanup_stage();
                } else {
                    cm.uses_ecache = true;
                    auto& ec = cm.ecache;
                    ec.n_slots = ecache_slots;
                    ec.slot_bytes = max_slot_bytes;
                    ec.dn_off = dn_off_aligned;
                    const size_t total_exps = N_PHYS * N_EXP;

                    // Multi-slab page-aligned bulk-pinned UVA host backing (up to 8 slabs, ~1.5 GiB target/slab)
                    // Avoids single giant contiguous cudaHostAlloc OOM on fragmented/smaller RAM hosts while
                    // preserving unified UVA pointers for k_moe_ecache_update and enabling coalesced H2D DMA.
                    const size_t total_backing_bytes = total_exps * max_slot_bytes;
                    uint64_t mem_avail = 0, mem_reserve = 0;
                    if (!can_safely_pin_host_bytes((uint64_t) total_backing_bytes * (uint64_t) NCARD,
                                                   &mem_avail, &mem_reserve)) {
                        char ebuf[320];
                        std::snprintf(ebuf, sizeof ebuf,
                                      "model: refusing to pin %.2f GiB ExpertCache host slabs "
                                      "(MemAvailable=%.2f GiB, OS reserve=%.2f GiB; free host RAM, "
                                      "use smaller quant/more VRAM, or override INK_PIN_RESERVE_GIB)",
                                      (double) ((uint64_t) total_backing_bytes * (uint64_t) NCARD) / (1024.0 * 1024.0 * 1024.0),
                                      (double) mem_avail / (1024.0 * 1024.0 * 1024.0),
                                      (double) mem_reserve / (1024.0 * 1024.0 * 1024.0));
                        throw std::runtime_error(ebuf);
                    }
                    constexpr size_t kSlabTarget = size_t(3) << 29;  // 1.5 GiB
                    const int n_slabs = std::clamp<int>(
                        (int) ((total_backing_bytes + kSlabTarget - 1) / kSlabTarget), 1, 8);
                    const size_t exps_per_slab = (total_exps + (size_t) n_slabs - 1) / (size_t) n_slabs;
                    std::vector<uint8_t*> slot_ptrs(total_exps, nullptr);
                    cm.ecache_slabs.reserve((size_t) n_slabs);
                    size_t pinned_total = 0;
                    for (int si = 0; si < n_slabs; ++si) {
                        const size_t i0 = (size_t) si * exps_per_slab;
                        if (i0 >= total_exps) break;
                        const size_t i1 = std::min(total_exps, i0 + exps_per_slab);
                        const size_t slab_bytes = ((i1 - i0) * max_slot_bytes + 4095ull) & ~4095ull;
                        void* p = aligned_alloc_4k(slab_bytes);
                        if (!p) {
                            throw std::runtime_error("aligned_alloc_4k failed for ExpertCache bulk-pin slab");
                        }
                        PinnedSlab slab{};
                        slab.base = reinterpret_cast<uint8_t*>(p);
                        slab.bytes = slab_bytes;
                        const cudaError_t reg = cudaHostRegister(
                            slab.base, slab.bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
                        if (reg != cudaSuccess) {
                            aligned_free_4k(slab.base);
                            // Atomic rollback of any earlier slabs registered on this card
                            for (auto& prev : cm.ecache_slabs) {
                                if (prev.registered) { (void) cudaHostUnregister(prev.base); (void) cudaGetLastError(); }
                                aligned_free_4k(prev.base);
                            }
                            cm.ecache_slabs.clear();
                            ck(reg, "cudaHostRegister ecache slab");
                        }
                        slab.registered = true;
                        cm.ecache_slabs.push_back(slab);
                        pinned_total += slab.bytes;
                        for (size_t idx = i0; idx < i1; ++idx) {
                            slot_ptrs[idx] = slab.base + (idx - i0) * max_slot_bytes;
                        }
                    }

                    std::vector<const char*> h_gu_ptrs(total_exps);
                    std::vector<const char*> h_dn_ptrs(total_exps);
                    for (int ip = 0; ip < N_PHYS; ++ip) {
                        const Tensor& t_gu = g_.t(layer_name(ip, "ffn_gate_up_exps.weight"));
                        const Tensor& t_dn = g_.t(layer_name(ip, "ffn_down_exps.weight"));
                        constexpr int NW = 4;
                        std::vector<std::thread> pw;
                        pw.reserve(NW);
                        for (int w = 0; w < NW; ++w) {
                            const int e0 = (w * N_EXP) / NW;
                            const int e1 = ((w + 1) * N_EXP) / NW;
                            pw.emplace_back([&, e0, e1]() {
                                for (int e = e0; e < e1; ++e) {
                                    const size_t idx = (size_t) ip * N_EXP + (size_t) e;
                                    uint8_t* slot_h = slot_ptrs[idx];
                                    pack_expert_gu(t_gu, e, ff0_c, ffs_c, slot_h);
                                    pack_expert_dn(t_dn, e, ff0_c, ffs_c, slot_h + dn_off_aligned);
                                    h_gu_ptrs[idx] = reinterpret_cast<const char*>(slot_h);
                                    h_dn_ptrs[idx] = reinterpret_cast<const char*>(slot_h + dn_off_aligned);
                                }
                            });
                        }
                        for (auto& wt : pw) wt.join();
                    }

                    ec.vram_pool = reinterpret_cast<char*>(dev_alloc(cm, (size_t) ecache_slots * max_slot_bytes));
                    std::vector<const char*> ep_gu_h = h_gu_ptrs;
                    std::vector<const char*> ep_dn_h = h_dn_ptrs;
                    std::vector<int> slot_of_h(total_exps, -1);
                    std::vector<int> owner_h((size_t) ecache_slots, -1);
                    std::vector<unsigned char> ref_h((size_t) ecache_slots, 0);

                    // Sort hottest ecache_slots by ascending slab address so contiguous runs coalesce into
                    // minimal async H2D DMA bursts instead of ecache_slots individual synchronous cudaMemcpy calls.
                    std::vector<int> hot_ids(exp_order.begin(), exp_order.begin() + ecache_slots);
                    std::sort(hot_ids.begin(), hot_ids.end(), [&](int a, int b) {
                        return reinterpret_cast<uintptr_t>(slot_ptrs[(size_t) a]) <
                               reinterpret_cast<uintptr_t>(slot_ptrs[(size_t) b]);
                    });

                    cudaStream_t upload_st = nullptr;
                    ck(cudaStreamCreateWithFlags(&upload_st, cudaStreamNonBlocking), "create ecache upload stream");
                    int n_dma_bursts = 0;
                    try {
                        int s = 0;
                        while (s < ecache_slots) {
                            const int run_s0 = s;
                            const uint8_t* run_src = slot_ptrs[(size_t) hot_ids[s]];
                            int run_len = 1;
                            while (s + run_len < ecache_slots &&
                                   slot_ptrs[(size_t) hot_ids[s + run_len]] ==
                                       run_src + (size_t) run_len * max_slot_bytes) {
                                ++run_len;
                            }
                            char* dst_v = ec.vram_pool + (size_t) run_s0 * max_slot_bytes;
                            ck(cudaMemcpyAsync(dst_v, run_src, (size_t) run_len * max_slot_bytes,
                                               cudaMemcpyHostToDevice, upload_st),
                               "prefill ecache coalesced DMA");
                            ++n_dma_bursts;
                            for (int k = 0; k < run_len; ++k) {
                                const int slot_i = run_s0 + k;
                                const int idx = hot_ids[slot_i];
                                char* sv = ec.vram_pool + (size_t) slot_i * max_slot_bytes;
                                ep_gu_h[idx] = sv;
                                ep_dn_h[idx] = sv + dn_off_aligned;
                                slot_of_h[idx] = slot_i;
                                owner_h[slot_i] = idx;
                                const int ip_i = idx / N_EXP;
                                const unsigned char core_ref = (unsigned char) std::min(3, std::max(1, hp_.loop_passes));
                                ref_h[slot_i] = (ip_i >= LOOP_START && ip_i < LOOP_END) ? core_ref : 1u;
                            }
                            s += run_len;
                        }
                        ck(cudaStreamSynchronize(upload_st), "sync ecache prefill DMA");
                    } catch (...) {
                        (void) cudaStreamDestroy(upload_st);
                        throw;
                    }
                    ck(cudaStreamDestroy(upload_st), "destroy ecache upload stream");
                    if (c == 0) {
                        std::fprintf(stderr,
                                     "ink: ExpertCache bulk-pin -> %zu slab(s) (%.2f GiB/card), "
                                     "prefill coalesced %d slots into %d H2D DMA burst(s)\n",
                                     cm.ecache_slabs.size(),
                                     (double) pinned_total / (1024.0 * 1024.0 * 1024.0),
                                     ecache_slots, n_dma_bursts);
                    }

                    ec.ep_gu   = reinterpret_cast<const char**>(dev_alloc(cm, total_exps * sizeof(char*)));
                    ec.ep_dn   = reinterpret_cast<const char**>(dev_alloc(cm, total_exps * sizeof(char*)));
                    ec.host_gu = reinterpret_cast<const char* const*>(dev_alloc(cm, total_exps * sizeof(char*)));
                    ec.host_dn = reinterpret_cast<const char* const*>(dev_alloc(cm, total_exps * sizeof(char*)));
                    ec.slot_of = reinterpret_cast<int*>(dev_alloc(cm, total_exps * sizeof(int)));
                    ec.owner   = reinterpret_cast<int*>(dev_alloc(cm, (size_t) ecache_slots * sizeof(int)));
                    ec.ref       = reinterpret_cast<unsigned char*>(dev_alloc(cm, (size_t) ecache_slots));
                    ec.hand      = reinterpret_cast<int*>(dev_alloc(cm, sizeof(int)));
                    ec.miss_idx  = reinterpret_cast<int*>(dev_alloc(cm, (size_t) N_EXP * sizeof(int)));
                    ec.miss_slot = reinterpret_cast<int*>(dev_alloc(cm, (size_t) N_EXP * sizeof(int)));
                    ec.miss_cnt  = reinterpret_cast<int*>(dev_alloc(cm, sizeof(int)));

                    ck(cudaMemcpy(ec.ep_gu, ep_gu_h.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec ep_gu");
                    ck(cudaMemcpy(ec.ep_dn, ep_dn_h.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec ep_dn");
                    ck(cudaMemcpy(const_cast<const char**>(ec.host_gu), h_gu_ptrs.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec host_gu");
                    ck(cudaMemcpy(const_cast<const char**>(ec.host_dn), h_dn_ptrs.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec host_dn");
                    ck(cudaMemcpy(ec.slot_of, slot_of_h.data(), total_exps * sizeof(int), cudaMemcpyHostToDevice), "ec slot_of");
                    ck(cudaMemcpy(ec.owner, owner_h.data(), (size_t) ecache_slots * sizeof(int), cudaMemcpyHostToDevice), "ec owner");
                    ck(cudaMemcpy(ec.ref, ref_h.data(), (size_t) ecache_slots, cudaMemcpyHostToDevice), "ec ref");
                    ck(cudaMemset(ec.hand, 0, sizeof(int)), "ec hand");
                    ck(cudaMemset(ec.miss_cnt, 0, sizeof(int)), "ec miss_cnt");

                    for (int ip = 0; ip < N_PHYS; ++ip) {
                        auto& L = cm.layers[ip];
                        const Tensor& t_gu = g_.t(layer_name(ip, "ffn_gate_up_exps.weight"));
                        const Tensor& t_dn = g_.t(layer_name(ip, "ffn_down_exps.weight"));
                        L.gate_up_exps.type = t_gu.type;
                        L.gate_up_exps.n_in = N_EMB;
                        L.gate_up_exps.n_out = 2 * ffs_c;
                        L.gate_up_exps.row_bytes = t_gu.row_bytes();
                        L.gate_up_exps.exp_stride = pack_expert_gu_bytes(t_gu.type, ffs_c);
                        L.gate_up_exps.split_packed = (t_gu.type == T_Q8_0 || t_gu.type == T_Q4_0 || t_gu.type == T_Q4_1);
                        L.gate_up_exps.ep = ec.ep_gu + (size_t) ip * N_EXP;

                        L.down_exps.type = t_dn.type;
                        L.down_exps.n_in = ffs_c;
                        L.down_exps.n_out = N_EMB;
                        L.down_exps.row_bytes = t_dn.row_bytes();
                        L.down_exps.exp_stride = pack_expert_dn_bytes(t_dn.type, ffs_c);
                        L.down_exps.split_packed = true;
                        L.down_exps.ep = ec.ep_dn + (size_t) ip * N_EXP;
                    }
                }
            } catch (...) {
                errs[c] = std::current_exception();
            }
        });
    }
    for (auto& th : ths) th.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
}

}  // namespace ink
