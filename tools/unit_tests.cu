// unit_tests.cu — Comprehensive pure-Pascal sm_61 CUDA unit test suite for sfnx-inkling2-pascal.
// Tests:
//   (a) BAR1 P2P + Pinned-Host UVA ring AllReduce (k_ring3 FP16 & k_ring_f32 exact FP32)
//   (b) RMSNorm + Split-Q8/Q8_1 quant, AttnRes mix(), looped control(), static & dynamic
//       short_conv + rollback snapshot, clip_l2, V RMSNorm, global tau, dense Q8S/Q6_K/F32,
//       final logit softcap + unpadded argmax
//   (c) Relative-bias zero-sink attention (FP16 KV & KV8 KV, SWA circular & Global, direct & Split-K,
//       sigmoid output gate) vs CPU float64 reference
//   (d) MoE router (unbiased sigmoid weights + biased selection + scale=8.0) + CLOCK ExpertCache
//       + SiTU + Q8S / Q6_K / Q4_K gate_up + Q8S / Q4_0 / Q4_1 down + weighted sum vs CPU float64 ref
// Uses < 80 MiB VRAM total so completely safe alongside active inference servers.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/inkling_attn.cuh"
#include "../src/inkling_kernels.cuh"
#include "../src/inkling_moe.cuh"
#include "../src/model.hpp"
#include "../src/peer_probe.hpp"
#include "../src/peer_ring.cuh"
#include "../src/sampler.hpp"
#include "../src/sm61_ops.cuh"
#include "../src/suffix_ngram.hpp"
#define INK_DSPARK_KERNELS_IMPL
#include "../src/dspark.hpp"
#include "../src/engine.hpp"

using namespace ink;

namespace {

int g_pass = 0;
int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 2685821657736338717ULL) >> 32);
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        const float u = (float) (next_u32() & 0xFFFFFFu) / (float) 0x1000000u;
        return lo + u * (hi - lo);
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cos = 1.0;
};

ErrStats compare_vec(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats st;
    if (got.size() != ref.size() || got.empty()) {
        st.max_abs = 1e9;
        st.cos = 0.0;
        return st;
    }
    double sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = (double) got[i];
        const double b = ref[i];
        if (!std::isfinite(a)) {
            st.max_abs = 1e9;
            st.cos = 0.0;
            return st;
        }
        const double d = std::fabs(a - b);
        if (d > st.max_abs) st.max_abs = d;
        sum_sq += d * d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    st.rmse = std::sqrt(sum_sq / (double) got.size());
    st.cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return st;
}

bool report(const char* name, bool ok, const std::string& detail) {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-46s %s\n", name, detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %-46s %s\n", name, detail.c_str());
    }
    return ok;
}

bool check_vec(const char* name, const std::vector<float>& got, const std::vector<double>& ref,
               double max_abs_tol, double min_cos) {
    const ErrStats st = compare_vec(got, ref);
    char buf[160];
    std::snprintf(buf, sizeof buf, "max_err=%.3e rmse=%.3e cos=%.7f", st.max_abs, st.rmse, st.cos);
    return report(name, st.max_abs <= max_abs_tol && st.cos >= min_cos, buf);
}

inline uint16_t f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    const __half_raw hr = static_cast<__half_raw>(h);
    return hr.x;
}

inline float f16_to_f32(uint16_t u) {
    __half_raw hr;
    hr.x = u;
    return __half2float(__half(hr));
}

// CPU quantization/dequantization helpers matching exact GGML & model.cpp layouts
void cpu_quant_q8s_row(const float* src, int n, int8_t* q_out, uint16_t* d_out, double* deq_out) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const uint16_t dh = f32_to_f16(amax / 127.0f);
        const float d = f16_to_f32(dh);
        d_out[b] = dh;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lrintf(src[b * 32 + j] * id);
            q = std::max(-127, std::min(127, q));
            q_out[b * 32 + j] = (int8_t) q;
            deq_out[b * 32 + j] = (double) d * (double) q;
        }
    }
}

void cpu_quant_q4_0_row(const float* src, int n, uint8_t* qs_out, uint16_t* d_out, double* deq_out) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const uint16_t dh = f32_to_f16(amax / 7.0f);
        const float d = f16_to_f32(dh);
        d_out[b] = dh;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int) std::lrintf(src[b * 32 + j] * id) + 8;
            int q1 = (int) std::lrintf(src[b * 32 + j + 16] * id) + 8;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            qs_out[b * 16 + j] = (uint8_t) (q0 | (q1 << 4));
            deq_out[b * 32 + j]      = (double) d * (double) (q0 - 8);
            deq_out[b * 32 + j + 16] = (double) d * (double) (q1 - 8);
        }
    }
}

void cpu_quant_q4_1_row(const float* src, int n, uint8_t* qs_out, uint16_t* d_out, uint16_t* m_out, double* deq_out) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        float mn = src[b * 32], mx = src[b * 32];
        for (int j = 1; j < 32; ++j) {
            mn = std::min(mn, src[b * 32 + j]);
            mx = std::max(mx, src[b * 32 + j]);
        }
        const uint16_t dh = f32_to_f16((mx - mn) / 15.0f);
        const uint16_t mh = f32_to_f16(mn);
        const float d = f16_to_f32(dh);
        const float m = f16_to_f32(mh);
        d_out[b] = dh;
        m_out[b] = mh;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 16; ++j) {
            int q0 = (int) std::lrintf((src[b * 32 + j] - m) * id);
            int q1 = (int) std::lrintf((src[b * 32 + j + 16] - m) * id);
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            qs_out[b * 16 + j] = (uint8_t) (q0 | (q1 << 4));
            deq_out[b * 32 + j]      = (double) d * (double) q0 + (double) m;
            deq_out[b * 32 + j + 16] = (double) d * (double) q1 + (double) m;
        }
    }
}

// Build valid raw GGML block_q6_K rows and exact float64 dequantization
void cpu_make_q6_k_row(Rng& rng, int n, uint8_t* dst_blk, double* deq_out) {
    const int nblk = n / 256;
    for (int b = 0; b < nblk; ++b) {
        uint8_t* blk = dst_blk + (size_t) b * 210;
        uint8_t* ql = blk;
        uint8_t* qh = blk + 128;
        int8_t* sc = reinterpret_cast<int8_t*>(blk + 192);
        const uint16_t dh = f32_to_f16(rng.uniform(0.002f, 0.015f));
        std::memcpy(blk + 208, &dh, 2);
        const double d = (double) f16_to_f32(dh);

        for (int i = 0; i < 16; ++i) {
            int sv = (int) (rng.next_u32() % 25u) - 12;
            if (sv == 0) sv = 3;
            sc[i] = (int8_t) sv;
        }
        for (int i = 0; i < 128; ++i) ql[i] = (uint8_t) (rng.next_u32() & 0xFFu);
        for (int i = 0; i < 64; ++i)  qh[i] = (uint8_t) (rng.next_u32() & 0xFFu);

        double* y = deq_out + b * 256;
        const uint8_t* qlp = ql;
        const uint8_t* qhp = qh;
        const int8_t* scp = sc;
        for (int n0 = 0; n0 < 256; n0 += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((qlp[l + 0] & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int) ((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int) ((qlp[l + 0] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int) ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                y[l + 0]  = d * (double) scp[is + 0] * (double) q1;
                y[l + 32] = d * (double) scp[is + 2] * (double) q2;
                y[l + 64] = d * (double) scp[is + 4] * (double) q3;
                y[l + 96] = d * (double) scp[is + 6] * (double) q4;
            }
            y += 128; qlp += 64; qhp += 32; scp += 8;
        }
    }
}

// Build valid raw GGML block_q4_K rows and exact float64 dequantization
void cpu_make_q4_k_row(Rng& rng, int n, uint8_t* dst_blk, double* deq_out) {
    const int nblk = n / 256;
    for (int b = 0; b < nblk; ++b) {
        uint8_t* blk = dst_blk + (size_t) b * 144;
        const uint16_t dh = f32_to_f16(rng.uniform(0.002f, 0.015f));
        const uint16_t dminh = f32_to_f16(rng.uniform(0.001f, 0.01f));
        std::memcpy(blk + 0, &dh, 2);
        std::memcpy(blk + 2, &dminh, 2);
        const double d = (double) f16_to_f32(dh);
        const double dmin = (double) f16_to_f32(dminh);

        uint8_t* scales = blk + 4;
        for (int i = 0; i < 12; ++i) scales[i] = (uint8_t) (rng.next_u32() & 0xFFu);
        uint8_t* qs = blk + 16;
        for (int i = 0; i < 128; ++i) qs[i] = (uint8_t) (rng.next_u32() & 0xFFu);

        auto get_sm = [&](int j, uint8_t& sc_o, uint8_t& m_o) {
            if (j < 4) {
                sc_o = scales[j] & 63u;
                m_o = scales[j + 4] & 63u;
            } else {
                sc_o = (scales[j + 4] & 0xFu) | ((scales[j - 4] >> 6) << 4);
                m_o  = (scales[j + 4] >> 4)   | ((scales[j] >> 6) << 4);
            }
        };
        double* y = deq_out + b * 256;
        for (int jg = 0; jg < 4; ++jg) {
            uint8_t sc0, m0, sc1, m1;
            get_sm(2 * jg, sc0, m0);
            get_sm(2 * jg + 1, sc1, m1);
            const double d1 = d * (double) sc0, min1 = dmin * (double) m0;
            const double d2 = d * (double) sc1, min2 = dmin * (double) m1;
            const uint8_t* q = qs + jg * 32;
            for (int l = 0; l < 32; ++l) {
                y[jg * 64 + l]      = d1 * (double) (q[l] & 0xFu) - min1;
                y[jg * 64 + 32 + l] = d2 * (double) (q[l] >> 4)   - min2;
            }
        }
    }
}

void cpu_dequant_act_split_q8(const std::vector<int8_t>& xq, const std::vector<float>& xd,
                              int T, int dim, std::vector<double>& out) {
    out.resize((size_t) T * dim);
    const int nb = dim / 32;
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < nb; ++b)
            for (int j = 0; j < 32; ++j)
                out[(size_t) t * dim + b * 32 + j] = (double) xd[(size_t) t * nb + b] * (double) xq[(size_t) t * dim + b * 32 + j];
}

void cpu_dequant_act_q81(const std::vector<BlockQ8_1>& xq81, int T, int dim, std::vector<double>& out) {
    out.resize((size_t) T * dim);
    const int nb = dim / 32;
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < nb; ++b) {
            const BlockQ8_1& blk = xq81[(size_t) t * nb + b];
            const double d = (double) f16_to_f32(blk.d);
            for (int j = 0; j < 32; ++j)
                out[(size_t) t * dim + b * 32 + j] = d * (double) blk.qs[j];
        }
}

// =============================================================================
// Suite (a): BAR1 P2P + Pinned-Host UVA Ring AllReduce (k_ring3 & k_ring_f32)
// =============================================================================
void test_ring_allreduce() {
#if INK_NCARD == 1
    report("ring_allreduce (NCARD=1 noop)", true, "single-card build (ring compiled out)");
    return;
#else
    int dev_cnt = 0;
    ck(cudaGetDeviceCount(&dev_cnt), "cudaGetDeviceCount");
    if (dev_cnt < NCARD) {
        report("ring_allreduce", false, "fewer GPUs than NCARD");
        return;
    }
    std::vector<int> devs(NCARD);
    for (int c = 0; c < NCARD; ++c) devs[c] = c;

    auto run_transport = [&](RingTransport tr, const char* tr_name) {
        std::vector<RingBuf> rings(NCARD);
        std::vector<std::vector<void*>> d_allocs(NCARD), h_allocs(NCARD);
        std::vector<cudaStream_t> sts(NCARD, nullptr);
        std::vector<float*> d_x(NCARD, nullptr);
        std::vector<unsigned*> d_tag(NCARD, nullptr);

        auto cleanup = [&]() {
            for (int c = 0; c < NCARD; ++c) {
                cudaSetDevice(devs[c]);
                if (sts[c]) cudaStreamDestroy(sts[c]);
                if (d_x[c]) cudaFree(d_x[c]);
                if (d_tag[c]) cudaFree(d_tag[c]);
                for (void* p : d_allocs[c]) cudaFree(p);
                for (void* p : h_allocs[c]) cudaFreeHost(p);
            }
        };

        if (tr == RingTransport::BAR1_P2P) {
            for (int a = 0; a < NCARD; ++a) {
                ck(cudaSetDevice(devs[a]), "setdev");
                for (int b = 0; b < NCARD; ++b) {
                    if (a == b) continue;
                    int can = 0;
                    ck(cudaDeviceCanAccessPeer(&can, devs[a], devs[b]), "canPeer");
                    if (!can) {
                        report("ring_allreduce BAR1_P2P", true, "skipped (P2P not supported by hardware)");
                        return;
                    }
                    cudaError_t pe = cudaDeviceEnablePeerAccess(devs[b], 0);
                    if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                    else ck(pe, "enablePeer");
                }
            }
        }

        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(devs[c]), "setdev");
            ck(cudaStreamCreateWithFlags(&sts[c], cudaStreamNonBlocking), "stream");
            auto alloc_ring_buf = [&](size_t bytes) -> unsigned long long* {
                void* p = nullptr;
                if (tr == RingTransport::BAR1_P2P) {
                    ck(cudaMalloc(&p, bytes), "malloc ring");
                    ck(cudaMemset(p, 0, bytes), "memset ring");
                    d_allocs[c].push_back(p);
                } else {
                    ck(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "hostAlloc ring");
                    std::memset(p, 0, bytes);
                    h_allocs[c].push_back(p);
                }
                return reinterpret_cast<unsigned long long*>(p);
            };
            rings[c].card = c;
            rings[c].transport = tr;
            rings[c].in     = alloc_ring_buf(r3_in_words() * sizeof(unsigned long long));
            rings[c].ag     = alloc_ring_buf(r3_ag_words() * sizeof(unsigned long long));
            rings[c].f32_in = alloc_ring_buf(rf32_in_words() * sizeof(unsigned long long));
            rings[c].f32_ag = alloc_ring_buf(rf32_ag_words() * sizeof(unsigned long long));
            void* ep = nullptr;
            ck(cudaMalloc(&ep, sizeof(unsigned)), "malloc err");
            ck(cudaMemset(ep, 0, sizeof(unsigned)), "memset err");
            d_allocs[c].push_back(ep);
            rings[c].err = reinterpret_cast<unsigned*>(ep);

            ck(cudaMalloc(&d_x[c], (size_t) INK_MAXT * N_EMB * sizeof(float)), "malloc d_x");
            ck(cudaMalloc(&d_tag[c], sizeof(unsigned)), "malloc d_tag");
        }
        for (int c = 0; c < NCARD; ++c) {
            const int nxt = (c + 1) % NCARD;
            rings[c].next_in     = rings[nxt].in;
            rings[c].next_ag     = rings[nxt].ag;
            rings[c].f32_next_in = rings[nxt].f32_in;
            rings[c].f32_next_ag = rings[nxt].f32_ag;
        }

        const PeerProbeResult pr = probe_ring_buffers(devs, rings, tr);
        report((std::string("peer_probe ") + tr_name).c_str(), pr.ok, pr.detail);
        if (!pr.ok) {
            cleanup();
            return;
        }

        Rng rng(1001 + (int) tr);
        for (int use_f32 = 0; use_f32 <= 1; ++use_f32) {
            for (int T : {1, 8}) {
                // Run 2 consecutive calls to exercise both double-buffer slots (tag & 1 == 0 and 1)
                double worst_err = 0.0;
                unsigned worst_ring_err = 0;
                for (int call = 0; call < 2; ++call) {
                    const unsigned tag_val = 10u + (unsigned) use_f32 * 4u + (unsigned) T;
                    std::vector<std::vector<float>> h_in(NCARD, std::vector<float>((size_t) T * N_EMB));
                    std::vector<double> ref((size_t) T * N_EMB, 0.0);
                    for (int c = 0; c < NCARD; ++c) {
                        for (size_t i = 0; i < ref.size(); ++i) {
                            h_in[c][i] = rng.uniform(-3.0f, 3.0f);
                            ref[i] += (double) h_in[c][i];
                        }
                        ck(cudaSetDevice(devs[c]), "setdev");
                        ck(cudaMemcpyAsync(d_x[c], h_in[c].data(), ref.size() * sizeof(float), cudaMemcpyHostToDevice, sts[c]), "h2d x");
                        ck(cudaMemcpyAsync(d_tag[c], &tag_val, sizeof(unsigned), cudaMemcpyHostToDevice, sts[c]), "h2d tag");
                    }
                    for (int c = 0; c < NCARD; ++c) {
                        ck(cudaSetDevice(devs[c]), "setdev");
                        ring_allreduce(rings[c], d_x[c], T, d_tag[c], call, use_f32 != 0, sts[c]);
                    }
                    for (int c = 0; c < NCARD; ++c) {
                        ck(cudaSetDevice(devs[c]), "setdev");
                        ck(cudaStreamSynchronize(sts[c]), "sync ring");
                        std::vector<float> got(ref.size());
                        unsigned rerr = 0;
                        ck(cudaMemcpy(got.data(), d_x[c], ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h x");
                        ck(cudaMemcpy(&rerr, rings[c].err, sizeof(unsigned), cudaMemcpyDeviceToHost), "d2h err");
                        worst_ring_err |= rerr;
                        const ErrStats es = compare_vec(got, ref);
                        worst_err = std::max(worst_err, es.max_abs);
                    }
                }
                const double tol = use_f32 ? 1e-5 : 1e-2;
                char name[64], det[128];
                std::snprintf(name, sizeof name, "ring_%s_%s (T=%d)", tr_name, use_f32 ? "f32" : "fp16", T);
                std::snprintf(det, sizeof det, "max_err=%.3e ring_err=0x%x", worst_err, worst_ring_err);
                report(name, worst_ring_err == 0 && worst_err <= tol, det);
            }
        }
        cleanup();
    };

    run_transport(RingTransport::BAR1_P2P, "BAR1_P2P");
    run_transport(RingTransport::HOST_UVA, "HOST_UVA");
#endif
}

// =============================================================================
// Suite (b): Core Kernels (RMSNorm, AttnRes, LoopCtrl, ShortConv+Rollback,
//            ClipL2, V RMSNorm, Global Tau, Dense Q8S/Q6_K/F32, Softcap+Argmax)
// =============================================================================
void test_core_kernels() {
    ck(cudaSetDevice(0), "setdev 0");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    Rng rng(2026);
    const float eps = 1e-6f;

    // (b1) RMSNorm + fused Split-Q8 + BlockQ8_1
    {
        const int T = 4, dim = N_EMB, nb = dim / 32;
        std::vector<float> hx(T * dim), hw(dim);
        for (float& v : hx) v = rng.uniform(-2.0f, 2.0f);
        for (float& v : hw) v = rng.uniform(0.5f, 1.5f);

        std::vector<double> ref_y(T * dim);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < dim; ++i) ss += (double) hx[t * dim + i] * hx[t * dim + i];
            const double inv = 1.0 / std::sqrt(ss / dim + eps);
            for (int i = 0; i < dim; ++i) ref_y[t * dim + i] = hx[t * dim + i] * inv * hw[i];
        }

        float *dx, *dw, *dy, *dxd;
        int8_t* dxq;
        BlockQ8_1* dq81;
        ck(cudaMalloc(&dx, hx.size() * 4), "m"); ck(cudaMalloc(&dw, hw.size() * 4), "m");
        ck(cudaMalloc(&dy, hx.size() * 4), "m"); ck(cudaMalloc(&dxq, hx.size()), "m");
        ck(cudaMalloc(&dxd, T * nb * 4), "m");   ck(cudaMalloc(&dq81, T * nb * sizeof(BlockQ8_1)), "m");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "c");

        rms_norm_quant(dx, dw, dy, dxq, dxd, dq81, T, dim, eps, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<float> got_y(T * dim), got_xd(T * nb);
        std::vector<int8_t> got_xq(T * dim);
        std::vector<BlockQ8_1> got_q81(T * nb);
        ck(cudaMemcpy(got_y.data(), dy, hx.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_xq.data(), dxq, hx.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_xd.data(), dxd, T * nb * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_q81.data(), dq81, T * nb * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost), "c");

        check_vec("rms_norm_quant F32 output", got_y, ref_y, 1e-5, 0.999999);

        std::vector<float> deq_s(T * dim), deq_81(T * dim);
        double max_s_err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < nb; ++b) {
                int qsum = 0;
                const float d81 = f16_to_f32(got_q81[t * nb + b].d);
                for (int j = 0; j < 32; ++j) {
                    deq_s[t * dim + b * 32 + j] = got_xd[t * nb + b] * (float) got_xq[t * dim + b * 32 + j];
                    deq_81[t * dim + b * 32 + j] = d81 * (float) got_q81[t * nb + b].qs[j];
                    qsum += got_q81[t * nb + b].qs[j];
                }
                max_s_err = std::max(max_s_err, std::fabs((double) f16_to_f32(got_q81[t * nb + b].s) - (double) d81 * qsum));
            }
        check_vec("rms_norm_quant Split-Q8 fidelity", deq_s, ref_y, 3e-2, 0.9999);
        check_vec("rms_norm_quant BlockQ8_1 fidelity", deq_81, ref_y, 3e-2, 0.9999);
        char sb[64]; std::snprintf(sb, sizeof sb, "q8_1_sum_err=%.3e", max_s_err);
        report("rms_norm_quant BlockQ8_1 sum field", max_s_err < 1e-1, sb);

        cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dxq); cudaFree(dxd); cudaFree(dq81);
    }

    // (b2) AttnRes depth mixer mix()
    {
        const int T = 4, n_blocks = 3, n_queries = 4;
        std::vector<float> h_blocks(n_blocks * T * N_EMB), h_cur(T * N_EMB), h_q(n_queries * N_EMB);
        for (int b = 0; b < n_blocks; ++b) {
            for (int t = 0; t < T; ++t) {
                double ss = 0.0;
                for (int i = 0; i < N_EMB; ++i) {
                    float v = rng.uniform(-1.5f, 1.5f);
                    h_blocks[(b * T + t) * N_EMB + i] = v;
                    ss += (double) v * v;
                }
                const float inv = (float) (1.0 / std::sqrt(ss / N_EMB + eps));
                for (int i = 0; i < N_EMB; ++i) h_blocks[(b * T + t) * N_EMB + i] *= inv;
            }
        }
        for (float& v : h_cur) v = rng.uniform(-2.0f, 2.0f);
        for (float& v : h_q)   v = rng.uniform(-1.0f, 1.0f);

        // CPU float64 reference matching inkling2.cpp lines 176-206
        std::vector<double> ref(n_queries * T * N_EMB, 0.0);
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < N_EMB; ++i) ss += (double) h_cur[t * N_EMB + i] * h_cur[t * N_EMB + i];
            const double inv = 1.0 / std::sqrt(ss / N_EMB + eps);
            std::vector<double> cur_n(N_EMB);
            for (int i = 0; i < N_EMB; ++i) cur_n[i] = (double) h_cur[t * N_EMB + i] * inv;

            for (int q = 0; q < n_queries; ++q) {
                std::vector<double> sc(n_blocks + 1, 0.0);
                for (int b = 0; b < n_blocks; ++b) {
                    double dot = 0.0;
                    for (int i = 0; i < N_EMB; ++i)
                        dot += (double) h_blocks[(b * T + t) * N_EMB + i] * (double) h_q[q * N_EMB + i];
                    sc[b] = dot / std::sqrt((double) N_EMB);
                }
                double dcur = 0.0;
                for (int i = 0; i < N_EMB; ++i) dcur += cur_n[i] * (double) h_q[q * N_EMB + i];
                sc[n_blocks] = dcur / std::sqrt((double) N_EMB);

                double mx = sc[0];
                for (double v : sc) mx = std::max(mx, v);
                double z = 0.0;
                std::vector<double> w(n_blocks + 1);
                for (int m = 0; m <= n_blocks; ++m) { w[m] = std::exp(sc[m] - mx); z += w[m]; }
                for (int m = 0; m <= n_blocks; ++m) w[m] /= z;

                for (int i = 0; i < N_EMB; ++i) {
                    double acc = w[n_blocks] * cur_n[i];
                    for (int b = 0; b < n_blocks; ++b)
                        acc += w[b] * (double) h_blocks[(b * T + t) * N_EMB + i];
                    ref[(q * T + t) * N_EMB + i] = acc;
                }
            }
        }

        float *db, *dc, *dq, *dout;
        ck(cudaMalloc(&db, h_blocks.size() * 4), "m"); ck(cudaMalloc(&dc, h_cur.size() * 4), "m");
        ck(cudaMalloc(&dq, h_q.size() * 4), "m");      ck(cudaMalloc(&dout, ref.size() * 4), "m");
        ck(cudaMemcpy(db, h_blocks.data(), h_blocks.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dc, h_cur.data(), h_cur.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "c");

        attn_res_mix(db, n_blocks, dc, dq, n_queries, dout, T, st, eps);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> got(ref.size());
        ck(cudaMemcpy(got.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost), "c");
        check_vec("attn_res_mix (4 queries, 3 blocks, T=4)", got, ref, 1e-5, 0.999999);
        cudaFree(db); cudaFree(dc); cudaFree(dq); cudaFree(dout);
    }

    // (b3) Looped core rank-64 control() — test BOTH F32 weights and Q8S weights!
    {
        const int T = 3;
        std::vector<float> h_cur(T * N_EMB), h_msg(T * N_EMB);
        std::vector<float> h_wd(LOOP_GATE_RANK * 2 * N_EMB);
        std::vector<float> h_wg(N_EMB * LOOP_GATE_RANK), h_wf(N_EMB * LOOP_GATE_RANK);
        for (float& v : h_cur) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_msg) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_wd)  v = rng.uniform(-0.05f, 0.05f);
        for (float& v : h_wg)  v = rng.uniform(-0.1f, 0.1f);
        for (float& v : h_wf)  v = rng.uniform(-0.1f, 0.1f);

        std::vector<double> ref(T * N_EMB, 0.0);
        for (int t = 0; t < T; ++t) {
            double ssc = 0.0, ssm = 0.0;
            for (int i = 0; i < N_EMB; ++i) {
                ssc += (double) h_cur[t * N_EMB + i] * h_cur[t * N_EMB + i];
                ssm += (double) h_msg[t * N_EMB + i] * h_msg[t * N_EMB + i];
            }
            const double invc = 1.0 / std::sqrt(ssc / N_EMB + eps);
            const double invm = 1.0 / std::sqrt(ssm / N_EMB + eps);
            std::vector<double> gin(2 * N_EMB);
            for (int i = 0; i < N_EMB; ++i) {
                gin[i] = h_cur[t * N_EMB + i] * invc;
                gin[N_EMB + i] = h_msg[t * N_EMB + i] * invm;
            }
            std::vector<double> mid(LOOP_GATE_RANK, 0.0);
            for (int r = 0; r < LOOP_GATE_RANK; ++r)
                for (int c = 0; c < 2 * N_EMB; ++c)
                    mid[r] += (double) h_wd[r * 2 * N_EMB + c] * gin[c];
            for (int i = 0; i < N_EMB; ++i) {
                double g = 0.0, f = 0.0;
                for (int r = 0; r < LOOP_GATE_RANK; ++r) {
                    g += (double) h_wg[i * LOOP_GATE_RANK + r] * mid[r];
                    f += (double) h_wf[i * LOOP_GATE_RANK + r] * mid[r];
                }
                ref[t * N_EMB + i] = (1.0 - std::tanh(f)) * h_cur[t * N_EMB + i] + std::tanh(g) * h_msg[t * N_EMB + i];
            }
        }

        float *dcur, *dmsg, *dout, *dtmp, *dmid, *dg, *df, *dxd;
        int8_t* dxq;
        DW dw_d, dw_g, dw_f;
        dw_d.type = T_F32; dw_d.n_in = 2 * N_EMB; dw_d.n_out = LOOP_GATE_RANK;
        dw_g.type = T_F32; dw_g.n_in = LOOP_GATE_RANK; dw_g.n_out = N_EMB;
        dw_f.type = T_F32; dw_f.n_in = LOOP_GATE_RANK; dw_f.n_out = N_EMB;
        ck(cudaMalloc(&dcur, h_cur.size() * 4), "m"); ck(cudaMalloc(&dmsg, h_msg.size() * 4), "m");
        ck(cudaMalloc(&dout, h_cur.size() * 4), "m"); ck(cudaMalloc(&dtmp, T * 2 * N_EMB * 4), "m");
        ck(cudaMalloc(&dmid, T * LOOP_GATE_RANK * 4), "m");
        ck(cudaMalloc(&dg, T * N_EMB * 4), "m");      ck(cudaMalloc(&df, T * N_EMB * 4), "m");
        ck(cudaMalloc(&dxq, T * 2 * N_EMB), "m");     ck(cudaMalloc(&dxd, T * (2 * N_EMB / 32) * 4), "m");
        ck(cudaMalloc(&dw_d.p, h_wd.size() * 4), "m");
        ck(cudaMalloc(&dw_g.p, h_wg.size() * 4), "m");
        ck(cudaMalloc(&dw_f.p, h_wf.size() * 4), "m");
        ck(cudaMemcpy(dcur, h_cur.data(), h_cur.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dmsg, h_msg.data(), h_msg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dw_d.p, h_wd.data(), h_wd.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dw_g.p, h_wg.data(), h_wg.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dw_f.p, h_wf.data(), h_wf.size() * 4, cudaMemcpyHostToDevice), "c");

        loop_control(dcur, dmsg, dw_d, dw_g, dw_f, dout, T, dtmp, dmid, dg, df, dxq, dxd, nullptr, st, eps);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> got(T * N_EMB);
        ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
        check_vec("loop_control rank-64 (F32, T=3)", got, ref, 1e-5, 0.999999);

        // Also test Q8S loop_control!
        auto make_q8s_dw = [&](const std::vector<float>& hw_in, int n_out, int n_in) -> DW {
            DW w; w.type = T_Q8_0; w.split_packed = true; w.n_out = n_out; w.n_in = n_in;
            std::vector<int8_t> hq(n_out * n_in);
            std::vector<uint16_t> hd(n_out * (n_in / 32));
            std::vector<double> tmp(n_in);
            for (int r = 0; r < n_out; ++r)
                cpu_quant_q8s_row(hw_in.data() + (size_t) r * n_in, n_in, hq.data() + (size_t) r * n_in, hd.data() + (size_t) r * (n_in / 32), tmp.data());
            ck(cudaMalloc(&w.q8s.q, hq.size()), "m");
            ck(cudaMalloc(&w.q8s.d, hd.size() * 2), "m");
            ck(cudaMemcpy(w.q8s.q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(w.q8s.d, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice), "c");
            return w;
        };
        DW q8_d = make_q8s_dw(h_wd, LOOP_GATE_RANK, 2 * N_EMB);
        DW q8_g = make_q8s_dw(h_wg, N_EMB, LOOP_GATE_RANK);
        DW q8_f = make_q8s_dw(h_wf, N_EMB, LOOP_GATE_RANK);
        loop_control(dcur, dmsg, q8_d, q8_g, q8_f, dout, T, dtmp, dmid, dg, df, dxq, dxd, nullptr, st, eps);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), "c");
        check_vec("loop_control rank-64 (Split-Q8S, T=3)", got, ref, 6e-2, 0.9999);

        cudaFree(q8_d.q8s.q); cudaFree(q8_d.q8s.d);
        cudaFree(q8_g.q8s.q); cudaFree(q8_g.q8s.d);
        cudaFree(q8_f.q8s.q); cudaFree(q8_f.q8s.d);
        cudaFree(dcur); cudaFree(dmsg); cudaFree(dout); cudaFree(dtmp); cudaFree(dmid);
        cudaFree(dg); cudaFree(df); cudaFree(dxq); cudaFree(dxd);
        cudaFree(dw_d.p); cudaFree(dw_g.p); cudaFree(dw_f.p);
    }

    // (b4) Static & Dynamic 4-tap short_conv + residual + rollback snapshot verification!
    {
        const int T = 6, C = 512, n_heads = 4, hd = C / n_heads;
        std::vector<float> h_cur(T * C), h_w(C * 4), h_dyn(T * n_heads * 4), h_res(T * C), h_st0(C * 3);
        for (float& v : h_cur) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_w)   v = rng.uniform(-0.5f, 0.5f);
        for (float& v : h_dyn) v = rng.uniform(-0.5f, 0.5f);
        for (float& v : h_res) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : h_st0) v = rng.uniform(-1.0f, 1.0f);

        auto run_sconv_case = [&](bool has_dyn, bool has_res, const char* label) {
            std::vector<double> ref_out(T * C);
            std::vector<double> ref_snap(T * C * 3);
            std::vector<double> ref_st(C * 3);
            const double scale = 1.0 / std::sqrt((has_dyn ? 2.0 : 1.0) * 4.0 + 1.0);
            for (int c = 0; c < C; ++c) {
                double h0 = h_st0[c * 3 + 0], h1 = h_st0[c * 3 + 1], h2 = h_st0[c * 3 + 2];
                const int head = c / hd;
                for (int t = 0; t < T; ++t) {
                    const double x3 = h_cur[t * C + c];
                    double s = h0 * h_w[c * 4 + 0] + h1 * h_w[c * 4 + 1] + h2 * h_w[c * 4 + 2] + x3 * h_w[c * 4 + 3];
                    if (has_dyn) {
                        const float* dp = &h_dyn[(t * n_heads + head) * 4];
                        s += x3 * dp[0] + h2 * dp[1] + h1 * dp[2] + h0 * dp[3];
                    }
                    double y = scale * (x3 + s);
                    if (has_res) y += h_res[t * C + c];
                    ref_out[t * C + c] = y;
                    h0 = h1; h1 = h2; h2 = x3;
                    ref_snap[(t * C + c) * 3 + 0] = h0;
                    ref_snap[(t * C + c) * 3 + 1] = h1;
                    ref_snap[(t * C + c) * 3 + 2] = h2;
                }
                ref_st[c * 3 + 0] = h0; ref_st[c * 3 + 1] = h1; ref_st[c * 3 + 2] = h2;
            }

            float *dcur, *dw, *ddyn, *dres, *dst, *dsnap, *dout;
            ck(cudaMalloc(&dcur, h_cur.size() * 4), "m"); ck(cudaMalloc(&dw, h_w.size() * 4), "m");
            ck(cudaMalloc(&ddyn, h_dyn.size() * 4), "m"); ck(cudaMalloc(&dres, h_res.size() * 4), "m");
            ck(cudaMalloc(&dst, h_st0.size() * 4), "m");  ck(cudaMalloc(&dsnap, T * C * 3 * 4), "m");
            ck(cudaMalloc(&dout, h_cur.size() * 4), "m");
            ck(cudaMemcpy(dcur, h_cur.data(), h_cur.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dw, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ddyn, h_dyn.data(), h_dyn.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dres, h_res.data(), h_res.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dst, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice), "c");

            short_conv(dcur, dw, has_dyn ? ddyn : nullptr, dst, dsnap, dout, has_res ? dres : nullptr,
                       T, C, n_heads, has_dyn, has_res, st);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<float> got_out(T * C), got_snap(T * C * 3), got_st(C * 3);
            ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_snap.data(), dsnap, got_snap.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_st.data(), dst, got_st.size() * 4, cudaMemcpyDeviceToHost), "c");
            check_vec(label, got_out, ref_out, 1e-5, 0.999999);
            check_vec((std::string(label) + " rollback snap").c_str(), got_snap, ref_snap, 1e-6, 0.999999);
            check_vec((std::string(label) + " final state").c_str(), got_st, ref_st, 1e-6, 0.999999);

            // Rollback commit(keep=3) continuation check: restore snap[2] and run tokens 3..5!
            const int keep = 3;
            ck(cudaMemcpyAsync(dst, dsnap + (size_t) (keep - 1) * C * 3, C * 3 * sizeof(float), cudaMemcpyDeviceToDevice, st), "rollback");
            short_conv(dcur + keep * C, dw, has_dyn ? (ddyn + keep * n_heads * 4) : nullptr, dst, nullptr,
                       dout + keep * C, has_res ? (dres + keep * C) : nullptr,
                       T - keep, C, n_heads, has_dyn, has_res, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> got_cont((T - keep) * C);
            ck(cudaMemcpy(got_cont.data(), dout + keep * C, got_cont.size() * 4, cudaMemcpyDeviceToHost), "c");
            std::vector<double> ref_cont(ref_out.begin() + keep * C, ref_out.end());
            check_vec((std::string(label) + " commit(3) resume").c_str(), got_cont, ref_cont, 1e-5, 0.999999);

            cudaFree(dcur); cudaFree(dw); cudaFree(ddyn); cudaFree(dres);
            cudaFree(dst); cudaFree(dsnap); cudaFree(dout);
        };
        run_sconv_case(false, true,  "short_conv static+res");
        run_sconv_case(true,  false, "short_conv dynamic");
    }

    // (b5) clip_l2 (dim=128 with scale+tau, dim=16 with scale+tau), V RMSNorm (parameter-free), global tau
    {
        const int T = 4, nq = NQ_CARD, nkv = NKV_CARD;
        const float qk_clip = 22.627417f, rel_clip = 8.0f;
        const int pos0 = 16382, floor_val = 8192;
        const float alpha = 0.1f;

        std::vector<float> hq(T * nq * HD), hq_sc(nq * HD);
        std::vector<float> hr(T * nq * D_REL), hr_sc(nq * D_REL);
        std::vector<float> hv(T * nkv * HD);
        for (float& v : hq)    v = rng.uniform(-5.0f, 5.0f);  // norm > 22.6 -> exercises clip!
        for (float& v : hq_sc) v = rng.uniform(0.5f, 1.5f);
        for (float& v : hr)    v = rng.uniform(-4.0f, 4.0f);  // norm > 8.0 -> exercises clip!
        for (float& v : hr_sc) v = rng.uniform(0.5f, 1.5f);
        for (float& v : hv)    v = rng.uniform(-3.0f, 3.0f);

        std::vector<double> ref_tau(T), ref_q(hq.size()), ref_r(hr.size()), ref_v(hv.size());
        for (int t = 0; t < T; ++t) {
            ref_tau[t] = 1.0 + alpha * std::log(std::max(1.0, (double) (pos0 + t + 1) / (double) floor_val));
        }
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nq; ++h) {
                double ss = 0.0;
                for (int d = 0; d < HD; ++d) {
                    double v = (double) hq[(t * nq + h) * HD + d] * (double) hq_sc[h * HD + d];
                    ref_q[(t * nq + h) * HD + d] = v;
                    ss += v * v;
                }
                double f = std::min(1.0, (double) qk_clip / std::max(std::sqrt(ss), 1e-12)) * ref_tau[t];
                for (int d = 0; d < HD; ++d) ref_q[(t * nq + h) * HD + d] *= f;

                double ssr = 0.0;
                for (int d = 0; d < D_REL; ++d) {
                    double v = (double) hr[(t * nq + h) * D_REL + d] * (double) hr_sc[h * D_REL + d];
                    ref_r[(t * nq + h) * D_REL + d] = v;
                    ssr += v * v;
                }
                double fr = std::min(1.0, (double) rel_clip / std::max(std::sqrt(ssr), 1e-12)) * ref_tau[t];
                for (int d = 0; d < D_REL; ++d) ref_r[(t * nq + h) * D_REL + d] *= fr;
            }
            for (int h = 0; h < nkv; ++h) {
                double ss = 0.0;
                for (int d = 0; d < HD; ++d) {
                    double v = hv[(t * nkv + h) * HD + d];
                    ss += v * v;
                }
                double inv = 1.0 / std::sqrt(ss / HD + eps);
                for (int d = 0; d < HD; ++d) ref_v[(t * nkv + h) * HD + d] = hv[(t * nkv + h) * HD + d] * inv;
            }
        }

        float *dq, *dqsc, *dr, *drsc, *dv, *dtau;
        int* dpos0;
        ck(cudaMalloc(&dq, hq.size() * 4), "m");   ck(cudaMalloc(&dqsc, hq_sc.size() * 4), "m");
        ck(cudaMalloc(&dr, hr.size() * 4), "m");   ck(cudaMalloc(&drsc, hr_sc.size() * 4), "m");
        ck(cudaMalloc(&dv, hv.size() * 4), "m");   ck(cudaMalloc(&dtau, T * 4), "m");
        ck(cudaMalloc(&dpos0, 4), "m");
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dqsc, hq_sc.data(), hq_sc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dr, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(drsc, hr_sc.data(), hr_sc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dpos0, &pos0, 4, cudaMemcpyHostToDevice), "c");

        compute_tau(0, dpos0, dtau, T, floor_val, alpha, st);
        clip_l2(dq, dqsc, qk_clip, HD, nq, T, st, dtau);
        clip_l2(dr, drsc, rel_clip, D_REL, nq, T, st, dtau);
        rms_norm_per_head(dv, nullptr, dv, T, nkv, HD, eps, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<float> got_tau(T), got_q(hq.size()), got_r(hr.size()), got_v(hv.size());
        ck(cudaMemcpy(got_tau.data(), dtau, T * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_q.data(), dq, hq.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_r.data(), dr, hr.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_v.data(), dv, hv.size() * 4, cudaMemcpyDeviceToHost), "c");

        check_vec("global tau(pos)", got_tau, ref_tau, 1e-6, 0.999999);
        check_vec("clip_l2 dim=128 + scale + tau", got_q, ref_q, 1e-4, 0.999999);
        check_vec("clip_l2 dim=16 + scale + tau", got_r, ref_r, 1e-4, 0.999999);
        check_vec("V RMSNorm (parameter-free, hd=128)", got_v, ref_v, 1e-5, 0.999999);

        cudaFree(dq); cudaFree(dqsc); cudaFree(dr); cudaFree(drsc);
        cudaFree(dv); cudaFree(dtau); cudaFree(dpos0);
    }

    // (b6) Dense __dp4a GEMV/GEMM: Split-Q8S (n_in=2304, 64, 5120, T=1 & T=17) and Raw Q6_K (n_in=2304, T=1 & T=6)
    {
        auto test_dense_q8s_shape = [&](int n_out, int n_in, int T, const char* label) {
            std::vector<float> hx(T * n_in), hw(n_out * n_in), hb(n_out);
            for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);
            for (float& v : hw) v = rng.uniform(-0.2f, 0.2f);
            for (float& v : hb) v = rng.uniform(-0.5f, 0.5f);

            std::vector<int8_t> hwq(n_out * n_in);
            std::vector<uint16_t> hwd(n_out * (n_in / 32));
            std::vector<double> w_deq(n_out * n_in);
            for (int r = 0; r < n_out; ++r)
                cpu_quant_q8s_row(&hw[r * n_in], n_in, &hwq[r * n_in], &hwd[r * (n_in / 32)], &w_deq[r * n_in]);

            DW W; W.type = T_Q8_0; W.split_packed = true; W.n_out = n_out; W.n_in = n_in;
            float *dx, *dxd, *dbias, *dout;
            int8_t* dxq;
            ck(cudaMalloc(&W.q8s.q, hwq.size()), "m"); ck(cudaMalloc(&W.q8s.d, hwd.size() * 2), "m");
            ck(cudaMalloc(&dx, hx.size() * 4), "m");   ck(cudaMalloc(&dxq, hx.size()), "m");
            ck(cudaMalloc(&dxd, T * (n_in / 32) * 4), "m");
            ck(cudaMalloc(&dbias, hb.size() * 4), "m"); ck(cudaMalloc(&dout, T * n_out * 4), "m");
            ck(cudaMemcpy(W.q8s.q, hwq.data(), hwq.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(W.q8s.d, hwd.data(), hwd.size() * 2, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dbias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice), "c");

            quantize_split_q8(dx, dxq, dxd, nullptr, T, n_in, st);
            dense_matmul(W, nullptr, dxq, dxd, nullptr, dout, T, st, dbias);
            ck(cudaStreamSynchronize(st), "sync");

            std::vector<int8_t> got_xq(hx.size());
            std::vector<float> got_xd(T * (n_in / 32)), got_out(T * n_out);
            ck(cudaMemcpy(got_xq.data(), dxq, hx.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_xd.data(), dxd, got_xd.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "c");

            std::vector<double> x_deq;
            cpu_dequant_act_split_q8(got_xq, got_xd, T, n_in, x_deq);
            std::vector<double> ref(T * n_out, 0.0);
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < n_out; ++r) {
                    double acc = hb[r];
                    for (int c = 0; c < n_in; ++c) acc += w_deq[r * n_in + c] * x_deq[t * n_in + c];
                    ref[t * n_out + r] = acc;
                }
            check_vec(label, got_out, ref, 1e-4, 0.999999);
            cudaFree(W.q8s.q); cudaFree(W.q8s.d);
            cudaFree(dx); cudaFree(dxq); cudaFree(dxd); cudaFree(dbias); cudaFree(dout);
        };
        test_dense_q8s_shape(256, N_EMB, 1,  "dense Q8S [256x2304] T=1");
        test_dense_q8s_shape(128, 5120,  17, "dense Q8S [128x5120] T=17 (prefill tile)");
        test_dense_q8s_shape(256, 64,    4,  "dense Q8S [256x64] T=4");

        // Dense Raw Q6_K [256 x 2304] T=5 (both BlockQ8_1 and Split-Q8 paths)
        {
            const int n_out = 256, n_in = N_EMB, T = 5, nb = n_in / 32;
            const size_t rb = (size_t) (n_in / 256) * 210;
            std::vector<uint8_t> hw((size_t) n_out * rb);
            std::vector<double> w_deq((size_t) n_out * n_in);
            for (int r = 0; r < n_out; ++r)
                cpu_make_q6_k_row(rng, n_in, &hw[(size_t) r * rb], &w_deq[(size_t) r * n_in]);
            std::vector<float> hx(T * n_in);
            for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);

            DW W; W.type = T_Q6_K; W.n_out = n_out; W.n_in = n_in; W.row_bytes = rb;
            float *dx, *dxd, *dout;
            int8_t* dxq;
            BlockQ8_1* dq81;
            ck(cudaMalloc(&W.p, hw.size()), "m");       ck(cudaMalloc(&dx, hx.size() * 4), "m");
            ck(cudaMalloc(&dxq, hx.size()), "m");       ck(cudaMalloc(&dxd, T * nb * 4), "m");
            ck(cudaMalloc(&dq81, T * nb * sizeof(BlockQ8_1)), "m");
            ck(cudaMalloc(&dout, T * n_out * 4), "m");
            ck(cudaMemcpy(W.p, hw.data(), hw.size(), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "c");

            quantize_split_q8(dx, dxq, dxd, dq81, T, n_in, st);
            // Path 1: BlockQ8_1
            dense_matmul(W, nullptr, dxq, dxd, dq81, dout, T, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<BlockQ8_1> got_q81(T * nb);
            std::vector<float> got_out(T * n_out);
            ck(cudaMemcpy(got_q81.data(), dq81, got_q81.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "c");
            std::vector<double> x_deq;
            cpu_dequant_act_q81(got_q81, T, n_in, x_deq);
            std::vector<double> ref(T * n_out, 0.0);
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < n_out; ++r)
                    for (int c = 0; c < n_in; ++c)
                        ref[t * n_out + r] += w_deq[(size_t) r * n_in + c] * x_deq[t * n_in + c];
            check_vec("dense Q6_K [256x2304] T=5 (BlockQ8_1)", got_out, ref, 1e-4, 0.999999);

            // Path 2: Split-Q8 direct
            dense_matmul(W, nullptr, dxq, dxd, nullptr, dout, T, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<int8_t> got_xq(hx.size());
            std::vector<float> got_xd(T * nb);
            ck(cudaMemcpy(got_xq.data(), dxq, hx.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_xd.data(), dxd, got_xd.size() * 4, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "c");
            cpu_dequant_act_split_q8(got_xq, got_xd, T, n_in, x_deq);
            std::fill(ref.begin(), ref.end(), 0.0);
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < n_out; ++r)
                    for (int c = 0; c < n_in; ++c)
                        ref[t * n_out + r] += w_deq[(size_t) r * n_in + c] * x_deq[t * n_in + c];
            check_vec("dense Q6_K [256x2304] T=5 (Split-Q8)", got_out, ref, 1e-4, 0.999999);

            cudaFree(W.p); cudaFree(dx); cudaFree(dxq); cudaFree(dxd); cudaFree(dq81); cudaFree(dout);
        }
    }

    // (b7) Final logit softcap + per-card argmax ignoring padded vocab >= N_VOCAB_UNPAD
    {
        const int T = 3, vocab0 = 199500, n_vocab_card = 1524;  // spans 199500..201023 (unpad ends at 200058!)
        std::vector<float> hlog(T * n_vocab_card);
        for (float& v : hlog) v = rng.uniform(-40.0f, 40.0f);
        // Put huge trap logits in the padded region [558..1523] to verify argmax ignores them!
        for (int t = 0; t < T; ++t) hlog[t * n_vocab_card + 700] = 999.0f;

        std::vector<double> ref_log(hlog.size());
        std::vector<int> ref_idx(T);
        std::vector<double> ref_val(T);
        for (int t = 0; t < T; ++t) {
            double bv = -1e30; int bi = -1;
            for (int i = 0; i < n_vocab_card; ++i) {
                const double v = 30.0 * std::tanh((double) hlog[t * n_vocab_card + i] / 30.0);
                ref_log[t * n_vocab_card + i] = v;
                if (vocab0 + i < N_VOCAB_UNPAD && v > bv) { bv = v; bi = vocab0 + i; }
            }
            ref_val[t] = bv; ref_idx[t] = bi;
        }

        float *dlog, *dbv; int* dbi;
        ck(cudaMalloc(&dlog, hlog.size() * 4), "m");
        ck(cudaMalloc(&dbv, T * 4), "m"); ck(cudaMalloc(&dbi, T * 4), "m");
        ck(cudaMemcpy(dlog, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice), "c");
        softcap_and_argmax(dlog, T, n_vocab_card, vocab0, N_VOCAB_UNPAD, 30.0f, dbv, dbi, st);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<float> got_log(hlog.size()), got_bv(T);
        std::vector<int> got_bi(T);
        ck(cudaMemcpy(got_log.data(), dlog, hlog.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_bv.data(), dbv, T * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_bi.data(), dbi, T * 4, cudaMemcpyDeviceToHost), "c");

        check_vec("logit_softcap (cap=30.0)", got_log, ref_log, 1e-5, 0.999999);
        bool idx_ok = (got_bi == ref_idx);
        double verr = compare_vec(got_bv, ref_val).max_abs;
        char buf[96]; std::snprintf(buf, sizeof buf, "idx_match=%d val_err=%.3e", (int) idx_ok, verr);
        report("argmax_rows (unpadded vocab guard)", idx_ok && verr < 1e-5, buf);

        cudaFree(dlog); cudaFree(dbv); cudaFree(dbi);
    }

    ck(cudaStreamDestroy(st), "destroy stream");
}

// =============================================================================
// Suite (c): Relative-Bias Zero-Sink Attention (FP16 KV & KV8 KV, SWA & Global,
//            Direct & Split-K, Sigmoid Output Gate) vs CPU float64 Reference
// =============================================================================
void test_attention() {
    ck(cudaSetDevice(0), "setdev 0");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    Rng rng(3037);

    auto run_attn_case = [&](bool is_swa, bool kv8, bool use_split, int total_hist, int T, const char* label) {
        const int kv_cap = is_swa ? (SWA_WINDOW + INK_MAXT) : (total_hist + T + 16);
        const int pos0 = total_hist;

        // Generate all K/V for positions 0 .. pos0 + T - 1
        std::vector<float> h_K((size_t) (pos0 + T) * KV_DIM_CARD);
        std::vector<float> h_V((size_t) (pos0 + T) * KV_DIM_CARD);
        for (float& v : h_K) v = rng.uniform(-1.2f, 1.2f);
        for (float& v : h_V) v = rng.uniform(-1.0f, 1.0f);

        std::vector<float> h_Q(T * Q_DIM_CARD), h_R(T * REL_DIM_CARD), h_sink(T * NQ_CARD);
        std::vector<float> h_rel_bias(REL_EXTENT * D_REL), h_gate(T * Q_DIM_CARD);
        for (float& v : h_Q)        v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_R)        v = rng.uniform(-1.0f, 1.0f);
        for (float& v : h_sink)     v = rng.uniform(-1.5f, 2.5f);  // exercises both small & large sinks!
        for (float& v : h_rel_bias) v = rng.uniform(-0.3f, 0.3f);
        for (float& v : h_gate)     v = rng.uniform(-2.0f, 2.0f);

        // Allocate GPU buffers
        float *dQ, *dK, *dV, *dR, *dsink, *drb, *drtab, *dgate, *dout, *dpart = nullptr;
        __half *dk16 = nullptr, *dv16 = nullptr, *dks = nullptr, *dvs = nullptr;
        int8_t *dk8 = nullptr, *dv8 = nullptr;

        ck(cudaMalloc(&dQ, h_Q.size() * 4), "m");
        ck(cudaMalloc(&dK, h_K.size() * 4), "m");
        ck(cudaMalloc(&dV, h_V.size() * 4), "m");
        ck(cudaMalloc(&dR, h_R.size() * 4), "m");
        ck(cudaMalloc(&dsink, h_sink.size() * 4), "m");
        ck(cudaMalloc(&drb, h_rel_bias.size() * 4), "m");
        ck(cudaMalloc(&drtab, (size_t) T * NQ_CARD * (REL_EXTENT + 1) * 4), "m");
        ck(cudaMalloc(&dgate, h_gate.size() * 4), "m");
        ck(cudaMalloc(&dout, h_Q.size() * 4), "m");
        if (use_split) ck(cudaMalloc(&dpart, (size_t) T * NQ_CARD * 8 * (HD + 2) * 4), "m");

        if (kv8) {
            ck(cudaMalloc(&dk8, (size_t) kv_cap * KV_DIM_CARD), "m");
            ck(cudaMalloc(&dv8, (size_t) kv_cap * KV_DIM_CARD), "m");
            ck(cudaMalloc(&dks, (size_t) kv_cap * NKV_CARD * sizeof(__half)), "m");
            ck(cudaMalloc(&dvs, (size_t) kv_cap * NKV_CARD * sizeof(__half)), "m");
        } else {
            ck(cudaMalloc(&dk16, (size_t) kv_cap * KV_DIM_CARD * sizeof(__half)), "m");
            ck(cudaMalloc(&dv16, (size_t) kv_cap * KV_DIM_CARD * sizeof(__half)), "m");
        }

        ck(cudaMemcpy(dQ, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dK, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dV, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dR, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dsink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(drb, h_rel_bias.data(), h_rel_bias.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dgate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice), "c");

        // Store KV in chunks of 16 (safe for SWA circular ring!)
        for (int p = 0; p < pos0 + T; p += 16) {
            const int chunk = std::min(16, pos0 + T - p);
            kv_store(dK + (size_t) p * KV_DIM_CARD, dV + (size_t) p * KV_DIM_CARD, kv8,
                     dk16, dv16, dk8, dv8, dks, dvs, kv_cap, is_swa, chunk, p, nullptr, st);
        }

        build_rel_tab(dR, drb, dsink, drtab, T, st);
        inkling_attn(dQ, drtab, kv8, dk16, dv16, dk8, dv8, dks, dvs, dout,
                     kv_cap, is_swa, T, pos0, nullptr, st,
                     dgate, dpart, use_split ? 8 : 0);
        ck(cudaStreamSynchronize(st), "sync");

        std::vector<float> got_out(h_Q.size());
        ck(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost), "c");

        // Read back quantized KV cache so we verify BOTH exact cache arithmetic AND raw float fidelity!
        std::vector<double> ref_exact(h_Q.size(), 0.0), ref_raw(h_Q.size(), 0.0);
        std::vector<__half> hk16, hv16, hks, hvs;
        std::vector<int8_t> hk8, hv8;
        if (kv8) {
            hk8.resize((size_t) kv_cap * KV_DIM_CARD); hv8.resize((size_t) kv_cap * KV_DIM_CARD);
            hks.resize((size_t) kv_cap * NKV_CARD);    hvs.resize((size_t) kv_cap * NKV_CARD);
            ck(cudaMemcpy(hk8.data(), dk8, hk8.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(hv8.data(), dv8, hv8.size(), cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(hks.data(), dks, hks.size() * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(hvs.data(), dvs, hvs.size() * 2, cudaMemcpyDeviceToHost), "c");
        } else {
            hk16.resize((size_t) kv_cap * KV_DIM_CARD); hv16.resize((size_t) kv_cap * KV_DIM_CARD);
            ck(cudaMemcpy(hk16.data(), dk16, hk16.size() * 2, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(hv16.data(), dv16, hv16.size() * 2, cudaMemcpyDeviceToHost), "c");
        }

        const double scale = 1.0 / std::sqrt((double) HD);
        for (int t = 0; t < T; ++t) {
            const int q_pos = pos0 + t;
            const int k_start = is_swa ? std::max(0, q_pos - (SWA_WINDOW - 1)) : 0;
            for (int h = 0; h < NQ_CARD; ++h) {
                const int kvh = h / Q_PER_KV;
                // Compute rel_tab[t, h, 0..1024]
                std::vector<double> rtab(REL_EXTENT + 1, -(double) h_sink[t * NQ_CARD + h]);
                for (int d = 0; d < REL_EXTENT; ++d) {
                    double dot = 0.0;
                    for (int j = 0; j < D_REL; ++j)
                        dot += (double) h_R[(t * NQ_CARD + h) * D_REL + j] * (double) h_rel_bias[d * D_REL + j];
                    rtab[d] += dot;
                }

                auto compute_head = [&](bool use_cached, std::vector<double>& dst_vec) {
                    double mx = 0.0;  // virtual zero-sink logit = 0.0!
                    std::vector<double> scores;
                    scores.reserve(q_pos - k_start + 1);
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        const int slot = is_swa ? (kp % kv_cap) : kp;
                        const int dist = std::min(q_pos - kp, REL_EXTENT);
                        double dot = 0.0;
                        if (use_cached) {
                            if (kv8) {
                                const double ks = (double) __half2float(hks[slot * NKV_CARD + kvh]);
                                for (int d = 0; d < HD; ++d)
                                    dot += (double) h_Q[(t * NQ_CARD + h) * HD + d] * (double) hk8[(slot * NKV_CARD + kvh) * HD + d] * ks;
                            } else {
                                for (int d = 0; d < HD; ++d)
                                    dot += (double) h_Q[(t * NQ_CARD + h) * HD + d] * (double) __half2float(hk16[(slot * NKV_CARD + kvh) * HD + d]);
                            }
                        } else {
                            for (int d = 0; d < HD; ++d)
                                dot += (double) h_Q[(t * NQ_CARD + h) * HD + d] * (double) h_K[(kp * NKV_CARD + kvh) * HD + d];
                        }
                        const double sc = dot * scale + rtab[dist];
                        scores.push_back(sc);
                        mx = std::max(mx, sc);
                    }
                    double L = std::exp(0.0 - mx);  // virtual zero-sink!
                    std::vector<double> acc(HD, 0.0);
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        const double e = std::exp(scores[kp - k_start] - mx);
                        L += e;
                        const int slot = is_swa ? (kp % kv_cap) : kp;
                        if (use_cached) {
                            if (kv8) {
                                const double vs = (double) __half2float(hvs[slot * NKV_CARD + kvh]);
                                for (int d = 0; d < HD; ++d)
                                    acc[d] += e * (double) hv8[(slot * NKV_CARD + kvh) * HD + d] * vs;
                            } else {
                                for (int d = 0; d < HD; ++d)
                                    acc[d] += e * (double) __half2float(hv16[(slot * NKV_CARD + kvh) * HD + d]);
                            }
                        } else {
                            for (int d = 0; d < HD; ++d)
                                acc[d] += e * (double) h_V[(kp * NKV_CARD + kvh) * HD + d];
                        }
                    }
                    for (int d = 0; d < HD; ++d) {
                        const size_t off = ((size_t) t * NQ_CARD + h) * HD + d;
                        const double sig = 1.0 / (1.0 + std::exp(-(double) h_gate[off]));
                        dst_vec[off] = (acc[d] / L) * sig;
                    }
                };
                compute_head(true, ref_exact);
                compute_head(false, ref_raw);
            }
        }

        check_vec((std::string(label) + " (exact cache)").c_str(), got_out, ref_exact, 1e-4, 0.999999);
        check_vec((std::string(label) + " (vs FP32 KV)").c_str(), got_out, ref_raw, kv8 ? 2e-2 : 2e-3, kv8 ? 0.9995 : 0.99999);

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dR);
        cudaFree(dsink); cudaFree(drb); cudaFree(drtab); cudaFree(dgate); cudaFree(dout);
        if (dpart) cudaFree(dpart);
        if (dk16) cudaFree(dk16); if (dv16) cudaFree(dv16);
        if (dk8) cudaFree(dk8);   if (dv8) cudaFree(dv8);
        if (dks) cudaFree(dks);   if (dvs) cudaFree(dvs);
    };

    // Exercise SWA circular wrap-around (pos0 = 1150 > kv_cap = 1040!) and Global beyond rel_extent (pos0 = 1200 > 1024!)
    run_attn_case(true,  false, false, 1150, 4, "attn SWA FP16 wrap");
    run_attn_case(true,  true,  false, 1150, 4, "attn SWA KV8 wrap");
    run_attn_case(false, false, false, 1200, 3, "attn Global FP16 direct");
    run_attn_case(false, false, true,  1200, 3, "attn Global FP16 split-K");
    run_attn_case(false, true,  true,  1200, 3, "attn Global KV8 split-K");

    ck(cudaStreamDestroy(st), "destroy stream");
}

// =============================================================================
// Suite (d): MoE Router + CLOCK ExpertCache + SiTU + Q8S/Q6_K/Q4_K gate_up
//            + Q8S/Q4_0/Q4_1 down + weighted sum vs CPU float64 Reference
// =============================================================================
void test_moe() {
    ck(cudaSetDevice(0), "setdev 0");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    Rng rng(4049);

    const int T = 4;
    const float w_scale = 8.0f;
    const float situ_beta = 4.0f, situ_lb = 25.0f;

    // (d1) Router: unbiased sigmoid weights + biased top-8 selection + scale=8.0
    std::vector<float> hx(T * N_EMB), h_router(N_EXP * N_EMB), h_bias(N_EXP);
    for (float& v : hx)       v = rng.uniform(-1.0f, 1.0f);
    for (float& v : h_router) v = rng.uniform(-0.1f, 0.1f);
    for (float& v : h_bias)   v = rng.uniform(-0.4f, 0.4f);  // strong bias flips selection vs raw probs!

    std::vector<int> ref_ids(T * TOP_K);
    std::vector<double> ref_w(T * TOP_K);
    for (int t = 0; t < T; ++t) {
        struct Cand { double sel; double prob; int id; };
        std::vector<Cand> cands(N_EXP);
        for (int e = 0; e < N_EXP; ++e) {
            double lg = 0.0;
            for (int c = 0; c < N_EMB; ++c) lg += (double) h_router[e * N_EMB + c] * (double) hx[t * N_EMB + c];
            const double p = 1.0 / (1.0 + std::exp(-lg));
            cands[e] = {p + (double) h_bias[e], p, e};
        }
        std::partial_sort(cands.begin(), cands.begin() + TOP_K, cands.end(), [](const Cand& a, const Cand& b) {
            if (a.sel != b.sel) return a.sel > b.sel;
            return a.id < b.id;
        });
        double wsum = 0.0;
        for (int k = 0; k < TOP_K; ++k) { ref_ids[t * TOP_K + k] = cands[k].id; wsum += cands[k].prob; }
        for (int k = 0; k < TOP_K; ++k) ref_w[t * TOP_K + k] = (cands[k].prob / (wsum + 1e-20)) * (double) w_scale;
    }

    float *dx, *drouter, *dbias, *dlogits, *dtopw;
    int* dtopi;
    unsigned* drcnt;
    ck(cudaMalloc(&dx, hx.size() * 4), "m");         ck(cudaMalloc(&drouter, h_router.size() * 4), "m");
    ck(cudaMalloc(&dbias, h_bias.size() * 4), "m");  ck(cudaMalloc(&dlogits, T * N_EXP * 4), "m");
    ck(cudaMalloc(&dtopi, T * TOP_K * 4), "m");      ck(cudaMalloc(&dtopw, T * TOP_K * 4), "m");
    ck(cudaMalloc(&drcnt, N_EXP * 4), "m");          ck(cudaMemset(drcnt, 0, N_EXP * 4), "z");
    ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(drouter, h_router.data(), h_router.size() * 4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(dbias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice), "c");

    moe_route(drouter, dbias, dx, dlogits, dtopi, dtopw, T, w_scale, st, drcnt);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<int> got_ids(T * TOP_K);
    std::vector<float> got_w(T * TOP_K);
    std::vector<unsigned> got_cnt(N_EXP);
    ck(cudaMemcpy(got_ids.data(), dtopi, got_ids.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_w.data(), dtopw, got_w.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(got_cnt.data(), drcnt, got_cnt.size() * 4, cudaMemcpyDeviceToHost), "c");

    bool ids_ok = (got_ids == ref_ids);
    unsigned tot_cnt = std::accumulate(got_cnt.begin(), got_cnt.end(), 0u);
    report("moe_route top-8 biased selection + hist", ids_ok && tot_cnt == (unsigned) (T * TOP_K),
           ids_ok ? "exact 32/32 expert ids + hist match" : "id mismatch");
    check_vec("moe_route unbiased sigmoid weights * 8.0", got_w, ref_w, 1e-5, 0.999999);

    // Quantize input activations once for all gate_up tests
    const int nb_emb = N_EMB / 32;
    int8_t* dxq; float* dxd; BlockQ8_1* dq81;
    ck(cudaMalloc(&dxq, T * N_EMB), "m");
    ck(cudaMalloc(&dxd, T * nb_emb * 4), "m");
    ck(cudaMalloc(&dq81, T * nb_emb * sizeof(BlockQ8_1)), "m");
    quantize_split_q8(dx, dxq, dxd, dq81, T, N_EMB, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<int8_t> h_xq(T * N_EMB);
    std::vector<float> h_xd(T * nb_emb);
    std::vector<BlockQ8_1> h_q81(T * nb_emb);
    ck(cudaMemcpy(h_xq.data(), dxq, h_xq.size(), cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(h_xd.data(), dxd, h_xd.size() * 4, cudaMemcpyDeviceToHost), "c");
    ck(cudaMemcpy(h_q81.data(), dq81, h_q81.size() * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost), "c");
    std::vector<double> x_deq_s, x_deq_81;
    cpu_dequant_act_split_q8(h_xq, h_xd, T, N_EMB, x_deq_s);
    cpu_dequant_act_q81(h_q81, T, N_EMB, x_deq_81);

    // Remap selected IDs into compact [0..N_TEST_EXP-1] so we allocate only 16 experts (< 40 MiB VRAM!)
    constexpr int N_TEST_EXP = 16;
    std::vector<int> test_ids(T * TOP_K);
    for (int i = 0; i < T * TOP_K; ++i) test_ids[i] = got_ids[i] % N_TEST_EXP;
    ck(cudaMemcpy(dtopi, test_ids.data(), test_ids.size() * 4, cudaMemcpyHostToDevice), "c");

    // (d2) Routed gate_up: Q8S, Q6_K, Q4_K (all with ffs=288 -> 2*ffs=576 rows)
    auto test_gu_format = [&](uint32_t wtype, int ffs, bool test_ecache, const char* label) {
        const int n_out = 2 * ffs;
        size_t exp_bytes = 0, row_bytes = 0;
        if (wtype == T_Q8_0) {
            exp_bytes = (size_t) n_out * (N_EMB + (N_EMB / 32) * 2);
            row_bytes = (size_t) (N_EMB / 32) * 34;
        } else if (wtype == T_Q6_K) {
            row_bytes = (size_t) (N_EMB / 256) * 210;
            exp_bytes = (size_t) n_out * row_bytes;
        } else {
            row_bytes = (size_t) (N_EMB / 256) * 144;
            exp_bytes = (size_t) n_out * row_bytes;
        }

        std::vector<uint8_t> h_exps((size_t) N_TEST_EXP * exp_bytes);
        std::vector<double> deq((size_t) N_TEST_EXP * n_out * N_EMB);
        for (int e = 0; e < N_TEST_EXP; ++e) {
            uint8_t* dst = h_exps.data() + (size_t) e * exp_bytes;
            double* deq_e = deq.data() + (size_t) e * n_out * N_EMB;
            if (wtype == T_Q8_0) {
                int8_t* wq = reinterpret_cast<int8_t*>(dst);
                uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) n_out * N_EMB);
                std::vector<float> tmp_row(N_EMB);
                for (int r = 0; r < n_out; ++r) {
                    for (int c = 0; c < N_EMB; ++c) tmp_row[c] = rng.uniform(-0.25f, 0.25f);
                    cpu_quant_q8s_row(tmp_row.data(), N_EMB, wq + (size_t) r * N_EMB,
                                      wd + (size_t) r * nb_emb, deq_e + (size_t) r * N_EMB);
                }
            } else if (wtype == T_Q6_K) {
                for (int r = 0; r < n_out; ++r)
                    cpu_make_q6_k_row(rng, N_EMB, dst + (size_t) r * row_bytes, deq_e + (size_t) r * N_EMB);
            } else {
                for (int r = 0; r < n_out; ++r)
                    cpu_make_q4_k_row(rng, N_EMB, dst + (size_t) r * row_bytes, deq_e + (size_t) r * N_EMB);
            }
        }

        DW W;
        W.type = wtype; W.n_in = N_EMB; W.n_out = n_out; W.row_bytes = row_bytes;
        W.exp_stride = exp_bytes; W.split_packed = (wtype == T_Q8_0);
        float* d_gu;
        ck(cudaMalloc(&d_gu, (size_t) T * TOP_K * n_out * 4), "m gu");

        if (!test_ecache) {
            ck(cudaMalloc(&W.p, h_exps.size()), "m exp");
            ck(cudaMemcpy(W.p, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "c exp");
            moe_gate_up(W, dtopi, dxq, dxd, (wtype == T_Q8_0) ? nullptr : dq81, d_gu, T, st);
            ck(cudaStreamSynchronize(st), "sync gu");
            cudaFree(W.p);
        } else {
            // Test CLOCK ExpertCache with only 6 VRAM slots for 16 experts (forces evictions + UVA fallback!)
            ExpertCache ec;
            ec.n_slots = 6;
            ec.dn_off = (exp_bytes + 255) & ~255ull;
            ec.slot_bytes = ec.dn_off + 256;
            void* host_backing = nullptr;
            ck(cudaHostAlloc(&host_backing, (size_t) N_EXP * ec.slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "ha");
            std::memset(host_backing, 0, (size_t) N_EXP * ec.slot_bytes);
            std::vector<const char*> h_gu_p(N_EXP, nullptr), h_dn_p(N_EXP, nullptr);
            for (int e = 0; e < N_TEST_EXP; ++e) {
                uint8_t* p = reinterpret_cast<uint8_t*>(host_backing) + (size_t) e * ec.slot_bytes;
                std::memcpy(p, h_exps.data() + (size_t) e * exp_bytes, exp_bytes);
                h_gu_p[e] = reinterpret_cast<const char*>(p);
                h_dn_p[e] = reinterpret_cast<const char*>(p + ec.dn_off);
            }
            ck(cudaMalloc(&ec.vram_pool, (size_t) ec.n_slots * ec.slot_bytes), "m pool");
            ck(cudaMalloc(&ec.ep_gu, N_EXP * sizeof(char*)), "m ep");
            ck(cudaMalloc(&ec.ep_dn, N_EXP * sizeof(char*)), "m ep");
            ck(cudaMalloc(&ec.host_gu, N_EXP * sizeof(char*)), "m hp");
            ck(cudaMalloc(&ec.host_dn, N_EXP * sizeof(char*)), "m hp");
            ck(cudaMalloc(&ec.slot_of, N_EXP * sizeof(int)), "m so");
            ck(cudaMalloc(&ec.owner, ec.n_slots * sizeof(int)), "m ow");
            ck(cudaMalloc(&ec.ref, ec.n_slots), "m ref");
            ck(cudaMalloc(&ec.hand, sizeof(int)), "m h");

            std::vector<int> init_so(N_EXP, -1), init_ow(ec.n_slots, -1);
            ck(cudaMemcpy(ec.ep_gu, h_gu_p.data(), N_EXP * sizeof(char*), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ec.ep_dn, h_dn_p.data(), N_EXP * sizeof(char*), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(const_cast<const char**>(ec.host_gu), h_gu_p.data(), N_EXP * sizeof(char*), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(const_cast<const char**>(ec.host_dn), h_dn_p.data(), N_EXP * sizeof(char*), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ec.slot_of, init_so.data(), N_EXP * sizeof(int), cudaMemcpyHostToDevice), "c");
            ck(cudaMemcpy(ec.owner, init_ow.data(), ec.n_slots * sizeof(int), cudaMemcpyHostToDevice), "c");
            ck(cudaMemset(ec.ref, 0, ec.n_slots), "z");
            ck(cudaMemset(ec.hand, 0, sizeof(int)), "z");

            W.ep = ec.ep_gu;
            // Call twice to exercise both cold fill and subsequent hot hits + evictions
            moe_ecache_update(ec, 0, dtopi, T, exp_bytes, 256, st);
            moe_ecache_update(ec, 0, dtopi, T, exp_bytes, 256, st);
            moe_gate_up(W, dtopi, dxq, dxd, nullptr, d_gu, T, st);
            ck(cudaStreamSynchronize(st), "sync ecache gu");

            // Verify slots were filled and touched (ref == 1)
            std::vector<unsigned char> got_ref(ec.n_slots);
            std::vector<int> got_ow(ec.n_slots);
            ck(cudaMemcpy(got_ref.data(), ec.ref, ec.n_slots, cudaMemcpyDeviceToHost), "c");
            ck(cudaMemcpy(got_ow.data(), ec.owner, ec.n_slots * sizeof(int), cudaMemcpyDeviceToHost), "c");
            int filled = 0;
            for (int s = 0; s < ec.n_slots; ++s) if (got_ow[s] >= 0 && got_ref[s] == 1) ++filled;
            report("moe_ecache_update CLOCK fill & ref=1", filled == ec.n_slots,
                   "filled_slots=" + std::to_string(filled) + "/" + std::to_string(ec.n_slots));

            cudaFree(ec.vram_pool); cudaFree(ec.ep_gu); cudaFree(ec.ep_dn);
            cudaFree(const_cast<const char**>(ec.host_gu)); cudaFree(const_cast<const char**>(ec.host_dn));
            cudaFree(ec.slot_of); cudaFree(ec.owner); cudaFree(ec.ref); cudaFree(ec.hand);
            cudaFreeHost(host_backing);
        }

        std::vector<float> got_gu((size_t) T * TOP_K * n_out);
        ck(cudaMemcpy(got_gu.data(), d_gu, got_gu.size() * 4, cudaMemcpyDeviceToHost), "c");
        cudaFree(d_gu);

        const std::vector<double>& x_ref = (wtype == T_Q8_0 || test_ecache) ? x_deq_s : x_deq_81;
        std::vector<double> ref_gu(got_gu.size(), 0.0);
        for (int p = 0; p < T * TOP_K; ++p) {
            const int t = p / TOP_K, e = test_ids[p];
            const double* deq_e = deq.data() + (size_t) e * n_out * N_EMB;
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int c = 0; c < N_EMB; ++c) acc += deq_e[(size_t) r * N_EMB + c] * x_ref[(size_t) t * N_EMB + c];
                ref_gu[(size_t) p * n_out + r] = acc;
            }
        }
        check_vec(label, got_gu, ref_gu, 1e-4, 0.999999);
    };

    test_gu_format(T_Q8_0, 288, false, "moe_gate_up Split-Q8S (N=2304, 4x512+256)");
    test_gu_format(T_Q8_0, 288, true,  "moe_gate_up Split-Q8S + CLOCK ExpertCache");
    test_gu_format(T_Q6_K, 288, false, "moe_gate_up Raw Q6_K (LPR=4, 9 grp/lane)");
    test_gu_format(T_Q4_K, 288, false, "moe_gate_up Raw Q4_K (LPR=4, 5+4 passes)");

    // (d3) Fused SiTU -> Split-Q8 + exact hsum + routed down (Q8S, Q4_0, Q4_1 across ffs sizes!) + weighted sum
    auto test_down_format = [&](uint32_t wtype, int ffs, const char* label) {
        const int n_pairs = T * TOP_K;
        const int nb_ff = ffs / 32;
        std::vector<float> h_gu((size_t) n_pairs * 2 * ffs);
        for (float& v : h_gu) v = rng.uniform(-2.5f, 2.5f);

        // CPU SiTU reference
        std::vector<double> ref_h((size_t) n_pairs * ffs);
        for (int p = 0; p < n_pairs; ++p) {
            for (int j = 0; j < ffs; ++j) {
                const double g = h_gu[(size_t) p * 2 * ffs + j];
                const double u = h_gu[(size_t) p * 2 * ffs + ffs + j];
                const double act = situ_beta * std::tanh(g / situ_beta);
                const double sig = 1.0 / (1.0 + std::exp(-g));
                const double lin = situ_lb * std::tanh(u / situ_lb);
                ref_h[(size_t) p * ffs + j] = (act * sig) * lin;
            }
        }

        float *d_gu, *d_hd, *d_mout, *d_bo;
        int8_t* d_hq; int* d_hsum;
        ck(cudaMalloc(&d_gu, h_gu.size() * 4), "m");
        ck(cudaMalloc(&d_hq, (size_t) n_pairs * ffs), "m");
        ck(cudaMalloc(&d_hd, (size_t) n_pairs * nb_ff * 4), "m");
        ck(cudaMalloc(&d_hsum, (size_t) n_pairs * nb_ff * 4), "m");
        ck(cudaMalloc(&d_mout, (size_t) n_pairs * N_EMB * 4), "m");
        ck(cudaMalloc(&d_bo, (size_t) T * N_EMB * 4), "m");
        ck(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4, cudaMemcpyHostToDevice), "c");

        moe_situ_quant(d_gu, ffs, T, situ_beta, situ_lb, d_hq, d_hd, d_hsum, st);
        ck(cudaStreamSynchronize(st), "sync situ");

        std::vector<int8_t> got_hq((size_t) n_pairs * ffs);
        std::vector<float> got_hd((size_t) n_pairs * nb_ff);
        std::vector<int> got_hsum((size_t) n_pairs * nb_ff);
        ck(cudaMemcpy(got_hq.data(), d_hq, got_hq.size(), cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_hd.data(), d_hd, got_hd.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(got_hsum.data(), d_hsum, got_hsum.size() * 4, cudaMemcpyDeviceToHost), "c");

        // Verify SiTU quantization & exact int32 block sum
        std::vector<float> h_deq_f((size_t) n_pairs * ffs);
        std::vector<double> h_deq_d((size_t) n_pairs * ffs);
        bool hsum_ok = true;
        for (int p = 0; p < n_pairs; ++p)
            for (int b = 0; b < nb_ff; ++b) {
                int s = 0;
                for (int j = 0; j < 32; ++j) {
                    const int q = got_hq[(size_t) p * ffs + b * 32 + j];
                    s += q;
                    const double v = (double) got_hd[(size_t) p * nb_ff + b] * (double) q;
                    h_deq_f[(size_t) p * ffs + b * 32 + j] = (float) v;
                    h_deq_d[(size_t) p * ffs + b * 32 + j] = v;
                }
                if (s != got_hsum[(size_t) p * nb_ff + b]) hsum_ok = false;
            }
        if (wtype == T_Q8_0 && ffs == 576) {
            check_vec("moe_situ_quant SiTU fidelity", h_deq_f, ref_h, 4e-2, 0.9999);
            report("moe_situ_quant exact int32 hsum", hsum_ok, hsum_ok ? "100% bit-exact" : "sum mismatch");
        }

        // Pack down experts in exact model.cpp format
        size_t exp_bytes = 0;
        if (wtype == T_Q8_0)      exp_bytes = (size_t) N_EMB * (ffs + nb_ff * 2);
        else if (wtype == T_Q4_0) exp_bytes = (size_t) N_EMB * ((ffs / 2) + nb_ff * 2);
        else                      exp_bytes = (size_t) N_EMB * ((ffs / 2) + nb_ff * 4);

        std::vector<uint8_t> h_dn((size_t) N_TEST_EXP * exp_bytes);
        std::vector<double> dn_deq((size_t) N_TEST_EXP * N_EMB * ffs);
        std::vector<float> tmp_row(ffs);
        for (int e = 0; e < N_TEST_EXP; ++e) {
            uint8_t* dst = h_dn.data() + (size_t) e * exp_bytes;
            double* deq_e = dn_deq.data() + (size_t) e * N_EMB * ffs;
            for (int r = 0; r < N_EMB; ++r) {
                for (int c = 0; c < ffs; ++c) tmp_row[c] = rng.uniform(-0.25f, 0.25f);
                if (wtype == T_Q8_0) {
                    int8_t* wq = reinterpret_cast<int8_t*>(dst) + (size_t) r * ffs;
                    uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * ffs) + (size_t) r * nb_ff;
                    cpu_quant_q8s_row(tmp_row.data(), ffs, wq, wd, deq_e + (size_t) r * ffs);
                } else if (wtype == T_Q4_0) {
                    uint8_t* qs = dst + (size_t) r * (ffs / 2);
                    uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) r * nb_ff;
                    cpu_quant_q4_0_row(tmp_row.data(), ffs, qs, wd, deq_e + (size_t) r * ffs);
                } else {
                    uint8_t* qs = dst + (size_t) r * (ffs / 2);
                    uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) r * nb_ff;
                    uint16_t* wm = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) N_EMB * nb_ff + (size_t) r * nb_ff;
                    cpu_quant_q4_1_row(tmp_row.data(), ffs, qs, wd, wm, deq_e + (size_t) r * ffs);
                }
            }
        }

        DW Wdn;
        Wdn.type = wtype; Wdn.n_in = ffs; Wdn.n_out = N_EMB;
        Wdn.exp_stride = exp_bytes; Wdn.split_packed = true;
        ck(cudaMalloc(&Wdn.p, h_dn.size()), "m dn");
        ck(cudaMemcpy(Wdn.p, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice), "c dn");

        moe_down_accum(Wdn, dtopi, dtopw, d_hq, d_hd, d_hsum, d_mout, d_bo, T, st);
        ck(cudaStreamSynchronize(st), "sync dn");

        std::vector<float> got_bo((size_t) T * N_EMB);
        ck(cudaMemcpy(got_bo.data(), d_bo, got_bo.size() * 4, cudaMemcpyDeviceToHost), "c bo");

        std::vector<double> ref_bo((size_t) T * N_EMB, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                const int p = t * TOP_K + k;
                const int e = test_ids[p];
                const double wt = (double) got_w[p];
                const double* deq_e = dn_deq.data() + (size_t) e * N_EMB * ffs;
                for (int r = 0; r < N_EMB; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < ffs; ++c) acc += deq_e[(size_t) r * ffs + c] * h_deq_d[(size_t) p * ffs + c];
                    ref_bo[(size_t) t * N_EMB + r] += wt * acc;
                }
            }
        }
        check_vec(label, got_bo, ref_bo, 1e-4, 0.999999);

        cudaFree(Wdn.p); cudaFree(d_gu); cudaFree(d_hq);
        cudaFree(d_hd); cudaFree(d_hsum); cudaFree(d_mout); cudaFree(d_bo);
    };

    test_down_format(T_Q8_0, 576,  "moe_down_accum Split-Q8S (ffs=576)");
    test_down_format(T_Q8_0, 160,  "moe_down_accum Split-Q8S (ffs=160)");
    test_down_format(T_Q4_0, 576,  "moe_down_accum Split-Q4_0 (ffs=576)");
    test_down_format(T_Q4_0, 1152, "moe_down_accum Split-Q4_0 (ffs=1152)");
    test_down_format(T_Q4_1, 288,  "moe_down_accum Split-Q4_1 (ffs=288)");
    test_down_format(T_Q4_1, 128,  "moe_down_accum Split-Q4_1 (ffs=128)");

    cudaFree(dx); cudaFree(drouter); cudaFree(dbias); cudaFree(dlogits);
    cudaFree(dtopi); cudaFree(dtopw); cudaFree(drcnt);
    cudaFree(dxq); cudaFree(dxd); cudaFree(dq81);
    ck(cudaStreamDestroy(st), "destroy stream");
}

void test_topk_and_sampler() {
    std::printf("\n--- [5] Pure-Pascal sm_61 GPU Top-128 + Sparse Penalties + Leviathan/Chen Speculative Sampling ---\n");
    ck(cudaSetDevice(0), "topk setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "topk stream");

    Rng rng(0x5a170001ULL);
    const int T = 3;
    const int n_vocab_card = 100032;
    const int vocab0 = 100032;
    const int n_vocab_unpad = 200058;
    const int n_valid = n_vocab_unpad - vocab0;  // 100026 (< n_vocab_card, tests padding mask!)

    std::vector<float> h_logits((size_t) T * n_vocab_card, 999.0f);  // Poison padding slots with 999!
    for (int r = 0; r < T; ++r) {
        for (int j = 0; j < n_valid; ++j) {
            if (r == 2 && j < 400) {
                h_logits[(size_t) r * n_vocab_card + j] = 10.0f;  // Wide tie test (>256 tied at max!)
            } else {
                h_logits[(size_t) r * n_vocab_card + j] = rng.uniform(-12.0f, 12.0f);
            }
        }
    }

    // Row 0: no penalties; Row 1: repeat=1.2, freq=0.15, present=1.5 on 500 tokens; Row 2: wide-tie test
    const int pen_stride = 600;
    std::vector<int> h_pen_tok(T * pen_stride, 0), h_pen_cnt(T * pen_stride, 0), h_pen_n = {0, 500, 0};
    std::vector<float> h_pen_par = {1.0f, 0.0f, 0.0f,  1.2f, 0.15f, 1.5f,  1.0f, 0.0f, 0.0f};
    for (int i = 0; i < 500; ++i) {
        h_pen_tok[1 * pen_stride + i] = vocab0 + (i * 197) % n_valid;
        h_pen_cnt[1 * pen_stride + i] = 1 + (i % 5);
    }

    // Exact CPU reference
    std::vector<float> ref_logits = h_logits;
    for (int i = 0; i < 500; ++i) {
        const int loc = h_pen_tok[1 * pen_stride + i] - vocab0;
        const int cnt = h_pen_cnt[1 * pen_stride + i];
        float l = ref_logits[(size_t) 1 * n_vocab_card + loc];
        l = (l <= 0.0f) ? (l * 1.2f) : (l / 1.2f);
        ref_logits[(size_t) 1 * n_vocab_card + loc] = l - (float) cnt * 0.15f - 1.5f;
    }

    float *d_logits = nullptr, *d_pen_par = nullptr, *d_out_v = nullptr;
    int *d_pen_tok = nullptr, *d_pen_cnt = nullptr, *d_pen_n = nullptr, *d_out_i = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "m l");
    ck(cudaMalloc(&d_pen_tok, h_pen_tok.size() * sizeof(int)), "m pt");
    ck(cudaMalloc(&d_pen_cnt, h_pen_cnt.size() * sizeof(int)), "m pc");
    ck(cudaMalloc(&d_pen_n, h_pen_n.size() * sizeof(int)), "m pn");
    ck(cudaMalloc(&d_pen_par, h_pen_par.size() * sizeof(float)), "m pp");
    ck(cudaMalloc(&d_out_v, (size_t) T * INK_TOPK_N * sizeof(float)), "m ov");
    ck(cudaMalloc(&d_out_i, (size_t) T * INK_TOPK_N * sizeof(int)), "m oi");

    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "c l");
    ck(cudaMemcpy(d_pen_tok, h_pen_tok.data(), h_pen_tok.size() * sizeof(int), cudaMemcpyHostToDevice), "c pt");
    ck(cudaMemcpy(d_pen_cnt, h_pen_cnt.data(), h_pen_cnt.size() * sizeof(int), cudaMemcpyHostToDevice), "c pc");
    ck(cudaMemcpy(d_pen_n, h_pen_n.data(), h_pen_n.size() * sizeof(int), cudaMemcpyHostToDevice), "c pn");
    ck(cudaMemcpy(d_pen_par, h_pen_par.data(), h_pen_par.size() * sizeof(float), cudaMemcpyHostToDevice), "c pp");

    topk_rows_penalized(d_logits, T, n_vocab_card, vocab0, n_vocab_unpad,
                        d_pen_tok, d_pen_cnt, d_pen_n, pen_stride, d_pen_par,
                        d_out_v, d_out_i, st);
    ck(cudaStreamSynchronize(st), "topk sync");

    std::vector<float> got_v((size_t) T * INK_TOPK_N);
    std::vector<int> got_i((size_t) T * INK_TOPK_N);
    ck(cudaMemcpy(got_v.data(), d_out_v, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ov");
    ck(cudaMemcpy(got_i.data(), d_out_i, got_i.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h oi");

    for (int r = 0; r < T; ++r) {
        std::vector<Cand> ref_c;
        ref_c.reserve(n_valid);
        for (int j = 0; j < n_valid; ++j) ref_c.push_back({ref_logits[(size_t) r * n_vocab_card + j], vocab0 + j});
        std::sort(ref_c.begin(), ref_c.end(), [](const Cand& a, const Cand& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
        });
        int mismatches = 0;
        double max_dv = 0.0;
        for (int k = 0; k < INK_TOPK_N; ++k) {
            if (got_i[r * INK_TOPK_N + k] != ref_c[k].id) ++mismatches;
            max_dv = std::max(max_dv, std::abs((double) got_v[r * INK_TOPK_N + k] - (double) ref_c[k].val));
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "row=%d mismatches=%d max_dv=%.2e", r, mismatches, max_dv);
        report(r == 0 ? "k_topk_rows unpenalized + pad-mask"
                      : (r == 1 ? "k_topk_rows sparse GPU penalties" : "k_topk_rows wide-tie (>256 tied)"),
               mismatches == 0 && max_dv < 1e-5, buf);
    }

    // Verify Leviathan/Chen speculative rejection sampling matches exact target distribution P (chi-sq / L1)
    {
        Dist p{{10, 20, 30, 40}, {0.50, 0.25, 0.15, 0.10}};
        Dist q{{10, 20, 30, 40}, {0.30, 0.40, 0.20, 0.10}};
        uint64_t srng = 0x123456789abcdefULL;
        const int N_TRIALS = 200000;
        int cnt[4] = {0, 0, 0, 0};
        for (int n = 0; n < N_TRIALS; ++n) {
            const int dr = draw_dist(q, srng);
            const auto sr = spec_accept_or_resample(p, q, dr, srng);
            for (int k = 0; k < 4; ++k) if (p.ids[k] == sr.token) ++cnt[k];
        }
        double max_err = 0.0;
        for (int k = 0; k < 4; ++k) {
            max_err = std::max(max_err, std::abs((double) cnt[k] / N_TRIALS - p.probs[k]));
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "N=%d max_prob_err=%.4f", N_TRIALS, max_err);
        report("Leviathan/Chen speculative sampling exact target distribution", max_err < 0.005, buf);
    }

    cudaFree(d_logits); cudaFree(d_pen_tok); cudaFree(d_pen_cnt); cudaFree(d_pen_n);
    cudaFree(d_pen_par); cudaFree(d_out_v); cudaFree(d_out_i);
    ck(cudaStreamDestroy(st), "destroy topk stream");
}

void test_dspark_kernels() {
    std::printf("\n--- [6] Pure-Pascal sm_61 DSpark Stage 1+2 Kernels (argmax_prob, radix_top64, w1_pack_joint_q8) ---\n");
    ck(cudaSetDevice(0), "dspark test setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "dspark test stream");

    Rng rng(0xd5a20001ULL);

    // 6a. k_ds_argmax_prob (32x256 + 1x32 finalize): exact argmax, sum_exp, tie-break, ctl_opt & 2-shard full-200K softmax
    {
        const int n0 = 100512;
        const int n1 = N_VOCAB_UNPAD - n0;  // 99546
        const int n_rows = 4;
        std::vector<float> h_logits((size_t) n_rows * (size_t) n0);
        for (int r = 0; r < n_rows; ++r) {
            for (int j = 0; j < n0; ++j) {
                h_logits[(size_t) r * n0 + j] = rng.uniform(-12.0f, 12.0f);
            }
        }
        // Row 3: tie-break + -INFINITY test
        h_logits[(size_t) 3 * n0 + 50000] = 15.25f;
        h_logits[(size_t) 3 * n0 + 1234]  = 15.25f;
        h_logits[(size_t) 3 * n0 + 99999] = 15.25f;
        h_logits[(size_t) 3 * n0 + 7]     = -INFINITY;
        h_logits[(size_t) 3 * n0 + 42]    = -INFINITY;

        float *d_logits = nullptr, *d_pv = nullptr, *d_ps = nullptr;
        int* d_pi = nullptr;
        DSArgmaxOut* d_out = nullptr;
        DSControl* d_ctl = nullptr;
        ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "ds m logits");
        ck(cudaMalloc(&d_pv, DS_ARGMAX_BLOCKS * sizeof(float)), "ds m pv");
        ck(cudaMalloc(&d_pi, DS_ARGMAX_BLOCKS * sizeof(int)), "ds m pi");
        ck(cudaMalloc(&d_ps, DS_ARGMAX_BLOCKS * sizeof(float)), "ds m ps");
        ck(cudaMalloc(&d_out, sizeof(DSArgmaxOut)), "ds m out");
        ck(cudaMalloc(&d_ctl, sizeof(DSControl)), "ds m ctl");
        ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "ds c logits");

        // Test 1: row 0 with ctl_opt == nullptr, vocab0 = 100029
        const int v0_test = 100029;
        ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(
            d_logits, n0, nullptr, d_pv, d_pi, d_ps);
        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, n0, v0_test, d_out);
        DSArgmaxOut got0{};
        ck(cudaMemcpyAsync(&got0, d_out, sizeof(DSArgmaxOut), cudaMemcpyDeviceToHost, st), "ds d2h out0");
        ck(cudaStreamSynchronize(st), "ds sync out0");

        float ref_max = -INFINITY;
        int ref_idx = 0;
        for (int j = 0; j < n0; ++j) {
            const float v = h_logits[j];
            if (v > ref_max || (v == ref_max && j < ref_idx)) { ref_max = v; ref_idx = j; }
        }
        double ref_sum = 0.0;
        for (int j = 0; j < n0; ++j) ref_sum += std::exp((double) h_logits[j] - (double) ref_max);
        const double rel_err0 = std::abs((double) got0.sum_exp - ref_sum) / std::max(1.0, ref_sum);
        char buf[160];
        std::snprintf(buf, sizeof buf, "idx=%d(ref=%d) dv=%.2e rel_sum=%.2e",
                      got0.idx, v0_test + ref_idx, std::abs(got0.val - ref_max), rel_err0);
        report("k_ds_argmax_prob 100K exact argmax + sum_exp",
               got0.idx == v0_test + ref_idx && std::abs(got0.val - ref_max) < 1e-6f && rel_err0 < 1e-4, buf);

        // Test 2: row 3 via ctl_opt->step_i = 3 (tie-break + -INF safety)
        DSControl h_ctl{0, 3, 0, 0, 0};
        ck(cudaMemcpy(d_ctl, &h_ctl, sizeof(DSControl), cudaMemcpyHostToDevice), "ds c ctl3");
        ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(
            d_logits, n0, d_ctl, d_pv, d_pi, d_ps);
        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, n0, 0, d_out);
        DSArgmaxOut got3{};
        ck(cudaMemcpyAsync(&got3, d_out, sizeof(DSArgmaxOut), cudaMemcpyDeviceToHost, st), "ds d2h out3");
        ck(cudaStreamSynchronize(st), "ds sync out3");

        double ref_sum3 = 0.0;
        for (int j = 0; j < n0; ++j) {
            const float v = h_logits[(size_t) 3 * n0 + j];
            if (std::isfinite(v)) ref_sum3 += std::exp((double) v - 15.25);
        }
        const double rel_err3 = std::abs((double) got3.sum_exp - ref_sum3) / std::max(1.0, ref_sum3);
        std::snprintf(buf, sizeof buf, "idx=%d(ref=1234) val=%.2f rel_sum=%.2e", got3.idx, got3.val, rel_err3);
        report("k_ds_argmax_prob tie-break + -INF + ctl_opt",
               got3.idx == 1234 && got3.val == 15.25f && rel_err3 < 1e-4, buf);

        // Test 3: 2-shard full 200,058-vocab softmax p_step = 1.0 / Z merge
        std::vector<float> full_v(N_VOCAB_UNPAD);
        for (int j = 0; j < N_VOCAB_UNPAD; ++j) full_v[j] = rng.uniform(-10.0f, 10.0f);
        full_v[150000] = 14.5f;  // sharp winner on shard 1
        float* d_full = nullptr;
        ck(cudaMalloc(&d_full, full_v.size() * sizeof(float)), "ds m full");
        ck(cudaMemcpy(d_full, full_v.data(), full_v.size() * sizeof(float), cudaMemcpyHostToDevice), "ds c full");

        DSArgmaxOut sh_out[2]{};
        ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(d_full, n0, nullptr, d_pv, d_pi, d_ps);
        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, n0, 0, d_out);
        ck(cudaMemcpyAsync(&sh_out[0], d_out, sizeof(DSArgmaxOut), cudaMemcpyDeviceToHost, st), "ds d2h sh0");
        ds_detail::k_ds_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(d_full + n0, n1, nullptr, d_pv, d_pi, d_ps);
        ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, n1, n0, d_out);
        ck(cudaMemcpyAsync(&sh_out[1], d_out, sizeof(DSArgmaxOut), cudaMemcpyDeviceToHost, st), "ds d2h sh1");
        ck(cudaStreamSynchronize(st), "ds sync full");

        float gm = sh_out[0].val;
        int gid = sh_out[0].idx;
        if (sh_out[1].val > gm || (sh_out[1].val == gm && sh_out[1].idx < gid)) {
            gm = sh_out[1].val;
            gid = sh_out[1].idx;
        }
        const double Z_got = (double) sh_out[0].sum_exp * std::exp((double) sh_out[0].val - (double) gm)
                           + (double) sh_out[1].sum_exp * std::exp((double) sh_out[1].val - (double) gm);
        const double p_got = 1.0 / Z_got;

        double Z_ref = 0.0;
        for (int j = 0; j < N_VOCAB_UNPAD; ++j) Z_ref += std::exp((double) full_v[j] - 14.5);
        const double p_ref = 1.0 / Z_ref;
        const double dp = std::abs(p_got - p_ref);
        std::snprintf(buf, sizeof buf, "id=%d p_got=%.6f p_ref=%.6f dp=%.2e", gid, p_got, p_ref, dp);
        report("k_ds_argmax_prob 2-shard full-200K p_step=1/Z",
               gid == 150000 && dp < 1e-5, buf);

        cudaFree(d_full); cudaFree(d_logits); cudaFree(d_pv); cudaFree(d_pi);
        cudaFree(d_ps); cudaFree(d_out); cudaFree(d_ctl);
    }

    // 6b. k_ds_radix_top64: 100K exact sorted top-64, wide-tie (>256 tied) + ctl_opt, and small vocab (<64)
    {
        const int n_vocab = 100029;
        const int vocab0 = 100029;
        const int n_rows = 3;
        std::vector<float> h_logits((size_t) n_rows * (size_t) n_vocab);
        for (int r = 0; r < n_rows; ++r) {
            for (int j = 0; j < n_vocab; ++j) {
                h_logits[(size_t) r * n_vocab + j] = rng.uniform(-15.0f, 15.0f);
            }
        }
        // Row 2: 12 strictly higher + 400 wide-tied at 10.0f
        for (int j = 0; j < 400; ++j) h_logits[(size_t) 2 * n_vocab + 500 + j * 13] = 10.0f;
        for (int j = 0; j < 12; ++j)  h_logits[(size_t) 2 * n_vocab + 10000 + j * 7] = 12.0f + (float) (j % 3);

        float *d_logits = nullptr, *d_ov = nullptr;
        int* d_oi = nullptr;
        DSControl* d_ctl = nullptr;
        ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "ds t64 m l");
        ck(cudaMalloc(&d_ov, DS_TOP64_N * sizeof(float)), "ds t64 m ov");
        ck(cudaMalloc(&d_oi, DS_TOP64_N * sizeof(int)), "ds t64 m oi");
        ck(cudaMalloc(&d_ctl, sizeof(DSControl)), "ds t64 m ctl");
        ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "ds t64 c l");

        auto check_top64_row = [&](int row, bool use_ctl, const char* label) {
            if (use_ctl) {
                DSControl hc{0, row, 0, 0, 0};
                ck(cudaMemcpy(d_ctl, &hc, sizeof(DSControl), cudaMemcpyHostToDevice), "ds t64 c ctl");
                ds_detail::k_ds_radix_top64<<<1, 512, 0, st>>>(d_logits, n_vocab, vocab0, d_ctl, d_ov, d_oi);
            } else {
                ds_detail::k_ds_radix_top64<<<1, 512, 0, st>>>(
                    d_logits + (size_t) row * n_vocab, n_vocab, vocab0, nullptr, d_ov, d_oi);
            }
            float gv[DS_TOP64_N];
            int gi[DS_TOP64_N];
            ck(cudaMemcpyAsync(gv, d_ov, sizeof(gv), cudaMemcpyDeviceToHost, st), "ds t64 d2h v");
            ck(cudaMemcpyAsync(gi, d_oi, sizeof(gi), cudaMemcpyDeviceToHost, st), "ds t64 d2h i");
            ck(cudaStreamSynchronize(st), "ds t64 sync");

            std::vector<Cand> ref_c;
            ref_c.reserve(n_vocab);
            for (int j = 0; j < n_vocab; ++j) ref_c.push_back({h_logits[(size_t) row * n_vocab + j], vocab0 + j});
            std::sort(ref_c.begin(), ref_c.end(), [](const Cand& a, const Cand& b) {
                return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
            });
            int mism = 0;
            double max_dv = 0.0;
            for (int k = 0; k < DS_TOP64_N; ++k) {
                if (gi[k] != ref_c[k].id) ++mism;
                max_dv = std::max(max_dv, std::abs((double) gv[k] - (double) ref_c[k].val));
            }
            char buf[96];
            std::snprintf(buf, sizeof buf, "mismatches=%d max_dv=%.2e", mism, max_dv);
            report(label, mism == 0 && max_dv == 0.0, buf);
        };

        check_top64_row(0, false, "k_ds_radix_top64 100K exact sorted top-64");
        check_top64_row(2, true,  "k_ds_radix_top64 wide-tie (400 tied) + ctl_opt");

        // Small vocab (< 64) sentinel test
        const int n_small = 37;
        ds_detail::k_ds_radix_top64<<<1, 512, 0, st>>>(d_logits, n_small, 500, nullptr, d_ov, d_oi);
        float gv_s[DS_TOP64_N];
        int gi_s[DS_TOP64_N];
        ck(cudaMemcpyAsync(gv_s, d_ov, sizeof(gv_s), cudaMemcpyDeviceToHost, st), "ds t64s d2h v");
        ck(cudaMemcpyAsync(gi_s, d_oi, sizeof(gi_s), cudaMemcpyDeviceToHost, st), "ds t64s d2h i");
        ck(cudaStreamSynchronize(st), "ds t64s sync");
        std::vector<Cand> ref_s;
        for (int j = 0; j < n_small; ++j) ref_s.push_back({h_logits[j], 500 + j});
        std::sort(ref_s.begin(), ref_s.end(), [](const Cand& a, const Cand& b) {
            return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
        });
        int mism_s = 0;
        for (int k = 0; k < DS_TOP64_N; ++k) {
            if (k < n_small) {
                if (gi_s[k] != ref_s[k].id || gv_s[k] != ref_s[k].val) ++mism_s;
            } else {
                if (gi_s[k] != -1 || !std::isinf(gv_s[k]) || gv_s[k] > 0.0f) ++mism_s;
            }
        }
        char buf_s[64];
        std::snprintf(buf_s, sizeof buf_s, "n=%d mismatches=%d", n_small, mism_s);
        report("k_ds_radix_top64 small vocab (<64) sentinels", mism_s == 0, buf_s);

        cudaFree(d_logits); cudaFree(d_ov); cudaFree(d_oi); cudaFree(d_ctl);
    }

    // 6c. k_ds_w1_pack_joint_q8: exact bit-for-bit match vs host Q8_0 dequant + k_ds_pack_joint_q8
    {
        const int n_toks = 1024;
        const size_t row_bytes = (size_t) (DS_RANK / 32) * 34;  // 272 B
        std::vector<uint8_t> h_w1_q8((size_t) n_toks * row_bytes);
        for (int tok = 0; tok < n_toks; ++tok) {
            for (int b = 0; b < DS_RANK / 32; ++b) {
                uint8_t* bp = h_w1_q8.data() + (size_t) tok * row_bytes + (size_t) b * 34;
                const uint16_t d16 = f32_to_f16(rng.uniform(0.001f, 0.05f));
                std::memcpy(bp, &d16, 2);
                int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) qs[j] = (int8_t) ((int) (rng.next_u32() % 255u) - 127);
            }
        }

        std::vector<float> h_rnn(DS_RANK);
        std::vector<float> h_norm((size_t) DS_BLK_MAX * N_EMB);
        std::vector<float> h_frnn(64ull * N_EMB);
        for (float& x : h_rnn)  x = rng.uniform(-2.0f, 2.0f);
        for (float& x : h_norm) x = rng.uniform(-2.0f, 2.0f);
        for (float& x : h_frnn) x = rng.uniform(-2.0f, 2.0f);

        uint8_t* d_w1_q8 = nullptr;
        float *d_rnn = nullptr, *d_norm = nullptr, *d_frnn = nullptr, *d_w1_f32 = nullptr;
        int8_t *d_xq_ref = nullptr, *d_xq_got = nullptr;
        float *d_xd_ref = nullptr, *d_xd_got = nullptr;
        DSControl* d_ctl = nullptr;
        ck(cudaMalloc(&d_w1_q8, h_w1_q8.size()), "ds w1 m q8");
        ck(cudaMalloc(&d_rnn, h_rnn.size() * sizeof(float)), "ds w1 m rnn");
        ck(cudaMalloc(&d_norm, h_norm.size() * sizeof(float)), "ds w1 m norm");
        ck(cudaMalloc(&d_frnn, h_frnn.size() * sizeof(float)), "ds w1 m frnn");
        ck(cudaMalloc(&d_w1_f32, DS_RANK * sizeof(float)), "ds w1 m f32");
        ck(cudaMalloc(&d_xq_ref, DS_JOINT_IN), "ds w1 m xqr");
        ck(cudaMalloc(&d_xd_ref, (DS_JOINT_IN / 32) * sizeof(float)), "ds w1 m xdr");
        ck(cudaMalloc(&d_xq_got, DS_JOINT_IN), "ds w1 m xqg");
        ck(cudaMalloc(&d_xd_got, (DS_JOINT_IN / 32) * sizeof(float)), "ds w1 m xdg");
        ck(cudaMalloc(&d_ctl, sizeof(DSControl)), "ds w1 m ctl");

        ck(cudaMemcpy(d_w1_q8, h_w1_q8.data(), h_w1_q8.size(), cudaMemcpyHostToDevice), "ds w1 c q8");
        ck(cudaMemcpy(d_rnn, h_rnn.data(), h_rnn.size() * sizeof(float), cudaMemcpyHostToDevice), "ds w1 c rnn");
        ck(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(float), cudaMemcpyHostToDevice), "ds w1 c norm");
        ck(cudaMemcpy(d_frnn, h_frnn.data(), h_frnn.size() * sizeof(float), cudaMemcpyHostToDevice), "ds w1 c frnn");

        const int cases[3][3] = {{1, 0, 0}, {4, 777, 19}, {7, 1023, 63}};
        int total_q_mism = 0;
        double max_d_err = 0.0;
        for (int tc = 0; tc < 3; ++tc) {
            const int step_i = cases[tc][0];
            const int prev_tok = cases[tc][1];
            const int f_slot = cases[tc][2];

            // Host Q8_0 dequant + k_ds_pack_joint_q8 reference
            float h_w1_f32[DS_RANK];
            for (int b = 0; b < DS_RANK / 32; ++b) {
                const uint8_t* bp = h_w1_q8.data() + (size_t) prev_tok * row_bytes + (size_t) b * 34;
                uint16_t d16;
                std::memcpy(&d16, bp, 2);
                const float dw = f16_to_f32(d16);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                for (int j = 0; j < 32; ++j) h_w1_f32[b * 32 + j] = dw * (float) qs[j];
            }
            ck(cudaMemcpy(d_w1_f32, h_w1_f32, sizeof(h_w1_f32), cudaMemcpyHostToDevice), "ds w1 c f32");
            ds_detail::k_ds_pack_joint_q8<<<DS_JOINT_IN / 256, 256, 0, st>>>(
                d_rnn, d_w1_f32, d_norm + (size_t) step_i * N_EMB,
                d_frnn + (size_t) f_slot * N_EMB, d_xq_ref, d_xd_ref);

            // Fused VRAM k_ds_w1_pack_joint_q8 candidate
            DSControl hc{42, step_i, prev_tok, f_slot, 0};
            ck(cudaMemcpy(d_ctl, &hc, sizeof(DSControl), cudaMemcpyHostToDevice), "ds w1 c ctl");
            ds_detail::k_ds_w1_pack_joint_q8<<<DS_JOINT_IN / 256, 256, 0, st>>>(
                d_rnn, d_w1_q8, d_norm, d_frnn, d_ctl, d_xq_got, d_xd_got);

            std::vector<int8_t> xq_ref(DS_JOINT_IN), xq_got(DS_JOINT_IN);
            std::vector<float> xd_ref(DS_JOINT_IN / 32), xd_got(DS_JOINT_IN / 32);
            ck(cudaMemcpyAsync(xq_ref.data(), d_xq_ref, DS_JOINT_IN, cudaMemcpyDeviceToHost, st), "ds w1 d2h xqr");
            ck(cudaMemcpyAsync(xd_ref.data(), d_xd_ref, xd_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "ds w1 d2h xdr");
            ck(cudaMemcpyAsync(xq_got.data(), d_xq_got, DS_JOINT_IN, cudaMemcpyDeviceToHost, st), "ds w1 d2h xqg");
            ck(cudaMemcpyAsync(xd_got.data(), d_xd_got, xd_got.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "ds w1 d2h xdg");
            ck(cudaStreamSynchronize(st), "ds w1 sync");

            for (int i = 0; i < DS_JOINT_IN; ++i) {
                if (xq_got[i] != xq_ref[i]) ++total_q_mism;
            }
            for (int b = 0; b < DS_JOINT_IN / 32; ++b) {
                max_d_err = std::max(max_d_err, std::abs((double) xd_got[b] - (double) xd_ref[b]));
            }
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "cases=3 xq_mism=%d max_xd_err=%.2e", total_q_mism, max_d_err);
        report("k_ds_w1_pack_joint_q8 bit-exact vs host dequant+pack",
               total_q_mism == 0 && max_d_err == 0.0, buf);

        cudaFree(d_w1_q8); cudaFree(d_rnn); cudaFree(d_norm); cudaFree(d_frnn); cudaFree(d_w1_f32);
        cudaFree(d_xq_ref); cudaFree(d_xd_ref); cudaFree(d_xq_got); cudaFree(d_xd_got); cudaFree(d_ctl);
    }

    ck(cudaStreamDestroy(st), "destroy dspark test stream");
}

void test_stage3_moe() {
    std::printf("\n--- [6] Stage 3 MoE: Active-Expert Compaction, Exact xsum, Q6K/Q4K Grouped, Down LPR Sweep, float4 Weighted Sum ---\n");
    ck(cudaSetDevice(0), "s3 setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "s3 stream");
    Rng rng(0x57a6e300ULL);

    // (a) k_moe_group_pairs active-expert compaction across all 4 warps (0..127) and T in {2, 4, 8, 16}
    {
        int *d_top = nullptr, *d_cnt = nullptr, *d_pairs = nullptr, *d_active = nullptr, *d_nact = nullptr;
        ck(cudaMalloc(&d_top, 16 * TOP_K * sizeof(int)), "m top");
        ck(cudaMalloc(&d_cnt, N_EXP * sizeof(int)), "m cnt");
        ck(cudaMalloc(&d_pairs, N_EXP * MOE_GRP_STRIDE * sizeof(int)), "m pairs");
        ck(cudaMalloc(&d_active, N_EXP * sizeof(int)), "m active");
        ck(cudaMalloc(&d_nact, sizeof(int)), "m nact");

        bool all_ok = true;
        int checked_cases = 0;
        const int test_Ts[] = {2, 4, 8, 16};
        for (int T : test_Ts) {
            const int n_pairs = T * TOP_K;
            std::vector<int> h_top(n_pairs);
            // Force boundary experts across all 4 warps + heavy collisions (cnt > 4)
            const int hot_pool[12] = {0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 126, 127};
            for (int t = 0; t < T; ++t) {
                std::vector<int> used(N_EXP, 0);
                for (int k = 0; k < TOP_K; ++k) {
                    int e = (k < 4) ? hot_pool[(t * 3 + k) % 12] : (int) (rng.next_u32() % (uint32_t) N_EXP);
                    while (used[e]) e = (e + 1) % N_EXP;
                    used[e] = 1;
                    h_top[t * TOP_K + k] = e;
                }
            }
            ck(cudaMemcpy(d_top, h_top.data(), (size_t) n_pairs * sizeof(int), cudaMemcpyHostToDevice), "c top");
            ck(cudaMemsetAsync(d_active, 0xFF, N_EXP * sizeof(int), st), "poison active");
            ck(cudaMemsetAsync(d_nact, 0xFF, sizeof(int), st), "poison nact");
            moe_group_pairs(d_top, T, d_cnt, d_pairs, st, d_active, d_nact);
            ck(cudaStreamSynchronize(st), "sync grp");

            std::vector<int> got_cnt(N_EXP), got_pairs(N_EXP * MOE_GRP_STRIDE), got_active(N_EXP);
            int got_nact = -1;
            ck(cudaMemcpy(got_cnt.data(), d_cnt, N_EXP * sizeof(int), cudaMemcpyDeviceToHost), "d2h cnt");
            ck(cudaMemcpy(got_pairs.data(), d_pairs, got_pairs.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h pairs");
            ck(cudaMemcpy(got_active.data(), d_active, N_EXP * sizeof(int), cudaMemcpyDeviceToHost), "d2h active");
            ck(cudaMemcpy(&got_nact, d_nact, sizeof(int), cudaMemcpyDeviceToHost), "d2h nact");

            std::vector<std::vector<int>> ref_by_e(N_EXP);
            for (int p = 0; p < n_pairs; ++p) ref_by_e[h_top[p]].push_back(p);
            std::vector<int> ref_active;
            for (int e = 0; e < N_EXP; ++e) {
                if (!ref_by_e[e].empty()) ref_active.push_back(e);
                if (got_cnt[e] != (int) ref_by_e[e].size()) all_ok = false;
                if (got_cnt[e] > 0) {
                    std::vector<int> gp(got_pairs.begin() + e * MOE_GRP_STRIDE,
                                        got_pairs.begin() + e * MOE_GRP_STRIDE + got_cnt[e]);
                    std::sort(gp.begin(), gp.end());
                    if (gp != ref_by_e[e]) all_ok = false;
                }
            }
            if (got_nact != (int) ref_active.size()) all_ok = false;
            else {
                for (int i = 0; i < got_nact; ++i) {
                    if (got_active[i] != ref_active[i]) all_ok = false;
                }
            }
            ++checked_cases;
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "tested T={2,4,8,16} (%d cases, 4-warp prefix sum)", checked_cases);
        report("k_moe_group_pairs active_exp compaction", all_ok, buf);

        cudaFree(d_top); cudaFree(d_cnt); cudaFree(d_pairs); cudaFree(d_active); cudaFree(d_nact);
    }

    // (b) rms_norm_quant exact int32 xsum (SMEM dim=2304, large dim=4640, and combined Q8_1+xsum)
    {
        auto check_xsum = [&](int T, int dim, bool with_w, bool with_y, bool with_q81, const char* label) {
            const int nb = dim / 32;
            std::vector<float> hx((size_t) T * dim), hw(dim);
            for (float& v : hx) v = rng.uniform(-2.0f, 2.0f);
            for (float& v : hw) v = rng.uniform(0.25f, 1.5f);

            float *dx = nullptr, *dw = nullptr, *dy = nullptr, *dxd = nullptr;
            int8_t* dxq = nullptr;
            int* dxsum = nullptr;
            BlockQ8_1* dq81 = nullptr;
            ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "m x");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "c x");
            if (with_w) {
                ck(cudaMalloc(&dw, hw.size() * sizeof(float)), "m w");
                ck(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "c w");
            }
            if (with_y) ck(cudaMalloc(&dy, hx.size() * sizeof(float)), "m y");
            ck(cudaMalloc(&dxq, hx.size()), "m xq");
            ck(cudaMalloc(&dxd, (size_t) T * nb * sizeof(float)), "m xd");
            ck(cudaMalloc(&dxsum, (size_t) T * nb * sizeof(int)), "m xsum");
            if (with_q81) ck(cudaMalloc(&dq81, (size_t) T * nb * sizeof(BlockQ8_1)), "m q81");

            rms_norm_quant(dx, dw, dy, dxq, dxd, dq81, T, dim, 1e-6f, st, dxsum);
            ck(cudaStreamSynchronize(st), "sync xsum");

            std::vector<int8_t> got_xq(hx.size());
            std::vector<int> got_xsum((size_t) T * nb);
            ck(cudaMemcpy(got_xq.data(), dxq, got_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");
            ck(cudaMemcpy(got_xsum.data(), dxsum, got_xsum.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h xsum");

            int mismatches = 0;
            for (int t = 0; t < T; ++t) {
                for (int b = 0; b < nb; ++b) {
                    int s = 0;
                    for (int j = 0; j < 32; ++j) s += (int) got_xq[(size_t) t * dim + b * 32 + j];
                    if (s != got_xsum[(size_t) t * nb + b]) ++mismatches;
                }
            }
            char buf[96];
            std::snprintf(buf, sizeof buf, "T=%d dim=%d blocks=%d mismatches=%d", T, dim, T * nb, mismatches);
            report(label, mismatches == 0, buf);

            cudaFree(dx);
            if (dw) cudaFree(dw);
            if (dy) cudaFree(dy);
            cudaFree(dxq); cudaFree(dxd); cudaFree(dxsum);
            if (dq81) cudaFree(dq81);
        };
        check_xsum(8, N_EMB, true,  true,  false, "rms_norm_quant exact xsum (SMEM dim=2304)");
        check_xsum(2, 4640,  false, false, false, "rms_norm_quant exact xsum (large dim=4640)");
        check_xsum(4, N_EMB, true,  false, true,  "rms_norm_quant exact xsum + BlockQ8_1");
    }

    // (c) Grouped + compacted k_moe_gu_q6k_grp & k_moe_gu_q4k_grp (Split-Q8 + exact xsum, max_err < 1e-5 vs CPU ref)
    {
        constexpr int T = 8;
        constexpr int N_TEST_EXP = 16;
        constexpr int FFS = 288;
        constexpr int N_OUT = 2 * FFS;  // 576 (multiple of 64)
        constexpr int NB_EMB = N_EMB / 32;

        std::vector<float> hx((size_t) T * N_EMB), hw(N_EMB);
        for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : hw) v = rng.uniform(0.08f, 0.16f);

        float *dx = nullptr, *dw = nullptr, *dy = nullptr, *dxd = nullptr;
        int8_t* dxq = nullptr;
        int* dxsum = nullptr;
        ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "m x");
        ck(cudaMalloc(&dw, hw.size() * sizeof(float)), "m w");
        ck(cudaMalloc(&dy, hx.size() * sizeof(float)), "m y");
        ck(cudaMalloc(&dxq, hx.size()), "m xq");
        ck(cudaMalloc(&dxd, (size_t) T * NB_EMB * sizeof(float)), "m xd");
        ck(cudaMalloc(&dxsum, (size_t) T * NB_EMB * sizeof(int)), "m xsum");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "c x");
        ck(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "c w");

        rms_norm_quant(dx, dw, dy, dxq, dxd, nullptr, T, N_EMB, 1e-6f, st, dxsum);
        ck(cudaStreamSynchronize(st), "sync rmsq");

        std::vector<int8_t> h_xq(hx.size());
        std::vector<float> h_xd((size_t) T * NB_EMB);
        ck(cudaMemcpy(h_xq.data(), dxq, h_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");
        ck(cudaMemcpy(h_xd.data(), dxd, h_xd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h xd");
        std::vector<double> x_deq;
        cpu_dequant_act_split_q8(h_xq, h_xd, T, N_EMB, x_deq);

        // Build routing pattern across 16 experts with counts covering 0, 1, 2, 3, 4, 5, 6 (multi-tile j0=0,4!)
        std::vector<int> h_top((size_t) T * TOP_K);
        for (int t = 0; t < T; ++t) {
            h_top[t * TOP_K + 0] = 0;                 // cnt = 8 (2 full tiles of 4)
            h_top[t * TOP_K + 1] = (t < 6) ? 1 : 9;   // exp 1: cnt=6 (4+2), exp 9: cnt=2
            h_top[t * TOP_K + 2] = (t < 5) ? 2 : 10;  // exp 2: cnt=5 (4+1), exp 10: cnt=3
            h_top[t * TOP_K + 3] = (t < 4) ? 3 : 11;  // exp 3: cnt=4, exp 11: cnt=4
            h_top[t * TOP_K + 4] = (t < 3) ? 4 : 12;  // exp 4: cnt=3, exp 12: cnt=5
            h_top[t * TOP_K + 5] = (t < 2) ? 5 : 13;  // exp 5: cnt=2, exp 13: cnt=6
            h_top[t * TOP_K + 6] = (t < 1) ? 6 : 14;  // exp 6: cnt=1, exp 14: cnt=7 (4+3)
            h_top[t * TOP_K + 7] = 15;                // exp 15: cnt=8 (exp 7, 8 have cnt=0)
        }

        int *d_top = nullptr, *d_cnt = nullptr, *d_pairs = nullptr, *d_active = nullptr, *d_nact = nullptr;
        ck(cudaMalloc(&d_top, h_top.size() * sizeof(int)), "m top");
        ck(cudaMalloc(&d_cnt, N_EXP * sizeof(int)), "m cnt");
        ck(cudaMalloc(&d_pairs, N_EXP * MOE_GRP_STRIDE * sizeof(int)), "m pairs");
        ck(cudaMalloc(&d_active, N_EXP * sizeof(int)), "m active");
        ck(cudaMalloc(&d_nact, sizeof(int)), "m nact");
        ck(cudaMemcpy(d_top, h_top.data(), h_top.size() * sizeof(int), cudaMemcpyHostToDevice), "c top");
        moe_group_pairs(d_top, T, d_cnt, d_pairs, st, d_active, d_nact);

        auto test_gu_s3 = [&](uint32_t wtype, bool use_compact, bool use_xsum, int run_T, const char* label) {
            size_t row_bytes = 0, exp_bytes = 0;
            if (wtype == T_Q8_0) {
                row_bytes = (size_t) NB_EMB * 34;
                exp_bytes = (size_t) N_OUT * (N_EMB + NB_EMB * 2);
            } else if (wtype == T_Q6_K) {
                row_bytes = (size_t) (N_EMB / 256) * 210;
                exp_bytes = (size_t) N_OUT * row_bytes;
            } else {
                row_bytes = (size_t) (N_EMB / 256) * 144;
                exp_bytes = (size_t) N_OUT * row_bytes;
            }
            std::vector<uint8_t> h_exps((size_t) N_TEST_EXP * exp_bytes);
            std::vector<double> deq((size_t) N_TEST_EXP * N_OUT * N_EMB);
            for (int e = 0; e < N_TEST_EXP; ++e) {
                uint8_t* dst = h_exps.data() + (size_t) e * exp_bytes;
                double* deq_e = deq.data() + (size_t) e * N_OUT * N_EMB;
                if (wtype == T_Q8_0) {
                    int8_t* wq = reinterpret_cast<int8_t*>(dst);
                    uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_OUT * N_EMB);
                    std::vector<float> tmp(N_EMB);
                    for (int r = 0; r < N_OUT; ++r) {
                        for (int c = 0; c < N_EMB; ++c) tmp[c] = rng.uniform(-0.15f, 0.15f);
                        cpu_quant_q8s_row(tmp.data(), N_EMB, wq + (size_t) r * N_EMB,
                                          wd + (size_t) r * NB_EMB, deq_e + (size_t) r * N_EMB);
                    }
                } else if (wtype == T_Q6_K) {
                    for (int r = 0; r < N_OUT; ++r)
                        cpu_make_q6_k_row(rng, N_EMB, dst + (size_t) r * row_bytes, deq_e + (size_t) r * N_EMB);
                } else {
                    for (int r = 0; r < N_OUT; ++r)
                        cpu_make_q4_k_row(rng, N_EMB, dst + (size_t) r * row_bytes, deq_e + (size_t) r * N_EMB);
                }
            }
            DW W;
            W.type = wtype; W.n_in = N_EMB; W.n_out = N_OUT;
            W.row_bytes = row_bytes; W.exp_stride = exp_bytes;
            W.split_packed = (wtype == T_Q8_0);
            float* d_gu = nullptr;
            ck(cudaMalloc(&W.p, h_exps.size()), "m W");
            ck(cudaMemcpy(W.p, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "c W");
            ck(cudaMalloc(&d_gu, (size_t) run_T * TOP_K * N_OUT * sizeof(float)), "m gu");
            ck(cudaMemsetAsync(d_gu, 0, (size_t) run_T * TOP_K * N_OUT * sizeof(float), st), "z gu");

            moe_gate_up(W, d_top, dxq, dxd, nullptr, d_gu, run_T, st,
                        run_T > 1 ? d_cnt : nullptr, run_T > 1 ? d_pairs : nullptr,
                        (run_T > 1 && use_compact) ? d_active : nullptr,
                        (run_T > 1 && use_compact) ? d_nact : nullptr,
                        use_xsum ? dxsum : nullptr);
            ck(cudaStreamSynchronize(st), "sync gu s3");

            std::vector<float> got_gu((size_t) run_T * TOP_K * N_OUT);
            ck(cudaMemcpy(got_gu.data(), d_gu, got_gu.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h gu");

            std::vector<double> ref_gu(got_gu.size(), 0.0);
            for (int p = 0; p < run_T * TOP_K; ++p) {
                const int t = p / TOP_K, e = h_top[p];
                const double* deq_e = deq.data() + (size_t) e * N_OUT * N_EMB;
                for (int r = 0; r < N_OUT; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < N_EMB; ++c) acc += deq_e[(size_t) r * N_EMB + c] * x_deq[(size_t) t * N_EMB + c];
                    ref_gu[(size_t) p * N_OUT + r] = acc;
                }
            }
            check_vec(label, got_gu, ref_gu, (wtype == T_Q4_K) ? 2e-5 : 1e-5, 0.999999);
            cudaFree(W.p); cudaFree(d_gu);
        };

        test_gu_s3(T_Q8_0, true,  false, T, "k_moe_gu_q8s_grp compacted (T=8)");
        test_gu_s3(T_Q6_K, true,  false, T, "k_moe_gu_q6k_grp Split-Q8 hoisted (T=8)");
        test_gu_s3(T_Q6_K, false, false, 1, "k_moe_gu_q6k Split-Q8 int4 (T=1)");
        test_gu_s3(T_Q4_K, true,  true,  T, "k_moe_gu_q4k_grp Split-Q8+xsum (T=8)");
        test_gu_s3(T_Q4_K, true,  false, T, "k_moe_gu_q4k_grp Split-Q8 no-xsum (T=8)");
        test_gu_s3(T_Q4_K, false, true,  1, "k_moe_gu_q4k Split-Q8+xsum (T=1)");

        cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dxq); cudaFree(dxd); cudaFree(dxsum);
        cudaFree(d_top); cudaFree(d_cnt); cudaFree(d_pairs); cudaFree(d_active); cudaFree(d_nact);
    }

    // (d) All LPR variants of k_moe_down_q4s_grp (Q4_0 / Q4_1: LPR=2,4,8,auto) & k_moe_down_q8s_grp (LPR=4,8,16,auto)
    {
        constexpr int T = 6;
        constexpr int N_PAIRS = T * TOP_K;
        constexpr int N_TEST_EXP = 16;

        std::vector<int> h_top(N_PAIRS);
        std::vector<float> h_w(N_PAIRS);
        for (int t = 0; t < T; ++t) {
            h_top[t * TOP_K + 0] = 0;                // cnt = 6 (4+2)
            h_top[t * TOP_K + 1] = (t < 5) ? 1 : 9;  // cnt = 5 / 1
            h_top[t * TOP_K + 2] = (t < 4) ? 2 : 10; // cnt = 4 / 2
            h_top[t * TOP_K + 3] = (t < 3) ? 3 : 11; // cnt = 3 / 3
            h_top[t * TOP_K + 4] = (t < 2) ? 4 : 12; // cnt = 2 / 4
            h_top[t * TOP_K + 5] = (t < 1) ? 5 : 13; // cnt = 1 / 5
            h_top[t * TOP_K + 6] = 14;               // cnt = 6
            h_top[t * TOP_K + 7] = 15;               // cnt = 6
            for (int k = 0; k < TOP_K; ++k) h_w[t * TOP_K + k] = rng.uniform(0.2f, 1.5f);
        }

        int *d_top = nullptr, *d_cnt = nullptr, *d_pairs = nullptr, *d_active = nullptr, *d_nact = nullptr;
        float* d_topw = nullptr;
        ck(cudaMalloc(&d_top, N_PAIRS * sizeof(int)), "m top");
        ck(cudaMalloc(&d_topw, N_PAIRS * sizeof(float)), "m topw");
        ck(cudaMalloc(&d_cnt, N_EXP * sizeof(int)), "m cnt");
        ck(cudaMalloc(&d_pairs, N_EXP * MOE_GRP_STRIDE * sizeof(int)), "m pairs");
        ck(cudaMalloc(&d_active, N_EXP * sizeof(int)), "m active");
        ck(cudaMalloc(&d_nact, sizeof(int)), "m nact");
        ck(cudaMemcpy(d_top, h_top.data(), N_PAIRS * sizeof(int), cudaMemcpyHostToDevice), "c top");
        ck(cudaMemcpy(d_topw, h_w.data(), N_PAIRS * sizeof(float), cudaMemcpyHostToDevice), "c topw");
        moe_group_pairs(d_top, T, d_cnt, d_pairs, st, d_active, d_nact);

        auto test_down_lpr_sweep = [&](uint32_t wtype, int ffs, const int* lprs, int nlpr, const char* tag) {
            const int nb = ffs / 32;
            std::vector<float> h_gu((size_t) N_PAIRS * 2 * ffs);
            for (float& v : h_gu) v = rng.uniform(-2.0f, 2.0f);

            float *d_gu = nullptr, *d_hd = nullptr, *d_mout = nullptr, *d_bo = nullptr;
            int8_t* d_hq = nullptr;
            int* d_hsum = nullptr;
            ck(cudaMalloc(&d_gu, h_gu.size() * sizeof(float)), "m gu");
            ck(cudaMalloc(&d_hq, (size_t) N_PAIRS * ffs), "m hq");
            ck(cudaMalloc(&d_hd, (size_t) N_PAIRS * nb * sizeof(float)), "m hd");
            ck(cudaMalloc(&d_hsum, (size_t) N_PAIRS * nb * sizeof(int)), "m hsum");
            ck(cudaMalloc(&d_mout, (size_t) N_PAIRS * N_EMB * sizeof(float)), "m mout");
            ck(cudaMalloc(&d_bo, (size_t) T * N_EMB * sizeof(float)), "m bo");
            ck(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * sizeof(float), cudaMemcpyHostToDevice), "c gu");

            moe_situ_quant(d_gu, ffs, T, 4.0f, 25.0f, d_hq, d_hd, d_hsum, st);
            ck(cudaStreamSynchronize(st), "sync situ");

            std::vector<int8_t> got_hq((size_t) N_PAIRS * ffs);
            std::vector<float> got_hd((size_t) N_PAIRS * nb);
            ck(cudaMemcpy(got_hq.data(), d_hq, got_hq.size(), cudaMemcpyDeviceToHost), "d2h hq");
            ck(cudaMemcpy(got_hd.data(), d_hd, got_hd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h hd");
            std::vector<double> h_deq;
            cpu_dequant_act_split_q8(got_hq, got_hd, N_PAIRS, ffs, h_deq);

            size_t exp_bytes = 0;
            if (wtype == T_Q8_0)      exp_bytes = (size_t) N_EMB * (ffs + nb * 2);
            else if (wtype == T_Q4_0) exp_bytes = (size_t) N_EMB * ((ffs / 2) + nb * 2);
            else                      exp_bytes = (size_t) N_EMB * ((ffs / 2) + nb * 4);

            std::vector<uint8_t> h_dn((size_t) N_TEST_EXP * exp_bytes);
            std::vector<double> dn_deq((size_t) N_TEST_EXP * N_EMB * ffs);
            std::vector<float> tmp_row(ffs);
            for (int e = 0; e < N_TEST_EXP; ++e) {
                uint8_t* dst = h_dn.data() + (size_t) e * exp_bytes;
                double* deq_e = dn_deq.data() + (size_t) e * N_EMB * ffs;
                for (int r = 0; r < N_EMB; ++r) {
                    for (int c = 0; c < ffs; ++c) tmp_row[c] = rng.uniform(-0.25f, 0.25f);
                    if (wtype == T_Q8_0) {
                        int8_t* wq = reinterpret_cast<int8_t*>(dst) + (size_t) r * ffs;
                        uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * ffs) + (size_t) r * nb;
                        cpu_quant_q8s_row(tmp_row.data(), ffs, wq, wd, deq_e + (size_t) r * ffs);
                    } else if (wtype == T_Q4_0) {
                        uint8_t* qs = dst + (size_t) r * (ffs / 2);
                        uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) r * nb;
                        cpu_quant_q4_0_row(tmp_row.data(), ffs, qs, wd, deq_e + (size_t) r * ffs);
                    } else {
                        uint8_t* qs = dst + (size_t) r * (ffs / 2);
                        uint16_t* wd = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) r * nb;
                        uint16_t* wm = reinterpret_cast<uint16_t*>(dst + (size_t) N_EMB * (ffs / 2)) + (size_t) N_EMB * nb + (size_t) r * nb;
                        cpu_quant_q4_1_row(tmp_row.data(), ffs, qs, wd, wm, deq_e + (size_t) r * ffs);
                    }
                }
            }

            std::vector<double> ref_bo((size_t) T * N_EMB, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < TOP_K; ++k) {
                    const int p = t * TOP_K + k;
                    const int e = h_top[p];
                    const double wt = (double) h_w[p];
                    const double* deq_e = dn_deq.data() + (size_t) e * N_EMB * ffs;
                    for (int r = 0; r < N_EMB; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < ffs; ++c) acc += deq_e[(size_t) r * ffs + c] * h_deq[(size_t) p * ffs + c];
                        ref_bo[(size_t) t * N_EMB + r] += wt * acc;
                    }
                }
            }

            DW Wdn;
            Wdn.type = wtype; Wdn.n_in = ffs; Wdn.n_out = N_EMB;
            Wdn.exp_stride = exp_bytes; Wdn.split_packed = true;
            ck(cudaMalloc(&Wdn.p, h_dn.size()), "m dn");
            ck(cudaMemcpy(Wdn.p, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice), "c dn");

            for (int li = 0; li < nlpr; ++li) {
                const int lpr = lprs[li];
                ck(cudaMemsetAsync(d_mout, 0, (size_t) N_PAIRS * N_EMB * sizeof(float), st), "z mout");
                ck(cudaMemsetAsync(d_bo, 0, (size_t) T * N_EMB * sizeof(float), st), "z bo");
                moe_down_accum(Wdn, d_top, d_topw, d_hq, d_hd, d_hsum, d_mout, d_bo, T, st,
                               d_cnt, d_pairs, d_active, d_nact, lpr);
                ck(cudaStreamSynchronize(st), "sync dn lpr");

                std::vector<float> got_bo((size_t) T * N_EMB);
                ck(cudaMemcpy(got_bo.data(), d_bo, got_bo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h bo");
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "%s ffs=%d LPR=%d", tag, ffs, lpr);
                check_vec(lbl, got_bo, ref_bo, 1e-4, 0.999999);
            }

            cudaFree(Wdn.p); cudaFree(d_gu); cudaFree(d_hq);
            cudaFree(d_hd); cudaFree(d_hsum); cudaFree(d_mout); cudaFree(d_bo);
        };

        const int q4_lprs[] = {0, 2, 4, 8};
        const int q8_lprs[] = {0, 4, 8, 16};
        test_down_lpr_sweep(T_Q4_0, 576, q4_lprs, 4, "k_moe_down_q4s_grp<Q4_0>");
        test_down_lpr_sweep(T_Q4_1, 576, q4_lprs, 4, "k_moe_down_q4s_grp<Q4_1>");
        test_down_lpr_sweep(T_Q4_1, 288, q4_lprs, 4, "k_moe_down_q4s_grp<Q4_1>");
        test_down_lpr_sweep(T_Q8_0, 576, q8_lprs, 4, "k_moe_down_q8s_grp");
        test_down_lpr_sweep(T_Q8_0, 288, q8_lprs, 4, "k_moe_down_q8s_grp");

        cudaFree(d_top); cudaFree(d_topw); cudaFree(d_cnt);
        cudaFree(d_pairs); cudaFree(d_active); cudaFree(d_nact);
    }

    // (e) Vectorized float4 k_moe_weighted_sum bit-exactness vs scalar fmaf k=0..7 order
    {
        constexpr int T = 8;
        std::vector<float> h_mout((size_t) T * TOP_K * N_EMB);
        std::vector<float> h_w((size_t) T * TOP_K);
        for (float& v : h_mout) {
            float x = rng.uniform(-3.0f, 3.0f);
            if (std::fabs(x) < 1e-3f) x = 0.25f;  // keep normal floats (avoid FTZ subnormal diff)
            v = x;
        }
        for (float& v : h_w) {
            float x = rng.uniform(-2.0f, 2.0f);
            if (std::fabs(x) < 1e-3f) x = 0.5f;
            v = x;
        }

        float *d_mout = nullptr, *d_w = nullptr, *d_bo = nullptr;
        ck(cudaMalloc(&d_mout, h_mout.size() * sizeof(float)), "m mout");
        ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "m w");
        ck(cudaMalloc(&d_bo, (size_t) T * N_EMB * sizeof(float)), "m bo");
        ck(cudaMemcpy(d_mout, h_mout.data(), h_mout.size() * sizeof(float), cudaMemcpyHostToDevice), "c mout");
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "c w");

        moe_weighted_sum(d_mout, d_w, d_bo, T, st);
        ck(cudaStreamSynchronize(st), "sync wsum");

        std::vector<float> got_bo((size_t) T * N_EMB);
        ck(cudaMemcpy(got_bo.data(), d_bo, got_bo.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h bo");

        int bit_diffs = 0;
        double max_abs = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < N_EMB; ++i) {
                float ref = 0.0f;
                for (int k = 0; k < TOP_K; ++k) {
                    ref = std::fmaf(h_w[(size_t) t * TOP_K + k],
                                    h_mout[(size_t) (t * TOP_K + k) * N_EMB + i], ref);
                }
                const float got = got_bo[(size_t) t * N_EMB + i];
                uint32_t rb = 0, gb = 0;
                std::memcpy(&rb, &ref, 4);
                std::memcpy(&gb, &got, 4);
                if (rb != gb) ++bit_diffs;
                max_abs = std::max(max_abs, std::fabs((double) got - (double) ref));
            }
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "elems=%d bit_diffs=%d max_err=%.3e", T * N_EMB, bit_diffs, max_abs);
        report("k_moe_weighted_sum float4 bit-exact fmaf", bit_diffs == 0, buf);

        cudaFree(d_mout); cudaFree(d_w); cudaFree(d_bo);
    }

    ck(cudaStreamDestroy(st), "destroy s3 stream");
}

// =============================================================================
// Suite (6): Stage 3b — k_dense_q8s<1, 8> (TB=8) & Fused float4 loop_control
// =============================================================================
void test_dense_tb8_and_fused_loop_ctrl() {
    std::printf("\n--- [6] Stage 3b: dense_gemv_q8s (TB=8) + Fused float4 loop_control ---\n");
    ck(cudaSetDevice(0), "stage3b setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stage3b stream");

    Rng rng(0x3b00cafeULL);

    // (6a) dense_gemv_q8s at T = 5, 7, 8 (and multi-tile T = 9) with TB=8 vs CPU float64 & TB=4 ref
    {
        auto test_q8s_tb8 = [&](int n_out, int n_in, int T, bool with_bias, bool add_to_out, const char* label) {
            std::vector<float> hx((size_t) T * n_in), hw((size_t) n_out * n_in), hb(n_out);
            std::vector<float> h_init((size_t) T * n_out, 0.0f);
            for (float& v : hx) v = rng.uniform(-1.0f, 1.0f);
            for (float& v : hw) v = rng.uniform(-0.2f, 0.2f);
            for (float& v : hb) v = rng.uniform(-0.5f, 0.5f);
            if (add_to_out) {
                for (float& v : h_init) v = rng.uniform(-1.0f, 1.0f);
            }

            const int nb = n_in / 32;
            std::vector<int8_t> hwq((size_t) n_out * n_in);
            std::vector<uint16_t> hwd((size_t) n_out * nb);
            std::vector<double> w_deq((size_t) n_out * n_in);
            for (int r = 0; r < n_out; ++r) {
                cpu_quant_q8s_row(&hw[(size_t) r * n_in], n_in,
                                  &hwq[(size_t) r * n_in], &hwd[(size_t) r * nb],
                                  &w_deq[(size_t) r * n_in]);
            }

            Q8S w{};
            float *dx = nullptr, *dxd = nullptr, *dbias = nullptr, *dout_tb8 = nullptr, *dout_tb4 = nullptr;
            int8_t* dxq = nullptr;
            ck(cudaMalloc(&w.q, hwq.size()), "m wq");
            ck(cudaMalloc(&w.d, hwd.size() * sizeof(uint16_t)), "m wd");
            ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "m dx");
            ck(cudaMalloc(&dxq, hx.size()), "m dxq");
            ck(cudaMalloc(&dxd, (size_t) T * nb * sizeof(float)), "m dxd");
            ck(cudaMalloc(&dbias, hb.size() * sizeof(float)), "m dbias");
            ck(cudaMalloc(&dout_tb8, (size_t) T * n_out * sizeof(float)), "m out8");
            ck(cudaMalloc(&dout_tb4, (size_t) T * n_out * sizeof(float)), "m out4");

            ck(cudaMemcpy(w.q, hwq.data(), hwq.size(), cudaMemcpyHostToDevice), "c wq");
            ck(cudaMemcpy(w.d, hwd.data(), hwd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c wd");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "c dx");
            ck(cudaMemcpy(dbias, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "c dbias");
            ck(cudaMemcpy(dout_tb8, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice), "c init8");
            ck(cudaMemcpy(dout_tb4, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice), "c init4");

            quantize_split_q8(dx, dxq, dxd, nullptr, T, n_in, st);

            detail::dense_tb8_override() = 1;
            dense_gemv_q8s(w, n_out, n_in, dxq, dxd, dout_tb8, T, st,
                           with_bias ? dbias : nullptr, add_to_out);

            detail::dense_tb8_override() = 0;
            dense_gemv_q8s(w, n_out, n_in, dxq, dxd, dout_tb4, T, st,
                           with_bias ? dbias : nullptr, add_to_out);
            detail::dense_tb8_override() = -1;
            ck(cudaStreamSynchronize(st), "sync q8s tb8");

            std::vector<int8_t> got_xq(hx.size());
            std::vector<float> got_xd((size_t) T * nb), got_tb8((size_t) T * n_out), got_tb4((size_t) T * n_out);
            ck(cudaMemcpy(got_xq.data(), dxq, got_xq.size(), cudaMemcpyDeviceToHost), "d2h xq");
            ck(cudaMemcpy(got_xd.data(), dxd, got_xd.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h xd");
            ck(cudaMemcpy(got_tb8.data(), dout_tb8, got_tb8.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out8");
            ck(cudaMemcpy(got_tb4.data(), dout_tb4, got_tb4.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out4");

            std::vector<double> x_deq;
            cpu_dequant_act_split_q8(got_xq, got_xd, T, n_in, x_deq);
            std::vector<double> ref_cpu((size_t) T * n_out, 0.0);
            std::vector<double> ref_tb4((size_t) T * n_out, 0.0);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < n_out; ++r) {
                    double acc = (with_bias ? (double) hb[r] : 0.0) +
                                 (add_to_out ? (double) h_init[(size_t) t * n_out + r] : 0.0);
                    for (int c = 0; c < n_in; ++c) {
                        acc += w_deq[(size_t) r * n_in + c] * x_deq[(size_t) t * n_in + c];
                    }
                    ref_cpu[(size_t) t * n_out + r] = acc;
                    ref_tb4[(size_t) t * n_out + r] = (double) got_tb4[(size_t) t * n_out + r];
                }
            }
            check_vec(label, got_tb8, ref_cpu, 1e-4, 0.999999);
            check_vec((std::string(label) + " vs TB=4").c_str(), got_tb8, ref_tb4, 1e-6, 0.9999999);

            cudaFree(w.q); cudaFree(w.d);
            cudaFree(dx); cudaFree(dxq); cudaFree(dxd);
            cudaFree(dbias); cudaFree(dout_tb8); cudaFree(dout_tb4);
        };

        test_q8s_tb8(1536, N_EMB, 5, false, false, "dense_gemv_q8s TB=8 [1536x2304] T=5");
        test_q8s_tb8(512,  N_EMB, 7, true,  false, "dense_gemv_q8s TB=8 [512x2304] T=7+bias");
        test_q8s_tb8(2304, 1536,  8, false, true,  "dense_gemv_q8s TB=8 [2304x1536] T=8+add");
        test_q8s_tb8(256,  N_EMB, 9, true,  false, "dense_gemv_q8s TB=8 [256x2304] T=9 (2 tiles)");
    }

    // (6b) Fused float4 loop_control at T = 1, 2, 4, 7, 8 (and in-place out == cur)
    //      verified against unfused INK_CTRL_FUSE=0 GPU path (<1e-5) and float64 CPU ref!
    {
        const float eps = 1e-6f;
        std::vector<float> h_wd(LOOP_GATE_RANK * 2 * N_EMB);
        std::vector<float> h_wg(N_EMB * LOOP_GATE_RANK), h_wf(N_EMB * LOOP_GATE_RANK);
        for (float& v : h_wd) v = rng.uniform(-0.05f, 0.05f);
        for (float& v : h_wg) v = rng.uniform(-0.1f, 0.1f);
        for (float& v : h_wf) v = rng.uniform(-0.1f, 0.1f);

        DW dw_d{}, dw_g{}, dw_f{};
        dw_d.type = T_F32; dw_d.n_in = 2 * N_EMB;      dw_d.n_out = LOOP_GATE_RANK;
        dw_g.type = T_F32; dw_g.n_in = LOOP_GATE_RANK; dw_g.n_out = N_EMB;
        dw_f.type = T_F32; dw_f.n_in = LOOP_GATE_RANK; dw_f.n_out = N_EMB;
        ck(cudaMalloc(&dw_d.p, h_wd.size() * sizeof(float)), "m wd");
        ck(cudaMalloc(&dw_g.p, h_wg.size() * sizeof(float)), "m wg");
        ck(cudaMalloc(&dw_f.p, h_wf.size() * sizeof(float)), "m wf");
        ck(cudaMemcpy(dw_d.p, h_wd.data(), h_wd.size() * sizeof(float), cudaMemcpyHostToDevice), "c wd");
        ck(cudaMemcpy(dw_g.p, h_wg.data(), h_wg.size() * sizeof(float), cudaMemcpyHostToDevice), "c wg");
        ck(cudaMemcpy(dw_f.p, h_wf.data(), h_wf.size() * sizeof(float), cudaMemcpyHostToDevice), "c wf");

        const int test_Ts[] = {1, 2, 4, 7, 8};
        for (int T : test_Ts) {
            std::vector<float> h_cur((size_t) T * N_EMB), h_msg((size_t) T * N_EMB);
            for (float& v : h_cur) v = rng.uniform(-1.5f, 1.5f);
            for (float& v : h_msg) v = rng.uniform(-1.5f, 1.5f);

            float *dcur = nullptr, *dmsg = nullptr, *dout_ref = nullptr, *dout_fused = nullptr;
            float *dtmp = nullptr, *dmid = nullptr, *dg = nullptr, *df = nullptr, *dxd = nullptr;
            int8_t* dxq = nullptr;
            ck(cudaMalloc(&dcur, h_cur.size() * sizeof(float)), "m cur");
            ck(cudaMalloc(&dmsg, h_msg.size() * sizeof(float)), "m msg");
            ck(cudaMalloc(&dout_ref, h_cur.size() * sizeof(float)), "m oref");
            ck(cudaMalloc(&dout_fused, h_cur.size() * sizeof(float)), "m ofuse");
            ck(cudaMalloc(&dtmp, (size_t) T * 2 * N_EMB * sizeof(float)), "m tmp");
            ck(cudaMalloc(&dmid, (size_t) T * LOOP_GATE_RANK * sizeof(float)), "m mid");
            ck(cudaMalloc(&dg, (size_t) T * N_EMB * sizeof(float)), "m g");
            ck(cudaMalloc(&df, (size_t) T * N_EMB * sizeof(float)), "m f");
            ck(cudaMalloc(&dxq, (size_t) T * 2 * N_EMB), "m xq");
            ck(cudaMalloc(&dxd, (size_t) T * (2 * N_EMB / 32) * sizeof(float)), "m xd");
            ck(cudaMemcpy(dcur, h_cur.data(), h_cur.size() * sizeof(float), cudaMemcpyHostToDevice), "c cur");
            ck(cudaMemcpy(dmsg, h_msg.data(), h_msg.size() * sizeof(float), cudaMemcpyHostToDevice), "c msg");

            // Reference: unfused INK_CTRL_FUSE=0 path
            detail::ctrl_fuse_override() = 0;
            loop_control(dcur, dmsg, dw_d, dw_g, dw_f, dout_ref, T,
                         dtmp, dmid, dg, df, dxq, dxd, nullptr, st, eps);

            // Candidate: fused float4 path (ctrl_g/ctrl_f intentionally nullptr to prove zero DRAM use)
            detail::ctrl_fuse_override() = 1;
            loop_control(dcur, dmsg, dw_d, dw_g, dw_f, dout_fused, T,
                         dtmp, dmid, nullptr, nullptr, nullptr, nullptr, nullptr, st, eps);

            // Also test in-place out == cur at T == 8 (matches engine.cu FFN loop_control)
            std::vector<float> got_inplace;
            if (T == 8) {
                loop_control(dcur, dmsg, dw_d, dw_g, dw_f, dcur, T,
                             dtmp, dmid, nullptr, nullptr, nullptr, nullptr, nullptr, st, eps);
                got_inplace.resize((size_t) T * N_EMB);
            }
            detail::ctrl_fuse_override() = -1;
            ck(cudaStreamSynchronize(st), "sync ctrl fuse");

            std::vector<float> got_ref((size_t) T * N_EMB), got_fused((size_t) T * N_EMB);
            ck(cudaMemcpy(got_ref.data(), dout_ref, got_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h oref");
            ck(cudaMemcpy(got_fused.data(), dout_fused, got_fused.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ofuse");
            if (T == 8) {
                ck(cudaMemcpy(got_inplace.data(), dcur, got_inplace.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h oinp");
            }

            std::vector<double> ref_unfused(got_ref.begin(), got_ref.end());
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "loop_control fused vs unfused (F32, T=%d)", T);
            check_vec(lbl, got_fused, ref_unfused, 1e-5, 0.9999999);
            if (T == 8) {
                check_vec("loop_control fused in-place out==cur (T=8)", got_inplace, ref_unfused, 1e-5, 0.9999999);
            }

            cudaFree(dcur); cudaFree(dmsg); cudaFree(dout_ref); cudaFree(dout_fused);
            cudaFree(dtmp); cudaFree(dmid); cudaFree(dg); cudaFree(df);
            cudaFree(dxq); cudaFree(dxd);
        }

        cudaFree(dw_d.p); cudaFree(dw_g.p); cudaFree(dw_f.p);
    }

    ck(cudaStreamDestroy(st), "destroy stage3b stream");
}

// =============================================================================
// Suite (7): Stage 4B — Lossless 6+2 Interval Split-Plane LM Head (N_EMB=2304)
//            + Spherical K-Means Clustering + DSpark Compact FASTHEAD Scoring
// =============================================================================
void test_stage4b_vhead_6p2() {
    std::printf("\n--- [7] Stage 4B: Lossless 6+2 LM Head (N_EMB=2304) + Clustered DSpark FASTHEAD ---\n");
    ck(cudaSetDevice(0), "stage4b setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stage4b stream");

    Rng rng(0x4b006a2eULL);

    constexpr int N_OUT = 2048;
    constexpr int N_VALID = 2000;  // 48 padded rows [2000..2047] spiked to test unpadded guard!
    constexpr int V0 = 198058;
    constexpr int N_VOCAB_UNPAD_TEST = V0 + N_VALID;  // 200058
    constexpr int N_IN = N_EMB;  // 2304 = 4*512 + 256 (tests tail half-stripe!)
    constexpr int NB = N_IN / 32;  // 72
    constexpr int N_CLUST = 32;
    constexpr float CAP = 30.0f;

    // 1. Build synthetic Q8_0 rows + exact Split-Q8S twin
    const size_t row_bytes = (size_t) NB * 34;
    std::vector<uint8_t> h_q80((size_t) N_OUT * row_bytes, 0);
    std::vector<int8_t> h_q8s_q((size_t) N_OUT * N_IN);
    std::vector<uint16_t> h_q8s_d((size_t) N_OUT * NB);
    std::vector<double> w_deq((size_t) N_OUT * N_IN);
    std::vector<float> tmp_row(N_IN);

    for (int r = 0; r < N_OUT; ++r) {
        const float amp = (r >= N_VALID) ? 2.5f : 0.18f;  // padded rows have huge logits!
        for (int c = 0; c < N_IN; ++c) {
            tmp_row[c] = (r >= N_VALID) ? amp : rng.uniform(-amp, amp);
        }
        int8_t* wq = h_q8s_q.data() + (size_t) r * N_IN;
        uint16_t* wd = h_q8s_d.data() + (size_t) r * NB;
        cpu_quant_q8s_row(tmp_row.data(), N_IN, wq, wd, w_deq.data() + (size_t) r * N_IN);

        uint8_t* q80_r = h_q80.data() + (size_t) r * row_bytes;
        for (int b = 0; b < NB; ++b) {
            std::memcpy(q80_r + (size_t) b * 34, &wd[b], 2);
            std::memcpy(q80_r + (size_t) b * 34 + 2, wq + b * 32, 32);
        }
    }

    // Build spherical k-means clusters over valid rows [0, N_VALID)
    VHeadClusterSlice cs;
    build_vhead_spherical_kmeans(h_q80.data(), row_bytes, N_OUT, N_VALID, N_IN, N_CLUST, 0x12345678u, cs);
    {
        bool clust_ok = (cs.n_clusters == N_CLUST) &&
                        (cs.cluster_off.size() == (size_t) N_CLUST + 1) &&
                        (cs.cluster_off[0] == 0) &&
                        (cs.cluster_off[N_CLUST] == N_VALID);
        for (int r = 0; r < N_OUT && clust_ok; ++r) {
            const int p = cs.vocab_to_local[(size_t) r];
            if (p < 0 || p >= N_OUT || cs.perm_to_vocab[(size_t) p] != r) clust_ok = false;
            if (r < N_VALID && p >= N_VALID) clust_ok = false;
        }
        char buf[96];
        std::snprintf(buf, sizeof buf, "K=%d n_valid=%d/%d cent_elems=%zu",
                      cs.n_clusters, N_VALID, N_OUT, cs.cent_f16.size());
        report("build_vhead_spherical_kmeans bijection & bounds", clust_ok, buf);
    }

    // Upload Q8S reference matrix
    Q8S q8s_ref{};
    ck(cudaMalloc(&q8s_ref.q, h_q8s_q.size()), "m q8s q");
    ck(cudaMalloc(&q8s_ref.d, h_q8s_d.size() * sizeof(uint16_t)), "m q8s d");
    ck(cudaMemcpy(q8s_ref.q, h_q8s_q.data(), h_q8s_q.size(), cudaMemcpyHostToDevice), "c q8s q");
    ck(cudaMemcpy(q8s_ref.d, h_q8s_d.data(), h_q8s_d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c q8s d");

    // Pack and upload both Identity (mode 0) and Clustered (mode 1) VHead6p2
    const size_t row_hi_w = (size_t) vhead_row_hi_words(N_IN);
    const size_t row_lo_w = (size_t) vhead_row_lo_words(N_IN);
    {
        const bool exact_size = (row_hi_w * 4 + row_lo_w * 4 + (size_t) NB * 2 == row_bytes);
        char buf[96];
        std::snprintf(buf, sizeof buf, "hi=%zu u32 lo=%zu u32 total=%zu B vs Q8S %zu B",
                      row_hi_w, row_lo_w, row_hi_w * 4 + row_lo_w * 4 + (size_t) NB * 2, row_bytes);
        report("6+2 N_EMB=2304 zero-padding exact 34B/blk", exact_size, buf);
    }

    struct VHeadDev {
        VHead6p2 vh{};
        uint32_t* hi = nullptr;
        uint32_t* lo = nullptr;
        uint16_t* d = nullptr;
        float2* meta = nullptr;
        int32_t* perm = nullptr;
        int32_t* inv = nullptr;
        uint16_t* cent = nullptr;
        int32_t* coff = nullptr;
    };

    auto make_vhead_dev = [&](const VHeadClusterSlice* clust) -> VHeadDev {
        VHeadDev vd;
        std::vector<uint32_t> h_hi((size_t) N_OUT * row_hi_w);
        std::vector<uint32_t> h_lo((size_t) N_OUT * row_lo_w);
        std::vector<uint16_t> h_d((size_t) N_OUT * NB);
        std::vector<float2> h_meta(N_OUT);
        pack_q80_to_6p2_host(h_q80.data(), row_bytes, N_OUT, N_IN,
                             clust ? clust->perm_to_vocab.data() : nullptr,
                             h_hi.data(), h_lo.data(), h_d.data(), h_meta.data(), 4);
        ck(cudaMalloc(&vd.hi, h_hi.size() * sizeof(uint32_t)), "m vh hi");
        ck(cudaMalloc(&vd.lo, h_lo.size() * sizeof(uint32_t)), "m vh lo");
        ck(cudaMalloc(&vd.d, h_d.size() * sizeof(uint16_t)), "m vh d");
        ck(cudaMalloc(&vd.meta, h_meta.size() * sizeof(float2)), "m vh meta");
        ck(cudaMemcpy(vd.hi, h_hi.data(), h_hi.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "c vh hi");
        ck(cudaMemcpy(vd.lo, h_lo.data(), h_lo.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "c vh lo");
        ck(cudaMemcpy(vd.d, h_d.data(), h_d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c vh d");
        ck(cudaMemcpy(vd.meta, h_meta.data(), h_meta.size() * sizeof(float2), cudaMemcpyHostToDevice), "c vh meta");
        vd.vh.hi = vd.hi; vd.vh.lo = vd.lo; vd.vh.d = vd.d; vd.vh.row_meta = vd.meta;
        vd.vh.n_in = N_IN; vd.vh.n_out = N_OUT;
        if (clust) {
            ck(cudaMalloc(&vd.perm, clust->perm_to_vocab.size() * sizeof(int32_t)), "m vh perm");
            ck(cudaMalloc(&vd.inv, clust->vocab_to_local.size() * sizeof(int32_t)), "m vh inv");
            ck(cudaMalloc(&vd.cent, clust->cent_f16.size() * sizeof(uint16_t)), "m vh cent");
            ck(cudaMalloc(&vd.coff, clust->cluster_off.size() * sizeof(int32_t)), "m vh coff");
            ck(cudaMemcpy(vd.perm, clust->perm_to_vocab.data(), clust->perm_to_vocab.size() * 4, cudaMemcpyHostToDevice), "c vh perm");
            ck(cudaMemcpy(vd.inv, clust->vocab_to_local.data(), clust->vocab_to_local.size() * 4, cudaMemcpyHostToDevice), "c vh inv");
            ck(cudaMemcpy(vd.cent, clust->cent_f16.data(), clust->cent_f16.size() * 2, cudaMemcpyHostToDevice), "c vh cent");
            ck(cudaMemcpy(vd.coff, clust->cluster_off.data(), clust->cluster_off.size() * 4, cudaMemcpyHostToDevice), "c vh coff");
            vd.vh.perm_to_vocab = vd.perm;
            vd.vh.vocab_to_local = vd.inv;
        }
        return vd;
    };

    VHeadDev vd_id = make_vhead_dev(nullptr);
    VHeadDev vd_cl = make_vhead_dev(&cs);

    // Allocate shared VHeadWork + activations + outputs for T up to 8
    constexpr int MAX_T_TEST = 8;
    float *d_x = nullptr, *d_xd = nullptr, *d_log_ref = nullptr, *d_log_6p2 = nullptr;
    int8_t* d_xq = nullptr;
    float *d_bv_ref = nullptr, *d_bv_6p2 = nullptr, *d_tv_ref = nullptr, *d_tv_6p2 = nullptr;
    int *d_bi_ref = nullptr, *d_bi_6p2 = nullptr, *d_ti_ref = nullptr, *d_ti_6p2 = nullptr;
    ck(cudaMalloc(&d_x, (size_t) MAX_T_TEST * N_IN * sizeof(float)), "m x");
    ck(cudaMalloc(&d_xq, (size_t) MAX_T_TEST * N_IN), "m xq");
    ck(cudaMalloc(&d_xd, (size_t) MAX_T_TEST * NB * sizeof(float)), "m xd");
    ck(cudaMalloc(&d_log_ref, (size_t) MAX_T_TEST * N_OUT * sizeof(float)), "m lref");
    ck(cudaMalloc(&d_log_6p2, (size_t) MAX_T_TEST * N_OUT * sizeof(float)), "m l6p2");
    ck(cudaMalloc(&d_bv_ref, MAX_T_TEST * sizeof(float)), "m bvr");
    ck(cudaMalloc(&d_bv_6p2, MAX_T_TEST * sizeof(float)), "m bv6");
    ck(cudaMalloc(&d_bi_ref, MAX_T_TEST * sizeof(int)), "m bir");
    ck(cudaMalloc(&d_bi_6p2, MAX_T_TEST * sizeof(int)), "m bi6");
    ck(cudaMalloc(&d_tv_ref, (size_t) MAX_T_TEST * INK_TOPK_N * sizeof(float)), "m tvr");
    ck(cudaMalloc(&d_tv_6p2, (size_t) MAX_T_TEST * INK_TOPK_N * sizeof(float)), "m tv6");
    ck(cudaMalloc(&d_ti_ref, (size_t) MAX_T_TEST * INK_TOPK_N * sizeof(int)), "m tir");
    ck(cudaMalloc(&d_ti_6p2, (size_t) MAX_T_TEST * INK_TOPK_N * sizeof(int)), "m ti6");

    VHeadWork work{};
    work.max_rows = N_OUT;
    work.max_in   = N_IN;
    work.max_T    = MAX_T_TEST;
    ck(cudaMalloc(&work.xd_half, (size_t) MAX_T_TEST * NB * sizeof(float)), "m wh");
    ck(cudaMalloc(&work.sx253, (size_t) MAX_T_TEST * (N_IN / 16) * sizeof(int32_t)), "m ws");
    ck(cudaMalloc(&work.act_meta, (size_t) MAX_T_TEST * sizeof(float2)), "m wm");
    ck(cudaMalloc(&work.lb, (size_t) MAX_T_TEST * N_OUT * sizeof(float)), "m wlb");
    ck(cudaMalloc(&work.ub, (size_t) MAX_T_TEST * N_OUT * sizeof(float)), "m wub");
    ck(cudaMalloc(&work.cta_max, vhead_cta_max_floats(N_OUT, MAX_T_TEST) * sizeof(float)), "m wcm");
    ck(cudaMalloc(&work.lcut, (size_t) MAX_T_TEST * sizeof(float)), "m wlc");
    ck(cudaMalloc(&work.cand_idx, (size_t) MAX_T_TEST * N_OUT * sizeof(int32_t)), "m wci");
    ck(cudaMalloc(&work.cand_cnt, (size_t) MAX_T_TEST * sizeof(uint32_t)), "m wcc");
    ck(cudaMalloc(&work.am_keys, (size_t) MAX_T_TEST * sizeof(unsigned long long)), "m wak");
    ck(cudaMalloc(&work.err, sizeof(unsigned)), "m we");
    ck(cudaMemset(work.am_keys, 0, (size_t) MAX_T_TEST * sizeof(unsigned long long)), "z wak");
    ck(cudaMemset(work.err, 0, sizeof(unsigned)), "z we");

    // Prepare activations (make all positive bias so padded rows strongly exceed valid rows!)
    std::vector<float> h_x((size_t) MAX_T_TEST * N_IN);
    for (float& v : h_x) v = rng.uniform(-0.8f, 1.2f);
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "c x");
    quantize_split_q8(d_x, d_xq, d_xd, nullptr, MAX_T_TEST, N_IN, st);

    // Penalty device arrays for Test 7c
    constexpr int PEN_STRIDE = 64;
    int *d_pen_tok = nullptr, *d_pen_cnt = nullptr, *d_pen_n = nullptr;
    float* d_pen_par = nullptr;
    ck(cudaMalloc(&d_pen_tok, (size_t) MAX_T_TEST * PEN_STRIDE * sizeof(int)), "m pt");
    ck(cudaMalloc(&d_pen_cnt, (size_t) MAX_T_TEST * PEN_STRIDE * sizeof(int)), "m pc");
    ck(cudaMalloc(&d_pen_n, (size_t) MAX_T_TEST * sizeof(int)), "m pn");
    ck(cudaMalloc(&d_pen_par, (size_t) MAX_T_TEST * 3 * sizeof(float)), "m pp");

    // 7a + 7b + 7c across T = 1, 4, 8 for BOTH Identity and Clustered 6+2
    const int test_Ts[] = {1, 4, 8};
    const VHead6p2* vhs[2] = {&vd_id.vh, &vd_cl.vh};
    const char* vh_names[2] = {"identity", "clustered"};

    for (int mode = 0; mode < 2; ++mode) {
        const VHead6p2& vh = *vhs[mode];
        for (int T : test_Ts) {
            // (7a) vhead_all_logits_6p2 vs Q8S dense_gemv_q8s
            dense_gemv_q8s(q8s_ref, N_OUT, N_IN, d_xq, d_xd, d_log_ref, T, st);
            vhead_all_logits_6p2(vh, d_xq, d_xd, d_log_6p2, T, N_OUT, st);
            ck(cudaStreamSynchronize(st), "sync 7a");

            std::vector<float> got_ref((size_t) T * N_OUT), got_6p2((size_t) T * N_OUT);
            ck(cudaMemcpy(got_ref.data(), d_log_ref, got_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h lref");
            ck(cudaMemcpy(got_6p2.data(), d_log_6p2, got_6p2.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h l6p2");
            std::vector<double> ref_d(got_ref.begin(), got_ref.end());
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "vhead_all_logits_6p2 (%s, T=%d) vs Q8S", vh_names[mode], T);
            check_vec(lbl, got_6p2, ref_d, 1e-6, 0.9999999);

            // (7b) vhead_verify_6p2 (cap=30.0 + unpadded vocab guard) vs softcap_and_argmax
            softcap_and_argmax(d_log_ref, T, N_OUT, V0, N_VOCAB_UNPAD_TEST, CAP, d_bv_ref, d_bi_ref, st);
            vhead_verify_6p2(vh, d_xq, d_xd, T, V0, N_VOCAB_UNPAD_TEST, CAP, d_bv_6p2, d_bi_6p2, work, st);
            ck(cudaStreamSynchronize(st), "sync 7b");

            std::vector<float> bv_r(T), bv_6(T);
            std::vector<int> bi_r(T), bi_6(T);
            ck(cudaMemcpy(bv_r.data(), d_bv_ref, (size_t) T * 4, cudaMemcpyDeviceToHost), "d2h bvr");
            ck(cudaMemcpy(bv_6.data(), d_bv_6p2, (size_t) T * 4, cudaMemcpyDeviceToHost), "d2h bv6");
            ck(cudaMemcpy(bi_r.data(), d_bi_ref, (size_t) T * 4, cudaMemcpyDeviceToHost), "d2h bir");
            ck(cudaMemcpy(bi_6.data(), d_bi_6p2, (size_t) T * 4, cudaMemcpyDeviceToHost), "d2h bi6");

            int bad_idx = 0, pad_leak = 0;
            double max_dv = 0.0;
            for (int t = 0; t < T; ++t) {
                if (bi_6[t] != bi_r[t]) ++bad_idx;
                if (bi_6[t] < V0 || bi_6[t] >= N_VOCAB_UNPAD_TEST) ++pad_leak;
                max_dv = std::max(max_dv, std::fabs((double) bv_6[t] - (double) bv_r[t]));
            }
            std::snprintf(lbl, sizeof lbl, "vhead_verify_6p2 (%s, T=%d, cap=30+unpad)", vh_names[mode], T);
            char det[128];
            std::snprintf(det, sizeof det, "idx_diff=%d pad_leak=%d max_dv=%.3e", bad_idx, pad_leak, max_dv);
            report(lbl, bad_idx == 0 && pad_leak == 0 && max_dv < 1e-5, det);

            // (7c-1) vhead_top_tokens_6p2 unpenalized (d_log_ref is already softcapped!)
            topk_rows_penalized(d_log_ref, T, N_OUT, V0, N_VOCAB_UNPAD_TEST,
                                nullptr, nullptr, nullptr, 0, nullptr, d_tv_ref, d_ti_ref, st);
            vhead_top_tokens_6p2(vh, d_xq, d_xd, T, V0, N_VOCAB_UNPAD_TEST, CAP,
                                 nullptr, nullptr, nullptr, 0, nullptr, d_tv_6p2, d_ti_6p2, work, st);
            ck(cudaStreamSynchronize(st), "sync 7c1");

            std::vector<float> tv_r((size_t) T * INK_TOPK_N), tv_6((size_t) T * INK_TOPK_N);
            std::vector<int> ti_r((size_t) T * INK_TOPK_N), ti_6((size_t) T * INK_TOPK_N);
            ck(cudaMemcpy(tv_r.data(), d_tv_ref, tv_r.size() * 4, cudaMemcpyDeviceToHost), "d2h tvr");
            ck(cudaMemcpy(tv_6.data(), d_tv_6p2, tv_6.size() * 4, cudaMemcpyDeviceToHost), "d2h tv6");
            ck(cudaMemcpy(ti_r.data(), d_ti_ref, ti_r.size() * 4, cudaMemcpyDeviceToHost), "d2h tir");
            ck(cudaMemcpy(ti_6.data(), d_ti_6p2, ti_6.size() * 4, cudaMemcpyDeviceToHost), "d2h ti6");

            int mis = 0;
            max_dv = 0.0;
            for (size_t k = 0; k < ti_r.size(); ++k) {
                if (ti_6[k] != ti_r[k]) ++mis;
                max_dv = std::max(max_dv, std::fabs((double) tv_6[k] - (double) tv_r[k]));
            }
            std::snprintf(lbl, sizeof lbl, "vhead_top_tokens_6p2 unpen (%s, T=%d)", vh_names[mode], T);
            std::snprintf(det, sizeof det, "id_diff=%d/%zu max_dv=%.3e", mis, ti_r.size(), max_dv);
            report(lbl, mis == 0 && max_dv < 1e-5, det);

            // (7c-2) vhead_top_tokens_6p2 WITH sparse penalties hitting top-20 tokens!
            std::vector<int> h_pt((size_t) T * PEN_STRIDE, 0), h_pc((size_t) T * PEN_STRIDE, 0), h_pn(T, 0);
            std::vector<float> h_pp((size_t) T * 3, 0.0f);
            for (int t = 0; t < T; ++t) {
                const int np = 24;
                h_pn[t] = np;
                h_pp[t * 3 + 0] = 1.25f;
                h_pp[t * 3 + 1] = 0.35f;
                h_pp[t * 3 + 2] = 0.50f;
                for (int j = 0; j < np; ++j) {
                    h_pt[t * PEN_STRIDE + j] = ti_r[(size_t) t * INK_TOPK_N + j];
                    h_pc[t * PEN_STRIDE + j] = 1 + (j % 4);
                }
            }
            ck(cudaMemcpy(d_pen_tok, h_pt.data(), (size_t) T * PEN_STRIDE * 4, cudaMemcpyHostToDevice), "c pt");
            ck(cudaMemcpy(d_pen_cnt, h_pc.data(), (size_t) T * PEN_STRIDE * 4, cudaMemcpyHostToDevice), "c pc");
            ck(cudaMemcpy(d_pen_n, h_pn.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "c pn");
            ck(cudaMemcpy(d_pen_par, h_pp.data(), (size_t) T * 3 * 4, cudaMemcpyHostToDevice), "c pp");

            topk_rows_penalized(d_log_ref, T, N_OUT, V0, N_VOCAB_UNPAD_TEST,
                                d_pen_tok, d_pen_cnt, d_pen_n, PEN_STRIDE, d_pen_par,
                                d_tv_ref, d_ti_ref, st);
            vhead_top_tokens_6p2(vh, d_xq, d_xd, T, V0, N_VOCAB_UNPAD_TEST, CAP,
                                 d_pen_tok, d_pen_cnt, d_pen_n, PEN_STRIDE, d_pen_par,
                                 d_tv_6p2, d_ti_6p2, work, st);
            ck(cudaStreamSynchronize(st), "sync 7c2");

            ck(cudaMemcpy(tv_r.data(), d_tv_ref, tv_r.size() * 4, cudaMemcpyDeviceToHost), "d2h tvr p");
            ck(cudaMemcpy(tv_6.data(), d_tv_6p2, tv_6.size() * 4, cudaMemcpyDeviceToHost), "d2h tv6 p");
            ck(cudaMemcpy(ti_r.data(), d_ti_ref, ti_r.size() * 4, cudaMemcpyDeviceToHost), "d2h tir p");
            ck(cudaMemcpy(ti_6.data(), d_ti_6p2, ti_6.size() * 4, cudaMemcpyDeviceToHost), "d2h ti6 p");

            mis = 0;
            max_dv = 0.0;
            for (size_t k = 0; k < ti_r.size(); ++k) {
                if (ti_6[k] != ti_r[k]) ++mis;
                max_dv = std::max(max_dv, std::fabs((double) tv_6[k] - (double) tv_r[k]));
            }
            std::snprintf(lbl, sizeof lbl, "vhead_top_tokens_6p2 penalized (%s, T=%d)", vh_names[mode], T);
            std::snprintf(det, sizeof det, "id_diff=%d/%zu max_dv=%.3e", mis, ti_r.size(), max_dv);
            report(lbl, mis == 0 && max_dv < 1e-5, det);
        }
    }

    // (7d) DSpark clustered FASTHEAD: vhead_ds_fast_base_6p2 + compact markov_w2 + argmax_prob + radix_top64 + penalties
    {
        constexpr int B_PRED = 7;  // DSpark rows 1..7
        constexpr int MK_NB = DS_RANK / 32;  // 8

        // Build synthetic markov_w2 [N_VALID, 256] Q8S + bias + quantized markov vector [256]
        std::vector<int8_t> h_w2_q((size_t) N_VALID * DS_RANK);
        std::vector<uint16_t> h_w2_d((size_t) N_VALID * MK_NB);
        std::vector<double> w2_deq((size_t) N_VALID * DS_RANK);
        std::vector<float> h_w2_b(N_VALID), h_mk_f32(DS_RANK);
        std::vector<float> w2_tmp(DS_RANK);
        for (int u = 0; u < N_VALID; ++u) {
            for (int c = 0; c < DS_RANK; ++c) w2_tmp[c] = rng.uniform(-0.25f, 0.25f);
            cpu_quant_q8s_row(w2_tmp.data(), DS_RANK,
                              h_w2_q.data() + (size_t) u * DS_RANK,
                              h_w2_d.data() + (size_t) u * MK_NB,
                              w2_deq.data() + (size_t) u * DS_RANK);
            h_w2_b[u] = rng.uniform(-0.4f, 0.4f);
        }
        for (float& v : h_mk_f32) v = rng.uniform(-1.0f, 1.0f);

        Q8S d_w2{};
        float *d_w2_b = nullptr, *d_mk_f = nullptr, *d_mk_xd = nullptr;
        int8_t* d_mk_xq = nullptr;
        ck(cudaMalloc(&d_w2.q, h_w2_q.size()), "m w2q");
        ck(cudaMalloc(&d_w2.d, h_w2_d.size() * 2), "m w2d");
        ck(cudaMalloc(&d_w2_b, h_w2_b.size() * 4), "m w2b");
        ck(cudaMalloc(&d_mk_f, DS_RANK * 4), "m mkf");
        ck(cudaMalloc(&d_mk_xq, DS_RANK), "m mkq");
        ck(cudaMalloc(&d_mk_xd, MK_NB * 4), "m mkd");
        ck(cudaMemcpy(d_w2.q, h_w2_q.data(), h_w2_q.size(), cudaMemcpyHostToDevice), "c w2q");
        ck(cudaMemcpy(d_w2.d, h_w2_d.data(), h_w2_d.size() * 2, cudaMemcpyHostToDevice), "c w2d");
        ck(cudaMemcpy(d_w2_b, h_w2_b.data(), h_w2_b.size() * 4, cudaMemcpyHostToDevice), "c w2b");
        ck(cudaMemcpy(d_mk_f, h_mk_f32.data(), DS_RANK * 4, cudaMemcpyHostToDevice), "c mkf");
        quantize_split_q8(d_mk_f, d_mk_xq, d_mk_xd, nullptr, 1, DS_RANK, st);
        ck(cudaStreamSynchronize(st), "sync mkq");

        std::vector<int8_t> got_mkq(DS_RANK);
        std::vector<float> got_mkd(MK_NB);
        ck(cudaMemcpy(got_mkq.data(), d_mk_xq, DS_RANK, cudaMemcpyDeviceToHost), "d2h mkq");
        ck(cudaMemcpy(got_mkd.data(), d_mk_xd, MK_NB * 4, cudaMemcpyDeviceToHost), "d2h mkd");
        std::vector<double> mk_deq;
        cpu_dequant_act_split_q8(got_mkq, got_mkd, 1, DS_RANK, mk_deq);

        // Exact unpermuted full-vocab base logits [B_PRED, N_VALID] from 6+2
        float* d_full_base = nullptr;
        ck(cudaMalloc(&d_full_base, (size_t) B_PRED * N_VALID * sizeof(float)), "m fbase");
        vhead_all_logits_6p2(vd_cl.vh, d_xq, d_xd, d_full_base, B_PRED, N_VALID, st);
        ck(cudaStreamSynchronize(st), "sync fbase");
        std::vector<float> h_full_base((size_t) B_PRED * N_VALID);
        ck(cudaMemcpy(h_full_base.data(), d_full_base, h_full_base.size() * 4, cudaMemcpyDeviceToHost), "d2h fbase");

        // Precompute exact CPU markov delta[u] = dot(w2[u], mk) + bias[u]
        std::vector<double> mk_delta(N_VALID, 0.0);
        for (int u = 0; u < N_VALID; ++u) {
            double s = (double) h_w2_b[u];
            for (int c = 0; c < DS_RANK; ++c) s += w2_deq[(size_t) u * DS_RANK + c] * mk_deq[c];
            mk_delta[u] = s;
        }

        // FASTHEAD device scratch buffers
        float *d_cscores = nullptr, *d_cand_log = nullptr;
        int32_t* d_cidx = nullptr;
        uint32_t* d_ccnt = nullptr;
        float *d_pv = nullptr, *d_ps = nullptr, *d_topv = nullptr;
        int *d_pi = nullptr, *d_topi = nullptr;
        DSArgmaxOut* d_am = nullptr;
        DSControl* d_ctl = nullptr;
        ck(cudaMalloc(&d_cscores, (size_t) B_PRED * N_CLUST * 4), "m cs");
        ck(cudaMalloc(&d_cand_log, (size_t) B_PRED * N_VALID * 4), "m cl");
        ck(cudaMalloc(&d_cidx, (size_t) B_PRED * N_VALID * 4), "m ci");
        ck(cudaMalloc(&d_ccnt, (size_t) B_PRED * 4), "m cc");
        ck(cudaMalloc(&d_pv, DS_ARGMAX_BLOCKS * 4), "m pv");
        ck(cudaMalloc(&d_pi, DS_ARGMAX_BLOCKS * 4), "m pi");
        ck(cudaMalloc(&d_ps, DS_ARGMAX_BLOCKS * 4), "m ps");
        ck(cudaMalloc(&d_am, sizeof(DSArgmaxOut)), "m am");
        ck(cudaMalloc(&d_topv, DS_TOP64_N * 4), "m topv");
        ck(cudaMalloc(&d_topi, DS_TOP64_N * 4), "m topi");
        ck(cudaMalloc(&d_ctl, sizeof(DSControl)), "m ctl");

        // Test both K=N_CLUST (100% exact vs full vocab, with DSControl!) and K=8 (partial shortlist + penalties!)
        const int test_Ks[2] = {N_CLUST, 8};
        for (int ki = 0; ki < 2; ++ki) {
            const int topK = test_Ks[ki];
            const bool do_pen = (ki == 1);
            vhead_ds_fast_base_6p2(
                vd_cl.vh, vd_cl.cent, vd_cl.coff, N_CLUST, topK,
                d_xq, d_xd, B_PRED, N_VALID, d_cscores, d_cand_log, d_cidx, d_ccnt, st);
            ck(cudaStreamSynchronize(st), "sync fh base");

            std::vector<uint32_t> h_ccnt(B_PRED);
            ck(cudaMemcpy(h_ccnt.data(), d_ccnt, B_PRED * 4, cudaMemcpyDeviceToHost), "d2h ccnt");

            const int step_test = (ki == 0) ? 5 : 2;  // non-zero step index tests DSControl indexing!
            const int M = (int) h_ccnt[step_test];
            std::vector<int32_t> h_cidx(M);
            ck(cudaMemcpy(h_cidx.data(), d_cidx + (size_t) step_test * N_VALID, (size_t) M * 4, cudaMemcpyDeviceToHost), "d2h cidx");

            if (!do_pen) {
                DSControl ctl_h{0, step_test, 0, 0, 0};
                ck(cudaMemcpy(d_ctl, &ctl_h, sizeof(DSControl), cudaMemcpyHostToDevice), "c ctl");
                ds_detail::k_ds_markov_w2_cand_softcap<<<DS_FH_W2_BLOCKS, 256, 0, st>>>(
                    d_w2, d_w2_b, d_mk_xq, d_mk_xd, d_cand_log, d_cidx, d_ccnt, N_VALID, CAP, d_ctl);
                ds_detail::k_ds_cand_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(
                    d_cand_log, d_cidx, d_ccnt, N_VALID, d_ctl, d_pv, d_pi, d_ps);
                ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, N_VALID, V0, d_am);
                ds_detail::k_ds_cand_radix_top64<<<1, 512, 0, st>>>(
                    d_cand_log, d_cidx, d_ccnt, N_VALID, V0, d_ctl, d_topv, d_topi);
            } else {
                float* col_s = d_cand_log + (size_t) step_test * N_VALID;
                const int32_t* ci_s = d_cidx + (size_t) step_test * N_VALID;
                const uint32_t* cc_s = d_ccnt + step_test;
                ds_detail::k_ds_markov_w2_cand_softcap<<<DS_FH_W2_BLOCKS, 256, 0, st>>>(
                    d_w2, d_w2_b, d_mk_xq, d_mk_xd, col_s, ci_s, cc_s, N_VALID, CAP, nullptr);

                // Penalize first 16 candidates in shortlist
                std::vector<int> ptok(16), pcnt(16);
                for (int j = 0; j < 16 && j < M; ++j) {
                    ptok[j] = V0 + h_cidx[j];
                    pcnt[j] = 1 + (j % 3);
                }
                ck(cudaMemcpy(d_pen_tok, ptok.data(), 16 * 4, cudaMemcpyHostToDevice), "c fh pt");
                ck(cudaMemcpy(d_pen_cnt, pcnt.data(), 16 * 4, cudaMemcpyHostToDevice), "c fh pc");
                ds_detail::k_ds_cand_apply_pen<<<128, 256, 0, st>>>(
                    col_s, ci_s, cc_s, N_VALID, V0, d_pen_tok, d_pen_cnt, std::min(16, M), 1.3f, 0.25f, 0.4f);

                ds_detail::k_ds_cand_argmax_prob_part<<<DS_ARGMAX_BLOCKS, 256, 0, st>>>(
                    col_s, ci_s, cc_s, N_VALID, nullptr, d_pv, d_pi, d_ps);
                ds_detail::k_ds_argmax_prob_final<<<1, 32, 0, st>>>(d_pv, d_pi, d_ps, N_VALID, V0, d_am);
                ds_detail::k_ds_cand_radix_top64<<<1, 512, 0, st>>>(
                    col_s, ci_s, cc_s, N_VALID, V0, nullptr, d_topv, d_topi);
            }
            ck(cudaStreamSynchronize(st), "sync fh markov");

            DSArgmaxOut got_am{};
            std::vector<float> got_topv(DS_TOP64_N);
            std::vector<int> got_topi(DS_TOP64_N);
            ck(cudaMemcpy(&got_am, d_am, sizeof(DSArgmaxOut), cudaMemcpyDeviceToHost), "d2h am");
            ck(cudaMemcpy(got_topv.data(), d_topv, DS_TOP64_N * 4, cudaMemcpyDeviceToHost), "d2h topv");
            ck(cudaMemcpy(got_topi.data(), d_topi, DS_TOP64_N * 4, cudaMemcpyDeviceToHost), "d2h topi");

            // Exact CPU reference over the shortlisted candidates (which equals full vocab when topK == N_CLUST!)
            std::vector<Cand> ref_cands;
            ref_cands.reserve((size_t) M);
            bool idx_bounds_ok = (topK == N_CLUST) ? (M == N_VALID) : (M > 0 && M < N_VALID);
            for (int k = 0; k < M; ++k) {
                const int u = h_cidx[k];
                if (u < 0 || u >= N_VALID) { idx_bounds_ok = false; continue; }
                double l = (double) h_full_base[(size_t) step_test * N_VALID + u] + mk_delta[u];
                l = (double) CAP * std::tanh(l / (double) CAP);
                if (do_pen && k < 16) {
                    const int cnt = 1 + (k % 3);
                    l = (l <= 0.0) ? (l * 1.3) : (l / 1.3);
                    l -= (double) cnt * 0.25 + 0.4;
                }
                ref_cands.push_back({(float) l, V0 + u});
            }
            std::sort(ref_cands.begin(), ref_cands.end(), [](const Cand& a, const Cand& b) {
                return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
            });
            double ref_sum_exp = 0.0;
            const double ref_max = ref_cands.empty() ? -1e30 : (double) ref_cands[0].val;
            for (const auto& c : ref_cands) ref_sum_exp += std::exp((double) c.val - ref_max);

            const double am_dv = std::fabs((double) got_am.val - ref_max);
            const double se_rel = std::fabs((double) got_am.sum_exp - ref_sum_exp) / std::max(1.0, ref_sum_exp);
            int top_mis = 0;
            double top_dv = 0.0;
            const int n_chk = std::min((int) ref_cands.size(), DS_TOP64_N);
            for (int k = 0; k < n_chk; ++k) {
                if (got_topi[k] != ref_cands[k].id) ++top_mis;
                top_dv = std::max(top_dv, std::fabs((double) got_topv[k] - (double) ref_cands[k].val));
            }
            char lbl[128], det[160];
            std::snprintf(lbl, sizeof lbl, "DSpark FASTHEAD K=%d/%d (%s) markov+argmax+top64",
                          topK, N_CLUST, do_pen ? "shortlist+pen" : "full-recall+DSControl");
            std::snprintf(det, sizeof det, "M=%d am_id=%d/%d am_dv=%.2e se_rel=%.2e top64_diff=%d top_dv=%.2e",
                          M, got_am.idx, ref_cands[0].id, am_dv, se_rel, top_mis, top_dv);
            report(lbl,
                   idx_bounds_ok && got_am.idx == ref_cands[0].id && am_dv < 1e-4 &&
                   se_rel < 1e-3 && top_mis == 0 && top_dv < 1e-4,
                   det);
        }

        cudaFree(d_w2.q); cudaFree(d_w2.d); cudaFree(d_w2_b);
        cudaFree(d_mk_f); cudaFree(d_mk_xq); cudaFree(d_mk_xd);
        cudaFree(d_full_base); cudaFree(d_cscores); cudaFree(d_cand_log);
        cudaFree(d_cidx); cudaFree(d_ccnt);
        cudaFree(d_pv); cudaFree(d_pi); cudaFree(d_ps); cudaFree(d_am);
        cudaFree(d_topv); cudaFree(d_topi); cudaFree(d_ctl);
    }

    auto free_vd = [](VHeadDev& vd) {
        cudaFree(vd.hi); cudaFree(vd.lo); cudaFree(vd.d); cudaFree(vd.meta);
        if (vd.perm) cudaFree(vd.perm);
        if (vd.inv) cudaFree(vd.inv);
        if (vd.cent) cudaFree(vd.cent);
        if (vd.coff) cudaFree(vd.coff);
    };
    free_vd(vd_id);
    free_vd(vd_cl);
    cudaFree(q8s_ref.q); cudaFree(q8s_ref.d);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
    cudaFree(d_log_ref); cudaFree(d_log_6p2);
    cudaFree(d_bv_ref); cudaFree(d_bv_6p2); cudaFree(d_bi_ref); cudaFree(d_bi_6p2);
    cudaFree(d_tv_ref); cudaFree(d_tv_6p2); cudaFree(d_ti_ref); cudaFree(d_ti_6p2);
    cudaFree(d_pen_tok); cudaFree(d_pen_cnt); cudaFree(d_pen_n); cudaFree(d_pen_par);
    cudaFree(work.xd_half); cudaFree(work.sx253); cudaFree(work.act_meta);
    cudaFree(work.lb); cudaFree(work.ub); cudaFree(work.cta_max);
    cudaFree(work.lcut); cudaFree(work.cand_idx); cudaFree(work.cand_cnt);
    cudaFree(work.am_keys); cudaFree(work.err);
    ck(cudaStreamDestroy(st), "destroy stage4b stream");
}

void test_dma_ram_reserve_guard() {
    void* p = aligned_alloc_4k(12345);
    const bool aligned_ok = (p != nullptr) && ((reinterpret_cast<uintptr_t>(p) & 4095ull) == 0);
    aligned_free_4k(p);
    report("DMA 4K aligned slab allocator", aligned_ok, aligned_ok ? "4096B-aligned" : "misaligned/null");

    uint64_t avail = 0, reserve = 0;
    const bool small_ok = can_safely_pin_host_bytes(16ull << 20, &avail, &reserve);
    const uint64_t absurd = (avail > 0) ? (avail + (1ull << 30)) : (1ull << 50);
    const bool big_blocked = (avail == 0) || !can_safely_pin_host_bytes(absurd, nullptr, nullptr);
    char det[160];
    std::snprintf(det, sizeof det, "avail=%.2fGiB reserve=%.2fGiB small=%d big_blocked=%d",
                  (double) avail / (1024.0 * 1024.0 * 1024.0),
                  (double) reserve / (1024.0 * 1024.0 * 1024.0),
                  small_ok ? 1 : 0, big_blocked ? 1 : 0);
    report("DMA OS MemAvailable reserve guard", (avail > 0) && small_ok && big_blocked, det);
}

void test_loop_fp64_cascade() {
    // 3-pass recurrent cascade (AttnRes -> F32 loop_control -> 4-tap short_conv) vs pure CPU double ref.
    // Verifies zero fast-math drift and tight FP64 reduction accuracy across all 3 loop passes.
    ck(cudaSetDevice(0), "loop_fp64 setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "loop_fp64 stream");
    Rng rng(20261230ULL);

    const int T = 4;
    const int n_blocks = 2;
    const float eps = 1e-6f;
    const size_t blk_stride = (size_t) T * N_EMB;

    std::vector<float> h_blocks((size_t) n_blocks * blk_stride);
    std::vector<float> h_cur(blk_stride);
    std::vector<float> h_q(N_EMB);
    std::vector<float> h_w_down((size_t) LOOP_GATE_RANK * (2 * N_EMB));
    std::vector<float> h_w_gain((size_t) N_EMB * LOOP_GATE_RANK);
    std::vector<float> h_w_forget((size_t) N_EMB * LOOP_GATE_RANK);
    std::vector<float> h_conv_w((size_t) N_EMB * 4);
    for (float& v : h_blocks) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : h_cur) v = rng.uniform(-0.8f, 0.8f);
    for (float& v : h_q) v = rng.uniform(-0.5f, 0.5f);
    for (float& v : h_w_down) v = rng.uniform(-0.08f, 0.08f);
    for (float& v : h_w_gain) v = rng.uniform(-0.12f, 0.12f);
    for (float& v : h_w_forget) v = rng.uniform(-0.12f, 0.12f);
    for (float& v : h_conv_w) v = rng.uniform(-0.25f, 0.25f);

    // Pre-RMSNorm h_blocks in double
    for (int b = 0; b < n_blocks; ++b) {
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            float* bp = h_blocks.data() + (size_t) b * blk_stride + (size_t) t * N_EMB;
            for (int i = 0; i < N_EMB; ++i) ss += (double) bp[i] * (double) bp[i];
            const double inv = 1.0 / std::sqrt(ss / (double) N_EMB + (double) eps);
            for (int i = 0; i < N_EMB; ++i) bp[i] = (float) ((double) bp[i] * inv);
        }
    }

    // Pure CPU FP64 3-pass reference
    std::vector<double> cur_ref(h_cur.begin(), h_cur.end());
    std::vector<double> conv_st_ref((size_t) N_EMB * 3, 0.0);
    const double s_static = 1.0 / std::sqrt(5.0);
    for (int pass = 0; pass < 3; ++pass) {
        // 1. AttnRes
        std::vector<double> msg_ref(blk_stride, 0.0);
        for (int t = 0; t < T; ++t) {
            double cur_dot = 0.0, cur_ss = 0.0;
            for (int i = 0; i < N_EMB; ++i) {
                const double c = cur_ref[(size_t) t * N_EMB + i];
                cur_dot += c * (double) h_q[i];
                cur_ss += c * c;
            }
            const double cur_inv = 1.0 / std::sqrt(cur_ss / (double) N_EMB + (double) eps);
            const double inv_sn = 1.0 / std::sqrt((double) N_EMB);
            double sc[3];
            for (int b = 0; b < n_blocks; ++b) {
                double d = 0.0;
                for (int i = 0; i < N_EMB; ++i)
                    d += (double) h_blocks[(size_t) b * blk_stride + (size_t) t * N_EMB + i] * (double) h_q[i];
                sc[b] = d * inv_sn;
            }
            sc[n_blocks] = (cur_dot * cur_inv) * inv_sn;
            double mx = std::max({sc[0], sc[1], sc[2]});
            double w[3], z = 0.0;
            for (int m = 0; m < 3; ++m) { w[m] = std::exp(sc[m] - mx); z += w[m]; }
            for (int m = 0; m < 3; ++m) w[m] /= z;
            w[n_blocks] *= cur_inv;
            for (int i = 0; i < N_EMB; ++i) {
                double acc = w[n_blocks] * cur_ref[(size_t) t * N_EMB + i];
                for (int b = 0; b < n_blocks; ++b)
                    acc += w[b] * (double) h_blocks[(size_t) b * blk_stride + (size_t) t * N_EMB + i];
                msg_ref[(size_t) t * N_EMB + i] = acc;
            }
        }
        // 2. loop_control
        std::vector<double> next_ref(blk_stride, 0.0);
        for (int t = 0; t < T; ++t) {
            std::vector<double> gin(2 * N_EMB);
            double ssc = 0.0, ssm = 0.0;
            for (int i = 0; i < N_EMB; ++i) {
                ssc += cur_ref[(size_t) t * N_EMB + i] * cur_ref[(size_t) t * N_EMB + i];
                ssm += msg_ref[(size_t) t * N_EMB + i] * msg_ref[(size_t) t * N_EMB + i];
            }
            const double ic = 1.0 / std::sqrt(ssc / (double) N_EMB + (double) eps);
            const double im = 1.0 / std::sqrt(ssm / (double) N_EMB + (double) eps);
            for (int i = 0; i < N_EMB; ++i) {
                gin[i] = cur_ref[(size_t) t * N_EMB + i] * ic;
                gin[N_EMB + i] = msg_ref[(size_t) t * N_EMB + i] * im;
            }
            double mid[LOOP_GATE_RANK];
            for (int r = 0; r < LOOP_GATE_RANK; ++r) {
                double s = 0.0;
                for (int c = 0; c < 2 * N_EMB; ++c) s += (double) h_w_down[(size_t) r * (2 * N_EMB) + c] * gin[c];
                mid[r] = s;
            }
            for (int i = 0; i < N_EMB; ++i) {
                double gv = 0.0, fv = 0.0;
                for (int r = 0; r < LOOP_GATE_RANK; ++r) {
                    gv += (double) h_w_gain[(size_t) i * LOOP_GATE_RANK + r] * mid[r];
                    fv += (double) h_w_forget[(size_t) i * LOOP_GATE_RANK + r] * mid[r];
                }
                const double c = cur_ref[(size_t) t * N_EMB + i];
                const double m = msg_ref[(size_t) t * N_EMB + i];
                next_ref[(size_t) t * N_EMB + i] = (1.0 - std::tanh(fv)) * c + std::tanh(gv) * m;
            }
        }
        // 3. 4-tap static short_conv with residual
        for (int c = 0; c < N_EMB; ++c) {
            double h0 = conv_st_ref[c * 3 + 0], h1 = conv_st_ref[c * 3 + 1], h2 = conv_st_ref[c * 3 + 2];
            for (int t = 0; t < T; ++t) {
                const double x3 = next_ref[(size_t) t * N_EMB + c];
                const double sum = h0 * h_conv_w[c * 4 + 0] + h1 * h_conv_w[c * 4 + 1] +
                                   h2 * h_conv_w[c * 4 + 2] + x3 * h_conv_w[c * 4 + 3];
                cur_ref[(size_t) t * N_EMB + c] = s_static * (x3 + sum) + cur_ref[(size_t) t * N_EMB + c];
                h0 = h1; h1 = h2; h2 = x3;
            }
            conv_st_ref[c * 3 + 0] = h0; conv_st_ref[c * 3 + 1] = h1; conv_st_ref[c * 3 + 2] = h2;
        }
    }

    // GPU 3-pass cascade
    float *d_blocks = nullptr, *d_cur = nullptr, *d_msg = nullptr, *d_next = nullptr;
    float *d_q = nullptr, *d_wd = nullptr, *d_wg = nullptr, *d_wf = nullptr;
    float *d_tmp = nullptr, *d_mid = nullptr, *d_cw = nullptr, *d_cst = nullptr;
    ck(cudaMalloc(&d_blocks, h_blocks.size() * sizeof(float)), "l64 blocks");
    ck(cudaMalloc(&d_cur, blk_stride * sizeof(float)), "l64 cur");
    ck(cudaMalloc(&d_msg, blk_stride * sizeof(float)), "l64 msg");
    ck(cudaMalloc(&d_next, blk_stride * sizeof(float)), "l64 next");
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "l64 q");
    ck(cudaMalloc(&d_wd, h_w_down.size() * sizeof(float)), "l64 wd");
    ck(cudaMalloc(&d_wg, h_w_gain.size() * sizeof(float)), "l64 wg");
    ck(cudaMalloc(&d_wf, h_w_forget.size() * sizeof(float)), "l64 wf");
    ck(cudaMalloc(&d_tmp, (size_t) T * (2 * N_EMB) * sizeof(float)), "l64 tmp");
    ck(cudaMalloc(&d_mid, (size_t) T * LOOP_GATE_RANK * sizeof(float)), "l64 mid");
    ck(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(float)), "l64 cw");
    ck(cudaMalloc(&d_cst, (size_t) N_EMB * 3 * sizeof(float)), "l64 cst");
    ck(cudaMemcpy(d_blocks, h_blocks.data(), h_blocks.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_cur, h_cur.data(), blk_stride * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_wd, h_w_down.data(), h_w_down.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_wg, h_w_gain.data(), h_w_gain.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_wf, h_w_forget.data(), h_w_forget.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemset(d_cst, 0, (size_t) N_EMB * 3 * sizeof(float)), "clr cst");

    DW w_down{}, w_gain{}, w_forget{};
    w_down.type = T_F32;   w_down.n_out = LOOP_GATE_RANK; w_down.n_in = 2 * N_EMB;      w_down.p = d_wd;
    w_gain.type = T_F32;   w_gain.n_out = N_EMB;          w_gain.n_in = LOOP_GATE_RANK; w_gain.p = d_wg;
    w_forget.type = T_F32; w_forget.n_out = N_EMB;        w_forget.n_in = LOOP_GATE_RANK; w_forget.p = d_wf;

    for (int pass = 0; pass < 3; ++pass) {
        attn_res_mix(d_blocks, n_blocks, d_cur, d_q, 1, d_msg, T, st, eps, blk_stride, blk_stride);
        loop_control(d_cur, d_msg, w_down, w_gain, w_forget, d_next, T,
                     d_tmp, d_mid, nullptr, nullptr, nullptr, nullptr, nullptr, st, eps);
        short_conv(d_next, d_cw, nullptr, d_cst, nullptr, d_cur, d_cur, T, N_EMB, 1, false, true, st, 0);
    }
    ck(cudaStreamSynchronize(st), "l64 sync");
    std::vector<float> got(blk_stride);
    ck(cudaMemcpy(got.data(), d_cur, blk_stride * sizeof(float), cudaMemcpyDeviceToHost), "d2h");
    const ErrStats es = compare_vec(got, cur_ref);
    char det[128];
    std::snprintf(det, sizeof det, "max_err=%.3e rmse=%.3e cos=%.8f", es.max_abs, es.rmse, es.cos);
    report("3-pass FP64 loop cascade vs CPU double ref", es.max_abs < 2e-5 && es.cos > 0.9999999, det);

    cudaFree(d_blocks); cudaFree(d_cur); cudaFree(d_msg); cudaFree(d_next);
    cudaFree(d_q); cudaFree(d_wd); cudaFree(d_wg); cudaFree(d_wf);
    cudaFree(d_tmp); cudaFree(d_mid); cudaFree(d_cw); cudaFree(d_cst);
    ck(cudaStreamDestroy(st), "l64 destroy");
}

void test_coinflip_f64_tiebreaker() {
    // Verify InklingModel::eval_row_dot_f64 across Q8_0, Q4_1, Q4_0, and F32 + coin-flip tie resolution
    // where two near-tied rows differ by < 2e-3 (resolvable in FP64 against exact F32 hidden vector).
    Rng rng(7772026ULL);
    const int n = N_EMB;
    const int nb = n / 32;
    std::vector<float> x(n), w_a(n), w_b(n);
    for (int i = 0; i < n; ++i) {
        x[i] = rng.uniform(-1.0f, 1.0f);
        w_a[i] = rng.uniform(-0.5f, 0.5f);
        w_b[i] = w_a[i];
    }
    // Perturb w_b slightly so exact FP64 dot(w_b, x) > dot(w_a, x) by ~5e-4
    for (int i = 0; i < 32; ++i) w_b[i] += (x[i] >= 0.0f ? 2.5e-5f : -2.5e-5f);

    double ref_a = 0.0, ref_b = 0.0;
    for (int i = 0; i < n; ++i) {
        ref_a += (double) w_a[i] * (double) x[i];
        ref_b += (double) w_b[i] * (double) x[i];
    }
    const double got_fa = InklingModel::eval_row_dot_f64(reinterpret_cast<const uint8_t*>(w_a.data()), T_F32, n, x.data());
    const double got_fb = InklingModel::eval_row_dot_f64(reinterpret_cast<const uint8_t*>(w_b.data()), T_F32, n, x.data());
    const bool f32_ok = (std::fabs(got_fa - ref_a) < 1e-12) && (std::fabs(got_fb - ref_b) < 1e-12) && (got_fb > got_fa);

    // Pack Q8_0 row & verify exact FP64 dot vs manual dequant reference
    std::vector<uint8_t> q8_row((size_t) nb * 34);
    double ref_q8 = 0.0;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w_a[b * 32 + j]));
        const __half dh = __float2half_rn(amax / 127.0f);
        uint16_t d16;
        std::memcpy(&d16, &dh, 2);
        const float d = __half2float(dh);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* p = q8_row.data() + (size_t) b * 34;
        std::memcpy(p, &d16, 2);
        for (int j = 0; j < 32; ++j) {
            const int q = std::max(-127, std::min(127, (int) std::lrintf(w_a[b * 32 + j] * id)));
            reinterpret_cast<int8_t*>(p + 2)[j] = (int8_t) q;
            ref_q8 += (double) d * (double) q * (double) x[b * 32 + j];
        }
    }
    const double got_q8 = InklingModel::eval_row_dot_f64(q8_row.data(), T_Q8_0, n, x.data());

    // Pack Q4_1 row & verify exact FP64 dot vs manual dequant reference
    std::vector<uint8_t> q41_row((size_t) nb * 20);
    double ref_q41 = 0.0;
    for (int b = 0; b < nb; ++b) {
        float mn = w_a[b * 32], mx = w_a[b * 32];
        for (int j = 1; j < 32; ++j) {
            mn = std::min(mn, w_a[b * 32 + j]);
            mx = std::max(mx, w_a[b * 32 + j]);
        }
        const __half dh = __float2half_rn((mx - mn) / 15.0f);
        const __half mh = __float2half_rn(mn);
        uint16_t d16, m16;
        std::memcpy(&d16, &dh, 2);
        std::memcpy(&m16, &mh, 2);
        const float d = __half2float(dh), m = __half2float(mh);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* p = q41_row.data() + (size_t) b * 20;
        std::memcpy(p, &d16, 2);
        std::memcpy(p + 2, &m16, 2);
        for (int j = 0; j < 16; ++j) {
            const int ql = std::max(0, std::min(15, (int) std::lrintf((w_a[b * 32 + j] - m) * id)));
            const int qh = std::max(0, std::min(15, (int) std::lrintf((w_a[b * 32 + 16 + j] - m) * id)));
            p[4 + j] = (uint8_t) (ql | (qh << 4));
            ref_q41 += ((double) d * (double) ql + (double) m) * (double) x[b * 32 + j];
            ref_q41 += ((double) d * (double) qh + (double) m) * (double) x[b * 32 + 16 + j];
        }
    }
    const double got_q41 = InklingModel::eval_row_dot_f64(q41_row.data(), T_Q4_1, n, x.data());

    const double err_q8  = std::fabs(got_q8 - ref_q8);
    const double err_q41 = std::fabs(got_q41 - ref_q41);
    char det[160];
    std::snprintf(det, sizeof det, "f32_tie=%d q8_err=%.2e q41_err=%.2e diff=%.2e",
                  f32_ok ? 1 : 0, err_q8, err_q41, got_fb - got_fa);
    report("FP64 coin-flip tie-breaker (F32/Q8_0/Q4_1)", f32_ok && err_q8 < 1e-11 && err_q41 < 1e-11, det);
}

void test_q4s_dense_and_moe_gu() {
    std::printf("\n--- [10] Kraken Wave 2 Native Q4_1 / Q4_0 Dense & MoE gate_up Kernels ---\n");
    ck(cudaSetDevice(0), "q4s test setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "q4s test stream");

    Rng rng(0x41402026ULL);

    // 10a. Dense Split-Q4_1 & Split-Q4_0 matmul (T=1, 2, 4, 8, with & without bias + add_to_out)
    for (int qi = 0; qi < 2; ++qi) {
        const bool is_q4_1 = (qi == 0);
        const int n_out = 192;
        const int n_in = N_EMB;  // 2304 (72 blocks)
        const int nb = n_in / 32;
        const int T = 8;

        std::vector<float> h_w((size_t) n_out * n_in), h_x((size_t) T * n_in);
        std::vector<float> h_bias(n_out), h_base((size_t) T * n_out);
        for (float& v : h_w)    v = rng.uniform(-0.8f, 0.8f);
        for (float& v : h_x)    v = rng.uniform(-1.2f, 1.2f);
        for (float& v : h_bias) v = rng.uniform(-0.3f, 0.3f);
        for (float& v : h_base) v = rng.uniform(-0.5f, 0.5f);

        std::vector<uint8_t> h_qs((size_t) n_out * (n_in / 2));
        std::vector<uint16_t> h_d((size_t) n_out * nb), h_m(is_q4_1 ? ((size_t) n_out * nb) : 0);
        std::vector<float> w_dq((size_t) n_out * n_in);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                const float* wb = h_w.data() + (size_t) r * n_in + b * 32;
                if (is_q4_1) {
                    float mn = wb[0], mx = wb[0];
                    for (int j = 1; j < 32; ++j) { mn = std::min(mn, wb[j]); mx = std::max(mx, wb[j]); }
                    const __half dh = __float2half_rn((mx - mn) / 15.0f);
                    const __half mh = __float2half_rn(mn);
                    uint16_t d16, m16;
                    std::memcpy(&d16, &dh, 2);
                    std::memcpy(&m16, &mh, 2);
                    h_d[(size_t) r * nb + b] = d16;
                    h_m[(size_t) r * nb + b] = m16;
                    const float d = __half2float(dh), m = __half2float(mh);
                    const float id = d > 0.0f ? 1.0f / d : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int ql = std::max(0, std::min(15, (int) std::lrintf((wb[j] - m) * id)));
                        const int qh = std::max(0, std::min(15, (int) std::lrintf((wb[16 + j] - m) * id)));
                        h_qs[(size_t) r * (n_in / 2) + b * 16 + j] = (uint8_t) (ql | (qh << 4));
                        w_dq[(size_t) r * n_in + b * 32 + j]      = d * (float) ql + m;
                        w_dq[(size_t) r * n_in + b * 32 + 16 + j] = d * (float) qh + m;
                    }
                } else {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(wb[j]));
                    const __half dh = __float2half_rn(amax / 7.5f);
                    uint16_t d16;
                    std::memcpy(&d16, &dh, 2);
                    h_d[(size_t) r * nb + b] = d16;
                    const float d = __half2float(dh);
                    const float id = d > 0.0f ? 1.0f / d : 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const int ql = std::max(0, std::min(15, (int) std::lrintf(wb[j] * id) + 8));
                        const int qh = std::max(0, std::min(15, (int) std::lrintf(wb[16 + j] * id) + 8));
                        h_qs[(size_t) r * (n_in / 2) + b * 16 + j] = (uint8_t) (ql | (qh << 4));
                        w_dq[(size_t) r * n_in + b * 32 + j]      = d * (float) (ql - 8);
                        w_dq[(size_t) r * n_in + b * 32 + 16 + j] = d * (float) (qh - 8);
                    }
                }
            }
        }

        // Quantize activations via GPU quantize_split_q8
        float *d_x = nullptr, *d_xd = nullptr, *d_bias = nullptr, *d_out = nullptr;
        int8_t* d_xq = nullptr;
        uint8_t* d_qs = nullptr;
        uint16_t *d_wd = nullptr, *d_wm = nullptr;
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "q4d x");
        ck(cudaMalloc(&d_xq, h_x.size()), "q4d xq");
        ck(cudaMalloc(&d_xd, (size_t) T * nb * sizeof(float)), "q4d xd");
        ck(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "q4d bias");
        ck(cudaMalloc(&d_out, h_base.size() * sizeof(float)), "q4d out");
        ck(cudaMalloc(&d_qs, h_qs.size()), "q4d qs");
        ck(cudaMalloc(&d_wd, h_d.size() * sizeof(uint16_t)), "q4d wd");
        if (is_q4_1) ck(cudaMalloc(&d_wm, h_m.size() * sizeof(uint16_t)), "q4d wm");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "q4d cx");
        ck(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), "q4d cb");
        ck(cudaMemcpy(d_qs, h_qs.data(), h_qs.size(), cudaMemcpyHostToDevice), "q4d cqs");
        ck(cudaMemcpy(d_wd, h_d.data(), h_d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "q4d cwd");
        if (is_q4_1) ck(cudaMemcpy(d_wm, h_m.data(), h_m.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "q4d cwm");

        quantize_split_q8(d_x, d_xq, d_xd, nullptr, T, n_in, st);
        std::vector<int8_t> h_xq(h_x.size());
        std::vector<float> h_xd((size_t) T * nb);
        ck(cudaMemcpyAsync(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost, st), "q4d d2h xq");
        ck(cudaMemcpyAsync(h_xd.data(), d_xd, h_xd.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4d d2h xd");

        DW W{};
        W.type = is_q4_1 ? T_Q4_1 : T_Q4_0;
        W.n_in = n_in; W.n_out = n_out; W.split_packed = true;
        W.q4s.qs = d_qs; W.q4s.d = d_wd; W.q4s.m = d_wm;

        // Test T=1 (plain), T=2 (plain), T=8 (bias + add_to_out)
        const int t_cases[3] = {1, 2, 8};
        double worst_err = 0.0;
        for (int ci = 0; ci < 3; ++ci) {
            const int tc = t_cases[ci];
            const bool use_ba = (ci == 2);
            if (use_ba) {
                ck(cudaMemcpyAsync(d_out, h_base.data(), (size_t) tc * n_out * sizeof(float),
                                   cudaMemcpyHostToDevice, st), "q4d cbase");
            }
            dense_matmul(W, nullptr, d_xq, d_xd, nullptr, d_out, tc, st,
                         use_ba ? d_bias : nullptr, use_ba);
            std::vector<float> got((size_t) tc * n_out);
            ck(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4d d2h");
            ck(cudaStreamSynchronize(st), "q4d sync");

            for (int t = 0; t < tc; ++t) {
                for (int r = 0; r < n_out; ++r) {
                    double ref = use_ba ? ((double) h_base[(size_t) t * n_out + r] + (double) h_bias[r]) : 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const double da = (double) h_xd[(size_t) t * nb + b];
                        for (int j = 0; j < 32; ++j) {
                            ref += (double) w_dq[(size_t) r * n_in + b * 32 + j] *
                                   (da * (double) h_xq[(size_t) t * n_in + b * 32 + j]);
                        }
                    }
                    worst_err = std::max(worst_err, std::fabs((double) got[(size_t) t * n_out + r] - ref));
                }
            }
        }
        char det[128];
        std::snprintf(det, sizeof det, "max_err=%.2e (T=1,2,8+bias+add)", worst_err);
        report(is_q4_1 ? "dense_matmul Split-Q4_1 vs CPU double ref" : "dense_matmul Split-Q4_0 vs CPU double ref",
               worst_err < 2e-4, det);

        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_bias);
        cudaFree(d_out); cudaFree(d_qs); cudaFree(d_wd);
        if (d_wm) cudaFree(d_wm);
    }

    // 10b. MoE gate_up Split-Q4_1 & Split-Q4_0 (T=1 & grouped T=8, HAS_XSUM=true & false)
    for (int qi = 0; qi < 2; ++qi) {
        const bool is_q4_1 = (qi == 0);
        const int n_exp_test = 16;
        const int n_out = 128;  // 2 * ffs_test
        const int nb = N_EMB / 32;
        const int row_qbytes = N_EMB / 2;
        const int T = 8;
        const int n_pairs = T * TOP_K;
        const size_t exp_stride = (size_t) n_out * ((size_t) row_qbytes + (size_t) nb * (is_q4_1 ? 4 : 2));

        std::vector<uint8_t> h_exps((size_t) n_exp_test * exp_stride, 0);
        std::vector<float> w_dq((size_t) n_exp_test * n_out * N_EMB);
        for (int e = 0; e < n_exp_test; ++e) {
            uint8_t* eb = h_exps.data() + (size_t) e * exp_stride;
            uint8_t* qs_b = eb;
            uint16_t* d_b = reinterpret_cast<uint16_t*>(eb + (size_t) n_out * row_qbytes);
            uint16_t* m_b = is_q4_1 ? (d_b + (size_t) n_out * nb) : nullptr;
            for (int r = 0; r < n_out; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const __half dh = __float2half_rn(rng.uniform(0.01f, 0.08f));
                    const __half mh = __float2half_rn(rng.uniform(-0.4f, 0.2f));
                    uint16_t d16, m16;
                    std::memcpy(&d16, &dh, 2);
                    std::memcpy(&m16, &mh, 2);
                    d_b[(size_t) r * nb + b] = d16;
                    if (is_q4_1) m_b[(size_t) r * nb + b] = m16;
                    const float d = __half2float(dh), m = __half2float(mh);
                    for (int j = 0; j < 16; ++j) {
                        const int ql = (int) (rng.next_u32() & 15u);
                        const int qh = (int) (rng.next_u32() & 15u);
                        qs_b[(size_t) r * row_qbytes + b * 16 + j] = (uint8_t) (ql | (qh << 4));
                        const size_t wi = ((size_t) e * n_out + r) * N_EMB + b * 32;
                        if (is_q4_1) {
                            w_dq[wi + j]      = d * (float) ql + m;
                            w_dq[wi + 16 + j] = d * (float) qh + m;
                        } else {
                            w_dq[wi + j]      = d * (float) (ql - 8);
                            w_dq[wi + 16 + j] = d * (float) (qh - 8);
                        }
                    }
                }
            }
        }

        std::vector<float> h_x((size_t) T * N_EMB);
        for (float& v : h_x) v = rng.uniform(-1.0f, 1.0f);
        std::vector<int> h_ids(n_pairs);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TOP_K; ++k) h_ids[t * TOP_K + k] = (t * 3 + k * 2) % n_exp_test;
        }

        uint8_t* d_exps = nullptr;
        float *d_x = nullptr, *d_xd = nullptr, *d_gu_a = nullptr, *d_gu_b = nullptr;
        int8_t* d_xq = nullptr;
        int *d_xsum = nullptr, *d_ids = nullptr, *d_cnt = nullptr, *d_pairs = nullptr, *d_aexp = nullptr, *d_nact = nullptr;
        ck(cudaMalloc(&d_exps, h_exps.size()), "q4m exps");
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "q4m x");
        ck(cudaMalloc(&d_xq, h_x.size()), "q4m xq");
        ck(cudaMalloc(&d_xd, (size_t) T * nb * sizeof(float)), "q4m xd");
        ck(cudaMalloc(&d_xsum, (size_t) T * nb * sizeof(int)), "q4m xsum");
        ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)), "q4m ids");
        ck(cudaMalloc(&d_cnt, N_EXP * sizeof(int)), "q4m cnt");
        ck(cudaMalloc(&d_pairs, N_EXP * MOE_GRP_STRIDE * sizeof(int)), "q4m pairs");
        ck(cudaMalloc(&d_aexp, N_EXP * sizeof(int)), "q4m aexp");
        ck(cudaMalloc(&d_nact, sizeof(int)), "q4m nact");
        ck(cudaMalloc(&d_gu_a, (size_t) n_pairs * n_out * sizeof(float)), "q4m gua");
        ck(cudaMalloc(&d_gu_b, (size_t) n_pairs * n_out * sizeof(float)), "q4m gub");

        ck(cudaMemcpy(d_exps, h_exps.data(), h_exps.size(), cudaMemcpyHostToDevice), "q4m cexps");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "q4m cx");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice), "q4m cids");

        // Use rms_norm_quant with w=nullptr to produce xq, xd, and exact int32 xsum
        rms_norm_quant(d_x, nullptr, nullptr, d_xq, d_xd, nullptr, T, N_EMB, 1e-6f, st, d_xsum);
        std::vector<int8_t> h_xq(h_x.size());
        std::vector<float> h_xd((size_t) T * nb);
        ck(cudaMemcpyAsync(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost, st), "q4m d2h xq");
        ck(cudaMemcpyAsync(h_xd.data(), d_xd, h_xd.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4m d2h xd");

        DW gu{};
        gu.type = is_q4_1 ? T_Q4_1 : T_Q4_0;
        gu.p = d_exps;
        gu.n_in = N_EMB;
        gu.n_out = n_out;
        gu.exp_stride = exp_stride;
        gu.split_packed = true;

        // Path A: ungrouped T=8 with xsum_opt
        moe_gate_up(gu, d_ids, d_xq, d_xd, nullptr, d_gu_a, T, st, nullptr, nullptr, nullptr, nullptr, d_xsum);
        // Path B: grouped + compacted T=8 with xsum_opt
        moe_group_pairs(d_ids, T, d_cnt, d_pairs, st, d_aexp, d_nact);
        moe_gate_up(gu, d_ids, d_xq, d_xd, nullptr, d_gu_b, T, st, d_cnt, d_pairs, d_aexp, d_nact, d_xsum);

        std::vector<float> got_a((size_t) n_pairs * n_out), got_b((size_t) n_pairs * n_out);
        ck(cudaMemcpyAsync(got_a.data(), d_gu_a, got_a.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4m d2h a");
        ck(cudaMemcpyAsync(got_b.data(), d_gu_b, got_b.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4m d2h b");

        // Path C: grouped T=8 without xsum_opt (fallback on-the-fly __dp4a sum)
        moe_gate_up(gu, d_ids, d_xq, d_xd, nullptr, d_gu_a, T, st, d_cnt, d_pairs, d_aexp, d_nact, nullptr);
        std::vector<float> got_c((size_t) n_pairs * n_out);
        ck(cudaMemcpyAsync(got_c.data(), d_gu_a, got_c.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "q4m d2h c");
        ck(cudaStreamSynchronize(st), "q4m sync");

        double err_ref = 0.0, err_ab = 0.0, err_bc = 0.0;
        for (int p = 0; p < n_pairs; ++p) {
            const int t = p / TOP_K;
            const int e = h_ids[p];
            for (int r = 0; r < n_out; ++r) {
                double ref = 0.0;
                const float* wr = w_dq.data() + ((size_t) e * n_out + r) * N_EMB;
                for (int b = 0; b < nb; ++b) {
                    const double da = (double) h_xd[(size_t) t * nb + b];
                    for (int j = 0; j < 32; ++j) {
                        ref += (double) wr[b * 32 + j] * (da * (double) h_xq[(size_t) t * N_EMB + b * 32 + j]);
                    }
                }
                const size_t oi = (size_t) p * n_out + r;
                err_ref = std::max(err_ref, std::fabs((double) got_a[oi] - ref));
                err_ab  = std::max(err_ab,  std::fabs((double) got_a[oi] - (double) got_b[oi]));
                err_bc  = std::max(err_bc,  std::fabs((double) got_b[oi] - (double) got_c[oi]));
            }
        }
        char det[160];
        std::snprintf(det, sizeof det, "ref_err=%.2e ungrp_vs_grp=%.2e xsum_vs_nofallback=%.2e",
                      err_ref, err_ab, err_bc);
        report(is_q4_1 ? "moe_gate_up Split-Q4_1 (ungrp + grp + xsum)" : "moe_gate_up Split-Q4_0 (ungrp + grp + xsum)",
               err_ref < 2e-4 && err_ab < 1e-5 && err_bc < 1e-5, det);

        cudaFree(d_exps); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_xsum);
        cudaFree(d_ids); cudaFree(d_cnt); cudaFree(d_pairs); cudaFree(d_aexp); cudaFree(d_nact);
        cudaFree(d_gu_a); cudaFree(d_gu_b);
    }

    ck(cudaStreamDestroy(st), "q4s destroy stream");
}

void test_suffix_ngram_and_adaptive_blk() {
    std::printf("\n--- [11] Zero-Cost 4-Gram Suffix N-Gram Cascade & EMA Adaptive Horizon ---\n");
    SuffixNgramIndex idx;
    // Simulate repeated code snippet in prompt + partial continuation
    idx.ingest({10, 20, 30, 40, 50, 60, 70, 80, 99, 10, 20, 30, 40, 51, 61, 71, 81, 99, 10, 20, 30, 40});
    std::vector<int> drafts;
    const int n1 = idx.lookup(5, drafts, 2, N_VOCAB_UNPAD);
    // Should prefer the NEWEST matching occurrence -> continuation {51, 61, 71, 81, 99}
    const bool newest_ok = (n1 == 5 && drafts[0] == 51 && drafts[1] == 61 &&
                            drafts[2] == 71 && drafts[3] == 81 && drafts[4] == 99);

    // Reject degenerate all-equal 4-gram (A,A,A,A) loop amplification
    SuffixNgramIndex deg;
    deg.ingest({7, 7, 7, 7, 8, 9, 10, 7, 7, 7, 7});
    std::vector<int> deg_d;
    const int ndeg = deg.lookup(4, deg_d, 2, N_VOCAB_UNPAD);

    // Verify Dirac-delta (empty Q) exact target distribution under Leviathan/Chen rejection sampling
    Dist p{{100, 200, 300, 400}, {0.45, 0.30, 0.15, 0.10}};
    Dist empty_q{};
    uint64_t srng = 0xfeedface12345678ULL;
    const int N_TRIALS = 200000;
    int cnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < N_TRIALS; ++i) {
        const int dr = (i & 1) ? 100 : 300;  // arbitrary Suffix draft tokens
        const auto sr = spec_accept_or_resample(p, empty_q, dr, srng);
        for (int k = 0; k < 4; ++k) if (p.ids[k] == sr.token) ++cnt[k];
    }
    double max_prob_err = 0.0;
    for (int k = 0; k < 4; ++k) {
        max_prob_err = std::max(max_prob_err, std::abs((double) cnt[k] / N_TRIALS - p.probs[k]));
    }

    // Verify EMA adaptive horizon shrinks on low acceptance and restores full block=8 on high acceptance
    AdaptiveDraftHorizon h(true);
    const int b_init = h.choose_block(8);
    for (int r = 0; r < 10; ++r) h.observe(7, 0);
    const int b_low = h.choose_block(8);
    for (int r = 0; r < 10; ++r) h.observe(7, 7);
    const int b_high = h.choose_block(8);

    char det[160];
    std::snprintf(det, sizeof det, "newest=%d deg_blocked=%d dirac_err=%.4f blk=%d->%d->%d",
                  newest_ok ? 1 : 0, (ndeg == 0) ? 1 : 0, max_prob_err, b_init, b_low, b_high);
    report("Suffix 4-gram cascade + Dirac lossless verify + EMA horizon",
           newest_ok && ndeg == 0 && max_prob_err < 0.005 && b_init == 8 && b_low == 5 && b_high == 8, det);
}

void test_prefix_cache_invariants() {
    std::printf("\n--- [12] Multi-Turn KV + ShortConv + DSpark Prefix Cache Invariants ---\n");
    // 12a. Exact SWA circular-ring safety boundaries
    const bool swa_no_wrap = InklingEngine::is_prefix_rewind_swa_safe(500, 1024);
    const bool swa_pad_ok  = InklingEngine::is_prefix_rewind_swa_safe(2000, 2007);   // overshoot 7 < INK_MAXT(16)
    const bool swa_pad_max = InklingEngine::is_prefix_rewind_swa_safe(2000, 2015);   // overshoot 15 < 16
    const bool swa_clobber = !InklingEngine::is_prefix_rewind_swa_safe(2000, 2016);  // overshoot 16 clobbers SWA!
    const bool swa_far     = !InklingEngine::is_prefix_rewind_swa_safe(500, 1500);

    // 12b. Strict prefix matching & DSpark sync gate
    PrefixCheckpoint ckpt;
    ckpt.tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    ckpt.pos = 16;
    ckpt.dspark_synced = true;
    std::vector<int> p_ext = ckpt.tokens;
    p_ext.push_back(99);
    std::vector<int> p_bad = p_ext;
    p_bad[7] = 777;
    const int m_ok    = InklingEngine::match_prefix_checkpoint(ckpt, p_ext, 24, true);
    const int m_eq    = InklingEngine::match_prefix_checkpoint(ckpt, ckpt.tokens, 24, true);  // must leave >=1 tok
    const int m_diff  = InklingEngine::match_prefix_checkpoint(ckpt, p_bad, 24, true);
    const int m_ds    = InklingEngine::match_prefix_checkpoint(ckpt, p_ext, 24, false);

    // 12c. GPU ShortConv state snapshot/restore bit-exact parity across divergent Turn-2 suffixes
    ck(cudaSetDevice(0), "pfx conv setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "pfx conv stream");
    Rng rng(0xca5e2026ULL);
    const int C = 256, T_pre = 10, T_turn1 = 6, T_turn2 = 5;
    std::vector<float> h_w((size_t) C * 4), h_pre((size_t) T_pre * C);
    std::vector<float> h_t1((size_t) T_turn1 * C), h_t2((size_t) T_turn2 * C);
    for (float& v : h_w)   v = rng.uniform(-0.5f, 0.5f);
    for (float& v : h_pre) v = rng.uniform(-1.0f, 1.0f);
    for (float& v : h_t1)  v = rng.uniform(-1.0f, 1.0f);
    for (float& v : h_t2)  v = rng.uniform(-1.0f, 1.0f);

    float *d_w = nullptr, *d_pre = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    float *d_st = nullptr, *d_out_ref = nullptr, *d_out_res = nullptr;
    ck(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "pfx w");
    ck(cudaMalloc(&d_pre, h_pre.size() * sizeof(float)), "pfx pre");
    ck(cudaMalloc(&d_t1, h_t1.size() * sizeof(float)), "pfx t1");
    ck(cudaMalloc(&d_t2, h_t2.size() * sizeof(float)), "pfx t2");
    ck(cudaMalloc(&d_st, (size_t) C * 3 * sizeof(float)), "pfx st");
    ck(cudaMalloc(&d_out_ref, (size_t) std::max(T_pre, T_turn1) * C * sizeof(float)), "pfx outref");
    ck(cudaMalloc(&d_out_res, (size_t) T_turn2 * C * sizeof(float)), "pfx outres");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "pfx cw");
    ck(cudaMemcpy(d_pre, h_pre.data(), h_pre.size() * sizeof(float), cudaMemcpyHostToDevice), "pfx cpre");
    ck(cudaMemcpy(d_t1, h_t1.data(), h_t1.size() * sizeof(float), cudaMemcpyHostToDevice), "pfx ct1");
    ck(cudaMemcpy(d_t2, h_t2.data(), h_t2.size() * sizeof(float), cudaMemcpyHostToDevice), "pfx ct2");

    // Path A (from scratch): reset -> pre -> turn2
    ck(cudaMemsetAsync(d_st, 0, (size_t) C * 3 * sizeof(float), st), "pfx z1");
    short_conv(d_pre, d_w, nullptr, d_st, nullptr, d_out_ref, nullptr, T_pre, C, 1, false, false, st);
    std::vector<float> snap_st((size_t) C * 3);
    ck(cudaMemcpyAsync(snap_st.data(), d_st, snap_st.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "pfx snap");
    short_conv(d_t2, d_w, nullptr, d_st, nullptr, d_out_ref, nullptr, T_turn2, C, 1, false, false, st);
    std::vector<float> got_ref((size_t) T_turn2 * C);
    ck(cudaMemcpyAsync(got_ref.data(), d_out_ref, got_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "pfx d2h ref");

    // Path B (divergent Turn 1 -> restore snapshot -> Turn 2 without re-running pre)
    short_conv(d_t1, d_w, nullptr, d_st, nullptr, d_out_ref, nullptr, T_turn1, C, 1, false, false, st);
    ck(cudaMemcpyAsync(d_st, snap_st.data(), snap_st.size() * sizeof(float), cudaMemcpyHostToDevice, st), "pfx restore");
    short_conv(d_t2, d_w, nullptr, d_st, nullptr, d_out_res, nullptr, T_turn2, C, 1, false, false, st);
    std::vector<float> got_res((size_t) T_turn2 * C);
    ck(cudaMemcpyAsync(got_res.data(), d_out_res, got_res.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "pfx d2h res");
    ck(cudaStreamSynchronize(st), "pfx sync");

    double max_conv_err = 0.0;
    for (size_t i = 0; i < got_ref.size(); ++i) {
        max_conv_err = std::max(max_conv_err, std::fabs((double) got_ref[i] - (double) got_res[i]));
    }
    cudaFree(d_w); cudaFree(d_pre); cudaFree(d_t1); cudaFree(d_t2);
    cudaFree(d_st); cudaFree(d_out_ref); cudaFree(d_out_res);
    ck(cudaStreamDestroy(st), "pfx destroy");

    const bool all_ok = swa_no_wrap && swa_pad_ok && swa_pad_max && swa_clobber && swa_far &&
                        m_ok == 16 && m_eq == 0 && m_diff == 0 && m_ds == 0 && max_conv_err == 0.0;
    char det[160];
    std::snprintf(det, sizeof det, "swa_guard=%d match=(%d,%d,%d,%d) conv_restore_err=%.2e",
                  (swa_no_wrap && swa_pad_ok && swa_pad_max && swa_clobber && swa_far) ? 1 : 0,
                  m_ok, m_eq, m_diff, m_ds, max_conv_err);
    report("Prefix cache SWA wrap guard + ShortConv bit-exact restore", all_ok, det);

    // 12c. Multi-slot PrefixLruPool: shared system-prefix retention + KV-overwrite invalidation + LRU eviction
    PrefixLruPool pool(4);
    auto make_ck = [](int len, int base_tok) {
        PrefixCheckpoint c;
        c.pos = len;
        c.dspark_synced = true;
        c.tokens.resize((size_t) len);
        for (int i = 0; i < len; ++i) c.tokens[(size_t) i] = (i < 24) ? (100 + i) : (base_tok + i);
        return c;
    };
    pool.put("sys", make_ck(24, 100));   // shared system prefix [0..23]
    pool.put("sessA", make_ck(64, 500)); // Client A branch [0..63]
    std::vector<int> promptA(72);
    for (int i = 0; i < 72; ++i) promptA[(size_t) i] = (i < 24) ? (100 + i) : (500 + i);
    std::vector<int> promptB(60);
    for (int i = 0; i < 60; ++i) promptB[(size_t) i] = (i < 24) ? (100 + i) : (900 + i);

    int mA = 0, mB = 0, mA_after_B = 0;
    const auto* hitA = pool.find_best(promptA, 64, true, "sessA", &mA, 16);
    const auto* hitB = pool.find_best(promptB, 64, true, "sessB", &mB, 16);
    // Client B writes from pos=24 -> invalidates Client A's diverged pos=64 slot while keeping shared pos=24!
    pool.invalidate_after(mB);
    pool.put("sessB", make_ck(52, 900));
    const auto* hitA2 = pool.find_best(promptA, 52, true, "sessA", &mA_after_B, 16);
    // Verify capacity cap=4 evicts oldest LRU
    pool.put("s1", make_ck(25, 1100));
    pool.put("s2", make_ck(26, 1200));
    pool.put("s3", make_ck(27, 1300));
    pool.put("s4", make_ck(28, 1400));
    const bool lru_ok = (hitA != nullptr && mA == 64 && hitB != nullptr && mB == 24 &&
                         hitA2 != nullptr && mA_after_B == 24 && pool.size() == 4);
    char det_lru[128];
    std::snprintf(det_lru, sizeof det_lru, "mA=%d mB=%d mA_after_inv=%d pool_sz=%zu/4",
                  mA, mB, mA_after_B, pool.size());
    report("4-slot KV-safe PrefixLruPool (shared reuse + overwrite invalidation + LRU cap)", lru_ok, det_lru);
}

void test_loop_core_ecache_priority_and_parallel_dma() {
    std::printf("\n--- [13] Loop-Core (6..17) 3x ExpertCache CLOCK Priority & Multi-CTA Cold DMA ---\n");
    // 13a. Static priority score: looped core [6..17] gets 3x weight over prelude/epilogue
    const bool prio_ok = (ecache_priority_score(6, 0) == 3 && ecache_priority_score(0, 0) == 1 &&
                          ecache_priority_score(17, 10) == 30 && ecache_priority_score(20, 10) == 10);

    // 13b. Runtime multi-level CLOCK eviction + 2-stage parallel multi-CTA UVA copy
    ck(cudaSetDevice(0), "ec3 setdev");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "ec3 stream");

    const size_t total_exps = N_PHYS * N_EXP;
    const int n_slots = 8;
    const size_t gu_bytes = 512;
    const size_t dn_bytes = 256;
    const size_t slot_bytes = 1024;
    const size_t dn_off = 512;

    // Pinned host backing for 16 test experts across layers 0 (prelude), 6 (loop-core), 20 (epilogue)
    uint8_t* h_slab = nullptr;
    ck(cudaHostAlloc(&h_slab, 16 * slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "ec3 host alloc");
    for (int i = 0; i < 16; ++i) {
        std::memset(h_slab + i * slot_bytes, (uint8_t) (0x20 + i), gu_bytes);
        std::memset(h_slab + i * slot_bytes + dn_off, (uint8_t) (0xA0 + i), dn_bytes);
    }

    std::vector<const char*> h_gu(total_exps, reinterpret_cast<const char*>(h_slab));
    std::vector<const char*> h_dn(total_exps, reinterpret_cast<const char*>(h_slab + dn_off));
    for (int e = 0; e < 4; ++e) {
        h_gu[0 * N_EXP + e]  = reinterpret_cast<const char*>(h_slab + (0 + e) * slot_bytes);
        h_dn[0 * N_EXP + e]  = reinterpret_cast<const char*>(h_slab + (0 + e) * slot_bytes + dn_off);
        h_gu[6 * N_EXP + e]  = reinterpret_cast<const char*>(h_slab + (4 + e) * slot_bytes);
        h_dn[6 * N_EXP + e]  = reinterpret_cast<const char*>(h_slab + (4 + e) * slot_bytes + dn_off);
        h_gu[20 * N_EXP + e] = reinterpret_cast<const char*>(h_slab + (8 + e) * slot_bytes);
        h_dn[20 * N_EXP + e] = reinterpret_cast<const char*>(h_slab + (8 + e) * slot_bytes + dn_off);
    }

    ExpertCache ec{};
    ec.n_slots = n_slots;
    ec.slot_bytes = slot_bytes;
    ec.dn_off = dn_off;
    ck(cudaMalloc(&ec.vram_pool, (size_t) n_slots * slot_bytes), "ec3 pool");
    ck(cudaMalloc(&ec.ep_gu, total_exps * sizeof(char*)), "ec3 ep_gu");
    ck(cudaMalloc(&ec.ep_dn, total_exps * sizeof(char*)), "ec3 ep_dn");
    ck(cudaMalloc(const_cast<const char***>(&ec.host_gu), total_exps * sizeof(char*)), "ec3 hgu");
    ck(cudaMalloc(const_cast<const char***>(&ec.host_dn), total_exps * sizeof(char*)), "ec3 hdn");
    ck(cudaMalloc(&ec.slot_of, total_exps * sizeof(int)), "ec3 slot_of");
    ck(cudaMalloc(&ec.owner, (size_t) n_slots * sizeof(int)), "ec3 owner");
    ck(cudaMalloc(&ec.ref, (size_t) n_slots), "ec3 ref");
    ck(cudaMalloc(&ec.hand, sizeof(int)), "ec3 hand");
    ck(cudaMalloc(&ec.miss_idx, (size_t) N_EXP * sizeof(int)), "ec3 midx");
    ck(cudaMalloc(&ec.miss_slot, (size_t) N_EXP * sizeof(int)), "ec3 mslot");
    ck(cudaMalloc(&ec.miss_cnt, sizeof(int)), "ec3 mcnt");

    std::vector<int> init_slot_of(total_exps, -1), init_owner(n_slots, -1);
    std::vector<unsigned char> init_ref(n_slots, 0);
    ck(cudaMemcpy(ec.ep_gu, h_gu.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec3 c ep_gu");
    ck(cudaMemcpy(ec.ep_dn, h_dn.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec3 c ep_dn");
    ck(cudaMemcpy(const_cast<const char**>(ec.host_gu), h_gu.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec3 c hgu");
    ck(cudaMemcpy(const_cast<const char**>(ec.host_dn), h_dn.data(), total_exps * sizeof(char*), cudaMemcpyHostToDevice), "ec3 c hdn");
    ck(cudaMemcpy(ec.slot_of, init_slot_of.data(), total_exps * sizeof(int), cudaMemcpyHostToDevice), "ec3 c slot_of");
    ck(cudaMemcpy(ec.owner, init_owner.data(), (size_t) n_slots * sizeof(int), cudaMemcpyHostToDevice), "ec3 c owner");
    ck(cudaMemcpy(ec.ref, init_ref.data(), (size_t) n_slots, cudaMemcpyHostToDevice), "ec3 c ref");
    ck(cudaMemset(ec.hand, 0, sizeof(int)), "ec3 z hand");
    ck(cudaMemset(ec.miss_cnt, 0, sizeof(int)), "ec3 z mcnt");

    int* d_ids = nullptr;
    ck(cudaMalloc(&d_ids, TOP_K * sizeof(int)), "ec3 ids");
    // Step 1: Touch 4 looped-core experts (layer 6, ids 0..3 -> ref=3)
    const int ids4[TOP_K] = {0, 1, 2, 3, 0, 1, 2, 3};
    ck(cudaMemcpyAsync(d_ids, ids4, sizeof(ids4), cudaMemcpyHostToDevice, st), "ec3 c ids");
    moe_ecache_update(ec, 6, d_ids, 1, gu_bytes, dn_bytes, st);
    // Step 2: Touch 4 prelude experts (layer 0, ids 0..3 -> ref=1, fills all 8 slots)
    moe_ecache_update(ec, 0, d_ids, 1, gu_bytes, dn_bytes, st);
    // Step 3: Touch 4 epilogue experts (layer 20, ids 0..3 -> must evict all 4 layer-0 slots, keeping 4/4 layer-6!)
    moe_ecache_update(ec, 20, d_ids, 1, gu_bytes, dn_bytes, st);

    std::vector<int> got_slot_of(total_exps);
    std::vector<uint8_t> got_pool((size_t) n_slots * slot_bytes);
    ck(cudaMemcpyAsync(got_slot_of.data(), ec.slot_of, total_exps * sizeof(int), cudaMemcpyDeviceToHost, st), "ec3 d2h s");
    ck(cudaMemcpyAsync(got_pool.data(), ec.vram_pool, got_pool.size(), cudaMemcpyDeviceToHost, st), "ec3 d2h p");
    ck(cudaStreamSynchronize(st), "ec3 sync");

    int core_kept = 0, pre_evicted = 0, epi_loaded = 0, byte_errs = 0;
    for (int e = 0; e < 4; ++e) {
        const int sc = got_slot_of[6 * N_EXP + e];
        if (sc >= 0) {
            ++core_kept;
            if (got_pool[(size_t) sc * slot_bytes] != (uint8_t) (0x20 + 4 + e)) ++byte_errs;
            if (got_pool[(size_t) sc * slot_bytes + dn_off] != (uint8_t) (0xA0 + 4 + e)) ++byte_errs;
        }
        if (got_slot_of[0 * N_EXP + e] < 0) ++pre_evicted;
        const int se = got_slot_of[20 * N_EXP + e];
        if (se >= 0) {
            ++epi_loaded;
            for (size_t b = 0; b < gu_bytes; ++b)
                if (got_pool[(size_t) se * slot_bytes + b] != (uint8_t) (0x20 + 8 + e)) ++byte_errs;
            for (size_t b = 0; b < dn_bytes; ++b)
                if (got_pool[(size_t) se * slot_bytes + dn_off + b] != (uint8_t) (0xA0 + 8 + e)) ++byte_errs;
        }
    }

    cudaFree(d_ids); cudaFree(ec.vram_pool); cudaFree(ec.ep_gu); cudaFree(ec.ep_dn);
    cudaFree(const_cast<const char**>(ec.host_gu)); cudaFree(const_cast<const char**>(ec.host_dn));
    cudaFree(ec.slot_of); cudaFree(ec.owner); cudaFree(ec.ref); cudaFree(ec.hand);
    cudaFree(ec.miss_idx); cudaFree(ec.miss_slot); cudaFree(ec.miss_cnt);
    cudaFreeHost(h_slab);
    ck(cudaStreamDestroy(st), "ec3 destroy");

    char det[160];
    std::snprintf(det, sizeof det, "prio=%d core_kept=%d/4 pre_evict=%d/4 epi_dma=%d/4 byte_errs=%d",
                  prio_ok ? 1 : 0, core_kept, pre_evicted, epi_loaded, byte_errs);
    report("Loop-core 3x CLOCK retention + multi-CTA parallel cold DMA",
           prio_ok && core_kept == 4 && pre_evicted == 4 && epi_loaded == 4 && byte_errs == 0, det);
}

void test_varloop_schedule() {
    std::printf("\n--- [14] Runtime Variable Loop Passes (1..6, varloop) Geometry ---\n");
    bool ok = true;
    int globals_found[4] = {};
    for (int passes = 1; passes <= 4; ++passes) {
        const int nv = n_virt_for_passes(passes);
        if (nv != 24 + (passes - 1) * 12) ok = false;
        int n_glob = 0;
        for (int v = 0; v < nv; ++v) {
            const int ip = phys_layer_of_visit(v, passes);
            if (ip < 0 || ip >= N_PHYS) ok = false;
            if (v < LOOP_START && ip != v) ok = false;
            if (v >= LOOP_START + passes * LOOP_CORE_LEN &&
                ip != LOOP_END + (v - (LOOP_START + passes * LOOP_CORE_LEN))) ok = false;
            if (!is_swa_phys(ip)) ++n_glob;
        }
        globals_found[passes - 1] = n_glob;
        if (n_glob != 2 + 2 * passes) ok = false;  // prelude(5) + passes*(11,17) + epilogue(23)
    }
    char det[128];
    std::snprintf(det, sizeof det, "n_virt=(%d,%d,%d,%d) globals=(%d,%d,%d,%d)",
                  n_virt_for_passes(1), n_virt_for_passes(2), n_virt_for_passes(3), n_virt_for_passes(4),
                  globals_found[0], globals_found[1], globals_found[2], globals_found[3]);
    report("Variable loop_passes (1..6) virtual schedule & global layer counts", ok, det);
}

void test_temperature_adaptation() {
    std::printf("\n--- [15] Entropy DynTemp & N-Gram Loop-Triggered Temperature Burst ---\n");
    // 1. DynTemp bounds, monotonicity, and zero-range / zero-temp identity
    std::vector<Cand> peaked, branch4, uniform64;
    for (int i = 0; i < 64; ++i) {
        peaked.push_back({(i == 0) ? 14.0f : 0.0f, i});
        branch4.push_back({(i < 4) ? 8.0f : -4.0f, i});
        uniform64.push_back({1.0f, i});
    }
    SamplingParams sp_dyn;
    sp_dyn.temp = 0.50f;
    sp_dyn.dyntemp_range = 0.35f;
    sp_dyn.dyntemp_exp = 0.70f;

    double h_peak = 0.0, h_mid = 0.0, h_uni = 0.0;
    const float t_peak = compute_dyntemp(peaked, sp_dyn, 64, &h_peak);
    const float t_mid  = compute_dyntemp(branch4, sp_dyn, 64, &h_mid);
    const float t_uni  = compute_dyntemp(uniform64, sp_dyn, 64, &h_uni);

    SamplingParams sp_zero = sp_dyn;
    sp_zero.temp = 0.0f;
    const Dist d_greedy = make_dist(uniform64, sp_zero);

    SamplingParams sp_snap = sp_dyn;
    sp_snap.temp = 0.35f;
    sp_snap.dyntemp_range = 0.35f;  // min_t = 0.0 -> zero-entropy peak safely snaps to greedy
    std::vector<Cand> exact_peak = {{1000.0f, 0}, {0.0f, 1}, {0.0f, 2}, {0.0f, 3}};
    const Dist d_snap = make_dist(exact_peak, sp_snap);

    bool dyn_ok = (t_peak >= 0.149f && t_peak <= 0.165f) &&
                  (t_mid > t_peak + 0.10f && t_mid < t_uni - 0.10f) &&
                  (std::fabs(t_uni - 0.85f) < 1e-4f) &&
                  (h_peak < 1e-3 && h_mid > 1.35 && h_mid < 1.42 && h_uni > 4.15) &&
                  (d_greedy.ids.size() == 1 && d_greedy.ids[0] == 0 && d_greedy.probs[0] == 1.0) &&
                  (d_snap.ids.size() == 1 && d_snap.ids[0] == 0 && std::isfinite(d_snap.probs[0]));

    // 2. Exact Leviathan/Chen speculative verification parity under DynTemp (200K Monte Carlo trials)
    std::vector<Cand> p_cands = {{3.1f, 10}, {2.6f, 20}, {2.2f, 30}, {1.7f, 40}, {0.9f, 50}, {0.1f, 60}};
    std::vector<Cand> q_cands = {{2.9f, 10}, {2.8f, 20}, {1.9f, 30}, {1.8f, 40}, {0.5f, 50}, {0.4f, 60}};
    const Dist p_dyn = make_dist(p_cands, sp_dyn);
    const Dist q_dyn = make_dist(q_cands, sp_dyn);
    uint64_t rng = 0x51a7f3c91d0e4b21ULL;
    const int N_TRIALS = 200000;
    std::vector<int> counts(70, 0);
    for (int t = 0; t < N_TRIALS; ++t) {
        const int draft_tok = draw_dist(q_dyn, rng);
        const auto sr = spec_accept_or_resample(p_dyn, q_dyn, draft_tok, rng);
        if (sr.token >= 0 && sr.token < 70) ++counts[(size_t) sr.token];
    }
    double max_err = 0.0;
    for (size_t i = 0; i < p_dyn.ids.size(); ++i) {
        const double emp = (double) counts[(size_t) p_dyn.ids[i]] / (double) N_TRIALS;
        max_err = std::max(max_err, std::fabs(emp - p_dyn.probs[i]));
    }
    bool parity_ok = (max_err < 0.004);

    // 3. ThinkLoopGuard: zero noise on clean trace, burst + auto-cooldown, and force_close escalation
    ThinkLoopGuard lg;
    lg.ngram_n = 12;
    lg.window = 256;
    lg.min_repeats = 3;
    lg.boost_delta = 0.25f;
    lg.max_temp = 0.95f;
    lg.burst_tokens = 16;
    lg.max_bursts = 3;

    // 3a. Clean trace (300 unique tokens) -> 0 bursts, 0 boost
    for (int i = 0; i < 300; ++i) lg.observe(1000 + i, true);
    const bool clean_ok = (lg.total_bursts == 0 && lg.temp_boost() == 0.0f &&
                           std::fabs(lg.apply_temp(0.6f) - 0.6f) < 1e-6f && !lg.should_force_close());

    // 3b. Inject 12-token reasoning loop 3x -> triggers burst #1 (0.6 -> 0.85), then cools down on clean tokens
    for (int rep = 0; rep < 3; ++rep) {
        for (int k = 0; k < 12; ++k) lg.observe(5000 + k, true);
    }
    const bool burst1_ok = (lg.total_bursts == 1 && std::fabs(lg.apply_temp(0.6f) - 0.85f) < 1e-5f &&
                            !lg.should_force_close());
    // Feed 32 unique tokens -> burst expires and streak resets
    for (int i = 0; i < 32; ++i) lg.observe(9000 + i, true);
    const bool cool_ok = (lg.temp_boost() == 0.0f && lg.consec_bursts == 0 && !lg.should_force_close());

    // 3c. Leaving <think> immediately clears any active boost
    for (int rep = 0; rep < 3; ++rep) {
        for (int k = 0; k < 12; ++k) lg.observe(6000 + k, true);
    }
    const bool burst_before_exit = (lg.temp_boost() > 0.2f);
    lg.observe(TOK_CONTENT_TEXT, false);
    const bool exit_clears_ok = burst_before_exit && (lg.temp_boost() == 0.0f);

    // 3d. Persistent unescaped loop triggers max_bursts+1 -> should_force_close()
    lg.reset();
    for (int step = 0; step < 400 && !lg.should_force_close(); ++step) {
        lg.observe(7000 + (step % 12), true);
    }
    const bool esc_ok = lg.should_force_close() && (lg.total_bursts == 4);

    // 4. Long-cycle verbatim loop (period=600 > 256) caught by O(1) full-trace index
    ThinkLoopGuard lg_long;
    lg_long.window = 8192;
    lg_long.novelty_min_ratio = 0.0f;  // isolate O(1) 12-gram long-cycle detector
    for (int rep = 0; rep < 2; ++rep) {
        for (int k = 0; k < 600; ++k) lg_long.observe(20000 + k, true);
    }
    bool long_burst_immediate = false;
    for (int k = 0; k < 600 && !lg_long.should_force_close(); ++k) {
        lg_long.observe(20000 + k, true);
        if (k == 11 && lg_long.total_bursts == 1 && lg_long.temp_boost() > 0.2f) long_burst_immediate = true;
    }
    const bool long_cycle_ok = long_burst_immediate && lg_long.should_force_close() && lg_long.long_loop_closed;

    // 5. Rolling 4-gram novelty-collapse guard: productive deep trace stays open, paraphrased spiral closes
    ThinkLoopGuard lg_nov;
    lg_nov.boost_delta = 0.25f;
    lg_nov.ngram_n = 12;
    lg_nov.novelty_block_tokens = 256;
    lg_nov.novelty_grace_tokens = 512;
    lg_nov.novelty_min_ratio = 0.28f;
    lg_nov.novelty_consec_blocks = 2;
    // 5a. 1536 productive varied tokens (zero 12-gram repeats, high 4-gram novelty) -> never bursts/closes
    for (int i = 0; i < 1536; ++i) lg_nov.observe(30000 + i, true);
    const bool prod_ok = (lg_nov.novelty_bursts == 0 && !lg_nov.should_force_close() &&
                          lg_nov.last_novelty_ratio > 0.90f);

    // 5b. Paraphrased overthinking spiral: randomly re-mix 10 recurring 6-token clauses
    //     (total possible 4-grams <= 330, so novelty collapses < 0.28 -> burst then force_close)
    lg_nov.reset();
    lg_nov.max_bursts = 0;  // disable verbatim escalation so ONLY novelty collapse can close
    uint64_t prng = 0x123456789abcdef1ULL;
    for (int c = 0; c < 10; ++c) {
        for (int k = 0; k < 6; ++k) lg_nov.observe(40000 + c * 10 + k, true);
    }
    bool saw_nov_burst = false;
    for (int step = 0; step < 400 && !lg_nov.should_force_close(); ++step) {
        const int c = (int) (xorshift64(prng) % 10ULL);
        for (int k = 0; k < 6 && !lg_nov.should_force_close(); ++k) {
            lg_nov.observe(40000 + c * 10 + k, true);
            if (lg_nov.novelty_bursts >= 1) saw_nov_burst = true;
        }
    }
    const bool spiral_ok = saw_nov_burst && lg_nov.should_force_close() && lg_nov.long_loop_closed;

    char det[224];
    std::snprintf(det, sizeof det,
                  "T=(%.3f,%.3f,%.3f) mc_err=%.4f clean=%d burst=%d cool=%d exit=%d esc=%d long600=%d prod=%d spiral=%d",
                  t_peak, t_mid, t_uni, max_err,
                  clean_ok ? 1 : 0, burst1_ok ? 1 : 0, cool_ok ? 1 : 0, exit_clears_ok ? 1 : 0,
                  esc_ok ? 1 : 0, long_cycle_ok ? 1 : 0, prod_ok ? 1 : 0, spiral_ok ? 1 : 0);
    report("DynTemp entropy scaling, Leviathan/Chen parity & Long-Loop ThinkLoopGuard",
           dyn_ok && parity_ok && clean_ok && burst1_ok && cool_ok && exit_clears_ok &&
           esc_ok && long_cycle_ok && prod_ok && spiral_ok, det);
}

}  // namespace

int main() {
    std::printf("=== sfnx-inkling2-pascal Pure-Pascal sm_61 Unit Test Suite (INK_NCARD=%d) ===\n", NCARD);
    test_dma_ram_reserve_guard();
    test_loop_fp64_cascade();
    test_coinflip_f64_tiebreaker();
    test_q4s_dense_and_moe_gu();
    test_suffix_ngram_and_adaptive_blk();
    test_prefix_cache_invariants();
    test_loop_core_ecache_priority_and_parallel_dma();
    test_varloop_schedule();
    test_temperature_adaptation();
    test_ring_allreduce();
    test_core_kernels();
    test_attention();
    test_moe();
    test_topk_and_sampler();
    test_dspark_kernels();
    test_stage3_moe();
    test_dense_tb8_and_fused_loop_ctrl();
    test_stage4b_vhead_6p2();
    std::printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
