#include "rk_npu_rk3562.h"
#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

struct rk_npu_tsa_f16_plan {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_rk3562_gemm_plan* qk = nullptr;
    rk_npu_rk3562_gemm_plan* pv = nullptr;
    int heads = 0, time = 0, qk_dim = 0, v_dim = 0;
    int R = 0, Mpad = 0, Kpad = 0, Npad = 0;
    float softmax_scale = 0.f;
    std::vector<uint16_t> qk_b;
    std::vector<float> scores;
    std::vector<uint16_t> probs;
    std::vector<float> expbuf;
};

static int tsa_align_up(int x, int a) { return (x + a - 1) / a * a; }

extern "C" rk_npu_tsa_f16_plan* rk_npu_tsa_f16_plan_create(
    rk_npu_iommu_domain* domain, const rk_npu_tsa_f16_config* config) {
    if (!domain || !domain->ctx || !config || config->heads <= 0 ||
        config->time <= 0 || config->qk_dim <= 0 || config->v_dim <= 0)
        return nullptr;
    if (config->kv_heads > 0 && config->kv_heads != config->heads)
        return nullptr;  /* GQA grouping path is not implemented yet */
    const int R = config->heads * config->time;
    const int Mpad = tsa_align_up(R, 16);
    const int Kpad = tsa_align_up(R, 32);
    const int Npad = tsa_align_up(config->v_dim, 8);
    if (R > 4096 || Npad > 8192 * 4) return nullptr;
    auto* p = new (std::nothrow) rk_npu_tsa_f16_plan{};
    if (!p) return nullptr;
    p->domain = domain;
    p->heads = config->heads;
    p->time = config->time;
    p->qk_dim = config->qk_dim;
    p->v_dim = config->v_dim;
    p->softmax_scale = config->softmax_scale;
    p->R = R;
    p->Kpad = Kpad;
    p->Npad = Npad;
    p->qk = rk_npu_rk3562_gemm_plan_create(domain, R, R, config->qk_dim);
    rk_npu_rk3562_gemm_epilogue ep{};
    p->pv = rk_npu_rk3562_gemm_plan_create_f16_device_exact(
        domain, R, Npad, Kpad, &ep);
    if (p->pv) {
        p->Mpad = R;
    } else {
        p->Mpad = Mpad;
        p->pv = rk_npu_rk3562_gemm_plan_create_f16_device_ep(
            domain, Mpad, Npad, Kpad, &ep);
    }
    if (!p->qk || !p->pv) {
        rk_npu_tsa_f16_plan_free(p);
        return nullptr;
    }
    p->qk_b.assign(size_t(config->qk_dim) * R, 0);
    p->scores.assign(size_t(R) * R, 0.f);
    p->probs.assign(size_t(Mpad) * Kpad, 0);
    p->expbuf.assign(size_t(config->time), 0.f);
    std::vector<uint16_t> zeros(size_t(Kpad) * Npad, 0);
    if (rk_npu_rk3562_gemm_plan_pack_b(p->pv, zeros.data())) {
        rk_npu_tsa_f16_plan_free(p);
        return nullptr;
    }
    return p;
}

/* Transpose a row-major [Kpad][vdim] source into the CNA packed-B layout
 * [cb][kb][c8][kk].  The 16-bit path uses a NEON 8x8 transpose; the generic
 * path gathers one 512-byte (cb,kb) block and stores it with one memcpy. */
template <typename Load>
static void pack_b_rows(uint16_t* dst, int vdim, int R, int Kpad, int Npad,
                        Load load) {
    for (int cb = 0; cb < Npad / 8; ++cb) {
        const int n0 = cb * 8;
        for (int kb = 0; kb < Kpad / 32; ++kb) {
            uint16_t blk[256];
            for (int kk = 0; kk < 32; ++kk) {
                const int k = kb * 32 + kk;
                if (k < R) {
                    for (int c8 = 0; c8 < 8; ++c8) {
                        const int n = n0 + c8;
                        blk[c8 * 32 + kk] = n < vdim ? load(k, n) : 0;
                    }
                } else {
                    for (int c8 = 0; c8 < 8; ++c8) blk[c8 * 32 + kk] = 0;
                }
            }
            std::memcpy(dst + (size_t(cb) * Kpad + size_t(kb) * 32) * 8,
                        blk, sizeof(blk));
        }
    }
}

static void pack_b_u16(uint16_t* dst, const uint16_t* V, int vdim, int vstride,
                       int R, int Kpad, int Npad) {
#if defined(__aarch64__)
    for (int cb = 0; cb < Npad / 8; ++cb) {
        const int n0 = cb * 8;
        const bool full_cols = n0 + 8 <= vdim;
        for (int kb = 0; kb < Kpad / 32; ++kb) {
            uint16_t* d = dst + (size_t(cb) * Kpad + size_t(kb) * 32) * 8;
            for (int kk0 = 0; kk0 < 32; kk0 += 8) {
                const int k = kb * 32 + kk0;
                if (!full_cols || k >= R) {
                    /* Column/row tail: scalar transpose of this 8x8 tile. */
                    for (int c = 0; c < 8; ++c)
                        for (int r = 0; r < 8; ++r)
                            d[c * 32 + kk0 + r] =
                                (k + r < R && n0 + c < vdim)
                                    ? V[size_t(k + r) * vstride + n0 + c] : 0;
                    continue;
                }
                uint16x8_t rr[8], cc[8];
                for (int i = 0; i < 8; ++i)
                    rr[i] = k + i < R
                        ? vld1q_u16(V + size_t(k + i) * vstride + n0)
                        : vdupq_n_u16(0);
                /* 8x8 16-bit transpose: vtrn u16 -> u32 -> u64. */
                uint16x8_t a0 = vtrn1q_u16(rr[0], rr[1]);
                uint16x8_t a1 = vtrn2q_u16(rr[0], rr[1]);
                uint16x8_t b0 = vtrn1q_u16(rr[2], rr[3]);
                uint16x8_t b1 = vtrn2q_u16(rr[2], rr[3]);
                uint16x8_t c0 = vtrn1q_u16(rr[4], rr[5]);
                uint16x8_t c1 = vtrn2q_u16(rr[4], rr[5]);
                uint16x8_t e0 = vtrn1q_u16(rr[6], rr[7]);
                uint16x8_t e1 = vtrn2q_u16(rr[6], rr[7]);
                uint32x4_t f0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0));
                uint32x4_t f1 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0));
                uint32x4_t f2 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1));
                uint32x4_t f3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1));
                uint32x4_t g0 = vtrn1q_u32(vreinterpretq_u32_u16(c0), vreinterpretq_u32_u16(e0));
                uint32x4_t g1 = vtrn2q_u32(vreinterpretq_u32_u16(c0), vreinterpretq_u32_u16(e0));
                uint32x4_t g2 = vtrn1q_u32(vreinterpretq_u32_u16(c1), vreinterpretq_u32_u16(e1));
                uint32x4_t g3 = vtrn2q_u32(vreinterpretq_u32_u16(c1), vreinterpretq_u32_u16(e1));
                cc[0] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f0), vreinterpretq_u64_u32(g0)));
                cc[4] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f0), vreinterpretq_u64_u32(g0)));
                cc[2] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f1), vreinterpretq_u64_u32(g1)));
                cc[6] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f1), vreinterpretq_u64_u32(g1)));
                cc[1] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f2), vreinterpretq_u64_u32(g2)));
                cc[5] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f2), vreinterpretq_u64_u32(g2)));
                cc[3] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f3), vreinterpretq_u64_u32(g3)));
                cc[7] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f3), vreinterpretq_u64_u32(g3)));
                for (int j = 0; j < 8; ++j)
                    vst1q_u16(d + j * 32 + kk0, cc[j]);
            }
        }
    }
#else
    pack_b_rows(dst, vdim, R, Kpad, Npad,
                [V, vstride](int k, int n) { return V[size_t(k) * vstride + n]; });
#endif
}

/* Pack one 32-row k-block from a hot staging buffer into packed B. */
static void pack_b_u16_block(uint16_t* dst, const uint16_t* rows, int vdim,
                             int vstride, int Kpad, int Npad, int kb) {
#if defined(__aarch64__)
    for (int cb = 0; cb < Npad / 8; ++cb) {
        const int n0 = cb * 8;
        uint16_t* d = dst + (size_t(cb) * Kpad + size_t(kb) * 32) * 8;
        if (n0 + 8 <= vdim) {
            for (int kk0 = 0; kk0 < 32; kk0 += 8) {
                uint16x8_t r0 = vld1q_u16(rows + size_t(kk0 + 0) * vstride + n0);
                uint16x8_t r1 = vld1q_u16(rows + size_t(kk0 + 1) * vstride + n0);
                uint16x8_t r2 = vld1q_u16(rows + size_t(kk0 + 2) * vstride + n0);
                uint16x8_t r3 = vld1q_u16(rows + size_t(kk0 + 3) * vstride + n0);
                uint16x8_t r4 = vld1q_u16(rows + size_t(kk0 + 4) * vstride + n0);
                uint16x8_t r5 = vld1q_u16(rows + size_t(kk0 + 5) * vstride + n0);
                uint16x8_t r6 = vld1q_u16(rows + size_t(kk0 + 6) * vstride + n0);
                uint16x8_t r7 = vld1q_u16(rows + size_t(kk0 + 7) * vstride + n0);
                uint16x8_t a0 = vtrn1q_u16(r0, r1), a1 = vtrn2q_u16(r0, r1);
                uint16x8_t b0 = vtrn1q_u16(r2, r3), b1 = vtrn2q_u16(r2, r3);
                uint16x8_t c0 = vtrn1q_u16(r4, r5), c1 = vtrn2q_u16(r4, r5);
                uint16x8_t e0 = vtrn1q_u16(r6, r7), e1 = vtrn2q_u16(r6, r7);
                uint32x4_t f0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0));
                uint32x4_t f1 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0));
                uint32x4_t f2 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1));
                uint32x4_t f3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1));
                uint32x4_t g0 = vtrn1q_u32(vreinterpretq_u32_u16(c0), vreinterpretq_u32_u16(e0));
                uint32x4_t g1 = vtrn2q_u32(vreinterpretq_u32_u16(c0), vreinterpretq_u32_u16(e0));
                uint32x4_t g2 = vtrn1q_u32(vreinterpretq_u32_u16(c1), vreinterpretq_u32_u16(e1));
                uint32x4_t g3 = vtrn2q_u32(vreinterpretq_u32_u16(c1), vreinterpretq_u32_u16(e1));
                vst1q_u16(d + 0 * 32 + kk0, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f0), vreinterpretq_u64_u32(g0))));
                vst1q_u16(d + 1 * 32 + kk0, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f2), vreinterpretq_u64_u32(g2))));
                vst1q_u16(d + 2 * 32 + kk0, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f1), vreinterpretq_u64_u32(g1))));
                vst1q_u16(d + 3 * 32 + kk0, vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(f3), vreinterpretq_u64_u32(g3))));
                vst1q_u16(d + 4 * 32 + kk0, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f0), vreinterpretq_u64_u32(g0))));
                vst1q_u16(d + 5 * 32 + kk0, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f2), vreinterpretq_u64_u32(g2))));
                vst1q_u16(d + 6 * 32 + kk0, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f1), vreinterpretq_u64_u32(g1))));
                vst1q_u16(d + 7 * 32 + kk0, vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(f3), vreinterpretq_u64_u32(g3))));
            }
        } else {
            for (int kk = 0; kk < 32; ++kk)
                for (int c8 = 0; c8 < 8; ++c8)
                    d[c8 * 32 + kk] = n0 + c8 < vdim
                        ? rows[size_t(kk) * vstride + n0 + c8] : 0;
        }
    }
#else
    for (int cb = 0; cb < Npad / 8; ++cb) {
        const int n0 = cb * 8;
        uint16_t* d = dst + (size_t(cb) * Kpad + size_t(kb) * 32) * 8;
        for (int kk = 0; kk < 32; ++kk)
            for (int c8 = 0; c8 < 8; ++c8)
                d[c8 * 32 + kk] = n0 + c8 < vdim
                    ? rows[size_t(kk) * vstride + n0 + c8] : 0;
    }
#endif
}

static int write_packed_b(rk_npu_tsa_f16_plan* p, const uint16_t* V) {
    const rk_npu_mem* b = rk_npu_rk3562_gemm_plan_b_mem(p->pv);
    if (!b || !b->vaddr) return RK_NPU_ERR_PARAM;
    pack_b_u16(static_cast<uint16_t*>(b->vaddr), V, p->v_dim, p->v_dim, p->R,
               p->Kpad, p->Npad);
    return rk_npu_mem_sync(p->domain->ctx, const_cast<rk_npu_mem*>(b),
                           RK_NPU_SYNC_TO_DEVICE);
}

static int run_impl(rk_npu_tsa_f16_plan* p, const uint16_t* Q,
                    const uint16_t* K, const uint16_t* V, uint16_t* out,
                    bool prepacked, bool copy_out) {
    if (!p || !Q || !K || (!out && copy_out)) return RK_NPU_ERR_PARAM;
    const bool prof = std::getenv("RK_NPU_TSA_PROFILE") != nullptr;
    const auto tick = [] {
        return std::chrono::steady_clock::now();
    };
    const auto since = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = tick();
    const int R = p->R, T = p->time, H = p->heads;
    const int qk_dim = p->qk_dim, vdim = p->v_dim;
    std::fill(p->qk_b.begin(), p->qk_b.end(), uint16_t(0));
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < qk_dim; ++d)
            for (int t = 0; t < T; ++t)
                p->qk_b[size_t(d) * R + h * T + t] =
                    K[(size_t(h * T + t)) * qk_dim + d];
    int rc = rk_npu_rk3562_gemm_plan_pack_b(p->qk, p->qk_b.data());
    auto t1 = tick();
    if (!rc) rc = rk_npu_rk3562_gemm_plan_run(p->qk, R, Q, p->scores.data());
    auto t2 = tick();
    if (rc) return rc;
    std::fill(p->probs.begin(), p->probs.end(), uint16_t(0));
    const float scale = p->softmax_scale > 0.f
        ? p->softmax_scale : 1.f / std::sqrt(float(qk_dim));
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < T; ++t) {
            const int row = h * T + t;
            float mx = -1e30f;
            for (int c = 0; c < T; ++c)
                mx = std::max(mx, p->scores[size_t(row) * R + h * T + c]);
            float sum = 0.f;
            float* e = p->expbuf.data();
            for (int c = 0; c < T; ++c) {
                e[c] = std::exp((p->scores[size_t(row) * R + h * T + c] - mx) * scale);
                sum += e[c];
            }
            const float inv = sum > 0.f ? 1.f / sum : 0.f;
            for (int c = 0; c < T; ++c)
                p->probs[size_t(row) * p->Kpad + h * T + c] =
                    float_to_half(e[c] * inv);
        }
    }
    auto t3 = tick();
    rc = prepacked ? RK_NPU_OK : write_packed_b(p, V);
    auto t4 = tick();
    if (!rc) rc = rk_npu_rk3562_gemm_plan_run_host_a_ep(
        p->pv, p->Mpad, p->probs.data(), nullptr);
    auto t5 = tick();
    if (rc) return rc;
    const rk_npu_mem* c = rk_npu_rk3562_gemm_plan_output_mem(p->pv);
    if (!c || c->size < size_t(p->Mpad) * p->Npad * 2) return RK_NPU_ERR_PARAM;
    if (!copy_out) {
        if (prof)
            std::fprintf(stderr,
                "TSA_PROF qk_build=%.3f qk_run=%.3f softmax=%.3f vpack=%.3f pv=%.3f out=0\n",
                since(t0, t1), since(t1, t2), since(t2, t3), since(t3, t4),
                since(t4, t5));
        return RK_NPU_OK;
    }
    rk_npu_mem view = *c;
    view.size = size_t(p->Mpad) * p->Npad * 2;
    rc = rk_npu_mem_sync(p->domain->ctx, &view, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* src = static_cast<const uint16_t*>(c->vaddr);
    for (int r = 0; r < R; ++r)
        std::memcpy(out + size_t(r) * vdim, src + size_t(r) * p->Npad,
                    size_t(vdim) * sizeof(uint16_t));
    if (prof) {
        auto t6 = tick();
        std::fprintf(stderr,
            "TSA_PROF qk_build=%.3f qk_run=%.3f softmax=%.3f vpack=%.3f pv=%.3f out=%.3f\n",
            since(t0, t1), since(t1, t2), since(t2, t3), since(t3, t4),
            since(t4, t5), since(t5, t6));
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_run(rk_npu_tsa_f16_plan* p,
                                       const uint16_t* Q, const uint16_t* K,
                                       const uint16_t* V, uint16_t* out) {
    if (!V) return RK_NPU_ERR_PARAM;
    return run_impl(p, Q, K, V, out, false, true);
}

extern "C" int rk_npu_tsa_f16_plan_run_prepacked(rk_npu_tsa_f16_plan* p,
                                                 const uint16_t* Q,
                                                 const uint16_t* K,
                                                 uint16_t* out) {
    return run_impl(p, Q, K, nullptr, out, true, true);
}

extern "C" int rk_npu_tsa_f16_plan_run_device(rk_npu_tsa_f16_plan* p,
                                              const uint16_t* Q,
                                              const uint16_t* K) {
    return run_impl(p, Q, K, nullptr, nullptr, true, false);
}

extern "C" const rk_npu_mem* rk_npu_tsa_f16_plan_output_mem(
    const rk_npu_tsa_f16_plan* p) {
    if (!p || !p->pv) return nullptr;
    return rk_npu_rk3562_gemm_plan_output_mem(p->pv);
}

extern "C" const rk_npu_mem* rk_npu_tsa_f16_plan_v_mem(
    const rk_npu_tsa_f16_plan* p) {
    if (!p || !p->pv) return nullptr;
    return rk_npu_rk3562_gemm_plan_b_mem(p->pv);
}

extern "C" int rk_npu_tsa_f16_plan_write_v_h(rk_npu_tsa_f16_plan* p,
                                               const uint16_t* V, int vstride) {
    if (!p || !V) return RK_NPU_ERR_PARAM;
    const rk_npu_mem* b = rk_npu_rk3562_gemm_plan_b_mem(p->pv);
    if (!b || !b->vaddr) return RK_NPU_ERR_PARAM;
    if (vstride <= 0) vstride = p->v_dim;
    pack_b_u16(static_cast<uint16_t*>(b->vaddr), V, p->v_dim, vstride, p->R,
               p->Kpad, p->Npad);
    return rk_npu_mem_sync(p->domain->ctx, const_cast<rk_npu_mem*>(b),
                           RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_tsa_f16_plan_write_v_block(rk_npu_tsa_f16_plan* p,
                                                  const uint16_t* rows,
                                                  int v_stride, int kb) {
    if (!p || !rows || kb < 0 || kb >= p->Kpad / 32) return RK_NPU_ERR_PARAM;
    const rk_npu_mem* b = rk_npu_rk3562_gemm_plan_b_mem(p->pv);
    if (!b || !b->vaddr) return RK_NPU_ERR_PARAM;
    if (v_stride <= 0) v_stride = p->v_dim;
    pack_b_u16_block(static_cast<uint16_t*>(b->vaddr), rows, p->v_dim, v_stride,
                     p->Kpad, p->Npad, kb);
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_sync_v(rk_npu_tsa_f16_plan* p) {
    const rk_npu_mem* b = p ? rk_npu_rk3562_gemm_plan_b_mem(p->pv) : nullptr;
    if (!b || !b->vaddr) return RK_NPU_ERR_PARAM;
    return rk_npu_mem_sync(p->domain->ctx, const_cast<rk_npu_mem*>(b),
                           RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_tsa_f16_plan_write_v_f32(rk_npu_tsa_f16_plan* p,
                                               const float* V) {
    if (!p || !V) return RK_NPU_ERR_PARAM;
    const rk_npu_mem* b = rk_npu_rk3562_gemm_plan_b_mem(p->pv);
    if (!b || !b->vaddr) return RK_NPU_ERR_PARAM;
    const int vdim = p->v_dim;
    pack_b_rows(static_cast<uint16_t*>(b->vaddr), vdim, p->R, p->Kpad, p->Npad,
                [V, vdim](int k, int n) {
                    return float_to_half(V[size_t(k) * vdim + n]);
                });
    return rk_npu_mem_sync(p->domain->ctx, const_cast<rk_npu_mem*>(b),
                           RK_NPU_SYNC_TO_DEVICE);
}

extern "C" void rk_npu_tsa_f16_plan_free(rk_npu_tsa_f16_plan* p) {
    if (!p) return;
    if (p->qk) rk_npu_rk3562_gemm_plan_free(p->qk);
    if (p->pv) rk_npu_rk3562_gemm_plan_free(p->pv);
    delete p;
}
