#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_rk356x_lut.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    const int H = 28, Q = 128, D = 64;
    std::vector<float> qf(H * Q * D), kf(H * Q * D), vf(H * Q * D);
    for (int i = 0; i < H * Q * D; ++i) {
        qf[size_t(i)] = std::sin(float(i) * 0.013f) * 0.5f;
        kf[size_t(i)] = std::cos(float(i) * 0.017f) * 0.5f;
        vf[size_t(i)] = std::sin(float(i) * 0.019f) * 0.5f;
    }

    rk_npu_rk3562_gemm_config qk_cfg{};
    qk_cfg.M = Q; qk_cfg.N = Q; qk_cfg.K = D;
    qk_cfg.core_mask = 1; qk_cfg.tile_m = 64; qk_cfg.tile_n = Q;
    qk_cfg.k_tile = D; qk_cfg.wide = -1;
    auto* qk = rk_npu_rk3562_gemm_plan_create_ex(dom, &qk_cfg);
    rk_npu_rk3562_gemm_config pv_cfg{};
    pv_cfg.M = Q; pv_cfg.N = D; pv_cfg.K = Q;
    pv_cfg.core_mask = 1; pv_cfg.tile_m = 64; pv_cfg.tile_n = D;
    pv_cfg.k_tile = Q; pv_cfg.wide = -1;
    auto* pv = rk_npu_rk3562_gemm_plan_create_ex(dom, &pv_cfg);
    if (!qk || !pv) { std::printf("plan create failed\n"); return 3; }

    rk_npu_mem score_mem{}, exp_mem{};
    if (rk_npu_mem_alloc(dom, size_t(Q) * Q * 2, RK_NPU_MEM_DATA_DEFAULT, &score_mem) ||
        rk_npu_mem_alloc(dom, size_t(Q) * Q * 2 * 8, RK_NPU_MEM_DATA_DEFAULT, &exp_mem)) {
        std::printf("lut alloc failed\n");
        return 4;
    }

    std::vector<uint16_t> bq(size_t(D) * Q), bv(size_t(Q) * D);
    std::vector<uint16_t> a(size_t(Q) * D), s(size_t(Q) * Q);
    std::vector<uint16_t> probs(size_t(Q) * Q), o(size_t(Q) * D);
    double e2 = 0, r2 = 0, mx = 0;
    const auto t0 = Clock::now();
    for (int h = 0; h < H; ++h) {
        const float* qh = qf.data() + size_t(h) * Q * D;
        const float* kh = kf.data() + size_t(h) * Q * D;
        const float* vh = vf.data() + size_t(h) * Q * D;
        for (int i = 0; i < Q; ++i)
            for (int d = 0; d < D; ++d)
                a[size_t(i) * D + d] = float_to_half(qh[size_t(i) * D + d]);
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < Q; ++j)
                bq[size_t(d) * Q + j] = float_to_half(kh[size_t(j) * D + d]);
        if (rk_npu_rk3562_gemm_plan_pack_b(qk, bq.data())) return 5;
        if (rk_npu_rk3562_gemm_plan_run_f16(qk, Q, a.data(), s.data())) return 6;

        auto* sp = static_cast<uint16_t*>(score_mem.vaddr);
        std::vector<float> rowmax(Q);
        for (int i = 0; i < Q; ++i) {
            float m = -1e30f;
            for (int j = 0; j < Q; ++j)
                m = std::max(m, half_to_float(s[size_t(i) * Q + j]));
            rowmax[size_t(i)] = m;
            for (int j = 0; j < Q; ++j) {
                float x = half_to_float(s[size_t(i) * Q + j]) - m;
                if (x < -8.0f) x = -8.0f;
                sp[size_t(i) * Q + j] = float_to_half(x);
            }
        }
        if (rk_npu_mem_sync(ctx, &score_mem, RK_NPU_SYNC_TO_DEVICE)) return 7;
        if (rk_npu_rk3562_lut_exp_f16_3566(dom, &score_mem, &exp_mem)) return 8;
        if (rk_npu_mem_sync(ctx, &exp_mem, RK_NPU_SYNC_FROM_DEVICE)) return 9;
        const auto* ep = static_cast<const uint16_t*>(exp_mem.vaddr);
        for (int i = 0; i < Q; ++i) {
            float sum = 0;
            for (int j = 0; j < Q; ++j) sum += half_to_float(ep[size_t(i) * Q + j]);
            const float inv = sum > 0 ? 1.0f / sum : 1.0f;
            for (int j = 0; j < Q; ++j)
                probs[size_t(i) * Q + j] = float_to_half(
                    half_to_float(ep[size_t(i) * Q + j]) * inv);
        }
        for (int j = 0; j < Q; ++j)
            for (int d = 0; d < D; ++d)
                bv[size_t(j) * D + d] = float_to_half(vh[size_t(j) * D + d]);
        if (rk_npu_rk3562_gemm_plan_pack_b(pv, bv.data())) return 10;
        if (rk_npu_rk3562_gemm_plan_run_f16(pv, Q, probs.data(), o.data())) return 11;
    }
    const auto t1 = Clock::now();
    /* CPU reference for the last head, which `o` holds. */
    const float* qh = qf.data() + size_t(H - 1) * Q * D;
    const float* kh = kf.data() + size_t(H - 1) * Q * D;
    const float* vh = vf.data() + size_t(H - 1) * Q * D;
    std::vector<float> ref_o(size_t(Q) * D, 0.0f), ref_p(size_t(Q) * Q);
    std::vector<float> ref_s(size_t(Q) * Q);
    for (int i = 0; i < Q; ++i)
        for (int j = 0; j < Q; ++j) {
            float x = 0;
            for (int c = 0; c < D; ++c)
                x += qh[size_t(i) * D + c] * kh[size_t(j) * D + c];
            ref_s[size_t(i) * Q + j] = x;
        }
    for (int i = 0; i < Q; ++i) {
        float m = -1e30f;
        for (int j = 0; j < Q; ++j) m = std::max(m, ref_s[size_t(i) * Q + j]);
        float sum = 0;
        for (int j = 0; j < Q; ++j) {
            ref_p[size_t(i) * Q + j] = std::exp(ref_s[size_t(i) * Q + j] - m);
            sum += ref_p[size_t(i) * Q + j];
        }
        for (int j = 0; j < Q; ++j) ref_p[size_t(i) * Q + j] /= sum;
    }
    for (int i = 0; i < Q; ++i)
        for (int d = 0; d < D; ++d) {
            float x = 0;
            for (int j = 0; j < Q; ++j) x += ref_p[size_t(i) * Q + j] * vh[size_t(j) * D + d];
            ref_o[size_t(i) * D + d] = x;
        }
    for (int i = 0; i < Q; ++i)
        for (int d = 0; d < D; ++d) {
            const double got = half_to_float(o[size_t(i) * D + d]);
            const double ref = ref_o[size_t(i) * D + d];
            e2 += (got - ref) * (got - ref);
            r2 += ref * ref;
            mx = std::max(mx, std::fabs(got - ref));
        }
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / H;
    std::printf("fattn %d heads: %.3f ms/head rel_rms=%.6g max_abs=%.4g %s\n",
                H, ms, std::sqrt(e2 / r2), mx,
                std::sqrt(e2 / r2) < 0.05 ? "PASS" : "FAIL");
    rk_npu_mem_free(ctx, &score_mem);
    rk_npu_mem_free(ctx, &exp_mem);
    rk_npu_rk3562_gemm_plan_free(qk);
    rk_npu_rk3562_gemm_plan_free(pv);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
