#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static bool run_one(rk_npu_iommu_domain* dom, rk_npu_ctx* ctx, int M, int K, int N, bool device) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M; cfg.N = N; cfg.K = K;
    cfg.core_mask = 1; cfg.dynamic_b = 0;
    cfg.tile_m = 0; cfg.tile_n = 0; cfg.k_tile = 0; cfg.wide = -1;
    auto* plan = rk_npu_rk3562_gemm_plan_create_ex(dom, &cfg);
    if (!plan) { std::printf("M=%d K=%d N=%d create FAIL\n", M, K, N); return false; }
    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N);
    std::vector<float> c(size_t(M) * N), ref(c.size(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float_to_half(float(int(i * 17 % 31) - 15) / 8.0f);
    for (size_t i = 0; i < b.size(); ++i) b[i] = float_to_half(float(int(i * 13 % 23) - 11) / 8.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                ref[size_t(m) * N + n] += half_to_float(a[size_t(m) * K + k]) *
                                          half_to_float(b[size_t(k) * N + n]);
    int rc = rk_npu_rk3562_gemm_plan_pack_b(plan, b.data());
    if (rc) { std::printf("M=%d K=%d N=%d pack rc=%d\n", M, K, N, rc); return false; }
    if (device) {
        rc = rk_npu_rk3562_gemm_plan_run_device(plan, M, a.data());
        if (!rc) {
            const rk_npu_mem* m = rk_npu_rk3562_gemm_plan_output_mem(plan);
            rk_npu_rk3562_gemm_info info{};
            rk_npu_rk3562_gemm_plan_info(plan, &info);
            rc = rk_npu_mem_sync(ctx, m, RK_NPU_SYNC_FROM_DEVICE);
            if (!rc) {
                const auto* p = static_cast<const float*>(m->vaddr);
                for (int r = 0; r < M; ++r)
                    for (int col = 0; col < N; ++col)
                        c[size_t(r) * N + col] = p[size_t(r) * info.tile_n + col];
            }
        }
    } else {
        rc = rk_npu_rk3562_gemm_plan_run(plan, M, a.data(), c.data());
    }
    if (rc) { std::printf("M=%d K=%d N=%d run rc=%d\n", M, K, N, rc); return false; }
    double e2 = 0, r2 = 0; float mx = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const double d = double(c[i]) - ref[i];
        e2 += d * d; r2 += double(ref[i]) * ref[i];
        mx = std::max(mx, float(std::fabs(d)));
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    std::printf("M=%d K=%d N=%d %s rel_rms=%.6g max_abs=%.6g %s\n", M, K, N,
                device ? "device" : "host", rel, mx, (rel < 8e-6 && mx < 3e-4) ? "PASS" : "FAIL");
    rk_npu_rk3562_gemm_plan_free(plan);
    return rel < 8e-6 && mx < 3e-4;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }
    bool ok = true;
    ok &= run_one(dom, ctx, 4, 64, 32, false);
    ok &= run_one(dom, ctx, 8, 64, 32, false);
    ok &= run_one(dom, ctx, 4, 128, 32, false);
    ok &= run_one(dom, ctx, 4, 64, 64, false);
    ok &= run_one(dom, ctx, 1, 64, 32, false);
    ok &= run_one(dom, ctx, 6, 80, 160, false);
    ok &= run_one(dom, ctx, 16, 256, 256, false);
    ok &= run_one(dom, ctx, 64, 256, 256, false);
    ok &= run_one(dom, ctx, 256, 256, 256, false);
    ok &= run_one(dom, ctx, 6, 80, 160, true);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
