#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static bool run_one(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom, int M, int K, int N) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M; cfg.N = N; cfg.K = K;
    cfg.core_mask = 1; cfg.dynamic_b = 0;
    cfg.tile_m = 0; cfg.tile_n = 0; cfg.k_tile = 0; cfg.wide = -1;
    auto* plan = rk_npu_rk3562_gemm_plan_create_ex(dom, &cfg);
    if (!plan) { std::printf("M=%d K=%d N=%d create FAIL\n", M, K, N); return false; }
    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N), c(size_t(M) * N);
    std::vector<float> ref(size_t(M) * N, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float_to_half(float(int(i * 17 % 31) - 15) / 8.0f);
    for (size_t i = 0; i < b.size(); ++i) b[i] = float_to_half(float(int(i * 13 % 23) - 11) / 8.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                ref[size_t(m) * N + n] += half_to_float(a[size_t(m) * K + k]) *
                                          half_to_float(b[size_t(k) * N + n]);
    int rc = rk_npu_rk3562_gemm_plan_pack_b(plan, b.data());
    if (!rc) rc = rk_npu_rk3562_gemm_plan_run_f16(plan, M, a.data(), c.data());
    if (rc) { std::printf("M=%d K=%d N=%d rc=%d\n", M, K, N, rc); return false; }
    double e2 = 0, r2 = 0; float mx = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const double d = double(half_to_float(c[i])) - ref[i];
        e2 += d * d; r2 += double(ref[i]) * ref[i];
        mx = std::max(mx, float(std::fabs(d)));
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    std::printf("M=%d K=%d N=%d f16 rel_rms=%.6g max_abs=%.6g %s\n",
                M, K, N, rel, mx, (rel < 2e-4 && mx < 2e-2) ? "PASS" : "FAIL");
    rk_npu_rk3562_gemm_plan_free(plan);
    return rel < 2e-4 && mx < 2e-2;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }
    bool ok = true;
    ok &= run_one(ctx, dom, 4, 64, 32);
    ok &= run_one(ctx, dom, 6, 80, 160);
    ok &= run_one(ctx, dom, 16, 256, 256);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
