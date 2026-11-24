#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double maxerr(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(double(a[i]) - b[i]));
    return e;
}

static int run_case(rk_npu_iommu_domain* d, int M, int N, int K,
                    int tile_m, int tile_n, int expected_segments, int dynamic_b,
                    const char* label) {
    std::vector<uint16_t> a(size_t(M) * K), b1(size_t(K) * N), b2(size_t(K) * N);
    std::vector<float> ref1(size_t(M) * N), ref2(ref1.size());
    std::vector<float> c1(ref1.size()), c2(ref1.size()), c3(ref1.size());
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < b1.size(); ++i)
        b1[i] = float_to_half(float(int(i * 53 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < b2.size(); ++i)
        b2[i] = float_to_half(float(int(i * 71 % 2001) - 1000) / 1000.0f);

    int rc = rk_npu_rk3562_f16f16f32(d, M, N, K, 1, a.data(), b1.data(), ref1.data());
    rc |= rk_npu_rk3562_f16f16f32(d, M, N, K, 1, a.data(), b2.data(), ref2.data());
    rk_npu_rk3562_gemm_config cfg{M, N, K, 0, 0, 1, dynamic_b, tile_m, tile_n};
    rk_npu_rk3562_packed_b_config pcfg{N, K, tile_m, tile_n, 0, 0};
    auto* plan = rk_npu_rk3562_gemm_plan_create_ex(d, &cfg);
    auto* pb2 = rk_npu_rk3562_packed_b_create_config(d, &pcfg);
    if (!plan || !pb2) {
        std::printf("%-14s create failed\n", label);
        if (plan) rk_npu_rk3562_gemm_plan_free(plan);
        if (pb2) rk_npu_rk3562_packed_b_free(pb2);
        return 1;
    }
    rk_npu_rk3562_gemm_info gi{};
    rk_npu_rk3562_packed_b_info bi{};
    rk_npu_rk3562_gemm_plan_info(plan, &gi);
    rk_npu_rk3562_packed_b_info_get(pb2, &bi);
    rc |= rk_npu_rk3562_packed_b_upload(pb2, b2.data());

    double e1 = -1, e2 = 0, e3 = -1;
    if (dynamic_b) {
        rc |= rk_npu_rk3562_gemm_run_host(plan, M, a.data(), b1.data(), c1.data());
        e1 = maxerr(ref1, c1);
    }
    rc |= rk_npu_rk3562_gemm_run_packed(plan, M, a.data(), pb2, c2.data());
    e2 = maxerr(ref2, c2);
    if (dynamic_b) {
        rc |= rk_npu_rk3562_gemm_run_host(plan, M, a.data(), b1.data(), c3.data());
        e3 = maxerr(ref1, c3);
    } else {
        // packed-only plans must reject run_host.
        if (rk_npu_rk3562_gemm_run_host(plan, M, a.data(), b1.data(), c1.data()) == 0)
            rc |= 1;
    }

    const int runs = K <= 256 ? 5 : 2;
    double t0 = now_ms();
    if (dynamic_b)
        for (int i = 0; i < runs; ++i)
            rc |= rk_npu_rk3562_gemm_run_host(plan, M, a.data(), b1.data(), c1.data());
    double t1 = now_ms();
    for (int i = 0; i < runs; ++i)
        rc |= rk_npu_rk3562_gemm_run_packed(plan, M, a.data(), pb2, c2.data());
    double t2 = now_ms();
    std::printf("%-14s %dx%d K=%4d segs=%zu/%d tile=%dx%d kt=%zu slots=%zu dyn=%d "
                "err=%.3g/%.3g/%.3g host=%.2f packed=%.2f\n",
                label, tile_m, tile_n, K, bi.segments, expected_segments,
                gi.tile_m, gi.tile_n, gi.tile_k, gi.slots, gi.dynamic_b,
                e1, e2, e3, (t1 - t0) / runs, (t2 - t1) / runs);

    rk_npu_rk3562_packed_b_free(pb2);
    rk_npu_rk3562_gemm_plan_free(plan);
    return (rc || (dynamic_b && (e1 > 1e-3 || e3 > 1e-3)) || e2 > 1e-3) ? 1 : 0;
}

int main() {
    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) return 2;
    int rc = 0;
    rc |= run_case(d, 2688, 256, 256, 256, 128, 1, 1, "N256 256x128");
    rc |= run_case(d, 2688, 256, 256, 128, 256, 1, 1, "N256 128x256");
    rc |= run_case(d, 2688, 768, 256, 256, 128, 1, 1, "N768 256x128");
    rc |= run_case(d, 2688, 768, 256, 128, 256, 1, 1, "N768 128x256");
    rc |= run_case(d, 2688, 256, 4097, 256, 128, 5, 1, "big-K");
    rc |= run_case(d, 2688, 256, 256, 256, 128, 1, 0, "packed-only");
    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
