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

int main() {
    const int M = 2688, N = 256, K = 256;
    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) return 2;
    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N);
    std::vector<float> ref(size_t(M) * N), out(ref.size());
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float_to_half(float(int(i * 53 % 2001) - 1000) / 1000.0f);
    int rc = rk_npu_rk3562_f16f16f32(d, M, N, K, 1, a.data(), b.data(), ref.data());

    const int tile_args[] = {0, 128, -1, 0};
    const int split_args[] = {0, 0, 0, 2};
    const char* names[] = {"auto", "k=128", "full-k", "split=2"};
    for (int i = 0; i < 4; ++i) {
        rk_npu_rk3562_gemm_config cfg{M, N, K, tile_args[i], split_args[i], 1};
        auto* plan = rk_npu_rk3562_gemm_plan_create_ex(d, &cfg);
        const int kt = split_args[i] ? 128 : tile_args[i];
        auto* pb = rk_npu_rk3562_packed_b_create_ex(d, N, K, kt);
        if (!plan || !pb) { std::printf("%-8s create failed\n", names[i]); return 3; }
        int rc2 = rk_npu_rk3562_packed_b_upload(pb, b.data());
        int rc3 = rk_npu_rk3562_gemm_run_packed(plan, M, a.data(), pb, out.data());
        std::printf("%-8s rc=%d/%d err=%.3g\n", names[i], rc2, rc3, maxerr(ref, out));
        rk_npu_rk3562_packed_b_free(pb);
        rk_npu_rk3562_gemm_plan_free(plan);
    }

    rk_npu_rk3562_gemm_config bad{M, N, K, 512, 0, 1};
    if (rk_npu_rk3562_gemm_plan_create_ex(d, &bad)) {
        std::printf("over-cap k=512 unexpectedly accepted\n");
        return 4;
    }
    bad.k_tile = 100;
    if (rk_npu_rk3562_gemm_plan_create_ex(d, &bad)) {
        std::printf("unaligned k=100 unexpectedly accepted\n");
        return 5;
    }

    const int big_k = 4097;
    std::vector<uint16_t> ba(size_t(M) * big_k), bb(size_t(big_k) * N);
    std::vector<float> bref(size_t(M) * N), bout(bref.size());
    for (size_t i = 0; i < ba.size(); ++i)
        ba[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < bb.size(); ++i)
        bb[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 1000.0f);
    rc |= rk_npu_rk3562_f16f16f32(d, M, N, big_k, 1, ba.data(), bb.data(), bref.data());
    rk_npu_rk3562_gemm_config bcfg{M, N, big_k, 0, 0, 1};
    auto* bplan = rk_npu_rk3562_gemm_plan_create_ex(d, &bcfg);
    if (!bplan) { std::printf("K=4097 plan failed\n"); return 6; }
    int brc = rk_npu_rk3562_gemm_run_host(bplan, M, ba.data(), bb.data(), bout.data());
    std::printf("K=4097  auto-host rc=%d err=%.3g\n", brc, maxerr(bref, bout));
    bcfg.k_tile = 256;
    auto* bplan2 = rk_npu_rk3562_gemm_plan_create_ex(d, &bcfg);
    brc = bplan2 ? rk_npu_rk3562_gemm_run_host(bplan2, M, ba.data(), bb.data(), bout.data()) : -1;
    std::printf("K=4097  k=256-host rc=%d err=%.3g\n", brc, maxerr(bref, bout));
    bcfg.k_tile = -1;
    auto* bplan3 = rk_npu_rk3562_gemm_plan_create_ex(d, &bcfg);
    std::printf("K=4097  full-k %s\n", bplan3 ? "unexpectedly accepted" : "rejected as expected");
    if (bplan) rk_npu_rk3562_gemm_plan_free(bplan);
    if (bplan2) rk_npu_rk3562_gemm_plan_free(bplan2);
    if (bplan3) rk_npu_rk3562_gemm_plan_free(bplan3);
    (void)rc;
    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return 0;
}
