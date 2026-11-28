#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static int run_shape(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom, int M, int N, int K) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint16_t> A(size_t(M) * K), B(size_t(K) * N);
    for (auto& v : A) v = float_to_half(d(rng));
    for (auto& v : B) v = float_to_half(d(rng));
    auto* plan = rk_npu_rk3562_gemm_plan_create_f16_device(dom, M, N, K);
    if (!plan) { std::printf("M=%d N=%d K=%d create failed\n", M, N, K); return 1; }
    if (rk_npu_rk3562_gemm_plan_pack_b(plan, B.data())) {
        std::printf("pack failed\n"); return 2;
    }
    int rc = rk_npu_rk3562_gemm_plan_run_device(plan, M, A.data());
    const rk_npu_mem* cm = rk_npu_rk3562_gemm_plan_output_mem(plan);
    if (rc || !cm) {
        std::printf("M=%d N=%d K=%d run rc=%d out=%p\n", M, N, K, rc, (const void*)cm);
        return 3;
    }
    rk_npu_mem_sync(ctx, cm, RK_NPU_SYNC_FROM_DEVICE);
    const auto* ch = static_cast<const uint16_t*>(cm->vaddr);
    double e2 = 0, r2 = 0;
    float worst = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum += half_to_float(A[size_t(m) * K + k]) * half_to_float(B[size_t(k) * N + n]);
            const float got = half_to_float(ch[size_t(m) * N + n]);
            e2 += double(got - sum) * (got - sum);
            r2 += double(sum) * sum;
            worst = std::max(worst, std::fabs(got - sum));
        }
    std::printf("M=%d N=%d K=%d rc=%d rel=%.3e worst=%.3e rows=%d\n",
                M, N, K, rc, std::sqrt(e2 / std::max(r2, 1e-30)), worst,
                rk_npu_rk3562_gemm_plan_output_rows(plan));
    rk_npu_rk3562_gemm_plan_free(plan);
    return 0;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }
    for (auto s : {std::pair<int, std::pair<int, int>>{1, {128, 64}},
                   {6, {128, 64}}, {1, {160, 96}}, {6, {160, 96}}})
        run_shape(ctx, dom, s.first, s.second.first, s.second.second);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
