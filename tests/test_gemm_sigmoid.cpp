#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    const int M = 1, N = 128, K = 64;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint16_t> A(size_t(M) * K), B(size_t(K) * N);
    for (auto& v : A) v = float_to_half(d(rng));
    for (auto& v : B) v = float_to_half(d(rng));
    auto* plan = rk_npu_rk3562_gemm_plan_create_f16_device(dom, M, N, K);
    if (!plan || rk_npu_rk3562_gemm_plan_pack_b(plan, B.data())) {
        std::printf("plan failed\n");
        return 3;
    }
    rk_npu_mem out{};
    if (rk_npu_mem_alloc(dom, 512 * sizeof(uint16_t), RK_NPU_MEM_DATA_DEFAULT, &out)) {
        std::printf("out alloc failed\n");
        return 3;
    }
    const int rc = rk_npu_rk3562_gemm_sigmoid_f16_device(dom, plan, M, A.data(), &out);
    rk_npu_mem_sync(ctx, &out, RK_NPU_SYNC_FROM_DEVICE);
    const auto* oh = static_cast<const uint16_t*>(out.vaddr);

    double e2 = 0, r2 = 0;
    float worst = 0;
    for (int n = 0; n < N; ++n) {
        float sum = 0;
        for (int k = 0; k < K; ++k)
            sum += half_to_float(A[size_t(k)]) * half_to_float(B[size_t(k) * N + n]);
        const float want = 1.0f / (1.0f + std::exp(-sum));
        const float got = half_to_float(oh[n]);
        e2 += double(got - want) * (got - want);
        r2 += double(want) * want;
        worst = std::max(worst, std::fabs(got - want));
        if (n < 4)
            std::printf("n=%d gate=%.5f want=%.5f got=%.5f\n", n, sum, want, got);
    }
    std::printf("gemm+sigmoid rc=%d rel=%.3e worst=%.3e\n",
                rc, std::sqrt(e2 / std::max(r2, 1e-30)), worst);

    rk_npu_mem_free(ctx, &out);
    rk_npu_rk3562_gemm_plan_free(plan);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
