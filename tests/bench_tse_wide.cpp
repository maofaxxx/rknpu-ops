#include "rk_npu_matmul_f16.h"
#include "rk_npu_common.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    const int M = 2688, N = 256, K = 256;  /* TSE 128 streams x 21 frames */
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint16_t> A(size_t(M) * K), B(size_t(K) * N);
    for (auto& v : A) v = float_to_half(d(rng));
    for (auto& v : B) v = float_to_half(d(rng));

    rk_npu_matmul_f16_epilogue ep{};
    auto* plan = rk_npu_matmul_f16_device_plan_create(dom, M, N, K, &ep);
    if (!plan) { std::printf("plan failed\n"); return 3; }
    if (rk_npu_matmul_f16_device_plan_pack_b(plan, B.data())) {
        std::printf("pack failed\n"); return 4;
    }
    auto run = [&]() {
        int rc = rk_npu_matmul_f16_device_plan_run_host_a(plan, M, A.data(), nullptr);
        const rk_npu_mem* c = rk_npu_matmul_f16_device_plan_output_mem(plan);
        rk_npu_mem view = *c;
        view.size = c->size;
        return rc ? rc : rk_npu_mem_sync(ctx, &view, RK_NPU_SYNC_FROM_DEVICE);
    };
    for (int i = 0; i < 3; ++i) run();
    const int loops = 20;
    const double t0 = now_ms();
    for (int i = 0; i < loops; ++i) run();
    const double ms = (now_ms() - t0) / loops;
    const double gflops = 2.0 * M * N * K / (ms * 1e6);
    std::printf("TSE wide %dx%dx%d: %.3f ms  %.1f GFLOPS\n", M, N, K, ms, gflops);

    rk_npu_matmul_f16_device_plan_free(plan);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
