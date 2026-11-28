#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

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
    setvbuf(stdout, nullptr, _IONBF, 0);

    rk_npu_mem a{}, c{};
    if (rk_npu_mem_alloc(dom, 512 * 2, RK_NPU_MEM_DATA_DEFAULT, &a) ||
        rk_npu_mem_alloc(dom, 512 * 2, RK_NPU_MEM_DATA_DEFAULT, &c)) {
        std::printf("alloc failed\n");
        return 3;
    }
    auto* ah = static_cast<uint16_t*>(a.vaddr);
    auto* ch = static_cast<uint16_t*>(c.vaddr);
    std::vector<float> x(512), want(512);
    for (int i = 0; i < 512; ++i) {
        x[i] = -8.0f + 16.0f * float(i) / 511.0f;
        want[i] = 1.0f / (1.0f + std::exp(-x[i]));
        ah[i] = float_to_half(x[i]);
        ch[i] = 0;
    }
    rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_TO_DEVICE);
    auto* op = rk_npu_rk3562_sigmoid_op_create(dom, 512, &a, &c);
    int rc = op ? rk_npu_rk3562_sigmoid_op_run(op) : RK_NPU_ERR_NOMEM;
    rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_FROM_DEVICE);
    double e2 = 0, r2 = 0;
    float worst = 0;
    for (int i = 0; i < 512; ++i) {
        const float got = half_to_float(ch[i]);
        e2 += double(got - want[i]) * (got - want[i]);
        r2 += double(want[i]) * want[i];
        worst = std::max(worst, std::fabs(got - want[i]));
    }
    std::printf("sigmoid rc=%d rel_rms=%.3e worst=%.3e\n",
                rc, std::sqrt(e2 / std::max(r2, 1e-30)), worst);
    std::printf("x=-2:%g x=-1:%g x=0:%g x=1:%g x=2:%g\n",
                half_to_float(ch[191]), half_to_float(ch[223]),
                half_to_float(ch[255]), half_to_float(ch[287]),
                half_to_float(ch[319]));

    if (op) {
        for (int i = 0; i < 10; ++i) rk_npu_rk3562_sigmoid_op_run(op);
        const int loops = 200;
        double t0 = now_ms();
        for (int i = 0; i < loops; ++i) rk_npu_rk3562_sigmoid_op_run(op);
        const double submit_ms = (now_ms() - t0) / loops;
        t0 = now_ms();
        for (int i = 0; i < loops; ++i) {
            rk_npu_rk3562_sigmoid_op_run(op);
            rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_FROM_DEVICE);
        }
        const double sync_ms = (now_ms() - t0) / loops;
        std::printf("dpu sigmoid cached: submit %.3f ms  submit+sync %.3f ms\n",
                    submit_ms, sync_ms);
        rk_npu_rk3562_sigmoid_op_free(op);
    }

    rk_npu_mem_free(ctx, &a);
    rk_npu_mem_free(ctx, &c);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
