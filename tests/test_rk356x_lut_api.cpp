#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_rk356x_lut.h"

#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    const int n = 128 * 128;
    rk_npu_mem in{}, out{};
    if (rk_npu_mem_alloc(dom, size_t(n) * 2, RK_NPU_MEM_DATA_DEFAULT, &in) ||
        rk_npu_mem_alloc(dom, size_t(n) * 2 * 8, RK_NPU_MEM_DATA_DEFAULT, &out)) {
        std::printf("alloc failed\n");
        return 3;
    }
    auto* ip = static_cast<uint16_t*>(in.vaddr);
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) {
        x[size_t(i)] = -16.0f + 16.0f * float(i) / float(n - 1);
        ip[i] = float_to_half(x[size_t(i)]);
    }
    if (rk_npu_mem_sync(ctx, &in, RK_NPU_SYNC_TO_DEVICE)) return 4;

    const int rc = rk_npu_rk3562_lut_exp_f16_3566(dom, &in, &out);
    std::printf("lut api rc=%d\n", rc);
    if (rc) return 5;
    if (rk_npu_mem_sync(ctx, &out, RK_NPU_SYNC_FROM_DEVICE)) return 6;

    const auto* op = static_cast<const uint16_t*>(out.vaddr);
    double e2 = 0, r2 = 0;
    float mx = 0;
    for (int i = 0; i < n; ++i) {
        const float got = half_to_float(op[i]);
        const float ref = std::exp(x[size_t(i)]);
        const float d = got - ref;
        e2 += double(d) * d;
        r2 += double(ref) * ref;
        if (std::fabs(d) > mx) mx = std::fabs(d);
    }
    const double rel = std::sqrt(e2 / r2);
    std::printf("rel_rms=%.6g max_abs=%.6g %s\n", rel, mx,
                rel < 0.002 ? "PASS" : "FAIL");
    rk_npu_mem_free(ctx, &in);
    rk_npu_mem_free(ctx, &out);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return rel < 0.002 ? 0 : 7;
}
