#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double gelu_ref(float x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

static int run_case(rk_npu_iommu_domain* d, int K, int op, int gelu, const char* label) {
    const int M = 128, N = 64;
    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N), operand(size_t(M) * N);
    std::vector<float> bias(N), c(size_t(M) * N), ref(c.size());
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float_to_half(float(int(i * 53 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < operand.size(); ++i)
        operand[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 1000.0f);
    for (int n = 0; n < N; ++n) bias[n] = float(int(n * 7 % 19) - 9) / 16.0f;

    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += half_to_float(a[size_t(m) * K + k]) * half_to_float(b[size_t(k) * N + n]);
            float v = float(s);
            size_t idx = size_t(m) * N + n;
            if (op == RK_NPU_FUSE_MUL) v *= half_to_float(operand[idx]);
            if (op == RK_NPU_FUSE_ADD) v += half_to_float(operand[idx]);
            if (gelu) v = float(gelu_ref(v + bias[n]));
            ref[idx] = v;
        }

    rk_npu_rk3562_gemm_config cfg{M, N, K, 0, 0, 1, 0, 128, 64, op, gelu};
    rk_npu_rk3562_packed_b_config pcfg{N, K, 128, 64, 0, 0};
    auto* plan = rk_npu_rk3562_gemm_plan_create_ex(d, &cfg);
    auto* pb = rk_npu_rk3562_packed_b_create_config(d, &pcfg);
    if (!plan || !pb) { std::printf("%s create failed\n", label); return 1; }
    int rc = rk_npu_rk3562_packed_b_upload(pb, b.data());
    rk_npu_rk3562_gemm_layout L{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    rk_npu_rk3562_gemm_fusion fusion{operand.data(), bias.data()};
    rc |= rk_npu_rk3562_gemm_run_packed_ex(plan, M, a.data(), pb, c.data(), &L, &fusion);
    double e = 0;
    for (size_t i = 0; i < c.size(); ++i) e = std::max(e, std::fabs(double(c[i]) - ref[i]));
    std::printf("%-18s K=%4d err=%.6g\n", label, K, e);
    rk_npu_rk3562_packed_b_free(pb);
    rk_npu_rk3562_gemm_plan_free(plan);
    return (rc || e > 1e-3) ? 1 : 0;
}

int main() {
    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) return 2;
    int rc = 0;
    rc |= run_case(d, 256, RK_NPU_FUSE_NONE, 0, "none K=256");
    rc |= run_case(d, 256, RK_NPU_FUSE_MUL, 0, "mul K=256");
    rc |= run_case(d, 256, RK_NPU_FUSE_ADD, 0, "add K=256");
    rc |= run_case(d, 256, RK_NPU_FUSE_NONE, 1, "gelu K=256");
    rc |= run_case(d, 4097, RK_NPU_FUSE_ADD, 0, "add K=4097");
    rc |= run_case(d, 4097, RK_NPU_FUSE_NONE, 1, "gelu K=4097");
    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
