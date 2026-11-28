#include "rk_npu_gemm_epilogue_f16.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static float act(float v, rk_npu_gemm_act a, float slope) {
    switch (a) {
    case RK_NPU_GEMM_ACT_RELU: return v > 0 ? v : 0;
    case RK_NPU_GEMM_ACT_SIGMOID: return 1.0f / (1.0f + std::exp(-v));
    case RK_NPU_GEMM_ACT_PRELU: return v >= 0 ? v : v * slope;
    case RK_NPU_GEMM_ACT_GELU: return 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
    default: return v;
    }
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    struct Case { int M, N, K; rk_npu_gemm_act act; const char* name; };
    const Case cases[] = {
        {6, 128, 40, RK_NPU_GEMM_ACT_GELU, "lstm_gelu"},
        {64, 160, 80, RK_NPU_GEMM_ACT_PRELU, "ffn_prelu"},
        {1, 1536, 512, RK_NPU_GEMM_ACT_SIGMOID, "decode_sigmoid"},
    };
    bool ok = true;
    for (const auto& c : cases) {
        std::mt19937 rng(11 + c.M + c.N);
        std::uniform_real_distribution<float> d(-0.2f, 0.2f);
        std::vector<uint16_t> A(size_t(c.M) * c.K), B(size_t(c.K) * c.N);
        std::vector<float> bias(c.N), slope(c.N);
        for (auto& v : A) v = float_to_half(d(rng));
        for (auto& v : B) v = float_to_half(d(rng));
        for (auto& v : bias) v = d(rng);
        for (auto& v : slope) v = 0.1f + std::fabs(d(rng));

        rk_npu_gemm_epilogue_config cfg{c.M, c.N, c.K, c.act};
        rk_npu_gemm_epilogue_weights w{B.data(), bias.data(), slope.data()};
        auto* op = rk_npu_gemm_epilogue_f16_create(dom, &cfg, &w);
        if (!op) { std::printf("%s create failed\n", c.name); ok = false; continue; }
        std::vector<float> C(size_t(c.M) * c.N);
        int rc = rk_npu_gemm_epilogue_f16_run(op, A.data(), C.data());

        double e2 = 0, r2 = 0; float mx = 0;
        for (int m = 0; m < c.M; ++m)
            for (int n = 0; n < c.N; ++n) {
                float sum = bias[n];
                for (int k = 0; k < c.K; ++k)
                    sum += half_to_float(A[size_t(m) * c.K + k]) *
                           half_to_float(B[size_t(k) * c.N + n]);
                const float ref = act(sum, c.act, slope[n]);
                const float got = C[size_t(m) * c.N + n];
                const float diff = std::fabs(ref - got);
                mx = std::max(mx, diff);
                e2 += double(diff) * diff;
                r2 += double(ref) * ref;
            }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
        const int loops = 100;
        for (int i = 0; i < 5; ++i) rk_npu_gemm_epilogue_f16_run(op, A.data(), C.data());
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < loops; ++i) rk_npu_gemm_epilogue_f16_run(op, A.data(), C.data());
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / loops;
        const bool pass = rc == 0 && mx < 3e-3f && rel < 3e-3;
        ok &= pass;
        std::printf("%-16s rc=%d max_abs=%.3e rel_rms=%.3e %.3f ms/call %s\n",
                    c.name, rc, mx, rel, ms, pass ? "PASS" : "FAIL");
        rk_npu_gemm_epilogue_f16_free(op);
    }
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
