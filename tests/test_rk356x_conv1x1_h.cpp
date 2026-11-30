#include "rk_npu_conv1x1_f16.h"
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
    rk_npu_iommu_domain* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open failed\n"); return 2; }

    rk_npu_conv1x1_config cfg{};
    cfg.batch = 2; cfg.channels_in = 8; cfg.channels_out = 10;
    cfg.height = 1; cfg.width = 21; cfg.act = RK_NPU_CONV1X1_ACT_RELU;
    const int N = cfg.batch, C = cfg.channels_in, M = cfg.channels_out;
    const size_t hw = size_t(cfg.height) * cfg.width;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> wd(-0.25f, 0.25f), bd(-0.1f, 0.1f), xd(-1.0f, 1.0f);
    std::vector<float> wf(size_t(M) * C), bias(M);
    std::vector<uint16_t> w16(size_t(M) * C), x16(size_t(N) * C * hw);
    for (auto& v : wf) v = wd(rng);
    for (auto& v : bias) v = bd(rng);
    for (size_t i = 0; i < wf.size(); ++i) w16[i] = float_to_half(wf[i]);
    for (auto& v : x16) v = float_to_half(xd(rng));

    rk_npu_conv1x1_weights wk{};
    wk.weight = w16.data();
    wk.bias = bias.data();
    auto* op = rk_npu_conv1x1_create(dom, &cfg, &wk);
    if (!op) { std::printf("create failed\n"); return 3; }

    std::vector<uint16_t> got(size_t(N) * M * hw);
    int rc = rk_npu_conv1x1_run_h(op, x16.data(), got.data());
    double e2 = 0, r2 = 0; float mx = 0;
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m)
            for (size_t i = 0; i < hw; ++i) {
                float sum = bias[m];
                for (int c = 0; c < C; ++c)
                    sum += half_to_float(x16[(size_t(n) * C + c) * hw + i]) *
                           half_to_float(w16[size_t(m) * C + c]);
                const float ref = sum > 0.0f ? sum : 0.0f;
                const float d = std::fabs(ref - half_to_float(got[(size_t(n) * M + m) * hw + i]));
                mx = std::max(mx, d);
                e2 += double(d) * d;
                r2 += double(ref) * ref;
            }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    std::printf("conv1x1_h rc=%d max_abs=%.3e rel_rms=%.3e %s\n", rc, mx, rel,
                (rc == 0 && mx < 2e-3f && rel < 2e-3) ? "PASS" : "FAIL");
    rk_npu_conv1x1_free(op);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return (rc == 0 && mx < 2e-3f && rel < 2e-3) ? 0 : 1;
}
