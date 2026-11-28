#include "rk_npu_conv1x1_f16.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("rk_npu_open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    rk_npu_conv1x1_config cfg{};
    cfg.batch = 2;
    cfg.channels_in = 8;
    cfg.channels_out = 10;
    cfg.height = 1;
    cfg.width = 21;
    cfg.act = RK_NPU_CONV1X1_ACT_PRELU;

    const int N = cfg.batch, C = cfg.channels_in, M = cfg.channels_out;
    const size_t hw = size_t(cfg.height) * cfg.width;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> wd(-0.25f, 0.25f), bd(-0.1f, 0.1f), xd(-1.0f, 1.0f);
    std::vector<float> wf(size_t(M) * C), bias(M), gamma(M), beta(M), mean(M), var(M), slope(M);
    std::vector<uint16_t> w16(size_t(M) * C), x16(size_t(N) * C * hw);
    std::vector<float> xf(size_t(N) * C * hw);
    for (auto& v : wf) v = wd(rng);
    for (auto& v : bias) v = bd(rng);
    for (auto& v : gamma) v = 0.5f + std::fabs(bd(rng));
    for (auto& v : beta) v = bd(rng);
    for (auto& v : mean) v = bd(rng);
    for (auto& v : var) v = 0.5f + std::fabs(bd(rng));
    for (auto& v : slope) v = 0.1f + std::fabs(bd(rng)) * 0.5f;
    for (size_t i = 0; i < wf.size(); ++i) w16[i] = float_to_half(wf[i]);
    for (size_t i = 0; i < xf.size(); ++i) { xf[i] = xd(rng); x16[i] = float_to_half(xf[i]); }

    rk_npu_conv1x1_weights wk{};
    wk.weight = w16.data();
    wk.bias = bias.data();
    wk.bn_scale = gamma.data();
    wk.bn_bias = beta.data();
    wk.bn_mean = mean.data();
    wk.bn_var = var.data();
    wk.bn_eps = 1e-5f;
    wk.prelu_slope = slope.data();

    rk_npu_conv1x1_f16* op = rk_npu_conv1x1_create(dom, &cfg, &wk);
    if (!op) { std::printf("create failed\n"); rk_npu_iommu_domain_free(dom); rk_npu_close(ctx); return 3; }
    std::vector<float> got(size_t(N) * M * hw);
    int rc = rk_npu_conv1x1_run(op, x16.data(), got.data());

    double e2 = 0, r2 = 0;
    float mx = 0;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            for (size_t i = 0; i < hw; ++i) {
                float sum = bias[m];
                for (int c = 0; c < C; ++c)
                    sum += half_to_float(x16[(size_t(n) * C + c) * hw + i]) *
                           half_to_float(w16[size_t(m) * C + c]);
                float bn = (sum - mean[m]) / std::sqrt(var[m] + 1e-5f) * gamma[m] + beta[m];
                float ref = bn >= 0.0f ? bn : bn * slope[m];
                const float d = std::fabs(ref - got[(size_t(n) * M + m) * hw + i]);
                mx = std::max(mx, d);
                e2 += double(d) * d;
                r2 += double(ref) * ref;
            }
        }
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    const int loops = 100;
    for (int i = 0; i < 5; ++i) rk_npu_conv1x1_run(op, x16.data(), got.data());
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < loops; ++i) rk_npu_conv1x1_run(op, x16.data(), got.data());
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / loops;

    std::printf("conv1x1 rc=%d max_abs=%.3e rel_rms=%.3e  %.3f ms/call  %s\n",
                rc, mx, rel, ms, (mx < 2e-3f && rel < 2e-3) ? "PASS" : "FAIL");

    rk_npu_conv1x1_free(op);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return (mx < 2e-3f && rel < 2e-3) ? 0 : 1;
}
