#include "rk_npu_dw_sep_f16.h"
#include "../src/rk_npu_half_bits.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s weights.bin /dev/dri/renderD129\n", argv[0]);
        return 2;
    }
    constexpr int C = 8, W = 21, D = 10;
    std::ifstream wf(argv[1], std::ios::binary);
    std::vector<float> all(200);
    if (!wf.read(reinterpret_cast<char*>(all.data()), 200 * sizeof(float))) return 2;
    const float* wdw = all.data();
    const float* bdw = all.data() + 24;
    const float* wpw = all.data() + 32;
    const float* bpw = all.data() + 112;

    std::vector<uint16_t> dw(static_cast<size_t>(C) * 3);
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < 3; ++t) dw[c * 3 + t] = float_to_half(wdw[c * 3 + t]);
    std::vector<uint16_t> pw(static_cast<size_t>(D) * C);
    for (int d = 0; d < D; ++d)
        for (int c = 0; c < C; ++c) pw[d * C + c] = float_to_half(wpw[d * C + c]);

    rk_npu_dw_sep_config cfg{};
    cfg.channels = C;
    cfg.width = W;
    cfg.kernel = 3;
    cfg.channels_out = D;
    rk_npu_dw_sep_weights weights{};
    weights.dw_weight = dw.data();
    weights.dw_bias = bdw;
    weights.pw_weight = pw.data();
    weights.pw_bias = bpw;

    if (!rk_npu_dw_sep_f16_supported(&cfg)) {
        std::printf("shape not supported\n");
        return 2;
    }
    auto* ctx = rk_npu_open(argv[2]);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) { std::printf("open failed\n"); return 2; }
    auto* op = rk_npu_dw_sep_f16_create(domain, &cfg, &weights);
    if (!op) { std::printf("create failed\n"); return 3; }

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> input(C * W);
    for (auto& v : input) v = dist(rng);
    std::vector<uint16_t> input_h(C * W);
    for (int i = 0; i < C * W; ++i) input_h[i] = float_to_half(input[i]);

    std::vector<uint16_t> output_h(D * W);
    int rc = rk_npu_dw_sep_f16_run_h(op, input_h.data(), output_h.data());
    if (rc != RK_NPU_OK) { std::printf("run_h failed %d\n", rc); return 4; }

    double e2 = 0, r2 = 0;
    float worst = 0;
    for (int d = 0; d < D; ++d)
        for (int m = 0; m < W; ++m) {
            float z[8];
            for (int c = 0; c < C; ++c) {
                float v = bdw[c];
                for (int t = 0; t < 3; ++t) {
                    const int r = m + t - 1;
                    if (r >= 0 && r < W)
                        v += half_to_float(input_h[c * W + r]) * wdw[c * 3 + t];
                }
                z[c] = v;
            }
            float ref = bpw[d];
            for (int c = 0; c < C; ++c) ref += wpw[d * C + c] * z[c];
            const float got = half_to_float(output_h[d * W + m]);
            e2 += double(got - ref) * (got - ref);
            r2 += double(ref) * ref;
            worst = std::max(worst, std::fabs(got - ref));
        }
    std::printf("dw_sep rel=%.3e worst=%.3e\n",
                std::sqrt(e2 / std::max(r2, 1e-30)), worst);

    std::vector<float> output_f(D * W);
    rc = rk_npu_dw_sep_f16_run(op, input.data(), output_f.data());
    if (rc != RK_NPU_OK) { std::printf("run failed %d\n", rc); return 4; }

    auto now = [] {
        struct timespec ts {};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
    };
    for (int i = 0; i < 10; ++i)
        rk_npu_dw_sep_f16_run_h(op, input_h.data(), output_h.data());
    const double t0 = now();
    for (int i = 0; i < 200; ++i)
        rk_npu_dw_sep_f16_run_h(op, input_h.data(), output_h.data());
    const double t1 = now();
    std::printf("dw_sep %.4f ms/call\n", (t1 - t0) / 200.0);

    rk_npu_dw_sep_f16_free(op);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    return std::isfinite(rel) && rel < 0.003 ? 0 : 5;
}
