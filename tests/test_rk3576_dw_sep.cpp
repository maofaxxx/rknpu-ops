#include "rk_npu_common.h"
#include "rk_npu_dw_sep_f16.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static bool run_case(rk_npu_iommu_domain* dom, int C, int W, int K, int N) {
    rk_npu_dw_sep_config cfg{};
    cfg.channels = C; cfg.width = W; cfg.kernel = K; cfg.channels_out = N;
    std::vector<uint16_t> dw(size_t(C) * K), pw(size_t(N) * C);
    std::vector<float> dwb(C), pwb(N);
    std::vector<uint16_t> input(size_t(C) * W);
    for (size_t i = 0; i < dw.size(); ++i)
        dw[i] = float_to_half(float(int((i * 17 + 3) % 31) - 15) / 16);
    for (size_t i = 0; i < pw.size(); ++i)
        pw[i] = float_to_half(float(int((i * 13 + 7) % 29) - 14) / 16);
    for (int i = 0; i < C; ++i) dwb[i] = float(int(i % 7) - 3) * 0.01f;
    for (int i = 0; i < N; ++i) pwb[i] = float(int(i % 5) - 2) * 0.01f;
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float_to_half(std::sin(float(i) * 0.11f) * 0.5f);
    rk_npu_dw_sep_weights weights{dw.data(), dwb.data(), pw.data(), pwb.data()};
    if (!rk_npu_dw_sep_f16_supported(&cfg)) {
        std::printf("C=%d W=%d K=%d N=%d unsupported\n", C, W, K, N);
        return false;
    }
    auto* op = rk_npu_dw_sep_f16_create(dom, &cfg, &weights);
    if (!op) { std::printf("create failed\n"); return false; }
    std::vector<uint16_t> got(size_t(N) * W);
    for (int i = 0; i < 5; ++i) rk_npu_dw_sep_f16_run_h(op, input.data(), got.data());
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = rk_npu_dw_sep_f16_run_h(op, input.data(), got.data());
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    double mx = 0;
    const int pad = K / 2;
    for (int n = 0; n < N; ++n)
        for (int w = 0; w < W; ++w) {
            double sum = pwb[n];
            for (int c = 0; c < C; ++c) {
                double dws = dwb[c];
                for (int t = 0; t < K; ++t) {
                    const int x = w - pad + t;
                    if (x >= 0 && x < W)
                        dws += half_to_float(input[size_t(c) * W + x]) *
                               half_to_float(dw[size_t(c) * K + t]);
                }
                sum += float(dws) * half_to_float(pw[size_t(n) * C + c]);
            }
            mx = std::max(mx, std::fabs(double(half_to_float(got[size_t(n) * W + w])) - sum));
        }
    const bool pass = rc == 0 && mx < 3e-3;
    std::printf("dw_sep C=%d W=%d K=%d N=%d max_abs=%.3g %.3f ms %s\n",
                C, W, K, N, mx, ms, pass ? "PASS" : "FAIL");
    rk_npu_dw_sep_f16_free(op);
    return pass;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }
    bool ok = true;
    ok &= run_case(dom, 8, 21, 3, 10);
    ok &= run_case(dom, 80, 6, 3, 80);
    ok &= run_case(dom, 20, 64, 3, 20);
    ok &= run_case(dom, 40, 18, 3, 40);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return ok ? 0 : 1;
}
