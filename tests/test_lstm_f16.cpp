#include "rk_npu_lstm_f16.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

struct Case {
    const char* name;
    int S, B, I, H;
    rk_npu_lstm_direction dir;
};

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void reference(const Case& c, const std::vector<float>& xq, const std::vector<float>& wq,
               const std::vector<float>& rq, const std::vector<float>& bq,
               const std::vector<float>& h0, const std::vector<float>& c0,
               std::vector<float>& y, std::vector<float>& yh, std::vector<float>& yc) {
    const int D = c.dir == RK_NPU_LSTM_BIDIRECTIONAL ? 2 : 1;
    const int H = c.H, H4 = 4 * H;
    y.assign(size_t(c.S) * D * c.B * H, 0.0f);
    yh.assign(size_t(D) * c.B * H, 0.0f);
    yc.assign(size_t(D) * c.B * H, 0.0f);
    std::vector<float> h(size_t(D) * c.B * H), cc(size_t(D) * c.B * H);
    for (size_t i = 0; i < h.size(); ++i) { h[i] = h0[i]; cc[i] = c0[i]; }

    for (int d = 0; d < D; ++d) {
        const bool rev = c.dir == RK_NPU_LSTM_REVERSE || (c.dir == RK_NPU_LSTM_BIDIRECTIONAL && d == 1);
        std::vector<float> xproj(size_t(c.S) * c.B * H4);
        for (int s = 0; s < c.S; ++s) {
            const int t = rev ? c.S - 1 - s : s;
            for (int b = 0; b < c.B; ++b) {
                for (int j = 0; j < H4; ++j) {
                    float sum = 0.0f;
                    for (int i = 0; i < c.I; ++i)
                        sum += xq[(size_t(t) * c.B + b) * c.I + i] * wq[(size_t(d) * H4 + j) * c.I + i];
                    xproj[(size_t(s) * c.B + b) * H4 + j] = sum;
                }
            }
        }
        for (int s = 0; s < c.S; ++s) {
            const int t = rev ? c.S - 1 - s : s;
            for (int b = 0; b < c.B; ++b) {
                std::vector<float> gates(H4, 0.0f);
                for (int j = 0; j < H4; ++j) {
                    float sum = xproj[(size_t(s) * c.B + b) * H4 + j] + bq[size_t(d) * H4 + j];
                    for (int i = 0; i < H; ++i)
                        sum += half_to_float(float_to_half(h[(size_t(d) * c.B + b) * H + i])) *
                               rq[(size_t(d) * H4 + j) * H + i];
                    gates[j] = sum;
                }
                for (int j = 0; j < H; ++j) {
                    const float gi = sigmoidf(gates[j]);
                    const float go = sigmoidf(gates[H + j]);
                    const float gf = sigmoidf(gates[2 * H + j]);
                    const float gg = std::tanh(gates[3 * H + j]);
                    const float nc = gf * cc[(size_t(d) * c.B + b) * H + j] + gi * gg;
                    cc[(size_t(d) * c.B + b) * H + j] = nc;
                    h[(size_t(d) * c.B + b) * H + j] = go * std::tanh(nc);
                }
                std::memcpy(&y[((size_t(t) * D + d) * c.B + b) * H],
                            &h[(size_t(d) * c.B + b) * H], size_t(H) * sizeof(float));
            }
        }
    }
    for (int d = 0; d < D; ++d) {
        std::memcpy(&yh[size_t(d) * c.B * H], &h[size_t(d) * c.B * H], size_t(c.B) * H * sizeof(float));
        std::memcpy(&yc[size_t(d) * c.B * H], &cc[size_t(d) * c.B * H], size_t(c.B) * H * sizeof(float));
    }
}

bool run_case(rk_npu_iommu_domain* dom, const Case& c) {
    const int D = c.dir == RK_NPU_LSTM_BIDIRECTIONAL ? 2 : 1;
    const int H4 = 4 * c.H;
    std::mt19937 rng(1234 + c.S * 17 + c.H);
    std::uniform_real_distribution<float> wd(-0.25f, 0.25f), bd(-0.1f, 0.1f), xd(-1.0f, 1.0f);

    std::vector<float> W(size_t(D) * H4 * c.I), R(size_t(D) * H4 * c.H);
    std::vector<float> Bs(size_t(D) * 2 * H4), X(size_t(c.S) * c.B * c.I);
    std::vector<float> h0(size_t(D) * c.B * c.H), c0(size_t(D) * c.B * c.H);
    for (auto& v : W) v = wd(rng);
    for (auto& v : R) v = wd(rng);
    for (auto& v : Bs) v = bd(rng);
    for (auto& v : X) v = xd(rng);
    for (auto& v : h0) v = bd(rng);
    for (auto& v : c0) v = bd(rng);

    std::vector<uint16_t> Wh(W.size()), Rh(R.size()), Xh(X.size());
    std::vector<float> xq(X.size()), wq(W.size()), rq(R.size()), bq(size_t(D) * H4);
    for (size_t i = 0; i < W.size(); ++i) { Wh[i] = float_to_half(W[i]); wq[i] = half_to_float(Wh[i]); }
    for (size_t i = 0; i < R.size(); ++i) { Rh[i] = float_to_half(R[i]); rq[i] = half_to_float(Rh[i]); }
    for (size_t i = 0; i < X.size(); ++i) { Xh[i] = float_to_half(X[i]); xq[i] = half_to_float(Xh[i]); }
    for (int d = 0; d < D; ++d)
        for (int j = 0; j < H4; ++j)
            bq[size_t(d) * H4 + j] = Bs[size_t(d) * 2 * H4 + j] + Bs[size_t(d) * 2 * H4 + H4 + j];

    rk_npu_lstm_f16_config cfg{};
    cfg.seq_len = c.S; cfg.batch = c.B; cfg.input_size = c.I; cfg.hidden_size = c.H; cfg.direction = c.dir;
    rk_npu_lstm_f16* l = rk_npu_lstm_f16_create(dom, &cfg, Wh.data(), Rh.data(), Bs.data());
    if (!l) { std::printf("  %s: create failed\n", c.name); return false; }

    std::vector<float> y(size_t(c.S) * D * c.B * c.H), yh(size_t(D) * c.B * c.H), yc(size_t(D) * c.B * c.H);
    int rc = rk_npu_lstm_f16_run(l, Xh.data(), h0.data(), c0.data(), y.data(), yh.data(), yc.data());
    if (rc) { std::printf("  %s: run rc=%d\n", c.name, rc); rk_npu_lstm_f16_free(l); return false; }

    std::vector<float> ry, ryh, ryc;
    reference(c, xq, wq, rq, bq, h0, c0, ry, ryh, ryc);

    auto cmp = [](const std::vector<float>& a, const std::vector<float>& b, const char* what) {
        double e2 = 0, r2 = 0; float mx = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const float d = std::fabs(a[i] - b[i]);
            mx = std::max(mx, d); e2 += double(d) * d; r2 += double(b[i]) * b[i];
        }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
        std::printf("  %s max_abs=%.3e rel_rms=%.3e\n", what, mx, rel);
        return mx < 2e-3f && rel < 2e-3;
    };
    bool ok = cmp(y, ry, "Y") & cmp(yh, ryh, "Yh") & cmp(yc, ryc, "Yc");

    const int loops = 100;
    for (int i = 0; i < 5; ++i)
        rk_npu_lstm_f16_run(l, Xh.data(), h0.data(), c0.data(), y.data(), yh.data(), yc.data());
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < loops; ++i)
        rk_npu_lstm_f16_run(l, Xh.data(), h0.data(), c0.data(), y.data(), yh.data(), yc.data());
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / loops;
    std::printf("  %s: S=%d B=%d I=%d H=%d D=%d  %.3f ms/call  %s\n", c.name, c.S, c.B, c.I, c.H, D, ms,
                ok ? "PASS" : "FAIL");
    rk_npu_lstm_f16_free(l);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("rk_npu_open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain create failed\n"); rk_npu_close(ctx); return 2; }

    const Case cases[] = {
        {"forward_s1", 1, 6, 40, 40, RK_NPU_LSTM_FORWARD},
        {"bidi_s1", 1, 2, 24, 16, RK_NPU_LSTM_BIDIRECTIONAL},
        {"bidi_s6", 6, 1, 40, 32, RK_NPU_LSTM_BIDIRECTIONAL},
        {"reverse_s4", 4, 2, 24, 16, RK_NPU_LSTM_REVERSE},
        {"bidi_s6_b2", 6, 2, 32, 24, RK_NPU_LSTM_BIDIRECTIONAL},
    };
    bool ok = true;
    for (const auto& c : cases) ok &= run_case(dom, c);

    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    return ok ? 0 : 1;
}
