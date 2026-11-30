#include "rk_npu_dw_sep_f16.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s shape.bin /dev/dri/renderD129\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    int hdr[4];
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return 2;
    const int C = hdr[0], W = hdr[1], K = hdr[2], D = hdr[3];
    std::vector<float> dw(size_t(C) * K), db(C), pw(size_t(D) * C), pb(D), input(size_t(C) * W);
    auto rd = [&](std::vector<float>& v) {
        return bool(f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float)));
    };
    if (!rd(dw) || !rd(db) || !rd(pw) || !rd(pb) || !rd(input)) return 2;

    std::vector<uint16_t> dw16(dw.size()), pw16(pw.size());
    for (size_t i = 0; i < dw.size(); ++i) dw16[i] = float_to_half(dw[i]);
    for (size_t i = 0; i < pw.size(); ++i) pw16[i] = float_to_half(pw[i]);
    if (std::getenv("BIAS_ONLY")) {
        std::fill(pw16.begin(), pw16.end(), 0);
        std::fill(pw.begin(), pw.end(), 0.0f);
        for (int d = 0; d < D; ++d) pb[d] = float(d + 1);
    }
    if (std::getenv("IDENT")) {
        std::fill(pw16.begin(), pw16.end(), 0);
        std::fill(pw.begin(), pw.end(), 0.0f);
        const int n = std::min(C, D);
        for (int d = 0; d < n; ++d) {
            pw16[size_t(d) * C + d] = float_to_half(1.0f);
            pw[size_t(d) * C + d] = 1.0f;
        }
        std::fill(pb.begin(), pb.end(), 0.0f);
    }

    rk_npu_dw_sep_config cfg{};
    cfg.channels = C;
    cfg.width = W;
    cfg.kernel = K;
    cfg.channels_out = D;
    rk_npu_dw_sep_weights wk{};
    wk.dw_weight = dw16.data();
    wk.dw_bias = db.data();
    wk.pw_weight = pw16.data();
    wk.pw_bias = pb.data();
    if (!rk_npu_dw_sep_f16_supported(&cfg)) {
        std::printf("unsupported\n");
        return 2;
    }
    auto* ctx = rk_npu_open(argv[2]);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) return 2;
    auto* op = rk_npu_dw_sep_f16_create(dom, &cfg, &wk);
    if (!op) { std::printf("create failed\n"); return 3; }

    std::vector<float> out(size_t(D) * W);
    int rc = rk_npu_dw_sep_f16_run(op, input.data(), out.data());
    if (rc) { std::printf("run %d\n", rc); return 4; }

    double e2 = 0, r2 = 0;
    float worst = 0;
    std::vector<float> mid(size_t(C) * W);
    for (int d = 0; d < D; ++d)
        for (int m = 0; m < W; ++m) {
            std::vector<float> z(C);
            for (int c = 0; c < C; ++c) {
                float v = db[c];
                for (int t = 0; t < K; ++t) {
                    const int r = m + t - 1;
                    if (r >= 0 && r < W) v += dw[c * K + t] * input[c * W + r];
                }
                z[c] = v;
                mid[size_t(c) * W + m] = v;
            }
            float ref = pb[d];
            for (int c = 0; c < C; ++c) ref += pw[d * C + c] * z[c];
            const float got = out[d * W + m];
            e2 += double(got - ref) * (got - ref);
            r2 += double(ref) * ref;
            worst = std::max(worst, std::fabs(got - ref));
        }
    std::printf("C=%d W=%d K=%d D=%d rel=%.3e worst=%.3e\n", C, W, K, D,
                std::sqrt(e2 / std::max(r2, 1e-30)), worst);
    if (std::getenv("MID")) {
        const int groups = (C + 7) / 8;
        const int lane = 8;
        const int physical_width = (W + 3) / 4 * 4;
        const int mgroups = (C + lane - 1) / lane;
        std::vector<uint16_t> mh(size_t(mgroups) * physical_width * lane);
        const int n = rk_npu_dw_sep_f16_read_middle(op, mh.data(), mh.size());
        double me2 = 0, mr2 = 0;
        float mworst = 0;
        for (int c = 0; c < C; ++c)
            for (int m = 0; m < W; ++m) {
                float v = db[c];
                for (int t = 0; t < K; ++t) {
                    const int r = m + t - 1;
                    if (r >= 0 && r < W) v += dw[c * K + t] * input[c * W + r];
                }
                const int idx = (c / 8) * physical_width * 8 + m * 8 + c % 8;
                const float got = half_to_float(mh[size_t(idx)]);
                me2 += double(got - v) * (got - v);
                mr2 += double(v) * v;
                mworst = std::max(mworst, std::fabs(got - v));
            }
        std::printf("  middle lane=%d elems=%d rel=%.3e worst=%.3e\n", lane, n,
                    std::sqrt(me2 / std::max(mr2, 1e-30)), mworst);
        if (std::getenv("MIDCH")) {
            for (int c = 0; c < C; ++c) {
                double ce = 0, cr = 0;
                for (int m = 0; m < W; ++m) {
                    float v = db[c];
                    for (int t = 0; t < K; ++t) {
                        const int r = m + t - 1;
                        if (r >= 0 && r < W) v += dw[c * K + t] * input[c * W + r];
                    }
                    const int idx = (c / 8) * physical_width * 8 + m * 8 + c % 8;
                    const float got = half_to_float(mh[size_t(idx)]);
                    ce += double(got - v) * (got - v);
                    cr += double(v) * v;
                }
                std::printf("    c=%d rel=%.3e\n", c, std::sqrt(ce / std::max(cr, 1e-30)));
            }
        }
    }
    if (std::getenv("MAP")) {
        for (int d = 0; d < D; ++d) {
            int best = -1;
            double best_err = 1e30;
            for (int c = 0; c < C; ++c) {
                double err = 0;
                for (int m = 0; m < W; ++m) {
                    const double delta = double(out[d * W + m]) - mid[size_t(c) * W + m];
                    err += delta * delta;
                }
                if (err < best_err) { best_err = err; best = c; }
            }
            std::printf("  d=%d best_c=%d err=%.3e\n", d, best, std::sqrt(best_err / W));
        }
    }

    auto now = [] {
        struct timespec ts {};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
    };
    for (int i = 0; i < 10; ++i) rk_npu_dw_sep_f16_run(op, input.data(), out.data());
    const double t0 = now();
    for (int i = 0; i < 200; ++i) rk_npu_dw_sep_f16_run(op, input.data(), out.data());
    const double t1 = now();
    std::printf("  %.4f ms/call\n", (t1 - t0) / 200.0);

    rk_npu_dw_sep_f16_free(op);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    return std::isfinite(rel) && rel < 0.003 ? 0 : 5;
}
