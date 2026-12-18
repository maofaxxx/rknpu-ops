#include "rk_npu_common.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;
using Clock = std::chrono::steady_clock;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    const int H = 28, T = 128, D = 64;
    std::vector<float> qf(size_t(H) * T * D), kf(qf.size()), vf(qf.size());
    for (size_t i = 0; i < qf.size(); ++i) {
        qf[i] = std::sin(float(i) * 0.013f) * 0.5f;
        kf[i] = std::cos(float(i) * 0.017f) * 0.5f;
        vf[i] = std::sin(float(i) * 0.019f) * 0.5f;
    }
    std::vector<uint16_t> q(size_t(H) * T * D), k(q.size()), v(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float_to_half(qf[i]);
        k[i] = float_to_half(kf[i]);
        v[i] = float_to_half(vf[i]);
    }

    rk_npu_tsa_f16_config cfg{};
    cfg.heads = H;
    cfg.time = T;
    cfg.qk_dim = D;
    cfg.v_dim = D;
    cfg.use_lut = 0;
    cfg.kv_heads = 0;
    cfg.core_mask = 1;
    auto* plan = rk_npu_tsa_f16_plan_create(dom, &cfg);
    if (!plan) { std::printf("plan create failed\n"); return 3; }

    std::vector<uint16_t> out(q.size());
    const double t0 = now_ms();
    const int rc = rk_npu_tsa_f16_plan_run(plan, q.data(), k.data(), v.data(), out.data());
    const double ms = now_ms() - t0;
    if (rc) { std::printf("run rc=%d\n", rc); return 4; }

    double e2 = 0, r2 = 0, mx = 0;
    const float inv = 1.0f / std::sqrt(float(D));
    std::vector<float> scores(size_t(T) * T), probs(size_t(T) * T), ref(size_t(T) * D);
    for (int h = 0; h < H; ++h) {
        const float* qh = qf.data() + size_t(h) * T * D;
        const float* kh = kf.data() + size_t(h) * T * D;
        const float* vh = vf.data() + size_t(h) * T * D;
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < T; ++j) {
                float s = 0;
                for (int c = 0; c < D; ++c) s += qh[size_t(i) * D + c] * kh[size_t(j) * D + c];
                scores[size_t(i) * T + j] = s;
            }
        for (int i = 0; i < T; ++i) {
            float m = -1e30f;
            for (int j = 0; j < T; ++j) m = std::max(m, scores[size_t(i) * T + j]);
            float sum = 0;
            for (int j = 0; j < T; ++j) {
                probs[size_t(i) * T + j] = std::exp((scores[size_t(i) * T + j] - m) * inv);
                sum += probs[size_t(i) * T + j];
            }
            for (int j = 0; j < T; ++j) probs[size_t(i) * T + j] /= sum;
        }
        for (int i = 0; i < T; ++i)
            for (int d = 0; d < D; ++d) {
                double x = 0;
                for (int j = 0; j < T; ++j) x += double(probs[size_t(i) * T + j]) * vh[size_t(j) * D + d];
                ref[size_t(i) * D + d] = float(x);
            }
        for (int i = 0; i < T; ++i)
            for (int d = 0; d < D; ++d) {
                const double got = half_to_float(out[size_t(h) * T * D + size_t(i) * D + d]);
                const double want = ref[size_t(i) * D + d];
                e2 += (got - want) * (got - want);
                r2 += want * want;
                mx = std::max(mx, std::fabs(got - want));
            }
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    const bool pass = rel < 0.01 && mx < 1e-2;

    /* Same V cache through the f32 upload path and prepacked run. */
    std::vector<uint16_t> out2(q.size());
    int rc2 = rk_npu_tsa_f16_plan_write_v_f32(plan, vf.data());
    if (!rc2) rc2 = rk_npu_tsa_f16_plan_run_prepacked(plan, q.data(), k.data(), out2.data());
    int same = rc2 == 0;
    if (same)
        for (size_t i = 0; i < out.size(); ++i)
            if (out[i] != out2[i]) { same = 0; break; }

    std::printf("rk3576 fattn %d heads: %.3f ms/head rel_rms=%.6g max_abs=%.4g %s (v_f32=%s)\n",
                H, ms / H, rel, mx, pass ? "PASS" : "FAIL", same ? "bit-identical" : "DIFF");
    rk_npu_tsa_f16_plan_free(plan);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass && same ? 0 : 1;
}
