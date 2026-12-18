#include "rk_npu_common.h"
#include "rk_npu_rk3562.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static double max_error(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i)
        e = std::max(e, std::fabs(double(a[i]) - b[i]));
    return e;
}

static void reference(const rk_npu_rk3562_gdn_config& c,
                      const std::vector<float>& q, const std::vector<float>& k,
                      const std::vector<float>& v, const std::vector<float>& g,
                      const std::vector<float>& beta, const std::vector<float>& init,
                      std::vector<float>& out, std::vector<float>& final_state) {
    const int HK = c.key_heads, HV = c.value_heads, D = c.key_dim;
    const size_t qk = size_t(HK) * D, vo = size_t(HV) * D;
    std::vector<double> state(init.begin(), init.end());
    out.assign(size_t(c.tokens) * vo, 0.0f);
    final_state.assign(state.size(), 0.0f);
    for (int t = 0; t < c.tokens; ++t) {
        for (int h = 0; h < HV; ++h) {
            const int kh = c.head_mapping == RK_NPU_GDN_HEAD_GROUPED
                ? h / (HV / HK) : h % HK;
            const float* key = k.data() + size_t(t) * qk + size_t(kh) * D;
            const float* query = q.data() + size_t(t) * qk + size_t(kh) * D;
            double cross = 0;
            for (int d = 0; d < D; ++d) cross += double(key[d]) * query[d];
            const double decay = std::exp(double(g[size_t(t) * HV + h]));
            for (int ch = 0; ch < D; ++ch) {
                double* row = state.data() + (size_t(h) * D + ch) * D;
                double prediction = 0;
                for (int d = 0; d < D; ++d) { row[d] *= decay; prediction += row[d] * key[d]; }
                const double delta = (v[(size_t(t) * HV + h) * D + ch] - prediction) *
                                     beta[size_t(t) * HV + h];
                double acc = 0;
                for (int d = 0; d < D; ++d) {
                    row[d] += delta * key[d];
                    acc += row[d] * query[d];
                }
                out[(size_t(t) * HV + h) * D + ch] = float(acc / std::sqrt(double(D)));
            }
        }
    }
    for (size_t i = 0; i < state.size(); ++i) final_state[i] = float(state[i]);
}

static bool run_case(rk_npu_iommu_domain* dom, int tokens, int HK, int HV, int D,
                     rk_npu_gdn_precision precision, rk_npu_gdn_head_mapping mapping) {
    const size_t qk = size_t(HK) * D, vo = size_t(HV) * D;
    std::vector<float> q(qk * tokens), k(qk * tokens), v(vo * tokens),
        g(size_t(HV) * tokens), beta(g.size()), init(vo * D), out(size_t(tokens) * vo),
        state(size_t(HV) * D * D), out2(out.size()), state2(state.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float(int((i * 17 + 3) % 31) - 15) * 0.004f;
        k[i] = float(int((i * 19 + 5) % 29) - 14) * 0.004f;
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int((i * 23 + 7) % 37) - 18) * 0.01f;
    for (size_t i = 0; i < init.size(); ++i) init[i] = float(int((i * 29 + 11) % 41) - 20) * 0.0001f;
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = -0.01f * float(int(i % 13) + 1);
        beta[i] = 0.2f + 0.01f * float(i % 61);
    }
    rk_npu_rk3562_gdn_config c{};
    c.tokens = tokens; c.key_heads = HK; c.value_heads = HV;
    c.key_dim = D; c.value_dim = D; c.precision = precision; c.head_mapping = mapping;
    const int rc = rk_npu_rk3562_gdn(dom, &c, q.data(), k.data(), v.data(), g.data(),
                                     beta.data(), init.data(), out.data(), state.data());
    std::vector<float> ref_out, ref_state;
    reference(c, q, k, v, g, beta, init, ref_out, ref_state);
    const double eo = max_error(out, ref_out);
    const double es = max_error(state, ref_state);
    /* Second call with the produced state must be stable and repeatable. */
    const int rc2 = rk_npu_rk3562_gdn(dom, &c, q.data(), k.data(), v.data(), g.data(),
                                      beta.data(), state.data(), out2.data(), state2.data());
    const bool pass = rc == 0 && rc2 == 0 && eo < 2e-3 && es < 2e-3;
    std::printf("gdn T=%d HK=%d HV=%d D=%d prec=%d map=%d out=%.3g state=%.3g %s\n",
                tokens, HK, HV, D, int(precision), int(mapping), eo, es,
                pass ? "PASS" : "FAIL");
    return pass;
}

static bool run_projected(rk_npu_iommu_domain* dom) {
    const int T = 5, HK = 2, HV = 4, D = 8;
    const size_t qk = size_t(HK) * D, vo = size_t(HV) * D, channels = 2 * qk + vo;
    std::vector<float> projected(size_t(T) * channels), weights(channels * 4),
        history(channels * 3);
    for (size_t i = 0; i < projected.size(); ++i)
        projected[i] = float(int((i * 13 + 5) % 31) - 15) * 0.01f;
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = float(int((i * 7 + 3) % 17) - 8) * 0.02f;
    for (size_t i = 0; i < history.size(); ++i)
        history[i] = float(int((i * 11 + 1) % 19) - 9) * 0.01f;
    std::vector<float> g(size_t(HV) * T), beta(g.size()), init(vo * D), out(size_t(T) * vo),
        state(init.size()), final_history(history.size());
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = -0.01f * float(int(i % 7) + 1);
        beta[i] = 0.3f + 0.01f * float(i % 41);
    }
    for (size_t i = 0; i < init.size(); ++i)
        init[i] = float(int((i * 17 + 9) % 23) - 11) * 0.0001f;
    rk_npu_rk3562_gdn_config c{};
    c.tokens = T; c.key_heads = HK; c.value_heads = HV; c.key_dim = D; c.value_dim = D;
    c.precision = RK_NPU_GDN_TF32; c.head_mapping = RK_NPU_GDN_HEAD_GROUPED;
    const int rc = rk_npu_rk3562_gdn_projected(
        dom, &c, projected.data(), channels, weights.data(), history.data(), g.data(),
        beta.data(), init.data(), out.data(), state.data(), final_history.data());

    std::vector<float> q(qk * T), k(qk * T), v(vo * T), conv(channels);
    for (int t = 0; t < T; ++t) {
        for (size_t ch = 0; ch < channels; ++ch) {
            float sum = 0;
            for (int tap = 0; tap < 4; ++tap) {
                const int token = t + tap - 3;
                const float x = token < 0 ? history[3 * ch + (token + 3)]
                                          : projected[size_t(token) * channels + ch];
                sum += weights[4 * ch + tap] * x;
            }
            conv[ch] = sum / (1.0f + std::exp(-sum));
        }
        for (int h = 0; h < HK; ++h) {
            for (int kind = 0; kind < 2; ++kind) {
                const float* from = conv.data() + size_t(h) * D + kind * qk;
                double sq = 0;
                for (int d = 0; d < D; ++d) sq += double(from[d]) * from[d];
                const float f = float(1.0 / std::sqrt(sq + 1e-6));
                float* dst = (kind ? k : q).data() + size_t(t) * qk + size_t(h) * D;
                for (int d = 0; d < D; ++d) dst[d] = from[d] * f;
            }
        }
        std::copy_n(conv.data() + 2 * qk, vo, v.data() + size_t(t) * vo);
    }
    std::vector<float> ref_out, ref_state;
    reference(c, q, k, v, g, beta, init, ref_out, ref_state);
    std::vector<float> ref_history(history.size());
    for (size_t ch = 0; ch < channels; ++ch)
        for (int h = 0; h < 3; ++h) {
            const int t = T - 3 + h;
            ref_history[3 * ch + h] = t < 0 ? history[3 * ch + (t + 3)]
                                            : projected[size_t(t) * channels + ch];
        }
    const double eo = max_error(out, ref_out);
    const double es = max_error(state, ref_state);
    const double eh = max_error(final_history, ref_history);
    const bool pass = rc == 0 && eo < 2e-3 && es < 2e-3 && eh < 1e-6;
    std::printf("gdn projected T=%d out=%.3g state=%.3g hist=%.3g %s\n",
                T, eo, es, eh, pass ? "PASS" : "FAIL");
    return pass;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }
    bool ok = true;
    ok &= run_case(dom, 4, 2, 4, 16, RK_NPU_GDN_TF32, RK_NPU_GDN_HEAD_GROUPED);
    ok &= run_case(dom, 4, 2, 4, 16, RK_NPU_GDN_COMPENSATED_TF32, RK_NPU_GDN_HEAD_GROUPED);
    ok &= run_case(dom, 2, 4, 8, 32, RK_NPU_GDN_TF32, RK_NPU_GDN_HEAD_INTERLEAVED);
    ok &= run_case(dom, 1, 2, 4, 16, RK_NPU_GDN_COMPENSATED_TF32, RK_NPU_GDN_HEAD_GROUPED);
    ok &= run_projected(dom);
    std::printf("%s\n", ok ? "ALL PASS" : "FAILURES");
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return ok ? 0 : 1;
}
