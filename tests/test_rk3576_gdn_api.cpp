#include "rk_npu_gdn.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_common.h"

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

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    rk_npu_gdn_config c;
    rk_npu_gdn_config_init(&c, 128);
    rk_npu_gdn_sizes sizes{};
    int rc = rk_npu_gdn_query(&c, &sizes);
    const bool meta = rc == 0 && sizes.state_bytes == 2097152 &&
                      sizes.projected_bytes == 128ull * 8192 * 4 &&
                      sizes.conv_history_bytes == 8192ull * 3 * 4;

    const int T = 7, HK = 16, HV = 32, D = 128;
    const size_t qk = size_t(HK) * D, vo = size_t(HV) * D;
    std::vector<float> q(qk * T), k(qk * T), v(vo * T), g(size_t(HV) * T),
        beta(g.size()), state(size_t(HV) * D * D), out(vo * T), out2(out.size()),
        state2(state.size()), state3(state.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float(int((i * 17 + 3) % 31) - 15) * 0.002f;
        k[i] = float(int((i * 19 + 5) % 29) - 14) * 0.002f;
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int((i * 23 + 7) % 37) - 18) * 0.01f;
    for (size_t i = 0; i < state.size(); ++i)
        state[i] = float(int((i * 29 + 11) % 41) - 20) * 0.0001f;
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = -0.01f * float(int(i % 13) + 1);
        beta[i] = 0.2f + 0.01f * float(i % 61);
    }

    rk_npu_gdn_config small = c;
    small.tokens = T;
    rk_npu_gdn_workspace* w = nullptr;
    rc |= rk_npu_gdn_prepare(dom, &small, &w);
    rk_npu_gdn_timings timing{};
    rc |= rk_npu_gdn_run(w, q.data(), k.data(), v.data(), g.data(), beta.data(),
                         state.data(), out.data(), state2.data(), &timing);

    rk_npu_rk3562_gdn_config sc{};
    sc.tokens = T; sc.key_heads = HK; sc.value_heads = HV;
    sc.key_dim = D; sc.value_dim = D; sc.precision = RK_NPU_GDN_TF32;
    sc.head_mapping = RK_NPU_GDN_HEAD_GROUPED;
    rc |= rk_npu_rk3562_gdn(dom, &sc, q.data(), k.data(), v.data(), g.data(),
                            beta.data(), state.data(), out2.data(), state3.data());
    const double eo = max_error(out, out2);
    const double es = max_error(state2, state3);
    const bool api = rc == 0 && eo < 1e-6 && es < 1e-6 && timing.hardware_us > 0;

    /* Projected entry: 2 tokens, fixed 8192-channel projected rows. */
    const int PT = 2;
    const size_t channels = size_t(2 * HK + HV) * D;
    std::vector<float> projected(size_t(PT) * channels), weights(channels * 4),
        history(channels * 3), pout(size_t(PT) * vo), pstate(state.size()),
        phist(history.size()), pout2(pout.size()), pstate2(state.size()),
        phist2(history.size());
    for (size_t i = 0; i < projected.size(); ++i)
        projected[i] = float(int((i * 13 + 5) % 31) - 15) * 0.01f;
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = float(int((i * 7 + 3) % 17) - 8) * 0.02f;
    for (size_t i = 0; i < history.size(); ++i)
        history[i] = float(int((i * 11 + 1) % 19) - 9) * 0.01f;
    rk_npu_gdn_config pc = c;
    pc.tokens = PT;
    rk_npu_gdn_workspace* pw = nullptr;
    rc |= rk_npu_gdn_prepare(dom, &pc, &pw);
    rc |= rk_npu_gdn_run_projected(pw, projected.data(), weights.data(), history.data(),
                                   g.data(), beta.data(), state.data(), pout.data(),
                                   pstate.data(), phist.data(), nullptr);
    sc.tokens = PT;
    rc |= rk_npu_rk3562_gdn_projected(dom, &sc, projected.data(), channels,
                                      weights.data(), history.data(), g.data(),
                                      beta.data(), state.data(), pout2.data(),
                                      pstate2.data(), phist2.data());
    const double po = max_error(pout, pout2);
    const double ps = max_error(pstate, pstate2);
    const double ph = max_error(phist, phist2);
    const bool projected_ok = po < 1e-6 && ps < 1e-6 && ph < 1e-6;

    const bool pass = meta && api && projected_ok;
    std::printf("gdn api meta=%d run=%.3g/%.3g projected=%.3g/%.3g/%.3g %s\n",
                int(meta), eo, es, po, ps, ph, pass ? "PASS" : "FAIL");
    rk_npu_gdn_workspace_free(pw);
    rk_npu_gdn_workspace_free(w);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass ? 0 : 1;
}
