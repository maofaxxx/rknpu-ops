/* RK3576 generic GDN API (rk_npu_gdn_*).
 *
 * The chunked planner is replaced by the scalar recurrence in
 * rk_npu_rk3576_gdn.cpp.  The public workspace/query contract is kept so the
 * existing callers and tests can run on RK3576.
 */
#include "rk_npu_gdn.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_internal.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace {
constexpr int HK = 16, HV = 32, D = 128;
constexpr size_t SS = size_t(D) * D;

int ceil_div(int a, int b) { return (a + b - 1) / b; }

int validate(const rk_npu_gdn_config* c) {
    if (!c || c->tokens < 1 || c->tokens > 2048 || c->key_heads != HK ||
        c->value_heads != HV || c->key_dim != D || c->value_dim != D ||
        c->cpu_threads < 1 || c->cpu_threads > 4 ||
        (c->chunk_size != 16 && c->chunk_size != 32 && c->chunk_size != 64 &&
         c->chunk_size != 128) ||
        (c->core_mask != 1 && c->core_mask != 2 && c->core_mask != 4 &&
         c->core_mask != 3 && c->core_mask != 7) ||
        !c->timeout_ms ||
        (c->precision != RK_NPU_GDN_TF32 &&
         c->precision != RK_NPU_GDN_COMPENSATED_TF32) ||
        (c->head_mapping != RK_NPU_GDN_HEAD_GROUPED &&
         c->head_mapping != RK_NPU_GDN_HEAD_INTERLEAVED))
        return RK_NPU_ERR_PARAM;
    const int products = c->precision == RK_NPU_GDN_COMPENSATED_TF32 ? 5 : 1;
    if (ceil_div(c->tokens, c->chunk_size) * HK * products > 4095)
        return RK_NPU_ERR_PARAM;
    return RK_NPU_OK;
}

struct Busy {
    std::atomic<bool>& flag;
    explicit Busy(std::atomic<bool>& f) : flag(f) {
        bool expected = false;
        if (!flag.compare_exchange_strong(expected, true)) return;
        locked = true;
    }
    ~Busy() { if (locked) flag.store(false, std::memory_order_release); }
    bool locked = false;
};

bool finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}
}  // namespace

struct rk_npu_gdn_workspace {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_gdn_config cfg{};
    std::atomic<bool> busy{false};
    ~rk_npu_gdn_workspace() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" void rk_npu_gdn_config_init(rk_npu_gdn_config* c, int tokens) {
    if (!c) return;
    *c = {tokens, HK, HV, D, D, 64, 4, 7, 6000,
          RK_NPU_GDN_TF32, RK_NPU_GDN_HEAD_GROUPED};
}

extern "C" int rk_npu_gdn_query(const rk_npu_gdn_config* c, rk_npu_gdn_sizes* s) {
    if (!s) return RK_NPU_ERR_PARAM;
    const int rc = validate(c);
    if (rc) return rc;
    *s = {};
    s->query_bytes = s->key_bytes = uint64_t(c->tokens) * HK * D * 4;
    s->value_bytes = s->output_bytes = uint64_t(c->tokens) * HV * D * 4;
    s->gate_bytes = s->beta_bytes = uint64_t(c->tokens) * HV * 4;
    s->state_bytes = uint64_t(HV) * SS * 4;
    s->projected_bytes = uint64_t(c->tokens) * (2 * HK + HV) * D * 4;
    s->conv_weight_bytes = uint64_t(2 * HK + HV) * D * 4 * 4;
    s->conv_history_bytes = uint64_t(2 * HK + HV) * D * 3 * 4;
    return RK_NPU_OK;
}

extern "C" int rk_npu_gdn_prepare(rk_npu_iommu_domain* d, const rk_npu_gdn_config* c,
                                  rk_npu_gdn_workspace** out) {
    if (!out) return RK_NPU_ERR_PARAM;
    *out = nullptr;
    const int rc = validate(c);
    if (rc) return rc;
    if (!d || !d->ctx) return RK_NPU_ERR_PARAM;
    try {
        auto w = std::make_unique<rk_npu_gdn_workspace>();
        w->domain = d;
        w->cfg = *c;
        rknpu2_matmul_open::detail::retain_domain(d);
        *out = w.release();
        return RK_NPU_OK;
    } catch (const std::bad_alloc&) {
        return RK_NPU_ERR_NOMEM;
    }
}

extern "C" void rk_npu_gdn_workspace_free(rk_npu_gdn_workspace* w) { delete w; }

namespace {
int execute(rk_npu_gdn_workspace* w, const float* q, const float* k, const float* v,
            const float* projected, uint64_t stride, const float* weights,
            const float* history, const float* g, const float* beta, const float* state,
            float* output, float* final_state, float* final_history,
            rk_npu_gdn_timings* timings) {
    if (timings) *timings = {};
    if (!w || !g || !beta || !state || !output || !final_state) return RK_NPU_ERR_PARAM;
    const size_t gates = size_t(w->cfg.tokens) * HV;
    if (!finite(g, gates) || !finite(beta, gates)) return RK_NPU_ERR_PARAM;
    for (size_t i = 0; i < gates; ++i)
        if (!(g[i] <= 0.0f) || !(beta[i] >= 0.0f && beta[i] <= 1.0f))
            return RK_NPU_ERR_PARAM;
    Busy busy(w->busy);
    if (!busy.locked) return RK_NPU_ERR_BUSY;

    rk_npu_rk3562_gdn_config sc{};
    sc.tokens = w->cfg.tokens;
    sc.key_heads = w->cfg.key_heads;
    sc.value_heads = w->cfg.value_heads;
    sc.key_dim = w->cfg.key_dim;
    sc.value_dim = w->cfg.value_dim;
    sc.precision = w->cfg.precision;
    sc.head_mapping = w->cfg.head_mapping;

    const auto begin = std::chrono::steady_clock::now();
    int rc;
    if (projected) {
        rc = rk_npu_rk3562_gdn_projected(w->domain, &sc, projected, size_t(stride),
                                         weights, history, g, beta, state, output,
                                         final_state, final_history);
    } else {
        if (!q || !k || !v) return RK_NPU_ERR_PARAM;
        rc = rk_npu_rk3562_gdn(w->domain, &sc, q, k, v, g, beta, state, output,
                               final_state);
    }
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - begin).count();
    if (rc) return rc;
    if (timings) {
        timings->total_us = us;
        timings->hardware_us = us;
    }
    return RK_NPU_OK;
}
}  // namespace

extern "C" int rk_npu_gdn_run(rk_npu_gdn_workspace* w, const float* q, const float* k,
                              const float* v, const float* g, const float* beta,
                              const float* state, float* output, float* final_state,
                              rk_npu_gdn_timings* timings) {
    return execute(w, q, k, v, nullptr, 0, nullptr, nullptr, g, beta, state, output,
                   final_state, nullptr, timings);
}

extern "C" int rk_npu_gdn_run_projected_strided(
    rk_npu_gdn_workspace* w, const float* projected, uint64_t stride,
    const float* weights, const float* history, const float* g, const float* beta,
    const float* state, float* output, float* final_state, float* final_history,
    rk_npu_gdn_timings* timings) {
    if (!w || !projected || !weights || !history || !final_history)
        return RK_NPU_ERR_PARAM;
    const uint64_t channels = uint64_t(2 * HK + HV) * D;
    if (stride < channels ||
        stride > (SIZE_MAX / sizeof(float) - channels) / uint64_t(w->cfg.tokens))
        return RK_NPU_ERR_PARAM;
    return execute(w, nullptr, nullptr, nullptr, projected, stride, weights, history,
                   g, beta, state, output, final_state, final_history, timings);
}

extern "C" int rk_npu_gdn_run_projected(
    rk_npu_gdn_workspace* w, const float* projected, const float* weights,
    const float* history, const float* g, const float* beta, const float* state,
    float* output, float* final_state, float* final_history,
    rk_npu_gdn_timings* timings) {
    return rk_npu_gdn_run_projected_strided(
        w, projected, uint64_t(2 * HK + HV) * D, weights, history, g, beta, state,
        output, final_state, final_history, timings);
}
