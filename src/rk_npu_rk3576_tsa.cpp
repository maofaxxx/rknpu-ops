/* RK3576 fused temporal self-attention (FATTN/TSA).
 *
 * QK and PV run through the RK3576 FP16 GEMM; softmax and the V cache stay on
 * the host for this first functional port.  The public API matches the
 * RK3562/RK356x rk_npu_tsa_f16_plan used by the TSE path.
 */
#include "rk_npu_rk3562.h"
#include "rk_npu_rk3576.h"
#include "rk_npu_rk3576_lut.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

int lut_exp_float(rk_npu_iommu_domain* domain, const float* in, float* out, size_t n) {
    constexpr size_t kBlock = 128 * 128;
    std::vector<uint16_t> hi, ho;
    for (size_t first = 0; first < n; first += kBlock) {
        const size_t count = std::min(kBlock, n - first);
        hi.resize(count);
        ho.resize(count);
        for (size_t i = 0; i < count; ++i) hi[i] = float_to_half(in[first + i]);
        const int rc = rk_npu_rk3576_lut_exp_f16_host(domain, hi.data(), ho.data(), int(count));
        if (rc) return rc;
        for (size_t i = 0; i < count; ++i) out[first + i] = half_to_float(ho[i]);
    }
    return RK_NPU_OK;
}

int retain_domain(rk_npu_iommu_domain* domain) {
    rknpu2_matmul_open::detail::retain_domain(domain);
    return RK_NPU_OK;
}
}  // namespace

struct rk_npu_tsa_f16_plan {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_tsa_f16_config cfg{};
    std::vector<uint16_t> v;           /* [heads*time][v_dim] */
    std::vector<uint16_t> keys;        /* [qk_dim][time] per head */
    std::vector<uint16_t> probabilities; /* [time][time] */
    std::vector<float> scores;         /* [time][time] */
    std::atomic<bool> v_ready{false};

    ~rk_npu_tsa_f16_plan() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" rk_npu_tsa_f16_plan* rk_npu_tsa_f16_plan_create(
    rk_npu_iommu_domain* domain, const rk_npu_tsa_f16_config* cfg) {
    if (!domain || !cfg || cfg->heads <= 0 || cfg->time <= 0 || cfg->time > 256 ||
        cfg->qk_dim <= 0 || cfg->v_dim <= 0 ||
        (cfg->kv_heads && cfg->kv_heads != cfg->heads) ||
        int64_t(cfg->heads) * cfg->time > INT32_MAX)
        return nullptr;
    try {
        auto p = std::make_unique<rk_npu_tsa_f16_plan>();
        p->domain = domain;
        p->cfg = *cfg;
        retain_domain(domain);
        const int t = cfg->time;
        p->keys.resize(size_t(t) * cfg->qk_dim);
        p->scores.resize(size_t(t) * t);
        p->probabilities.resize(size_t(t) * t);
        p->v.resize(size_t(t) * cfg->heads * cfg->v_dim);
        p->v_ready = false;
        return p.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void rk_npu_tsa_f16_plan_free(rk_npu_tsa_f16_plan* p) { delete p; }

extern "C" const rk_npu_mem* rk_npu_tsa_f16_plan_v_mem(const rk_npu_tsa_f16_plan*) {
    return nullptr;
}

extern "C" int rk_npu_tsa_f16_plan_sync_v(rk_npu_tsa_f16_plan* p) {
    if (!p) return RK_NPU_ERR_PARAM;
    p->v_ready = true;
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_write_v_f32(rk_npu_tsa_f16_plan* p, const float* v) {
    if (!p || !v) return RK_NPU_ERR_PARAM;
    const size_t n = p->v.size();
    for (size_t i = 0; i < n; ++i) p->v[i] = float_to_half(v[i]);
    return rk_npu_tsa_f16_plan_sync_v(p);
}

extern "C" int rk_npu_tsa_f16_plan_write_v_h(
    rk_npu_tsa_f16_plan* p, const uint16_t* v, int stride) {
    if (!p || !v) return RK_NPU_ERR_PARAM;
    const int width = p->cfg.v_dim;
    if (!stride) stride = width;
    if (stride < width) return RK_NPU_ERR_PARAM;
    const int rows = p->cfg.heads * p->cfg.time;
    for (int i = 0; i < rows; ++i)
        std::copy_n(v + size_t(i) * stride, width, p->v.data() + size_t(i) * width);
    return rk_npu_tsa_f16_plan_sync_v(p);
}

extern "C" int rk_npu_tsa_f16_plan_write_v_block(
    rk_npu_tsa_f16_plan* p, const uint16_t* rows, int stride, int block) {
    if (!p || !rows || block < 0 || stride < p->cfg.v_dim)
        return RK_NPU_ERR_PARAM;
    const int total = p->cfg.heads * p->cfg.time;
    const size_t first = size_t(block) * 32;
    if (first >= size_t(total)) return RK_NPU_ERR_PARAM;
    p->v_ready = false;
    for (size_t i = 0; i < std::min<size_t>(32, total - first); ++i)
        std::copy_n(rows + i * stride, p->cfg.v_dim,
                    p->v.data() + (first + i) * p->cfg.v_dim);
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_run_prepacked(
    rk_npu_tsa_f16_plan* p, const uint16_t* q, const uint16_t* k, uint16_t* out) {
    if (!p || !p->v_ready || !q || !k || !out) return RK_NPU_ERR_PARAM;
    const int t = p->cfg.time;
    const int d = p->cfg.qk_dim;
    const int dv = p->cfg.v_dim;
    const float scale = p->cfg.softmax_scale > 0 ? p->cfg.softmax_scale
                                                 : 1.f / std::sqrt(float(d));
    const size_t out_span = size_t(t) * dv;
    std::vector<float> out_f32(size_t(t) * dv);
    for (int h = 0; h < p->cfg.heads; ++h) {
        const size_t offset = size_t(h) * t * d;
        for (int i = 0; i < t; ++i)
            for (int j = 0; j < d; ++j)
                p->keys[size_t(j) * t + i] = k[offset + size_t(i) * d + j];

        int rc = rk_npu_rk3576_f16f16f32(
            p->domain, t, t, d, q + offset, p->keys.data(), p->scores.data());
        if (rc) return rc;

        std::vector<float> lut_x(size_t(t) * t), lut_y(size_t(t) * t);
        for (int i = 0; i < t; ++i) {
            float* row = p->scores.data() + size_t(i) * t;
            const float max_score = *std::max_element(row, row + t);
            for (int j = 0; j < t; ++j) {
                float x = (row[j] - max_score) * scale;
                lut_x[size_t(i) * t + j] = x < -16.0f ? -16.0f : x;
            }
        }
        {
            const int lrc = lut_exp_float(p->domain, lut_x.data(), lut_y.data(),
                                          size_t(t) * t);
            if (lrc) return lrc;
        }
        for (int i = 0; i < t; ++i) {
            const float* ly = lut_y.data() + size_t(i) * t;
            float sum = 0;
            for (int j = 0; j < t; ++j) sum += ly[j];
            const float inv = sum > 0 ? 1.0f / sum : 0.0f;
            for (int j = 0; j < t; ++j)
                p->probabilities[size_t(i) * t + j] = float_to_half(ly[j] * inv);
        }

        rc = rk_npu_rk3576_f16f16f32(
            p->domain, t, dv, t, p->probabilities.data(),
            p->v.data() + size_t(h) * t * dv, out_f32.data());
        if (rc) return rc;
        for (size_t i = 0; i < out_f32.size(); ++i)
            out[h * out_span + i] = float_to_half(out_f32[i]);
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_run(
    rk_npu_tsa_f16_plan* p, const uint16_t* q, const uint16_t* k,
    const uint16_t* v, uint16_t* out) {
    if (!p || !v) return RK_NPU_ERR_PARAM;
    const int rc = rk_npu_tsa_f16_plan_write_v_h(p, v, 0);
    return rc ? rc : rk_npu_tsa_f16_plan_run_prepacked(p, q, k, out);
}

extern "C" int rk_npu_tsa_f16_plan_run_device(
    rk_npu_tsa_f16_plan* p, const uint16_t* q, const uint16_t* k) {
    (void)p;
    (void)q;
    (void)k;
    /* This first RK3576 port keeps the PV result on the host. */
    return RK_NPU_ERR_PARAM;
}

extern "C" const rk_npu_mem* rk_npu_tsa_f16_plan_output_mem(
    const rk_npu_tsa_f16_plan*) {
    return nullptr;
}
