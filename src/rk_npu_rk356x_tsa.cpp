#include "rk_npu_rk3562.h"
#include "rk_npu_matmul_f16.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

struct rk_npu_tsa_f16_plan {
    rk_npu_iommu_domain* domain;
    rk_npu_tsa_f16_config cfg;
    rk_npu_rk3562_gemm_plan* qk = nullptr;
    std::vector<rk_npu_matmul_f16_device_plan*> pv;
    std::vector<uint16_t> v, keys, probabilities;
    std::vector<float> scores;
    std::atomic<bool> v_ready{false};

    ~rk_npu_tsa_f16_plan() {
        rk_npu_rk3562_gemm_plan_free(qk);
        for (auto* plan : pv) rk_npu_matmul_f16_device_plan_free(plan);
    }
};

extern "C" rk_npu_tsa_f16_plan* rk_npu_tsa_f16_plan_create(
    rk_npu_iommu_domain* domain, const rk_npu_tsa_f16_config* cfg) {
    if (!domain || !cfg || cfg->heads <= 0 || cfg->time <= 0 || cfg->time > 256 ||
        cfg->qk_dim <= 0 || cfg->v_dim <= 0 || cfg->use_lut ||
        (cfg->kv_heads && cfg->kv_heads != cfg->heads) ||
        int64_t(cfg->heads) * cfg->time > INT32_MAX)
        return nullptr;
    try {
        auto p = std::make_unique<rk_npu_tsa_f16_plan>();
        p->domain = domain;
        p->cfg = *cfg;
        const int t = cfg->time;
        p->keys.resize(size_t(t) * cfg->qk_dim);
        p->scores.resize(size_t(t) * t);
        p->probabilities.resize(size_t(t) * t);
        p->v.resize(size_t(t) * cfg->heads * cfg->v_dim);
        p->pv.resize(cfg->heads);
        rk_npu_rk3562_gemm_config qk{};
        qk.M = qk.N = t;
        qk.K = cfg->qk_dim;
        qk.core_mask = 1;
        p->qk = rk_npu_rk3562_gemm_plan_create_ex(domain, &qk);
        if (!p->qk) return nullptr;
        const rk_npu_matmul_f16_epilogue epilogue{};
        for (auto*& pv : p->pv) {
            pv = rk_npu_matmul_f16_device_plan_create(domain, t, cfg->v_dim, t, &epilogue);
            if (!pv) return nullptr;
        }
        return p.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void rk_npu_tsa_f16_plan_free(rk_npu_tsa_f16_plan* p) { delete p; }

extern "C" int rk_npu_tsa_f16_plan_sync_v(rk_npu_tsa_f16_plan* p) {
    if (!p) return RK_NPU_ERR_PARAM;
    p->v_ready = false;
    const size_t span = size_t(p->cfg.time) * p->cfg.v_dim;
    for (int h = 0; h < p->cfg.heads; ++h) {
        const int rc = rk_npu_matmul_f16_device_plan_pack_b(p->pv[h], p->v.data() + h * span);
        if (rc) return rc;
    }
    p->v_ready = true;
    return RK_NPU_OK;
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
    const float scale = p->cfg.softmax_scale > 0 ? p->cfg.softmax_scale : 1.f / std::sqrt(float(d));
    const size_t out_span = size_t(t) * p->cfg.v_dim;
    for (int h = 0; h < p->cfg.heads; ++h) {
        const size_t offset = size_t(h) * t * d;
        for (int i = 0; i < t; ++i)
            for (int j = 0; j < d; ++j)
                p->keys[size_t(j) * t + i] = k[offset + size_t(i) * d + j];
        int rc = rk_npu_rk3562_gemm_plan_pack_b(p->qk, p->keys.data());
        if (!rc) rc = rk_npu_rk3562_gemm_plan_run(p->qk, t, q + offset, p->scores.data());
        if (rc) return rc;
        for (int i = 0; i < t; ++i) {
            float* row = p->scores.data() + size_t(i) * t;
            const float max_score = *std::max_element(row, row + t);
            float sum = 0;
            for (int j = 0; j < t; ++j) {
                row[j] = std::exp((row[j] - max_score) * scale);
                sum += row[j];
            }
            for (int j = 0; j < t; ++j)
                p->probabilities[size_t(i) * t + j] = float_to_half(row[j] / sum);
        }
        auto* pv = p->pv[h];
        rc = rk_npu_matmul_f16_device_plan_run_host_a(pv, t, p->probabilities.data(), nullptr);
        if (rc) return rc;
        const auto* result = rk_npu_matmul_f16_device_plan_output_mem(pv);
        rc = rk_npu_mem_sync(p->domain->ctx, result, RK_NPU_SYNC_FROM_DEVICE);
        if (rc) return rc;
        std::copy_n(static_cast<const uint16_t*>(result->vaddr), out_span, out + h * out_span);
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_tsa_f16_plan_run(
    rk_npu_tsa_f16_plan* p, const uint16_t* q, const uint16_t* k,
    const uint16_t* v, uint16_t* out) {
    const int rc = rk_npu_tsa_f16_plan_write_v_h(p, v, 0);
    return rc ? rc : rk_npu_tsa_f16_plan_run_prepacked(p, q, k, out);
}

// RK356x plans own their output allocations.
extern "C" void rk_npu_set_share_c(int) {}
