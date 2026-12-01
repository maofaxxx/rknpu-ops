#include "rk_npu_gemm_epilogue_f16.h"
#include "rk_npu_fast_math.h"
#include "rk_npu_half_bits.h"

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#include "rk_npu_rk3562.h"
#else
#include "rk_npu_mm.h"
#endif

#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::half_to_float;

namespace {

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
rk_npu_rk3562_gemm_plan* make_plan(rk_npu_iommu_domain* domain, int M, int N, int K) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M;
    cfg.N = N;
    cfg.K = K;
    cfg.core_mask = 1;
    cfg.dynamic_b = 0;
    if (N >= 256 && K % 32 == 0) {
        cfg.wide = 1;  /* full-N/full-K vendor-style schedule */
    } else {
        cfg.tile_m = std::max(16, std::min(256, (M + 15) / 16 * 16));
        cfg.tile_n = std::max(8, std::min(256, (N + 7) / 8 * 8));
        cfg.wide = -1;
    }
    return rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
}
#else
struct MmSlot {
    rk_npu_mm_plan* plan = nullptr;
    rk_npu_mm_packed_b* packed_b = nullptr;
    rk_npu_mm_workspace* ws = nullptr;
};

bool make_slot(rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* b,
               MmSlot& slot) {
    rk_npu_mm_desc desc;
    rk_npu_mm_desc_init(&desc, M, N, K, 1);
    rk_npu_mm_options opt;
    rk_npu_mm_options_init(&opt);
    opt.allowed_npu_core_mask = 7;
    if (rk_npu_mm_plan_create(&desc, &opt, &slot.plan)) return false;
    if (rk_npu_mm_packed_b_create(domain, slot.plan, b, uint64_t(K) * N * 2, &slot.packed_b))
        return false;
    if (rk_npu_mm_workspace_create(domain, slot.plan, RK_NPU_MM_HOST_PACKED_B, &slot.ws))
        return false;
    return true;
}

void free_slot(MmSlot& slot) {
    if (slot.ws) rk_npu_mm_workspace_free(slot.ws);
    if (slot.packed_b) rk_npu_mm_packed_b_free(slot.packed_b);
    if (slot.plan) rk_npu_mm_plan_free(slot.plan);
    slot = MmSlot{};
}
#endif

#ifdef RK_NPU_SOC_RK356X
// The RK356x fixed-tile GEMM plan accepts at most 256 output columns.
constexpr int kRk356xColumnTile = 256;
#endif

inline float activate(rk_npu_gemm_act act, float v, float slope) {
    switch (act) {
    case RK_NPU_GEMM_ACT_RELU: return v > 0.0f ? v : 0.0f;
    case RK_NPU_GEMM_ACT_SIGMOID:
        return rknpu2_matmul_open::fastmath::sigmoid_approx(v);
    case RK_NPU_GEMM_ACT_PRELU: return v >= 0.0f ? v : v * slope;
    case RK_NPU_GEMM_ACT_GELU:
        return 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f));
    default: return v;
    }
}

}  // namespace

struct rk_npu_gemm_epilogue_f16 {
    rk_npu_gemm_epilogue_config cfg{};
    std::vector<float> bias;
    std::vector<float> slope;
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#ifdef RK_NPU_SOC_RK356X
    std::vector<rk_npu_rk3562_gemm_plan*> plans;
    std::vector<uint16_t> tile_b;
#else
    rk_npu_rk3562_gemm_plan* plan = nullptr;
    std::vector<float> c;
#endif
#else
    MmSlot slot;
    std::vector<float> a32;
    std::vector<float> c;
#endif
};

#ifdef RK_NPU_SOC_RK356X
int rk356x_gemm_epilogue_repack(rk_npu_gemm_epilogue_f16* op, const uint16_t* B) {
    const int N = op->cfg.N;
    const int K = op->cfg.K;
    int first = 0;
    for (auto* plan : op->plans) {
        const int cols = std::min(kRk356xColumnTile, N - first);
        const uint16_t* weights = B;
        if (N != cols) {
            for (int row = 0; row < K; ++row)
                std::copy_n(B + size_t(row) * N + first, cols,
                            op->tile_b.data() + size_t(row) * cols);
            weights = op->tile_b.data();
        }
        const int rc = rk_npu_rk3562_gemm_plan_pack_b(plan, weights);
        if (rc) return rc;
        first += cols;
    }
    return RK_NPU_OK;
}
#endif

extern "C" rk_npu_gemm_epilogue_f16* rk_npu_gemm_epilogue_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_gemm_epilogue_config* config,
    const rk_npu_gemm_epilogue_weights* weights) {
    if (!domain || !config || !weights || !weights->B) return nullptr;
    const int M = config->M, N = config->N, K = config->K;
    if (M <= 0 || N <= 0 || K <= 0) return nullptr;
    if (config->act < RK_NPU_GEMM_ACT_NONE || config->act > RK_NPU_GEMM_ACT_GELU)
        return nullptr;
    if (config->act == RK_NPU_GEMM_ACT_PRELU && !weights->prelu_slope) return nullptr;
    if ((long long)M * N > 0x7fffffffLL) return nullptr;

    auto* op = new (std::nothrow) rk_npu_gemm_epilogue_f16();
    if (!op) return nullptr;
    op->cfg = *config;
    try {
        op->bias.assign(N, 0.0f);
        if (weights->bias) op->bias.assign(weights->bias, weights->bias + N);
        if (config->act == RK_NPU_GEMM_ACT_PRELU)
            op->slope.assign(weights->prelu_slope, weights->prelu_slope + N);
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#ifdef RK_NPU_SOC_RK356X
        const int tile_n = std::min(N, kRk356xColumnTile);
        if (N > tile_n) op->tile_b.resize(size_t(K) * tile_n);
        for (int first = 0; first < N; first += tile_n) {
            const int cols = std::min(tile_n, N - first);
            op->plans.push_back(nullptr);
            auto*& plan = op->plans.back();
            plan = make_plan(domain, M, cols, K);
            if (!plan) throw std::bad_alloc();
        }
        if (rk356x_gemm_epilogue_repack(op, weights->B)) throw std::bad_alloc();
#else
        op->plan = make_plan(domain, M, N, K);
        if (!op->plan || rk_npu_rk3562_gemm_plan_pack_b(op->plan, weights->B))
            throw std::bad_alloc();
        op->c.resize(size_t(M) * N);
#endif
#else
        if (!make_slot(domain, M, N, K, weights->B, op->slot)) throw std::bad_alloc();
        op->a32.resize(size_t(M) * K);
        op->c.resize(size_t(M) * N);
#endif
    } catch (...) {
        rk_npu_gemm_epilogue_f16_free(op);
        return nullptr;
    }
    return op;
}

#ifdef RK_NPU_SOC_RK356X
int rk356x_gemm_plan_run_strided(rk_npu_rk3562_gemm_plan*, int,
                                const uint16_t*, float*, size_t);

int rk356x_gemm_epilogue_run_rows(rk_npu_gemm_epilogue_f16* op, int M,
                                  const uint16_t* A, float* C) {
    if (!op || !A || !C || M <= 0 || M > op->cfg.M) return RK_NPU_ERR_PARAM;
    const int N = op->cfg.N;
    int first = 0;
    for (auto* plan : op->plans) {
        const int rc = rk356x_gemm_plan_run_strided(plan, M, A, C + first, N);
        if (rc) return rc;
        first += std::min(kRk356xColumnTile, N - first);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float& value = C[size_t(m) * N + n];
            value = activate(op->cfg.act, value + op->bias[size_t(n)],
                             op->slope.empty() ? 0.0f : op->slope[size_t(n)]);
        }
    }
    return RK_NPU_OK;
}
#endif

extern "C" int rk_npu_gemm_epilogue_f16_run(rk_npu_gemm_epilogue_f16* op,
                                            const uint16_t* A, float* C) {
    if (!op || !A || !C) return RK_NPU_ERR_PARAM;
#if defined(RK_NPU_SOC_RK356X)
    return rk356x_gemm_epilogue_run_rows(op, op->cfg.M, A, C);
#else
    const int M = op->cfg.M, N = op->cfg.N, K = op->cfg.K;
#if defined(RK_NPU_SOC_RK3562)
    int rc = rk_npu_rk3562_gemm_plan_run(op->plan, M, A, op->c.data());
#else
    for (size_t i = 0; i < op->a32.size(); ++i) op->a32[i] = half_to_float(A[i]);
    int rc = rk_npu_mm_run_packed_b_f32(op->slot.ws, op->a32.data(), op->slot.packed_b,
                                        nullptr, op->c.data(), M);
#endif
    if (rc) return rc;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const float v = op->c[size_t(m) * N + n] + op->bias[size_t(n)];
            C[size_t(m) * N + n] = activate(op->cfg.act, v,
                                           op->slope.empty() ? 0.0f : op->slope[size_t(n)]);
        }
    }
    return RK_NPU_OK;
#endif
}

extern "C" void rk_npu_gemm_epilogue_f16_free(rk_npu_gemm_epilogue_f16* op) {
    if (!op) return;
#if defined(RK_NPU_SOC_RK356X)
    for (auto* plan : op->plans) rk_npu_rk3562_gemm_plan_free(plan);
#elif defined(RK_NPU_SOC_RK3562)
    if (op->plan) rk_npu_rk3562_gemm_plan_free(op->plan);
#else
    free_slot(op->slot);
#endif
    delete op;
}
