#include "rk_npu_conv1x1_f16.h"
#include "rk_npu_fast_math.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#include "rk_npu_rk3562.h"
#elif defined(RK_NPU_SOC_RK3576)
#include "rk_npu_rk3576.h"
#else
#include "rk_npu_mm.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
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
    cfg.tile_m = std::max(16, std::min(256, (M + 15) / 16 * 16));
    cfg.tile_n = std::max(8, std::min(256, (N + 7) / 8 * 8));
    cfg.wide = -1;
    return rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
}
#elif !defined(RK_NPU_SOC_RK3576)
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

}  // namespace

struct rk_npu_conv1x1_f16 {
    rk_npu_conv1x1_config cfg{};
    std::vector<uint16_t> b;  /* [Cin][Cout] */
    std::vector<float> bias;  /* [Cout] */
    std::vector<float> slope; /* [Cout] */
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    rk_npu_ctx* ctx = nullptr;
    rk_npu_rk3562_gemm_plan* plan = nullptr;
    rk_npu_rk3562_gemm_plan* plan_h = nullptr;
    std::vector<uint16_t> a16;
    std::vector<uint16_t> b_h;   /* [(Cin+1)][Cout], last row = bias */
    std::vector<uint16_t> a16_h; /* [rows][Cin+1], last col = 1 */
    std::vector<uint16_t> c16;   /* [rows][Cout] FP16 */
#elif defined(RK_NPU_SOC_RK3576)
    rk_npu_iommu_domain* domain = nullptr;
    std::vector<uint16_t> a16;
#else
    MmSlot slot;
    std::vector<float> a32;
#endif
    std::vector<float> c;  /* [M][Cout] */
};

extern "C" rk_npu_conv1x1_f16* rk_npu_conv1x1_create(
    rk_npu_iommu_domain* domain, const rk_npu_conv1x1_config* config,
    const rk_npu_conv1x1_weights* weights) {
    if (!domain || !config || !weights || !weights->weight) return nullptr;
    const int N = config->batch, C = config->channels_in, M = config->channels_out;
    const int H = config->height, W = config->width;
    if (N <= 0 || C <= 0 || M <= 0 || H <= 0 || W <= 0) return nullptr;
    if (config->act < RK_NPU_CONV1X1_ACT_NONE || config->act > RK_NPU_CONV1X1_ACT_PRELU)
        return nullptr;
    if (config->act == RK_NPU_CONV1X1_ACT_PRELU && !weights->prelu_slope) return nullptr;
    const bool bn = weights->bn_scale != nullptr;
    if (bn && (!weights->bn_bias || !weights->bn_mean || !weights->bn_var)) return nullptr;

    const long long hw = (long long)H * W;
    const long long rows = (long long)N * hw;
    if (rows > 65504 || (long long)C * M > 0x7fffffffLL) return nullptr;

    auto* op = new (std::nothrow) rk_npu_conv1x1_f16();
    if (!op) return nullptr;
    op->cfg = *config;
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    op->ctx = domain->ctx;
#elif defined(RK_NPU_SOC_RK3576)
    op->domain = domain;
    rknpu2_matmul_open::detail::retain_domain(domain);
#endif

    try {
        op->b.resize(size_t(C) * M);
        op->bias.assign(M, 0.0f);
        if (config->act == RK_NPU_CONV1X1_ACT_PRELU)
            op->slope.assign(weights->prelu_slope, weights->prelu_slope + M);

        for (int m = 0; m < M; ++m) {
            const float scale = bn ? weights->bn_scale[m] / std::sqrt(weights->bn_var[m] + weights->bn_eps)
                                   : 1.0f;
            float b = weights->bias ? weights->bias[m] : 0.0f;
            b = (b - (bn ? weights->bn_mean[m] : 0.0f)) * scale +
                (bn ? weights->bn_bias[m] : 0.0f);
            op->bias[size_t(m)] = b;
            for (int c = 0; c < C; ++c) {
                const float w = half_to_float(weights->weight[size_t(m) * C + c]);
                op->b[(size_t(c) * M) + m] = float_to_half(w * scale);
            }
        }

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
        op->plan = make_plan(domain, int(rows), M, C);
        if (!op->plan || rk_npu_rk3562_gemm_plan_pack_b(op->plan, op->b.data()))
            throw std::bad_alloc();
        op->a16.resize(size_t(rows) * C);
#elif defined(RK_NPU_SOC_RK3576)
        op->a16.resize(size_t(rows) * C);
#else
        if (!make_slot(domain, int(rows), M, C, op->b.data(), op->slot))
            throw std::bad_alloc();
        op->a32.resize(size_t(rows) * C);
#endif
        op->c.resize(size_t(rows) * M);
#if defined(RK_NPU_SOC_RK356X)
        /* FP16 path: fold bias into an extra K row and let the DPU write
         * FP16 C.  ReLU stays in the DPU; the other activations run on CPU
         * from the FP16 tile (still no FP32 C round-trip). */
        op->b_h.resize(size_t(C + 1) * M);
        for (int c = 0; c < C; ++c)
            std::memcpy(op->b_h.data() + size_t(c) * M,
                        op->b.data() + size_t(c) * M, size_t(M) * sizeof(uint16_t));
        for (int m = 0; m < M; ++m)
            op->b_h[size_t(C) * M + m] = float_to_half(op->bias[size_t(m)]);
        op->plan_h = make_plan(domain, int(rows), M, C + 1);
        if (!op->plan_h || rk_npu_rk3562_gemm_plan_pack_b(op->plan_h, op->b_h.data()))
            throw std::bad_alloc();
        if (config->act == RK_NPU_CONV1X1_ACT_RELU)
            rk_npu_rk3562_gemm_plan_set_relu(op->plan_h, 1);
        op->a16_h.resize(size_t(rows) * (C + 1));
        op->c16.resize(size_t(rows) * M);
#endif
    } catch (...) {
        rk_npu_conv1x1_free(op);
        return nullptr;
    }
    return op;
}

extern "C" int rk_npu_conv1x1_run(rk_npu_conv1x1_f16* op, const uint16_t* input,
                                  float* output) {
    if (!op || !input || !output) return RK_NPU_ERR_PARAM;
    const int N = op->cfg.batch, C = op->cfg.channels_in, M = op->cfg.channels_out;
    const int H = op->cfg.height, W = op->cfg.width;
    const size_t hw = size_t(H) * W;
    const size_t rows = size_t(N) * hw;

    /* NCHW -> [rows][C] for the GEMM.  The 1x1 kernel has no padding. */
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    for (int n = 0; n < N; ++n)
        for (size_t i = 0; i < hw; ++i)
            for (int c = 0; c < C; ++c)
                op->a16[(size_t(n) * hw + i) * C + c] =
                    input[(size_t(n) * C + c) * hw + i];
    rk_npu_rk3562_gemm_info info{};
    rk_npu_rk3562_gemm_plan_info(op->plan, &info);
    const bool tiled = info.n_tiles == 1 && info.k_tiles == 1;
    const bool simple = tiled && info.m_tiles == 1 && info.n_tiles == 1;
    const float* cdata = nullptr;
    size_t tm = 0, tn = 0, nt = 1;
    int rc;
    if (tiled) {
        rc = rk_npu_rk3562_gemm_plan_run_device(op->plan, int(rows), op->a16.data());
        if (rc) return rc;
        const rk_npu_mem* cm = rk_npu_rk3562_gemm_plan_output_mem(op->plan);
        if (!cm || info.tile_m == 0 || info.tile_n == 0) return RK_NPU_ERR_PARAM;
        rc = rk_npu_mem_sync(op->ctx, cm, RK_NPU_SYNC_FROM_DEVICE);
        if (rc) return rc;
        cdata = static_cast<const float*>(cm->vaddr);
        tm = info.tile_m;
        tn = info.tile_n;
        nt = info.n_tiles;
    } else {
        rc = rk_npu_rk3562_gemm_plan_run(op->plan, int(rows), op->a16.data(), op->c.data());
        if (rc) return rc;
        cdata = op->c.data();
        tm = rows;
        tn = M;
    }
#elif defined(RK_NPU_SOC_RK3576)
    for (int n = 0; n < N; ++n)
        for (size_t i = 0; i < hw; ++i)
            for (int c = 0; c < C; ++c)
                op->a16[(size_t(n) * hw + i) * C + c] = input[(size_t(n) * C + c) * hw + i];
    const int rc = rk_npu_rk3576_f16f16f32(op->domain, int(rows), M, C,
                                          op->a16.data(), op->b.data(), op->c.data());
#else
    for (int n = 0; n < N; ++n)
        for (size_t i = 0; i < hw; ++i)
            for (int c = 0; c < C; ++c)
                op->a32[(size_t(n) * hw + i) * C + c] =
                    half_to_float(input[(size_t(n) * C + c) * hw + i]);
    int rc = rk_npu_mm_run_packed_b_f32(op->slot.ws, op->a32.data(), op->slot.packed_b,
                                        nullptr, op->c.data(), int(rows));
#endif
    if (rc) return rc;

    /* [rows][M] -> NCHW with the fused bias and activation. */
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float* dst = output + (size_t(n) * M + m) * hw;
            const float b = op->bias[size_t(m)];
            const float s = op->slope.empty() ? 0.0f : op->slope[size_t(m)];
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
            const float* src = simple ? cdata + size_t(n) * hw * tn + m : nullptr;
#endif
            for (size_t i = 0; i < hw; ++i) {
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
                float v;
                if (simple) {
                    v = src[i * tn] + b;
                } else if (tiled) {
                    const size_t row = size_t(n) * hw + i;
                    const size_t mt = row / tm, ri = row % tm;
                    const size_t ntile = size_t(m) / tn, ci = size_t(m) % tn;
                    v = cdata[((mt * nt + ntile) * tm + ri) * tn + ci] + b;
                } else {
                    v = cdata[(size_t(n) * hw + i) * M + size_t(m)] + b;
                }
#else
                float v = op->c[(size_t(n) * hw + i) * M + m] + b;
#endif
                switch (op->cfg.act) {
                case RK_NPU_CONV1X1_ACT_RELU: v = v > 0.0f ? v : 0.0f; break;
                case RK_NPU_CONV1X1_ACT_SIGMOID:
                    v = rknpu2_matmul_open::fastmath::sigmoid_approx(v);
                    break;
                case RK_NPU_CONV1X1_ACT_PRELU: v = v >= 0.0f ? v : v * s; break;
                default: break;
                }
                dst[i] = v;
            }
        }
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_conv1x1_run_h(rk_npu_conv1x1_f16* op, const uint16_t* input,
                                    uint16_t* output) {
#if !defined(RK_NPU_SOC_RK356X)
    (void)op; (void)input; (void)output;
    return RK_NPU_ERR_PARAM;
#else
    if (!op || !input || !output || !op->plan_h) return RK_NPU_ERR_PARAM;
    const int N = op->cfg.batch, C = op->cfg.channels_in, M = op->cfg.channels_out;
    const size_t hw = size_t(op->cfg.height) * op->cfg.width;
    for (int n = 0; n < N; ++n)
        for (size_t i = 0; i < hw; ++i) {
            uint16_t* dst = op->a16_h.data() + (size_t(n) * hw + i) * (C + 1);
            for (int c = 0; c < C; ++c)
                dst[c] = input[(size_t(n) * C + c) * hw + i];
            dst[C] = float_to_half(1.0f);
        }
    int rc = rk_npu_rk3562_gemm_plan_run_f16(op->plan_h, int(size_t(N) * hw),
                                              op->a16_h.data(), op->c16.data());
    if (rc) return rc;
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m) {
            uint16_t* dst = output + (size_t(n) * M + m) * hw;
            const float s = op->slope.empty() ? 0.0f : op->slope[size_t(m)];
            for (size_t i = 0; i < hw; ++i) {
                float v = half_to_float(op->c16[(size_t(n) * hw + i) * M + size_t(m)]);
                if (op->cfg.act == RK_NPU_CONV1X1_ACT_SIGMOID)
                    v = rknpu2_matmul_open::fastmath::sigmoid_approx(v);
                else if (op->cfg.act == RK_NPU_CONV1X1_ACT_PRELU)
                    v = v >= 0.0f ? v : v * s;
                dst[i] = float_to_half(v);
            }
        }
    return RK_NPU_OK;
#endif
}

extern "C" void rk_npu_conv1x1_free(rk_npu_conv1x1_f16* op) {
    if (!op) return;
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    if (op->plan) rk_npu_rk3562_gemm_plan_free(op->plan);
    if (op->plan_h) rk_npu_rk3562_gemm_plan_free(op->plan_h);
#elif defined(RK_NPU_SOC_RK3576)
    rknpu2_matmul_open::detail::release_domain(op->domain);
#else
    free_slot(op->slot);
#endif
    delete op;
}
