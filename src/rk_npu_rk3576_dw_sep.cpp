/* RK3576 depthwise-separable FP16 convolution.
 *
 * Until a native RK3576 depthwise packet is captured, the depthwise stage is
 * expressed as a block-diagonal 1x1 GEMM and the pointwise stage as a second
 * 1x1 GEMM.  Both run on the RK3576 FP16 backend; bias/activation stay on the
 * host.  This keeps the rk_npu_dw_sep_f16 API functional and uses the NPU.
 */
#include "rk_npu_dw_sep_f16.h"
#include "rk_npu_rk3576.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

struct rk_npu_dw_sep_f16 {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_dw_sep_config cfg{};
    std::vector<uint16_t> dw_weight; /* [C][K] */
    std::vector<uint16_t> pw_weight; /* [N][C] */
    std::vector<float> dw_bias, pw_bias;
    std::vector<uint16_t> input, depth_weight, point_weight, middle;
    ~rk_npu_dw_sep_f16() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" int rk_npu_dw_sep_f16_supported(const rk_npu_dw_sep_config* config) {
    if (!config) return 0;
    if (config->channels <= 0 || config->width <= 0 || config->kernel <= 0 ||
        config->kernel > 15 || (config->kernel & 1) == 0 ||
        config->channels_out <= 0)
        return 0;
    return 1;
}

extern "C" rk_npu_dw_sep_f16* rk_npu_dw_sep_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_dw_sep_config* config,
    const rk_npu_dw_sep_weights* weights) {
    if (!domain || !domain->ctx || !config || !weights || !weights->dw_weight ||
        !weights->pw_weight || !rk_npu_dw_sep_f16_supported(config))
        return nullptr;
    auto* op = new (std::nothrow) rk_npu_dw_sep_f16();
    if (!op) return nullptr;
    op->domain = domain;
    op->cfg = *config;
    const size_t C = size_t(config->channels), K = size_t(config->kernel);
    const size_t N = size_t(config->channels_out);
    op->dw_weight.assign(weights->dw_weight, weights->dw_weight + C * K);
    op->pw_weight.assign(weights->pw_weight, weights->pw_weight + N * C);
    if (weights->dw_bias) op->dw_bias.assign(weights->dw_bias, weights->dw_bias + C);
    if (weights->pw_bias) op->pw_bias.assign(weights->pw_bias, weights->pw_bias + N);
    op->middle.resize(C * size_t(config->width));
    rknpu2_matmul_open::detail::retain_domain(domain);
    return op;
}

extern "C" int rk_npu_dw_sep_f16_run_h(rk_npu_dw_sep_f16* op, const uint16_t* input,
                                       uint16_t* output) {
    if (!op || !input || !output) return RK_NPU_ERR_PARAM;
    const int C = op->cfg.channels, W = op->cfg.width, K = op->cfg.kernel;
    const int N = op->cfg.channels_out;
    const int pad = K / 2;
    const size_t kdim = size_t(C) * K;
    if (kdim == 0 || size_t(C) * size_t(N) > PTRDIFF_MAX / sizeof(uint16_t))
        return RK_NPU_ERR_PARAM;

    op->input.assign(size_t(W) * kdim, 0);
    op->depth_weight.assign(kdim * size_t(C), 0);
    for (int w = 0; w < W; ++w)
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < K; ++t) {
                const int x = w - pad + t;
                if (x >= 0 && x < W)
                    op->input[size_t(w) * kdim + size_t(c) * K + t] =
                        input[size_t(c) * W + x];
                op->depth_weight[(size_t(c) * K + t) * C + c] =
                    op->dw_weight[size_t(c) * K + t];
            }

    std::vector<float> mid(size_t(W) * C);
    int rc = rk_npu_rk3576_f16f16f32(op->domain, W, C, int(kdim),
                                     op->input.data(), op->depth_weight.data(),
                                     mid.data());
    if (rc) return rc;
    for (int w = 0; w < W; ++w)
        for (int c = 0; c < C; ++c) {
            float v = mid[size_t(w) * C + c];
            if (!op->dw_bias.empty()) v += op->dw_bias[size_t(c)];
            op->middle[size_t(w) * C + c] = float_to_half(v);
        }

    op->point_weight.assign(size_t(C) * N, 0);
    for (int c = 0; c < C; ++c)
        for (int n = 0; n < N; ++n)
            op->point_weight[size_t(c) * N + n] = op->pw_weight[size_t(n) * C + c];

    std::vector<float> out(size_t(W) * N);
    rc = rk_npu_rk3576_f16f16f32(op->domain, W, N, C, op->middle.data(),
                                 op->point_weight.data(), out.data());
    if (rc) return rc;
    for (int w = 0; w < W; ++w)
        for (int n = 0; n < N; ++n) {
            float v = out[size_t(w) * N + n];
            if (!op->pw_bias.empty()) v += op->pw_bias[size_t(n)];
            output[size_t(n) * W + w] = float_to_half(v);
        }
    return RK_NPU_OK;
}

extern "C" int rk_npu_dw_sep_f16_run(rk_npu_dw_sep_f16* op, const float* input,
                                     float* output) {
    if (!op || !input || !output) return RK_NPU_ERR_PARAM;
    const int C = op->cfg.channels, W = op->cfg.width, N = op->cfg.channels_out;
    std::vector<uint16_t> in(size_t(C) * W), out(size_t(N) * W);
    for (size_t i = 0; i < in.size(); ++i) in[i] = float_to_half(input[i]);
    const int rc = rk_npu_dw_sep_f16_run_h(op, in.data(), out.data());
    if (rc) return rc;
    for (size_t i = 0; i < out.size(); ++i) output[i] = half_to_float(out[i]);
    return RK_NPU_OK;
}

extern "C" int rk_npu_dw_sep_f16_read_middle(rk_npu_dw_sep_f16* op, uint16_t* out,
                                             size_t capacity) {
    if (!op || !out || capacity < op->middle.size()) return 0;
    const int C = op->cfg.channels, W = op->cfg.width;
    for (int w = 0; w < W; ++w)
        for (int c = 0; c < C; ++c)
            out[size_t(c) * W + w] = op->middle[size_t(w) * C + c];
    return int(op->middle.size());
}

extern "C" void rk_npu_dw_sep_f16_free(rk_npu_dw_sep_f16* op) { delete op; }
