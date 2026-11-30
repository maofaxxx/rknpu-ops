/*
 * rk_npu_conv1x1_f16 - fused 1x1 convolution for RK3562 / RK3588
 * ==============================================================
 * The 1x1 convolution is a GEMM over the H*W pixels:
 *
 *     Y[n, m, h, w] = act( sum_c X[n, c, h, w] * W[m, c] + bias[m] )
 *
 * Optional BatchNorm is folded into the weights and bias at creation, so the
 * hot path is one im2col transpose + one GEMM + one fused bias/activation
 * pass.  RK3562 uses the resident packed-B GEMM plans; RK3588 uses the
 * rk_npu_mm host-FP32 path with resident packed weights.
 *
 * Weights use the ONNX Conv layout [channels_out][channels_in] as FP16 bit
 * patterns.  Input is FP16 NCHW and output is FP32 NCHW; batch is supported.
 * The workspace is not thread-safe.
 */
#ifndef RK_NPU_CONV1X1_F16_H
#define RK_NPU_CONV1X1_F16_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RK_NPU_CONV1X1_ACT_NONE = 0,
    RK_NPU_CONV1X1_ACT_RELU = 1,
    RK_NPU_CONV1X1_ACT_SIGMOID = 2,
    RK_NPU_CONV1X1_ACT_PRELU = 3,
} rk_npu_conv1x1_act;

typedef struct {
    int batch;
    int channels_in;
    int channels_out;
    int height;
    int width;
    rk_npu_conv1x1_act act;
} rk_npu_conv1x1_config;

typedef struct {
    const uint16_t* weight;   /* [channels_out][channels_in], FP16 */
    const float* bias;        /* [channels_out], may be NULL */
    /* Optional inference BatchNorm.  If bn_scale is non-NULL, bias/mean/var
     * must be non-NULL too; they are folded into weight/bias at create. */
    const float* bn_scale;
    const float* bn_bias;
    const float* bn_mean;
    const float* bn_var;
    float bn_eps;
    const float* prelu_slope; /* [channels_out], required for PRELU */
} rk_npu_conv1x1_weights;

typedef struct rk_npu_conv1x1_f16 rk_npu_conv1x1_f16;

rk_npu_conv1x1_f16* rk_npu_conv1x1_create(
    rk_npu_iommu_domain* domain, const rk_npu_conv1x1_config* config,
    const rk_npu_conv1x1_weights* weights);

/* input [batch][channels_in][height][width] FP16, output the same layout in
 * FP32.  Both spans must be large enough for the configured shape. */
int rk_npu_conv1x1_run(rk_npu_conv1x1_f16* op, const uint16_t* input,
                       float* output);

/* Same, but writes FP16 NCHW.  Bias is folded into the GEMM; ReLU is fused in
 * the DPU, other activations are applied on CPU from the FP16 tile. */
int rk_npu_conv1x1_run_h(rk_npu_conv1x1_f16* op, const uint16_t* input,
                         uint16_t* output);

void rk_npu_conv1x1_free(rk_npu_conv1x1_f16* op);

#ifdef __cplusplus
}
#endif

#endif
