/*
 * rk_npu_dw_sep_f16 - fused depthwise-separable convolution for RK3562
 * =====================================================================
 * One NPU submit runs a width-wise depthwise convolution (kernel = 3,
 * H = 1) and the following 1x1 pointwise convolution.  Both stages stay in
 * device memory; the depthwise result is consumed by the pointwise CNA task
 * in the same PC chain.
 *
 * The register bodies are captured from a standalone RKNN FP16 model of the
 * same shape.  Shapes without a captured packet are rejected by
 * rk_npu_dw_sep_f16_supported(); callers should fall back to their CPU/DPU
 * path for those.
 *
 * Input and output are NCHW FP16 (H = 1).  FP32 convenience wrappers convert
 * on the host.  The operator is not thread-safe.
 */
#ifndef RK_NPU_DW_SEP_F16_H
#define RK_NPU_DW_SEP_F16_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int channels;      /* depthwise channels C */
    int width;         /* input width W (height is 1) */
    int kernel;        /* depthwise kernel width */
    int channels_out;  /* pointwise output channels */
} rk_npu_dw_sep_config;

typedef struct {
    const uint16_t* dw_weight; /* [C][kernel], FP16 */
    const float* dw_bias;      /* [C], may be NULL */
    const uint16_t* pw_weight; /* [channels_out][C], FP16 */
    const float* pw_bias;      /* [channels_out], may be NULL */
} rk_npu_dw_sep_weights;

typedef struct rk_npu_dw_sep_f16 rk_npu_dw_sep_f16;

/* 1 when a captured packet exists for this exact shape. */
int rk_npu_dw_sep_f16_supported(const rk_npu_dw_sep_config* config);

rk_npu_dw_sep_f16* rk_npu_dw_sep_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_dw_sep_config* config,
    const rk_npu_dw_sep_weights* weights);

/* input/output are NCHW: [C][W] and [channels_out][W]. */
int rk_npu_dw_sep_f16_run(rk_npu_dw_sep_f16* op, const float* input,
                          float* output);
int rk_npu_dw_sep_f16_run_h(rk_npu_dw_sep_f16* op, const uint16_t* input,
                            uint16_t* output);

void rk_npu_dw_sep_f16_free(rk_npu_dw_sep_f16* op);

/* Debug: read the depthwise intermediate in its packed [C1][physical_W][8] layout.
 * physical_W is W rounded up to a multiple of four.
 * Capacity and return value are in FP16 elements. Returns 0 on failure. */
int rk_npu_dw_sep_f16_read_middle(rk_npu_dw_sep_f16* op, uint16_t* out,
                                  size_t capacity);

#ifdef __cplusplus
}
#endif

#endif /* RK_NPU_DW_SEP_F16_H */
