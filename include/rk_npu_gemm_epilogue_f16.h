/*
 * rk_npu_gemm_epilogue_f16 - FP16 GEMM with a fused bias + activation
 * ====================================================================
 * C[M,N] = act( A[M,K] @ B[K,N] + bias[N] )
 *
 * A is compact row-major FP16, B is compact row-major FP16 (the usual
 * [K][N] GEMM weight layout), C is compact row-major FP32.  The epilogue is
 * shared by every linear layer, 1x1 convolution and attention output
 * projection; it is not model-specific.
 *
 * RK3562 uses the resident packed-B GEMM plan.  RK3588 uses the rk_npu_mm
 * host-FP32 path with a resident packed weight.  The workspace is not
 * thread-safe.
 */
#ifndef RK_NPU_GEMM_EPILOGUE_F16_H
#define RK_NPU_GEMM_EPILOGUE_F16_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RK_NPU_GEMM_ACT_NONE = 0,
    RK_NPU_GEMM_ACT_RELU = 1,
    RK_NPU_GEMM_ACT_SIGMOID = 2,
    RK_NPU_GEMM_ACT_PRELU = 3,
    RK_NPU_GEMM_ACT_GELU = 4,
} rk_npu_gemm_act;

typedef struct {
    int M, N, K;
    rk_npu_gemm_act act;
} rk_npu_gemm_epilogue_config;

typedef struct {
    const uint16_t* B;         /* [K][N] FP16, row-major */
    const float* bias;         /* [N] FP32, may be NULL */
    const float* prelu_slope;  /* [N] FP32, required for PRELU */
} rk_npu_gemm_epilogue_weights;

typedef struct rk_npu_gemm_epilogue_f16 rk_npu_gemm_epilogue_f16;

rk_npu_gemm_epilogue_f16* rk_npu_gemm_epilogue_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_gemm_epilogue_config* config,
    const rk_npu_gemm_epilogue_weights* weights);

int rk_npu_gemm_epilogue_f16_run(rk_npu_gemm_epilogue_f16* op, const uint16_t* A,
                                 float* C);

void rk_npu_gemm_epilogue_f16_free(rk_npu_gemm_epilogue_f16* op);

#ifdef __cplusplus
}
#endif

#endif
