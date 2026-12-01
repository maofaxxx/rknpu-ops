#ifndef RK_NPU_RK356X_LUT_H
#define RK_NPU_RK356X_LUT_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 3566 DPU exp LUT for one 16384-element FP16 block (128x128 scores).
 * Input and output are NCHW/flat FP16; output = exp(input) over [-16,0].
 * The three vendor-format tasks (LE table, LO table, activation) are the
 * 3566 packet captured from the vendor Sigmoid model. */
int rk_npu_rk3562_lut_exp_f16_3566(rk_npu_iommu_domain* domain,
                                   const rk_npu_mem* input,
                                   const rk_npu_mem* output);

/* Contiguous 128x128 inputs and padded outputs. Output stride is in bytes. */
int rk_npu_rk356x_lut_exp_f16_batch(rk_npu_iommu_domain* domain,
    const rk_npu_mem* input, const rk_npu_mem* output, int blocks, size_t output_stride);

#ifdef __cplusplus
}
#endif

#endif /* RK_NPU_RK356X_LUT_H */
