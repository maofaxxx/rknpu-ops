#ifndef RK_NPU_RK3576_LUT_H
#define RK_NPU_RK3576_LUT_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RK3576 DPU LUT exp on 128x128 FP16 blocks.
 *
 * Device layout for one block:
 *   input  - packed-image C=1: 128*128 contiguous FP16 pixels (32768 bytes)
 *   output - NC1HWC2 FP16 atom layout (8 halfwords per pixel).  Output pixel p,
 *            channel 0 is halfword p*8; the block needs 262144 bytes.
 *
 * The hardware computes exp(x) for x in [-16, 0]; values <= -16 return 0 and
 * values >= 0 clamp to 32767/32768 (~0.99997).  The LUT table load and the
 * consuming convolution are submitted as one job.  The RK3576 wide-output
 * hazard is cleared with the debugfs power cycle when available (falling back
 * to the driver reset action), so a call leaves the NPU clean for the next op.
 *
 * All buffers must belong to domain 0.  The library synchronizes cacheable
 * buffers itself (TO_DEVICE before submit, FROM_DEVICE for the output before
 * returning). */
int rk_npu_rk3576_lut_exp_f16_128x128(rk_npu_iommu_domain* domain,
                                      const rk_npu_mem* input,
                                      const rk_npu_mem* output);

/* Batch form: input is `blocks` contiguous 32768-byte packed-image blocks;
 * output block b starts at output.dma_addr + b * output_stride.  output_stride
 * must be at least 262144 bytes and 16-byte aligned.  Each block runs as a
 * table-load + conv job; the wide-output hazard is cleared between blocks. */
int rk_npu_rk3576_lut_exp_f16_batch(rk_npu_iommu_domain* domain,
                                    const rk_npu_mem* input,
                                    const rk_npu_mem* output,
                                    int blocks, size_t output_stride);

/* Host convenience: exp over n contiguous FP16 values (1 <= n <= 16384).
 * Packs the values into a 128x128 block, runs the LUT, unpacks channel 0.
 * The input values should be in [-16, 0] (out-of-range values follow the
 * hardware clamps above). */
int rk_npu_rk3576_lut_exp_f16_host(rk_npu_iommu_domain* domain,
                                   const uint16_t* input, uint16_t* output,
                                   int n);

#ifdef __cplusplus
}
#endif

#endif /* RK_NPU_RK3576_LUT_H */
