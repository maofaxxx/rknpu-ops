#ifndef RK_NPU_RK3562_OPS_H
#define RK_NPU_RK3562_OPS_H

#include "rk_npu_rk3562.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Small non-GEMM operator set for the RK3562 pipeline.  Every entry follows
 * the CPU prepare -> NPU (where the 3562 datapath is validated) -> CPU
 * finalize order.  The current NPU stage is row reduction; the remaining
 * entries use the CPU/NEON stage until the corresponding 3562 DPU/RDMA
 * program is available.  All operate on compact row-major buffers and
 * validate ranges; buffers must not overlap unless stated. */

/* Elementwise FP16 add/multiply/scale. */
int rk_npu_rk3562_add_f16(rk_npu_iommu_domain* domain, int count,
                          const uint16_t* a, const uint16_t* b, uint16_t* c);
int rk_npu_rk3562_mul_f16(rk_npu_iommu_domain* domain, int count,
                          const uint16_t* a, const uint16_t* b, uint16_t* c);
int rk_npu_rk3562_scale_f16(rk_npu_iommu_domain* domain, int count,
                            const uint16_t* a, float scale, uint16_t* c);

/* SiLU: x / (1 + exp(-x)); SwiGLU: silu(gate) * up with [rows, 2*width]
 * gate columns followed by up columns. */
int rk_npu_rk3562_silu_f16(rk_npu_iommu_domain* domain, int count,
                           const uint16_t* a, uint16_t* c);
int rk_npu_rk3562_swiglu_f16(rk_npu_iommu_domain* domain, int rows, int width,
                             const uint16_t* gate_up, uint16_t* c);

/* Stable row softmax with an optional positive scale.  FP16 input is
 * converted first and the result is rounded once at the end. */
int rk_npu_rk3562_softmax_f32(rk_npu_iommu_domain* domain, int rows, int cols,
                              const float* x, float scale, float* c);
int rk_npu_rk3562_softmax_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                              const uint16_t* x, float scale, uint16_t* c);

/* GPT-NeoX rotate-half RoPE on [tokens, heads, dim].  rotary_dim must be even
 * and <= dim; position is the first token position. */
int rk_npu_rk3562_rope_f16(rk_npu_iommu_domain* domain, int tokens, int heads,
                           int dim, int rotary_dim, int position, float theta,
                           const uint16_t* x, uint16_t* c);

/* Row reductions.  sum uses an NPU FP16 GEMM with a ones vector; max is a CPU
 * pass.  Both write FP32 [rows]. */
int rk_npu_rk3562_reduce_sum_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                                 const uint16_t* x, float* sum);
int rk_npu_rk3562_reduce_max_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                                 const uint16_t* x, float* max);

/* Layout/data movement. */
int rk_npu_rk3562_transpose_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                                const uint16_t* x, uint16_t* c);
int rk_npu_rk3562_gather_rows_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                                  const uint16_t* x, const int32_t* indices,
                                  int count, uint16_t* c);
int rk_npu_rk3562_scatter_add_rows_f32(rk_npu_iommu_domain* domain, int rows, int cols,
                                       const float* src, const int32_t* indices,
                                       int count, float* out);

/* Per-row symmetric FP16 -> INT8 and INT8 -> FP16/FP32.  quant uses
 * scale = max(abs(row))/127 (1 when the row is zero); dequant applies the
 * row scale and an optional per-column scale. */
int rk_npu_rk3562_quant_i8_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                               const uint16_t* x, int8_t* codes, float* row_scale);
int rk_npu_rk3562_dequant_i8_f16(rk_npu_iommu_domain* domain, int rows, int cols,
                                 const int8_t* codes, const float* row_scale,
                                 const float* col_scale, uint16_t* c);
int rk_npu_rk3562_dequant_i8_f32(rk_npu_iommu_domain* domain, int rows, int cols,
                                 const int8_t* codes, const float* row_scale,
                                 const float* col_scale, float* c);

#ifdef __cplusplus
}
#endif

#endif
