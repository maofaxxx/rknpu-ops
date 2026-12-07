#ifndef RK_NPU_RK3562_OPS_H
#define RK_NPU_RK3562_OPS_H

#include "rk_npu_rk3562.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Small non-GEMM operator set for the RK3562 pipeline.  Every entry follows
 * the CPU prepare -> NPU (where the 3562 datapath is validated) -> CPU
 * finalize order. The NPU handles row sum and full FP16 ADD/MUL tiles in
 * host calls with more than 512 elements.
 * Host ADD/MUL calls up to 512 elements and partial tails use the CPU.
 * Host buffers are compact and must not overlap unless stated. */

/* Elementwise FP16 add/multiply/scale. */
int rk_npu_rk3562_add_f16(rk_npu_iommu_domain* domain, int count,
                          const uint16_t* a, const uint16_t* b, uint16_t* c);
int rk_npu_rk3562_mul_f16(rk_npu_iommu_domain* domain, int count,
                          const uint16_t* a, const uint16_t* b, uint16_t* c);
int rk_npu_rk3562_scale_f16(rk_npu_iommu_domain* domain, int count,
                            const uint16_t* a, float scale, uint16_t* c);

/* Standalone ADD/MUL on caller-owned domain-0 FP16 device buffers. Count
 * must be a positive multiple of 512. DMA addresses must be 16-byte aligned
 * and output must not overlap either input. The caller owns cache sync and
 * can consume the result on the NPU directly. Up to 64 blocks are submitted
 * per command chain. Results use DPU FP16 semantics. */
int rk_npu_rk3562_elementwise_f16_device(
    rk_npu_iommu_domain* domain, int count, rk_npu_fuse_op op,
    const rk_npu_mem* a, const rk_npu_mem* b, const rk_npu_mem* c);

/* DPU LUT exponential on contiguous FP16 device buffers. Supported shapes
 * (rows, cols) are (16, 32) and (3584, 128). For x in [-16, 0], the
 * FP16 output approximates 32640*exp(x)+16. Caller owns cache sync. */
int rk_npu_rk3562_lut_exp_f16_device(rk_npu_iommu_domain* domain, int rows,
                                    int cols, const rk_npu_mem* a,
                                    const rk_npu_mem* c);

/* One-submit LUT chain for a contiguous count of FP16 elements, a positive
 * multiple of 512 (at most 4094 tiles). Loads the table once per call.
 * Same carrier output as lut_exp; caller owns input/output cache sync.
 * Input and output must be disjoint, 16-byte aligned, in domain 0. */
int rk_npu_rk3562_lut_exp_f16_chain(rk_npu_iommu_domain* domain, int count,
                                  const rk_npu_mem* a, const rk_npu_mem* c);

/* Full device-resident RK3562 DPU/CNA FP16 Softmax in one PC-chain submit.
 * Layout is sliced NC1HWC0: [ceil(rows/16), ceil(cols/8), 16, 8] FP16.
 * Optional mask_bias (0.0 allowed, -10000.0 masked) and mask_mul (1.0 allowed,
 * 0.0 masked/padded) share the same layout. Outputs true FP16 probabilities
 * in [0, 1]. Caller owns input/mask/output cache sync. */
int rk_npu_rk3562_softmax_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols,
    const rk_npu_mem* input, const rk_npu_mem* mask_bias,
    const rk_npu_mem* mask_mul, const rk_npu_mem* output);

/* Experimental DPU LUT with a caller-supplied 2x513 FP16 table.  table entries
 * are stored verbatim (use float_to_half for a direct activation value).
 * offset/scale override the 0x4110/0x4068 input-affine words; pass 0/0 for the
 * default exp mapping.  Shapes are the same as lut_exp. */
int rk_npu_rk3562_lut_table_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* table,
    int32_t offset, uint16_t scale, const rk_npu_mem* a, const rk_npu_mem* c);

/* One-submit DPU sigmoid on a 16x32 FP16 tile (count must be 512).  Uses a
 * Q15 sigmoid table for x<=0 and the sign-mask identity for x>0. */
int rk_npu_rk3562_sigmoid_f16_device(
    rk_npu_iommu_domain* domain, int count, const rk_npu_mem* a,
    const rk_npu_mem* c);

/* Cached form: create builds the 14-task chain for fixed a/c buffers; run only
 * submits it.  Use this for per-step LSTM gate activation. */
typedef struct rk_npu_rk3562_sigmoid_op rk_npu_rk3562_sigmoid_op;
rk_npu_rk3562_sigmoid_op* rk_npu_rk3562_sigmoid_op_create(
    rk_npu_iommu_domain* domain, int count, const rk_npu_mem* a,
    const rk_npu_mem* c);
int rk_npu_rk3562_sigmoid_op_run(rk_npu_rk3562_sigmoid_op* op);
void rk_npu_rk3562_sigmoid_op_free(rk_npu_rk3562_sigmoid_op* op);

/* Experimental mixed chain: run a half-output GEMM plan, then the DPU sigmoid
 * chain on its gate buffer, in one submit.  out is a 512-element FP16 device
 * buffer.  Shapes: the plan must be the small-N FP16 device form. */
int rk_npu_rk3562_gemm_sigmoid_f16_device(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const uint16_t* a, const rk_npu_mem* out);

/* Experimental one-step LSTM cell: gate GEMM + sigmoid/tanh + cell update in
 * one submit.  The plan must produce four 512-wide gate blocks (N=2048) and
 * c_in/c_out/h are 512-element FP16 device buffers. */
int rk_npu_rk3562_lstm_cell_f16_device(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const uint16_t* a, const rk_npu_mem* c_in, const rk_npu_mem* c_out,
    const rk_npu_mem* h_out);

/* Reusable form of the one-submit cell for M=1. The GEMM plan and device buffers
 * must outlive the op. Reserve the GEMM plan exclusively for this op while
 * it is running. The caller owns I/O synchronization. Each run stages a
 * new host A; c_in/c_out/h_out remain bound to their original device addresses.
 * c_in and c_out may be the same buffer for sequential state updates.
 * The op is not safe for concurrent use. */
typedef struct rk_npu_rk3562_lstm_cell_op rk_npu_rk3562_lstm_cell_op;
rk_npu_rk3562_lstm_cell_op* rk_npu_rk3562_lstm_cell_op_create(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const rk_npu_mem* c_in, const rk_npu_mem* c_out,
    const rk_npu_mem* h_out);
int rk_npu_rk3562_lstm_cell_op_run(rk_npu_rk3562_lstm_cell_op* op, const uint16_t* a);
void rk_npu_rk3562_lstm_cell_op_free(rk_npu_rk3562_lstm_cell_op* op);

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
