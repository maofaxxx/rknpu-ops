#ifndef RK_NPU_RK3576_H
#define RK_NPU_RK3576_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Single-core RK3576 FP16 GEMM, with row-major A[M,K], B[K,N] and C[M,N].
 * B uses IEEE binary16 bits, as does A. C is FP32. Buffers must not overlap.
 * Runs on vendor rknpu DRM in domain 0. K blocks are accumulated on the host. */
int rk_npu_rk3576_f16f16f32(rk_npu_iommu_domain* domain, int M, int N, int K,
                           const uint16_t* a, const uint16_t* b, float* c);

/* Dense batches of independent row-major A, B and C matrices. */
int rk_npu_rk3576_f16f16f32_batched(rk_npu_iommu_domain* domain, int M, int N, int K,
                                   int batches, const uint16_t* a, const uint16_t* b,
                                   float* c);

/* Fast RK3576 FP16 matmul-form GEMM: A[M,K] row-major FP16, B[N,K] row-major FP16
 * (the ONNX Conv/Gemm weight layout, row n is output column n over K), C[M,N]
 * row-major FP32. One task contracts the whole K and writes through the whole
 * output stage, so it does not trigger the wide-output hazard.
 * Envelope: K is a positive multiple of 32, N a multiple of 16 (>= 16),
 * M >= 1, K <= 6144, N <= 8192; M*(K/32) may exceed 4096 (it is tiled).
 * N < 64 uses the unchecked register form (validated on board at N=16/32/48
 * with exact and FP32-accumulated random operands). */
int rk_npu_rk3576_f16_pack_b(rk_npu_iommu_domain* domain, int K, int N,
                             const uint16_t* B_nk, rk_npu_mem* cube);
typedef struct rk_npu_rk3576_f16_gemm_ws rk_npu_rk3576_f16_gemm_ws;
rk_npu_rk3576_f16_gemm_ws* rk_npu_rk3576_f16_gemm_ws_create(
    rk_npu_iommu_domain* domain, int max_M, int max_K, int max_N);
int rk_npu_rk3576_f16_gemm_run(rk_npu_rk3576_f16_gemm_ws* ws, int M, int K, int N,
                               const uint16_t* A, const rk_npu_mem* b_cube, float* C);
void rk_npu_rk3576_f16_gemm_ws_free(rk_npu_rk3576_f16_gemm_ws* ws);

/* Prepared single-task GEMM: the register program and task descriptor are
 * bound once to the workspace input/output buffers and the packed weight cube,
 * so each run only flushes the activation, submits and reads the result back.
 * Requires M*(K/32) <= 4096 (one task); K/N are the padded GEMM dimensions.
 * The workspace must outlive every plan and is not thread-safe. */
typedef struct rk_npu_rk3576_f16_gemm_plan rk_npu_rk3576_f16_gemm_plan;
rk_npu_rk3576_f16_gemm_plan* rk_npu_rk3576_f16_gemm_plan_create(
    rk_npu_rk3576_f16_gemm_ws* ws, int M, int K, int N, const rk_npu_mem* b_cube);
int rk_npu_rk3576_f16_gemm_plan_run(rk_npu_rk3576_f16_gemm_ws* ws,
                                    rk_npu_rk3576_f16_gemm_plan* plan,
                                    const uint16_t* A, float* C);
void rk_npu_rk3576_f16_gemm_plan_free(rk_npu_rk3576_f16_gemm_plan* plan);
/* Direct workspace access: the caller fills A[M][K] (FP16, K padded) into
 * ws_input, calls plan_submit (which flushes the input, submits and
 * invalidates the output), then reads C[M][N] (FP32, N padded) from ws_output. */
uint16_t* rk_npu_rk3576_f16_gemm_ws_input(rk_npu_rk3576_f16_gemm_ws* ws);
const float* rk_npu_rk3576_f16_gemm_ws_output(const rk_npu_rk3576_f16_gemm_ws* ws);
int rk_npu_rk3576_f16_gemm_plan_submit(rk_npu_rk3576_f16_gemm_ws* ws,
                                       rk_npu_rk3576_f16_gemm_plan* plan);

/* Fixed batch of single-task FP16 GEMMs with explicit input/output device IOVAs
 * (for a device-resident activation arena). All tasks are built once and
 * submitted together as one multi-task PC chain on one NPU core; the vendor
 * RKNN runtime likewise uses core_mask=1 on RK3576 (two concurrent streams
 * corrupt each other in the shared CBUF staging datapath). The caller owns the
 * input, output and weight memory and synchronizes it around batch_submit.
 * Each task must fit one hardware task: M*(K/32) <= 4096. */
typedef struct rk_npu_rk3576_f16_gemm_batch rk_npu_rk3576_f16_gemm_batch;
rk_npu_rk3576_f16_gemm_batch* rk_npu_rk3576_f16_gemm_batch_create(
    rk_npu_iommu_domain* domain, int max_tasks);
int rk_npu_rk3576_f16_gemm_batch_add(rk_npu_rk3576_f16_gemm_batch* batch,
                                     int M, int K, int N, const rk_npu_mem* b_cube,
                                     uint32_t input_iova, uint32_t output_iova);
int rk_npu_rk3576_f16_gemm_batch_submit(rk_npu_rk3576_f16_gemm_batch* batch);
void rk_npu_rk3576_f16_gemm_batch_free(rk_npu_rk3576_f16_gemm_batch* batch);

#ifdef __cplusplus
}
#endif
#endif
