#ifndef RK_NPU_RK3562_DIRECT_H
#define RK_NPU_RK3562_DIRECT_H

#include "rk_npu_rk3562.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Incremental direct-buffer path for a fixed single-tile tiled GEMM plan.
 * The plan must be created with dynamic_b = 0, op = 0, gelu = 0, and shapes
 * that fit one M/K/N tile (plan M == requested M, tile_n == N).  prepare()
 * zeroes the plan-owned A buffer, patches the resident weight address and
 * writes the one-task PC chain once.  Callers then write FP16 A into
 * direct_input() using row stride tile_k (K padded to a multiple of 32;
 * padding rows/columns stay zero), call direct_run(), and read FP32 C from
 * direct_output() using row stride N (M rows meaningful). */
int rk_npu_rk3562_gemm_plan_direct_prepare(rk_npu_rk3562_gemm_plan* plan, int M);
void* rk_npu_rk3562_gemm_plan_direct_input(const rk_npu_rk3562_gemm_plan* plan);
const float* rk_npu_rk3562_gemm_plan_direct_output(const rk_npu_rk3562_gemm_plan* plan);
int rk_npu_rk3562_gemm_plan_direct_run(rk_npu_rk3562_gemm_plan* plan, int M,
                                       int sync_output);

/* Incremental direct-buffer path for a reusable independent-item GEMM chain
 * whose items each fit one M/K/N tile.  prepare() validates the chain and
 * zeroes the per-item A buffers.  Callers write FP16 A through direct_input()
 * with row stride *tile_k (K padding columns and M padding rows stay zero),
 * call direct_run() once for all items, then read FP32 C from direct_output()
 * with row stride *row_stride. */
int rk_npu_rk3562_f16_chain_ws_direct_prepare(rk_npu_rk3562_f16_chain_ws* ws);
void* rk_npu_rk3562_f16_chain_ws_direct_input(
    const rk_npu_rk3562_f16_chain_ws* ws, int index, int* tile_k);
const float* rk_npu_rk3562_f16_chain_ws_direct_output(
    const rk_npu_rk3562_f16_chain_ws* ws, int index, int* row_stride);
int rk_npu_rk3562_f16_chain_ws_direct_run(rk_npu_rk3562_f16_chain_ws* ws,
                                          int count);

#ifdef __cplusplus
}
#endif

#endif
