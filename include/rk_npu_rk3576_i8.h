#ifndef RK_NPU_RK3576_I8_H
#define RK_NPU_RK3576_I8_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RK3576 int8 x int8 -> int32 GEMM (exact integer accumulators).
 *
 * A is row-major [M][K] int8. B is row-major [N][K] int8 (row n is the n-th
 * output column over K). C is row-major [M][N] int32 and receives
 *     C[m][n] = sum_{k=0}^{K-1} A[m][k] * B[n][k]
 * with no bias or requantization.
 *
 * Constraints: K and N are positive multiples of 32; M >= 1; and the single
 * full-plane task must fit the CBUF window, M * ceil(K/64) <= 4096.
 * The kernel uses the dense int32 writer on RK3576's whole output stage, which
 * raises its own DPU completion and does not trigger the wide-output hazard. */
int rk_npu_rk3576_i8_gemm_i32(rk_npu_iommu_domain* domain, int M, int K, int N,
                              const int8_t* A, const int8_t* B, int32_t* C);

/* Same GEMM with B supplied as row-major [K][N] int8. */
int rk_npu_rk3576_i8_gemm_i32_kn(rk_npu_iommu_domain* domain, int M, int K, int N,
                                 const int8_t* A, const int8_t* B_kn, int32_t* C);

/* Persistent packed weight cube for B[N][K]. K and N must be multiples of 32;
 * cube->capacity must be at least K*N bytes. The cube belongs to the caller
 * and is freed with rk_npu_mem_free. */
int rk_npu_rk3576_i8_pack_b(rk_npu_iommu_domain* domain, int K, int N,
                            const int8_t* B, rk_npu_mem* cube);
int rk_npu_rk3576_i8_gemm_i32_cube(rk_npu_iommu_domain* domain, int M, int K, int N,
                                   const int8_t* A, const rk_npu_mem* b_cube,
                                   int32_t* C);

#ifdef __cplusplus
}
#endif

#endif /* RK_NPU_RK3576_I8_H */
