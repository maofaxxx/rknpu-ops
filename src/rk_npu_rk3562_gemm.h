#ifndef RK_NPU_RK3562_GEMM_H
#define RK_NPU_RK3562_GEMM_H

#include "rk_npu_common.h"

struct rk_npu_rk3562_quant_b;
struct rk_npu_rk3562_packed_b;

namespace rknpu2_matmul_open::rk3562 {

int gram_fp16(rk_npu_iommu_domain* domain, int rows, int columns, const uint16_t* a, float* c);

/* FP16 A[M,K] times B stored as [N,K] (the attention key layout), FP32 output.
 * Avoids materializing a transposed K tile on the CPU. */
int f16f16f32_transpose_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                          const uint16_t* a, const uint16_t* b, float* c);

/* INT4-range codes [-8,7] times a resident packed weight, with caller-provided
 * per-row and per-column scales.  Used by the FlatQuant packed entry points. */
int i4_codes_packed(rk_npu_iommu_domain* domain, int M, int N, int K,
                    const int8_t* codes, const float* row_scales,
                    const float* col_scales, const rk_npu_rk3562_quant_b* packed,
                    float* c);

/* FP16 A times resident CNA-packed B, FP32 or FP16 output. */
int f16f16f32_packed_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                       const uint16_t* a, const rk_npu_rk3562_packed_b* packed, float* c);
int f16f16f16_packed_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                       const uint16_t* a, const rk_npu_rk3562_packed_b* packed, uint16_t* c);

// Scratch for a series of TF32 GEMMs in a single serialized GDN call.
class Tf32GemmWorkspace {
public:
    Tf32GemmWorkspace() = default;
    ~Tf32GemmWorkspace();
    Tf32GemmWorkspace(const Tf32GemmWorkspace&) = delete;
    Tf32GemmWorkspace& operator=(const Tf32GemmWorkspace&) = delete;

    int run(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
            const float* a, const float* b, float* c);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace rknpu2_matmul_open::rk3562

#endif
