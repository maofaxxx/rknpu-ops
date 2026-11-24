#ifndef RK_NPU_RK3562_GEMM_H
#define RK_NPU_RK3562_GEMM_H

#include "rk_npu_common.h"

namespace rknpu2_matmul_open::rk3562 {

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
