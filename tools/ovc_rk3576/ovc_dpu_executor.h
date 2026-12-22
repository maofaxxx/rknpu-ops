#pragma once

#include "ovc_dpu_plan.h"
#include "rk3576_multi_target_runtime.h"

// Uses the validated RK3576 multi-target PC-chain backend. Inputs/outputs are
// host tensors at this integration boundary; intermediate tasks stay on NPU.
class OvcDpuExecutor {
public:
    OvcDpuExecutor(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain, OvcDpuProgram program);
    int run(const float* const* inputs, float* const* outputs);
    int run_half(const uint16_t* const* inputs,uint16_t* const* outputs);
private:
    OvcDpuProgram program_;
    MtGraphRuntime runtime_;
};
