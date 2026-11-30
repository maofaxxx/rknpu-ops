/*
 * RK356x does not have the captured RK3562 depthwise-separable packet yet.
 * The SCNet path checks rk_npu_dw_sep_f16_supported() and falls back to the
 * CPU depthwise + pointwise GEMM path.  Keep the ABI so callers link.
 */
#include "rk_npu_dw_sep_f16.h"

extern "C" int rk_npu_dw_sep_f16_supported(const rk_npu_dw_sep_config*) {
    return 0;
}

extern "C" rk_npu_dw_sep_f16* rk_npu_dw_sep_f16_create(
    rk_npu_iommu_domain*, const rk_npu_dw_sep_config*,
    const rk_npu_dw_sep_weights*) {
    return nullptr;
}

extern "C" int rk_npu_dw_sep_f16_run(rk_npu_dw_sep_f16*, const float*, float*) {
    return RK_NPU_ERR_PARAM;
}

extern "C" int rk_npu_dw_sep_f16_run_h(rk_npu_dw_sep_f16*, const uint16_t*,
                                       uint16_t*) {
    return RK_NPU_ERR_PARAM;
}

extern "C" void rk_npu_dw_sep_f16_free(rk_npu_dw_sep_f16*) {}

extern "C" int rk_npu_dw_sep_f16_read_middle(rk_npu_dw_sep_f16*, uint16_t*,
                                             size_t) {
    return 0;
}
