#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_ops.h"

/* Compile-only coverage for the RK3562 public API, including the attention
 * mask, resident quantized weight and packed MoE entries. */
int main(void) {
    rk_npu_rk3562_attention_mask mask = {0, 0, 0, 0};
    rk_npu_rk3562_expert_packed expert = {0, 0, 0, 0, 0};
    (void)mask;
    (void)expert;
    (void)rk_npu_rk3562_attention_f16_ex;
    (void)rk_npu_rk3562_attention_f16_half;
    (void)rk_npu_rk3562_quant_b_create;
    (void)rk_npu_rk3562_quant_b_upload;
    (void)rk_npu_rk3562_quant_b_free;
    (void)rk_npu_rk3562_quant_b_info_get;
    (void)rk_npu_rk3562_quant_b_export;
    (void)rk_npu_rk3562_quant_b_import;
    (void)rk_npu_rk3562_quant_f32_packed;
    (void)rk_npu_rk3562_quant_f16_packed;
    (void)rk_npu_rk3562_flatquant_f32_packed;
    (void)rk_npu_rk3562_flatquant_f16_packed;
    (void)rk_npu_rk3562_w4a8_swiglu_packed;
    (void)rk_npu_rk3562_w4a8_ffn_packed;
    (void)rk_npu_rk3562_moe_workspace_create;
    (void)rk_npu_rk3562_moe_workspace_free;
    (void)rk_npu_rk3562_moe_f32_packed;
    (void)rk_npu_rk3562_moe_i8_packed;
    (void)rk_npu_rk3562_add_f16;
    (void)rk_npu_rk3562_silu_f16;
    (void)rk_npu_rk3562_swiglu_f16;
    (void)rk_npu_rk3562_softmax_f32;
    (void)rk_npu_rk3562_rope_f16;
    (void)rk_npu_rk3562_reduce_sum_f16;
    (void)rk_npu_rk3562_transpose_f16;
    (void)rk_npu_rk3562_gather_rows_f16;
    (void)rk_npu_rk3562_quant_i8_f16;
    (void)rk_npu_rk3562_dequant_i8_f32;
    return 0;
}
