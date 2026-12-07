#ifndef RK_NPU_RK3562_SOFTMAX_H
#define RK_NPU_RK3562_SOFTMAX_H

#include "rk_npu_common.h"
#include "rk_npu_internal.h"
#include <cstddef>
#include <cstdint>

namespace rknpu2_matmul_open::rk3562 {

// NC1HWC0 surface stride is always 16 rows per slice (one DPU/CNA tile).
constexpr int SoftmaxSliceRows = 16;
constexpr int SoftmaxMaxCols = 4096;
constexpr float SoftmaxMaskBias = -10000.0f;

inline size_t softmax_nc1hwc0_offset(int row, int col, int slice_rows = SoftmaxSliceRows) {
    const int slice = row / slice_rows;
    const int r = row % slice_rows;
    return size_t(slice) * 0; // helper below takes cols_pad8
    (void)col;
    (void)r;
}

// Offset in FP16 elements inside a sliced NC1HWC0 buffer where each 16-row slice
// is stored contiguously as [ceil(cols/8), 16, 8].
inline size_t softmax_sliced_offset(int row, int col, int cols_pad8) {
    const int slice = row / SoftmaxSliceRows;
    const int r = row % SoftmaxSliceRows;
    const size_t slice_elems = size_t(cols_pad8) * SoftmaxSliceRows;
    return size_t(slice) * slice_elems + (size_t(col / 8) * SoftmaxSliceRows + size_t(r)) * 8 + size_t(col % 8);
}

inline size_t softmax_sliced_bytes(int rows, int cols) {
    const int slices = (rows + SoftmaxSliceRows - 1) / SoftmaxSliceRows;
    const int cols_pad8 = align_up(cols, 8);
    return size_t(slices) * size_t(cols_pad8) * SoftmaxSliceRows * sizeof(uint16_t);
}

// Individual parameterized RK3562 DPU/CNA softmax task body emitters.
// Each emits a self-contained register body (excluding the 4 PC-chain tail words).
void emit_rk3562_dpu_add_mask(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t mask_bias_dma, uint32_t dst_dma);
void emit_rk3562_dpu_mul_mask(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t mask_mul_dma, uint32_t dst_dma);
void emit_rk3562_dpu_row_max(uint64_t* w, int rows_eff, int K, int S,
                             uint32_t src_dma, uint32_t dst_dma);
void emit_rk3562_cna_bcast_max_1surf(uint64_t* w, int rows_eff, int S,
                                     uint32_t src_dma, uint32_t ones_w_dma, uint32_t dst_dma);
void emit_rk3562_dpu_sub_bcast(uint64_t* w, int rows, int K, int S,
                               uint32_t src_dma, uint32_t max_1s_dma, uint32_t dst_dma);
void emit_rk3562_dpu_lut_load_q15_exp(uint64_t* w, uint32_t dummy_dma);
void emit_rk3562_dpu_lut_exp_q15(uint64_t* w, int rows, int K, int S,
                                 uint32_t src_dma, uint32_t dst_dma);
void emit_rk3562_cna_row_sum8(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t ones_w_dma, uint32_t dst_dma);
void emit_rk3562_dpu_div_bcast(uint64_t* w, int rows, int K, int S,
                               uint32_t exp_dma, uint32_t sum_1s_dma, uint32_t dst_dma);

// Reusable device-resident workspace for RK3562 DPU Softmax.
// Allocates scratch, all-1s weight buffer, command buffer, and task descriptors
// lazily and reuses them across calls with zero per-call allocation.
class Rk3562DpuSoftmaxWorkspace {
public:
    Rk3562DpuSoftmaxWorkspace() = default;
    ~Rk3562DpuSoftmaxWorkspace();
    Rk3562DpuSoftmaxWorkspace(const Rk3562DpuSoftmaxWorkspace&) = delete;
    Rk3562DpuSoftmaxWorkspace& operator=(const Rk3562DpuSoftmaxWorkspace&) = delete;

    // Run device-resident FP16 Softmax on sliced NC1HWC0 buffers:
    //   input:  [slices, ceil(cols/8), 16, 8] FP16
    //   mask_bias (optional): same layout, 0.0 for allowed, -10000.0 for masked
    //   mask_mul  (optional): same layout, 1.0 for allowed, 0.0 for masked/padded
    //   output: same layout, true FP16 probabilities in [0, 1]
    // Caller owns input/mask/output cache sync.
    int run(rk_npu_iommu_domain* domain, int rows, int cols,
            const rk_npu_mem* input, const rk_npu_mem* mask_bias,
            const rk_npu_mem* mask_mul, const rk_npu_mem* output,
            bool load_lut = true);

private:
    int ensure(rk_npu_iommu_domain* domain, int slices, int cols_pad8, int max_tasks);

    rk_npu_iommu_domain* domain_ = nullptr;
    rk_npu_ctx* ctx_ = nullptr;
    rk_npu_mem scratch_a_{};   // 1-slice tensor scratch (masked / sub / exp)
    rk_npu_mem scratch_b_{};   // 1-slice tensor scratch (exp)
    rk_npu_mem scratch_s_{};   // scalar scratch (max_raw, max_1s, sum_1s, dummy)
    rk_npu_mem ones_w_{};      // all-1s FP16 weights for CNA bcast & row-sum
    rk_npu_mem commands_{};    // PC-chained command buffer
    rk_npu_mem tasks_{};       // rknpu_task descriptor array (KERNEL_MAPPING)
    size_t tensor_cap_ = 0;
    size_t weight_cap_ = 0;
    size_t cmd_words_cap_ = 0;
    int tasks_cap_ = 0;
};

}  // namespace rknpu2_matmul_open::rk3562

#endif
