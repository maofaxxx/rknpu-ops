#include "rk_npu_rk3562_softmax.h"
#include "rk_npu_rk3562_ops.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/ioctl.h>

namespace rknpu2_matmul_open::rk3562 {

namespace {

using rknpu2_matmul_open::bits::float_to_half;

void fill_dpu82_defaults(uint64_t* w) {
    int i = 0;
    w[i++] = E(T_DPU, 0x4004, 0x0000000e);
    w[i++] = E(T_RDMA, 0x5004, 0x0000000e);
    w[i++] = E(T_DPU, 0x400c, 0x000001e5);
    w[i++] = E(T_DPU, 0x4010, 0x40000002);
    w[i++] = E(T_DPU, 0x4014, 0x00000000);
    w[i++] = E(T_DPU, 0x4018, 0x00000000);
    w[i++] = E(T_DPU, 0x401c, 0x00000000);
    w[i++] = E(T_DPU, 0x4020, 0x00000000);
    w[i++] = E(T_DPU, 0x4024, 0x00000000);
    w[i++] = E(T_DPU, 0x4028, 0x00000000);
    w[i++] = E(T_DPU, 0x402c, 0x00000000);
    w[i++] = E(T_DPU, 0x4030, 0x00000001);
    w[i++] = E(T_DPU, 0x4034, 0x00000000);
    w[i++] = E(T_DPU, 0x4038, 0x00000053);
    w[i++] = E(T_DPU, 0x403c, 0x00000000);
    w[i++] = E(T_DPU, 0x4040, 0x00000000);
    w[i++] = E(T_DPU, 0x4044, 0x00000000);
    w[i++] = E(T_DPU, 0x4048, 0x80000000);
    w[i++] = E(T_DPU, 0x404c, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4050, 0x00000002);
    w[i++] = E(T_DPU, 0x4054, 0x00000000);
    w[i++] = E(T_DPU, 0x4058, 0x80000000);
    w[i++] = E(T_DPU, 0x405c, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4060, 0x00000013);
    w[i++] = E(T_DPU, 0x4064, 0x00000000);
    w[i++] = E(T_DPU, 0x4068, 0x00000000);
    w[i++] = E(T_DPU, 0x406c, 0x80000000);
    w[i++] = E(T_DPU, 0x4070, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4074, 0x80000000);
    w[i++] = E(T_DPU, 0x4078, 0x7fffffff);
    w[i++] = E(T_DPU, 0x407c, 0x010041c1);
    w[i++] = E(T_DPU, 0x4080, 0x00000000);
    w[i++] = E(T_DPU, 0x4084, 0x00000001);
    w[i++] = E(T_DPU, 0x4088, 0x80000000);
    w[i++] = E(T_DPU, 0x408c, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4090, 0x00000000);
    w[i++] = E(T_DPU, 0x4094, 0x00000000);
    w[i++] = E(T_DPU, 0x4098, 0x00000000);
    w[i++] = E(T_DPU, 0x409c, 0x00000000);
    w[i++] = E(T_DPU, 0x40a0, 0x00000000);
    w[i++] = E(T_DPU, 0x40a4, 0x80000000);
    w[i++] = E(T_DPU, 0x40a8, 0x7fffffff);
    w[i++] = E(T_DPU, 0x40ac, 0x00000000);
    w[i++] = E(T_DPU, 0x40b0, 0x00010001);
    w[i++] = E(T_DPU, 0x40b4, 0x00000000);
    w[i++] = E(T_DPU, 0x40b8, 0x00000000);
    w[i++] = E(T_DPU, 0x40bc, 0x00000000);
    w[i++] = E(T_DPU, 0x40c0, 0x04440002);
    w[i++] = E(T_DPU, 0x40c8, 0x00000000);
    w[i++] = E(T_DPU, 0x40cc, 0x00000000);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) w[i++] = E(T_DPU, r, 0);
    w[i++] = E(T_RDMA, 0x500c, 0x00000000);
    w[i++] = E(T_RDMA, 0x5010, 0x00000000);
    w[i++] = E(T_RDMA, 0x5014, 0x00000000);
    w[i++] = E(T_RDMA, 0x5018, 0x00000000);
    w[i++] = E(T_RDMA, 0x501c, 0x00000000);
    w[i++] = E(T_RDMA, 0x5020, 0x00000000);
    w[i++] = E(T_RDMA, 0x5028, 0x00000000);
    w[i++] = E(T_RDMA, 0x502c, 0x00000000);
    w[i++] = E(T_RDMA, 0x5034, 0x00000001);
    w[i++] = E(T_RDMA, 0x5038, 0x00000000);
    w[i++] = E(T_RDMA, 0x5040, 0x00000000);
    w[i++] = E(T_RDMA, 0x5044, 0x00017849);
    w[i++] = E(T_RDMA, 0x5048, 0x00000000);
    w[i++] = E(T_RDMA, 0x504c, 0x00000000);
    w[i++] = E(T_RDMA, 0x5064, 0x00000000);
    w[i++] = E(T_RDMA, 0x506c, 0x00000000);
    w[i++] = E(T_RDMA, 0x5078, 0x00000000);
    w[i++] = E(T_RDMA, 0x507c, 0x00000000);
    w[i++] = E(0x0401, 0x8028, 0x0000000c);
    w[i++] = E(0x0401, 0x802c, 0xffffffff);
}

void set_pc_tail(uint64_t* w, int body_words, uint64_t next_dma,
                 int next_body_words, uint32_t enable_mask) {
    if (next_dma) {
        w[body_words + 0] = E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(next_dma));
        w[body_words + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS,
                              uint32_t((next_body_words + 1) / 2 + 1));
    } else {
        w[body_words + 0] = 0;
        w[body_words + 1] = 0;
    }
    w[body_words + 2] = E(T_VERSION, 0x0000, 0);
    w[body_words + 3] = E(T_PC, R_OPERATION_ENABLE, enable_mask);
}

void fill_cna_dpu_tail(uint64_t* w, int& i, int rows, int S, uint32_t dst_dma,
                       int c_out, bool row_as_width) {
    w[i++] = E(T_DPU, 0x400c, 0x000001e4);
    w[i++] = E(T_DPU, 0x4010, 0x40000002);
    w[i++] = E(T_DPU, 0x4014, 0);
    w[i++] = E(T_DPU, 0x4018, dst_dma);
    w[i++] = E(T_DPU, 0x401c, uint32_t(S));
    w[i++] = E(T_DPU, 0x4020, row_as_width ? uint32_t(rows - 1) : 0u);
    w[i++] = E(T_DPU, 0x4024, row_as_width ? 0u : uint32_t(rows - 1));
    w[i++] = E(T_DPU, 0x4028, 0);
    w[i++] = E(T_DPU, 0x402c, uint32_t(c_out - 1));
    w[i++] = E(T_DPU, 0x4030, (uint32_t(c_out - 1) << 16) | 1u);
    w[i++] = E(T_DPU, 0x4034, row_as_width ? uint32_t(rows - 1) : (uint32_t(rows - 1) << 16));
    w[i++] = E(T_DPU, 0x4038, 0x00000053);
    w[i++] = E(T_DPU, 0x403c, 0);
    w[i++] = E(T_DPU, 0x4040, 0);
    w[i++] = E(T_DPU, 0x4044, 0);
    w[i++] = E(T_DPU, 0x4048, 0x80000000);
    w[i++] = E(T_DPU, 0x404c, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4050, 0x00000002);
    w[i++] = E(T_DPU, 0x4054, 0);
    w[i++] = E(T_DPU, 0x4058, 0x80000000);
    w[i++] = E(T_DPU, 0x405c, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4060, 0x00000013);
    w[i++] = E(T_DPU, 0x4064, 0);
    w[i++] = E(T_DPU, 0x4068, 0);
    w[i++] = E(T_DPU, 0x406c, 0x80000000);
    w[i++] = E(T_DPU, 0x4070, 0x7fffffff);
    w[i++] = E(T_DPU, 0x4074, 0x80000000);
    w[i++] = E(T_DPU, 0x4078, 0x7fffffff);
    w[i++] = E(T_DPU, 0x407c, 0x010041c1);
    w[i++] = E(T_DPU, 0x4080, 0);
    w[i++] = E(T_DPU, 0x4084, 0x00000001);
    w[i++] = E(T_DPU, 0x4088, 0x80000000);
    w[i++] = E(T_DPU, 0x408c, 0x7fffffff);
    for (uint32_t r = 0x4090; r <= 0x40a0; r += 4) w[i++] = E(T_DPU, r, 0);
    w[i++] = E(T_DPU, 0x40a4, 0x80000000);
    w[i++] = E(T_DPU, 0x40a8, 0x7fffffff);
    w[i++] = E(T_DPU, 0x40ac, 0);
    w[i++] = E(T_DPU, 0x40b0, 0x00010001);
    w[i++] = E(T_DPU, 0x40b4, 0);
    w[i++] = E(T_DPU, 0x40b8, uint32_t(S));
    w[i++] = E(T_DPU, 0x40bc, 0);
    w[i++] = E(T_DPU, 0x40c0, 0x04440102);
    w[i++] = E(T_DPU, 0x40c8, 0);
    w[i++] = E(T_DPU, 0x40cc, 0);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) w[i++] = E(T_DPU, r, 0);
    w[i++] = E(0x0401, 0x8028, 0x0000000c);
    w[i++] = E(0x0401, 0x802c, 0xffffffff);
}

bool valid_dev_mem(rk_npu_iommu_domain* domain, const rk_npu_mem* mem, size_t bytes) {
    if (!mem || !mem->handle || mem->ctx_id != domain->ctx->id || !mem->dma_addr ||
        (mem->dma_addr & 15u) || mem->dma_addr > UINT32_MAX ||
        bytes > (UINT64_C(1) << 32) - mem->dma_addr || mem->size < bytes)
        return false;
    return mem->iommu_domain_id == domain->id;
}

}  // namespace

void emit_rk3562_dpu_add_mask(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t mask_bias_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, uint32_t(S));
    w[8]  = E(T_DPU, 0x4024, uint32_t(rows - 1));
    w[10] = E(T_DPU, 0x402c, uint32_t(K_pad8 - 1));
    w[11] = E(T_DPU, 0x4030, (uint32_t(K_pad8 - 1) << 16) | 1u);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows - 1) << 16);
    w[30] = E(T_DPU, 0x407c, 0x0002c0c0); // EW ADD
    w[45] = E(T_DPU, 0x40b8, uint32_t(S));
    w[63] = E(T_RDMA, 0x5010, uint32_t(rows - 1));
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, src_dma);
    w[70] = E(T_RDMA, 0x5034, 0x40000008u);
    w[71] = E(T_RDMA, 0x5038, mask_bias_dma);
    w[72] = E(T_RDMA, 0x5040, uint32_t(S));
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows));
    w[77] = E(T_RDMA, 0x506c, uint32_t(S - rows));
}

void emit_rk3562_dpu_mul_mask(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t mask_mul_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, uint32_t(S));
    w[8]  = E(T_DPU, 0x4024, uint32_t(rows - 1));
    w[10] = E(T_DPU, 0x402c, uint32_t(K_pad8 - 1));
    w[11] = E(T_DPU, 0x4030, (uint32_t(K_pad8 - 1) << 16) | 1u);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows - 1) << 16);
    w[30] = E(T_DPU, 0x407c, 0x01004194); // EW MUL
    w[45] = E(T_DPU, 0x40b8, uint32_t(S));
    w[63] = E(T_RDMA, 0x5010, uint32_t(rows - 1));
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, src_dma);
    w[70] = E(T_RDMA, 0x5034, 0x40000008u);
    w[71] = E(T_RDMA, 0x5038, mask_mul_dma);
    w[72] = E(T_RDMA, 0x5040, uint32_t(S));
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows));
    w[77] = E(T_RDMA, 0x506c, uint32_t(S - rows));
}

void emit_rk3562_dpu_row_max(uint64_t* w, int rows_eff, int K, int S,
                             uint32_t src_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[2]  = E(T_DPU, 0x400c, 0x020001e5);
    w[3]  = E(T_DPU, 0x4010, 0x40000002);
    w[4]  = E(T_DPU, 0x4014, 0x0000fbff); // -65504.0 FP16 pad
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, 0x00000000);
    w[7]  = E(T_DPU, 0x4020, uint32_t(rows_eff - 1));
    w[8]  = E(T_DPU, 0x4024, 0x01c00000); // hardware channel-max reduce
    w[10] = E(T_DPU, 0x402c, uint32_t(K_pad8 - 1));
    w[11] = E(T_DPU, 0x4030, 0x00000001);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows_eff - 1));
    w[44] = E(T_DPU, 0x40b4, 0x40000000);
    w[48] = E(T_DPU, 0x40c8, uint32_t((rows_eff + 7) / 8));
    w[62] = E(T_RDMA, 0x500c, uint32_t(rows_eff - 1));
    w[63] = E(T_RDMA, 0x5010, 0x00000000);
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, src_dma);
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows_eff));
}

void emit_rk3562_cna_bcast_max_1surf(uint64_t* w, int rows_eff, int S,
                                     uint32_t src_dma, uint32_t ones_w_dma, uint32_t dst_dma) {
    const int r_blk8 = (rows_eff + 7) / 8;
    int i = 0;
    w[i++] = E(T_CNA,  0x1004, 0x0000000e);
    w[i++] = E(T_CORE, 0x3004, 0x0000000e);
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_DPU,  0x4004, 0x0000000e);
    w[i++] = E(T_CNA,  0x100c, 0x34208122);
    w[i++] = E(T_CNA,  0x1010, 0x000003ff);
    w[i++] = E(T_CNA,  0x1014, 0x00000009);
    w[i++] = E(T_CNA,  0x1018, 0x00180707);
    w[i++] = E(T_CNA,  0x101c, 0x00000040);
    w[i++] = E(T_CNA,  0x1020, 0x20000008);
    w[i++] = E(T_CNA,  0x1024, 0x01010008);
    w[i++] = E(T_CNA,  0x1028, 0x00000001);
    w[i++] = E(T_CNA,  0x102c, (uint32_t(rows_eff) << 16) | 1u);
    w[i++] = E(T_CNA,  0x1030, uint32_t(rows_eff));
    w[i++] = E(T_CNA,  0x1034, uint32_t(rows_eff));
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_CNA,  0x103c, uint32_t(r_blk8) << 16);
    w[i++] = E(T_CNA,  0x1040, 0x0e000000);
    w[i++] = E(T_CNA,  0x1044, 0x00010001);
    w[i++] = E(T_CNA,  0x1048, 0x000000e9);
    w[i++] = E(T_CNA,  0x104c, 0x00014000);
    w[i++] = E(T_CNA,  0x1050, 0x00010001);
    for (uint32_t r : {0x1054u, 0x1058u, 0x105cu, 0x1060u, 0x1064u, 0x1068u}) w[i++] = E(T_CNA, r, 0);
    w[i++] = E(T_CNA,  0x106c, 0x00000020);
    w[i++] = E(T_CNA,  0x1070, 0);
    w[i++] = E(T_CNA,  0x1074, 0);
    w[i++] = E(T_CNA,  0x1078, (uint32_t(r_blk8) << 16) | 1u);
    w[i++] = E(T_CNA,  0x107c, 0x00000001);
    w[i++] = E(T_CNA,  0x1080, 0);
    w[i++] = E(T_CNA,  0x1084, 0);
    w[i++] = E(T_CNA,  0x1088, src_dma);
    w[i++] = E(T_CNA,  0x108c, 0x800f400f);
    w[i++] = E(T_CNA,  0x1090, uint32_t(r_blk8));
    w[i++] = E(T_CNA,  0x1094, uint32_t(r_blk8));
    w[i++] = E(T_CNA,  0x1098, uint32_t(r_blk8));
    w[i++] = E(T_CNA,  0x1100, 0);
    w[i++] = E(T_CNA,  0x1104, 0);
    w[i++] = E(T_CNA,  0x1110, ones_w_dma);
    w[i++] = E(T_CNA,  0x1140, 0);
    w[i++] = E(T_CNA,  0x1144, 0);
    w[i++] = E(T_CNA,  0x118c, 0x00010001);
    w[i++] = E(T_CORE, 0x3018, 0x00000200);
    w[i++] = E(T_CORE, 0x301c, uint32_t(rows_eff - 1));
    w[i++] = E(T_CORE, 0x3020, 0x00000007);
    w[i++] = E(T_CORE, 0x3024, 0);
    fill_cna_dpu_tail(w, i, rows_eff, S, dst_dma, 8, /*row_as_width=*/true);
}

void emit_rk3562_dpu_sub_bcast(uint64_t* w, int rows, int K, int S,
                               uint32_t src_dma, uint32_t max_1s_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, uint32_t(S));
    w[8]  = E(T_DPU, 0x4024, uint32_t(rows - 1));
    w[10] = E(T_DPU, 0x402c, uint32_t(K_pad8 - 1));
    w[11] = E(T_DPU, 0x4030, (uint32_t(K_pad8 - 1) << 16) | 1u);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows - 1) << 16);
    w[30] = E(T_DPU, 0x407c, 0x0004c0c0); // EW MINUS
    w[45] = E(T_DPU, 0x40b8, uint32_t(S));
    w[63] = E(T_RDMA, 0x5010, uint32_t(rows - 1));
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, src_dma);
    w[70] = E(T_RDMA, 0x5034, 0x40000008u);
    w[71] = E(T_RDMA, 0x5038, max_1s_dma);
    w[72] = E(T_RDMA, 0x5040, 0u);
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows));
    w[77] = E(T_RDMA, 0x506c, uint32_t(-rows));
}

void emit_rk3562_dpu_lut_load_q15_exp(uint64_t* w, uint32_t dummy_dma) {
    fill_dpu82_defaults(w);
    w[3]  = E(T_DPU, 0x4010, 0x00000000);
    w[5]  = E(T_DPU, 0x4018, dummy_dma);
    w[6]  = E(T_DPU, 0x401c, 0x00000001);
    w[10] = E(T_DPU, 0x402c, 0x0000000f);
    w[11] = E(T_DPU, 0x4030, 0x000f0003);
    w[45] = E(T_DPU, 0x40b8, 0x00000001);
    w[52] = E(T_DPU, 0x4108, 0x00000001);
    w[64] = E(T_RDMA, 0x5014, 0x0000000f);
    w[65] = E(T_RDMA, 0x5018, dummy_dma);
    w[73] = E(T_RDMA, 0x5044, 0x00007809);
    int idx = 82;
    w[idx++] = E(T_DPU, 0x4100, 0x00020000);
    for (int i = 0; i <= 512; ++i) {
        const double x = -10.0 + (5.0 * i) / 512.0;
        const int v = (i == 0) ? 0 : int(std::llround(32767.0 * std::exp(x)));
        w[idx++] = E(T_DPU, 0x4104, uint32_t(std::clamp(v, 0, 32767)));
    }
    w[idx++] = E(T_DPU, 0x4100, 0x00030000);
    for (int i = 0; i <= 512; ++i) {
        const double x = -5.0 + (5.0 * i) / 512.0;
        const int v = int(std::llround(32767.0 * std::exp(x)));
        w[idx++] = E(T_DPU, 0x4104, uint32_t(std::clamp(v, 0, 32767)));
    }
}

void emit_rk3562_dpu_lut_exp_q15(uint64_t* w, int rows, int K, int S,
                                 uint32_t src_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[0]  = E(T_DPU, 0x4004, 0x00000030);
    w[1]  = E(T_RDMA, 0x5004, 0x00000030);
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, uint32_t(S));
    w[8]  = E(T_DPU, 0x4024, uint32_t(rows - 1));
    w[10] = E(T_DPU, 0x402c, uint32_t(K_pad8 - 1));
    w[11] = E(T_DPU, 0x4030, (uint32_t(K_pad8 - 1) << 16) | 1u);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows - 1) << 16);
    w[23] = E(T_DPU, 0x4060, 0x00020000);
    w[24] = E(T_DPU, 0x4064, 0x40a00000); // +5.0 (maps [-10,0] -> [-5,+5])
    w[25] = E(T_DPU, 0x4068, 0x6a660000); // *3276 (maps [-5,+5] -> [-16380,+16380])
    w[30] = E(T_DPU, 0x407c, 0x01004140);
    w[42] = E(T_DPU, 0x40ac, 0x00000001);
    w[43] = E(T_DPU, 0x40b0, 0x00014000);
    w[44] = E(T_DPU, 0x40b4, 0x0000f00e); // minus_exp=15 (/32768 -> true FP16 [0,1])
    w[45] = E(T_DPU, 0x40b8, uint32_t(S));
    w[49] = E(T_DPU, 0x40cc, 0x00000010);
    w[52] = E(T_DPU, 0x4108, 0x00000160);
    w[53] = E(T_DPU, 0x410c, 0x00050500);
    w[54] = E(T_DPU, 0x4110, 0xffffc000);
    w[57] = E(T_DPU, 0x411c, 0x00004000);
    w[63] = E(T_RDMA, 0x5010, uint32_t(rows - 1));
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, src_dma);
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows));
}

void emit_rk3562_cna_row_sum8(uint64_t* w, int rows, int K, int S,
                              uint32_t src_dma, uint32_t ones_w_dma, uint32_t dst_dma) {
    const int K_pad32 = align_up(K, 32);
    const int k_blk32 = K_pad32 / 32;
    const uint32_t k_bytes = uint32_t(K_pad32 * 2);
    const uint32_t weight_bytes = uint32_t(8 * k_bytes);
    // Reserve sufficient CBUF banks for weights when K_pad32 > 2048 (weight_bytes > 32 KiB).
    const uint32_t data_banks = (weight_bytes > 32768u) ? 5u : 7u;
    const uint32_t r1010 = (K_pad32 <= 128) ? 0x000000bcu : (K_pad32 <= 512 ? 0x0000005cu : 0x00000044u);
    int i = 0;
    w[i++] = E(T_CNA,  0x1004, 0x0000000e);
    w[i++] = E(T_CORE, 0x3004, 0x0000000e);
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_DPU,  0x4004, 0x0000000e);
    w[i++] = E(T_CNA,  0x100c, 0x10200120);
    w[i++] = E(T_CNA,  0x1010, r1010);
    w[i++] = E(T_CNA,  0x1014, 0x00000009);
    w[i++] = E(T_CNA,  0x1018, 0x00180000u | (data_banks << 8) | data_banks);
    w[i++] = E(T_CNA,  0x101c, weight_bytes);
    w[i++] = E(T_CNA,  0x1020, 0x20000000u | k_bytes);
    w[i++] = E(T_CNA,  0x1024, 0x01010008);
    w[i++] = E(T_CNA,  0x1028, uint32_t(K_pad32));
    w[i++] = E(T_CNA,  0x102c, (1u << 16) | uint32_t(rows));
    w[i++] = E(T_CNA,  0x1030, 0x00000001);
    w[i++] = E(T_CNA,  0x1034, uint32_t(rows));
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_CNA,  0x103c, uint32_t(k_blk32) << 16);
    w[i++] = E(T_CNA,  0x1040, data_banks << 25);
    w[i++] = E(T_CNA,  0x1044, (1u << 16) | uint32_t(k_blk32));
    w[i++] = E(T_CNA,  0x1048, 0x0000000b);
    w[i++] = E(T_CNA,  0x104c, 0x00010001);
    w[i++] = E(T_CNA,  0x1050, 0x00010001);
    for (uint32_t r : {0x1054u, 0x1058u, 0x105cu, 0x1060u, 0x1064u, 0x1068u}) w[i++] = E(T_CNA, r, 0);
    w[i++] = E(T_CNA,  0x106c, 0x00000020);
    w[i++] = E(T_CNA,  0x1070, 0);
    w[i++] = E(T_CNA,  0x1074, 0);
    w[i++] = E(T_CNA,  0x1078, (1u << 16) | uint32_t(rows));
    w[i++] = E(T_CNA,  0x107c, uint32_t(K_pad32));
    w[i++] = E(T_CNA,  0x1080, 0);
    w[i++] = E(T_CNA,  0x1084, 0);
    w[i++] = E(T_CNA,  0x1088, src_dma);
    w[i++] = E(T_CNA,  0x108c, 0x000f400f);
    w[i++] = E(T_CNA,  0x1090, 0x00000004);
    w[i++] = E(T_CNA,  0x1094, uint32_t(S));
    w[i++] = E(T_CNA,  0x1098, uint32_t(S));
    w[i++] = E(T_CNA,  0x1100, 0);
    w[i++] = E(T_CNA,  0x1104, 0);
    w[i++] = E(T_CNA,  0x1110, ones_w_dma);
    w[i++] = E(T_CNA,  0x1140, 0);
    w[i++] = E(T_CNA,  0x1144, 0);
    w[i++] = E(T_CNA,  0x118c, 0);
    w[i++] = E(T_CORE, 0x3018, 0x00000200);
    w[i++] = E(T_CORE, 0x301c, uint32_t(rows - 1) << 16);
    w[i++] = E(T_CORE, 0x3020, 0x00000007);
    w[i++] = E(T_CORE, 0x3024, 0);
    fill_cna_dpu_tail(w, i, rows, S, dst_dma, 8, /*row_as_width=*/false);
}

void emit_rk3562_dpu_div_bcast(uint64_t* w, int rows, int K, int S,
                               uint32_t exp_dma, uint32_t sum_1s_dma, uint32_t dst_dma) {
    const int K_pad8 = align_up(K, 8);
    fill_dpu82_defaults(w);
    w[3]  = E(T_DPU, 0x4010, 0x20000001);
    w[5]  = E(T_DPU, 0x4018, dst_dma);
    w[6]  = E(T_DPU, 0x401c, uint32_t(S));
    w[8]  = E(T_DPU, 0x4024, uint32_t(rows - 1));
    w[10] = E(T_DPU, 0x402c, uint32_t(K - 1));
    w[11] = E(T_DPU, 0x4030, (uint32_t(K - 1) << 16) | 1u);
    w[12] = E(T_DPU, 0x4034, uint32_t(rows - 1) << 16);
    w[30] = E(T_DPU, 0x407c, 0x010421c8); // EW DIV
    w[43] = E(T_DPU, 0x40b0, 0x00000001);
    w[45] = E(T_DPU, 0x40b8, uint32_t(S));
    w[63] = E(T_RDMA, 0x5010, uint32_t(rows - 1));
    w[64] = E(T_RDMA, 0x5014, uint32_t(K_pad8 - 1));
    w[65] = E(T_RDMA, 0x5018, exp_dma);
    w[70] = E(T_RDMA, 0x5034, 0x40000008u);
    w[71] = E(T_RDMA, 0x5038, sum_1s_dma);
    w[72] = E(T_RDMA, 0x5040, 0u);
    w[73] = E(T_RDMA, 0x5044, 0x0000f821);
    w[75] = E(T_RDMA, 0x504c, uint32_t(S - rows));
    w[77] = E(T_RDMA, 0x506c, uint32_t(-rows));
}

Rk3562DpuSoftmaxWorkspace::~Rk3562DpuSoftmaxWorkspace() {
    if (!ctx_) return;
    if (tasks_.handle) rk_npu_mem_free(ctx_, &tasks_);
    if (commands_.handle) rk_npu_mem_free(ctx_, &commands_);
    if (ones_w_.handle) rk_npu_mem_free(ctx_, &ones_w_);
    if (scratch_s_.handle) rk_npu_mem_free(ctx_, &scratch_s_);
    if (scratch_b_.handle) rk_npu_mem_free(ctx_, &scratch_b_);
    if (scratch_a_.handle) rk_npu_mem_free(ctx_, &scratch_a_);
}

int Rk3562DpuSoftmaxWorkspace::ensure(rk_npu_iommu_domain* domain, int slices,
                                      int cols_pad8, int max_tasks) {
    if (domain_ && domain_ != domain) return RK_NPU_ERR_DOMAIN;
    domain_ = domain;
    ctx_ = domain->ctx;

    const int cols_pad32 = align_up(cols_pad8, 32);
    const size_t slice_bytes = size_t(cols_pad32) * SoftmaxSliceRows * sizeof(uint16_t);
    if (slice_bytes > tensor_cap_) {
        if (scratch_a_.handle) rk_npu_mem_free(ctx_, &scratch_a_);
        if (scratch_b_.handle) rk_npu_mem_free(ctx_, &scratch_b_);
        scratch_a_ = {};
        scratch_b_ = {};
        int rc = rk_npu_mem_alloc(domain, slice_bytes, RK_NPU_MEM_DATA_DEFAULT, &scratch_a_);
        if (!rc) rc = rk_npu_mem_alloc(domain, slice_bytes, RK_NPU_MEM_DATA_DEFAULT, &scratch_b_);
        if (rc) { tensor_cap_ = 0; return rc; }
        std::memset(scratch_a_.vaddr, 0, slice_bytes);
        std::memset(scratch_b_.vaddr, 0, slice_bytes);
        rk_npu_mem_sync(ctx_, &scratch_a_, RK_NPU_SYNC_TO_DEVICE);
        rk_npu_mem_sync(ctx_, &scratch_b_, RK_NPU_SYNC_TO_DEVICE);
        tensor_cap_ = slice_bytes;
    }

    if (!scratch_s_.handle) {
        // 4 x 256-byte slots: max_raw, max_1s, sum_1s, lut_dummy
        int rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_DATA_DEFAULT, &scratch_s_);
        if (rc) return rc;
    }

    const size_t w_bytes = std::max<size_t>(4096, size_t(8) * size_t(cols_pad32) * sizeof(uint16_t));
    if (w_bytes > weight_cap_) {
        if (ones_w_.handle) rk_npu_mem_free(ctx_, &ones_w_);
        ones_w_ = {};
        int rc = rk_npu_mem_alloc(domain, w_bytes, RK_NPU_MEM_DATA_DEFAULT, &ones_w_);
        if (rc) { weight_cap_ = 0; return rc; }
        std::fill_n(static_cast<uint16_t*>(ones_w_.vaddr), w_bytes / 2, float_to_half(1.0f));
        rc = rk_npu_mem_sync(ctx_, &ones_w_, RK_NPU_SYNC_TO_DEVICE);
        if (rc) { weight_cap_ = 0; return rc; }
        weight_cap_ = w_bytes;
    }

    // Worst-case words: 1120 (LUT load) + slices * 9 * 128
    const size_t need_words = 1120 + size_t(slices) * 9 * 128;
    if (need_words > cmd_words_cap_) {
        if (commands_.handle) rk_npu_mem_free(ctx_, &commands_);
        commands_ = {};
        int rc = rk_npu_mem_alloc(domain, need_words * sizeof(uint64_t),
                                  RK_NPU_MEM_DATA_DEFAULT, &commands_);
        if (rc) { cmd_words_cap_ = 0; return rc; }
        cmd_words_cap_ = need_words;
    }

    if (max_tasks > tasks_cap_) {
        if (tasks_.handle) rk_npu_mem_free(ctx_, &tasks_);
        tasks_ = {};
        int rc = rk_npu_mem_alloc(domain, size_t(max_tasks) * sizeof(rknpu_task),
                                  RK_NPU_MEM_KERNEL_MAPPING, &tasks_);
        if (rc) { tasks_cap_ = 0; return rc; }
        tasks_cap_ = max_tasks;
    }
    return RK_NPU_OK;
}

int Rk3562DpuSoftmaxWorkspace::run(rk_npu_iommu_domain* domain, int rows, int cols,
                                   const rk_npu_mem* input, const rk_npu_mem* mask_bias,
                                   const rk_npu_mem* mask_mul, const rk_npu_mem* output,
                                   bool load_lut) {
    if (!domain || !domain->ctx || rows <= 0 || cols <= 0 || cols > SoftmaxMaxCols)
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;

    constexpr int max_tasks = 4094;
    const int tasks_per_slice = 6 + (mask_bias ? 1 : 0) + (mask_mul ? 1 : 0);
    const int lut_tasks = load_lut ? 1 : 0;
    if (rows > ((max_tasks - lut_tasks) / tasks_per_slice) * SoftmaxSliceRows)
        return RK_NPU_ERR_PARAM;
    const int slices = (rows + SoftmaxSliceRows - 1) / SoftmaxSliceRows;
    const int total_tasks = lut_tasks + slices * tasks_per_slice;
    const int cols_pad8 = align_up(cols, 8);
    const size_t slice_bytes = size_t(cols_pad8) * SoftmaxSliceRows * sizeof(uint16_t);
    const size_t total_bytes = size_t(slices) * slice_bytes;

    if (!valid_dev_mem(domain, input, total_bytes) ||
        !valid_dev_mem(domain, output, total_bytes))
        return RK_NPU_ERR_PARAM;
    if (mask_bias && !valid_dev_mem(domain, mask_bias, total_bytes))
        return RK_NPU_ERR_PARAM;
    if (mask_mul && !valid_dev_mem(domain, mask_mul, total_bytes))
        return RK_NPU_ERR_PARAM;

    int rc = ensure(domain, slices, cols_pad8, total_tasks);
    if (rc != RK_NPU_OK) return rc;

    auto* cmd = static_cast<uint64_t*>(commands_.vaddr);
    auto* tasks = static_cast<rknpu_task*>(tasks_.vaddr);
    std::memset(tasks, 0, size_t(total_tasks) * sizeof(rknpu_task));

    const uint32_t max_raw_dma = uint32_t(scratch_s_.dma_addr + 0x000);
    const uint32_t max_1s_dma  = uint32_t(scratch_s_.dma_addr + 0x200);
    const uint32_t sum_1s_dma  = uint32_t(scratch_s_.dma_addr + 0x400);
    const uint32_t dummy_dma   = uint32_t(scratch_s_.dma_addr + 0x600);
    const uint32_t a_dma       = uint32_t(scratch_a_.dma_addr);
    const uint32_t b_dma       = uint32_t(scratch_b_.dma_addr);
    const uint32_t ones_dma    = uint32_t(ones_w_.dma_addr);

    struct TaskSpan { size_t word_off; int body_words; uint32_t enable_mask; };
    TaskSpan spans[4096];
    int n = 0;
    size_t cursor = 0;

    auto push_task = [&](int body_words, uint32_t enable_mask) -> uint64_t* {
        spans[n++] = {cursor, body_words, enable_mask};
        uint64_t* ptr = cmd + cursor;
        cursor += size_t(align_up(body_words + 4, 16));
        return ptr;
    };

    if (load_lut) {
        emit_rk3562_dpu_lut_load_q15_exp(push_task(1110, 0x18), dummy_dma);
    }

    for (int s = 0; s < slices; ++s) {
        const int slice_r = std::min(SoftmaxSliceRows, rows - s * SoftmaxSliceRows);
        const uint32_t in_dma  = uint32_t(input->dma_addr + size_t(s) * slice_bytes);
        const uint32_t out_dma = uint32_t(output->dma_addr + size_t(s) * slice_bytes);

        uint32_t scores_dma = in_dma;
        if (mask_bias) {
            const uint32_t mb_dma = uint32_t(mask_bias->dma_addr + size_t(s) * slice_bytes);
            emit_rk3562_dpu_add_mask(push_task(82, 0x18), slice_r, cols, SoftmaxSliceRows,
                                     in_dma, mb_dma, a_dma);
            scores_dma = a_dma;
        }

        // Row-Max and 1-surface broadcast run with rows_eff = 16 (S) so rows <= 8 works cleanly.
        emit_rk3562_dpu_row_max(push_task(82, 0x18), SoftmaxSliceRows, cols, SoftmaxSliceRows,
                                scores_dma, max_raw_dma);
        emit_rk3562_cna_bcast_max_1surf(push_task(112, 0x0d), SoftmaxSliceRows, SoftmaxSliceRows,
                                        max_raw_dma, ones_dma, max_1s_dma);

        // Sub: scores - max -> b_dma
        emit_rk3562_dpu_sub_bcast(push_task(82, 0x18), slice_r, cols, SoftmaxSliceRows,
                                  scores_dma, max_1s_dma, b_dma);

        // LUT Exp: exp(scores - max) -> a_dma
        emit_rk3562_dpu_lut_exp_q15(push_task(82, 0x18), slice_r, cols, SoftmaxSliceRows,
                                    b_dma, a_dma);

        uint32_t exp_dma = a_dma;
        if (mask_mul) {
            const uint32_t mm_dma = uint32_t(mask_mul->dma_addr + size_t(s) * slice_bytes);
            emit_rk3562_dpu_mul_mask(push_task(82, 0x18), slice_r, cols, SoftmaxSliceRows,
                                     a_dma, mm_dma, b_dma);
            exp_dma = b_dma;
        }

        // Row-Sum (C_out=8 -> all 8 lanes hold sum[r])
        emit_rk3562_cna_row_sum8(push_task(112, 0x0d), slice_r, cols, SoftmaxSliceRows,
                                 exp_dma, ones_dma, sum_1s_dma);

        // Normalize: exp / sum -> out_dma
        emit_rk3562_dpu_div_bcast(push_task(82, 0x18), slice_r, cols, SoftmaxSliceRows,
                                  exp_dma, sum_1s_dma, out_dma);
    }

    for (int t = 0; t < n; ++t) {
        const uint64_t next_dma = (t + 1 < n) ? (commands_.dma_addr + spans[t + 1].word_off * sizeof(uint64_t)) : 0;
        const int next_amt = (t + 1 < n) ? spans[t + 1].body_words : 0;
        set_pc_tail(cmd + spans[t].word_off, spans[t].body_words,
                    next_dma, next_amt, spans[t].enable_mask);
        tasks[t].op_idx = 2;
        tasks[t].enable_mask = spans[t].enable_mask;
        tasks[t].int_mask = 0x300;
        tasks[t].int_clear = 0x1ffff;
        tasks[t].regcfg_amount = uint32_t(spans[t].body_words);
        tasks[t].regcmd_addr = commands_.dma_addr + spans[t].word_off * sizeof(uint64_t);
    }

    rc = rk_npu_mem_sync(ctx_, &commands_, RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;

    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC;
    job.timeout = 500;
    job.task_number = uint32_t(n);
    job.task_obj_addr = tasks_.obj_addr;
    job.subcore_task[0] = {0, uint32_t(n)};
    job.fence_fd = -1;
    return ioctl(ctx_->fd, IOCTL_SUBMIT, &job) < 0 ? RK_NPU_ERR_SUBMIT : RK_NPU_OK;
}

}  // namespace rknpu2_matmul_open::rk3562

extern "C" int rk_npu_rk3562_softmax_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols,
    const rk_npu_mem* input, const rk_npu_mem* mask_bias,
    const rk_npu_mem* mask_mul, const rk_npu_mem* output) try {
    rknpu2_matmul_open::rk3562::Rk3562DpuSoftmaxWorkspace ws;
    return ws.run(domain, rows, cols, input, mask_bias, mask_mul, output, true);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}
