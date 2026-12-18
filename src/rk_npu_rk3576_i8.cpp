#include "rk_npu_rk3576_i8.h"

#include "rk_npu_internal.h"
#include "rk3576_i8_conv_base.h"

#include <algorithm>
#include <cstring>
#include <vector>
#include <sys/ioctl.h>

namespace {

constexpr uint32_t kDenseCoeffBytes(unsigned N) {
    return (N / 8u) * 64u + 64u; /* A/B/C groups plus zero shift-word group */
}

bool valid_i8_gemm(const rk_npu_iommu_domain* domain, int M, int K, int N) {
    if (!domain || !domain->ctx || domain->id != 0) return false;
    if (M <= 0 || K <= 0 || N <= 0 || (K % 32) != 0 || (N % 32) != 0) return false;
    if (M > 0xFFFF) return false;
    const uint64_t entries = uint64_t((K + 63) / 64);
    return entries * uint64_t(M) <= 4096u;
}

void pack_weight_cube(void* dst, int K, int N, const int8_t* B) {
    auto* out = static_cast<int8_t*>(dst);
    std::memset(out, 0, size_t(K) * N);
    const unsigned nK1 = unsigned(K) / 32u;
    for (int n = 0; n < N; ++n) {
        int8_t* d = out + size_t(n / 32) * nK1 * 1024u + size_t(n % 32) * 32u;
        for (unsigned k1 = 0; k1 < nK1; ++k1)
            std::memcpy(d + size_t(k1) * 1024u, B + size_t(n) * K + size_t(k1) * 32u, 32);
    }
}

int dense_word(unsigned A, unsigned c, unsigned p) {
    const unsigned g = c / 32u, j = (c % 32u) / 16u, L = (c % 16u) / 4u;
    const unsigned s = 2u * p + j;
    return int(4u * (8u * A * g + 4u * A * (s / A) + A * L + s % A) + c % 4u);
}

int emit_dense_program(uint64_t* ops, int M, int K, int N,
                       uint32_t input_iova, uint32_t weight_iova,
                       uint32_t output_iova, uint32_t coeff_iova) {
    struct r76_cna cna{};
    struct r76_core core{};
    struct r76_dpu dpu{};
    cna.conv_mode = 0;
    cna.in_precision = PREC_INT8;
    cna.proc_precision = PREC_INT8;
    cna.conv_x_stride = 1;
    cna.conv_y_stride = 1;
    cna.datain_width = 1;
    cna.datain_height = uint16_t(M);
    cna.datain_channel = uint16_t(K);
    cna.dataout_width = 1;
    cna.dataout_height = uint16_t(M);
    cna.weight_width = 1;
    cna.weight_height = 1;
    cna.weight_kernels = uint16_t(N);
    cna.data_sign = 1;
    cna.cvt_type = 1;
    cna.cvt_bypass = 1;
    cna.cvt_scale0 = 1; cna.cvt_scale1 = 1; cna.cvt_scale2 = 1; cna.cvt_scale3 = 1;
    cna.data_offset = 0;
    cna.pad_con1 = 0;
    cna.pad_left = 0; cna.pad_top = 0;
    cna.feature_base_addr = input_iova;
    cna.decompress_addr0 = weight_iova;
    cna.weight_burst_len = 15;
    cna.data_burst_len = 15;
    cna.line_stride = 4u; /* iw * 4 */

    core.proc_precision = PREC_INT8;
    core.dw_en = 0;
    core.dataout_width = 0;
    core.dataout_height = uint16_t(M - 1);
    core.dataout_channel = uint16_t(N - 1);

    dpu.conv_mode = 0;
    dpu.in_precision = PREC_INT8;
    dpu.proc_precision = PREC_INT8;
    dpu.out_precision = PREC_INT8;
    dpu.fp32tofp16_en = 0;
    dpu.dst_base_addr = output_iova;
    dpu.dst_surf_stride = uint32_t(M); /* ow * oh_full */
    dpu.out_cvt_offset = 0;
    dpu.out_cvt_scale = uint16_t(1u << 14);
    dpu.out_cvt_shift = 14;
    dpu.out_cvt_round = 0;
    dpu.bias_en = 1;
    dpu.bias_base_addr = coeff_iova;

    static const struct r76_reuse kNoReuse = {0, 0, 0};
    const int n = gen_conv2d_task_rk3576(ops, &cna, &core, &dpu, 0, 0,
                                         unsigned(M), unsigned(M),
                                         0, 0, 0, &kNoReuse, nullptr, 0, 0);
    if (n < 4) return -1;
    /* Whole output stage: dense int32 writer, all channels delivered and no
     * wide-output hazard. The nine words are patched in place on the emitted task. */
    unsigned found = 0;
    const uint32_t add = 4u * 1u * unsigned(M) - 1u * unsigned(M);
    for (int i = 0; i < n; ++i) {
        const uint64_t op = ops[i];
        if ((op >> 48) == 0) continue;
        const uint32_t v = uint32_t((op >> 16) & 0xFFFFFFFFu);
        uint32_t nv = v;
        switch (unsigned(op & 0xFFFFu)) {
        case 0x4010: nv = 0xA0000002u; break;
        case 0x4030: nv = (v & 0xFFFF0000u) | 0x0310u; break;
        case 0x4038: nv = 0x00000053u; break;
        case 0x4044: nv = 0x00000002u; break;
        case 0x4050: nv = 0x00023333u; break;
        case 0x40AC: nv = 0u; break;
        case 0x40B0: nv = 1u; break;
        case 0x40B4: nv = 0u; break;
        case 0x40B8: nv = add; break;
        default: continue;
        }
        ops[i] = (op & ~(0xFFFFFFFFull << 16)) | (uint64_t(nv) << 16);
        ++found;
    }
    return found == 9u ? n : -1;
}

void pack_coeff(void* dst, unsigned N) {
    auto* b = static_cast<uint8_t*>(dst);
    std::memset(b, 0, kDenseCoeffBytes(N));
    for (unsigned c = 0; c < N; ++c) {
        uint8_t* g = b + size_t(c / 8) * 64u;
        const int32_t a = 0;
        const int16_t mul = 1;
        std::memcpy(g + (c % 8) * 4u, &a, 4);
        std::memcpy(g + 48u + (c % 8) * 2u, &mul, 2);
    }
}

}  // namespace

extern "C" int rk_npu_rk3576_i8_pack_b(rk_npu_iommu_domain* domain, int K, int N,
                                       const int8_t* B, rk_npu_mem* cube) {
    if (!domain || !domain->ctx || !domain || !cube || !B) return RK_NPU_ERR_PARAM;
    if (K <= 0 || N <= 0 || (K % 32) || (N % 32)) return RK_NPU_ERR_PARAM;
    if (cube->capacity < uint64_t(K) * N || cube->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    pack_weight_cube(cube->vaddr, K, N, B);
    return rk_npu_mem_sync(domain->ctx, cube, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_rk3576_i8_gemm_i32_cube(
    rk_npu_iommu_domain* domain, int M, int K, int N, const int8_t* A,
    const rk_npu_mem* b_cube, int32_t* C) {
    if (!A || !b_cube || !C || !valid_i8_gemm(domain, M, K, N)) return RK_NPU_ERR_PARAM;
    if (b_cube->iommu_domain_id != domain->id || b_cube->capacity < uint64_t(K) * N ||
        b_cube->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;

    rk_npu_mem input{}, output{}, coeff{}, cmd{}, task{};
    const size_t in_bytes = size_t(K) * M;
    const size_t out_bytes = size_t(M) * N * sizeof(int32_t);
    const size_t cmd_bytes = size_t(RK3576_CONV_TASK_OPS) * sizeof(uint64_t);
    int rc = rk_npu_mem_alloc(domain, in_bytes, RK_NPU_MEM_DATA_DEFAULT, &input);
    if (!rc) rc = rk_npu_mem_alloc(domain, out_bytes, RK_NPU_MEM_DATA_DEFAULT, &output);
    if (!rc) rc = rk_npu_mem_alloc(domain, kDenseCoeffBytes(N), RK_NPU_MEM_DATA_DEFAULT, &coeff);
    if (!rc) rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_TASK_PAGED, &task);
    if (rc) {
        if (input.handle) rk_npu_mem_free(domain->ctx, &input);
        if (output.handle) rk_npu_mem_free(domain->ctx, &output);
        if (coeff.handle) rk_npu_mem_free(domain->ctx, &coeff);
        if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
        if (task.handle) rk_npu_mem_free(domain->ctx, &task);
        return rc;
    }

    /* Feature cube: C2=16 lanes per 16-byte atom; pixel m, channel k at
     * (k/16)*(M*16) + m*16 + (k%16). */
    std::memset(input.vaddr, 0, in_bytes);
    auto* icube = static_cast<int8_t*>(input.vaddr);
    for (int m = 0; m < M; ++m) {
        const int8_t* src = A + size_t(m) * K;
        for (int kg = 0; kg < K; kg += 16)
            std::memcpy(icube + size_t(kg / 16) * M * 16 + size_t(m) * 16,
                        src + kg, 16);
    }
    pack_coeff(coeff.vaddr, unsigned(N));
    std::memset(output.vaddr, 0, out_bytes);

    auto* ops = static_cast<uint64_t*>(cmd.vaddr);
    std::memset(ops, 0, cmd_bytes);
    const int nops = emit_dense_program(ops, M, K, N, uint32_t(input.dma_addr),
                                        uint32_t(b_cube->dma_addr),
                                        uint32_t(output.dma_addr),
                                        uint32_t(coeff.dma_addr));
    if (nops < 5) {
        rc = RK_NPU_ERR_PARAM;
    } else {
        auto* tk = static_cast<rknpu_task*>(task.vaddr);
        std::memset(tk, 0, sizeof(rknpu_task));
        tk->regcmd_addr = cmd.dma_addr;
        tk->regcfg_amount = uint32_t(nops - 4);
        tk->op_idx = 1;
        tk->enable_mask = 0x1d;
        tk->int_mask = 0x300;
        tk->int_clear = 0x1ffff;
    }
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &input, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &coeff, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &output, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &task, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) {
        rknpu_submit job{};
        job.flags = RKNPU_JOB_PC;
        job.timeout = 2000;
        job.task_number = 1;
        job.task_obj_addr = task.obj_addr;
        job.core_mask = 0;
        job.fence_fd = -1;
        job.subcore_task[0] = {0, 1};
        if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) rc = RK_NPU_ERR_SUBMIT;
    }
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &output, RK_NPU_SYNC_FROM_DEVICE);
    if (!rc) {
        const auto* raw = static_cast<const int32_t*>(output.vaddr);
        const unsigned Apx = unsigned(M);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                C[size_t(m) * N + n] = raw[dense_word(Apx, unsigned(n), unsigned(m))];
    }
    rk_npu_mem_free(domain->ctx, &input);
    rk_npu_mem_free(domain->ctx, &output);
    rk_npu_mem_free(domain->ctx, &coeff);
    rk_npu_mem_free(domain->ctx, &cmd);
    rk_npu_mem_free(domain->ctx, &task);
    return rc;
}

extern "C" int rk_npu_rk3576_i8_gemm_i32(
    rk_npu_iommu_domain* domain, int M, int K, int N,
    const int8_t* A, const int8_t* B, int32_t* C) {
    if (!A || !B || !C || !valid_i8_gemm(domain, M, K, N)) return RK_NPU_ERR_PARAM;
    rk_npu_mem cube{};
    int rc = rk_npu_mem_alloc(domain, size_t(K) * N, RK_NPU_MEM_DATA_DEFAULT, &cube);
    if (rc) return rc;
    rc = rk_npu_rk3576_i8_pack_b(domain, K, N, B, &cube);
    if (!rc) rc = rk_npu_rk3576_i8_gemm_i32_cube(domain, M, K, N, A, &cube, C);
    rk_npu_mem_free(domain->ctx, &cube);
    return rc;
}

extern "C" int rk_npu_rk3576_i8_gemm_i32_kn(
    rk_npu_iommu_domain* domain, int M, int K, int N,
    const int8_t* A, const int8_t* B_kn, int32_t* C) {
    if (!A || !B_kn || !C || !valid_i8_gemm(domain, M, K, N)) return RK_NPU_ERR_PARAM;
    std::vector<int8_t> B(size_t(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            B[size_t(n) * K + k] = B_kn[size_t(k) * N + n];
    return rk_npu_rk3576_i8_gemm_i32(domain, M, K, N, A, B.data(), C);
}
