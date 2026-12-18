#include "rk_npu_rk3576_lut.h"

#include "rk3576_lut_prog.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <sys/ioctl.h>

using rknpu2_matmul_open::bits::float_to_half;

namespace {

constexpr int kBlock = 128;
constexpr size_t kPixels = size_t(kBlock) * kBlock;
constexpr size_t kInputBlockBytes = kPixels * sizeof(uint16_t);        /* 32768 */
constexpr size_t kOutputBlockBytes = kPixels * 8 * sizeof(uint16_t);   /* 262144 */
constexpr size_t kInputPixelsPerBlock = kPixels;
constexpr int kLoadBodyWords = int(sizeof(kLutLoad) / sizeof(kLutLoad[0]));
constexpr int kConvBodyWords = int(sizeof(kLutConv) / sizeof(kLutConv[0]));
/* 64-byte (8-word) aligned slots, matching the vendor's 1128-word load slot
 * and 144-word conv slot. */
constexpr int kLoadSlotWords = (kLoadBodyWords + 4 + 7) & ~7;
constexpr int kConvSlotWords = (kConvBodyWords + 4 + 7) & ~7;
constexpr int kPairWords = kLoadSlotWords + kConvSlotWords;
constexpr uint16_t kExpScaleHalf = 0x6400; /* fp16 1024.0 */

struct Templates {
    std::vector<uint64_t> load;
    std::vector<uint64_t> conv;
};

void patch(std::vector<uint64_t>& body, uint32_t target, uint32_t reg, uint32_t value) {
    for (auto& w : body)
        if (((w >> 48) & 0xffff) == target && (w & 0xffff) == reg)
            w = E(target, reg, value);
}

Templates build_templates() {
    Templates t;
    t.load.assign(kLutLoad, kLutLoad + kLoadBodyWords);
    t.conv.assign(kLutConv, kLutConv + kConvBodyWords);

    int16_t tneg[513], tpos[513];
    constexpr double C = 1024.0;
    for (int i = 0; i < 513; ++i) {
        const double xn = double(-16384 + 32 * i) / C;
        const double xp = double(32 * i) / C;
        long vn = std::lround(std::exp(xn) * 32768.0);
        long vp = std::lround(std::exp(xp) * 32768.0);
        if (vn < 0) vn = 0;
        if (vn > 32767) vn = 32767;
        if (vp < 0) vp = 0;
        if (vp > 32767) vp = 32767;
        tneg[i] = int16_t(vn);
        tpos[i] = int16_t(vp);
    }
    int bank = 0, idx = 0;
    for (auto& w : t.load) {
        const uint32_t tg = uint32_t((w >> 48) & 0xffff);
        const uint32_t reg = uint32_t(w & 0xffff);
        const uint32_t val = uint32_t((w >> 16) & 0xffffffff);
        if (tg == 0x1001 && reg == 0x4100) {
            bank = val == 0x00020000u ? 1 : val == 0x00030000u ? 2 : 0;
            idx = 0;
        } else if (tg == 0x1001 && reg == 0x4104 && bank) {
            const uint16_t v = uint16_t(bank == 1 ? tneg[idx] : tpos[idx]);
            w = E(tg, reg, uint32_t(v));
            ++idx;
        }
    }
    const uint32_t clo = uint32_t(uint16_t(tneg[0]));
    const uint32_t chi = uint32_t(uint16_t(tpos[512]));
    patch(t.conv, 0x1001, 0x4188, clo << 16);
    patch(t.conv, 0x1001, 0x418c, (clo << 16) | clo);
    patch(t.conv, 0x1001, 0x4190, chi << 16);
    patch(t.conv, 0x1001, 0x4194, (chi << 16) | chi);
    /* Keep the vendor BN_CFG (0x20): in this captured C=1 conv the BS/BN
     * path applies the coefficient C to the LUT input grid. */
    patch(t.conv, 0x1001, 0x4060, 0x20u);
    return t;
}

const Templates& templates() {
    static const Templates t = build_templates();
    return t;
}

bool write_text_file(const char* path, const char* text) {
    FILE* f = std::fopen(path, "w");
    if (!f) return false;
    const bool ok = std::fputs(text, f) >= 0;
    const bool closed = std::fclose(f) == 0;
    return ok && closed;
}

/* A power-domain cycle clears the RK3576 wide-output hazard left by the
 * partial fp16 output stage.  The debugfs knob is ~3.5 ms; if it is not
 * available fall back to the driver reset action. */
void clear_wide_output_hazard(rk_npu_ctx* ctx) {
    static const char* kPower = "/sys/kernel/debug/rknpu/power";
    const bool off = write_text_file(kPower, "off\n");
    const bool on = write_text_file(kPower, "on\n");
    if (off && on) return;
    if (off && !on) (void)write_text_file(kPower, "on\n");
    if (ctx) {
        rknpu_action act{};
        act.flags = RKNPU_ACT_RESET;
        (void)ioctl(ctx->fd, IOCTL_ACTION, &act);
    }
}

bool valid_domain_mem(const rk_npu_iommu_domain* domain, const rk_npu_mem* m,
                      uint64_t need) {
    return domain && domain->ctx && domain->id == 0 && m && m->capacity >= need &&
           m->iommu_domain_id == 0 && m->dma_addr <= UINT32_MAX &&
           need - 1 <= UINT64_MAX - m->dma_addr && m->dma_addr + need - 1 <= UINT32_MAX;
}

}  // namespace

extern "C" int rk_npu_rk3576_lut_exp_f16_batch(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input, const rk_npu_mem* output,
    int blocks, size_t output_stride) {
    if (!domain || !domain->ctx || blocks <= 0 ||
        output_stride < kOutputBlockBytes || (output_stride & 15u))
        return RK_NPU_ERR_PARAM;
    const uint64_t in_need = uint64_t(blocks) * kInputBlockBytes;
    const uint64_t out_need = uint64_t(blocks - 1) * output_stride + kOutputBlockBytes;
    if (!valid_domain_mem(domain, input, in_need) ||
        !valid_domain_mem(domain, output, out_need))
        return RK_NPU_ERR_PARAM;

    rk_npu_mem weight{}, bs{}, dummy{}, cmd{}, task{};
    int rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_DATA_DEFAULT, &weight);
    if (!rc) rc = rk_npu_mem_alloc(domain, 16384, RK_NPU_MEM_DATA_DEFAULT, &bs);
    if (!rc) rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_DATA_DEFAULT, &dummy);
    if (!rc) rc = rk_npu_mem_alloc(domain, size_t(kPairWords) * sizeof(uint64_t),
                                   RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_TASK_PAGED, &task);
    if (rc) {
        if (weight.handle) rk_npu_mem_free(domain->ctx, &weight);
        if (bs.handle) rk_npu_mem_free(domain->ctx, &bs);
        if (dummy.handle) rk_npu_mem_free(domain->ctx, &dummy);
        if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
        if (task.handle) rk_npu_mem_free(domain->ctx, &task);
        return rc;
    }

    auto* wt = static_cast<uint16_t*>(weight.vaddr);
    std::memset(weight.vaddr, 0, weight.capacity);
    wt[0] = float_to_half(1.0f);
    std::memset(bs.vaddr, 0, bs.capacity);
    std::memcpy(bs.vaddr, kLutBs, sizeof(kLutBs));
    reinterpret_cast<uint16_t*>(bs.vaddr)[48] = kExpScaleHalf;
    std::memset(dummy.vaddr, 0, dummy.capacity);

    auto* words = static_cast<uint64_t*>(cmd.vaddr);
    auto* tasks = static_cast<rknpu_task*>(task.vaddr);
    const auto& base_t = templates();
    std::vector<uint64_t> load = base_t.load;
    patch(load, 0x1001, 0x4018, uint32_t(dummy.dma_addr));
    patch(load, 0x2001, 0x5018, uint32_t(dummy.dma_addr));
    std::vector<uint64_t> conv_base = base_t.conv;
    patch(conv_base, 0x0201, 0x1110, uint32_t(weight.dma_addr));
    patch(conv_base, 0x2001, 0x5018, 0u);
    patch(conv_base, 0x2001, 0x5020, uint32_t(bs.dma_addr));
    patch(conv_base, 0x2001, 0x5030, uint32_t(bs.dma_addr + 0x40));

    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &weight, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &bs, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &dummy, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) {
        rk_npu_mem in_sync = *input;
        rc = rk_npu_mem_sync(domain->ctx, &in_sync, RK_NPU_SYNC_TO_DEVICE);
    }

    const int base_load = 0;
    const int base_conv = kLoadSlotWords;
    for (int b = 0; b < blocks && !rc; ++b) {
        std::vector<uint64_t> conv = conv_base;
        const uint32_t in_iova = uint32_t(input->dma_addr + uint64_t(b) * kInputBlockBytes);
        const uint32_t out_iova = uint32_t(output->dma_addr + uint64_t(b) * output_stride);
        patch(conv, 0x0201, 0x1088, in_iova);
        patch(conv, 0x1001, 0x4018, out_iova);

        std::memset(words, 0, cmd.capacity);
        std::memset(tasks, 0, task.capacity);
        for (int i = 0; i < kLoadBodyWords; ++i) words[base_load + i] = load[i];
        for (int i = 0; i < kConvBodyWords; ++i) words[base_conv + i] = conv[i];

        const int lt = base_load + kLoadBodyWords;
        const uint32_t conv_addr =
            uint32_t(cmd.dma_addr + uint64_t(base_conv) * sizeof(uint64_t));
        words[lt + 0] = E(T_PC_REG, R_PC_BASE_ADDRESS, conv_addr & 0xFFFFFFF0u);
        words[lt + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS,
                          uint32_t((kConvBodyWords + 1) / 2 + 1));
        words[lt + 2] = E(T_VERSION, 0, 0);
        words[lt + 3] = E(T_PC, R_OPERATION_ENABLE, 0x18u);

        const int ct = base_conv + kConvBodyWords;
        words[ct + 0] = 0;
        words[ct + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, 0x00010000u);
        words[ct + 2] = E(T_VERSION, 0, 0);
        words[ct + 3] = E(T_PC, R_OPERATION_ENABLE, 0x0100001du);

        tasks[0].op_idx = 1;
        tasks[0].regcmd_addr = cmd.dma_addr + uint64_t(base_load) * sizeof(uint64_t);
        tasks[0].regcfg_amount = uint32_t(kLoadBodyWords);
        tasks[0].enable_mask = 0x18;
        tasks[0].int_mask = 0x300;
        tasks[0].int_clear = 0x1ffff;
        tasks[1].op_idx = 1;
        tasks[1].regcmd_addr = cmd.dma_addr + uint64_t(base_conv) * sizeof(uint64_t);
        tasks[1].regcfg_amount = uint32_t(kConvBodyWords);
        tasks[1].enable_mask = 0x1d;
        tasks[1].int_mask = 0x300;
        tasks[1].int_clear = 0x1ffff;

        rk_npu_mem out_view = *output;
        out_view.dma_addr += uint64_t(b) * output_stride;
        out_view.offset += uint64_t(b) * output_stride;
        out_view.size = kOutputBlockBytes;
        out_view.capacity = kOutputBlockBytes;
        if (out_view.vaddr)
            out_view.vaddr = static_cast<uint8_t*>(out_view.vaddr) + uint64_t(b) * output_stride;
        rc = rk_npu_mem_sync(domain->ctx, &out_view, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = rk_npu_mem_sync(domain->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = rk_npu_mem_sync(domain->ctx, &task, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) {
            clear_wide_output_hazard(domain->ctx);
            rknpu_submit job{};
            job.flags = RKNPU_JOB_PC;
            job.timeout = 2000;
            job.task_number = 2;
            job.task_obj_addr = task.obj_addr;
            job.core_mask = 0;
            job.fence_fd = -1;
            job.subcore_task[0] = {0, 2};
            if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) rc = RK_NPU_ERR_SUBMIT;
            if (!rc) rc = rk_npu_mem_sync(domain->ctx, &out_view, RK_NPU_SYNC_FROM_DEVICE);
            clear_wide_output_hazard(domain->ctx);
        }
    }

    rk_npu_mem_free(domain->ctx, &weight);
    rk_npu_mem_free(domain->ctx, &bs);
    rk_npu_mem_free(domain->ctx, &dummy);
    rk_npu_mem_free(domain->ctx, &cmd);
    rk_npu_mem_free(domain->ctx, &task);
    return rc;
}

extern "C" int rk_npu_rk3576_lut_exp_f16_128x128(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input, const rk_npu_mem* output) {
    return rk_npu_rk3576_lut_exp_f16_batch(domain, input, output, 1, kOutputBlockBytes);
}

extern "C" int rk_npu_rk3576_lut_exp_f16_host(
    rk_npu_iommu_domain* domain, const uint16_t* input, uint16_t* output, int n) {
    if (!domain || !domain->ctx || !input || !output || n <= 0 || size_t(n) > kPixels)
        return RK_NPU_ERR_PARAM;
    rk_npu_mem in{}, out{};
    int rc = rk_npu_mem_alloc(domain, kInputBlockBytes, RK_NPU_MEM_DATA_DEFAULT, &in);
    if (!rc) rc = rk_npu_mem_alloc(domain, kOutputBlockBytes, RK_NPU_MEM_DATA_DEFAULT, &out);
    if (rc) {
        if (in.handle) rk_npu_mem_free(domain->ctx, &in);
        if (out.handle) rk_npu_mem_free(domain->ctx, &out);
        return rc;
    }
    std::memset(in.vaddr, 0, in.capacity);
    std::memset(out.vaddr, 0, out.capacity);
    std::memcpy(in.vaddr, input, size_t(n) * sizeof(uint16_t));
    if (!rc) rc = rk_npu_rk3576_lut_exp_f16_128x128(domain, &in, &out);
    if (!rc) {
        const auto* src = static_cast<const uint16_t*>(out.vaddr);
        for (int i = 0; i < n; ++i) output[i] = src[size_t(i) * 8];
    }
    rk_npu_mem_free(domain->ctx, &in);
    rk_npu_mem_free(domain->ctx, &out);
    return rc;
}
