/* RK3566 DPU exp LUT, replayed from the vendor Sigmoid model's 3-task
 * program.  The activation body is the vendor's 16384-element (128x128)
 * DPU flying-mode LUT; the two table tasks load the LE and LO Q0.15 tables.
 * Their task slots and PC links are the 3566 vendor layout:
 *   0x2480 (LE table), 0x3700 (LO table), 0x4980 (activation).
 */
#include "rk_npu_rk356x_lut.h"

#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"
#include "rk_npu_rk356x_lut_prog.h"

#include <cmath>
#include <cstring>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

extern "C" int rk_npu_rk3562_submit_lut3(
    rk_npu_iommu_domain* domain,
    const uint64_t* p0, int n0, const uint64_t* p1, int n1,
    const uint64_t* p2, int n2);

namespace {

// Map [-16, 0] into the signed LE table index without wraparound.
constexpr float kExpIndexGain = 1020.0f;

uint64_t enc(uint32_t target, uint32_t reg, uint32_t value) {
    return (uint64_t(target) << 48) | (uint64_t(value) << 16) | reg;
}

void patch(std::vector<uint64_t>& body, uint32_t target, uint32_t reg,
           uint32_t value) {
    for (auto& w : body)
        if ((w & 0xffff) == reg && ((w >> 48) & 0xffff) == target)
            w = enc(target, reg, value);
}

std::vector<uint64_t> make_table(bool lo) {
    std::vector<uint64_t> body(kProg0, kProg0 + 588);
    bool bank = false;
    int index = 0;
    for (auto& w : body) {
        const uint32_t reg = uint32_t(w & 0xffff);
        const uint32_t val = uint32_t((w >> 16) & 0xffffffff);
        if (reg == 0x4100 && val == 0x00020000u) {
            w = enc(0x1001, 0x4100, lo ? 0x00030000u : 0x00020000u);
            bank = true;
            continue;
        }
        if (bank && reg == 0x4104) {
            const double x = lo ? (32.0 * double(index)) / kExpIndexGain
                                : (-16384.0 + 32.0 * double(index)) / kExpIndexGain;
            int code = int(std::nearbyint(std::exp(x) * 32768.0));
            if (code < 1) code = 1;
            if (code > 32767) code = 32767;
            w = enc(0x1001, 0x4104, uint32_t(code));
            ++index;
        }
    }
    return body;
}

}  // namespace

int rk356x_submit_lut3_with_buffers(rk_npu_iommu_domain*, const rk_npu_mem&, const rk_npu_mem&,
    const uint64_t*, int, const uint64_t*, int, const uint64_t*, int);

static int run_lut_block(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input,
    const rk_npu_mem* output, const rk_npu_mem* cmds, const rk_npu_mem* tasks) {
    if (!domain || !input || !output) return RK_NPU_ERR_PARAM;
    const size_t bytes = size_t(128) * 128 * sizeof(uint16_t);
    if (input->size < bytes || output->size < bytes ||
        input->iommu_domain_id != domain->id ||
        output->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    if (input->dma_addr > UINT32_MAX || output->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;

    static const auto le = make_table(false);
    auto table_le = le;
    static const auto lo = make_table(true);
    auto table_lo = lo;
    for (auto* t : {&table_le, &table_lo}) {
        patch(*t, 0x2001, 0x5018, uint32_t(input->dma_addr));
        patch(*t, 0x1001, 0x4020, uint32_t(output->dma_addr));
        patch(*t, 0x4001, 0x6070, uint32_t(output->dma_addr));
    }
    std::vector<uint64_t> act(kProg2, kProg2 + 93);
    patch(act, 0x2001, 0x5018, uint32_t(input->dma_addr));
    patch(act, 0x1001, 0x4020, uint32_t(output->dma_addr));
    patch(act, 0x4001, 0x6070, uint32_t(output->dma_addr));
    patch(act, 0x1001, 0x4068,
          uint32_t(float_to_half(kExpIndexGain)) << 16);

    if (cmds && tasks)
        return rk356x_submit_lut3_with_buffers(domain, *cmds, *tasks,
            table_le.data(), int(table_le.size()), table_lo.data(), int(table_lo.size()),
            act.data(), int(act.size()));
    return rk_npu_rk3562_submit_lut3(
        domain, table_le.data(), int(table_le.size()),
        table_lo.data(), int(table_lo.size()), act.data(), int(act.size()));
}


extern "C" int rk_npu_rk3562_lut_exp_f16_3566(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input, const rk_npu_mem* output) {
    return run_lut_block(domain, input, output, nullptr, nullptr);
}

extern "C" int rk_npu_rk356x_lut_exp_f16_batch(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input, const rk_npu_mem* output,
    int blocks, size_t output_stride) {
    constexpr size_t block_bytes = 128 * 128 * sizeof(uint16_t);
    if (!domain || !domain->ctx || !input || !output || blocks <= 0 ||
        output_stride < block_bytes * 8 || output_stride % 16 ||
        size_t(blocks) > input->size / block_bytes ||
        size_t(blocks) > output->size / output_stride ||
        input->dma_addr > UINT32_MAX || output->dma_addr > UINT32_MAX ||
        size_t(blocks) * block_bytes - 1 > UINT32_MAX - input->dma_addr ||
        size_t(blocks) * output_stride - 1 > UINT32_MAX - output->dma_addr)
        return RK_NPU_ERR_PARAM;
    rk_npu_mem cmd{}, task{};
    int rc = rk_npu_mem_alloc(domain, 0x6000, RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 8192, RK_NPU_MEM_TASK_PAGED, &task);
    for (int h = 0; h < blocks && !rc; ++h) {
        rk_npu_mem a = *input, c = *output;
        a.dma_addr += size_t(h) * block_bytes;
        c.dma_addr += size_t(h) * output_stride;
        a.size = block_bytes;
        c.size = output_stride;
        rc = run_lut_block(domain, &a, &c, &cmd, &task);
    }
    if (task.handle) rk_npu_mem_free(domain->ctx, &task);
    if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
    return rc;
}

/* Compatibility carrier used by TSE. The hardware LUT emits unscaled exp. */
extern "C" int rk_npu_rk3562_lut_exp_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols,
    const rk_npu_mem* a, const rk_npu_mem* c) {
    constexpr size_t block = 128 * 128;
    if (!domain || !domain->ctx || !a || !c || !c->vaddr ||
        rows <= 0 || cols <= 0 || a->iommu_domain_id != domain->id ||
        c->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    const size_t count = size_t(rows) * cols;
    if (count % block || count > a->size / sizeof(uint16_t) ||
        count > c->size / sizeof(uint16_t))
        return RK_NPU_ERR_PARAM;
    rk_npu_mem scratch{};
    const size_t block_bytes = block * sizeof(uint16_t);
    // Match the padded output allocation used by the RK3566 LUT probe.
    int rc = rk_npu_mem_alloc(domain, block_bytes * 8, RK_NPU_MEM_DATA_DEFAULT, &scratch);
    if (rc) return rc;
    auto* out = static_cast<uint16_t*>(c->vaddr);
    const auto* raw = static_cast<const uint16_t*>(scratch.vaddr);
    for (size_t first = 0; first < count && !rc; first += block) {
        rk_npu_mem input = *a;
        input.dma_addr += first * sizeof(uint16_t);
        input.size = block_bytes;
        rc = rk_npu_rk3562_lut_exp_f16_3566(domain, &input, &scratch);
        if (!rc) rc = rk_npu_mem_sync(domain->ctx, &scratch, RK_NPU_SYNC_FROM_DEVICE);
        if (!rc) {
            for (size_t i = 0; i < block; ++i)
                out[first + i] = float_to_half(
                    32640.0f * rknpu2_matmul_open::bits::half_to_float(raw[i]) + 16.0f);
        }
    }
    rk_npu_mem_free(domain->ctx, &scratch);
    return rc ? rc : rk_npu_mem_sync(domain->ctx, c, RK_NPU_SYNC_TO_DEVICE);
}
