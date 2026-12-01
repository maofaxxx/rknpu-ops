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
            const double x = lo ? (32.0 * double(index)) / 2040.0
                                : (-16384.0 + 32.0 * double(index)) / 2040.0;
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

extern "C" int rk_npu_rk3562_lut_exp_f16_3566(
    rk_npu_iommu_domain* domain, const rk_npu_mem* input,
    const rk_npu_mem* output) {
    if (!domain || !input || !output) return RK_NPU_ERR_PARAM;
    const size_t bytes = size_t(128) * 128 * sizeof(uint16_t);
    if (input->size < bytes || output->size < bytes ||
        input->iommu_domain_id != domain->id ||
        output->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    if (input->dma_addr > UINT32_MAX || output->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;

    auto table_le = make_table(false);
    auto table_lo = make_table(true);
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
          uint32_t(float_to_half(2040.0f)) << 16);

    return rk_npu_rk3562_submit_lut3(
        domain, table_le.data(), int(table_le.size()),
        table_lo.data(), int(table_lo.size()), act.data(), int(act.size()));
}
