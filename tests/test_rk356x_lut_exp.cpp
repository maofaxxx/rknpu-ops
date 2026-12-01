#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "lut3566_prog.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

extern "C" int rk_npu_rk3562_submit_raw(
    rk_npu_iommu_domain* domain, const uint64_t* words, int len,
    uint32_t op_enable, uint32_t op_idx, uint32_t int_mask);
extern "C" int rk_npu_rk3562_submit_body(
    rk_npu_iommu_domain* domain, const uint64_t* words, int len,
    uint32_t op_enable, uint32_t op_idx);
extern "C" int rk_npu_rk3562_submit_lut3(
    rk_npu_iommu_domain* domain,
    const uint64_t* p0, int n0, const uint64_t* p1, int n1,
    const uint64_t* p2, int n2);

static uint64_t E(uint32_t target, uint32_t reg, uint32_t value) {
    return (uint64_t(target) << 48) | (uint64_t(value) << 16) | reg;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    const int n = 16 * 32 * 32;
    rk_npu_mem in{}, out{};
    if (rk_npu_mem_alloc(dom, size_t(n) * 2, RK_NPU_MEM_DATA_DEFAULT, &in) ||
        rk_npu_mem_alloc(dom, size_t(n) * 2 * 8, RK_NPU_MEM_DATA_DEFAULT, &out)) {
        std::printf("alloc failed\n");
        return 3;
    }
    auto* ip = static_cast<uint16_t*>(in.vaddr);
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) {
        x[size_t(i)] = -8.0f + 8.0f * float(i) / float(n - 1);
        ip[i] = float_to_half(x[size_t(i)]);
    }
    if (rk_npu_mem_sync(ctx, &in, RK_NPU_SYNC_TO_DEVICE)) {
        std::printf("sync in failed\n");
        return 4;
    }

    std::vector<uint64_t> table(kProg0, kProg0 + 588);
    if (std::getenv("RAW_ORIG")) {
        int rc0 = rk_npu_rk3562_submit_raw(dom, table.data(), int(table.size()), 0x18u, 1u, 0x300u);
        std::printf("orig table rc=%d\n", rc0);
    }
    bool bank = false;
    int ei = 0;
    for (auto& w : table) {
        const uint32_t reg = uint32_t(w & 0xffff);
        const uint32_t val = uint32_t((w >> 16) & 0xffffffff);
        if (reg == 0x4100 && val == 0x00020000u) {
            bank = true;
            continue;
        }
        if (bank && reg == 0x4104) {
            /* LE table: index i -> x = (LE_START + 32*i) / 2040. */
            const double v = (-16384.0 + 32.0 * double(ei)) / 2040.0;
            int code = int(std::nearbyint(std::exp(v) * 32768.0));
            if (code < 1) code = 1;
            if (code > 32767) code = 32767;
            w = E(0x1001, 0x4104, uint32_t(code));
            ++ei;
        }
    }
    std::printf("table entries=%d\n", ei);
    std::vector<uint64_t> table1 = table;
    bool bank1 = false;
    int li = 0;
    for (auto& w : table1) {
        const uint32_t reg = uint32_t(w & 0xffff);
        const uint32_t val = uint32_t((w >> 16) & 0xffffffff);
        if (reg == 0x4100 && val == 0x00020000u) {
            w = E(0x1001, 0x4100, 0x00030000u);
            bank1 = true;
            continue;
        }
        if (bank1 && reg == 0x4104) {
            /* LO table: index i -> x = 32*i / 2040. */
            const double v = 32.0 * double(li) / 2040.0;
            int code = int(std::nearbyint(std::exp(v) * 32768.0));
            if (code < 1) code = 1;
            if (code > 32767) code = 32767;
            w = E(0x1001, 0x4104, uint32_t(code));
            ++li;
        }
    }
    std::printf("table1 entries=%d\n", li);
    std::vector<uint64_t> act(kProg2, kProg2 + 93);
    auto patch_addr = [&](std::vector<uint64_t>& v) {
        for (auto& w : v) {
            const uint32_t reg = uint32_t(w & 0xffff);
            const uint32_t tgt = uint32_t((w >> 48) & 0xffff);
            if (tgt == 0x2001 && reg == 0x5018)
                w = E(0x2001, 0x5018, uint32_t(in.dma_addr));
            if (tgt == 0x1001 && reg == 0x4020)
                w = E(0x1001, 0x4020, uint32_t(out.dma_addr));
            if (tgt == 0x4001 && reg == 0x6070)
                w = E(0x4001, 0x6070, uint32_t(out.dma_addr));
        }
    };
    patch_addr(table);
    patch_addr(table1);
    patch_addr(act);
    auto patch = [&](uint32_t target, uint32_t reg, uint32_t value) {
        for (auto& w : act)
            if ((w & 0xffff) == reg && ((w >> 48) & 0xffff) == target)
                w = E(target, reg, value);
    };
    patch(0x2001, 0x5018, uint32_t(in.dma_addr));
    patch(0x1001, 0x4020, uint32_t(out.dma_addr));
    patch(0x1001, 0x4068, uint32_t(float_to_half(2040.0f)) << 16);
    const int rc = rk_npu_rk3562_submit_lut3(
        dom, table.data(), 588, table1.data(), 588, act.data(), 93);
    std::printf("lut3 rc=%d\n", rc);
    if (rc) return 6;
    if (rk_npu_mem_sync(ctx, &out, RK_NPU_SYNC_FROM_DEVICE)) {
        std::printf("sync out failed\n");
        return 7;
    }
    const auto* op = static_cast<const uint16_t*>(out.vaddr);
    double e2 = 0, r2 = 0;
    float mx = 0;
    for (int i = 0; i < n; ++i) {
        const float got = half_to_float(op[i]);
        const float ref = std::exp(x[size_t(i)]);
        const float d = got - ref;
        e2 += double(d) * d;
        r2 += double(ref) * ref;
        if (std::fabs(d) > mx) mx = std::fabs(d);
        if (i % 4096 == 0) std::printf("x=%.4f got=%.5f ref=%.5f\n",
                                       x[size_t(i)], got, ref);
    }
    std::printf("rel_rms=%.6g max_abs=%.6g %s\n", std::sqrt(e2 / r2), mx,
                std::sqrt(e2 / r2) < 0.02 ? "PASS" : "FAIL");
    rk_npu_mem_free(ctx, &in);
    rk_npu_mem_free(ctx, &out);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
