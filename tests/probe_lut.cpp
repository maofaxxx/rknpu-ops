#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void build_table(uint16_t* table, int32_t offset, float scale, bool tanh_mode,
                        bool fp16_bits) {
    for (int i = 0; i < 2 * 513; ++i) {
        const int bank = i / 513;
        const int entry = i % 513;
        const int logical = bank == 0 ? entry : 510 + entry;
        const int j = std::min(logical, 1020);
        const float x = (float(j) * 32.0f - float(offset)) / scale;
        const float y = tanh_mode ? std::tanh(x) : sigmoidf(x);
        if (fp16_bits) {
            table[i] = float_to_half(y);
        } else {
            const int code = int(std::nearbyint(y * 32768.0f));
            table[i] = uint16_t(std::clamp(code, 0, 32767));
        }
    }
}

static void build_mask_table(uint16_t* table, int32_t offset, float scale, bool fp16_bits) {
    for (int i = 0; i < 2 * 513; ++i) {
        const int bank = i / 513;
        const int entry = i % 513;
        const int logical = bank == 0 ? entry : 510 + entry;
        const int j = std::min(logical, 1020);
        const float x = (float(j) * 32.0f - float(offset)) / scale;
        const float y = x < 0.0f ? 1.0f : 0.0f;
        if (fp16_bits) table[i] = float_to_half(y);
        else table[i] = uint16_t(std::nearbyint(y * 32767.0f));
    }
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }
    setvbuf(stdout, nullptr, _IONBF, 0);

    rk_npu_mem a{}, c{}, c2{}, c3{};
    if (rk_npu_mem_alloc(dom, 512 * sizeof(uint16_t), RK_NPU_MEM_DATA_DEFAULT, &a) ||
        rk_npu_mem_alloc(dom, 512 * sizeof(uint16_t), RK_NPU_MEM_DATA_DEFAULT, &c) ||
        rk_npu_mem_alloc(dom, 512 * sizeof(uint16_t), RK_NPU_MEM_DATA_DEFAULT, &c2) ||
        rk_npu_mem_alloc(dom, 512 * sizeof(uint16_t), RK_NPU_MEM_DATA_DEFAULT, &c3)) {
        std::printf("alloc failed\n");
        return 3;
    }
    auto* ah = static_cast<uint16_t*>(a.vaddr);
    auto* ch = static_cast<uint16_t*>(c.vaddr);
    auto* ch2 = static_cast<uint16_t*>(c2.vaddr);
    auto* ch3 = static_cast<uint16_t*>(c3.vaddr);

    std::vector<float> probes;
    for (float x = -15.5f; x <= 15.5f; x += 0.5f) probes.push_back(x);
    const int n = int(probes.size());
    for (int i = 0; i < 512; ++i) ah[i] = 0;
    for (int i = 0; i < n; ++i) ah[i] = float_to_half(probes[i]);
    rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE);

    struct Config { int32_t offset; float scale; };
    const Config configs[] = {
        {32640, 2040.f}, {16320, 1020.f}, {8160, 510.f}, {65280, 4080.f},
        {0, 1020.f}, {0, 2040.f},
    };
    uint16_t table[2 * 513];
    for (int bits_mode = 0; bits_mode < 2; ++bits_mode) {
        std::printf("=== table mode %s ===\n", bits_mode ? "fp16-bits" : "q15-integer");
        for (const auto& cfg : configs) {
            build_table(table, cfg.offset, cfg.scale, false, bits_mode == 1);
            std::fill(ch, ch + 512, uint16_t(0));
            rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_TO_DEVICE);
            const int rc = rk_npu_rk3562_lut_table_f16_device(
                dom, 16, 32, table, cfg.offset, float_to_half(cfg.scale), &a, &c);
            if (rc) { std::printf("offset=%d scale=%.0f rc=%d\n", cfg.offset, cfg.scale, rc); continue; }
            rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_FROM_DEVICE);
            double e2 = 0, r2 = 0;
            float worst = 0;
            for (int i = 0; i < n; ++i) {
                const float want = sigmoidf(probes[i]);
                const float got = half_to_float(ch[i]);
                e2 += double(got - want) * (got - want);
                r2 += double(want) * want;
                worst = std::max(worst, std::fabs(got - want));
            }
            std::printf("offset=%5d scale=%5.0f  rms=%.4g worst=%.4g  "
                        "x=-2:%g x=-1:%g x=0:%g x=1:%g x=2:%g\n",
                        cfg.offset, cfg.scale, std::sqrt(e2 / std::max(r2, 1e-30)), worst,
                        half_to_float(ch[27]), half_to_float(ch[29]),
                        half_to_float(ch[31]), half_to_float(ch[33]), half_to_float(ch[35]));
        }
    }

    std::printf("=== sign-mask sigmoid ===\n");
    uint16_t sig_tab[2 * 513], mask_tab[2 * 513];
    build_table(sig_tab, 32640, 2040.f, false, false);
    build_mask_table(mask_tab, 32640, 2040.f, false);
    for (int i = 0; i < 512; ++i) ah[i] = 0;
    for (int i = 0; i < n; ++i) ah[i] = float_to_half(probes[i]);
    rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE);
    const int r1 = rk_npu_rk3562_lut_table_f16_device(
        dom, 16, 32, sig_tab, 32640, float_to_half(2040.f), &a, &c);
    for (int i = 0; i < n; ++i) ah[i] = float_to_half(-probes[i]);
    rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE);
    const int r2 = rk_npu_rk3562_lut_table_f16_device(
        dom, 16, 32, sig_tab, 32640, float_to_half(2040.f), &a, &c2);
    const int r3 = rk_npu_rk3562_lut_table_f16_device(
        dom, 16, 32, mask_tab, 32640, float_to_half(2040.f), &a, &c3);
    rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_FROM_DEVICE);
    rk_npu_mem_sync(ctx, &c2, RK_NPU_SYNC_FROM_DEVICE);
    rk_npu_mem_sync(ctx, &c3, RK_NPU_SYNC_FROM_DEVICE);
    double e2m = 0, r2m = 0;
    float worstm = 0;
    int countm = 0;
    for (int i = 0; i < n; ++i) {
        if (std::fabs(probes[i]) > 8.0f) continue;
        const float sneg = half_to_float(ch[i]) / 32768.0f;
        const float spos = half_to_float(ch2[i]) / 32768.0f;
        const float mask = half_to_float(ch3[i]) / 32768.0f;
        const float s = sneg + mask * (1.0f - spos - sneg);
        const float want = sigmoidf(probes[i]);
        e2m += double(s - want) * (s - want);
        r2m += double(want) * want;
        worstm = std::max(worstm, std::fabs(s - want));
        ++countm;
    }
    std::printf("rc=%d/%d/%d  rms=%.3g worst=%.3g  "
                "x=-2:%g x=-1:%g x=0:%g x=1:%g x=2:%g\n",
                r1, r2, r3, std::sqrt(e2m / std::max(r2m, 1e-30)), worstm,
                half_to_float(ch[27]) / 32768.0f, half_to_float(ch[29]) / 32768.0f,
                half_to_float(ch[31]) / 32768.0f, half_to_float(ch[33]) / 32768.0f,
                half_to_float(ch[35]) / 32768.0f);
    const int show[] = {27, 29, 31, 33, 35};
    std::printf("sign-combined");
    for (int k = 0; k < 5; ++k) {
        const int i = show[k];
        const float sneg = half_to_float(ch[i]) / 32768.0f;
        const float spos = half_to_float(ch2[i]) / 32768.0f;
        const float mask = half_to_float(ch3[i]) / 32768.0f;
        const float s = sneg + mask * (1.0f - spos - sneg);
        std::printf(" x=%.1f:%g", probes[i], s);
    }
    std::printf("\n");

    std::printf("=== negative table ===\n");
    {
        uint16_t neg_tab[2 * 513];
        for (int i = 0; i < 2 * 513; ++i) neg_tab[i] = uint16_t(int16_t(-16384));
        for (int i = 0; i < 512; ++i) ah[i] = 0;
        rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE);
        const int rn = rk_npu_rk3562_lut_table_f16_device(
            dom, 16, 32, neg_tab, 32640, float_to_half(2040.f), &a, &c);
        rk_npu_mem_sync(ctx, &c, RK_NPU_SYNC_FROM_DEVICE);
        std::printf("rc=%d out0=%g out1=%g\n", rn,
                    half_to_float(ch[0]), half_to_float(ch[1]));
    }

    rk_npu_mem_free(ctx, &a);
    rk_npu_mem_free(ctx, &c);
    rk_npu_mem_free(ctx, &c2);
    rk_npu_mem_free(ctx, &c3);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
