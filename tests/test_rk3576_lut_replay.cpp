#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"
#include "rk3576_lut_prog.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;
namespace d = rknpu2_matmul_open::detail;
using Clock = std::chrono::steady_clock;

static void patch(std::vector<uint64_t>& body, uint32_t target, uint32_t reg, uint32_t value) {
    for (auto& w : body)
        if (((w >> 48) & 0xffff) == target && (w & 0xffff) == reg)
            w = E(target, reg, value);
}

static void build_exp_table(std::vector<uint64_t>& load, int16_t* tneg, int16_t* tpos) {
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
    for (auto& w : load) {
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
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    const bool do_exp = argc > 2 && std::string(argv[2]) == "exp";
    const bool bench = argc > 2 && std::string(argv[2]) == "bench";
    bool whole = false, ones = false;
    for (int ai = 2; ai < argc; ++ai) {
        if (std::string(argv[ai]) == "whole") whole = true;
        if (std::string(argv[ai]) == "ones") ones = true;
    }
    const int iterations = bench && argc > 3 ? std::atoi(argv[3]) : 1;
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    constexpr int N = 128;
    constexpr size_t px = size_t(N) * N;
    rk_npu_mem input{}, weight{}, output{}, bs{}, dummy{}, cmd{}, task{};
    if (rk_npu_mem_alloc(dom, px * 2, RK_NPU_MEM_DATA_DEFAULT, &input) ||
        rk_npu_mem_alloc(dom, 4096, RK_NPU_MEM_DATA_DEFAULT, &weight) ||
        rk_npu_mem_alloc(dom, px * 8 * 2, RK_NPU_MEM_DATA_DEFAULT, &output) ||
        rk_npu_mem_alloc(dom, 16384, RK_NPU_MEM_DATA_DEFAULT, &bs) ||
        rk_npu_mem_alloc(dom, 4096, RK_NPU_MEM_DATA_DEFAULT, &dummy) ||
        rk_npu_mem_alloc(dom, 131072, RK_NPU_MEM_DATA_DEFAULT, &cmd) ||
        rk_npu_mem_alloc(dom, 4096, RK_NPU_MEM_TASK_PAGED, &task)) {
        std::printf("alloc failed\n");
        return 3;
    }

    auto* in = static_cast<uint16_t*>(input.vaddr);
    auto* wt = static_cast<uint16_t*>(weight.vaddr);
    auto* out = static_cast<uint16_t*>(output.vaddr);
    std::vector<float> x(px);
    std::vector<uint16_t> hin(px), hout(px);

    std::vector<uint64_t> load(kLutLoad, kLutLoad + sizeof(kLutLoad) / 8);
    std::vector<uint64_t> conv(kLutConv, kLutConv + sizeof(kLutConv) / 8);
    int16_t tneg[513], tpos[513];
    uint16_t cmul = 0x6912;  /* fp16 2596.0, vendor sigmoid */
    if (do_exp) {
        build_exp_table(load, tneg, tpos);
        cmul = 0x6400;       /* fp16 1024.0 */
    }

    patch(load, 0x1001, 0x4018, uint32_t(dummy.dma_addr));
    patch(load, 0x2001, 0x5018, uint32_t(dummy.dma_addr));
    patch(conv, 0x0201, 0x1088, uint32_t(input.dma_addr));
    patch(conv, 0x0201, 0x1110, uint32_t(weight.dma_addr));
    patch(conv, 0x1001, 0x4018, uint32_t(output.dma_addr));
    patch(conv, 0x2001, 0x5018, 0u);
    patch(conv, 0x2001, 0x5020, uint32_t(bs.dma_addr));
    patch(conv, 0x2001, 0x5030, uint32_t(bs.dma_addr + 0x40));
    patch(conv, 0x1001, 0x4060, 0x20u);   /* vendor active BN scales by C */
    if (do_exp) {
        const uint32_t clo = uint32_t(uint16_t(tneg[0]));
        const uint32_t chi = uint32_t(uint16_t(tpos[512]));
        patch(conv, 0x1001, 0x4188, clo << 16);
        patch(conv, 0x1001, 0x418c, (clo << 16) | clo);
        patch(conv, 0x1001, 0x4190, chi << 16);
        patch(conv, 0x1001, 0x4194, (chi << 16) | chi);
    }

    if (whole) {
        patch(conv, 0x1001, 0x4010, 0xA0000002u);
        patch(conv, 0x1001, 0x4030, 0x00000310u);
        patch(conv, 0x1001, 0x4038, 0x00000053u);
        patch(conv, 0x1001, 0x4044, 0x00000002u);
        patch(conv, 0x1001, 0x4050, 0x00023333u);
        patch(conv, 0x1001, 0x40AC, 0u);
        patch(conv, 0x1001, 0x40B0, 1u);
        patch(conv, 0x1001, 0x40B4, 0u);
        patch(conv, 0x1001, 0x40B8, 0x0000C000u);
    }
    std::memset(weight.vaddr, 0, 4096);
    wt[0] = float_to_half(1.0f);
    std::memset(bs.vaddr, 0, 16384);
    std::memcpy(bs.vaddr, kLutBs, sizeof(kLutBs));
    reinterpret_cast<uint16_t*>(bs.vaddr)[48] = cmul;
    std::memset(dummy.vaddr, 0, 4096);

    auto* words = static_cast<uint64_t*>(cmd.vaddr);
    auto* tasks = static_cast<rknpu_task*>(task.vaddr);
    std::memset(words, 0, cmd.size);
    std::memset(tasks, 0, task.size);
    const std::vector<std::vector<uint64_t>> bodies{load, conv};
    const std::vector<int> base{0, int((load.size() + 4 + 7) & ~size_t(7))};
    d::write_chain(words, tasks, cmd.dma_addr, bodies, base, d::ChainCfg{0x1d, 0, 0x1d});
    {
        const size_t t0 = size_t(base[0]) + load.size();
        const size_t t1 = size_t(base[1]) + conv.size();
        words[t1 + 0] = 0;
        words[t1 + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, 0x00010000u);
        words[t1 + 2] = E(T_VERSION, 0, 0);
        words[t1 + 3] = E(T_PC, R_OPERATION_ENABLE, 0x0100001du);
        words[t0 + 3] = E(T_PC, R_OPERATION_ENABLE, 0x18u);
    }
    tasks[0].op_idx = 1; tasks[1].op_idx = 1;
    tasks[0].enable_mask = 0x18; tasks[1].enable_mask = 0x1d;
    tasks[0].int_mask = 0x300; tasks[1].int_mask = 0x300;
    tasks[0].int_clear = 0x1ffff; tasks[1].int_clear = 0x1ffff;

    rk_npu_mem_sync(ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &task, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &weight, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &bs, RK_NPU_SYNC_TO_DEVICE);

    double e2 = 0, r2 = 0, mx = 0;
    const auto t_start = Clock::now();
    for (int it = 0; it < iterations; ++it) {
        for (size_t i = 0; i < px; ++i) {
            if (ones) {
                x[i] = 1.0f; hin[i] = float_to_half(1.0f);
            } else if (do_exp) {
                x[i] = -16.0f * float(i) / float(px - 1);
                hin[i] = float_to_half(x[i]);
            } else {
                x[i] = 1.5f * std::sin(float(i) * 0.017f);
                hin[i] = float_to_half(x[i]);
            }
        }
        std::memset(input.vaddr, 0, px * 2);
        std::memcpy(in, hin.data(), px * sizeof(uint16_t));
        std::memset(output.vaddr, 0, px * 8 * 2);
        rk_npu_mem_sync(ctx, &input, RK_NPU_SYNC_TO_DEVICE);
        rk_npu_mem_sync(ctx, &output, RK_NPU_SYNC_TO_DEVICE);
        const auto tr0 = Clock::now();
        int rc = 0;
        {
            FILE* fp = std::fopen("/sys/kernel/debug/rknpu/power", "w");
            if (fp) { std::fputs("off\n", fp); std::fclose(fp); }
            fp = std::fopen("/sys/kernel/debug/rknpu/power", "w");
            if (fp) { std::fputs("on\n", fp); std::fclose(fp); }
        }
        const double reset_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
        const auto ts0 = Clock::now();
        if (!rc) {
            rknpu_submit job{};
            job.flags = RKNPU_JOB_PC;
            job.timeout = 2000;
            job.task_number = 2;
            job.task_obj_addr = task.obj_addr;
            job.core_mask = 0;
            job.fence_fd = -1;
            job.subcore_task[0] = {0, 2};
            rc = ioctl(ctx->fd, IOCTL_SUBMIT, &job) < 0 ? RK_NPU_ERR_SUBMIT : 0;
        }
        const double submit_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
        if (!rc) rc = rk_npu_mem_sync(ctx, &output, RK_NPU_SYNC_FROM_DEVICE);
        if (rc) { std::printf("submit/sync rc=%d\n", rc); return 4; }
        if (bench) std::printf("  it%d reset=%.3fms submit=%.3fms\n", it, reset_ms, submit_ms);
        if (whole) {
            const auto* rw = static_cast<const uint32_t*>(output.vaddr);
            std::printf("whole words:");
            for (int i = 0; i < 16; ++i) std::printf(" %08x", rw[i]);
            std::printf("\nwhole floats:");
            for (int i = 0; i < 16; ++i) {
                float f; std::memcpy(&f, &rw[i], 4);
                std::printf(" %.5g", f);
            }
            std::printf("\n");
            int cnt8 = 0, cnt16 = 0, other = 0;
            for (size_t i = 0; i < px * 8 * 2 / 4; ++i) {
                if (rw[i] == 0) continue;
                float f; std::memcpy(&f, &rw[i], 4);
                if (std::fabs(f - 0.731f) < 0.002f) ++cnt8;
                else if (std::fabs(f - 23955.0f) < 100.0f) ++cnt16;
                else ++other;
            }
            std::printf("whole hist: f0731=%d f23955=%d other=%d\n", cnt8, cnt16, other);
            return 0;
        }
        for (size_t i = 0; i < px; ++i) hout[i] = out[i * 8];
        if (it == 0) {
            for (size_t i = 0; i < px; ++i) {
                const double got = half_to_float(hout[i]);
                const double xv = half_to_float(hin[i]);
                const double ref = do_exp ? std::exp(xv) : 1.0 / (1.0 + std::exp(-xv));
                const double diff = got - ref;
                e2 += diff * diff; r2 += ref * ref;
                mx = std::max(mx, std::fabs(diff));
            }
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count() / iterations;
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    const size_t bad_idx = size_t(std::max_element(hout.begin(), hout.end()) - hout.begin());
    (void)bad_idx;
    const double ref0 = do_exp ? std::exp(double(x[0])) : 1.0 / (1.0 + std::exp(-double(x[0])));
    const bool pass = rel < 0.002 && mx < 0.005;
    std::printf("rk3576 lut %s: out[0]=%.6f ref=%.6f rel=%.6g max=%.4g %.3f ms/call %s\n",
                do_exp ? "exp" : "sigmoid", half_to_float(hout[0]), ref0, rel, mx, ms,
                pass ? "PASS" : "FAIL");

    rk_npu_mem_free(ctx, &input); rk_npu_mem_free(ctx, &weight); rk_npu_mem_free(ctx, &output);
    rk_npu_mem_free(ctx, &bs); rk_npu_mem_free(ctx, &dummy); rk_npu_mem_free(ctx, &cmd);
    rk_npu_mem_free(ctx, &task);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass ? 0 : 1;
}
