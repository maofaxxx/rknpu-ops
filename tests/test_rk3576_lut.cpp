#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_rk3576_lut.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;
using Clock = std::chrono::steady_clock;

static double check_block(const uint16_t* in, const uint16_t* out, size_t n, int stride_half) {
    double e2 = 0, r2 = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double got = half_to_float(out[i * size_t(stride_half)]);
        const double ref = std::exp(double(half_to_float(in[i])));
        const double d = got - ref;
        e2 += d * d; r2 += ref * ref; mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
    return mx > 0.005 || rel > 0.002 ? 1e9 + rel : rel;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    constexpr int N = 128 * 128;
    std::vector<uint16_t> hin(N), hout(N);
    for (int i = 0; i < N; ++i) {
        const float x = -16.0f * float(i) / float(N - 1);
        hin[i] = float_to_half(x);
    }

    const auto t0 = Clock::now();
    int rc = rk_npu_rk3576_lut_exp_f16_host(dom, hin.data(), hout.data(), N);
    const double ms1 = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    double e2 = 0, r2 = 0, mx = 0;
    for (int i = 0; i < N; ++i) {
        const double got = half_to_float(hout[i]);
        const double ref = std::exp(double(half_to_float(hin[i])));
        const double d = got - ref;
        e2 += d * d; r2 += ref * ref; mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));

    /* Back-to-back host call: the first call leaves the wide-output hazard
     * unless the library clears it. */
    std::vector<uint16_t> hout2(N);
    const int rc2 = rk_npu_rk3576_lut_exp_f16_host(dom, hin.data(), hout2.data(), N);
    const bool same2 = rc2 == 0 && std::memcmp(hout.data(), hout2.data(), N * 2) == 0;

    /* Batch API with two blocks in one job. */
    constexpr size_t kInBlock = size_t(N) * 2;
    constexpr size_t kOutBlock = size_t(N) * 8 * 2;
    rk_npu_mem bin{}, bout{};
    int brc = rk_npu_mem_alloc(dom, 2 * kInBlock, RK_NPU_MEM_DATA_DEFAULT, &bin);
    if (!brc) brc = rk_npu_mem_alloc(dom, 2 * kOutBlock, RK_NPU_MEM_DATA_DEFAULT, &bout);
    double brel = 0, br2 = 0, bmax = 0;
    if (!brc) {
        std::vector<uint16_t> b0(N), b1(N), expected(N);
        for (int i = 0; i < N; ++i) {
            b0[i] = float_to_half(-15.0f * float(i) / float(N - 1));
            b1[i] = float_to_half(-0.5f * float(i) / float(N - 1));
            (void)expected;
        }
        std::memset(bin.vaddr, 0, 2 * kInBlock);
        std::memcpy(static_cast<uint8_t*>(bin.vaddr), b0.data(), kInBlock);
        std::memcpy(static_cast<uint8_t*>(bin.vaddr) + kInBlock, b1.data(), kInBlock);
        std::memset(bout.vaddr, 0, 2 * kOutBlock);
        brc = rk_npu_rk3576_lut_exp_f16_batch(dom, &bin, &bout, 2, kOutBlock);
        if (!brc) {
            const auto* op = static_cast<const uint16_t*>(bout.vaddr);
            const auto* p0 = static_cast<const uint16_t*>(bin.vaddr);
            const auto* p1 = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>(bin.vaddr) + kInBlock);
            for (int b = 0; b < 2; ++b) {
                const uint16_t* ip = b == 0 ? p0 : p1;
                const uint16_t* outp = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(bout.vaddr) + size_t(b) * kOutBlock);
                for (int i = 0; i < N; ++i) {
                    const double got = half_to_float(outp[size_t(i) * 8]);
                    const double ref = std::exp(double(half_to_float(ip[i])));
                    const double d = got - ref;
                    brel += d * d;
                    br2 += ref * ref;
                    bmax = std::max(bmax, std::fabs(d));
                }
            }
            brel = std::sqrt(brel / std::max(br2, 1e-30));
        }
    }
    if (bin.handle) rk_npu_mem_free(ctx, &bin);
    if (bout.handle) rk_npu_mem_free(ctx, &bout);

    const bool pass = rc == 0 && rc2 == 0 && same2 && rel < 0.002 && mx < 0.005 &&
                      brc == 0 && bmax < 0.005 && brel < 0.01;
    std::printf("rk3576 lut host: rc=%d rel=%.6g max=%.4g %.3f ms repeat=%s; "
                "batch2: rc=%d max=%.4g %s\n",
                rc, rel, mx, ms1, same2 ? "bit-exact" : "DIFF",
                brc, bmax, pass ? "PASS" : "FAIL");
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass ? 0 : 1;
}
