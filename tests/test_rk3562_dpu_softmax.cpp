#include "rk_npu_rk3562_ops.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_rk3562_softmax.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;
using rknpu2_matmul_open::rk3562::SoftmaxMaskBias;
using rknpu2_matmul_open::rk3562::softmax_sliced_bytes;
using rknpu2_matmul_open::rk3562::softmax_sliced_offset;

namespace {

enum MaskMode { Unmasked = 0, Causal = 1, Sparse = 2, EqualLarge = 3, EqualNeg = 4 };

bool run_case(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom, int rows, int cols, MaskMode mode) {
    const int cols_pad8 = align_up(cols, 8);
    const size_t bytes = softmax_sliced_bytes(rows, cols);
    const bool use_mask = (mode == Causal || mode == Sparse || (cols % 8 != 0));

    rk_npu_mem m_in{}, m_mb{}, m_mm{}, m_out{}, m_out2{};
    int rc = rk_npu_mem_alloc(dom, bytes, RK_NPU_MEM_DATA_DEFAULT, &m_in);
    if (!rc && use_mask) rc = rk_npu_mem_alloc(dom, bytes, RK_NPU_MEM_DATA_DEFAULT, &m_mb);
    if (!rc && use_mask) rc = rk_npu_mem_alloc(dom, bytes, RK_NPU_MEM_DATA_DEFAULT, &m_mm);
    if (!rc) rc = rk_npu_mem_alloc(dom, bytes, RK_NPU_MEM_DATA_DEFAULT, &m_out);
    if (!rc) rc = rk_npu_mem_alloc(dom, bytes, RK_NPU_MEM_DATA_DEFAULT, &m_out2);
    if (rc) {
        std::fprintf(stderr, "FAIL alloc rows=%d cols=%d mode=%d rc=%d\n", rows, cols, mode, rc);
        return false;
    }

    auto* pin = static_cast<uint16_t*>(m_in.vaddr);
    std::fill_n(pin, bytes / 2, float_to_half(use_mask ? 0.0f : SoftmaxMaskBias));
    uint16_t* pmb = use_mask ? static_cast<uint16_t*>(m_mb.vaddr) : nullptr;
    uint16_t* pmm = use_mask ? static_cast<uint16_t*>(m_mm.vaddr) : nullptr;
    if (use_mask) {
        std::fill_n(pmb, bytes / 2, float_to_half(SoftmaxMaskBias));
        std::fill_n(pmm, bytes / 2, float_to_half(0.0f));
    }

    std::vector<double> host_in(size_t(rows) * cols);
    std::vector<uint8_t> allowed(size_t(rows) * cols, 1);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            bool ok = true;
            if (mode == Causal) ok = (c <= r);
            else if (mode == Sparse) ok = (c == 0 || (c + r) % 7 == 0);
            allowed[size_t(r) * cols + c] = ok ? 1 : 0;

            float val = 0.0f;
            if (mode == EqualLarge) val = 1000.0f;
            else if (mode == EqualNeg) val = -1000.0f;
            else val = float(r % 11) * 0.35f - float((c * 7 + r * 3) % 29) * 0.4f;

            const uint16_t hv = float_to_half(val);
            host_in[size_t(r) * cols + c] = double(half_to_float(hv));
            const size_t off = softmax_sliced_offset(r, c, cols_pad8);
            pin[off] = hv;
            if (use_mask) {
                pmb[off] = float_to_half(ok ? 0.0f : SoftmaxMaskBias);
                pmm[off] = float_to_half(ok ? 1.0f : 0.0f);
            }
        }
    }

    rk_npu_mem_sync(ctx, &m_in, RK_NPU_SYNC_TO_DEVICE);
    if (use_mask) {
        rk_npu_mem_sync(ctx, &m_mb, RK_NPU_SYNC_TO_DEVICE);
        rk_npu_mem_sync(ctx, &m_mm, RK_NPU_SYNC_TO_DEVICE);
    }

    auto t0 = std::chrono::steady_clock::now();
    rc = rk_npu_rk3562_softmax_f16_device(dom, rows, cols, &m_in,
                                          use_mask ? &m_mb : nullptr,
                                          use_mask ? &m_mm : nullptr, &m_out);
    auto t1 = std::chrono::steady_clock::now();
    int rc2 = rk_npu_rk3562_softmax_f16_device(dom, rows, cols, &m_in,
                                               use_mask ? &m_mb : nullptr,
                                               use_mask ? &m_mm : nullptr, &m_out2);
    rk_npu_mem_sync(ctx, &m_out, RK_NPU_SYNC_FROM_DEVICE);
    rk_npu_mem_sync(ctx, &m_out2, RK_NPU_SYNC_FROM_DEVICE);

    const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const auto* pout = static_cast<const uint16_t*>(m_out.vaddr);
    const auto* pout2 = static_cast<const uint16_t*>(m_out2.vaddr);

    bool repeatable = true;
    double max_abs = 0.0, max_l1 = 0.0, max_masked = 0.0;
    for (int r = 0; r < rows; ++r) {
        double mx = -1e30;
        for (int c = 0; c < cols; ++c)
            if (allowed[size_t(r) * cols + c])
                mx = std::max(mx, host_in[size_t(r) * cols + c]);
        double sum = 0.0;
        for (int c = 0; c < cols; ++c)
            if (allowed[size_t(r) * cols + c])
                sum += std::exp(host_in[size_t(r) * cols + c] - mx);
        double l1 = 0.0;
        for (int c = 0; c < cols; ++c) {
            const size_t off = softmax_sliced_offset(r, c, cols_pad8);
            if (pout[off] != pout2[off]) repeatable = false;
            const double got = double(half_to_float(pout[off]));
            const double ref = allowed[size_t(r) * cols + c]
                                   ? std::exp(host_in[size_t(r) * cols + c] - mx) / sum
                                   : 0.0;
            if (!allowed[size_t(r) * cols + c]) max_masked = std::max(max_masked, std::fabs(got));
            const double err = std::fabs(got - ref);
            max_abs = std::max(max_abs, err);
            l1 += err;
        }
        max_l1 = std::max(max_l1, l1);
    }

    rk_npu_mem_free(ctx, &m_out2);
    rk_npu_mem_free(ctx, &m_out);
    if (use_mask) { rk_npu_mem_free(ctx, &m_mm); rk_npu_mem_free(ctx, &m_mb); }
    rk_npu_mem_free(ctx, &m_in);

    const bool ok = (rc == RK_NPU_OK && rc2 == RK_NPU_OK && repeatable &&
                     std::isfinite(max_l1) && max_l1 <= 0.003 && max_masked == 0.0);
    std::printf("%s rows=%2d cols=%4d mode=%d rc=%d repeat=%d max_abs=%.6f max_L1=%.6f masked=%.6f wall_us=%.1f\n",
                ok ? "PASS" : "FAIL", rows, cols, int(mode), rc, int(repeatable),
                max_abs, max_l1, max_masked, elapsed_us);
    return ok;
}

}  // namespace

int main() {
    rk_npu_ctx* ctx = rk_npu_open(nullptr);
    if (!ctx) { std::fprintf(stderr, "rk_npu_open failed\n"); return 1; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { rk_npu_close(ctx); return 1; }

    int pass = 0, fail = 0;
    const int cols_list[] = {1, 17, 128, 257, 512, 1024, 1912, 2048};
    for (int cols : cols_list) {
        for (MaskMode mode : {Unmasked, Causal, Sparse, EqualLarge, EqualNeg}) {
            if (run_case(ctx, dom, 7, cols, mode)) ++pass; else ++fail;
        }
    }
    // Multi-slice (rows > 16)
    for (int rows : {1, 14, 16, 33}) {
        for (int cols : {257, 2048}) {
            if (run_case(ctx, dom, rows, cols, Causal)) ++pass; else ++fail;
            if (run_case(ctx, dom, rows, cols, Unmasked)) ++pass; else ++fail;
        }
    }

    std::printf("SUMMARY: pass=%d fail=%d\n", pass, fail);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return fail == 0 ? 0 : 1;
}
