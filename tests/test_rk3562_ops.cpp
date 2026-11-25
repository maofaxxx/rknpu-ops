#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

bool close(double got, double want, double tolerance) {
    return std::abs(got - want) <= tolerance * (1.0 + std::abs(want));
}

bool device_elementwise(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain, int Count) {
    const size_t Bytes = size_t(Count) * sizeof(uint16_t);
    rk_npu_mem a{}, b{}, sum{}, result{};
    const auto verify = [&]() {
        for (auto* mem : {&a, &b, &sum, &result})
            if (rk_npu_mem_alloc(domain, Bytes, RK_NPU_MEM_DATA_DEFAULT, mem)) return false;
        auto* x = static_cast<uint16_t*>(a.vaddr);
        auto* y = static_cast<uint16_t*>(b.vaddr);
        for (int i = 0; i < Count; ++i) {
            x[i] = float_to_half(float(i % 17 - 8) / 8);
            y[i] = float_to_half(float(i % 13 + 1) / 8);
        }
        if (rk_npu_mem_sync(ctx, &a, RK_NPU_SYNC_TO_DEVICE) ||
            rk_npu_mem_sync(ctx, &b, RK_NPU_SYNC_TO_DEVICE)) return false;
        const auto run = rk_npu_rk3562_elementwise_f16_device;
        if (run(domain, Count - 1, RK_NPU_FUSE_ADD, &a, &b, &sum) != RK_NPU_ERR_PARAM ||
            run(domain, Count, RK_NPU_FUSE_ADD, &a, &b, &a) != RK_NPU_ERR_PARAM ||
            run(domain, Count, RK_NPU_FUSE_ADD, &a, &b, &sum) ||
            run(domain, Count, RK_NPU_FUSE_MUL, &sum, &b, &result) ||
            rk_npu_mem_sync(ctx, &result, RK_NPU_SYNC_FROM_DEVICE)) return false;
        const auto* out = static_cast<const uint16_t*>(result.vaddr);
        for (int i = 0; i < Count; ++i) {
            const float rhs = half_to_float(y[i]);
            const auto expected = float_to_half((half_to_float(x[i]) + rhs) * rhs);
            if (out[i] != expected) return false;
        }
        return true;
    };
    const bool ok = verify();
    for (auto* mem : {&result, &sum, &b, &a})
        if (mem->handle) rk_npu_mem_free(ctx, mem);
    return ok;
}

bool gemm_to_device_mul(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain, int m, int n) {
    constexpr int K = 256;
    auto* plan = rk_npu_rk3562_gemm_plan_create_f16_device(domain, m, n, K);
    if (!plan) return false;
    rk_npu_mem scale{}, result{};
    const auto verify = [&]() {
        rk_npu_rk3562_gemm_info info{};
        if (rk_npu_rk3562_gemm_plan_info(plan, &info) || info.k_tiles != 1 ||
            info.n_tiles != 1 || info.tile_m <= 0) return false;
        std::vector<uint16_t> a(size_t(m) * K), b(size_t(K) * n);
        for (size_t i = 0; i < a.size(); ++i) a[i] = float_to_half(float(int((i * 13 + i / 17) % 29) - 14) / 16);
        for (size_t i = 0; i < b.size(); ++i) b[i] = float_to_half(float(int((i * 17 + i / 19) % 31) - 15) / 16);
        if (rk_npu_rk3562_gemm_plan_pack_b(plan, b.data()) ||
            rk_npu_rk3562_gemm_plan_run_device(plan, m, a.data())) return false;
        const auto* output = rk_npu_rk3562_gemm_plan_output_mem(plan);
        const int count = rk_npu_rk3562_gemm_plan_output_rows(plan) * n;
        const size_t bytes = size_t(count) * sizeof(uint16_t);
        if (!output || output->size < bytes ||
            rk_npu_mem_alloc(domain, bytes, RK_NPU_MEM_DATA_DEFAULT, &scale) ||
            rk_npu_mem_alloc(domain, bytes, RK_NPU_MEM_DATA_DEFAULT, &result)) return false;
        std::fill_n(static_cast<uint16_t*>(scale.vaddr), count, float_to_half(2.f));
        if (rk_npu_mem_sync(ctx, &scale, RK_NPU_SYNC_TO_DEVICE) ||
            rk_npu_rk3562_elementwise_f16_device(domain, count, RK_NPU_FUSE_MUL, output, &scale, &result) ||
            rk_npu_mem_sync(ctx, &result, RK_NPU_SYNC_FROM_DEVICE)) return false;
        const auto* actual = static_cast<const uint16_t*>(result.vaddr);
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                float sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += half_to_float(a[size_t(row) * K + k]) * half_to_float(b[size_t(k) * n + col]);
                const auto expected = float_to_half(2.f * half_to_float(float_to_half(sum)));
                const size_t index = size_t(row) * n + col;
                if (actual[index] != expected &&
                    ((actual[index] | expected) & 0x7fff)) return false;
            }
        }
        return true;
    };
    const bool ok = verify();
    for (auto* mem : {&result, &scale})
        if (mem->handle) rk_npu_mem_free(ctx, mem);
    rk_npu_rk3562_gemm_plan_free(plan);
    return ok;
}

bool gemm_chain(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain) {
    constexpr int M = 128, K = 768, N1 = 768, N2 = 256;
    auto* first = rk_npu_rk3562_gemm_plan_create_f16_device(domain, M, N1, K);
    auto* second = rk_npu_rk3562_gemm_plan_create_f16_device(domain, M, N2, K);
    if (!first || !second) {
        if (first) rk_npu_rk3562_gemm_plan_free(first);
        if (second) rk_npu_rk3562_gemm_plan_free(second);
        return false;
    }
    std::vector<uint16_t> a(size_t(M) * K), b1(size_t(K) * N1), b2(size_t(K) * N2);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int((i * 13 + i / 17) % 29) - 14) / 16);
    for (size_t i = 0; i < b1.size(); ++i)
        b1[i] = float_to_half(float(int((i * 17 + i / 19) % 31) - 15) / 16);
    for (size_t i = 0; i < b2.size(); ++i)
        b2[i] = float_to_half(float(int((i * 11 + i / 23) % 27) - 13) / 16);
    bool ok = rk_npu_rk3562_gemm_plan_pack_b(first, b1.data()) == 0 &&
              rk_npu_rk3562_gemm_plan_pack_b(second, b2.data()) == 0 &&
              rk_npu_rk3562_gemm_plan_run_device(first, M, a.data()) == 0;
    const rk_npu_mem* c1 = rk_npu_rk3562_gemm_plan_output_mem(first);
    ok = ok && c1 && c1->size >= size_t(M) * N1 * sizeof(uint16_t);
    if (ok) rk_npu_mem_sync(ctx, const_cast<rk_npu_mem*>(c1), RK_NPU_SYNC_FROM_DEVICE);
    // The first GEMM writes row-major FP16 C; feed it straight in as A.
    ok = ok && rk_npu_rk3562_gemm_plan_run_device_a(second, M, c1) == 0;
    const rk_npu_mem* c2 = rk_npu_rk3562_gemm_plan_output_mem(second);
    ok = ok && c2 && c2->size >= size_t(M) * N2 * sizeof(uint16_t);
    if (ok) rk_npu_mem_sync(ctx, const_cast<rk_npu_mem*>(c2), RK_NPU_SYNC_FROM_DEVICE);
    if (ok) {
        const auto* h1 = static_cast<const uint16_t*>(c1->vaddr);
        const auto* h2 = static_cast<const uint16_t*>(c2->vaddr);
        for (int i = 0; i < 128; ++i) {
            const int row = (i * 37) % M, col = (i * 53) % N2;
            double sum = 0;
            for (int k = 0; k < K; ++k)
                sum += double(half_to_float(h1[size_t(row) * N1 + k])) *
                       half_to_float(b2[size_t(k) * N2 + col]);
            if (h2[size_t(row) * N2 + col] != float_to_half(float(sum))) {
                ok = false;
                break;
            }
        }
    }
    rk_npu_rk3562_gemm_plan_free(first);
    rk_npu_rk3562_gemm_plan_free(second);
    return ok;
}

}  // namespace

int main() {
    auto* ctx = rk_npu_open(nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) return 2;

    check(device_elementwise(ctx, domain, 512), "device FP16 ADD -> MUL, one block");
    check(device_elementwise(ctx, domain, 32768), "device FP16 ADD -> MUL, 64-block chain");
    check(device_elementwise(ctx, domain, 33280), "device FP16 ADD -> MUL, chain boundary");
    check(gemm_to_device_mul(ctx, domain, 17, 256), "wide GEMM FP16 -> DPU MUL, padded rows");
    check(gemm_to_device_mul(ctx, domain, 1024, 256), "wide GEMM FP16 -> DPU MUL, multiple row tiles");
    check(gemm_to_device_mul(ctx, domain, 128, 768), "wide GEMM FP16 -> DPU MUL, N=768");
    check(gemm_chain(ctx, domain), "wide GEMM FP16 -> GEMM FP16 device chain");

    constexpr int Rows = 6, Cols = 35;
    std::vector<uint16_t> a(size_t(Rows) * Cols), b(a.size()), c(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 900.0f);
        b[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 1100.0f);
    }

    bool ok = true;
    int rc = rk_npu_rk3562_add_f16(domain, int(a.size()), a.data(), b.data(), c.data());
    for (size_t i = 0; i < a.size(); ++i)
        ok &= c[i] == float_to_half(half_to_float(a[i]) + half_to_float(b[i]));
    check(rc == RK_NPU_OK && ok, "add_f16");

    rc = rk_npu_rk3562_mul_f16(domain, int(a.size()), a.data(), b.data(), c.data());
    ok = true;
    for (size_t i = 0; i < a.size(); ++i)
        ok &= c[i] == float_to_half(half_to_float(a[i]) * half_to_float(b[i]));
    check(rc == RK_NPU_OK && ok, "mul_f16");

    for (int count : {511, 512, 513, 1057, 4097}) {
        std::vector<uint16_t> lhs(count), rhs(count), actual(count), expected(count);
        for (int i = 0; i < count; ++i) {
            lhs[i] = uint16_t(i * 9911);
            rhs[i] = uint16_t(i * 5119 + 2191);
        }
        for (auto op : {rk_npu_rk3562_add_f16, rk_npu_rk3562_mul_f16}) {
            const int host = op(nullptr, count, lhs.data(), rhs.data(), expected.data());
            const int device = op(domain, count, lhs.data(), rhs.data(), actual.data());
            std::printf("ADD/MUL count=%d\n", count);
            check(host == RK_NPU_OK && device == RK_NPU_OK && actual == expected,
                  op == rk_npu_rk3562_add_f16 ? "add_f16 wide/tail" : "mul_f16 wide/tail");
        }
    }

    rc = rk_npu_rk3562_scale_f16(domain, int(a.size()), a.data(), -0.375f, c.data());
    ok = true;
    for (size_t i = 0; i < a.size(); ++i)
        ok &= c[i] == float_to_half(half_to_float(a[i]) * -0.375f);
    check(rc == RK_NPU_OK && ok, "scale_f16");

    rc = rk_npu_rk3562_silu_f16(domain, int(a.size()), a.data(), c.data());
    ok = true;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = half_to_float(a[i]);
        const double want = x / (1.0 + std::exp(-x));
        ok &= std::abs(half_to_float(c[i]) - want) <= 0.002 * (1 + std::abs(want));
    }
    check(rc == RK_NPU_OK && ok, "silu_f16");

    std::vector<uint16_t> gate_up(size_t(Rows) * Cols * 2), sw(size_t(Rows) * Cols);
    for (size_t i = 0; i < gate_up.size(); ++i)
        gate_up[i] = float_to_half(float(int(i * 13 % 2001) - 1000) / 800.0f);
    rc = rk_npu_rk3562_swiglu_f16(domain, Rows, Cols, gate_up.data(), sw.data());
    ok = true;
    for (int m = 0; m < Rows; ++m)
        for (int h = 0; h < Cols; ++h) {
            const double gate = half_to_float(gate_up[size_t(m) * Cols * 2 + h]);
            const double up = half_to_float(gate_up[size_t(m) * Cols * 2 + Cols + h]);
            const double want = gate / (1.0 + std::exp(-gate)) * up;
            ok &= std::abs(half_to_float(sw[size_t(m) * Cols + h]) - want) <=
                  0.003 * (1 + std::abs(want));
        }
    check(rc == RK_NPU_OK && ok, "swiglu_f16");

    std::vector<float> f32(size_t(Rows) * Cols), soft(size_t(Rows) * Cols);
    for (size_t i = 0; i < f32.size(); ++i) f32[i] = float(int(i * 23 % 2001) - 1000) / 300.0f;
    rc = rk_npu_rk3562_softmax_f32(domain, Rows, Cols, f32.data(), 0.25f, soft.data());
    ok = true;
    for (int m = 0; m < Rows; ++m) {
        double maximum = -INFINITY, total = 0;
        for (int col = 0; col < Cols; ++col)
            maximum = std::max(maximum, double(f32[size_t(m) * Cols + col]) * 0.25);
        double want[Cols];
        for (int col = 0; col < Cols; ++col) {
            want[col] = std::exp(double(f32[size_t(m) * Cols + col]) * 0.25 - maximum);
            total += want[col];
        }
        for (int col = 0; col < Cols; ++col)
            ok &= close(soft[size_t(m) * Cols + col], want[col] / total, 1e-6);
    }
    check(rc == RK_NPU_OK && ok, "softmax_f32");

    std::vector<uint16_t> f16(f32.size()), soft16(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) f16[i] = float_to_half(f32[i]);
    rc = rk_npu_rk3562_softmax_f16(domain, Rows, Cols, f16.data(), 0.25f, soft16.data());
    ok = true;
    for (size_t i = 0; i < soft16.size(); ++i)
        ok &= close(half_to_float(soft16[i]), soft[i], 1e-3);
    check(rc == RK_NPU_OK && ok, "softmax_f16");

    constexpr int Tokens = 3, Heads = 2, Dim = 16, Rotary = 8;
    std::vector<uint16_t> rope_in(size_t(Tokens) * Heads * Dim), rope_out(rope_in.size());
    for (size_t i = 0; i < rope_in.size(); ++i)
        rope_in[i] = float_to_half(float(int(i * 31 % 2001) - 1000) / 700.0f);
    rc = rk_npu_rk3562_rope_f16(domain, Tokens, Heads, Dim, Rotary, 5, 10000.0f,
                                rope_in.data(), rope_out.data());
    ok = true;
    for (int t = 0; t < Tokens; ++t)
        for (int h = 0; h < Heads; ++h) {
            const size_t base = (size_t(t) * Heads + h) * Dim;
            for (int d = Rotary; d < Dim; ++d) ok &= rope_out[base + d] == rope_in[base + d];
            for (int i = 0; i < Rotary / 2; ++i) {
                const double frequency = std::pow(10000.0, -2.0 * i / Rotary);
                const double angle = double(5 + t) * frequency;
                const double x0 = half_to_float(rope_in[base + i]);
                const double x1 = half_to_float(rope_in[base + Rotary / 2 + i]);
                const uint16_t want0 = float_to_half(float(x0 * std::cos(angle) - x1 * std::sin(angle)));
                const uint16_t want1 = float_to_half(float(x0 * std::sin(angle) + x1 * std::cos(angle)));
                ok &= std::abs(half_to_float(rope_out[base + i]) - half_to_float(want0)) <= 0.002;
                ok &= std::abs(half_to_float(rope_out[base + Rotary / 2 + i]) - half_to_float(want1)) <= 0.002;
            }
        }
    check(rc == RK_NPU_OK && ok, "rope_f16");

    std::vector<float> sums(Rows), maxes(Rows);
    rc = rk_npu_rk3562_reduce_sum_f16(domain, Rows, Cols, a.data(), sums.data());
    ok = true;
    for (int m = 0; m < Rows; ++m) {
        double want = 0;
        for (int col = 0; col < Cols; ++col) want += half_to_float(a[size_t(m) * Cols + col]);
        ok &= close(sums[m], want, 1e-4);
    }
    check(rc == RK_NPU_OK && ok, "reduce_sum_f16 (NPU GEMM)");

    rc = rk_npu_rk3562_reduce_max_f16(domain, Rows, Cols, a.data(), maxes.data());
    ok = true;
    for (int m = 0; m < Rows; ++m) {
        float want = -INFINITY;
        for (int col = 0; col < Cols; ++col)
            want = std::max(want, half_to_float(a[size_t(m) * Cols + col]));
        ok &= maxes[m] == want;
    }
    check(rc == RK_NPU_OK && ok, "reduce_max_f16");

    std::vector<uint16_t> transposed(a.size());
    rc = rk_npu_rk3562_transpose_f16(domain, Rows, Cols, a.data(), transposed.data());
    ok = true;
    for (int m = 0; m < Rows; ++m)
        for (int col = 0; col < Cols; ++col)
            ok &= transposed[size_t(col) * Rows + m] == a[size_t(m) * Cols + col];
    check(rc == RK_NPU_OK && ok, "transpose_f16");

    const int32_t indices[3] = {4, 0, 4};
    std::vector<uint16_t> gathered(size_t(3) * Cols);
    rc = rk_npu_rk3562_gather_rows_f16(domain, Rows, Cols, a.data(), indices, 3, gathered.data());
    ok = true;
    for (int i = 0; i < 3; ++i)
        for (int col = 0; col < Cols; ++col)
            ok &= gathered[size_t(i) * Cols + col] == a[size_t(indices[i]) * Cols + col];
    check(rc == RK_NPU_OK && ok, "gather_rows_f16");

    std::vector<float> scattered(size_t(Rows) * Cols, 0.0f), part(size_t(3) * Cols);
    for (size_t i = 0; i < part.size(); ++i) part[i] = float(int(i * 7 % 21) - 10) / 8;
    rc = rk_npu_rk3562_scatter_add_rows_f32(domain, Rows, Cols, part.data(), indices, 3,
                                            scattered.data());
    std::vector<float> scatter_ref(size_t(Rows) * Cols, 0.0f);
    for (int i = 0; i < 3; ++i)
        for (int col = 0; col < Cols; ++col)
            scatter_ref[size_t(indices[i]) * Cols + col] += part[size_t(i) * Cols + col];
    check(rc == RK_NPU_OK && scattered == scatter_ref, "scatter_add_rows_f32");

    std::vector<int8_t> codes(a.size());
    std::vector<float> row_scale(Rows);
    rc = rk_npu_rk3562_quant_i8_f16(domain, Rows, Cols, a.data(), codes.data(), row_scale.data());
    ok = true;
    std::vector<int8_t> codes_ref(a.size());
    std::vector<float> scale_ref(Rows);
    for (int m = 0; m < Rows; ++m) {
        float maximum = 0;
        for (int col = 0; col < Cols; ++col)
            maximum = std::max(maximum, std::abs(half_to_float(a[size_t(m) * Cols + col])));
        const float scale = maximum == 0 ? 1.0f
            : std::max(maximum / 127.0f, std::numeric_limits<float>::min());
        scale_ref[m] = scale;
        for (int col = 0; col < Cols; ++col) {
            const float value = half_to_float(a[size_t(m) * Cols + col]);
            codes_ref[size_t(m) * Cols + col] =
                int8_t(std::round(std::clamp(value / scale, -127.0f, 127.0f)));
        }
    }
    ok &= codes == codes_ref && row_scale == scale_ref;
    check(rc == RK_NPU_OK && ok, "quant_i8_f16");

    std::vector<float> col_scale(Cols, 0.03125f);
    std::vector<float> deq32(a.size());
    std::vector<uint16_t> deq16(a.size());
    rc = rk_npu_rk3562_dequant_i8_f32(domain, Rows, Cols, codes.data(), row_scale.data(),
                                      col_scale.data(), deq32.data());
    rc |= rk_npu_rk3562_dequant_i8_f16(domain, Rows, Cols, codes.data(), row_scale.data(),
                                       col_scale.data(), deq16.data());
    ok = true;
    for (size_t i = 0; i < a.size(); ++i) {
        const float want = float(codes[i]) * row_scale[i / Cols] * col_scale[i % Cols];
        ok &= deq32[i] == want;
        ok &= deq16[i] == float_to_half(want);
    }
    check(rc == RK_NPU_OK && ok, "dequant_i8_f16/f32");

    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    std::printf("%s\n", g_failures ? "RESULT FAIL" : "RESULT PASS");
    return g_failures ? 1 : 0;
}
