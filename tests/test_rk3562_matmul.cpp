#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"
#include "../src/rk_npu_bfloat_bits.h"
#include "../src/rk_npu_swiglu_fp32_neon.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace {

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

bool gemm_plan_edges(rk_npu_iommu_domain* domain, const char* device) {
    auto make_plan = [](rk_npu_iommu_domain* owner, const rk_npu_rk3562_gemm_config& cfg) {
        return std::unique_ptr<rk_npu_rk3562_gemm_plan, decltype(&rk_npu_rk3562_gemm_plan_free)>(
            rk_npu_rk3562_gemm_plan_create_ex(owner, &cfg), rk_npu_rk3562_gemm_plan_free);
    };
    constexpr int M = 3, N = 65, K = 257;
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M;
    cfg.N = N;
    cfg.K = K;
    cfg.tile_m = 240;
    cfg.tile_n = 128;
    auto aligned_plan = make_plan(domain, cfg);
    rk_npu_rk3562_gemm_info info{};
    if (!aligned_plan || rk_npu_rk3562_gemm_plan_info(aligned_plan.get(), &info) ||
        info.tile_k != 256 || info.k_tiles != 2)
        return false;

    cfg.tile_m = 128;
    cfg.tile_n = 256;
    cfg.k_tile = 128;
    auto plan = make_plan(domain, cfg);
    std::vector<uint16_t> a(M * K), b(K * N);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            a[size_t(m) * K + k] = float_to_half(float((m + 1) * (k % 5 - 2)) / 8.0f);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            b[size_t(k) * N + n] = float_to_half(float((n % 7 - 3) * (k % 3 - 1)) / 16.0f);
    std::vector<float> out(M * N);
    if (!plan || rk_npu_rk3562_gemm_plan_pack_b(plan.get(), b.data()) ||
        rk_npu_rk3562_gemm_plan_run(plan.get(), M, a.data(), out.data()))
        return false;
    const auto matches_reference = [&]() {
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float expected = 0.0f;
                for (int k = 0; k < K; ++k)
                    expected += half_to_float(a[size_t(m) * K + k]) *
                                half_to_float(b[size_t(k) * N + n]);
                const float actual = out[size_t(m) * N + n];
                if (std::abs(actual - expected) > 1e-5f * (1.0f + std::abs(expected))) {
                    std::fprintf(stderr,
                                 "K-tiled A packing mismatch M=%d N=%d K=%d at (%d,%d): got %.8g expected %.8g\n",
                                 M, N, K, m, n, actual, expected);
                    return false;
                }
            }
        return true;
    };
    if (!matches_reference()) return false;

    {
        // 128-row plans hit a 384-element K cap; the automatic cap must round
        // down to a power of two (256) or the command chain fails to submit.
        rk_npu_rk3562_gemm_config narrow{};
        narrow.M = 128; narrow.N = 128; narrow.K = 512;
        narrow.core_mask = 1; narrow.dynamic_b = 0;
        narrow.tile_m = 128; narrow.tile_n = 128;
        auto narrow_plan = make_plan(domain, narrow);
        std::vector<uint16_t> na(128 * 512, float_to_half(0.5f));
        std::vector<uint16_t> nb(512 * 128, float_to_half(0.25f));
        std::vector<float> nc(128 * 128);
        if (!narrow_plan || rk_npu_rk3562_gemm_plan_pack_b(narrow_plan.get(), nb.data()) ||
            rk_npu_rk3562_gemm_plan_run(narrow_plan.get(), 128, na.data(), nc.data()) ||
            !std::all_of(nc.begin(), nc.end(), [](float x) { return x == 64.0f; }))
            return false;
    }

    {
        // Automatic full-N/full-K schedule: 300 rows split into two 192-row
        // A chunks, with one resident full-width B and no N/K tiling.
        rk_npu_rk3562_gemm_config wide{};
        wide.M = 300; wide.N = 768; wide.K = 512;
        wide.core_mask = 1; wide.dynamic_b = 0;
        auto wide_plan = make_plan(domain, wide);
        std::vector<uint16_t> wa(300 * 512, float_to_half(0.5f));
        std::vector<uint16_t> wb(512 * 768, float_to_half(0.25f));
        std::vector<float> wc(300 * 768);
        if (!wide_plan || rk_npu_rk3562_gemm_plan_pack_b(wide_plan.get(), wb.data()) ||
            rk_npu_rk3562_gemm_plan_run(wide_plan.get(), 300, wa.data(), wc.data()) ||
            !std::all_of(wc.begin(), wc.end(), [](float x) { return x == 64.0f; }))
            return false;
        const rk_npu_rk3562_packed_b_config wcfg{768, 512, 256, 768, 0, 0};
        std::unique_ptr<rk_npu_rk3562_packed_b, decltype(&rk_npu_rk3562_packed_b_free)> wp(
            rk_npu_rk3562_packed_b_create_config(domain, &wcfg), rk_npu_rk3562_packed_b_free);
        if (!wp || rk_npu_rk3562_packed_b_upload(wp.get(), wb.data()) ||
            rk_npu_rk3562_gemm_run_packed(wide_plan.get(), 300, wa.data(), wp.get(), wc.data()) ||
            !std::all_of(wc.begin(), wc.end(), [](float x) { return x == 64.0f; }))
            return false;
        if (rk_npu_rk3562_gemm_plan_run_device(wide_plan.get(), 300, wa.data()) ||
            !rk_npu_rk3562_gemm_plan_output_mem(wide_plan.get()) ||
            rk_npu_rk3562_gemm_plan_output_rows(wide_plan.get()) < 300)
            return false;
        std::vector<uint16_t> wa2(300 * 512, float_to_half(0.25f));
        if (rk_npu_rk3562_gemm_plan_run(wide_plan.get(), 300, wa2.data(), wc.data()) ||
            !std::all_of(wc.begin(), wc.end(), [](float x) { return x == 32.0f; }))
            return false;
    }

    {
        // Three 384-row chunks: two full tasks plus one 13-register patch.
        rk_npu_rk3562_gemm_config patch{};
        patch.M = 1024; patch.N = 768; patch.K = 256;
        patch.core_mask = 1; patch.dynamic_b = 0;
        auto patch_plan = make_plan(domain, patch);
        std::vector<uint16_t> pa(1024 * 256, float_to_half(0.5f));
        std::vector<uint16_t> pb(256 * 768, float_to_half(0.25f));
        std::vector<float> pc(1024 * 768);
        if (!patch_plan || rk_npu_rk3562_gemm_plan_pack_b(patch_plan.get(), pb.data()) ||
            rk_npu_rk3562_gemm_plan_run(patch_plan.get(), 1024, pa.data(), pc.data()) ||
            !std::all_of(pc.begin(), pc.end(), [](float x) { return x == 32.0f; }))
            return false;
    }

    const rk_npu_rk3562_packed_b_config packed_cfg{N, K, cfg.tile_m, cfg.tile_n, cfg.k_tile, 0};
    auto make_weights = [&packed_cfg](rk_npu_iommu_domain* owner) {
        return std::unique_ptr<rk_npu_rk3562_packed_b, decltype(&rk_npu_rk3562_packed_b_free)>(
            rk_npu_rk3562_packed_b_create_config(owner, &packed_cfg), rk_npu_rk3562_packed_b_free);
    };
    auto packed = make_weights(domain);
    if (!packed || rk_npu_rk3562_packed_b_upload(packed.get(), b.data())) return false;
    const auto* mem = rk_npu_rk3562_packed_b_mem(packed.get());
    if (!mem || rk_npu_rk3562_gemm_run_device_b(plan.get(), M, a.data(), mem, out.data()) ||
        !matches_reference())
        return false;
    const auto check = [&](const rk_npu_mem& candidate, int expected_status) {
        return rk_npu_rk3562_gemm_run_device_b(plan.get(), M, a.data(), &candidate, out.data()) ==
               expected_status;
    };
    auto invalid = *mem;
    invalid.ctx_id ^= 1;
    if (!check(invalid, RK_NPU_ERR_PARAM)) return false;
    invalid = *mem;
    invalid.iommu_domain_id ^= 1;
    if (!check(invalid, RK_NPU_ERR_DOMAIN)) return false;
    invalid = *mem;
    ++invalid.dma_addr;
    if (!check(invalid, RK_NPU_ERR_PARAM)) return false;
    invalid.dma_addr = UINT64_C(0xfffffff0);
    if (!check(invalid, RK_NPU_ERR_PARAM)) return false;
    invalid.dma_addr = UINT64_C(0x100000000);
    if (!check(invalid, RK_NPU_ERR_PARAM)) return false;
    invalid = *mem;
    invalid.size = 16;
    if (!check(invalid, RK_NPU_ERR_PARAM)) return false;

    std::unique_ptr<rk_npu_ctx, decltype(&rk_npu_close)> other_ctx(rk_npu_open(device), rk_npu_close);
    if (!other_ctx) return false;
    std::unique_ptr<rk_npu_iommu_domain, decltype(&rk_npu_iommu_domain_free)> other_domain(
        rk_npu_iommu_domain_create(other_ctx.get(), 0), rk_npu_iommu_domain_free);
    if (!other_domain) return false;
    auto foreign = make_weights(other_domain.get());
    if (!foreign || rk_npu_rk3562_packed_b_upload(foreign.get(), b.data()) ||
        rk_npu_rk3562_gemm_run_packed(plan.get(), M, a.data(), foreign.get(), out.data()) != RK_NPU_ERR_PARAM)
        return false;

    std::puts("GEMM plan custom packed B, automatic K alignment and DMA validation PASS");
    return true;
}

bool fp16_cases(rk_npu_iommu_domain* domain, int M, int K, int N, int batches) {
    std::vector<uint16_t> a(size_t(batches) * M * K), b(size_t(batches) * K * N);
    std::vector<float> c(size_t(batches) * M * N), expected(c.size()), bias(N);
    std::vector<uint16_t> operand(c.size()), half(c.size());
    for (size_t i = 0; i < a.size(); ++i) a[i] = float_to_half(float(int(i * 17 % 31) - 15) / 8);
    for (size_t i = 0; i < b.size(); ++i) b[i] = float_to_half(float(int(i * 13 % 23) - 11) / 8);
    for (size_t i = 0; i < operand.size(); ++i) operand[i] = float_to_half(float(int(i % 9) - 4) / 8);
    for (int n = 0; n < N; ++n) bias[n] = float(n % 7 - 3) * 0.1234567f;

    for (int batch = 0; batch < batches; ++batch)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    expected[(size_t(batch) * M + m) * N + n] +=
                        half_to_float(a[(size_t(batch) * M + m) * K + k]) *
                        half_to_float(b[(size_t(batch) * K + k) * N + n]);

    const int rc = rk_npu_rk3562_f16f16f32(domain, M, N, K, batches, a.data(), b.data(), c.data());
    if (rc) return false;
    for (size_t i = 0; i < c.size(); ++i) {
        // The DPU reduces within a K tile in hardware order; allow the last
        // FP32 ulp while still catching real layout/accumulation errors.
        if (std::abs(double(c[i]) - expected[i]) > 1e-6 * (1 + std::abs(double(expected[i])))) {
            std::fprintf(stderr, "FP16 M=%d K=%d N=%d B=%d rc=%d: C[%zu]=%g expected=%g\n",
                         M, K, N, batches, rc, i, c[i], expected[i]);
            return false;
        }
    }
    for (auto op : {RK_NPU_FUSE_NONE, RK_NPU_FUSE_MUL, RK_NPU_FUSE_ADD}) {
        if (rk_npu_rk3562_f16f16f16(domain, M, N, K, batches, a.data(), b.data(), op,
                                      op == RK_NPU_FUSE_NONE ? nullptr : operand.data(), half.data()))
            return false;
        for (size_t i = 0; i < half.size(); ++i) {
            float value = c[i];
            if (op == RK_NPU_FUSE_MUL) value *= half_to_float(operand[i]);
            if (op == RK_NPU_FUSE_ADD) value += half_to_float(operand[i]);
            const uint16_t want = float_to_half(value);
            // The DPU multiply may normalize -0 to +0; both compare equal.
            if (half[i] != want && !(value == 0.0f && half_to_float(half[i]) == 0.0f))
                return false;
        }
    }
    if (rk_npu_rk3562_f16_gelu(domain, M, N, K, a.data(), b.data(), bias.data(), half.data()))
        return false;
    for (size_t i = 0; i < size_t(M) * N; ++i) {
        const double x = c[i] + bias[i % N];
        const double ref = 0.5 * x * (1 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) *
                                                 (x + 0.044715 * x * x * x)));
        if (std::abs(half_to_float(half[i]) - ref) > 0.001 * (1 + std::abs(ref))) return false;
    }
    std::printf("FP16 M=%d K=%d N=%d B=%d: FP32/FP16 output, MUL/ADD and GELU PASS\n", M, K, N, batches);
    return true;
}

bool int8_batch(rk_npu_iommu_domain* domain) {
    constexpr int M = 17, N = 40, K = 33, batches = 2;
    std::vector<int8_t> a(batches * M * K), b(batches * K * N);
    std::vector<float> c(batches * M * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = int8_t(int(i * 17 % 256) - 128);
    for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i * 43 % 255) - 127);
    if (rk_npu_rk3562_i8i8f32(domain, M, N, K, batches, a.data(), b.data(), c.data())) return false;
    for (int batch = 0; batch < batches; ++batch)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                int32_t expected = 0;
                for (int k = 0; k < K; ++k)
                    expected += int32_t(a[(batch * M + m) * K + k]) * b[(batch * K + k) * N + n];
                if (c[(batch * M + m) * N + n] != float(expected)) return false;
            }
    std::puts("INT8 BMM -> FP32 PASS");
    return true;
}


std::vector<float> quant_reference(int M, int N, int K, const std::vector<float>& a,
                                   const std::vector<int8_t>& b, const float* scales_a,
                                   const std::vector<float>& scales_b, bool nearest_even = false) {
    std::vector<float> c(size_t(M) * N);
    for (int m = 0; m < M; ++m) {
        float max_abs = 0;
        for (int k = 0; k < K; ++k) max_abs = std::max(max_abs, std::abs(a[size_t(m) * K + k]));
        const float scale = scales_a ? scales_a[m] : (max_abs == 0 ? 1.0f : max_abs / 127.0f);
        for (int n = 0; n < N; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < K; ++k) {
                const float code = nearest_even ? std::nearbyint(a[size_t(m) * K + k] / scale)
                                 : std::round(a[size_t(m) * K + k] * (1.0f / scale));
                sum += int32_t(std::clamp(code, -127.0f, 127.0f)) * b[size_t(k) * N + n];
            }
            c[size_t(m) * N + n] = (float(sum) * scale) * scales_b[n];
        }
    }
    return c;
}

bool quant_cases(rk_npu_iommu_domain* domain) {
    constexpr int M = 17, N = 40, K = 33;
    std::vector<float> a(M * K), c(M * N), a_scale(M, 0.125f), b_scale(N, 0.0625f);
    std::vector<uint16_t> a16(a.size()), c16(c.size());
    std::vector<int8_t> b(K * N), a4(M * K);
    std::vector<int32_t> c32(M * N);
    for (size_t i = 0; i < a.size(); ++i) {
        a4[i] = int8_t(int(i * 5 % 16) - 8);
        a[i] = i < K ? 0.0f : float(a4[i]) / 8;
        a16[i] = float_to_half(a[i]);
    }
    for (int weight_bits : {4, 8}) {
        const int bound = 1 << (weight_bits - 1);
        for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i * 43 % (bound * 2)) - bound);
        for (const float* scales : {static_cast<const float*>(nullptr), static_cast<const float*>(a_scale.data())}) {
            const auto expected = quant_reference(M, N, K, a, b, scales, b_scale);
            if (rk_npu_rk3562_quant_f32(domain, M, N, K, weight_bits, a.data(), b.data(),
                                       scales, b_scale.data(), c.data()) || c != expected)
                return false;
            if (rk_npu_rk3562_quant_f16(domain, M, N, K, weight_bits, a16.data(), b.data(),
                                       scales, b_scale.data(), c16.data()))
                return false;
            for (size_t i = 0; i < c16.size(); ++i)
                if (c16[i] != float_to_half(expected[i])) return false;
        }
        if (weight_bits == 4) {
            if (rk_npu_rk3562_i4i4i32(domain, M, N, K, a4.data(), b.data(), c32.data())) return false;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    int32_t expected = 0;
                    for (int k = 0; k < K; ++k)
                        expected += int32_t(a4[size_t(m) * K + k]) * b[size_t(k) * N + n];
                    if (c32[size_t(m) * N + n] != expected) return false;
                }
        }
    }
    if (rk_npu_rk3562_i4i4i32(domain, M, N, K, a4.data(), b.data(), c32.data()) != RK_NPU_ERR_PARAM)
        return false;
    std::puts("W8A8/W4A8 FP16 and FP32, static/dynamic, integer W4A4 PASS");
    return true;
}

bool ffn_case(rk_npu_iommu_domain* domain) {
    constexpr int M = 3, K = 35, H = 23, N = 9;
    std::vector<float> a(M * K), middle(M * H), expected_middle(M * H), c(M * N);
    std::vector<float> scales_gu(H * 2, 0.125f), scales_down(N, 0.0625f);
    std::vector<int8_t> gate_up(K * H * 2), down(H * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i * 17 % 23) - 11) / 16;
    for (size_t i = 0; i < gate_up.size(); ++i) gate_up[i] = int8_t(int(i * 7 % 16) - 8);
    for (size_t i = 0; i < down.size(); ++i) down[i] = int8_t(int(i * 11 % 16) - 8);
    const auto projected = quant_reference(M, 2 * H, K, a, gate_up, nullptr, scales_gu);
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < H; ++h) {
            const float gate = projected[m * H * 2 + h];
            expected_middle[m * H + h] = (gate / (1 + std::exp(-gate))) * projected[m * H * 2 + H + h];
        }
    const auto expected = quant_reference(M, N, H, expected_middle, down, nullptr, scales_down);
    if (rk_npu_rk3562_w4a8_swiglu(domain, M, H, K, a.data(), gate_up.data(), scales_gu.data(), middle.data()) ||
        middle != expected_middle ||
        rk_npu_rk3562_w4a8_ffn(domain, M, N, K, H, a.data(), gate_up.data(), scales_gu.data(),
                               down.data(), scales_down.data(), c.data()) || c != expected)
        return false;
    std::puts("W4A8 SwiGLU / complete FFN PASS");
    return true;
}

bool swiglu_case(rk_npu_iommu_domain* domain) {
    struct Shape {
        int M, N, K;
    };
    // N = 48: 24 gates are not a multiple of sixteen, so the call is refused.
    constexpr Shape shapes[] = {{1, 9728, 896}, {3, 256, 64},  {4, 256, 4096}, {5, 512, 896},
                                {7, 48, 4096},  {33, 9728, 896}, {128, 9728, 896}};
    for (const Shape& s : shapes) {
        const int M = s.M, N = s.N, K = s.K, half = N / 2;
        std::vector<int8_t> b(size_t(K) * N);
        std::vector<float> scale_b(N), a(size_t(M) * K), plain(size_t(M) * N);
        std::vector<float> expected(size_t(M) * half), fused(size_t(M) * half);
        unsigned random = 4321u + unsigned(M * 7 + N);
        for (auto& v : b) {
            random = random * 1664525u + 1013904223u;
            v = int8_t(int(random >> 24) % 251 - 125);
        }
        for (auto& v : scale_b) {
            random = random * 1664525u + 1013904223u;
            v = 0.002f + 0.0005f * float(random >> 28);
        }
        for (auto& v : a) {
            random = random * 1664525u + 1013904223u;
            v = float(int(random >> 20) % 4001 - 2000) / 700;
        }
        auto* packed = rk_npu_rk3562_quant_b_create(domain, N, K, 8, 0, 0);
        if (!packed || rk_npu_rk3562_quant_b_upload(packed, b.data())) return false;
        const bool refused = N == 48;
        bool ok = !rk_npu_rk3562_quant_f32_packed(domain, M, N, K, 8, a.data(), nullptr, packed,
                                                  scale_b.data(), plain.data());
        const int rc = rk_npu_rk3562_quant_f32_packed_swiglu(domain, M, N, K, 8, a.data(), nullptr,
                                                             packed, scale_b.data(), fused.data());
        if (refused ? rc == 0 : rc != 0) ok = false;
        // The engine's way: each row's gate and up halves, sixteen at a time,
        // through the library's FP32 SwiGLU kernel.
        for (int m = 0; ok && !refused && m < M; ++m)
            for (int h = 0; h < half; h += 16) {
                alignas(16) float gate[16], up[16];
                std::memcpy(gate, &plain[size_t(m) * N + h], sizeof gate);
                std::memcpy(up, &plain[size_t(m) * N + half + h], sizeof up);
                rknpu2_matmul_open::detail::swiglu_fp32::apply16<false>(
                    gate, up, expected.data() + size_t(m) * half + h);
            }
        if (ok && !refused &&
            std::memcmp(expected.data(), fused.data(), expected.size() * sizeof(float)) != 0)
            ok = false;
        rk_npu_rk3562_quant_b_free(packed);
        if (!ok) return false;
    }
    std::puts("W8A8 FP32 SwiGLU read in the matmul accumulators PASS");
    return true;
}

bool attention_case(rk_npu_iommu_domain* domain, int heads, int groups, int causal_offset, bool use_mask) {
    constexpr int Q = 3, S = 35, D = 32;
    std::vector<uint16_t> q(heads * Q * D), k(groups * S * D), v(k.size());
    std::vector<float> c(q.size());
    uint8_t mask[Q * S];
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i * 17 % 31) - 15) / 16);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float_to_half(float(int(i * 13 % 23) - 11) / 16);
        v[i] = float_to_half(float(int(i * 29 % 19) - 9) / 8);
    }
    for (int i = 0; i < Q * S; ++i) mask[i] = i >= S && i % 3;
    if (rk_npu_rk3562_attention_f16(domain, heads, groups, Q, S, D, q.data(), k.data(), v.data(),
                                    0, causal_offset, use_mask ? mask : nullptr, c.data()))
        return false;
    for (int h = 0; h < heads; ++h)
        for (int t = 0; t < Q; ++t) {
            const int group = h / (heads / groups);
            double weights[S]{}, total = 0;
            for (int s = 0; s < S; ++s) {
                if ((causal_offset >= 0 && s > causal_offset + t) ||
                    (use_mask && !mask[t * S + s]))
                    continue;
                double score = 0;
                for (int d = 0; d < D; ++d)
                    score += half_to_float(q[(h * Q + t) * D + d]) *
                             half_to_float(k[(group * S + s) * D + d]);
                weights[s] = std::exp(score / std::sqrt(double(D)));
                total += weights[s];
            }
            for (int d = 0; d < D; ++d) {
                double expected = 0;
                for (int s = 0; total > 0 && s < S; ++s)
                    expected += (weights[s] / total) * half_to_float(v[(group * S + s) * D + d]);
                if (std::abs(c[(h * Q + t) * D + d] - expected) > 0.0007) return false;
            }
        }
    std::printf("FP16 attention heads=%d kv=%d causal=%d mask=%d PASS\n",
                heads, groups, causal_offset, use_mask);
    return true;
}

bool moe_case(rk_npu_iommu_domain* domain, bool prequantized) {
    constexpr int M = 2, K = 31, H = 17, experts_count = 2, slots = 3;
    std::vector<float> a(M*K), c(M*K), expected(M*K);
    std::vector<float> sgu(2*H, 0.0625f), sd(K, 0.03125f);
    std::vector<int8_t> gu[experts_count], down[experts_count];
    rk_npu_rk3562_expert experts[experts_count]{};
    std::vector<int8_t> codes(M*K);
    float row_scales[M] = {0.00390625f, 0.015625f};
    for (size_t i = 0; i < codes.size(); ++i)
        codes[i] = int8_t(int(i * 23 % 256) - 128);
    const int32_t ids[M * slots] = {0, 0, 1, 1, 0, 1};
    const float routes[M * slots] = {0.125f, 0.25f, 0.625f, 0.5f, 0.0f, 0.5f};
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i * 11 % 19) - 9) / 16;
    for (int e = 0; e < experts_count; ++e) {
        gu[e].resize(K * H * 2);
        down[e].resize(H * K);
        const int bits = e == 0 ? 8 : 4;
        const int bound = 1 << (bits - 1);
        for (size_t i = 0; i < gu[e].size(); ++i) gu[e][i] = int8_t(int(i * 7 % (2*bound)) - bound);
        for (size_t i = 0; i < down[e].size(); ++i) down[e][i] = int8_t(int(i * 11 % (2*bound)) - bound);
        experts[e] = {bits, gu[e].data(), sgu.data(), down[e].data(), sd.data()};
    }

    for (int row = 0; row < M; ++row)
        for (int slot = 0; slot <= slots; ++slot) {
            const int expert = slot == slots ? 0 : ids[row * slots + slot];
            const float coefficient = slot == slots ? 1 : routes[row * slots + slot];
            if (coefficient == 0) continue;
            const std::vector<float> token(a.begin() + row*K, a.begin() + (row+1)*K);
            std::vector<float> projected;
            if (prequantized) {
                projected.resize(2*H);
                for (int col = 0; col < 2*H; ++col) {
                    int32_t product = 0;
                    for (int k = 0; k < K; ++k)
                        product += int32_t(codes[row*K+k]) * gu[expert][k*2*H+col];
                    projected[col] = (float(product) * row_scales[row]) * sgu[col];
                }
            } else {
                projected = quant_reference(1, 2*H, K, token, gu[expert], nullptr, sgu, true);
            }
            std::vector<float> middle(H);
            for (int h = 0; h < H; ++h)
                middle[h] = (projected[h] / (1 + std::exp(-projected[h]))) * projected[H + h];
            const auto y = quant_reference(1, K, H, middle, down[expert], nullptr, sd, true);
            for (int k = 0; k < K; ++k) expected[row*K+k] += coefficient * y[k];
        }
    const int result = prequantized ?
        rk_npu_rk3562_moe_i8(domain,M,K,H,codes.data(),row_scales,experts_count,experts,&experts[0],
                             slots,ids,routes,c.data()) :
        rk_npu_rk3562_moe_f32(domain,M,K,H,a.data(),experts_count,experts,&experts[0],
                              slots,ids,routes,c.data());
    if (result || c != expected) {
        std::fprintf(stderr, "MoE prequantized=%d rc=%d\n", prequantized, result);
        return false;
    }
    if (prequantized) {
        row_scales[1] = 0.0f;
        if (rk_npu_rk3562_moe_i8(domain,M,K,H,codes.data(),row_scales,experts_count,experts,&experts[0],
                                 slots,ids,routes,c.data()) != RK_NPU_ERR_PARAM || c != expected)
            return false;
    }
    std::printf("%s W8/W4 MoE, shared expert and duplicate routes PASS\n",
                prequantized ? "Prequantized INT8" : "FP32-input");
    return true;
}

bool flatquant_case(rk_npu_iommu_domain* domain, bool use_transform) {
    constexpr int M = 3, L = 2, R = 3, K = L*R, N = 35;
    const float left[L*L] = {1, 0.5f, -0.25f, 1};
    const float right[R*R] = {1, 0, -0.5f, 0.25f, 1, 0.5f, 0, -0.25f, 1};
    rk_npu_w4a4_transform transform{};
    rk_npu_w4a4_transform_init(&transform);
    transform.left_dim = use_transform ? L : 0;
    transform.right_dim = use_transform ? R : 0;
    transform.left = left;
    transform.right = right;
    transform.negative_clip_ratio = 0.75f;
    transform.positive_clip_ratio = 0.875f;
    std::vector<float> a(M*K), c(M*N), w_scale(N, 0.125f);
    std::vector<int8_t> b(K*N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = i < K ? 0.0f : float(int(i*13%23)-11)/16;
    for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i*7%16)-8);
    if (rk_npu_rk3562_flatquant_f32(domain, M, N, K, a.data(), b.data(), w_scale.data(),
                                   &transform, c.data()))
        return false;
    for (int m = 0; m < M; ++m) {
        float val[K]{}, tmp[K]{};
        if (use_transform) {
            for (int l = 0; l < L; ++l)
                for (int r = 0; r < R; ++r) {
                    for (int t = 0; t < L; ++t) tmp[l*R+r] += left[t*L+l] * a[m*K+t*R+r];
                    tmp[l*R+r] = half_to_float(float_to_half(tmp[l*R+r]));
                }
            for (int l = 0; l < L; ++l)
                for (int r = 0; r < R; ++r) {
                    for (int t = 0; t < R; ++t) val[l*R+r] += tmp[l*R+t] * right[t*R+r];
                    val[l*R+r] = half_to_float(float_to_half(val[l*R+r]));
                }
        } else {
            std::copy_n(a.data() + m*K, K, val);
        }
        const auto extrema = std::minmax_element(val, val + K);
        const float absmax = std::max(-*extrema.first * transform.negative_clip_ratio,
                                      *extrema.second * transform.positive_clip_ratio);
        const float scale = absmax > 0 ? absmax / 7 : 1.0f;
        for (int n = 0; n < N; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < K; ++k)
                sum += int32_t(std::clamp(std::nearbyint(val[k] * (1.0f / scale)), -8.0f, 7.0f)) * b[k*N+n];
            if (c[m*N+n] != (float(sum) * scale) * w_scale[n]) return false;
        }
    }
    std::vector<uint16_t> a16(a.size()), c16(c.size());
    std::transform(a.begin(), a.end(), a16.begin(), float_to_half);
    if (rk_npu_rk3562_flatquant_f16(domain, M, N, K, a16.data(), b.data(), w_scale.data(),
                                    &transform, c16.data()))
        return false;
    for (size_t i = 0; i < c16.size(); ++i)
        if (c16[i] != float_to_half(c[i])) return false;
    std::printf("FlatQuant FP16/FP32 %s PASS\n", use_transform ? "Kronecker transform" : "identity");
    return true;
}

bool rms_case(rk_npu_iommu_domain* domain, int M, int D = 4096) {
    constexpr float eps = 1e-5f;
    std::vector<uint16_t> x(M*D), residual(x.size()), sum(x.size()), out(x.size()), gamma(D);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float_to_half(float(int(i * 7 % 39) - 19) / 32);
        residual[i] = float_to_half(float(int(i * 17 % 31) - 15) / 32);
    }
    for (int d = 0; d < D; ++d) gamma[d] = float_to_half(1.0f + float(d%7)/16);
    if (rk_npu_rk3562_add_rmsnorm_f16(domain, M, D, eps, x.data(), residual.data(), gamma.data(),
                                     sum.data(), out.data()))
        return false;
    for (int m = 0; m < M; ++m) {
        double squares = 0;
        for (int d = 0; d < D; ++d) {
            const size_t i = size_t(m)*D+d;
            const float ref = half_to_float(x[i]) + half_to_float(residual[i]);
            if (sum[i] != float_to_half(ref)) return false;
            squares += double(ref) * ref;
        }
        const double inverse = 1 / std::sqrt(squares / D + eps);
        for (int d = 0; d < D; ++d) {
            const size_t i = size_t(m)*D+d;
            const double expected = half_to_float(sum[i]) * inverse * half_to_float(gamma[d]);
            if (std::abs(half_to_float(out[i]) - expected) > 0.001 * (1 + std::abs(expected))) return false;
        }
    }
    std::printf("Add + RMSNorm M=%d D=%d PASS\n", M, D);
    return true;
}

bool mla_case(rk_npu_iommu_domain* domain, bool absorbed) {
    constexpr int Q = 2, S = 3, H = 16, Latent = 512, L = 128, Rope = 64, D = L + Rope;
    std::vector<uint16_t> q(Q*H*D), latent(S*Latent), rope(S*Rope), w(H*2*L*Latent);
    std::vector<float> gate(Q*H), output(Q*H*L);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i*11%31)-15)/16);
    for (size_t i = 0; i < latent.size(); ++i) latent[i] = float_to_half(float(int(i*17%23)-11)/16);
    for (size_t i = 0; i < rope.size(); ++i) rope[i] = float_to_half(float(int(i*7%19)-9)/16);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = float(int(i%5)-2)/4;
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < L; ++d) {
            w[(h*2*L+d)*Latent+(h+d)%Latent] = float_to_half(0.5f);
            w[(h*2*L+L+d)*Latent+(2*h+3*d)%Latent] = float_to_half(-0.25f);
        }
    }
    const auto run = absorbed ? rk_npu_rk3562_mla_absorbed_f16 : rk_npu_rk3562_mla_expanded_f16;
    if (run(domain, Q, S, q.data(), latent.data(), rope.data(), w.data(),
                                       gate.data(), 1, nullptr, output.data()))
        return false;
    for (int t = 0; t < Q; ++t)
        for (int h = 0; h < H; ++h) {
            double weights[S]{}, total = 0;
            for (int s = 0; s < S && s <= 1+t; ++s) {
                double score = 0;
                for (int d = 0; d < D; ++d) {
                    const float key = d < L ? 0.5f * half_to_float(latent[s*Latent+(h+d)%Latent])
                                            : half_to_float(rope[s*Rope+d-L]);
                    score += half_to_float(q[(t*H+h)*D+d])*key;
                }
                weights[s] = std::exp(score/std::sqrt(double(D)));
                total += weights[s];
            }
            const double gain = 1.0/(1+std::exp(-double(gate[t*H+h])));
            for (int d = 0; d < L; ++d) {
                double expected = 0;
                for (int s = 0; s < S; ++s)
                    expected += (weights[s]/total) * (-0.25f * half_to_float(latent[s*Latent+(2*h+3*d)%Latent]));
                if (std::abs(output[(t*H+h)*L+d] - expected*gain) > 0.0002) return false;
            }
        }
    std::printf("%s Ling3 Tiny gated MLA PASS\n", absorbed ? "Absorbed" : "Expanded");
    return true;
}

bool bf16_case(rk_npu_iommu_domain* domain, int M, int N, int K, int batches) {
    using rknpu2_matmul_open::bits::bfloat_to_float;
    using rknpu2_matmul_open::bits::float_to_bfloat;
    std::vector<uint16_t> a(size_t(batches) * M * K), b(size_t(batches) * K * N);
    std::vector<float> c(size_t(batches) * M * N), expected(c.size());
    std::vector<uint16_t> rounded(c.size());
    // Inputs and products deliberately extend beyond the FP16 range.
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_bfloat(float(int(i * 17 % 31) - 15) * 262144.0f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float_to_bfloat(float(int(i * 13 % 23) - 11) / 8);
    // Include a wide-exponent product whose inputs would overflow and
    // underflow FP16 respectively, with an exact unit result.
    if (M == 1 && N == 1 && K == 1) {
        a[0] = float_to_bfloat(0x1p80f);
        b[0] = float_to_bfloat(0x1p-80f);
    }
    for (int batch = 0; batch < batches; ++batch)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k)
                    expected[(size_t(batch) * M + m) * N + n] +=
                        bfloat_to_float(a[(size_t(batch) * M + m) * K + k]) *
                        bfloat_to_float(b[(size_t(batch) * K + k) * N + n]);
    const int result = rk_npu_rk3562_bf16bf16f32(domain, M, N, K, batches, a.data(), b.data(), c.data());
    if (result || c != expected) {
        std::fprintf(stderr, "BF16 M=%d K=%d N=%d B=%d rc=%d first=%g expected=%g\n",
                     M, K, N, batches, result, c[0], expected[0]);
        return false;
    }
    if (rk_npu_rk3562_bf16bf16bf16(domain, M, N, K, batches, a.data(), b.data(), rounded.data()))
        return false;
    for (size_t i = 0; i < c.size(); ++i)
        if (rounded[i] != float_to_bfloat(expected[i])) return false;
    std::printf("BF16 M=%d K=%d N=%d B=%d: FP32/BF16 output PASS\n", M, K, N, batches);
    return true;
}

float truncate_tf32(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits &= 0xffffe000u;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool tf32_case(rk_npu_iommu_domain* domain, int M, int N, int K, int batches) {
    std::vector<float> a(size_t(batches) * M * K), b(size_t(batches) * K * N);
    std::vector<float> c(size_t(batches) * M * N);
    std::vector<double> expected(c.size()), magnitude(c.size());
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float(int(i * 17 % 31) - 15) * 65536.0f + 259.0f;
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float(int(i * 13 % 23) - 11) / 8 + 0x1p-13f;
    if (M == 1 && N == 1 && K == 1) {
        a[0] = 0x1.003p80f;
        b[0] = 0x1.ffep-81f;
    }
    bool differs_from_fp32 = false;
    for (int batch = 0; batch < batches; ++batch)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double untruncated = 0.0;
                const size_t index = (size_t(batch) * M + m) * N + n;
                double& value = expected[index];
                for (int k = 0; k < K; ++k) {
                    const float av = a[(size_t(batch) * M + m) * K + k];
                    const float bv = b[(size_t(batch) * K + k) * N + n];
                    const double product = double(truncate_tf32(av)) * truncate_tf32(bv);
                    value += product;
                    magnitude[index] += std::abs(product);
                    untruncated += double(av) * bv;
                }
                differs_from_fp32 |= std::abs(value - untruncated) > 1e-6 * std::max(1.0, std::abs(value));
            }

    const int result = rk_npu_rk3562_tf32tf32f32(domain, M, N, K, batches, a.data(), b.data(), c.data());
    if (result || !differs_from_fp32) return false;
    // Bound FP32 accumulation error by the sum of product magnitudes, which
    // also covers cancellation and CPU addition across K tiles.
    const double roundoff = (double(K) + (K + 15) / 16 + 1) * std::numeric_limits<float>::epsilon();
    for (size_t i = 0; i < c.size(); ++i) {
        if (!std::isfinite(c[i]) ||
            std::abs(c[i] - expected[i]) > roundoff * magnitude[i]) {
            std::fprintf(stderr, "TF32 M=%d K=%d N=%d B=%d C[%zu]=%.10g expected=%.10g\n",
                         M, K, N, batches, i, c[i], expected[i]);
            return false;
        }
    }
    std::printf("TF32 M=%d K=%d N=%d B=%d: truncation and FP32 output PASS\n", M, K, N, batches);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    auto* ctx = rk_npu_open(argc > 1 ? argv[1] : nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) {
        rk_npu_close(ctx);
        return 2;
    }
    bool ok = gemm_plan_edges(domain, argc > 1 ? argv[1] : nullptr);
    if (!ok) std::fputs("GEMM plan edge tests failed\n", stderr);
    ok = fp16_cases(domain, 1, 1, 1, 1) && ok;
    ok = fp16_cases(domain, 4, 32, 32, 1) && ok;
    ok = fp16_cases(domain, 17, 31, 40, 2) && ok;
    ok = fp16_cases(domain, 33, 31, 177, 1) && ok;
    ok = fp16_cases(domain, 17, 33, 40, 2) && ok;
    ok = fp16_cases(domain, 4, 4095, 33, 1) && ok;
    ok = fp16_cases(domain, 4, 4097, 33, 1) && ok;
    ok = int8_batch(domain) && ok;
    ok = bf16_case(domain, 1, 1, 1, 1) && ok;
    ok = bf16_case(domain, 16, 32, 32, 1) && ok;
    ok = bf16_case(domain, 17, 40, 33, 2) && ok;
    ok = bf16_case(domain, 4, 33, 4096, 1) && ok;
    ok = tf32_case(domain, 1, 1, 1, 1) && ok;
    ok = tf32_case(domain, 16, 32, 16, 1) && ok;
    ok = tf32_case(domain, 17, 40, 33, 2) && ok;
    ok = tf32_case(domain, 4, 33, 2048, 1) && ok;
    ok = quant_cases(domain) && ok;
    ok = ffn_case(domain) && ok;
    ok = swiglu_case(domain) && ok;
    ok = moe_case(domain, false) && ok;
    ok = moe_case(domain, true) && ok;
    ok = flatquant_case(domain, false) && ok;
    ok = flatquant_case(domain, true) && ok;
    ok = rms_case(domain, 1) && ok;
    ok = rms_case(domain, 128) && ok;
    ok = rms_case(domain, 17, 2051) && ok;
    ok = attention_case(domain, 2, 2, -1, false) && ok;
    ok = attention_case(domain, 4, 2, 8, true) && ok;
    ok = attention_case(domain, 2, 1, -1, true) && ok;
    ok = mla_case(domain, false) && ok;
    ok = mla_case(domain, true) && ok;
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return ok ? 0 : 1;
}
