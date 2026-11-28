#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    const int H = 32, I = 40, Kpad = 512, N = 2048;
    const int Kreal = I + H;  /* bias row is 511 */
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(-0.25f, 0.25f);

    std::vector<float> Wf(size_t(Kreal) * size_t(4 * H), 0.0f);
    std::vector<float> bias(size_t(4 * H), 0.0f);
    std::vector<float> x(size_t(I), 0.0f), h0(size_t(H), 0.0f), c0(size_t(H), 0.0f);
    for (auto& v : Wf) v = d(rng);
    for (auto& v : bias) v = d(rng);
    for (auto& v : x) v = d(rng);
    for (auto& v : h0) v = d(rng);
    for (auto& v : c0) v = d(rng);

    std::vector<uint16_t> B(size_t(Kpad) * N, 0);
    for (int g = 0; g < 4; ++g)
        for (int j = 0; j < H; ++j) {
            for (int k = 0; k < Kreal; ++k)
                B[size_t(k) * N + g * 512 + j] =
                    float_to_half(Wf[size_t(k) * 4 * H + g * H + j]);
            B[size_t(Kpad - 1) * N + g * 512 + j] = float_to_half(bias[g * H + j]);
        }
    for (int g = 0; g < 4; ++g)
        for (int j = H; j < 512; ++j)
            B[size_t(Kpad - 1) * N + g * 512 + j] = float_to_half(-100.0f);

    std::vector<uint16_t> A(Kpad, 0);
    for (int i = 0; i < I; ++i) A[i] = float_to_half(x[i]);
    for (int j = 0; j < H; ++j) A[I + j] = float_to_half(h0[j]);
    A[Kpad - 1] = float_to_half(1.0f);

    auto* plan = rk_npu_rk3562_gemm_plan_create_f16_device(dom, 1, N, Kpad);
    if (!plan || rk_npu_rk3562_gemm_plan_pack_b(plan, B.data())) {
        std::printf("plan failed\n");
        return 3;
    }
    rk_npu_mem c_in{}, c_out{}, h_out{};
    for (auto* m : {&c_in, &c_out, &h_out})
        if (rk_npu_mem_alloc(dom, 512 * 2, RK_NPU_MEM_DATA_DEFAULT, m)) {
            std::printf("alloc failed\n");
            return 3;
        }
    auto* ci = static_cast<uint16_t*>(c_in.vaddr);
    for (int j = 0; j < 512; ++j) ci[j] = j < H ? float_to_half(c0[j]) : 0;
    rk_npu_mem_sync(ctx, &c_in, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &c_out, RK_NPU_SYNC_TO_DEVICE);
    rk_npu_mem_sync(ctx, &h_out, RK_NPU_SYNC_TO_DEVICE);

    const int rc = rk_npu_rk3562_lstm_cell_f16_device(
        dom, plan, 1, A.data(), &c_in, &c_out, &h_out);
    rk_npu_mem_sync(ctx, &c_out, RK_NPU_SYNC_FROM_DEVICE);
    rk_npu_mem_sync(ctx, &h_out, RK_NPU_SYNC_FROM_DEVICE);
    const auto* co = static_cast<const uint16_t*>(c_out.vaddr);
    const auto* ho = static_cast<const uint16_t*>(h_out.vaddr);

    std::vector<float> gates(size_t(4 * H), 0);
    for (int g = 0; g < 4; ++g)
        for (int j = 0; j < H; ++j) {
            float sum = bias[g * H + j];
            for (int k = 0; k < I; ++k)
                sum += x[k] * Wf[size_t(k) * 4 * H + g * H + j];
            for (int k = 0; k < H; ++k)
                sum += h0[k] * Wf[size_t(I + k) * 4 * H + g * H + j];
            gates[g * H + j] = sum;
        }
    double ec = 0, rc2 = 0, eh = 0, rh = 0;
    for (int j = 0; j < H; ++j) {
        const float i = sigmoidf(gates[j]);
        const float o = sigmoidf(gates[H + j]);
        const float f = sigmoidf(gates[2 * H + j]);
        const float g = std::tanh(gates[3 * H + j]);
        const float c = f * c0[j] + i * g;
        const float h = o * std::tanh(c);
        const float gotc = half_to_float(co[j]);
        const float goth = half_to_float(ho[j]);
        ec += double(gotc - c) * (gotc - c);
        rc2 += double(c) * c;
        eh += double(goth - h) * (goth - h);
        rh += double(h) * h;
        if (j < 4)
            std::printf("j=%d c %.5f/%.5f  h %.5f/%.5f\n", j, c, gotc, h, goth);
    }
    std::printf("cell rc=%d  c rel=%.3e  h rel=%.3e\n", rc,
                std::sqrt(ec / std::max(rc2, 1e-30)),
                std::sqrt(eh / std::max(rh, 1e-30)));

    for (int i = 0; i < 5; ++i)
        rk_npu_rk3562_lstm_cell_f16_device(dom, plan, 1, A.data(), &c_in, &c_out, &h_out);
    struct timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int loops = 20;
    for (int i = 0; i < loops; ++i)
        rk_npu_rk3562_lstm_cell_f16_device(dom, plan, 1, A.data(), &c_in, &c_out, &h_out);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = ((t1.tv_sec - t0.tv_sec) * 1000.0 +
                       (t1.tv_nsec - t0.tv_nsec) / 1e6) / loops;
    std::printf("cell build+submit %.3f ms/call\n", ms);

    for (auto* m : {&c_in, &c_out, &h_out}) rk_npu_mem_free(ctx, m);
    rk_npu_rk3562_gemm_plan_free(plan);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
