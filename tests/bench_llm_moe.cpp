#include "rk_npu_matmul_f16.h"
#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        e2 += d * d;
        r2 += double(ref[i]) * ref[i];
    }
    return std::sqrt(e2 / std::max(r2, 1e-30));
}

static std::vector<float> ref_gemm(const std::vector<uint16_t>& A,
                                   const std::vector<uint16_t>& B,
                                   int M, int N, int K) {
    std::vector<float> C(size_t(M) * N);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum += half_to_float(A[size_t(m) * K + k]) *
                       half_to_float(B[size_t(k) * N + n]);
            C[size_t(m) * N + n] = sum;
        }
    return C;
}

/* QKV: one A, three different weights.  Options: 3 separate submits, a 3-item
 * chain, or one wide GEMM with the weights concatenated on N. */
static void bench_qkv(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom) {
    const int M = 64, N = 256, K = 256;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint16_t> A(size_t(M) * K), B(3 * size_t(K) * N);
    for (auto& v : A) v = float_to_half(d(rng));
    for (auto& v : B) v = float_to_half(d(rng));

    std::vector<float> Csep(3 * size_t(M) * N), Cchain(3 * size_t(M) * N);
    rk_npu_rk3562_f16_chain_item items[3]{};
    for (int i = 0; i < 3; ++i)
        items[i] = {M, N, K, A.data(), B.data() + i * size_t(K) * N,
                    Cchain.data() + i * size_t(M) * N};
    auto* ws = rk_npu_rk3562_f16_chain_ws_create(dom, items, 3);
    if (!ws) { std::printf("QKV: workspace failed\n"); return; }

    /* Wide N = 3*256 with concatenated weights. */
    std::vector<uint16_t> Bw(size_t(K) * 3 * N);
    for (int j = 0; j < K; ++j)
        for (int i = 0; i < 3; ++i)
            std::memcpy(Bw.data() + (size_t(j) * 3 * N + size_t(i) * N),
                        B.data() + (size_t(i) * K + j) * N, size_t(N) * 2);
    rk_npu_matmul_f16_epilogue ep{};
    auto* plan = rk_npu_matmul_f16_device_plan_create(dom, M, 3 * N, K, &ep);
    int wide_rows = plan ? rk_npu_matmul_f16_device_plan_output_rows(plan) : 0;
    std::vector<uint16_t> Cwide(size_t(std::max(wide_rows, M)) * 3 * N);
    int wide_rc = plan ? rk_npu_matmul_f16_device_plan_pack_b(plan, Bw.data()) : -1;
    auto run_wide = [&]() {
        int rc = wide_rc;
        if (!rc) rc = rk_npu_matmul_f16_device_plan_run_host_a(plan, M, A.data(), nullptr);
        if (!rc) {
            const rk_npu_mem* c = rk_npu_matmul_f16_device_plan_output_mem(plan);
            rc = rk_npu_mem_sync(ctx, c, RK_NPU_SYNC_FROM_DEVICE);
        }
        if (!rc) std::memcpy(Cwide.data(), rk_npu_matmul_f16_device_plan_output_mem(plan)->vaddr,
                             Cwide.size() * sizeof(uint16_t));
        return rc;
    };

    const int rc_sep = rk_npu_rk3562_f16f16f32(dom, M, N, K, 3, A.data(), B.data(), Csep.data());
    const int rc_chain = rk_npu_rk3562_f16_chain_ws_run(ws, items, 3);
    const int rc_res = rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 3);
    const int rc_wide = run_wide();

    /* Separate outputs are [3][M][N]; wide is [M][3*N]. */
    double worst_chain = 0, worst_wide = 0;
    for (int i = 0; i < 3; ++i) {
        auto ref = ref_gemm(A, std::vector<uint16_t>(B.begin() + i * size_t(K) * N,
                                                     B.begin() + (i + 1) * size_t(K) * N),
                            M, N, K);
        std::vector<float> c(Cchain.begin() + i * size_t(M) * N,
                             Cchain.begin() + (i + 1) * size_t(M) * N);
        worst_chain = std::max(worst_chain, rel_rms(c, ref));
        std::vector<float> w(size_t(M) * N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n)
                w[size_t(m) * N + n] =
                    half_to_float(Cwide[size_t(m) * 3 * N + size_t(i) * N + n]);
        worst_wide = std::max(worst_wide, rel_rms(w, ref));
    }

    for (int i = 0; i < 3; ++i) {
        rk_npu_rk3562_f16f16f32(dom, M, N, K, 3, A.data(), B.data(), Csep.data());
        rk_npu_rk3562_f16_chain_ws_run(ws, items, 3);
        rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 3);
        run_wide();
    }
    double t0 = now_ms();
    for (int i = 0; i < 50; ++i) rk_npu_rk3562_f16f16f32(dom, M, N, K, 3, A.data(), B.data(), Csep.data());
    const double sep_ms = (now_ms() - t0) / 50;
    t0 = now_ms();
    for (int i = 0; i < 50; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, items, 3);
    const double chain_ms = (now_ms() - t0) / 50;
    t0 = now_ms();
    for (int i = 0; i < 50; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 3);
    const double res_ms = (now_ms() - t0) / 50;
    t0 = now_ms();
    for (int i = 0; i < 50; ++i) run_wide();
    const double wide_ms = (now_ms() - t0) / 50;

    std::printf("QKV  3x %dx%dx%d: separate %.3f  chain %.3f  chain_B %.3f  wide %.3f ms  "
                "rc=%d/%d/%d/%d  rel chain=%.2e wide=%.2e\n",
                M, N, K, sep_ms, chain_ms, res_ms, wide_ms, rc_sep, rc_chain, rc_res, rc_wide,
                worst_chain, worst_wide);

    rk_npu_rk3562_f16_chain_ws_free(ws);
    if (plan) rk_npu_matmul_f16_device_plan_free(plan);
}

/* MoE: experts have different token counts and different output widths, so
 * their GEMMs cannot be merged into one wide GEMM without padding waste. */
static void bench_moe(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom) {
    struct Shape { int M, N; };
    const Shape shapes[4] = {{32, 128}, {64, 256}, {16, 64}, {48, 192}};
    const int K = 256;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    uint16_t* A[4];
    uint16_t* B[4];
    float* C[4];
    float* Cs[4];
    for (int i = 0; i < 4; ++i) {
        A[i] = new uint16_t[size_t(shapes[i].M) * K];
        B[i] = new uint16_t[size_t(K) * shapes[i].N];
        C[i] = new float[size_t(shapes[i].M) * shapes[i].N];
        Cs[i] = new float[size_t(shapes[i].M) * shapes[i].N];
        for (size_t j = 0; j < size_t(shapes[i].M) * K; ++j) A[i][j] = float_to_half(d(rng));
        for (size_t j = 0; j < size_t(K) * shapes[i].N; ++j) B[i][j] = float_to_half(d(rng));
    }
    rk_npu_rk3562_f16_chain_item items[4]{};
    for (int i = 0; i < 4; ++i)
        items[i] = {shapes[i].M, shapes[i].N, K, A[i], B[i], C[i]};
    auto* ws = rk_npu_rk3562_f16_chain_ws_create(dom, items, 4);
    if (!ws) { std::printf("MoE: workspace failed\n"); return; }

    int rc_chain = rk_npu_rk3562_f16_chain_ws_run(ws, items, 4);
    int rc_res = rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 4);
    int rc_sep = 0;
    for (int i = 0; i < 4; ++i) {
        rc_sep |= rk_npu_rk3562_f16f16f32(dom, shapes[i].M, shapes[i].N, K, 1,
                                          A[i], B[i], Cs[i]);
    }
    double worst = 0;
    for (int i = 0; i < 4; ++i) {
        auto ref = ref_gemm(std::vector<uint16_t>(A[i], A[i] + size_t(shapes[i].M) * K),
                            std::vector<uint16_t>(B[i], B[i] + size_t(K) * shapes[i].N),
                            shapes[i].M, shapes[i].N, K);
        worst = std::max(worst, rel_rms(std::vector<float>(C[i], C[i] + ref.size()), ref));
    }

    for (int i = 0; i < 3; ++i) {
        rk_npu_rk3562_f16_chain_ws_run(ws, items, 4);
        rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 4);
        for (int e = 0; e < 4; ++e)
            rk_npu_rk3562_f16f16f32(dom, shapes[e].M, shapes[e].N, K, 1,
                                    A[e], B[e], Cs[e]);
    }
    double t0 = now_ms();
    for (int i = 0; i < 50; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, items, 4);
    const double chain_ms = (now_ms() - t0) / 50;
    t0 = now_ms();
    for (int i = 0; i < 50; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 4);
    const double res_ms = (now_ms() - t0) / 50;
    t0 = now_ms();
    for (int i = 0; i < 50; ++i)
        for (int e = 0; e < 4; ++e)
            rk_npu_rk3562_f16f16f32(dom, shapes[e].M, shapes[e].N, K, 1,
                                    A[e], B[e], Cs[e]);
    const double sep_ms = (now_ms() - t0) / 50;

    std::printf("MoE  4 expert GEMMs : separate %.3f  chain %.3f  chain_B %.3f ms  "
                "speedup %.2fx  rc=%d/%d/%d  rel=%.2e\n",
                sep_ms, chain_ms, res_ms, sep_ms / res_ms, rc_sep, rc_chain, rc_res, worst);

    rk_npu_rk3562_f16_chain_ws_free(ws);
    for (int i = 0; i < 4; ++i) {
        delete[] A[i];
        delete[] B[i];
        delete[] C[i];
        delete[] Cs[i];
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    bench_qkv(ctx, dom);
    bench_moe(ctx, dom);

    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
