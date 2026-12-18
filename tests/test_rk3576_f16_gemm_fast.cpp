/* RK3576 fast FP16 matmul-form GEMM test.
 *
 * Exercises the packed-B, one-shot and prepared-plan entry points against a
 * CPU FP16 reference. Small-integer shapes are checked bit-exact; float shapes
 * allow normal FP32 accumulation rounding. */
#include "rk_npu_rk3576.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int run_shape(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom,
                     rk_npu_rk3576_f16_gemm_ws* ws, int M, int K, int N,
                     bool random_values, bool plan_path) {
    std::vector<uint16_t> A(size_t(M) * K), Bnk(size_t(N) * K);
    std::vector<float> C(size_t(M) * N, -99.f), C2(C.size(), -99.f);
    for (size_t i = 0; i < A.size(); ++i) {
        const float v = random_values ? std::sin(float(i) * 0.17f + 0.3f) * 0.75f
                                      : float(int((i * 7 + 3) % 13) - 6) / 8.f;
        A[i] = float_to_half(v);
    }
    for (size_t i = 0; i < Bnk.size(); ++i) {
        const float v = random_values ? std::cos(float(i) * 0.11f + 0.7f) * 0.5f
                                      : float(int((i * 5 + 1) % 11) - 5) / 16.f;
        Bnk[i] = float_to_half(v);
    }
    rk_npu_mem cube{};
    int rc = rk_npu_mem_alloc(dom, size_t(K) * N * 2, RK_NPU_MEM_DATA_DEFAULT, &cube);
    if (!rc) rc = rk_npu_rk3576_f16_pack_b(dom, K, N, Bnk.data(), &cube);
    if (!rc) {
        if (!plan_path) {
            rc = rk_npu_rk3576_f16_gemm_run(ws, M, K, N, A.data(), &cube, C.data());
        } else if (M * (K / 32) <= 4096) {
            auto* plan = rk_npu_rk3576_f16_gemm_plan_create(ws, M, K, N, &cube);
            if (!plan) {
                rc = -1;
            } else {
                uint16_t* in = rk_npu_rk3576_f16_gemm_ws_input(ws);
                std::memcpy(in, A.data(), A.size() * sizeof(uint16_t));
                rc = rk_npu_rk3576_f16_gemm_plan_submit(ws, plan);
                const float* out = rk_npu_rk3576_f16_gemm_ws_output(ws);
                if (!rc) std::memcpy(C.data(), out, C.size() * sizeof(float));
                if (!rc) rc = rk_npu_rk3576_f16_gemm_plan_run(ws, plan, A.data(), C2.data());
                rk_npu_rk3576_f16_gemm_plan_free(plan);
            }
        } else {
            rc = 0;
        }
    }
    if (cube.handle) rk_npu_mem_free(ctx, &cube);
    if (rc) {
        std::printf("fast gemm M=%d K=%d N=%d rc=%d FAIL\n", M, K, N, rc);
        return 1;
    }
    float maxd = 0.0f;
    int bad = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k)
                s += double(half_to_float(A[size_t(m) * K + k])) *
                     double(half_to_float(Bnk[size_t(n) * K + k]));
            const float ref = float(s);
            const float got = C[size_t(m) * N + n];
            const float d = std::fabs(got - ref);
            const float tol = random_values ? 2e-4f * std::max(1.0f, std::fabs(ref))
                                            : 1e-4f * std::max(1.0f, std::fabs(ref));
            if (!(d <= tol)) ++bad;
            maxd = std::max(maxd, d);
            if (plan_path && C2[size_t(m) * N + n] != got) ++bad;
        }
    std::printf("fast gemm M=%d K=%d N=%d %s %s: max_abs=%g bad=%d %s\n",
                M, K, N, random_values ? "float" : "int", plan_path ? "plan" : "api",
                maxd, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}


static int run_batch_test(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom, int n_tasks) {
    struct Task { int M, K, N; rk_npu_mem cube{}, in{}, out{}; std::vector<uint16_t> A, B; };
    const Task spec[5] = {{40, 160, 160}, {1536, 32, 16}, {57, 96, 48},
                          {132, 192, 192}, {448, 96, 96}};
    Task tasks[5];
    rk_npu_rk3576_f16_gemm_batch* batch = rk_npu_rk3576_f16_gemm_batch_create(dom, n_tasks);
    if (!batch) { std::printf("batch %d create FAIL\n", n_tasks); return 1; }
    int rc = 0;
    for (int t = 0; t < n_tasks; ++t) {
        Task& q = tasks[t];
        q.M = spec[t].M; q.K = spec[t].K; q.N = spec[t].N;
        q.A.resize(size_t(q.M) * q.K);
        q.B.resize(size_t(q.N) * q.K);
        for (size_t i = 0; i < q.A.size(); ++i)
            q.A[i] = float_to_half(std::sin(float(i) * 0.13f + t) * 0.7f);
        for (size_t i = 0; i < q.B.size(); ++i)
            q.B[i] = float_to_half(std::cos(float(i) * 0.09f + t) * 0.5f);
        rc |= rk_npu_mem_alloc(dom, q.A.size() * 2, RK_NPU_MEM_DATA_DEFAULT, &q.in);
        rc |= rk_npu_mem_alloc(dom, q.B.size() * 2, RK_NPU_MEM_DATA_DEFAULT, &q.cube);
        rc |= rk_npu_mem_alloc(dom, size_t(q.M) * q.N * 4 + 4096, RK_NPU_MEM_DATA_DEFAULT, &q.out);
        if (rc) break;
        std::memcpy(q.in.vaddr, q.A.data(), q.A.size() * 2);
        rc |= rk_npu_rk3576_f16_pack_b(dom, q.K, q.N, q.B.data(), &q.cube);
        rc |= rk_npu_mem_sync(ctx, &q.in, RK_NPU_SYNC_TO_DEVICE);
        rc |= rk_npu_rk3576_f16_gemm_batch_add(batch, q.M, q.K, q.N, &q.cube,
                                               uint32_t(q.in.dma_addr), uint32_t(q.out.dma_addr));
        if (rc) break;
    }
    if (!rc) rc = rk_npu_rk3576_f16_gemm_batch_submit(batch);
    int bad = 0;
    float maxd = 0.0f;
    int bad_task[5] = {0, 0, 0, 0, 0};
    float maxd_task[5] = {0, 0, 0, 0, 0};
    if (!rc) {
        for (int t = 0; t < n_tasks; ++t) {
            Task& q = tasks[t];
            rc |= rk_npu_mem_sync(ctx, &q.out, RK_NPU_SYNC_FROM_DEVICE);
            if (rc) break;
            const float* got = static_cast<const float*>(q.out.vaddr);
            for (int m = 0; m < q.M; ++m)
                for (int n = 0; n < q.N; ++n) {
                    double sum = 0.0;
                    for (int k = 0; k < q.K; ++k)
                        sum += double(half_to_float(q.A[size_t(m) * q.K + k])) *
                               double(half_to_float(q.B[size_t(n) * q.K + k]));
                    const float d = std::fabs(got[size_t(m) * q.N + n] - float(sum));
                    if (!(d <= 2e-4f * std::max(1.0f, std::fabs(float(sum))))) {
                        ++bad;
                        ++bad_task[t];
                    }
                    maxd = std::max(maxd, d);
                    maxd_task[t] = std::max(maxd_task[t], d);
                }
        }
    }
    for (int t = 0; t < n_tasks; ++t) {
        if (tasks[t].cube.handle) rk_npu_mem_free(ctx, &tasks[t].cube);
        if (tasks[t].in.handle) rk_npu_mem_free(ctx, &tasks[t].in);
        if (tasks[t].out.handle) rk_npu_mem_free(ctx, &tasks[t].out);
    }
    rk_npu_rk3576_f16_gemm_batch_free(batch);
    std::printf("batch %d tasks: rc=%d max_abs=%g bad=%d %s\n", n_tasks, rc, maxd, bad,
                (!rc && !bad) ? "PASS" : "FAIL");
    if (rc || bad)
        for (int t = 0; t < n_tasks; ++t)
            std::printf("  task %d: max_abs=%g bad=%d\n", t, maxd_task[t], bad_task[t]);
    return (rc || bad) ? 1 : 0;
}

int main(int argc, char** argv) {
    auto* ctx = rk_npu_open(argc > 1 ? argv[1] : "/dev/dri/renderD129");
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open fail\n"); return 2; }
    auto* ws = rk_npu_rk3576_f16_gemm_ws_create(dom, 1536, 320, 320);
    if (!ws) { std::printf("ws fail\n"); return 2; }
    int fail = 0;
    const struct { int M, K, N; } shapes[] = {
        {1, 32, 16}, {4, 64, 16}, {40, 160, 16}, {1536, 32, 16},
        {132, 192, 16}, {677, 64, 16}, {4, 64, 32}, {9, 32, 48},
        {57, 96, 48}, {132, 192, 32}, {448, 96, 48}, {1, 32, 64},
        {4, 64, 64}, {40, 160, 160}, {132, 192, 192}, {448, 96, 96},
        {1536, 32, 64}, {17, 32, 128}, {5, 128, 96},
    };
    for (const auto& sh : shapes) {
        fail |= run_shape(ctx, dom, ws, sh.M, sh.K, sh.N, false, false);
    }
    const struct { int M, K, N; } float_shapes[] = {
        {40, 160, 160}, {132, 192, 192}, {448, 96, 96}, {1536, 32, 16},
        {57, 96, 48},
    };
    for (const auto& sh : float_shapes)
        fail |= run_shape(ctx, dom, ws, sh.M, sh.K, sh.N, true, false);
    const struct { int M, K, N; } plan_shapes[] = {
        {40, 160, 160}, {1536, 32, 16}, {132, 192, 192},
    };
    for (const auto& sh : plan_shapes)
        fail |= run_shape(ctx, dom, ws, sh.M, sh.K, sh.N, true, true);

    /* Prepared-plan throughput on representative graph shapes. */
    const struct { int M, K, N; } bench_shapes[] = {
        {40, 160, 160}, {132, 192, 192}, {448, 96, 96},
        {1536, 32, 16}, {40, 320, 320}, {1, 96, 320},
    };
    for (const auto& sh : bench_shapes) {
        std::vector<uint16_t> A(size_t(sh.M) * sh.K, 0x3800);
        std::vector<uint16_t> Bnk(size_t(sh.N) * sh.K, 0x3800);
        std::vector<float> C(size_t(sh.M) * sh.N);
        rk_npu_mem cube{};
        int rc = rk_npu_mem_alloc(dom, size_t(sh.K) * sh.N * 2, RK_NPU_MEM_DATA_DEFAULT, &cube);
        if (!rc) rc = rk_npu_rk3576_f16_pack_b(dom, sh.K, sh.N, Bnk.data(), &cube);
        auto* plan = rc ? nullptr : rk_npu_rk3576_f16_gemm_plan_create(ws, sh.M, sh.K, sh.N, &cube);
        if (!plan) rc = -1;
        if (!rc) rc = rk_npu_rk3576_f16_gemm_plan_run(ws, plan, A.data(), C.data());
        const double t0 = now_ms();
        const int iters = 200;
        for (int i = 0; i < iters && !rc; ++i)
            rc = rk_npu_rk3576_f16_gemm_plan_run(ws, plan, A.data(), C.data());
        const double dt = (now_ms() - t0) / iters;
        std::printf("bench M=%d K=%d N=%d rc=%d %.4f ms/call (%.2f GFLOPS)\n",
                    sh.M, sh.K, sh.N, rc, dt,
                    rc ? 0.0 : 2.0 * sh.M * sh.K * sh.N / 1e6 / dt);
        if (plan) rk_npu_rk3576_f16_gemm_plan_free(plan);
        if (cube.handle) rk_npu_mem_free(ctx, &cube);
        if (rc) fail = 1;
    }
    for (int n_tasks : {1, 2, 3, 5}) fail |= run_batch_test(ctx, dom, n_tasks);
    std::printf("fast gemm: %s\n", fail ? "FAIL" : "ALL PASS");
    rk_npu_rk3576_f16_gemm_ws_free(ws);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return fail ? 1 : 0;
}
