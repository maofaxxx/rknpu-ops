#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <random>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct Shape { int M, N, K; const char* name; };

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    const Shape shapes[] = {
        {1, 160, 40, "lstm_rec  1x160x40"},
        {6, 160, 40, "lstm_in   6x160x40"},
        {1, 160, 80, "lstm_s1f  1x160x80"},
    };
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    const int loops = 500;

    for (const auto& sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.K;
        std::vector<uint16_t> A(size_t(M) * K), B(size_t(K) * N);
        for (auto& v : A) v = float_to_half(d(rng));
        for (auto& v : B) v = float_to_half(d(rng));
        std::vector<float> C(size_t(M) * N), Cref(size_t(M) * N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += half_to_float(A[size_t(m) * K + k]) * half_to_float(B[size_t(k) * N + n]);
                Cref[size_t(m) * N + n] = sum;
            }
        auto rel = [&](const float* got) {
            double e2 = 0, r2 = 0;
            for (size_t i = 0; i < Cref.size(); ++i) {
                const double dd = double(got[i]) - Cref[i];
                e2 += dd * dd;
                r2 += double(Cref[i]) * Cref[i];
            }
            return std::sqrt(e2 / std::max(r2, 1e-30));
        };

        rk_npu_rk3562_gemm_config cfg{};
        cfg.M = M; cfg.N = N; cfg.K = K; cfg.core_mask = 1;
        cfg.tile_m = std::max(16, std::min(256, (M + 15) / 16 * 16));
        cfg.tile_n = std::max(8, std::min(256, (N + 7) / 8 * 8));
        cfg.wide = -1;
        auto* plan = rk_npu_rk3562_gemm_plan_create_ex(dom, &cfg);
        if (!plan || rk_npu_rk3562_gemm_plan_pack_b(plan, B.data())) {
            std::printf("%s: plan failed\n", sh.name);
            return 3;
        }

        /* A: normal host-C plan. */
        int rc = rk_npu_rk3562_gemm_plan_run(plan, M, A.data(), C.data());
        const double r_plan = rel(C.data());
        for (int i = 0; i < 20; ++i) rk_npu_rk3562_gemm_plan_run(plan, M, A.data(), C.data());
        double t0 = now_ms();
        for (int i = 0; i < loops; ++i) rk_npu_rk3562_gemm_plan_run(plan, M, A.data(), C.data());
        const double ms_plan = (now_ms() - t0) / loops;

        /* B: device-C plan, no host copy.  Fixed-tile plans do not expose the
         * output buffer, so this measures the submit path only. */
        rc |= rk_npu_rk3562_gemm_plan_run_device(plan, M, A.data());
        for (int i = 0; i < 20; ++i) rk_npu_rk3562_gemm_plan_run_device(plan, M, A.data());
        t0 = now_ms();
        for (int i = 0; i < loops; ++i) rk_npu_rk3562_gemm_plan_run_device(plan, M, A.data());
        const double ms_dev = (now_ms() - t0) / loops;
        const double r_dev = 0.0;

        /* C/D: one-item chain workspace, resident B. */
        rk_npu_rk3562_f16_chain_item item{M, N, K, A.data(), B.data(), C.data()};
        auto* ws = rk_npu_rk3562_f16_chain_ws_create(dom, &item, 1);
        if (!ws) { std::printf("%s: ws failed\n", sh.name); return 4; }
        std::fill(C.begin(), C.end(), 0.f);
        int wsrc = rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, &item, 1);
        const double r_ws = rel(C.data());
        for (int i = 0; i < 20; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, &item, 1);
        t0 = now_ms();
        for (int i = 0; i < loops; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, &item, 1);
        const double ms_ws = (now_ms() - t0) / loops;

        const size_t tm = std::max<size_t>(16, (size_t(M) + 15) / 16 * 16);
        rk_npu_mem cdev{};
        rk_npu_mem_alloc(dom, tm * size_t(N) * sizeof(float), RK_NPU_MEM_DATA_DEFAULT, &cdev);
        rk_npu_rk3562_f16_chain_dev_item ditem{M, N, K, A.data(), B.data(), &cdev};
        int dsrc = rk_npu_rk3562_f16_chain_ws_run_dev_c(ws, &ditem, 1);
        rk_npu_mem_sync(ctx, &cdev, RK_NPU_SYNC_FROM_DEVICE);
        std::fill(C.begin(), C.end(), 0.f);
        for (int m = 0; m < M; ++m)
            std::memcpy(C.data() + size_t(m) * N,
                        static_cast<const float*>(cdev.vaddr) + size_t(m) * N,
                        size_t(N) * sizeof(float));
        const double r_dc = rel(C.data());
        for (int i = 0; i < 20; ++i) rk_npu_rk3562_f16_chain_ws_run_dev_c(ws, &ditem, 1);
        t0 = now_ms();
        for (int i = 0; i < loops; ++i) rk_npu_rk3562_f16_chain_ws_run_dev_c(ws, &ditem, 1);
        const double ms_dc = (now_ms() - t0) / loops;

        std::printf("%s: plan %.1f us (rel %.1e)  plan_dev %.1f  ws %.1f (%.1e)  ws_dev %.1f (%.1e)  rc=%d/%d/%d/%d\n",
                    sh.name, ms_plan * 1000, r_plan, ms_dev * 1000, ms_ws * 1000, r_ws,
                    ms_dc * 1000, r_dc, rc & 1, wsrc, dsrc, 0);
        rk_npu_mem_free(ctx, &cdev);
        rk_npu_rk3562_f16_chain_ws_free(ws);
        rk_npu_rk3562_gemm_plan_free(plan);
    }

    /* Bidirectional input projection: batched host-B vs a 2-item resident-B
     * chain (one submit, no per-step B staging). */
    {
        const int M = 6, N = 128, K = 40;
        std::vector<uint16_t> A0(size_t(M) * K), A1(size_t(M) * K);
        std::vector<uint16_t> B0(size_t(K) * N), B1(size_t(K) * N);
        std::vector<float> C0(size_t(M) * N), C1(size_t(M) * N), R0(size_t(M) * N), R1(size_t(M) * N);
        for (auto& v : A0) v = float_to_half(d(rng));
        for (auto& v : A1) v = float_to_half(d(rng));
        for (auto& v : B0) v = float_to_half(d(rng));
        for (auto& v : B1) v = float_to_half(d(rng));
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float sum0 = 0, sum1 = 0;
                for (int k = 0; k < K; ++k) {
                    sum0 += half_to_float(A0[size_t(m) * K + k]) * half_to_float(B0[size_t(k) * N + n]);
                    sum1 += half_to_float(A1[size_t(m) * K + k]) * half_to_float(B1[size_t(k) * N + n]);
                }
                R0[size_t(m) * N + n] = sum0;
                R1[size_t(m) * N + n] = sum1;
            }
        auto rel1 = [&](const std::vector<float>& got, const std::vector<float>& ref) {
            double e2 = 0, r2 = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double dd = double(got[i]) - ref[i];
                e2 += dd * dd;
                r2 += double(ref[i]) * ref[i];
            }
            return std::sqrt(e2 / std::max(r2, 1e-30));
        };

        rk_npu_rk3562_gemm_config cfg{};
        cfg.M = M; cfg.N = N; cfg.K = K; cfg.core_mask = 1; cfg.dynamic_b = 1;
        cfg.tile_m = 16; cfg.tile_n = N; cfg.wide = -1;
        auto* plan = rk_npu_rk3562_gemm_plan_create_ex(dom, &cfg);
        std::vector<uint16_t> Aall(size_t(2) * M * K), Ball(size_t(2) * K * N);
        std::memcpy(Aall.data(), A0.data(), A0.size() * 2);
        std::memcpy(Aall.data() + A0.size(), A1.data(), A1.size() * 2);
        std::memcpy(Ball.data(), B0.data(), B0.size() * 2);
        std::memcpy(Ball.data() + B0.size(), B1.data(), B1.size() * 2);
        rk_npu_rk3562_gemm_layout layout{};
        layout.batches = 2;
        layout.a_batch_stride = size_t(M) * K;
        layout.b_batch_stride = size_t(K) * N;
        layout.c_batch_stride = size_t(M) * N;
        int rc = rk_npu_rk3562_gemm_run_host_ex(plan, M, Aall.data(), Ball.data(),
                                                C0.data(), &layout, nullptr);
        const double r_batch = rel1(C0, R0);
        for (int i = 0; i < 20; ++i)
            rk_npu_rk3562_gemm_run_host_ex(plan, M, Aall.data(), Ball.data(),
                                           C0.data(), &layout, nullptr);
        double t0 = now_ms();
        for (int i = 0; i < 200; ++i)
            rk_npu_rk3562_gemm_run_host_ex(plan, M, Aall.data(), Ball.data(),
                                           C0.data(), &layout, nullptr);
        const double ms_batch = (now_ms() - t0) / 200;

        rk_npu_rk3562_f16_chain_item items[2] = {
            {M, N, K, A0.data(), B0.data(), C0.data()},
            {M, N, K, A1.data(), B1.data(), C1.data()},
        };
        auto* ws = rk_npu_rk3562_f16_chain_ws_create(dom, items, 2);
        if (!ws) { std::printf("bidi_in: ws failed\n"); return 4; }
        rc |= rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 2);
        const double r_ws0 = rel1(C0, R0), r_ws1 = rel1(C1, R1);
        for (int i = 0; i < 20; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 2);
        t0 = now_ms();
        for (int i = 0; i < 200; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items, 2);
        const double ms_ws = (now_ms() - t0) / 200;

        std::printf("bidi_in 6x128x40 x2: batch_host %.1f us (rel %.1e)  ws_resident %.1f (%.1e/%.1e)  rc=%d\n",
                    ms_batch * 1000, r_batch, ms_ws * 1000, r_ws0, r_ws1, rc);
        rk_npu_rk3562_f16_chain_ws_free(ws);
        rk_npu_rk3562_gemm_plan_free(plan);
    }

    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
