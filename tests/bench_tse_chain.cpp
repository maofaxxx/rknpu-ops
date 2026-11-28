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

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    const int count = argc > 2 ? std::atoi(argv[2]) : 128;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    /* TSE temporal/out_proj: 128 independent GEMMs with one shared weight. */
    const int M = 21, N = 256, K = 256;
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    std::vector<uint16_t> B(size_t(K) * N);
    for (auto& v : B) v = float_to_half(d(rng));
    std::vector<std::vector<uint16_t>> A(count, std::vector<uint16_t>(size_t(M) * K));
    std::vector<std::vector<float>> C(count, std::vector<float>(size_t(M) * N));
    for (int i = 0; i < count; ++i)
        for (auto& v : A[i]) v = float_to_half(d(rng));

    std::vector<rk_npu_rk3562_f16_chain_item> items(count);
    for (int i = 0; i < count; ++i)
        items[i] = {M, N, K, A[i].data(), B.data(), C[i].data()};

    auto* ws = rk_npu_rk3562_f16_chain_ws_create(dom, items.data(), count);
    if (!ws) { std::printf("workspace create failed count=%d\n", count); return 3; }
    int rc = rk_npu_rk3562_f16_chain_ws_run(ws, items.data(), count);

    double e2 = 0, r2 = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum += half_to_float(A[0][size_t(m) * K + k]) * half_to_float(B[size_t(k) * N + n]);
            const float diff = sum - C[0][size_t(m) * N + n];
            e2 += double(diff) * diff;
            r2 += double(sum) * sum;
        }
    const double rel = std::sqrt(e2 / std::max(r2, 1e-30));

    /* Batched baseline: the existing API packs per-batch B and submits in
     * ChainSlots-sized groups. */
    std::vector<uint16_t> Ab(size_t(count) * M * K), Bb(size_t(count) * K * N);
    std::vector<float> Cb(size_t(count) * M * N);
    for (int i = 0; i < count; ++i) {
        std::memcpy(Ab.data() + size_t(i) * M * K, A[i].data(), size_t(M) * K * 2);
        std::memcpy(Bb.data() + size_t(i) * K * N, B.data(), size_t(K) * N * 2);
    }
    for (int i = 0; i < 3; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, items.data(), count);
    double t0 = now_ms();
    for (int i = 0; i < 20; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, items.data(), count);
    const double chain_ms = (now_ms() - t0) / 20;

    for (int i = 0; i < 3; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items.data(), count);
    t0 = now_ms();
    for (int i = 0; i < 20; ++i) rk_npu_rk3562_f16_chain_ws_run_resident_b(ws, items.data(), count);
    const double res_ms = (now_ms() - t0) / 20;

    for (int i = 0; i < 2; ++i)
        rk_npu_rk3562_f16f16f32(dom, M, N, K, count, Ab.data(), Bb.data(), Cb.data());
    t0 = now_ms();
    for (int i = 0; i < 5; ++i)
        rk_npu_rk3562_f16f16f32(dom, M, N, K, count, Ab.data(), Bb.data(), Cb.data());
    const double batch_ms = (now_ms() - t0) / 5;

    std::printf("TSE out_proj %d x %dx%dx%d: chain %.3f  chain_B %.3f  batched %.3f ms  "
                "rc=%d rel=%.3e\n",
                count, M, N, K, chain_ms, res_ms, batch_ms, rc, rel);

    rk_npu_rk3562_f16_chain_ws_free(ws);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
