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

static double rel_rms(const std::vector<float>& got, const std::vector<float>& ref) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        e2 += double(got[i] - ref[i]) * (got[i] - ref[i]);
        r2 += double(ref[i]) * ref[i];
    }
    return std::sqrt(e2 / std::max(r2, 1e-30));
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : nullptr;
    rk_npu_ctx* ctx = rk_npu_open(dev);
    if (!ctx) { std::printf("open failed\n"); return 2; }
    rk_npu_iommu_domain* dom = rk_npu_iommu_domain_create(ctx, 0);
    if (!dom) { std::printf("domain failed\n"); return 2; }

    struct Item {
        int M, N, K;
        std::vector<uint16_t> A, B;
        std::vector<float> C;
    };
    Item items[3] = {
        {6, 128, 40, {}, {}, {}},
        {64, 160, 80, {}, {}, {}},
        {2, 40, 20, {}, {}, {}},
    };
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> d(-0.2f, 0.2f);
    rk_npu_rk3562_f16_chain_item desc[3]{};
    for (int i = 0; i < 3; ++i) {
        Item& it = items[i];
        it.A.resize(size_t(it.M) * it.K);
        it.B.resize(size_t(it.K) * it.N);
        it.C.resize(size_t(it.M) * it.N);
        for (auto& v : it.A) v = float_to_half(d(rng));
        for (auto& v : it.B) v = float_to_half(d(rng));
        desc[i] = {it.M, it.N, it.K, it.A.data(), it.B.data(), it.C.data()};
    }

    /* count=1 must be numerically equivalent to the ordinary path. */
    int rc1 = rk_npu_rk3562_f16_chain(dom, desc, 1);
    std::printf("count=1 rc=%d\n", rc1);
    if (rc1) {
        rk_npu_iommu_domain_free(dom); rk_npu_close(ctx); return 1;
    }

    int rc = rk_npu_rk3562_f16_chain(dom, desc, 3);
    rk_npu_rk3562_f16_chain_ws* ws = rk_npu_rk3562_f16_chain_ws_create(dom, desc, 3);
    if (!ws) { std::printf("workspace create failed\n"); return 1; }
    int wsrc = rk_npu_rk3562_f16_chain_ws_run(ws, desc, 3);
    for (int i = 0; i < 3; ++i) {
        const Item& it = items[i];
        std::vector<float> ref(size_t(it.M) * it.N);
        for (int m = 0; m < it.M; ++m)
            for (int n = 0; n < it.N; ++n) {
                float sum = 0;
                for (int k = 0; k < it.K; ++k)
                    sum += half_to_float(it.A[size_t(m) * it.K + k]) *
                           half_to_float(it.B[size_t(k) * it.N + n]);
                ref[size_t(m) * it.N + n] = sum;
            }
        std::printf("item %d %dx%dx%d rel_rms=%.3e\n", i, it.M, it.N, it.K,
                    rel_rms(it.C, ref));
    }

    const int loops = 100;
    for (int i = 0; i < 5; ++i) rk_npu_rk3562_f16_chain(dom, desc, 3);
    double t0 = now_ms();
    for (int i = 0; i < loops; ++i) rk_npu_rk3562_f16_chain(dom, desc, 3);
    const double chain_ms = (now_ms() - t0) / loops;

    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 3; ++j)
            rk_npu_rk3562_f16f16f32(dom, items[j].M, items[j].N, items[j].K, 1,
                                    items[j].A.data(), items[j].B.data(), items[j].C.data());
    t0 = now_ms();
    for (int i = 0; i < loops; ++i)
        for (int j = 0; j < 3; ++j)
            rk_npu_rk3562_f16f16f32(dom, items[j].M, items[j].N, items[j].K, 1,
                                    items[j].A.data(), items[j].B.data(), items[j].C.data());
    const double separate_ms = (now_ms() - t0) / loops;

    for (int i = 0; i < 5; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, desc, 3);
    t0 = now_ms();
    for (int i = 0; i < loops; ++i) rk_npu_rk3562_f16_chain_ws_run(ws, desc, 3);
    const double ws_ms = (now_ms() - t0) / loops;

    std::printf("chain %.3f ms (one-shot)  workspace %.3f ms  separate %.3f ms  ws_speedup %.2fx  rc=%d/%d\n",
                chain_ms, ws_ms, separate_ms, separate_ms / ws_ms, rc, wsrc);
    rk_npu_rk3562_f16_chain_ws_free(ws);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return 0;
}
