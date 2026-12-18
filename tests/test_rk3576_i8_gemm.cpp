#include "rk_npu_common.h"
#include "rk_npu_rk3576_i8.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static int run_shape(rk_npu_ctx* ctx, rk_npu_iommu_domain* dom, int M, int K, int N, bool packed) {
    std::vector<int8_t> A(size_t(M) * K), Bnk(size_t(N) * K), Bkn(size_t(K) * N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = int8_t(int((i * 29 + 7) % 17) - 8);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const int8_t v = int8_t(int((n * 13 + k * 7 + 3) % 19) - 9);
            Bnk[size_t(n) * K + k] = v;
            Bkn[size_t(k) * N + n] = v;
        }
    std::vector<int32_t> C(size_t(M) * N, 0), C2(C.size(), 0);
    rk_npu_mem cube{};
    int rc = 0;
    if (packed) {
        rc = rk_npu_mem_alloc(dom, size_t(K) * N, RK_NPU_MEM_DATA_DEFAULT, &cube);
        if (!rc) rc = rk_npu_rk3576_i8_pack_b(dom, K, N, Bnk.data(), &cube);
        if (!rc) rc = rk_npu_rk3576_i8_gemm_i32_cube(dom, M, K, N, A.data(), &cube, C.data());
        if (!rc) rc = rk_npu_rk3576_i8_gemm_i32_kn(dom, M, K, N, A.data(), Bkn.data(), C2.data());
        if (cube.handle) rk_npu_mem_free(ctx, &cube);
    } else {
        rc = rk_npu_rk3576_i8_gemm_i32(dom, M, K, N, A.data(), Bnk.data(), C.data());
        if (!rc) rc = rk_npu_rk3576_i8_gemm_i32(dom, M, K, N, A.data(), Bnk.data(), C2.data());
    }
    if (rc) { std::printf("gemm %dx%dx%d rc=%d FAIL\n", M, K, N, rc); return 1; }
    long long bad = 0, maxd = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            long long sum = 0;
            for (int k = 0; k < K; ++k)
                sum += (long long)A[size_t(m) * K + k] * Bnk[size_t(n) * K + k];
            const long long d = std::llabs(sum - C[size_t(m) * N + n]);
            if (d) ++bad;
            maxd = std::max(maxd, d);
            if (C2[size_t(m) * N + n] != C[size_t(m) * N + n]) ++bad;
        }
    const bool pass = bad == 0;
    std::printf("rk3576 i8 gemm %dx%dx%d %s: max_diff=%lld %s\n", M, K, N,
                packed ? "packed" : "transient", maxd, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }
    int fail = 0;
    fail |= run_shape(ctx, dom, 1, 32, 32, false);
    fail |= run_shape(ctx, dom, 1, 64, 64, true);
    fail |= run_shape(ctx, dom, 2, 64, 64, false);
    fail |= run_shape(ctx, dom, 5, 128, 64, true);
    fail |= run_shape(ctx, dom, 4, 64, 128, false);
    fail |= run_shape(ctx, dom, 3, 32, 96, true);
    std::printf("rk3576 i8 gemm: %s\n", fail ? "FAIL" : "ALL PASS");
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return fail ? 1 : 0;
}
