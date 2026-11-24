#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double maxerr(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(double(a[i]) - b[i]));
    return e;
}

int main() {
    const int M = 128, N = 64, K = 64, batches = 2;
    const int tile_m = 128, tile_n = 64;
    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) return 2;
    rk_npu_rk3562_gemm_config cfg{M, N, K, 0, 0, 1, 1, tile_m, tile_n};
    rk_npu_rk3562_packed_b_config pcfg{N, K, tile_m, tile_n, 0, 0};
    auto* plan = rk_npu_rk3562_gemm_plan_create_ex(d, &cfg);
    auto* pb = rk_npu_rk3562_packed_b_create_config(d, &pcfg);
    if (!plan || !pb) { std::printf("create failed\n"); return 3; }

    std::vector<uint16_t> bcompact(size_t(K) * N);
    for (size_t i = 0; i < bcompact.size(); ++i)
        bcompact[i] = float_to_half(float(int(i * 53 % 2001) - 1000) / 1000.0f);
    int rc = rk_npu_rk3562_packed_b_upload(pb, bcompact.data());

    // Case 1: no transpose, padded lda/ldb/ldc, B broadcast across batches.
    {
        const int lda = K + 8, ldb = N + 4, ldc = N + 3;
        const size_t ab = size_t(M) * lda, bb = size_t(K) * ldb, cb = size_t(M) * ldc;
        std::vector<uint16_t> a(batches * ab), b(bb);
        std::vector<float> c(batches * cb, -12345.f), ref(batches * cb, -12345.f);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = float_to_half(float(int(i * 71 % 2001) - 1000) / 1000.0f);
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double s = 0;
                    for (int k = 0; k < K; ++k)
                        s += half_to_float(a[bat * ab + size_t(m) * lda + k]) *
                             half_to_float(b[size_t(k) * ldb + n]);
                    ref[bat * cb + size_t(m) * ldc + n] = float(s);
                }
        rk_npu_rk3562_gemm_layout L{batches, 0, 0, lda, ldb, ldc, ab, bb, cb, 1};
        rc |= rk_npu_rk3562_gemm_run_host_ex(plan, M, a.data(), b.data(), c.data(), &L, nullptr);
        double e = 0;
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    size_t i = bat * cb + size_t(m) * ldc + n;
                    e = std::max(e, std::fabs(double(c[i]) - ref[i]));
                }
        std::printf("host stride+broadcast err=%.6g\n", e);
    }

    // Case 2: transpose A and B, padded strides, no broadcast.
    {
        const int lda = M + 5, ldb = K + 7, ldc = N + 2;
        const size_t ab = size_t(K) * lda, bb = size_t(N) * ldb, cb = size_t(M) * ldc;
        std::vector<uint16_t> a(batches * ab), b(batches * bb);
        std::vector<float> c(batches * cb, -12345.f), ref(batches * cb, -12345.f);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = float_to_half(float(int(i * 71 % 2001) - 1000) / 1000.0f);
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double s = 0;
                    for (int k = 0; k < K; ++k)
                        s += half_to_float(a[bat * ab + size_t(k) * lda + m]) *
                             half_to_float(b[bat * bb + size_t(n) * ldb + k]);
                    ref[bat * cb + size_t(m) * ldc + n] = float(s);
                }
        rk_npu_rk3562_gemm_layout L{batches, 1, 1, lda, ldb, ldc, ab, bb, cb, 0};
        rc |= rk_npu_rk3562_gemm_run_host_ex(plan, M, a.data(), b.data(), c.data(), &L, nullptr);
        double e = 0;
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    size_t i = bat * cb + size_t(m) * ldc + n;
                    e = std::max(e, std::fabs(double(c[i]) - ref[i]));
                }
        std::printf("host transpose A/B err=%.6g\n", e);
    }

    // Case 3: packed B, transpose A, padded C, two batches.
    {
        const int lda = M + 5, ldc = N + 2;
        const size_t ab = size_t(K) * lda, cb = size_t(M) * ldc;
        std::vector<uint16_t> a(batches * ab);
        std::vector<float> c(batches * cb, -12345.f), ref(batches * cb, -12345.f);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double s = 0;
                    for (int k = 0; k < K; ++k)
                        s += half_to_float(a[bat * ab + size_t(k) * lda + m]) *
                             half_to_float(bcompact[size_t(k) * N + n]);
                    ref[bat * cb + size_t(m) * ldc + n] = float(s);
                }
        rk_npu_rk3562_gemm_layout L{batches, 1, 0, lda, 0, ldc, ab, 0, cb, 0};
        rc |= rk_npu_rk3562_gemm_run_packed_ex(plan, M, a.data(), pb, c.data(), &L, nullptr);
        double e = 0;
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    size_t i = bat * cb + size_t(m) * ldc + n;
                    e = std::max(e, std::fabs(double(c[i]) - ref[i]));
                }
        std::printf("packed transpose A err=%.6g\n", e);

        std::vector<float> c2(batches * cb, -12345.f);
        rc |= rk_npu_rk3562_gemm_run_device_b_ex(plan, M, a.data(),
                                                 rk_npu_rk3562_packed_b_mem(pb),
                                                 c2.data(), &L, nullptr);
        double e2 = 0;
        for (int bat = 0; bat < batches; ++bat)
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    size_t i = bat * cb + size_t(m) * ldc + n;
                    e2 = std::max(e2, std::fabs(double(c2[i]) - ref[i]));
                }
        std::printf("device transpose A err=%.6g\n", e2);
    }

    rk_npu_rk3562_packed_b_free(pb);
    rk_npu_rk3562_gemm_plan_free(plan);
    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
