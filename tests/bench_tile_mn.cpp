#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    const int M = argc > 1 ? atoi(argv[1]) : 256;
    const int N = argc > 2 ? atoi(argv[2]) : 32;
    const int K = argc > 3 ? atoi(argv[3]) : 256;
    const int runs = argc > 4 ? atoi(argv[4]) : 3;

    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) { std::fprintf(stderr, "open failed\n"); return 2; }

    std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N);
    std::vector<float> c(size_t(M) * N), ref;
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int(i * 37 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float_to_half(float(int(i * 53 % 2001) - 1000) / 1000.0f);

    const bool want_ref = (int64_t(M) * N * K <= 1000000000);
    if (want_ref) {
        ref.assign(size_t(M) * N, 0.f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0;
                for (int k = 0; k < K; ++k)
                    s += double(half_to_float(a[size_t(m) * K + k])) *
                         half_to_float(b[size_t(k) * N + n]);
                ref[size_t(m) * N + n] = float(s);
            }
    }

    int rc = rk_npu_rk3562_f16f16f32(d, M, N, K, 1, a.data(), b.data(), c.data());
    double t0 = now_ms();
    for (int i = 0; i < runs; ++i)
        rc |= rk_npu_rk3562_f16f16f32(d, M, N, K, 1, a.data(), b.data(), c.data());
    double t1 = now_ms();
    double ms = (t1 - t0) / runs;
    double gflop = 2.0 * double(M) * N * K / 1e9 / (ms * 1e-3);

    double maxerr = -1, refmax = -1;
    if (want_ref) {
        for (size_t i = 0; i < c.size(); ++i) {
            double e = std::fabs(double(c[i]) - ref[i]);
            if (e > maxerr) maxerr = e;
            if (std::fabs(ref[i]) > refmax) refmax = std::fabs(ref[i]);
        }
    }
    std::printf("M=%5d N=%4d K=%4d rc=%d %8.3f ms %7.2f GFLOP/s maxerr=%.6g refmax=%.6g\n",
                M, N, K, rc, ms, gflop, maxerr, refmax);
    std::fflush(stdout);

    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
