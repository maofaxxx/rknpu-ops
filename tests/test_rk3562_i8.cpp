#include "rk_npu_rk3562.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

bool test_shape(rk_npu_iommu_domain* domain, int M, int K, int N) {
    std::vector<int8_t> a(size_t(M) * K), b(size_t(K) * N);
    std::vector<int32_t> c(size_t(M) * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = int8_t(int(i * 17 % 256) - 128);
    for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i * 43 % 255) - 127);
    const int result = rk_npu_rk3562_i8i8i32(domain, M, N, K, a.data(), b.data(), c.data());
    if (result != RK_NPU_OK) {
        std::fprintf(stderr, "M=%d K=%d N=%d: %s\n", M, K, N, rk_npu_strerror(result));
        return false;
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t expected = 0;
            for (int k = 0; k < K; ++k)
                expected += int32_t(a[size_t(m) * K + k]) * b[size_t(k) * N + n];
            const int32_t actual = c[size_t(m) * N + n];
            if (actual != expected) {
                std::fprintf(stderr, "M=%d K=%d N=%d C[%d,%d]=%d expected=%d\n",
                             M, K, N, m, n, actual, expected);
                return false;
            }
        }
    }
    std::printf("M=%d K=%d N=%d PASS\n", M, K, N);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    auto* ctx = rk_npu_open(argc > 1 ? argv[1] : nullptr);
    if (!ctx) {
        std::perror("rk_npu_open");
        return 1;
    }
    auto* domain = rk_npu_iommu_domain_create(ctx, 0);
    if (!domain) {
        rk_npu_close(ctx);
        return 1;
    }

    constexpr int shapes[][3] = {{1, 1, 1}, {16, 32, 32}, {7, 17, 9},
                                 {17, 33, 40}, {64, 64, 64}, {128, 96, 48},
                                 {31, 2049, 273}, {17, 8193, 129}};
    bool ok = true;
    for (const auto& shape : shapes)
        ok = test_shape(domain, shape[0], shape[1], shape[2]) && ok;

    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return ok ? 0 : 1;
}