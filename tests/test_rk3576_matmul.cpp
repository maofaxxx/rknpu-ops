#include "rk_npu_rk3576.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static bool verify(rk_npu_iommu_domain* domain, int m, int n, int k, int seed, int batches = 1) {
    std::vector<uint16_t> a(size_t(batches)*m*k), b(size_t(batches)*k*n);
    std::vector<float> c(size_t(batches)*m*n, -1234.f);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = float_to_half(float(int((i + seed*7) % 13) - 6)/8);
    for (size_t i = 0; i < b.size(); ++i)
        b[i] = float_to_half(float(int((i*3 + seed) % 23) - 11)/16);
    const int rc = batches == 1
        ? rk_npu_rk3576_f16f16f32(domain,m,n,k,a.data(),b.data(),c.data())
        : rk_npu_rk3576_f16f16f32_batched(domain,m,n,k,batches,a.data(),b.data(),c.data());
    if (rc) {
        std::printf("M=%d N=%d K=%d rc=%d\n",m,n,k,rc);
        return false;
    }
    float max_error = 0;
    for (int batch = 0; batch < batches; ++batch)
    for (int row = 0; row < m; ++row) for (int col = 0; col < n; ++col) {
        float expect = 0;
        for (int inner = 0; inner < k; ++inner)
            expect += half_to_float(a[(batch*m+row)*k+inner])*half_to_float(b[(batch*k+inner)*n+col]);
        const float got = c[(batch*m+row)*n+col];
        if (!std::isfinite(got)) return false;
        max_error = std::max(max_error,std::abs(got-expect));
    }
    std::printf("M=%d N=%d K=%d seed=%d batches=%d max_abs=%g\n",m,n,k,seed,batches,max_error);
    return max_error <= 1e-5f;
}

int main(int argc, char** argv) {
    auto* ctx = rk_npu_open(argc > 1 ? argv[1] : nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx,0) : nullptr;
    if (!domain) {
        if (ctx) rk_npu_close(ctx);
        return 2;
    }
    bool ok = verify(domain,4,16,32,1) && verify(domain,4,16,32,2) &&
              verify(domain,1,1,1,3) && verify(domain,5,19,37,4) &&
              verify(domain,13,33,79,5) && verify(domain,5,17,35,6,3) &&
              verify(domain,4,128,64,7) && verify(domain,4,256,32,8) &&
              verify(domain,13,128,64,9) && verify(domain,4,512,32,10);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return ok ? 0 : 1;
}
