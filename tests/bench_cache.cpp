#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

int main() {
    const int heads = 2, dim = 32, capacity = 64, prefix = 8, append = 1, queries = 2;
    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) return 2;
    auto* a = rk_npu_rk3562_kv_cache_create(d, capacity, heads, dim);
    auto* b = rk_npu_rk3562_kv_cache_create(d, capacity, heads, dim);
    if (!a || !b) { std::printf("cache create failed\n"); return 3; }
    std::vector<uint16_t> k0(size_t(heads) * prefix * dim), v0(k0.size());
    std::vector<uint16_t> k1(size_t(heads) * append * dim), v1(k1.size());
    std::vector<uint16_t> q(size_t(heads) * queries * dim);
    for (size_t i = 0; i < k0.size(); ++i) {
        k0[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 1000.0f);
        v0[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 1000.0f);
    }
    for (size_t i = 0; i < k1.size(); ++i) {
        k1[i] = float_to_half(float(int(i * 31 % 2001) - 1000) / 1000.0f);
        v1[i] = float_to_half(float(int(i * 41 % 2001) - 1000) / 1000.0f);
    }
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = float_to_half(float(int(i * 43 % 2001) - 1000) / 1000.0f);

    int rc = rk_npu_rk3562_kv_cache_load(a, prefix, k0.data(), v0.data());
    rc |= rk_npu_rk3562_kv_cache_load(b, prefix, k0.data(), v0.data());
    rc |= rk_npu_rk3562_kv_cache_reserve(a, 32);
    rc |= rk_npu_rk3562_kv_cache_reserve(b, 32);
    const int cap = rk_npu_rk3562_kv_cache_capacity(a);
    std::vector<float> outa(size_t(heads) * queries * dim), outb(outa.size());
    rc |= rk_npu_rk3562_kv_cache_append_run(a, heads, queries, q.data(), append,
                                            k1.data(), v1.data(), 0, -1, nullptr, outa.data());
    rc |= rk_npu_rk3562_kv_cache_append(b, append, k1.data(), v1.data());
    rc |= rk_npu_rk3562_attention_cached_f16(b, heads, queries, q.data(), 0, -1, nullptr,
                                            outb.data());
    double e = 0;
    for (size_t i = 0; i < outa.size(); ++i) e = std::max(e, std::fabs(double(outa[i]) - outb[i]));
    std::printf("kv capacity=%d len_a=%d len_b=%d err=%.6g\n", cap,
                rk_npu_rk3562_kv_cache_length(a), rk_npu_rk3562_kv_cache_length(b), e);

    rk_npu_rk3562_kv_cache_free(a);
    rk_npu_rk3562_kv_cache_free(b);
    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return (rc || cap != capacity || e > 1e-5) ? 1 : 0;
}
