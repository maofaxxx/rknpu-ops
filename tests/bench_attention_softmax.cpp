#include "rk_npu_rk3562.h"
#include "/home/lmf/eow_android/rknpu2_head/src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    const int heads = argc > 1 ? std::atoi(argv[1]) : 4;
    const int groups = argc > 2 ? std::atoi(argv[2]) : 2;
    const int queries = argc > 3 ? std::atoi(argv[3]) : 4;
    const int keys = argc > 4 ? std::atoi(argv[4]) : 4096;
    const int dim = argc > 5 ? std::atoi(argv[5]) : 64;
    const int reps = argc > 6 ? std::atoi(argv[6]) : 20;
    auto* ctx = rk_npu_open(nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) return 2;
    std::vector<uint16_t> q(size_t(heads) * queries * dim), k(size_t(groups) * keys * dim), v(k.size());
    std::vector<float> out(size_t(heads) * queries * dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 900.0f);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 900.0f);
        v[i] = float_to_half(float(int(i * 41 % 2001) - 1000) / 900.0f);
    }
    int rc = rk_npu_rk3562_attention_f16(domain, heads, groups, queries, keys, dim,
                                         q.data(), k.data(), v.data(), 0, -1, nullptr, out.data());
    double t0 = now_ms();
    for (int i = 0; i < reps; ++i)
        rc |= rk_npu_rk3562_attention_f16(domain, heads, groups, queries, keys, dim,
                                          q.data(), k.data(), v.data(), 0, -1, nullptr, out.data());
    const double ms = (now_ms() - t0) / reps;

    const float scale = 1.0f / std::sqrt(float(dim));
    double err = 0, norm = 0;
    for (int h = 0; h < heads; ++h) {
        const int group = h / (heads / groups);
        for (int t = 0; t < queries; ++t) {
            std::vector<double> p(keys);
            double mx = -INFINITY;
            for (int s = 0; s < keys; ++s) {
                double dot = 0;
                for (int d = 0; d < dim; ++d)
                    dot += half_to_float(q[(size_t(h) * queries + t) * dim + d]) *
                           half_to_float(k[(size_t(group) * keys + s) * dim + d]);
                p[s] = dot * scale;
                mx = std::max(mx, p[s]);
            }
            double total = 0;
            for (int s = 0; s < keys; ++s) total += p[s] = std::exp(p[s] - mx);
            for (int d = 0; d < dim; ++d) {
                double expected = 0;
                for (int s = 0; s < keys; ++s)
                    expected += (p[s] / total) * half_to_float(v[(size_t(group) * keys + s) * dim + d]);
                const double got = out[(size_t(h) * queries + t) * dim + d];
                err += (got - expected) * (got - expected);
                norm += expected * expected;
            }
        }
    }
    std::printf("attention heads=%d groups=%d Q=%d K=%d D=%d rc=%d %.3f ms rms=%.6g\n",
                heads, groups, queries, keys, dim, rc, ms, std::sqrt(err / std::max(norm, 1e-30)));
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return (rc || std::sqrt(err / std::max(norm, 1e-30)) > 2e-3) ? 1 : 0;
}
