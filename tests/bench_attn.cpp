#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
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
    const int heads = argc > 1 ? atoi(argv[1]) : 4;
    const int queries = argc > 2 ? atoi(argv[2]) : 128;
    const int keys = argc > 3 ? atoi(argv[3]) : 128;
    const int dim = argc > 4 ? atoi(argv[4]) : 64;
    const int runs = argc > 5 ? atoi(argv[5]) : 10;

    auto* ctx = rk_npu_open(nullptr);
    auto* d = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!d) { std::fprintf(stderr, "open failed\n"); return 2; }

    std::vector<uint16_t> q(size_t(heads) * queries * dim), k(size_t(heads) * keys * dim),
        v(size_t(heads) * keys * dim);
    std::vector<float> out(size_t(heads) * queries * dim);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < k.size(); ++i)
        k[i] = float_to_half(float(int(i * 13 % 2001) - 1000) / 1000.0f);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 1000.0f);

    std::vector<float> ref(size_t(heads) * queries * dim);
    const float scale = 1.0f / std::sqrt(float(dim));
    for (int h = 0; h < heads; ++h)
        for (int t = 0; t < queries; ++t) {
            std::vector<double> w(keys);
            double total = 0;
            for (int s = 0; s < keys; ++s) {
                double score = 0;
                for (int z = 0; z < dim; ++z)
                    score += double(half_to_float(q[(size_t(h) * queries + t) * dim + z])) *
                             half_to_float(k[(size_t(h) * keys + s) * dim + z]);
                w[s] = std::exp(score * scale);
                total += w[s];
            }
            for (int z = 0; z < dim; ++z) {
                double acc = 0;
                for (int s = 0; s < keys; ++s)
                    acc += (w[s] / total) * half_to_float(v[(size_t(h) * keys + s) * dim + z]);
                ref[(size_t(h) * queries + t) * dim + z] = float(acc);
            }
        }

    int rc = rk_npu_rk3562_attention_f16(d, heads, heads, queries, keys, dim,
                                        q.data(), k.data(), v.data(), scale, -1, nullptr, out.data());
    double t0 = now_ms();
    for (int i = 0; i < runs; ++i)
        rc |= rk_npu_rk3562_attention_f16(d, heads, heads, queries, keys, dim,
                                         q.data(), k.data(), v.data(), scale, -1, nullptr, out.data());
    double t1 = now_ms();
    double ms = (t1 - t0) / runs;

    double maxerr = 0;
    for (size_t i = 0; i < out.size(); ++i)
        maxerr = std::max(maxerr, std::fabs(double(out[i]) - ref[i]));
    double gflop = 4.0 * heads * queries * keys * dim / 1e9;
    std::printf("attn H=%d Q=%d S=%d D=%d rc=%d %8.3f ms %7.2f GFLOP/s maxerr=%.6g\n",
                heads, queries, keys, dim, rc, ms, gflop / (ms * 1e-3), maxerr);
    std::fflush(stdout);

    rk_npu_iommu_domain_free(d);
    rk_npu_close(ctx);
    return rc ? 1 : 0;
}
