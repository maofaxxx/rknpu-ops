#include "rk_npu_common.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static void reference(const std::vector<uint16_t>& Q, const std::vector<uint16_t>& K,
                      const std::vector<uint16_t>& V, int H, int KV, int queries,
                      int keys, int dim, float scale, int causal,
                      const std::vector<uint8_t>* mask, std::vector<float>& out) {
    out.assign(size_t(H) * queries * dim, 0.0f);
    const float s = scale > 0 ? scale : 1.0f / std::sqrt(float(dim));
    const int groups = H / KV;
    std::vector<float> row(keys);
    for (int qh = 0; qh < H; ++qh) {
        const int kh = qh / groups;
        for (int i = 0; i < queries; ++i) {
            bool any = false;
            float m = -INFINITY;
            for (int j = 0; j < keys; ++j) {
                const bool ok = (!mask || (*mask)[size_t(i) * keys + j]) &&
                                (causal < 0 || j <= causal + i);
                if (!ok) { row[j] = 0; continue; }
                float dot = 0;
                for (int d = 0; d < dim; ++d)
                    dot += half_to_float(Q[(size_t(qh) * queries + i) * dim + d]) *
                           half_to_float(K[(size_t(kh) * keys + j) * dim + d]);
                row[j] = dot * s;
                m = std::max(m, row[j]);
                any = true;
            }
            if (!any) continue;
            float sum = 0;
            for (int j = 0; j < keys; ++j) {
                row[j] = (!mask || (*mask)[size_t(i) * keys + j]) &&
                                 (causal < 0 || j <= causal + i)
                             ? std::exp(row[j] - m) : 0.0f;
                sum += row[j];
            }
            for (int d = 0; d < dim; ++d) {
                double x = 0;
                for (int j = 0; j < keys; ++j)
                    x += double(row[j] / sum) *
                         half_to_float(V[(size_t(kh) * keys + j) * dim + d]);
                out[(size_t(qh) * queries + i) * dim + d] = float(x);
            }
        }
    }
}

static double max_error(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i)
        e = std::max(e, std::fabs(double(a[i]) - b[i]));
    return e;
}

int main(int argc, char** argv) {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    auto* dom = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!dom) { std::printf("open/domain failed\n"); return 2; }

    const int H = 4, KV = 2, QN = 5, KN = 7, D = 16;
    std::vector<uint16_t> q(size_t(H) * QN * D), k(size_t(KV) * KN * D), v(k.size());
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = float_to_half(std::sin(float(i) * 0.11f) * 0.6f);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float_to_half(std::cos(float(i) * 0.13f) * 0.6f);
        v[i] = float_to_half(std::sin(float(i) * 0.17f) * 0.6f);
    }
    std::vector<uint8_t> mask(size_t(QN) * KN, 1);
    mask[size_t(2) * KN + 3] = 0;
    mask[size_t(3) * KN + 0] = 0;
    for (int j = 0; j < KN; ++j) mask[size_t(4) * KN + j] = 0;  /* fully masked row */

    std::vector<float> ref, got(size_t(H) * QN * D);
    int rc = 0;
    double worst = 0;

    for (int causal : {-1, 2, 0}) {
        for (int use_mask = 0; use_mask < 2; ++use_mask) {
            reference(q, k, v, H, KV, QN, KN, D, 0, causal,
                      use_mask ? &mask : nullptr, ref);
            std::fill(got.begin(), got.end(), 0.0f);
            rc |= rk_npu_rk3562_attention_f16(dom, H, KV, QN, KN, D, q.data(), k.data(),
                                              v.data(), 0, causal,
                                              use_mask ? mask.data() : nullptr, got.data());
            worst = std::max(worst, max_error(got, ref));
        }
    }

    /* FP16 output path. */
    reference(q, k, v, H, KV, QN, KN, D, 0, 2, &mask, ref);
    std::vector<uint16_t> ghalf(size_t(H) * QN * D);
    rc |= rk_npu_rk3562_attention_f16_half(dom, H, KV, QN, KN, D, q.data(), k.data(),
                                           v.data(), 0, 2, mask.data(), ghalf.data());
    double half_err = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        half_err = std::max(half_err, std::fabs(double(half_to_float(ghalf[i])) - ref[i]));

    /* Strided/broadcast mask layout through _ex: padded rows, one shared plane. */
    const size_t qstride = KN + 3;
    std::vector<uint8_t> padded(size_t(QN) * qstride, 0);
    for (int i = 0; i < QN; ++i)
        for (int j = 0; j < KN; ++j)
            padded[size_t(i) * qstride + j] = mask[size_t(i) * KN + j];
    rk_npu_rk3562_attention_mask layout{};
    layout.query_stride = qstride;
    layout.key_stride = 1;
    layout.head_stride = 0;
    layout.head_broadcast = 1;
    std::vector<float> gex(got.size());
    rc |= rk_npu_rk3562_attention_f16_ex(dom, H, KV, QN, KN, D, q.data(), k.data(),
                                         v.data(), 0, 2, padded.data(), &layout,
                                         gex.data());
    worst = std::max(worst, max_error(gex, ref));

    /* KV cache: load 4, append 3, compare cached attention to the full K/V. */
    auto* cache = rk_npu_rk3562_kv_cache_create(dom, 16, KV, D);
    if (!cache) { std::printf("cache create failed\n"); return 3; }
    /* Input blocks are compact [KV][tokens][D]; build the 4-token prefix per head. */
    std::vector<uint16_t> prefix_k(size_t(KV) * 4 * D), prefix_v(prefix_k.size());
    for (int kh = 0; kh < KV; ++kh)
        for (int t = 0; t < 4; ++t) {
            const size_t src = (size_t(kh) * KN + t) * D;
            const size_t dst = (size_t(kh) * 4 + t) * D;
            std::copy_n(k.data() + src, D, prefix_k.data() + dst);
            std::copy_n(v.data() + src, D, prefix_v.data() + dst);
        }
    rc |= rk_npu_rk3562_kv_cache_load(cache, 4, prefix_k.data(), prefix_v.data());
    /* Build the 3-token tail per head. */
    std::vector<uint16_t> tail_k(size_t(KV) * 3 * D), tail_v(tail_k.size());
    for (int kh = 0; kh < KV; ++kh)
        for (int t = 0; t < 3; ++t) {
            const size_t src = (size_t(kh) * KN + 4 + t) * D;
            const size_t dst = (size_t(kh) * 3 + t) * D;
            std::copy_n(k.data() + src, D, tail_k.data() + dst);
            std::copy_n(v.data() + src, D, tail_v.data() + dst);
        }
    std::vector<float> cached(got.size()), appended(got.size());
    rc |= rk_npu_rk3562_kv_cache_append_run(cache, H, QN, q.data(), 3, tail_k.data(),
                                            tail_v.data(), 0, -1, nullptr, cached.data());
    reference(q, k, v, H, KV, QN, KN, D, 0, -1, nullptr, ref);
    const double cached_err = max_error(cached, ref);
    const int len = rk_npu_rk3562_kv_cache_length(cache);
    rc |= rk_npu_rk3562_kv_cache_truncate(cache, 4);
    rc |= rk_npu_rk3562_kv_cache_append(cache, 3, tail_k.data(), tail_v.data());
    rc |= rk_npu_rk3562_attention_cached_f16(cache, H, QN, q.data(), 0, -1, nullptr,
                                             appended.data());
    const double appended_err = max_error(appended, ref);
    rc |= rk_npu_rk3562_kv_cache_truncate(cache, 5);
    const int len2 = rk_npu_rk3562_kv_cache_length(cache);

    const bool pass = rc == 0 && worst < 1e-2 && half_err < 1e-2 &&
                      cached_err < 1e-2 && appended_err < 1e-2 && len == 7 && len2 == 5;
    std::printf("rk3576 attention: rc=%d stateless_max=%.4g half_max=%.4g "
                "cache_max=%.4g/%.4g len=%d/%d %s\n",
                rc, worst, half_err, cached_err, appended_err, len, len2,
                pass ? "PASS" : "FAIL");
    rk_npu_rk3562_kv_cache_free(cache);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass ? 0 : 1;
}
