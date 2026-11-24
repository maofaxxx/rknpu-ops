#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

constexpr int Heads = 4, KvHeads = 2, Queries = 5, Keys = 7, Dim = 16;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_failures;
    } else {
        std::printf("PASS %s\n", what);
    }
}

std::vector<float> reference(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                             const std::vector<uint16_t>& v, const std::vector<uint8_t>& mask,
                             const std::vector<uint8_t>* head_masks) {
    const float scale = 1.0f / std::sqrt(float(Dim));
    std::vector<float> out(size_t(Heads) * Queries * Dim);
    for (int h = 0; h < Heads; ++h) {
        const int group = h / (Heads / KvHeads);
        for (int t = 0; t < Queries; ++t) {
            std::vector<float> scores(Keys, -INFINITY);
            float maximum = -INFINITY;
            for (int s = 0; s < Keys; ++s) {
                const uint8_t visible = head_masks ? (*head_masks)[size_t(0) * Queries * Keys +
                                                                 size_t(t) * Keys + s]
                                                   : mask[size_t(h) * Queries * Keys +
                                                          size_t(t) * Keys + s];
                if (!visible) continue;
                float sum = 0;
                for (int d = 0; d < Dim; ++d)
                    sum += half_to_float(q[(size_t(h) * Queries + t) * Dim + d]) *
                           half_to_float(k[(size_t(group) * Keys + s) * Dim + d]);
                scores[s] = sum * scale;
                maximum = std::max(maximum, scores[s]);
            }
            float total = 0;
            for (int s = 0; s < Keys; ++s) {
                if (scores[s] == -INFINITY) continue;
                scores[s] = std::exp(scores[s] - maximum);
                total += scores[s];
            }
            float* dst = out.data() + (size_t(h) * Queries + t) * Dim;
            for (int s = 0; s < Keys; ++s) {
                if (scores[s] == -INFINITY) continue;
                const float p = scores[s] / total;
                for (int d = 0; d < Dim; ++d)
                    dst[d] += p * half_to_float(v[(size_t(group) * Keys + s) * Dim + d]);
            }
        }
    }
    return out;
}

double max_error(const std::vector<float>& a, const std::vector<float>& b) {
    double error = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        error = std::max(error, std::fabs(double(a[i]) - b[i]));
    }
    return error;
}

bool same_bits(const std::vector<float>& f32, const std::vector<uint16_t>& half) {
    for (size_t i = 0; i < f32.size(); ++i)
        if (float_to_half(f32[i]) != half[i]) return false;
    return true;
}

}  // namespace

int main() {
    auto* ctx = rk_npu_open(nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) {
        std::printf("FAIL device open\n");
        return 2;
    }

    std::vector<uint16_t> q(size_t(Heads) * Queries * Dim);
    std::vector<uint16_t> k(size_t(KvHeads) * Keys * Dim);
    std::vector<uint16_t> v(k.size());
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = float_to_half(float(int(i * 17 % 2001) - 1000) / 900.0f);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float_to_half(float(int(i * 29 % 2001) - 1000) / 900.0f);
        v[i] = float_to_half(float(int(i * 41 % 2001) - 1000) / 900.0f);
    }

    std::vector<uint8_t> mask(size_t(Heads) * Queries * Keys);
    for (int h = 0; h < Heads; ++h)
        for (int t = 0; t < Queries; ++t) {
            bool any = false;
            for (int s = 0; s < Keys; ++s) {
                const uint8_t visible = ((t * 7 + s * 5 + h * 3) % 11) != 0;
                mask[(size_t(h) * Queries + t) * Keys + s] = visible;
                any |= visible != 0;
            }
            if (!any) mask[(size_t(h) * Queries + t) * Keys] = 1;
        }

    const std::vector<float> expect_shared = reference(q, k, v, mask, &mask);
    const std::vector<float> expect_per_head = reference(q, k, v, mask, nullptr);
    std::vector<float> out(expect_shared.size());

    int rc = rk_npu_rk3562_attention_f16(domain, Heads, KvHeads, Queries, Keys, Dim,
                                         q.data(), k.data(), v.data(), 0, -1, mask.data(),
                                         out.data());
    check(rc == RK_NPU_OK, "compact mask call");
    const double compact_error = max_error(out, expect_shared);
    std::printf("compact max error %.6g\n", compact_error);
    check(compact_error < 2e-3, "compact mask uses one plane for all heads");
    std::vector<float> baseline = out;

    rk_npu_rk3562_attention_mask per_head{};
    per_head.head_stride = size_t(Queries) * Keys;
    rc = rk_npu_rk3562_attention_f16_ex(domain, Heads, KvHeads, Queries, Keys, Dim,
                                        q.data(), k.data(), v.data(), 0, -1, mask.data(),
                                        &per_head, out.data());
    check(rc == RK_NPU_OK, "per-head compact mask call");
    const double per_head_error = max_error(out, expect_per_head);
    std::printf("per-head max error %.6g\n", per_head_error);
    check(per_head_error < 2e-3, "per-head mask matches reference");
    std::vector<float> per_head_out = out;

    rk_npu_rk3562_attention_mask layout{};
    layout.query_stride = size_t(3) * Keys + 5;
    layout.key_stride = 3;
    layout.head_stride = size_t(4) * (size_t(3) * Keys + 5) + 16;
    std::vector<uint8_t> padded(layout.head_stride * Heads + 64, 0xaa);
    for (int h = 0; h < Heads; ++h)
        for (int t = 0; t < Queries; ++t)
            for (int s = 0; s < Keys; ++s)
                padded[h * layout.head_stride + size_t(t) * layout.query_stride +
                       size_t(s) * layout.key_stride] =
                    mask[(size_t(h) * Queries + t) * Keys + s];
    rc = rk_npu_rk3562_attention_f16_ex(domain, Heads, KvHeads, Queries, Keys, Dim,
                                        q.data(), k.data(), v.data(), 0, -1, padded.data(),
                                        &layout, out.data());
    check(rc == RK_NPU_OK, "strided mask call");
    check(max_error(out, per_head_out) == 0, "strided padding mask is bit-exact");

    std::vector<uint8_t> repeated(size_t(Heads) * Queries * Keys);
    for (int h = 0; h < Heads; ++h)
        std::copy_n(mask.data(), Queries * Keys, repeated.data() + size_t(h) * Queries * Keys);
    std::vector<float> broadcast_expect = reference(q, k, v, mask, &repeated);
    rk_npu_rk3562_attention_mask broadcast{};
    broadcast.head_broadcast = 1;
    broadcast.head_stride = size_t(Queries) * Keys;
    std::vector<uint8_t> inverted = repeated;
    for (int h = 1; h < Heads; ++h)
        for (size_t i = 0; i < size_t(Queries) * Keys; ++i)
            inverted[size_t(h) * Queries * Keys + i] ^= 1;
    rc = rk_npu_rk3562_attention_f16_ex(domain, Heads, KvHeads, Queries, Keys, Dim,
                                        q.data(), k.data(), v.data(), 0, -1, inverted.data(),
                                        &broadcast, out.data());
    check(rc == RK_NPU_OK, "head broadcast mask call");
    const double broadcast_error = max_error(out, broadcast_expect);
    std::printf("broadcast max error %.6g\n", broadcast_error);
    check(broadcast_error < 2e-3, "broadcast ignores head_stride");

    std::vector<uint16_t> half(out.size());
    rc = rk_npu_rk3562_attention_f16_half(domain, Heads, KvHeads, Queries, Keys, Dim,
                                          q.data(), k.data(), v.data(), 0, -1, mask.data(),
                                          half.data());
    check(rc == RK_NPU_OK, "fp16 output call");
    check(same_bits(baseline, half), "fp16 output is exact rounding of fp32");

    check(rk_npu_rk3562_attention_f16_half(domain, Heads, KvHeads, Queries, Keys, Dim,
                                           q.data(), k.data(), v.data(), 0, -1, mask.data(),
                                           nullptr) == RK_NPU_ERR_PARAM,
          "fp16 output rejects null");

    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    std::printf("%s\n", g_failures ? "RESULT FAIL" : "RESULT PASS");
    return g_failures ? 1 : 0;
}
