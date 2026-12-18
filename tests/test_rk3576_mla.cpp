#include "rk_npu_common.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

static constexpr int H = 16, LAT = 512, L = 128, ROPE = 64, QK = L + ROPE;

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

    const int Q = 2, S = 3;
    std::vector<uint16_t> q(size_t(Q) * H * QK), latent(size_t(S) * LAT), rope(size_t(S) * ROPE);
    std::vector<uint16_t> w(size_t(H) * 2 * L * LAT);
    std::vector<float> gate(size_t(Q) * H), host(size_t(Q) * H * L), absorbed(host.size());
    std::vector<float> packed(host.size()), cached(host.size()), append_run(host.size());
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = float_to_half(std::sin(float(i) * 0.07f) * 0.5f);
    for (size_t i = 0; i < latent.size(); ++i)
        latent[i] = float_to_half(std::cos(float(i) * 0.05f) * 0.5f);
    for (size_t i = 0; i < rope.size(); ++i)
        rope[i] = float_to_half(std::sin(float(i) * 0.09f) * 0.5f);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = float(int(i % 5) - 2) / 4;
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = float_to_half(float(int(i * 13 % 29) - 14) / 64.0f);

    int rc = rk_npu_rk3562_mla_expanded_f16(dom, Q, S, q.data(), latent.data(),
                                            rope.data(), w.data(), gate.data(), 1,
                                            nullptr, host.data());
    auto* weights = rk_npu_rk3562_mla_weights_create(dom, w.data());
    rc |= weights ? 0 : RK_NPU_ERR_NOMEM;
    rc |= rk_npu_rk3562_mla_expanded_f16_packed(dom, Q, S, q.data(), latent.data(),
                                                rope.data(), weights, gate.data(), 1,
                                                nullptr, packed.data());
    rc |= rk_npu_rk3562_mla_absorbed_f16(dom, Q, S, q.data(), latent.data(),
                                         rope.data(), w.data(), gate.data(), 1,
                                         nullptr, absorbed.data());
    const double packed_diff = max_error(host, packed);
    const double absorbed_diff = max_error(host, absorbed);

    /* CPU reference. */
    std::vector<float> ref(size_t(Q) * H * L, 0.0f);
    std::vector<float> kproj(size_t(S) * L), vproj(size_t(S) * L);
    std::vector<float> scores(size_t(Q) * S);
    const float scale = 1.0f / std::sqrt(float(QK));
    for (int h = 0; h < H; ++h) {
        for (int s = 0; s < S; ++s)
            for (int n = 0; n < 2 * L; ++n) {
                double x = 0;
                for (int c = 0; c < LAT; ++c)
                    x += double(half_to_float(latent[size_t(s) * LAT + c])) *
                         half_to_float(w[(size_t(h) * 2 * L + n) * LAT + c]);
                (n < L ? kproj : vproj)[size_t(s) * L + (n % L)] = float(x);
            }
        for (int i = 0; i < Q; ++i) {
            for (int s = 0; s < S; ++s) {
                double x = 0;
                if (s <= 1 + i) {
                    for (int d = 0; d < L; ++d)
                        x += double(half_to_float(q[(size_t(i) * H + h) * QK + d])) *
                             kproj[size_t(s) * L + d];
                    for (int d = 0; d < ROPE; ++d)
                        x += double(half_to_float(q[(size_t(i) * H + h) * QK + L + d])) *
                             half_to_float(rope[size_t(s) * ROPE + d]);
                }
                scores[size_t(i) * S + s] = float(x) * scale;
            }
        }
        for (int i = 0; i < Q; ++i) {
            float m = -INFINITY;
            bool any = false;
            for (int s = 0; s < S; ++s)
                if (s <= 1 + i) { any = true; m = std::max(m, scores[size_t(i) * S + s]); }
            float sum = 0;
            for (int s = 0; s < S; ++s) {
                scores[size_t(i) * S + s] = (any && s <= 1 + i)
                    ? std::exp(scores[size_t(i) * S + s] - m) : 0.0f;
                sum += scores[size_t(i) * S + s];
            }
            const float gain = 1.0f / (1.0f + std::exp(-gate[size_t(i) * H + h]));
            for (int d = 0; d < L; ++d) {
                double x = 0;
                for (int s = 0; s < S; ++s)
                    x += double(scores[size_t(i) * S + s] / sum) *
                         vproj[size_t(s) * L + d];
                ref[(size_t(i) * H + h) * L + d] = float(x) * gain;
            }
        }
    }
    const double ref_diff = max_error(host, ref);

    /* KV-style cache: 2 prefix + 1 appended token. */
    auto* cache = rk_npu_rk3562_mla_cache_create(dom, 8, 0, w.data());
    rc |= cache ? 0 : RK_NPU_ERR_NOMEM;
    std::vector<uint16_t> lat2(size_t(2) * LAT), rope2(size_t(2) * ROPE);
    std::copy_n(latent.data(), lat2.size(), lat2.data());
    std::copy_n(rope.data(), rope2.size(), rope2.data());
    rc |= rk_npu_rk3562_mla_cache_load(cache, 2, lat2.data(), rope2.data());
    rc |= rk_npu_rk3562_mla_cache_append_run(cache, Q, q.data(), 1,
                                             latent.data() + size_t(2) * LAT,
                                             rope.data() + size_t(2) * ROPE,
                                             gate.data(), 1, nullptr, append_run.data());
    rc |= rk_npu_rk3562_mla_cache_truncate(cache, 2);
    rc |= rk_npu_rk3562_mla_cache_append(cache, 1, latent.data() + size_t(2) * LAT,
                                         rope.data() + size_t(2) * ROPE);
    rc |= rk_npu_rk3562_mla_cached_f16(cache, Q, q.data(), gate.data(), 1, nullptr,
                                       cached.data());
    const double cache_diff = max_error(cached, ref);
    const double append_diff = max_error(append_run, ref);
    const int len = rk_npu_rk3562_mla_cache_length(cache);
    const int cap = rk_npu_rk3562_mla_cache_capacity(cache);

    const bool pass = rc == 0 && packed_diff < 1e-6 && absorbed_diff < 1e-6 &&
                      ref_diff < 2e-2 && cache_diff < 2e-2 && append_diff < 2e-2 &&
                      len == 3 && cap == 8;
    std::printf("rk3576 mla: rc=%d packed=%.3g absorbed=%.3g cpu=%.3g "
                "cache=%.3g/%.3g len=%d/%d %s\n",
                rc, packed_diff, absorbed_diff, ref_diff, cache_diff, append_diff,
                len, cap, pass ? "PASS" : "FAIL");
    rk_npu_rk3562_mla_cache_free(cache);
    rk_npu_rk3562_mla_weights_free(weights);
    rk_npu_iommu_domain_free(dom);
    rk_npu_close(ctx);
    return pass ? 0 : 1;
}
