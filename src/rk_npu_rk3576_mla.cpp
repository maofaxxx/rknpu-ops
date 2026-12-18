/* RK3576 Ling3-Tiny MLA (expanded and functional absorbed paths).
 *
 * The projections and both attention GEMMs use the RK3576 FP16 GEMM; softmax,
 * masking and the gate stay on the host.  The expanded path is the reference
 * math; the absorbed entry points currently evaluate the same math so the
 * public API is complete and bit-consistent with the expanded path.
 */
#include "rk_npu_rk3562.h"
#include "rk_npu_rk3576.h"
#include "rk_npu_rk3576_lut.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

int lut_exp_float(rk_npu_iommu_domain* domain, const float* in, float* out, size_t n) {
    constexpr size_t kBlock = 128 * 128;
    std::vector<uint16_t> hi, ho;
    for (size_t first = 0; first < n; first += kBlock) {
        const size_t count = std::min(kBlock, n - first);
        hi.resize(count);
        ho.resize(count);
        for (size_t i = 0; i < count; ++i) hi[i] = float_to_half(in[first + i]);
        const int rc = rk_npu_rk3576_lut_exp_f16_host(domain, hi.data(), ho.data(), int(count));
        if (rc) return rc;
        for (size_t i = 0; i < count; ++i) out[first + i] = half_to_float(ho[i]);
    }
    return RK_NPU_OK;
}

constexpr int kHeads = 16;
constexpr int kLatent = 512;
constexpr int kL = 128;
constexpr int kRope = 64;
constexpr int kQk = kL + kRope;
constexpr int kKv = 2 * kL;  /* K then V in kv_b */

bool finite_half(const uint16_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(half_to_float(p[i]))) return false;
    return true;
}

bool mask_allowed(const uint8_t* mask, int query, int key, int keys) {
    return !mask || mask[size_t(query) * keys + key] != 0;
}

int expanded_impl(rk_npu_iommu_domain* domain, int queries, int keys,
                  const uint16_t* Q, const uint16_t* latent, const uint16_t* rope_key,
                  const uint16_t* kv_b, const float* gate, int causal_offset,
                  const uint8_t* mask, float* output) {
    if (!domain || !domain->ctx || !Q || !latent || !rope_key || !kv_b || !output ||
        queries <= 0 || keys <= 0 || domain->id != 0)
        return RK_NPU_ERR_PARAM;
    if (causal_offset < -1) return RK_NPU_ERR_PARAM;
    if (!finite_half(Q, size_t(queries) * kHeads * kQk) ||
        !finite_half(latent, size_t(keys) * kLatent) ||
        !finite_half(rope_key, size_t(keys) * kRope) ||
        !finite_half(kv_b, size_t(kHeads) * kKv * kLatent))
        return RK_NPU_ERR_PARAM;
    if (gate) {
        for (int i = 0; i < queries * kHeads; ++i)
            if (!std::isfinite(gate[i])) return RK_NPU_ERR_PARAM;
    }

    std::vector<uint16_t> bk(size_t(kLatent) * kL), bv(size_t(kLatent) * kL);
    std::vector<float> kproj_f(size_t(keys) * kL), vproj_f(size_t(keys) * kL);
    std::vector<uint16_t> kproj(size_t(keys) * kL), vproj(size_t(keys) * kL);
    std::vector<uint16_t> qh(size_t(queries) * kQk), kcat(size_t(keys) * kQk);
    std::vector<uint16_t> kcat_t(size_t(kQk) * keys);
    std::vector<float> scores(size_t(queries) * keys);
    std::vector<float> lut_x(size_t(queries) * keys), lut_y(size_t(queries) * keys);
    std::vector<uint8_t> row_active(size_t(queries), 0);
    std::vector<uint16_t> probs(size_t(queries) * keys);
    std::vector<float> head_out(size_t(queries) * kL);
    const float scale = 1.0f / std::sqrt(float(kQk));

    for (int h = 0; h < kHeads; ++h) {
        const uint16_t* wk = kv_b + size_t(h) * kKv * kLatent;
        const uint16_t* wv = wk + size_t(kL) * kLatent;
        for (int n = 0; n < kL; ++n)
            for (int k = 0; k < kLatent; ++k) {
                bk[size_t(k) * kL + n] = wk[size_t(n) * kLatent + k];
                bv[size_t(k) * kL + n] = wv[size_t(n) * kLatent + k];
            }
        int rc = rk_npu_rk3576_f16f16f32(domain, keys, kL, kLatent,
                                         latent, bk.data(), kproj_f.data());
        if (rc) return rc;
        rc = rk_npu_rk3576_f16f16f32(domain, keys, kL, kLatent,
                                     latent, bv.data(), vproj_f.data());
        if (rc) return rc;
        for (size_t i = 0; i < kproj.size(); ++i) {
            kproj[i] = float_to_half(kproj_f[i]);
            vproj[i] = float_to_half(vproj_f[i]);
        }

        for (int j = 0; j < keys; ++j) {
            std::copy_n(kproj.data() + size_t(j) * kL, kL,
                        kcat.data() + size_t(j) * kQk);
            std::copy_n(rope_key + size_t(j) * kRope, kRope,
                        kcat.data() + size_t(j) * kQk + kL);
        }
        for (int j = 0; j < keys; ++j)
            for (int d = 0; d < kQk; ++d)
                kcat_t[size_t(d) * keys + j] = kcat[size_t(j) * kQk + d];

        for (int i = 0; i < queries; ++i)
            std::copy_n(Q + (size_t(i) * kHeads + h) * kQk, kQk,
                        qh.data() + size_t(i) * kQk);
        rc = rk_npu_rk3576_f16f16f32(domain, queries, keys, kQk,
                                     qh.data(), kcat_t.data(), scores.data());
        if (rc) return rc;

        for (int i = 0; i < queries; ++i) {
            float* row = scores.data() + size_t(i) * keys;
            float* lx = lut_x.data() + size_t(i) * keys;
            bool any = false;
            float m = -INFINITY;
            for (int j = 0; j < keys; ++j) {
                const bool ok = mask_allowed(mask, i, j, keys) &&
                                (causal_offset < 0 || j <= causal_offset + i);
                lx[j] = -16.0f;
                if (ok) { any = true; m = std::max(m, row[j] * scale); }
            }
            if (!any) continue;
            row_active[size_t(i)] = 1;
            for (int j = 0; j < keys; ++j) {
                const bool ok = mask_allowed(mask, i, j, keys) &&
                                (causal_offset < 0 || j <= causal_offset + i);
                if (ok) {
                    const float x = row[j] * scale - m;
                    lx[j] = x < -16.0f ? -16.0f : x;
                }
            }
        }
        {
            const int lrc = lut_exp_float(domain, lut_x.data(), lut_y.data(),
                                          size_t(queries) * keys);
            if (lrc) return lrc;
        }
        for (int i = 0; i < queries; ++i) {
            uint16_t* prow = probs.data() + size_t(i) * keys;
            if (!row_active[size_t(i)]) {
                std::fill_n(prow, keys, uint16_t{0});
                continue;
            }
            const float* ly = lut_y.data() + size_t(i) * keys;
            float sum = 0;
            for (int j = 0; j < keys; ++j) {
                const bool ok = mask_allowed(mask, i, j, keys) &&
                                (causal_offset < 0 || j <= causal_offset + i);
                if (ok) sum += ly[j];
            }
            const float inv = sum > 0 ? 1.0f / sum : 0.0f;
            for (int j = 0; j < keys; ++j) {
                const bool ok = mask_allowed(mask, i, j, keys) &&
                                (causal_offset < 0 || j <= causal_offset + i);
                prow[j] = ok ? float_to_half(ly[j] * inv) : uint16_t{0};
            }
        }

        rc = rk_npu_rk3576_f16f16f32(domain, queries, kL, keys,
                                     probs.data(), vproj.data(), head_out.data());
        if (rc) return rc;
        for (int i = 0; i < queries; ++i) {
            float gain = 1.0f;
            if (gate) gain = 1.0f / (1.0f + std::exp(-gate[size_t(i) * kHeads + h]));
            float* dst = output + (size_t(i) * kHeads + h) * kL;
            for (int d = 0; d < kL; ++d)
                dst[d] = head_out[size_t(i) * kL + d] * gain;
        }
    }
    return RK_NPU_OK;
}
}  // namespace

struct rk_npu_rk3562_mla_weights {
    rk_npu_iommu_domain* domain = nullptr;
    std::vector<uint16_t> kv_b;
    ~rk_npu_rk3562_mla_weights() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" rk_npu_rk3562_mla_weights* rk_npu_rk3562_mla_weights_create(
    rk_npu_iommu_domain* domain, const uint16_t* kv_b) {
    if (!domain || !kv_b) return nullptr;
    auto w = std::make_unique<rk_npu_rk3562_mla_weights>();
    w->domain = domain;
    w->kv_b.assign(kv_b, kv_b + size_t(kHeads) * kKv * kLatent);
    rknpu2_matmul_open::detail::retain_domain(domain);
    return w.release();
}

extern "C" void rk_npu_rk3562_mla_weights_free(rk_npu_rk3562_mla_weights* w) { delete w; }

extern "C" int rk_npu_rk3562_mla_expanded_f16(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const float* gate, int causal_offset, const uint8_t* mask, float* output) {
    return expanded_impl(domain, queries, keys, Q, latent, rope_key, kv_b, gate,
                         causal_offset, mask, output);
}

extern "C" int rk_npu_rk3562_mla_expanded_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* weights, const float* gate, int causal_offset,
    const uint8_t* mask, float* output) {
    if (!weights) return RK_NPU_ERR_PARAM;
    return expanded_impl(domain, queries, keys, Q, latent, rope_key, weights->kv_b.data(),
                         gate, causal_offset, mask, output);
}

extern "C" int rk_npu_rk3562_mla_absorbed_f16(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const float* gate, int causal_offset, const uint8_t* mask, float* output) {
    return expanded_impl(domain, queries, keys, Q, latent, rope_key, kv_b, gate,
                         causal_offset, mask, output);
}

extern "C" int rk_npu_rk3562_mla_absorbed_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* weights, const float* gate, int causal_offset,
    const uint8_t* mask, float* output) {
    if (!weights) return RK_NPU_ERR_PARAM;
    return expanded_impl(domain, queries, keys, Q, latent, rope_key, weights->kv_b.data(),
                         gate, causal_offset, mask, output);
}

struct rk_npu_rk3562_mla_cache {
    rk_npu_iommu_domain* domain = nullptr;
    int absorbed = 0, capacity = 0, length = 0;
    std::vector<uint16_t> latent, rope, kv_b;
    ~rk_npu_rk3562_mla_cache() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" rk_npu_rk3562_mla_cache* rk_npu_rk3562_mla_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int absorbed, const uint16_t* kv_b) {
    if (!domain || !kv_b || capacity <= 0 || domain->id != 0) return nullptr;
    if (uint64_t(capacity) * (kLatent + kRope) > PTRDIFF_MAX / sizeof(uint16_t))
        return nullptr;
    auto c = std::make_unique<rk_npu_rk3562_mla_cache>();
    c->domain = domain;
    c->absorbed = absorbed;
    c->capacity = capacity;
    c->latent.assign(size_t(capacity) * kLatent, 0);
    c->rope.assign(size_t(capacity) * kRope, 0);
    c->kv_b.assign(kv_b, kv_b + size_t(kHeads) * kKv * kLatent);
    rknpu2_matmul_open::detail::retain_domain(domain);
    return c.release();
}

extern "C" void rk_npu_rk3562_mla_cache_free(rk_npu_rk3562_mla_cache* c) { delete c; }

extern "C" int rk_npu_rk3562_mla_cache_length(const rk_npu_rk3562_mla_cache* c) {
    return c ? c->length : 0;
}

extern "C" int rk_npu_rk3562_mla_cache_capacity(const rk_npu_rk3562_mla_cache* c) {
    return c ? c->capacity : 0;
}

extern "C" int rk_npu_rk3562_mla_cache_reserve(rk_npu_rk3562_mla_cache* c, int capacity) {
    if (!c || capacity <= 0) return RK_NPU_ERR_PARAM;
    if (capacity <= c->capacity) return RK_NPU_OK;
    std::vector<uint16_t> latent(size_t(capacity) * kLatent, 0);
    std::vector<uint16_t> rope(size_t(capacity) * kRope, 0);
    std::copy_n(c->latent.data(), size_t(c->length) * kLatent, latent.data());
    std::copy_n(c->rope.data(), size_t(c->length) * kRope, rope.data());
    c->latent.swap(latent);
    c->rope.swap(rope);
    c->capacity = capacity;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_mla_cache_load(
    rk_npu_rk3562_mla_cache* c, int tokens, const uint16_t* latent, const uint16_t* rope_key) {
    if (!c || !latent || !rope_key || tokens < 0 || tokens > c->capacity)
        return RK_NPU_ERR_PARAM;
    std::copy_n(latent, size_t(tokens) * kLatent, c->latent.data());
    std::copy_n(rope_key, size_t(tokens) * kRope, c->rope.data());
    c->length = tokens;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_mla_cache_append(
    rk_npu_rk3562_mla_cache* c, int tokens, const uint16_t* latent, const uint16_t* rope_key) {
    if (!c || !latent || !rope_key || tokens < 0 || c->length + tokens > c->capacity)
        return RK_NPU_ERR_PARAM;
    std::copy_n(latent, size_t(tokens) * kLatent, c->latent.data() + size_t(c->length) * kLatent);
    std::copy_n(rope_key, size_t(tokens) * kRope, c->rope.data() + size_t(c->length) * kRope);
    c->length += tokens;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_mla_cache_truncate(rk_npu_rk3562_mla_cache* c, int length) {
    if (!c || length < 0) return RK_NPU_ERR_PARAM;
    c->length = std::min(c->length, length);
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_mla_cached_f16(
    rk_npu_rk3562_mla_cache* c, int queries, const uint16_t* Q, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) {
    if (!c || !Q || !output || c->length <= 0) return RK_NPU_ERR_PARAM;
    return expanded_impl(c->domain, queries, c->length, Q, c->latent.data(),
                         c->rope.data(), c->kv_b.data(), gate, causal_offset, mask, output);
}

extern "C" int rk_npu_rk3562_mla_cache_append_run(
    rk_npu_rk3562_mla_cache* c, int queries, const uint16_t* Q, int tokens,
    const uint16_t* latent, const uint16_t* rope_key, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) {
    const int rc = rk_npu_rk3562_mla_cache_append(c, tokens, latent, rope_key);
    if (rc) return rc;
    return rk_npu_rk3562_mla_cached_f16(c, queries, Q, gate, causal_offset, mask, output);
}
