/* RK3576 attention + FP16 KV cache.
 *
 * QK and PV use the RK3576 FP16 GEMM backend; softmax, causal/mask handling
 * and the KV cache are host-side in this first functional port.  The public
 * entry points match the RK3562/RK356x attention API.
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

/* Run exp over n float values on the RK3576 DPU LUT, in 128x128 blocks. */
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

bool finite_half(const uint16_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(half_to_float(p[i]))) return false;
    return true;
}

struct AttentionShape {
    int query_heads, kv_heads, queries, keys, dim;
    size_t q_head, k_head;
};

bool attention_shape(int query_heads, int kv_heads, int queries, int keys, int dim,
                     AttentionShape& s) {
    if (query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads ||
        queries <= 0 || keys <= 0 || dim <= 0)
        return false;
    const uint64_t qh = uint64_t(queries) * dim;
    const uint64_t kh = uint64_t(keys) * dim;
    if (qh > PTRDIFF_MAX / sizeof(float) / query_heads ||
        kh > PTRDIFF_MAX / sizeof(uint16_t) / kv_heads ||
        uint64_t(query_heads) * queries * keys > PTRDIFF_MAX / sizeof(float))
        return false;
    s = {query_heads, kv_heads, queries, keys, dim, size_t(qh), size_t(kh)};
    return true;
}

bool mask_allowed(const uint8_t* mask, const rk_npu_rk3562_attention_mask* layout,
                  int head, int query, int key, int queries, int keys) {
    if (!mask) return true;
    size_t head_off = 0, query_stride = size_t(keys), key_stride = 1;
    if (layout) {
        head_off = layout->head_broadcast ? 0 : size_t(head) * layout->head_stride;
        query_stride = layout->query_stride ? layout->query_stride : size_t(keys);
        key_stride = layout->key_stride ? layout->key_stride : 1;
    } else {
        query_stride = size_t(keys);
        key_stride = 1;
    }
    return mask[head_off + size_t(query) * query_stride + size_t(key) * key_stride] != 0;
}

}  // namespace

extern "C" int rk_npu_rk3562_attention_f16_ex(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys,
    int dim, const uint16_t* Q, const uint16_t* K, const uint16_t* V, float scale,
    int causal_offset, const uint8_t* mask, const rk_npu_rk3562_attention_mask* mask_layout,
    float* output) {
    AttentionShape s{};
    if (!domain || !domain->ctx || !Q || !K || !V || !output ||
        !attention_shape(query_heads, kv_heads, queries, keys, dim, s) ||
        domain->id != 0)
        return RK_NPU_ERR_PARAM;
    if (!finite_half(Q, s.query_heads * s.q_head) ||
        !finite_half(K, s.kv_heads * s.k_head) ||
        !finite_half(V, s.kv_heads * s.k_head))
        return RK_NPU_ERR_PARAM;
    const float softmax_scale = scale > 0 ? scale : 1.0f / std::sqrt(float(dim));
    const int heads_per_group = query_heads / kv_heads;

    std::vector<float> scores(size_t(queries) * keys);
    std::vector<float> lut_x(size_t(queries) * keys), lut_y(size_t(queries) * keys);
    std::vector<uint8_t> row_active(size_t(queries), 0);
    std::vector<uint16_t> probs(size_t(queries) * keys);
    std::vector<uint16_t> kt(s.k_head);

    for (int qh = 0; qh < query_heads; ++qh) {
        const int kh = qh / heads_per_group;
        const uint16_t* qh_ptr = Q + size_t(qh) * s.q_head;
        const uint16_t* kh_ptr = K + size_t(kh) * s.k_head;
        const uint16_t* vh_ptr = V + size_t(kh) * s.k_head;

        for (int j = 0; j < keys; ++j)
            for (int d = 0; d < dim; ++d)
                kt[size_t(d) * keys + j] = kh_ptr[size_t(j) * dim + d];

        int rc = rk_npu_rk3576_f16f16f32(domain, queries, keys, dim,
                                         qh_ptr, kt.data(), scores.data());
        if (rc) return rc;

        bool all_masked = false;
        for (int i = 0; i < queries; ++i) {
            float* row = scores.data() + size_t(i) * keys;
            float* lx = lut_x.data() + size_t(i) * keys;
            bool any = false;
            float max_score = -INFINITY;
            for (int j = 0; j < keys; ++j) {
                bool allowed = mask_allowed(mask, mask_layout, qh, i, j, queries, keys);
                if (allowed && causal_offset >= 0 && j > causal_offset + i) allowed = false;
                lx[j] = -16.0f;
                if (allowed) {
                    any = true;
                    max_score = std::max(max_score, row[j] * softmax_scale);
                }
            }
            if (!any) {
                all_masked = true;
                continue;
            }
            row_active[size_t(i)] = 1;
            for (int j = 0; j < keys; ++j) {
                bool allowed = mask_allowed(mask, mask_layout, qh, i, j, queries, keys);
                if (allowed && causal_offset >= 0 && j > causal_offset + i) allowed = false;
                if (allowed) {
                    float x = row[j] * softmax_scale - max_score;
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
                bool allowed = mask_allowed(mask, mask_layout, qh, i, j, queries, keys);
                if (allowed && causal_offset >= 0 && j > causal_offset + i) allowed = false;
                if (allowed) sum += ly[j];
            }
            const float inv = sum > 0 ? 1.0f / sum : 0.0f;
            for (int j = 0; j < keys; ++j) {
                bool allowed = mask_allowed(mask, mask_layout, qh, i, j, queries, keys);
                if (allowed && causal_offset >= 0 && j > causal_offset + i) allowed = false;
                prow[j] = allowed ? float_to_half(ly[j] * inv) : uint16_t{0};
            }
        }
        float* dst = output + size_t(qh) * s.q_head;
        if (all_masked) {
            /* Still run the GEMM when only some rows are masked; zero rows are
             * already encoded as zero probabilities.  A fully masked head can
             * skip the PV GEMM entirely. */
            bool all_zero = true;
            for (int i = 0; i < queries && all_zero; ++i)
                for (int j = 0; j < keys; ++j)
                    if (probs[size_t(i) * keys + j] != 0) { all_zero = false; break; }
            if (all_zero) {
                std::fill_n(dst, s.q_head, 0.0f);
                continue;
            }
        }
        rc = rk_npu_rk3576_f16f16f32(domain, queries, dim, keys,
                                     probs.data(), vh_ptr, dst);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_attention_f16(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys,
    int dim, const uint16_t* Q, const uint16_t* K, const uint16_t* V, float scale,
    int causal_offset, const uint8_t* mask, float* output) {
    return rk_npu_rk3562_attention_f16_ex(domain, query_heads, kv_heads, queries, keys,
                                          dim, Q, K, V, scale, causal_offset, mask,
                                          nullptr, output);
}

extern "C" int rk_npu_rk3562_attention_f16_half(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys,
    int dim, const uint16_t* Q, const uint16_t* K, const uint16_t* V, float scale,
    int causal_offset, const uint8_t* mask, uint16_t* output) {
    if (!output) return RK_NPU_ERR_PARAM;
    std::vector<float> tmp(size_t(query_heads) * queries * dim);
    const int rc = rk_npu_rk3562_attention_f16(domain, query_heads, kv_heads, queries, keys,
                                               dim, Q, K, V, scale, causal_offset, mask,
                                               tmp.data());
    if (rc) return rc;
    for (size_t i = 0; i < tmp.size(); ++i) output[i] = float_to_half(tmp[i]);
    return RK_NPU_OK;
}

struct rk_npu_rk3562_kv_cache {
    rk_npu_iommu_domain* domain = nullptr;
    int capacity = 0, kv_heads = 0, dim = 0, length = 0;
    std::vector<uint16_t> k, v; /* [kv_heads][capacity][dim] */

    ~rk_npu_rk3562_kv_cache() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
    size_t head_span() const { return size_t(capacity) * dim; }
};

extern "C" rk_npu_rk3562_kv_cache* rk_npu_rk3562_kv_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int kv_heads, int dim) {
    if (!domain || domain->id != 0 || capacity <= 0 || kv_heads <= 0 || dim <= 0)
        return nullptr;
    if (uint64_t(capacity) * dim > PTRDIFF_MAX / sizeof(uint16_t) / kv_heads)
        return nullptr;
    auto cache = std::make_unique<rk_npu_rk3562_kv_cache>();
    cache->domain = domain;
    cache->capacity = capacity;
    cache->kv_heads = kv_heads;
    cache->dim = dim;
    cache->k.assign(size_t(kv_heads) * capacity * dim, 0);
    cache->v.assign(size_t(kv_heads) * capacity * dim, 0);
    rknpu2_matmul_open::detail::retain_domain(domain);
    return cache.release();
}

extern "C" void rk_npu_rk3562_kv_cache_free(rk_npu_rk3562_kv_cache* cache) { delete cache; }

extern "C" int rk_npu_rk3562_kv_cache_length(const rk_npu_rk3562_kv_cache* cache) {
    return cache ? cache->length : 0;
}

extern "C" int rk_npu_rk3562_kv_cache_capacity(const rk_npu_rk3562_kv_cache* cache) {
    return cache ? cache->capacity : 0;
}

extern "C" int rk_npu_rk3562_kv_cache_reserve(rk_npu_rk3562_kv_cache* cache, int capacity) {
    if (!cache || capacity <= 0) return RK_NPU_ERR_PARAM;
    if (capacity <= cache->capacity) return RK_NPU_OK;
    const size_t span = cache->head_span();
    std::vector<uint16_t> k(size_t(cache->kv_heads) * capacity * cache->dim, 0);
    std::vector<uint16_t> v(k.size(), 0);
    for (int h = 0; h < cache->kv_heads; ++h) {
        std::copy_n(cache->k.data() + size_t(h) * span, size_t(cache->length) * cache->dim,
                    k.data() + size_t(h) * capacity * cache->dim);
        std::copy_n(cache->v.data() + size_t(h) * span, size_t(cache->length) * cache->dim,
                    v.data() + size_t(h) * capacity * cache->dim);
    }
    cache->k.swap(k);
    cache->v.swap(v);
    cache->capacity = capacity;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_kv_cache_load(
    rk_npu_rk3562_kv_cache* cache, int tokens, const uint16_t* K, const uint16_t* V) {
    if (!cache || !K || !V || tokens < 0 || tokens > cache->capacity) return RK_NPU_ERR_PARAM;
    const size_t row = size_t(cache->dim);
    for (int h = 0; h < cache->kv_heads; ++h) {
        std::copy_n(K + size_t(h) * tokens * row, size_t(tokens) * row,
                    cache->k.data() + size_t(h) * cache->head_span());
        std::copy_n(V + size_t(h) * tokens * row, size_t(tokens) * row,
                    cache->v.data() + size_t(h) * cache->head_span());
    }
    cache->length = tokens;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_kv_cache_append(
    rk_npu_rk3562_kv_cache* cache, int tokens, const uint16_t* K, const uint16_t* V) {
    if (!cache || !K || !V || tokens < 0 || cache->length + tokens > cache->capacity)
        return RK_NPU_ERR_PARAM;
    const size_t row = size_t(cache->dim);
    for (int h = 0; h < cache->kv_heads; ++h) {
        std::copy_n(K + size_t(h) * tokens * row, size_t(tokens) * row,
                    cache->k.data() + size_t(h) * cache->head_span() +
                        size_t(cache->length) * row);
        std::copy_n(V + size_t(h) * tokens * row, size_t(tokens) * row,
                    cache->v.data() + size_t(h) * cache->head_span() +
                        size_t(cache->length) * row);
    }
    cache->length += tokens;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_kv_cache_truncate(rk_npu_rk3562_kv_cache* cache, int length) {
    if (!cache || length < 0) return RK_NPU_ERR_PARAM;
    cache->length = std::min(cache->length, length);
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_attention_cached_f16(
    rk_npu_rk3562_kv_cache* cache, int query_heads, int queries, const uint16_t* Q,
    float scale, int causal_offset, const uint8_t* mask, float* output) {
    if (!cache || !Q || !output || cache->length <= 0) return RK_NPU_ERR_PARAM;
    const size_t row = size_t(cache->dim);
    std::vector<uint16_t> k(size_t(cache->kv_heads) * cache->length * row);
    std::vector<uint16_t> v(k.size());
    for (int h = 0; h < cache->kv_heads; ++h) {
        std::copy_n(cache->k.data() + size_t(h) * cache->head_span(),
                    size_t(cache->length) * row, k.data() + size_t(h) * cache->length * row);
        std::copy_n(cache->v.data() + size_t(h) * cache->head_span(),
                    size_t(cache->length) * row, v.data() + size_t(h) * cache->length * row);
    }
    return rk_npu_rk3562_attention_f16(cache->domain, query_heads, cache->kv_heads,
                                       queries, cache->length, cache->dim, Q, k.data(),
                                       v.data(), scale, causal_offset, mask, output);
}

extern "C" int rk_npu_rk3562_kv_cache_append_run(
    rk_npu_rk3562_kv_cache* cache, int query_heads, int queries, const uint16_t* Q,
    int tokens, const uint16_t* K, const uint16_t* V, float scale, int causal_offset,
    const uint8_t* mask, float* output) {
    const int rc = rk_npu_rk3562_kv_cache_append(cache, tokens, K, V);
    if (rc) return rc;
    return rk_npu_rk3562_attention_cached_f16(cache, query_heads, queries, Q, scale,
                                              causal_offset, mask, output);
}
