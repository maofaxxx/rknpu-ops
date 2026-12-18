/* RK3576 scalar-gated DeltaNet recurrence.
 *
 * The state products use the RK3576 FP16 GEMM; decay, beta gating and the
 * rank-1 state update stay on the host.  The API matches the RK3562 simple
 * GDN entry points so existing callers can switch backends.
 */
#include "rk_npu_rk3562.h"
#include "rk_npu_rk3576.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

struct GdnShape {
    size_t qk, vo, gates, state;
};

bool shape_for(const rk_npu_rk3562_gdn_config* config, GdnShape& shape) {
    if (!config || config->tokens <= 0 || config->key_heads <= 0 ||
        config->value_heads <= 0 || config->value_heads % config->key_heads ||
        config->key_dim <= 0 || config->value_dim <= 0 ||
        (config->precision != RK_NPU_GDN_TF32 &&
         config->precision != RK_NPU_GDN_COMPENSATED_TF32) ||
        (config->head_mapping != RK_NPU_GDN_HEAD_GROUPED &&
         config->head_mapping != RK_NPU_GDN_HEAD_INTERLEAVED))
        return false;
    constexpr uint64_t limit = PTRDIFF_MAX / sizeof(float);
    const uint64_t qk = uint64_t(config->key_heads) * config->key_dim;
    const uint64_t vo = uint64_t(config->value_heads) * config->value_dim;
    if (qk > limit / config->tokens || vo > limit / config->tokens ||
        vo > limit / config->key_dim || vo > limit / 2 ||
        uint64_t(config->value_heads) * config->key_dim > limit / 2)
        return false;
    shape = {size_t(qk), size_t(vo), size_t(config->value_heads),
             size_t(vo) * config->key_dim};
    return true;
}

bool finite_values(const float* values, size_t count) {
    return std::all_of(values, values + count, [](float v) { return std::isfinite(v); });
}

/* Products[head][value_dim][2] = state[head] @ [key, query]. */
int state_products(rk_npu_iommu_domain* domain, const rk_npu_rk3562_gdn_config& cfg,
                   const std::vector<float>& state, const std::vector<float>& vectors,
                   std::vector<float>& products) {
    const int VH = cfg.value_heads, D = cfg.value_dim, K = cfg.key_dim;
    const size_t state_span = size_t(D) * K;
    const size_t vec_span = size_t(K) * 2;
    const size_t prod_span = size_t(D) * 2;
    std::vector<uint16_t> a16(state_span), b16(vec_span);
    std::vector<uint16_t> ah(state_span), al(state_span);
    std::vector<uint16_t> bh(vec_span), bl(vec_span);
    std::vector<float> hi(state_span), lo(state_span);
    const bool compensated = cfg.precision == RK_NPU_GDN_COMPENSATED_TF32;

    for (int h = 0; h < VH; ++h) {
        const float* a = state.data() + size_t(h) * state_span;
        const float* b = vectors.data() + size_t(h) * vec_span;
        float* c = products.data() + size_t(h) * prod_span;
        if (!compensated) {
            for (size_t i = 0; i < state_span; ++i) a16[i] = float_to_half(a[i]);
            for (size_t i = 0; i < vec_span; ++i) b16[i] = float_to_half(b[i]);
            const int rc = rk_npu_rk3576_f16f16f32(domain, D, 2, K,
                                                  a16.data(), b16.data(), c);
            if (rc) return rc;
        } else {
            for (size_t i = 0; i < state_span; ++i) {
                ah[i] = float_to_half(a[i]);
                hi[i] = half_to_float(ah[i]);
                lo[i] = a[i] - hi[i];
                al[i] = float_to_half(lo[i]);
            }
            for (size_t i = 0; i < vec_span; ++i) {
                bh[i] = float_to_half(b[i]);
                hi[i] = half_to_float(bh[i]);
                lo[i] = b[i] - hi[i];
                bl[i] = float_to_half(lo[i]);
            }
            std::vector<float> part(prod_span), corr(prod_span);
            int rc = rk_npu_rk3576_f16f16f32(domain, D, 2, K, ah.data(), bh.data(), c);
            if (rc) return rc;
            rc = rk_npu_rk3576_f16f16f32(domain, D, 2, K, ah.data(), bl.data(), part.data());
            if (rc) return rc;
            for (size_t i = 0; i < prod_span; ++i) c[i] += part[i];
            rc = rk_npu_rk3576_f16f16f32(domain, D, 2, K, al.data(), bh.data(), corr.data());
            if (rc) return rc;
            for (size_t i = 0; i < prod_span; ++i) c[i] += corr[i];
        }
    }
    return RK_NPU_OK;
}

}  // namespace

extern "C" int rk_npu_rk3562_gdn(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_gdn_config* config,
    const float* q, const float* k, const float* v, const float* g, const float* beta,
    const float* initial_state, float* output, float* final_state) try {
    GdnShape shape{};
    if (!domain || !shape_for(config, shape) || !q || !k || !v || !g || !beta ||
        !output || !final_state)
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    const auto& cfg = *config;
    if (!finite_values(q, shape.qk * cfg.tokens) ||
        !finite_values(k, shape.qk * cfg.tokens) ||
        !finite_values(v, shape.vo * cfg.tokens) ||
        (initial_state && !finite_values(initial_state, shape.state)))
        return RK_NPU_ERR_PARAM;
    for (size_t i = 0; i < shape.gates * cfg.tokens; ++i)
        if (!(g[i] <= 0.0f) || !(beta[i] >= 0.0f && beta[i] <= 1.0f))
            return RK_NPU_ERR_PARAM;

    std::vector<float> state(shape.state, 0.0f);
    if (initial_state) std::copy_n(initial_state, state.size(), state.data());
    std::vector<float> vectors(size_t(cfg.value_heads) * cfg.key_dim * 2);
    std::vector<float> products(shape.vo * 2), cross(cfg.value_heads);
    const size_t head_state = size_t(cfg.value_dim) * cfg.key_dim;
    const float inv_dim = 1.0f / std::sqrt(float(cfg.key_dim));

    for (int t = 0; t < cfg.tokens; ++t) {
        for (int head = 0; head < cfg.value_heads; ++head) {
            const int key_head = cfg.head_mapping == RK_NPU_GDN_HEAD_GROUPED
                ? head / (cfg.value_heads / cfg.key_heads)
                : head % cfg.key_heads;
            const auto* query = q + size_t(t) * shape.qk + size_t(key_head) * cfg.key_dim;
            const auto* key = k + size_t(t) * shape.qk + size_t(key_head) * cfg.key_dim;
            auto* packed = vectors.data() + size_t(head) * cfg.key_dim * 2;
            float qk = 0;
            for (int d = 0; d < cfg.key_dim; ++d) {
                packed[2 * d] = key[d];
                packed[2 * d + 1] = query[d];
                qk += key[d] * query[d];
            }
            cross[head] = qk;
            const float decay = std::exp(g[size_t(t) * shape.gates + head]);
            auto* block = state.data() + size_t(head) * head_state;
            for (size_t i = 0; i < head_state; ++i) block[i] *= decay;
        }

        const int rc = state_products(domain, cfg, state, vectors, products);
        if (rc) return rc;
        if (!finite_values(products.data(), products.size())) return RK_NPU_ERR_PARAM;

        for (int head = 0; head < cfg.value_heads; ++head) {
            const float gain = beta[size_t(t) * shape.gates + head];
            const float* key = vectors.data() + size_t(head) * cfg.key_dim * 2;
            for (int channel = 0; channel < cfg.value_dim; ++channel) {
                const size_t scalar = size_t(head) * cfg.value_dim + channel;
                const size_t index = size_t(t) * shape.vo + scalar;
                const float delta = gain * (v[index] - products[2 * scalar]);
                output[index] = (products[2 * scalar + 1] + delta * cross[head]) * inv_dim;
                if (!std::isfinite(output[index])) return RK_NPU_ERR_PARAM;
                float* row = state.data() + scalar * cfg.key_dim;
                for (int d = 0; d < cfg.key_dim; ++d) row[d] += delta * key[2 * d];
            }
        }
        if (!finite_values(state.data(), state.size())) return RK_NPU_ERR_PARAM;
    }
    std::copy(state.begin(), state.end(), final_state);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_gdn_projected(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_gdn_config* config,
    const float* projected, size_t stride, const float* weights, const float* history,
    const float* g, const float* beta, const float* initial_state, float* output,
    float* final_state, float* final_history) try {
    GdnShape shape{};
    constexpr uint64_t limit = PTRDIFF_MAX / sizeof(float);
    if (!domain || !shape_for(config, shape) || !projected || !weights || !history ||
        !g || !beta || !output || !final_state || !final_history ||
        shape.qk > (limit - shape.vo) / 2)
        return RK_NPU_ERR_PARAM;
    const auto& cfg = *config;
    const size_t channels = 2 * shape.qk + shape.vo;
    if (stride < channels ||
        (cfg.tokens > 1 && stride > (limit - channels) / (cfg.tokens - 1)) ||
        channels > limit / 4 || !finite_values(weights, channels * 4) ||
        !finite_values(history, channels * 3))
        return RK_NPU_ERR_PARAM;

    std::vector<float> q(shape.qk * cfg.tokens), k(q.size()), v(shape.vo * cfg.tokens);
    std::vector<float> conv(channels), updated_history(channels * 3);
    for (int t = 0; t < cfg.tokens; ++t) {
        if (!finite_values(projected + size_t(t) * stride, channels))
            return RK_NPU_ERR_PARAM;
        for (size_t channel = 0; channel < channels; ++channel) {
            float sum = 0;
            for (int tap = 0; tap < 4; ++tap) {
                const int64_t token = int64_t(t) + tap - 3;
                const float x = token < 0
                    ? history[3 * channel + (token + 3)]
                    : projected[size_t(token) * stride + channel];
                sum += weights[4 * channel + tap] * x;
            }
            if (!std::isfinite(sum)) return RK_NPU_ERR_PARAM;
            conv[channel] = sum / (1.0f + std::exp(-sum));
        }
        for (int head = 0; head < cfg.key_heads; ++head) {
            const size_t offset = size_t(head) * cfg.key_dim;
            float* destinations[] = {q.data() + size_t(t) * shape.qk + offset,
                                     k.data() + size_t(t) * shape.qk + offset};
            for (int kind = 0; kind < 2; ++kind) {
                const float* from = conv.data() + offset + kind * shape.qk;
                double sq = 0;
                for (int d = 0; d < cfg.key_dim; ++d) sq += double(from[d]) * from[d];
                const float factor = float(1.0 / std::sqrt(sq + 1e-6));
                for (int d = 0; d < cfg.key_dim; ++d)
                    destinations[kind][d] = from[d] * factor;
            }
        }
        std::copy_n(conv.data() + 2 * shape.qk, shape.vo,
                    v.data() + size_t(t) * shape.vo);
    }
    for (size_t c = 0; c < channels; ++c)
        for (int h = 0; h < 3; ++h) {
            const int t = cfg.tokens - 3 + h;
            updated_history[3 * c + h] = t < 0
                ? history[3 * c + (t + 3)]
                : projected[size_t(t) * stride + c];
        }

    const int rc = rk_npu_rk3562_gdn(domain, config, q.data(), k.data(), v.data(),
                                     g, beta, initial_state, output, final_state);
    if (rc != RK_NPU_OK) return rc;
    std::copy(updated_history.begin(), updated_history.end(), final_history);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}
