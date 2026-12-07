#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_ops.h"
#include <cstring>
#include "rk_npu_rk3562_packed_kv.h"
#include "rk_npu_rk3562_gemm.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#define RK_NPU_ATTENTION_NEON 1
#endif

struct rk_npu_rk3562_mla_weights {
    rk_npu_iommu_domain* domain;
    std::vector<uint16_t> host;
    rk_npu_rk3562_packed_b* expanded[16]{};
    rk_npu_rk3562_packed_b* query[16]{};
    rk_npu_rk3562_packed_b* value[16]{};
    bool expanded_ready = false;
    bool absorbed_ready = false;
    std::mutex mutex;

    rk_npu_rk3562_mla_weights(rk_npu_iommu_domain* owner, const uint16_t* kv_b)
        : domain(owner), host(kv_b, kv_b + 16 * 2 * 128 * 512) {
        rknpu2_matmul_open::detail::retain_domain(owner);
    }
    ~rk_npu_rk3562_mla_weights() {
        for (auto*& handle : expanded)
            if (handle) rk_npu_rk3562_packed_b_free(handle);
        for (auto*& handle : query)
            if (handle) rk_npu_rk3562_packed_b_free(handle);
        for (auto*& handle : value)
            if (handle) rk_npu_rk3562_packed_b_free(handle);
        rknpu2_matmul_open::detail::release_domain(domain);
    }
};

namespace {

using rknpu2_matmul_open::rk3562::KvTile;
using rknpu2_matmul_open::rk3562::PackedKv;
using rknpu2_matmul_open::rk3562::PackedGemmWorkspace;
using rknpu2_matmul_open::rk3562::ResidentAttentionChain;

#if defined(RK_NPU_ATTENTION_NEON)
/* Range reduction x = n*ln2 + r, |r| <= ln2/2, degree-7 Taylor polynomial.
 * Only used for post-max softmax scores in [-80, 0], where the relative
 * error is below 1e-6; probabilities are rounded to FP16 afterwards. */
inline float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-80.0f));
    float32x4_t fx = vaddq_f32(vmulq_n_f32(x, 1.4426950408889634f), vdupq_n_f32(0.5f));
    int32x4_t ni = vcvtq_s32_f32(fx);
    float32x4_t nf = vcvtq_f32_s32(ni);
    nf = vsubq_f32(nf, vbslq_f32(vcltq_f32(fx, nf), vdupq_n_f32(1.0f), vdupq_n_f32(0.0f)));
    ni = vcvtq_s32_f32(nf);
    float32x4_t r = vsubq_f32(x, vmulq_n_f32(nf, 0.693145751953125f));
    r = vsubq_f32(r, vmulq_n_f32(nf, 1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vaddq_f32(vdupq_n_f32(1.0f / 720.0f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(1.0f / 120.0f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(1.0f / 24.0f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(1.0f / 6.0f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(0.5f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(r, p));
    p = vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(r, p));
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}
#endif


std::shared_ptr<ResidentAttentionChain> shared_dpu_chain(rk_npu_iommu_domain* domain) {
    static std::mutex map_mutex;
    static std::unordered_map<rk_npu_ctx*, std::weak_ptr<ResidentAttentionChain>> chains;
    std::lock_guard<std::mutex> lock(map_mutex);
    auto& weak = chains[domain->ctx];
    auto sp = weak.lock();
    if (!sp) {
        sp = std::make_shared<ResidentAttentionChain>();
        weak = sp;
    }
    return sp;
}

struct AttentionScratch {
    PackedGemmWorkspace qk, pv;
    std::shared_ptr<ResidentAttentionChain> dpu_chain;
    std::vector<uint16_t> probs;
    std::vector<uint16_t> grouped_q;
    std::vector<uint8_t> grouped_mask;
    std::vector<float> scores;
    std::vector<float> grouped_output;
};

// Experimental LUT stage; max/mask preparation and normalization remain on
// CPU. Keep this opt-in until a fully resident stable-softmax chain is ready.
int lut_softmax(rk_npu_iommu_domain* domain, std::vector<float>& scores,
                std::vector<uint16_t>& probabilities, int rows, int keys) {
    const size_t count = size_t(rows) * keys;
    const size_t padded = (count + 511) / 512 * 512;
    if (padded > size_t(4094) * 512) return RK_NPU_ERR_PARAM;
    struct DeviceBuffers {
        rk_npu_ctx* ctx;
        rk_npu_mem input{}, output{};
        ~DeviceBuffers() {
            if (output.handle) rk_npu_mem_free(ctx, &output);
            if (input.handle) rk_npu_mem_free(ctx, &input);
        }
    } buffers{domain->ctx};
    int rc = rk_npu_mem_alloc(domain, padded * 2, RK_NPU_MEM_DATA_DEFAULT, &buffers.input);
    if (!rc) rc = rk_npu_mem_alloc(domain, padded * 2, RK_NPU_MEM_DATA_DEFAULT, &buffers.output);
    if (rc) return rc;
    auto* input = static_cast<uint16_t*>(buffers.input.vaddr);
    std::fill_n(input, padded, rknpu2_matmul_open::bits::float_to_half(-16.f));
    for (size_t i = 0; i < count; ++i)
        input[i] = rknpu2_matmul_open::bits::float_to_half(std::max(-16.f, scores[i]));
    rc = rk_npu_mem_sync(domain->ctx, &buffers.input, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_rk3562_lut_exp_f16_chain(domain, int(padded), &buffers.input, &buffers.output);
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &buffers.output, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* output = static_cast<const uint16_t*>(buffers.output.vaddr);
    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * keys;
        float sum = 0;
        for (int k = 0; k < keys; ++k) {
            const size_t i = base + k;
            // -infinity denotes a masked position. Preserve exact zero and
            // avoid assigning the LUT floor to clipped tails.
            scores[i] = scores[i] < -16.f ? std::exp(scores[i]) :
                std::max(0.f, (rknpu2_matmul_open::bits::half_to_float(output[i]) - 16.f) / 32640.f);
            sum += scores[i];
        }
        for (int k = 0; k < keys; ++k)
            probabilities[base + k] = rknpu2_matmul_open::bits::float_to_half(
                sum > 0 ? scores[base + k] / sum : 0.f);
    }
    return RK_NPU_OK;
}

bool finite_half(const uint16_t* data, size_t count) {
    return std::all_of(data, data + count, [](uint16_t value) {
        return (value & 0x7c00u) != 0x7c00u;
    });
}

int build_mla_expanded(const rk_npu_rk3562_mla_weights* weights) {
    auto* w = const_cast<rk_npu_rk3562_mla_weights*>(weights);
    std::lock_guard<std::mutex> lock(w->mutex);
    if (w->expanded_ready) return RK_NPU_OK;
    constexpr int Heads = 16, Content = 128, Latent = 512, Cols = 2 * Content;
    std::vector<uint16_t> transposed(size_t(Latent) * Cols);
    int rc = RK_NPU_OK;
    for (int h = 0; h < Heads && rc == RK_NPU_OK; ++h) {
        for (int col = 0; col < Cols; ++col)
            for (int channel = 0; channel < Latent; ++channel)
                transposed[size_t(channel) * Cols + col] =
                    w->host[(size_t(h) * Cols + col) * Latent + channel];
        auto* handle = rk_npu_rk3562_packed_b_create(w->domain, Cols, Latent);
        if (!handle) {
            rc = RK_NPU_ERR_NOMEM;
            break;
        }
        rc = rk_npu_rk3562_packed_b_upload(handle, transposed.data());
        if (rc != RK_NPU_OK) {
            rk_npu_rk3562_packed_b_free(handle);
            break;
        }
        w->expanded[h] = handle;
    }
    if (rc != RK_NPU_OK) {
        for (auto*& handle : w->expanded) {
            if (handle) rk_npu_rk3562_packed_b_free(handle);
            handle = nullptr;
        }
        return rc;
    }
    w->expanded_ready = true;
    return RK_NPU_OK;
}

int build_mla_absorbed(const rk_npu_rk3562_mla_weights* weights) {
    auto* w = const_cast<rk_npu_rk3562_mla_weights*>(weights);
    std::lock_guard<std::mutex> lock(w->mutex);
    if (w->absorbed_ready) return RK_NPU_OK;
    constexpr int Heads = 16, Content = 128, Latent = 512, Cols = 2 * Content;
    std::vector<uint16_t> transposed(size_t(Latent) * Content);
    int rc = RK_NPU_OK;
    for (int h = 0; h < Heads && rc == RK_NPU_OK; ++h) {
        auto* query = rk_npu_rk3562_packed_b_create(w->domain, Latent, Content);
        if (!query) {
            rc = RK_NPU_ERR_NOMEM;
            break;
        }
        rc = rk_npu_rk3562_packed_b_upload(
            query, w->host.data() + size_t(h) * Cols * Latent);
        if (rc != RK_NPU_OK) {
            rk_npu_rk3562_packed_b_free(query);
            break;
        }
        for (int d = 0; d < Content; ++d)
            for (int channel = 0; channel < Latent; ++channel)
                transposed[size_t(channel) * Content + d] =
                    w->host[(size_t(h) * Cols + Content + d) * Latent + channel];
        auto* value = rk_npu_rk3562_packed_b_create(w->domain, Content, Latent);
        if (!value) {
            rk_npu_rk3562_packed_b_free(query);
            rc = RK_NPU_ERR_NOMEM;
            break;
        }
        rc = rk_npu_rk3562_packed_b_upload(value, transposed.data());
        if (rc != RK_NPU_OK) {
            rk_npu_rk3562_packed_b_free(query);
            rk_npu_rk3562_packed_b_free(value);
            break;
        }
        w->query[h] = query;
        w->value[h] = value;
    }
    if (rc != RK_NPU_OK) {
        for (int h = 0; h < Heads; ++h) {
            if (w->query[h]) rk_npu_rk3562_packed_b_free(w->query[h]);
            if (w->value[h]) rk_npu_rk3562_packed_b_free(w->value[h]);
            w->query[h] = nullptr;
            w->value[h] = nullptr;
        }
        return rc;
    }
    w->absorbed_ready = true;
    return RK_NPU_OK;
}


bool mask_allows(const uint8_t* mask, const rk_npu_rk3562_attention_mask* layout,
                 size_t head, int t, int s, int queries, int keys) {
    if (!mask) return true;
    size_t offset;
    if (!layout) {
        offset = size_t(t) * keys + s;
    } else {
        const size_t qs = layout->query_stride ? layout->query_stride : size_t(keys);
        const size_t ks = layout->key_stride ? layout->key_stride : 1;
        const size_t hs = layout->head_stride ? layout->head_stride : size_t(queries) * keys;
        offset = (layout->head_broadcast ? 0 : head * hs) +
                 size_t(t) * qs + size_t(s) * ks;
    }
    return mask[offset] != 0;
}

int attention(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys, int dim, int value_dim,
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float scale, int causal_offset,
    const uint8_t* mask, float* output, const PackedKv* packed_key = nullptr,
    const PackedKv* packed_value = nullptr, int first_head = 0,
    AttentionScratch* scratch = nullptr,
    const rk_npu_rk3562_attention_mask* mask_layout = nullptr) {
    const bool resident = packed_key && packed_value;
    if (query_heads <= 0 || kv_heads <= 0 || query_heads % kv_heads || queries <= 0 ||
        keys <= 0 || dim <= 0 || value_dim <= 0 || !domain || !q || (!resident && (!k || !v)) || !output ||
        !std::isfinite(scale) || scale < 0 || causal_offset < -1)
        return RK_NPU_ERR_PARAM;
    if (uint64_t(query_heads) * queries > PTRDIFF_MAX / sizeof(*output) / std::max(dim, value_dim) ||
        uint64_t(kv_heads) * keys > PTRDIFF_MAX / sizeof(*k) / std::max(dim, value_dim) ||
        uint64_t(queries) * keys > PTRDIFF_MAX / sizeof(float))
        return RK_NPU_ERR_PARAM;
    const size_t head_q = size_t(queries) * dim;
    const size_t head_k = size_t(keys) * dim;
    const size_t head_v = size_t(keys) * value_dim;
    if (!finite_half(q, head_q * query_heads) || (!resident && (!finite_half(k, head_k * kv_heads) ||
        !finite_half(v, head_v * kv_heads))))
        return RK_NPU_ERR_PARAM;
    if (scale == 0) scale = 1.0f / std::sqrt(float(dim));

    // Optional wall-clock breakdown for end-to-end CPU/DPU accounting. These
    // intervals intentionally include each operator's staging, cache sync,
    // submit/wait and host-side conversion; kernel-only timing would hide the
    // cost of crossing between CPU and DPU.
    static const bool profile = std::getenv("OPEN_RKNPU2_ATTENTION_PROFILE") != nullptr;
    enum class SoftmaxRoute { Cpu, LutHybrid, DpuResident };
    static const SoftmaxRoute softmax_route = [] {
        const char* value = std::getenv("OPEN_RKNPU2_RK3562_SOFTMAX");
        if (value && std::strcmp(value, "dpu") == 0) return SoftmaxRoute::DpuResident;
        if (value && std::strcmp(value, "lut") == 0) return SoftmaxRoute::LutHybrid;
        return SoftmaxRoute::Cpu;
    }();
    const bool use_lut = (softmax_route == SoftmaxRoute::LutHybrid);
    const bool use_dpu_chain =
        (softmax_route == SoftmaxRoute::DpuResident) && resident &&
        keys <= 4096 && size_t(dim) <= packed_key->tile_k();
    using ProfileClock = std::chrono::steady_clock;
    const auto profile_start = profile ? ProfileClock::now() : ProfileClock::time_point{};
    uint64_t pack_ns = 0, qk_ns = 0, softmax_ns = 0, pv_ns = 0, unpack_ns = 0;

    AttentionScratch local;
    auto& buffers = scratch ? *scratch : local;
    auto& probs = buffers.probs;
    auto& scores = buffers.scores;
    const int heads_per_group = query_heads / kv_heads;
    const size_t grouped_queries = size_t(heads_per_group) * queries;
    if (grouped_queries > size_t(std::numeric_limits<int>::max()) ||
        grouped_queries > PTRDIFF_MAX / size_t(dim) / sizeof(uint16_t) ||
        grouped_queries > PTRDIFF_MAX / size_t(value_dim) / sizeof(float) ||
        grouped_queries > PTRDIFF_MAX / size_t(keys) / sizeof(float))
        return RK_NPU_ERR_PARAM;
    buffers.grouped_q.resize(grouped_queries * dim);
    probs.resize(grouped_queries * keys);
    scores.resize(probs.size());
    buffers.grouped_output.resize(grouped_queries * value_dim);

    for (int group = 0; group < kv_heads; ++group) {
        const auto* value = resident ? nullptr : v + size_t(group) * head_v;
        const auto* key = resident ? nullptr : k + size_t(group) * head_k;

        // All query heads in a GQA group share the same K/V head. Pack their
        // rows together so QK and PV each need one matrix invocation per KV
        // group instead of one invocation per query head.
        auto stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
        if (use_dpu_chain) {
            for (int h = 0; h < heads_per_group; ++h) {
                const size_t head = size_t(group * heads_per_group + h);
                const uint16_t* src_q = q + head * head_q;
                uint16_t* dst_q = buffers.grouped_q.data() + size_t(h) * head_q;
                for (size_t i = 0; i < head_q; ++i)
                    dst_q[i] = rknpu2_matmul_open::bits::float_to_half(
                        rknpu2_matmul_open::bits::half_to_float(src_q[i]) * scale);
            }
            const bool has_causal_mask = (causal_offset >= 0 && int64_t(causal_offset) + queries - 1 < keys - 1) ||
                                         (causal_offset >= 0 && int64_t(causal_offset) < keys - 1);
            const bool has_mask = (mask != nullptr) || has_causal_mask;
            if (has_mask) {
                buffers.grouped_mask.resize(grouped_queries * keys);
                if (!mask) {
                    // Causal-only mask is identical across all heads in the GQA group.
                    for (int t = 0; t < queries; ++t) {
                        uint8_t* mrow = buffers.grouped_mask.data() + size_t(t) * keys;
                        const int64_t allow = std::min<int64_t>(keys, int64_t(causal_offset) + t + 1);
                        const size_t ok_n = allow > 0 ? size_t(allow) : 0;
                        if (ok_n > 0) std::memset(mrow, 1, ok_n);
                        if (ok_n < size_t(keys)) std::memset(mrow + ok_n, 0, size_t(keys) - ok_n);
                    }
                    const size_t head_bytes = size_t(queries) * keys;
                    for (int h = 1; h < heads_per_group; ++h)
                        std::memcpy(buffers.grouped_mask.data() + size_t(h) * head_bytes,
                                    buffers.grouped_mask.data(), head_bytes);
                } else {
                    for (int h = 0; h < heads_per_group; ++h) {
                        const size_t head = size_t(group * heads_per_group + h);
                        for (int t = 0; t < queries; ++t) {
                            uint8_t* mrow = buffers.grouped_mask.data() + (size_t(h) * queries + t) * keys;
                            for (int s = 0; s < keys; ++s) {
                                const bool ok = !(causal_offset >= 0 && s > int64_t(causal_offset) + t) &&
                                                mask_allows(mask, mask_layout, head, t, s, queries, keys);
                                mrow[s] = ok ? 1 : 0;
                            }
                        }
                    }
                }
            }
            if (profile) pack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                ProfileClock::now() - stage).count();
            stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
            if (!buffers.dpu_chain) buffers.dpu_chain = shared_dpu_chain(domain);
            int rc = buffers.dpu_chain->run(
                domain, int(grouped_queries), keys, dim, value_dim,
                buffers.grouped_q.data(), *packed_key, *packed_value, first_head + group,
                has_mask ? buffers.grouped_mask.data() : nullptr, buffers.grouped_output.data());
            if (rc != RK_NPU_OK) return rc;
            if (profile) softmax_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                ProfileClock::now() - stage).count();
            stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
            for (int h = 0; h < heads_per_group; ++h) {
                const size_t head = size_t(group * heads_per_group + h);
                for (int t = 0; t < queries; ++t)
                    std::copy_n(buffers.grouped_output.data() + (size_t(h) * queries + t) * value_dim,
                                value_dim, output + (head * queries + t) * value_dim);
            }
            if (profile) unpack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                ProfileClock::now() - stage).count();
            continue;
        }
        for (int h = 0; h < heads_per_group; ++h) {
            const size_t head = size_t(group * heads_per_group + h);
            std::copy_n(q + head * head_q, head_q,
                        buffers.grouped_q.data() + size_t(h) * head_q);
        }
        if (profile) pack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - stage).count();
        stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
        int rc = resident ? buffers.qk.run(domain, int(grouped_queries), keys, dim,
            buffers.grouped_q.data(), *packed_key, first_head + group, scores.data()) :
            rknpu2_matmul_open::rk3562::f16f16f32_transpose_b(
                domain, int(grouped_queries), keys, dim, buffers.grouped_q.data(), key, scores.data());
        if (rc != RK_NPU_OK) return rc;
        if (profile) qk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - stage).count();
        stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
        for (int h = 0; h < heads_per_group; ++h) {
            const size_t head = size_t(group * heads_per_group + h);
            for (int t = 0; t < queries; ++t) {
                const size_t row_index = size_t(h) * queries + t;
                auto* row = scores.data() + row_index * keys;
                auto* probability = probs.data() + row_index * keys;
                float max_score = -std::numeric_limits<float>::infinity();
                for (int s = 0; s < keys; ++s) {
                    if ((causal_offset >= 0 && s > int64_t(causal_offset) + t) ||
                        (mask && !mask_allows(mask, mask_layout, head, t, s, queries, keys))) {
                        row[s] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    row[s] *= scale;
                    if (!std::isfinite(row[s])) return RK_NPU_ERR_PARAM;
                    max_score = std::max(max_score, row[s]);
                }
                if (!std::isfinite(max_score)) {
                    std::fill_n(probability, keys, uint16_t{0});
                    if (use_lut) std::fill_n(row, keys, -std::numeric_limits<float>::infinity());
                    continue;
                }
                if (use_lut) {
                    for (int s = 0; s < keys; ++s) row[s] -= max_score;
                    continue;
                }
                float total = 0;
                int s = 0;
#if defined(RK_NPU_ATTENTION_NEON)
                for (; s + 4 <= keys; s += 4) {
                    const float32x4_t shifted =
                        vsubq_f32(vld1q_f32(row + s), vdupq_n_f32(max_score));
                    const uint32x4_t dead = vcltq_f32(shifted, vdupq_n_f32(-1.0e30f));
                    float32x4_t value = exp4(shifted);
                    value = vbslq_f32(dead, vdupq_n_f32(0.0f), value);
                    vst1q_f32(row + s, value);
                    total += vaddvq_f32(value);
                }
#endif
                for (; s < keys; ++s) {
                    row[s] = std::exp(row[s] - max_score);
                    total += row[s];
                }
                for (int s = 0; s < keys; ++s)
                    probability[s] = rknpu2_matmul_open::bits::float_to_half(row[s] / total);
            }
        }
        if (use_lut) {
            rc = lut_softmax(domain, scores, probs, int(grouped_queries), keys);
            if (rc != RK_NPU_OK) return rc;
        }
        if (profile) softmax_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - stage).count();
        stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
        rc = resident ? buffers.pv.run(domain, int(grouped_queries), value_dim, keys,
            probs.data(), *packed_value, first_head + group, buffers.grouped_output.data()) :
            rk_npu_rk3562_f16f16f32(domain, int(grouped_queries), value_dim, keys, 1,
                                      probs.data(), value, buffers.grouped_output.data());
        if (rc != RK_NPU_OK) return rc;
        if (profile) pv_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - stage).count();
        stage = profile ? ProfileClock::now() : ProfileClock::time_point{};
        for (int h = 0; h < heads_per_group; ++h) {
            const size_t head = size_t(group * heads_per_group + h);
            for (int t = 0; t < queries; ++t)
                std::copy_n(buffers.grouped_output.data() + (size_t(h) * queries + t) * value_dim,
                            value_dim, output + (head * queries + t) * value_dim);
        }
        if (profile) unpack_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - stage).count();
    }
    if (profile) {
        const auto us = [](uint64_t ns) { return double(ns) / 1000.0; };
        const auto total = std::chrono::duration_cast<std::chrono::nanoseconds>(
            ProfileClock::now() - profile_start).count();
        std::fprintf(stderr,
            "attention_profile qh=%d kh=%d q=%d k=%d d=%d groups=%d softmax=%s "
            "pack_q_us=%.1f qk_submit_and_sync_us=%.1f softmax_us=%.1f "
            "pv_submit_and_sync_us=%.1f output_copy_us=%.1f total_us=%.1f\n",
            query_heads, kv_heads, queries, keys, dim, kv_heads,
            use_dpu_chain ? "dpu_resident_chain" : use_lut ? "lut_cpu_normalize" : "cpu", us(pack_ns),
            us(qk_ns), us(softmax_ns), us(pv_ns), us(unpack_ns), us(total));
    }
    return RK_NPU_OK;
}


int project_mla_kv(rk_npu_iommu_domain* domain, int head, int keys, const uint16_t* latent,
                   const uint16_t* rope, const uint16_t* weights, uint16_t* transposed,
                   uint16_t* projected, uint16_t* k, uint16_t* v,
                   const rk_npu_rk3562_mla_weights* packed = nullptr) {
    constexpr int Content = 128, Rope = 64, Latent = 512, QK = Content + Rope;
    int result;
    if (packed) {
        if (packed->domain != domain) return RK_NPU_ERR_PARAM;
        result = build_mla_expanded(packed);
        if (result != RK_NPU_OK) return result;
        result = rknpu2_matmul_open::rk3562::f16f16f16_packed_b(
            domain, keys, 2 * Content, Latent, latent, packed->expanded[head], projected);
    } else {
        for (int col = 0; col < 2 * Content; ++col)
            for (int channel = 0; channel < Latent; ++channel)
                transposed[channel * 2 * Content + col] =
                    weights[(head * 2 * Content + col) * Latent + channel];
        result = rk_npu_rk3562_f16f16f16(domain, keys, 2 * Content, Latent, 1,
            latent, transposed, RK_NPU_FUSE_NONE, nullptr, projected);
    }
    if (result != RK_NPU_OK) return result;
    if (!finite_half(projected, size_t(keys) * 2 * Content)) return RK_NPU_ERR_PARAM;
    for (int token = 0; token < keys; ++token) {
        const size_t t = token;
        std::copy_n(projected + t * 2 * Content, Content, k + t * QK);
        std::copy_n(rope + t * Rope, Rope, k + t * QK + Content);
        std::copy_n(projected + t * 2 * Content + Content, Content, v + t * Content);
    }
    return RK_NPU_OK;
}

void store_mla_head(int queries, int head, const float* gate, const float* head_output, float* output) {
    constexpr int Heads = 16, Content = 128;
    for (int token = 0; token < queries; ++token) {
        const size_t index = size_t(token) * Heads + head;
        const float gain = gate ? 1.0f / (1.0f + std::exp(-gate[index])) : 1.0f;
        for (int d = 0; d < Content; ++d)
            output[index * Content + d] = head_output[size_t(token) * Content + d] * gain;
    }
}
}  // namespace

extern "C" int rk_npu_rk3562_attention_f16(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys, int dim,
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float scale, int causal_offset,
    const uint8_t* mask, float* output) try {
    return attention(domain, query_heads, kv_heads, queries, keys, dim, dim,
                     q, k, v, scale, causal_offset, mask, output);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_attention_f16_ex(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys, int dim,
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float scale, int causal_offset,
    const uint8_t* mask, const rk_npu_rk3562_attention_mask* mask_layout,
    float* output) try {
    return attention(domain, query_heads, kv_heads, queries, keys, dim, dim,
                     q, k, v, scale, causal_offset, mask, output,
                     nullptr, nullptr, 0, nullptr, mask_layout);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_attention_f16_half(
    rk_npu_iommu_domain* domain, int query_heads, int kv_heads, int queries, int keys, int dim,
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float scale, int causal_offset,
    const uint8_t* mask, uint16_t* output) try {
    if (query_heads <= 0 || queries <= 0 || dim <= 0 || !output ||
        uint64_t(query_heads) * queries > PTRDIFF_MAX / sizeof(float) / dim)
        return RK_NPU_ERR_PARAM;
    std::vector<float> values(size_t(query_heads) * queries * dim);
    const int rc = attention(domain, query_heads, kv_heads, queries, keys, dim, dim,
                             q, k, v, scale, causal_offset, mask, values.data());
    if (rc != RK_NPU_OK) return rc;
    for (size_t i = 0; i < values.size(); ++i)
        output[i] = rknpu2_matmul_open::bits::float_to_half(values[i]);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

namespace {

int mla_expanded_impl(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const rk_npu_rk3562_mla_weights* packed_weights, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) {
    constexpr int Heads = 16, Content = 128, Rope = 64, Latent = 512;
    constexpr int QK = Content + Rope;
    if (!domain || queries <= 0 || keys <= 0 || !q || !latent || !rope_key ||
        (!kv_b && !packed_weights) || !output || causal_offset < -1 ||
        uint64_t(queries) * Heads * QK > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(keys) * Latent > PTRDIFF_MAX / sizeof(uint16_t))
        return RK_NPU_ERR_PARAM;
    if (!finite_half(q, size_t(queries) * Heads * QK) ||
        !finite_half(latent, size_t(keys) * Latent) ||
        !finite_half(rope_key, size_t(keys) * Rope) ||
        (!packed_weights && !finite_half(kv_b, Heads * 2 * Content * Latent)))
        return RK_NPU_ERR_PARAM;
    if (gate && !std::all_of(gate, gate + size_t(queries) * Heads,
                             [](float value) { return std::isfinite(value); }))
        return RK_NPU_ERR_PARAM;

    std::vector<uint16_t> transposed(packed_weights ? 0 : Latent * 2 * Content);
    std::vector<uint16_t> projected(size_t(keys) * 2 * Content);
    std::vector<uint16_t> head_q(size_t(queries) * QK), head_k(size_t(keys) * QK);
    std::vector<uint16_t> head_v(size_t(keys) * Content);
    std::vector<float> head_output(size_t(queries) * Content);
    for (int h = 0; h < Heads; ++h) {
        int rc = project_mla_kv(domain, h, keys, latent, rope_key, kv_b,
            transposed.data(), projected.data(), head_k.data(), head_v.data(),
            packed_weights);
        if (rc != RK_NPU_OK) return rc;
        for (int token = 0; token < queries; ++token)
            std::copy_n(q + (size_t(token) * Heads + h) * QK, QK, head_q.data() + size_t(token) * QK);
        rc = attention(domain, 1, 1, queries, keys, QK, Content, head_q.data(),
                       head_k.data(), head_v.data(), 0, causal_offset, mask, head_output.data());
        if (rc != RK_NPU_OK) return rc;
        store_mla_head(queries, h, gate, head_output.data(), output);
    }
    return RK_NPU_OK;
}

}  // namespace

extern "C" int rk_npu_rk3562_mla_expanded_f16(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const float* gate, int causal_offset, const uint8_t* mask, float* output) try {
    return mla_expanded_impl(domain, queries, keys, q, latent, rope_key, kv_b,
                             nullptr, gate, causal_offset, mask, output);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_mla_expanded_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* packed_weights, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) try {
    return mla_expanded_impl(domain, queries, keys, q, latent, rope_key, nullptr,
                             packed_weights, gate, causal_offset, mask, output);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

namespace {
int mla_absorbed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const float* gate, int causal_offset, const uint8_t* mask, float* output, const PackedKv* packed_key, const PackedKv* packed_value,
    AttentionScratch* scratch, const rk_npu_rk3562_mla_weights* packed_weights = nullptr) {
    const bool resident = packed_key && packed_value;
    constexpr int Heads = 16, Content = 128, Rope = 64, Latent = 512;
    constexpr int QK = Content + Rope, Absorbed = Latent + Rope;
    if (!domain || queries <= 0 || keys <= 0 || !q || (!resident && (!latent || !rope_key)) ||
        (!kv_b && !packed_weights) || !output || causal_offset < -1 ||
        uint64_t(queries) * Heads * QK > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(keys) * Absorbed > PTRDIFF_MAX / sizeof(uint16_t))
        return RK_NPU_ERR_PARAM;
    if (!finite_half(q, size_t(queries) * Heads * QK) || (!resident && (!finite_half(latent, size_t(keys) * Latent) ||
        !finite_half(rope_key, size_t(keys) * Rope) ||
        (!packed_weights && !finite_half(kv_b, Heads * 2 * Content * Latent)))))
        return RK_NPU_ERR_PARAM;
    if (gate && !std::all_of(gate, gate + size_t(queries) * Heads,
                             [](float value) { return std::isfinite(value); }))
        return RK_NPU_ERR_PARAM;
    if (packed_weights) {
        if (packed_weights->domain != domain) return RK_NPU_ERR_PARAM;
        const int rc = build_mla_absorbed(packed_weights);
        if (rc != RK_NPU_OK) return rc;
    }

    std::vector<uint16_t> key;
    std::vector<uint16_t> content_q(size_t(queries) * Content), query_proj(size_t(queries) * Latent);
    std::vector<uint16_t> absorbed_q(size_t(queries) * Absorbed), rounded_u(size_t(queries) * Latent);
    std::vector<uint16_t> transposed(packed_weights ? 0 : Latent * Content);
    std::vector<float> u(rounded_u.size()), head_output(size_t(queries) * Content);
    if (!resident) {
        key.resize(size_t(keys) * Absorbed);
        for (int s = 0; s < keys; ++s) {
            std::copy_n(latent + size_t(s) * Latent, Latent, key.data() + size_t(s) * Absorbed);
            std::copy_n(rope_key + size_t(s) * Rope, Rope, key.data() + size_t(s) * Absorbed + Latent);
        }
    }
    for (int h = 0; h < Heads; ++h) {
        const uint16_t* w_k = kv_b ? kv_b + h * 2 * Content * Latent : nullptr;
        const uint16_t* w_v = w_k ? w_k + Content * Latent : nullptr;
        for (int t = 0; t < queries; ++t)
            std::copy_n(q + (size_t(t) * Heads + h) * QK, Content, content_q.data() + size_t(t) * Content);
        int rc = packed_weights
            ? rknpu2_matmul_open::rk3562::f16f16f16_packed_b(
                  domain, queries, Latent, Content, content_q.data(),
                  packed_weights->query[h], query_proj.data())
            : rk_npu_rk3562_f16f16f16(domain, queries, Latent, Content, 1,
                                      content_q.data(), w_k, RK_NPU_FUSE_NONE, nullptr,
                                      query_proj.data());
        if (rc != RK_NPU_OK) return rc;
        for (int t = 0; t < queries; ++t) {
            std::copy_n(query_proj.data() + size_t(t) * Latent, Latent, absorbed_q.data() + size_t(t) * Absorbed);
            std::copy_n(q + (size_t(t) * Heads + h) * QK + Content, Rope,
                        absorbed_q.data() + size_t(t) * Absorbed + Latent);
        }
        rc = attention(domain, 1, 1, queries, keys, Absorbed, Latent, absorbed_q.data(),
                       key.data(), latent, 1.0f / std::sqrt(float(QK)), causal_offset, mask, u.data(),
                       packed_key, packed_value, 0, scratch);
        if (rc != RK_NPU_OK) return rc;
        std::transform(u.begin(), u.end(), rounded_u.begin(), rknpu2_matmul_open::bits::float_to_half);
        if (!finite_half(rounded_u.data(), rounded_u.size())) return RK_NPU_ERR_PARAM;
        if (packed_weights) {
            rc = rknpu2_matmul_open::rk3562::f16f16f32_packed_b(
                domain, queries, Content, Latent, rounded_u.data(),
                packed_weights->value[h], head_output.data());
        } else {
            for (int d = 0; d < Content; ++d)
                for (int k = 0; k < Latent; ++k)
                    transposed[k * Content + d] = w_v[d * Latent + k];
            rc = rk_npu_rk3562_f16f16f32(domain, queries, Content, Latent, 1,
                                         rounded_u.data(), transposed.data(), head_output.data());
        }
        if (rc != RK_NPU_OK) return rc;
        store_mla_head(queries, h, gate, head_output.data(), output);
    }
    return RK_NPU_OK;
}
}  // namespace

extern "C" int rk_npu_rk3562_mla_absorbed_f16(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key, const uint16_t* kv_b,
    const float* gate, int causal_offset, const uint8_t* mask, float* output) try {
    return mla_absorbed(domain, queries, keys, q, latent, rope_key, kv_b,
                        gate, causal_offset, mask, output, nullptr, nullptr, nullptr);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" rk_npu_rk3562_mla_weights* rk_npu_rk3562_mla_weights_create(
    rk_npu_iommu_domain* domain, const uint16_t* kv_b) try {
    if (!domain || !domain->ctx || !kv_b || !finite_half(kv_b, 16 * 2 * 128 * 512))
        return nullptr;
    return new (std::nothrow) rk_npu_rk3562_mla_weights(domain, kv_b);
} catch (const std::bad_alloc&) {
    return nullptr;
}

extern "C" void rk_npu_rk3562_mla_weights_free(rk_npu_rk3562_mla_weights* weights) {
    delete weights;
}

extern "C" int rk_npu_rk3562_mla_absorbed_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* packed_weights, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) try {
    return mla_absorbed(domain, queries, keys, q, latent, rope_key, nullptr,
                        gate, causal_offset, mask, output, nullptr, nullptr, nullptr,
                        packed_weights);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

namespace {

constexpr int MlaHeads = 16, MlaContent = 128, MlaRope = 64, MlaLatent = 512;
constexpr int MlaQK = MlaContent + MlaRope, MlaAbsorbed = MlaLatent + MlaRope;
constexpr size_t MlaWeights = MlaHeads * 2 * MlaContent * MlaLatent;

struct RetainedDomain {
    explicit RetainedDomain(rk_npu_iommu_domain* value) : domain(value) {
        rknpu2_matmul_open::detail::retain_domain(domain);
    }
    ~RetainedDomain() { rknpu2_matmul_open::detail::release_domain(domain); }
    RetainedDomain(const RetainedDomain&) = delete;
    RetainedDomain& operator=(const RetainedDomain&) = delete;
    rk_npu_iommu_domain* domain;
};

bool cache_size(int heads, int capacity, int dim) {
    return heads > 0 && capacity > 0 && dim > 0 &&
           uint64_t(heads) * capacity <= PTRDIFF_MAX / sizeof(uint16_t) / dim;
}

int update_packed_pair(PackedKv& key, PackedKv& value, int heads, int start, int tokens,
                       int key_dim, int value_dim, const uint16_t* k, const uint16_t* v) {
    for (int head = 0; head < heads; ++head) {
        key.write(head, start, tokens, k + size_t(head) * tokens * key_dim);
        value.write(head, start, tokens, v + size_t(head) * tokens * value_dim);
        int result = key.sync(head, start, tokens);
        if (result != RK_NPU_OK) return result;
        result = value.sync(head, start, tokens);
        if (result != RK_NPU_OK) return result;
    }
    return RK_NPU_OK;
}

}  // namespace

struct rk_npu_rk3562_kv_cache {
    rk_npu_rk3562_kv_cache(rk_npu_iommu_domain* domain, int capacity, int heads, int dim)
        : owner(domain), capacity(capacity), heads(heads), dim(dim), allocated(std::min(capacity, int(KvTile))) {}

    RetainedDomain owner;
    const int capacity, heads, dim;
    int allocated;
    int length = 0;
    bool poisoned = false;
    mutable std::mutex mutex;
    PackedKv key, value;
    AttentionScratch scratch;
};

struct rk_npu_rk3562_mla_cache {
    rk_npu_rk3562_mla_cache(rk_npu_iommu_domain* domain, int capacity, bool absorbed, const uint16_t* kv_b)
        : owner(domain), capacity(capacity), absorbed(absorbed), allocated(std::min(capacity, int(KvTile))),
          weights(kv_b, kv_b + MlaWeights) {}
    ~rk_npu_rk3562_mla_cache() {
        if (packed) rk_npu_rk3562_mla_weights_free(packed);
    }

    RetainedDomain owner;
    const int capacity;
    const bool absorbed;
    int allocated;
    int length = 0;
    bool poisoned = false;
    mutable std::mutex mutex;
    std::vector<uint16_t> weights;
    rk_npu_rk3562_mla_weights* packed = nullptr;
    PackedKv key, value;
    AttentionScratch scratch;
};

namespace {

template <typename Cache>
int cache_length(const Cache* cache) {
    if (!cache) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    return cache->length;
}

template <typename Cache>
int cache_capacity(const Cache* cache) {
    if (!cache) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    return cache->capacity;
}

template <typename Cache>
int cache_truncate(Cache* cache, int length) {
    if (!cache) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (cache->poisoned) return RK_NPU_ERR_IOCTL;
    if (length < 0 || length > cache->length) return RK_NPU_ERR_PARAM;
    cache->length = length;
    return RK_NPU_OK;
}

constexpr int WideKvMinTokens = 128;

template <typename Cache>
int reserve_cache(Cache& cache, int needed, int preserved, bool updating = false) {
    // Choose from the live length when writing tokens. Keep the format on truncate.
    const bool wide = cache.key.wide() || (updating && needed >= WideKvMinTokens);
    if (needed <= cache.allocated && wide == cache.key.wide()) return RK_NPU_OK;
    const int capacity = needed <= cache.allocated ? cache.allocated :
        int(std::min<int64_t>(cache.capacity, std::max<int64_t>(needed, int64_t(cache.allocated) * 2)));
    PackedKv key, value;
    int result = cache.key.copy_to(key, capacity, preserved, wide);
    if (result != RK_NPU_OK) return result;
    result = cache.value.copy_to(value, capacity, preserved, wide);
    if (result != RK_NPU_OK) return result;
    cache.key.swap(key);
    cache.value.swap(value);
    cache.allocated = capacity;
    return RK_NPU_OK;
}

int update_attention_cache(rk_npu_rk3562_kv_cache* cache, bool append, int tokens,
                           const uint16_t* k, const uint16_t* v) {
    if (!cache || tokens < 0 || (tokens && (!k || !v))) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (append && cache->poisoned) return RK_NPU_ERR_IOCTL;
    const int start = append ? cache->length : 0;
    if (tokens > cache->capacity - start) return RK_NPU_ERR_NOMEM;
    if (tokens) {
        const size_t count = size_t(cache->heads) * tokens * cache->dim;
        if (!finite_half(k, count) || !finite_half(v, count)) return RK_NPU_ERR_PARAM;
        int result = reserve_cache(*cache, start + tokens, start, true);
        if (result != RK_NPU_OK) return result;
        result = update_packed_pair(cache->key, cache->value, cache->heads, start, tokens,
                                              cache->dim, cache->dim, k, v);
        cache->poisoned = result != RK_NPU_OK;
        if (cache->poisoned) return result;
    }
    cache->poisoned = false;
    cache->length = start + tokens;
    return RK_NPU_OK;
}

int update_mla_cache(rk_npu_rk3562_mla_cache* cache, bool append, int tokens,
                     const uint16_t* latent, const uint16_t* rope) {
    if (!cache || tokens < 0 || (tokens && (!latent || !rope))) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (append && cache->poisoned) return RK_NPU_ERR_IOCTL;
    const int start = append ? cache->length : 0;
    if (tokens > cache->capacity - start) return RK_NPU_ERR_NOMEM;
    if (!tokens) {
        cache->poisoned = false;
        cache->length = start;
        return RK_NPU_OK;
    }
    if (!finite_half(latent, size_t(tokens) * MlaLatent) || !finite_half(rope, size_t(tokens) * MlaRope))
        return RK_NPU_ERR_PARAM;

    int result;
    if (cache->absorbed) {
        std::vector<uint16_t> k(size_t(tokens) * MlaAbsorbed);
        for (int token = 0; token < tokens; ++token) {
            auto* row = k.data() + size_t(token) * MlaAbsorbed;
            std::copy_n(latent + size_t(token) * MlaLatent, MlaLatent, row);
            std::copy_n(rope + size_t(token) * MlaRope, MlaRope, row + MlaLatent);
        }
        result = reserve_cache(*cache, start + tokens, start, true);
        if (result != RK_NPU_OK) return result;
        result = update_packed_pair(cache->key, cache->value, 1, start, tokens,
                                    MlaAbsorbed, MlaLatent, k.data(), latent);
    } else {
        // Stage projections before changing the resident prefix.
        const size_t key_head = size_t(tokens) * MlaQK, value_head = size_t(tokens) * MlaContent;
        std::vector<uint16_t> k(MlaHeads * key_head), v(MlaHeads * value_head);
        std::vector<uint16_t> transposed(MlaLatent * 2 * MlaContent);
        std::vector<uint16_t> projected(size_t(tokens) * 2 * MlaContent);
        for (int h = 0; h < MlaHeads; ++h) {
            const int rc = project_mla_kv(cache->owner.domain, h, tokens, latent, rope,
                cache->weights.data(), transposed.data(), projected.data(),
                k.data() + h * key_head, v.data() + h * value_head);
            if (rc != RK_NPU_OK) return rc;
        }
        result = reserve_cache(*cache, start + tokens, start, true);
        if (result != RK_NPU_OK) return result;
        result = update_packed_pair(cache->key, cache->value, MlaHeads, start, tokens,
                                    MlaQK, MlaContent, k.data(), v.data());
    }
    cache->poisoned = result != RK_NPU_OK;
    if (cache->poisoned) return result;
    cache->length = start + tokens;
    return RK_NPU_OK;
}

}  // namespace

extern "C" rk_npu_rk3562_kv_cache* rk_npu_rk3562_kv_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int kv_heads, int dim) try {
    if (!domain || domain->id != 0 || !cache_size(kv_heads, capacity, dim)) return nullptr;
    auto cache = std::make_unique<rk_npu_rk3562_kv_cache>(domain, capacity, kv_heads, dim);
    if (cache->key.allocate(domain, kv_heads, cache->allocated, dim, true, false) != RK_NPU_OK ||
        cache->value.allocate(domain, kv_heads, cache->allocated, dim, false, false) != RK_NPU_OK)
        return nullptr;
    return cache.release();
} catch (const std::bad_alloc&) {
    return nullptr;
}

extern "C" void rk_npu_rk3562_kv_cache_free(rk_npu_rk3562_kv_cache* cache) { delete cache; }

extern "C" int rk_npu_rk3562_kv_cache_load(
    rk_npu_rk3562_kv_cache* cache, int tokens, const uint16_t* k, const uint16_t* v) {
    return update_attention_cache(cache, false, tokens, k, v);
}
extern "C" int rk_npu_rk3562_kv_cache_append(
    rk_npu_rk3562_kv_cache* cache, int tokens, const uint16_t* k, const uint16_t* v) {
    return update_attention_cache(cache, true, tokens, k, v);
}
extern "C" int rk_npu_rk3562_kv_cache_truncate(rk_npu_rk3562_kv_cache* cache, int length) {
    return cache_truncate(cache, length);
}
extern "C" int rk_npu_rk3562_kv_cache_length(const rk_npu_rk3562_kv_cache* cache) {
    return cache_length(cache);
}

extern "C" int rk_npu_rk3562_kv_cache_capacity(const rk_npu_rk3562_kv_cache* cache) {
    return cache_capacity(cache);
}

extern "C" int rk_npu_rk3562_kv_cache_reserve(rk_npu_rk3562_kv_cache* cache, int capacity) {
    if (!cache || capacity < 0 || capacity > cache->capacity) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (cache->poisoned) return RK_NPU_ERR_IOCTL;
    if (capacity <= cache->allocated) return RK_NPU_OK;
    return reserve_cache(*cache, capacity, cache->length);
}

extern "C" int rk_npu_rk3562_attention_cached_f16(
    rk_npu_rk3562_kv_cache* cache, int query_heads, int queries, const uint16_t* q,
    float scale, int causal_offset, const uint8_t* mask, float* output) try {
    if (!cache) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (cache->poisoned) return RK_NPU_ERR_IOCTL;
    return attention(cache->owner.domain, query_heads, cache->heads, queries, cache->length,
                     cache->dim, cache->dim, q, nullptr, nullptr,
                     scale, causal_offset, mask, output, &cache->key, &cache->value, 0, &cache->scratch);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_kv_cache_append_run(
    rk_npu_rk3562_kv_cache* cache, int query_heads, int queries, const uint16_t* q,
    int tokens, const uint16_t* k, const uint16_t* v, float scale, int causal_offset,
    const uint8_t* mask, float* output) {
    const int rc = rk_npu_rk3562_kv_cache_append(cache, tokens, k, v);
    if (rc != RK_NPU_OK) return rc;
    return rk_npu_rk3562_attention_cached_f16(cache, query_heads, queries, q, scale,
                                              causal_offset, mask, output);
}

extern "C" rk_npu_rk3562_mla_cache* rk_npu_rk3562_mla_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int absorbed, const uint16_t* kv_b) try {
    if (!domain || domain->id != 0 || !kv_b || (absorbed != 0 && absorbed != 1) ||
        !cache_size(absorbed ? 1 : MlaHeads, capacity, absorbed ? MlaAbsorbed : MlaQK) ||
        !finite_half(kv_b, MlaWeights))
        return nullptr;
    auto cache = std::make_unique<rk_npu_rk3562_mla_cache>(domain, capacity, absorbed != 0, kv_b);
    const int heads = absorbed ? 1 : MlaHeads;
    if (cache->key.allocate(domain, heads, cache->allocated, absorbed ? MlaAbsorbed : MlaQK, true, false) != RK_NPU_OK ||
        cache->value.allocate(domain, heads, cache->allocated, absorbed ? MlaLatent : MlaContent, false, false) != RK_NPU_OK)
        return nullptr;
    cache->packed = rk_npu_rk3562_mla_weights_create(domain, kv_b);
    return cache.release();
} catch (const std::bad_alloc&) {
    return nullptr;
}

extern "C" void rk_npu_rk3562_mla_cache_free(rk_npu_rk3562_mla_cache* cache) { delete cache; }
extern "C" int rk_npu_rk3562_mla_cache_load(
    rk_npu_rk3562_mla_cache* cache, int tokens, const uint16_t* latent, const uint16_t* rope) try {
    return update_mla_cache(cache, false, tokens, latent, rope);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}
extern "C" int rk_npu_rk3562_mla_cache_append(
    rk_npu_rk3562_mla_cache* cache, int tokens, const uint16_t* latent, const uint16_t* rope) try {
    return update_mla_cache(cache, true, tokens, latent, rope);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}
extern "C" int rk_npu_rk3562_mla_cache_truncate(rk_npu_rk3562_mla_cache* cache, int length) {
    return cache_truncate(cache, length);
}
extern "C" int rk_npu_rk3562_mla_cache_length(const rk_npu_rk3562_mla_cache* cache) {
    return cache_length(cache);
}
extern "C" int rk_npu_rk3562_mla_cache_capacity(const rk_npu_rk3562_mla_cache* cache) {
    return cache_capacity(cache);
}
extern "C" int rk_npu_rk3562_mla_cache_reserve(rk_npu_rk3562_mla_cache* cache, int capacity) {
    if (!cache || capacity < 0 || capacity > cache->capacity) return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (cache->poisoned) return RK_NPU_ERR_IOCTL;
    if (capacity <= cache->allocated) return RK_NPU_OK;
    return reserve_cache(*cache, capacity, cache->length);
}
extern "C" int rk_npu_rk3562_mla_cached_f16(
    rk_npu_rk3562_mla_cache* cache, int queries, const uint16_t* q, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) try {
    if (!cache || queries <= 0 || !q || !output ||
        uint64_t(queries) * MlaHeads * MlaQK > PTRDIFF_MAX / sizeof(float) ||
        (gate && !std::all_of(gate, gate + size_t(queries) * MlaHeads,
                              [](float value) { return std::isfinite(value); })))
        return RK_NPU_ERR_PARAM;
    std::lock_guard<std::mutex> lock(cache->mutex);
    if (cache->poisoned) return RK_NPU_ERR_IOCTL;
    if (!cache->length) return RK_NPU_ERR_PARAM;

    if (cache->absorbed)
        return mla_absorbed(cache->owner.domain, queries, cache->length, q, nullptr,
                            nullptr, cache->weights.data(), gate, causal_offset, mask, output,
                            &cache->key, &cache->value, &cache->scratch, cache->packed);

    std::vector<uint16_t> head_q(size_t(queries) * MlaQK);
    std::vector<float> head_output(size_t(queries) * MlaContent);
    for (int h = 0; h < MlaHeads; ++h) {
        for (int t = 0; t < queries; ++t)
            std::copy_n(q + (size_t(t) * MlaHeads + h) * MlaQK, MlaQK, head_q.data() + size_t(t) * MlaQK);
        const int result = attention(cache->owner.domain, 1, 1, queries, cache->length, MlaQK,
            MlaContent, head_q.data(), nullptr, nullptr,
            0, causal_offset, mask, head_output.data(), &cache->key, &cache->value, h, &cache->scratch);
        if (result != RK_NPU_OK) return result;
        store_mla_head(queries, h, gate, head_output.data(), output);
    }
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_mla_cache_append_run(
    rk_npu_rk3562_mla_cache* cache, int queries, const uint16_t* q, int tokens,
    const uint16_t* latent, const uint16_t* rope_key, const float* gate,
    int causal_offset, const uint8_t* mask, float* output) {
    const int rc = rk_npu_rk3562_mla_cache_append(cache, tokens, latent, rope_key);
    if (rc != RK_NPU_OK) return rc;
    return rk_npu_rk3562_mla_cached_f16(cache, queries, q, gate, causal_offset, mask, output);
}
