#include "rk_npu_rk3576.h"
#include <algorithm>
#include <arm_neon.h>
#include <memory>
#include <unordered_map>
#include <vector>

struct Weight {
    rk_npu_mem buffer{};
    int k, n;
    std::unordered_map<int, rk_npu_rk3576_f16_gemm_plan*> plans;
};
static rk_npu_ctx* ctx;
static rk_npu_iommu_domain* domain;
static rk_npu_rk3576_f16_gemm_ws* ws;
static std::vector<std::unique_ptr<Weight>> weights;

extern "C" int ovc_init() {
    ctx = rk_npu_open(nullptr);
    if (!ctx) return -1;
    domain = rk_npu_iommu_domain_create(ctx, 0);
    if (!domain) {
        rk_npu_close(ctx);
        ctx = nullptr;
        return -2;
    }
    ws = rk_npu_rk3576_f16_gemm_ws_create(domain, 1024, 1024, 1536);
    if (!ws) {
        rk_npu_iommu_domain_free(domain);
        rk_npu_close(ctx);
        domain = nullptr;
        ctx = nullptr;
        return -3;
    }
    return 0;
}

extern "C" int ovc_pack(int k, int n, const uint16_t* b) {
    auto w = std::make_unique<Weight>();
    w->k = k;
    w->n = n;
    int rc = rk_npu_mem_alloc(domain, uint64_t(k) * n * 2, RK_NPU_MEM_DATA_DEFAULT, &w->buffer);
    if (!rc) rc = rk_npu_rk3576_f16_pack_b(domain, k, n, b, &w->buffer);
    if (rc) {
        if (w->buffer.handle) rk_npu_mem_free(ctx, &w->buffer);
        return rc;
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        if (!weights[i]) {
            weights[i] = std::move(w);
            return int(i);
        }
    }
    weights.push_back(std::move(w));
    return int(weights.size() - 1);
}

extern "C" int ovc_run(int index, int m, const uint16_t* a, float* c) {
    auto& w = weights.at(index);
    if (m * (w->k / 32) <= 4096) {
        auto it = w->plans.find(m);
        if (it == w->plans.end()) {
            auto* plan = rk_npu_rk3576_f16_gemm_plan_create(ws, m, w->k, w->n, &w->buffer);
            it = w->plans.emplace(m, plan).first;
        }
        if (it->second) return rk_npu_rk3576_f16_gemm_plan_run(ws, it->second, a, c);
    }
    return rk_npu_rk3576_f16_gemm_run(ws, m, w->k, w->n, a, &w->buffer, c);
}

extern "C" void ovc_release(int index) {
    auto& w = weights.at(index);
    if (w) {
        for (auto& entry : w->plans) if (entry.second) rk_npu_rk3576_f16_gemm_plan_free(entry.second);
        rk_npu_mem_free(ctx, &w->buffer);
        w.reset();
    }
}

extern "C" int ovc_dynamic(int m, int k, int n, const uint16_t* a,
                           const uint16_t* b, float* c) {
    rk_npu_mem buffer{};
    int rc = rk_npu_mem_alloc(domain, uint64_t(k) * n * 2, RK_NPU_MEM_DATA_DEFAULT, &buffer);
    if (!rc) rc = rk_npu_rk3576_f16_pack_b(domain, k, n, b, &buffer);
    if (rc) {
        if (buffer.handle) rk_npu_mem_free(ctx, &buffer);
        return rc;
    }
    rc = rk_npu_rk3576_f16_gemm_run(ws, m, k, n, a, &buffer, c);
    rk_npu_mem_free(ctx, &buffer);
    return rc;
}

extern "C" void ovc_scan(int time, int channels, const float* a, const float* b,
                         float* out_a, float* out_b) {
    std::copy_n(a, channels, out_a);
    std::copy_n(b, channels, out_b);
    for (int t = 1; t < time; ++t) {
        const int base = t * channels;
        for (int c = 0; c < channels; ++c) {
            out_a[base+c] = a[base+c] * out_a[base+c-channels];
            out_b[base+c] = b[base+c] + a[base+c] * out_b[base+c-channels];
        }
    }
}

extern "C" void ovc_to_half(int rows, int columns, int stride, const float* input,
                             uint16_t* output) {
    for (int r = 0; r < rows; ++r) {
        const float* src = input + r * columns;
        uint16_t* dst = output + r * stride;
        int c = 0;
        for (; c + 8 <= columns; c += 8) {
            float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(src+c)),
                                        vcvt_f16_f32(vld1q_f32(src+c+4)));
            vst1q_u16(dst+c, vreinterpretq_u16_f16(h));
        }
        for (; c < columns; ++c) {
            __fp16 h = src[c];
            __builtin_memcpy(dst+c, &h, sizeof(h));
        }
        std::fill(dst+c, dst+stride, 0);
    }
}

extern "C" void ovc_close() {
    for (size_t i = 0; i < weights.size(); ++i) ovc_release(int(i));
    weights.clear();
    if (ws) rk_npu_rk3576_f16_gemm_ws_free(ws);
    if (domain) rk_npu_iommu_domain_free(domain);
    if (ctx) rk_npu_close(ctx);
    ws = nullptr;
    domain = nullptr;
    ctx = nullptr;
}
