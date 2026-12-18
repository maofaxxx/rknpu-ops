/* RK3576 W8 MoE backend (routed W8A8 SwiGLU + optional shared expert).
 *
 * The W8 path uses the exact int32 RK3576 GEMM backend. Weights are packed once
 * into per-expert device cubes; each run quantizes the input rows (or takes the
 * prequantized entry), evaluates gate/up, SwiGLU + requantization and down on
 * the NPU, and combines the routed/shared results on the host. W4 and slot-blob
 * entries are not provided by this RK3576 backend and return nullptr/error. */
#include "rk_npu_moe_w8.h"

#include "rk_npu_rk3576_i8.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

static bool valid_weight_config(const rk_npu_moe_w8_weight_config& c) {
    return c.hidden >= 64 && c.hidden % 32 == 0 &&
           c.intermediate >= 32 && c.intermediate <= 512 &&
           c.intermediate % 32 == 0 &&
           c.routed_experts >= 1 && (c.shared_expert == 0 || c.shared_expert == 1);
}

static bool valid_config(const rk_npu_moe_w8_config& c) {
    if (c.struct_size != sizeof(c) || !valid_weight_config(c.weights)) return false;
    if (c.max_rows < 1 || c.max_rows > 256) return false;
    if (c.top_k < 1 || c.top_k > std::min(c.weights.routed_experts, 8)) return false;
    if (c.npu_cores < 1 || c.npu_cores > 3) return false;
    if (c.cpu_threads < 1 || c.cpu_threads > 4) return false;
    if (c.native_input != 0 && c.native_input != 1) return false;
    if (c.middle != RK_NPU_MOE_MIDDLE_CPU && c.middle != RK_NPU_MOE_MIDDLE_NPU_LUT)
        return false;
    return true;
}

static bool same_weights(const rk_npu_moe_w8_weight_config& a,
                         const rk_npu_moe_w8_weight_config& b) {
    return a.hidden == b.hidden && a.intermediate == b.intermediate &&
           a.routed_experts == b.routed_experts && a.shared_expert == b.shared_expert;
}

static float quantize_row(const float* x, int n, int8_t* q) {
    float maximum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return 0.0f;
        maximum = std::max(maximum, std::fabs(x[i]));
    }
    const float scale = maximum ? maximum / 127.f : 1.f;
    const float inv = 1.f / scale;
    if (!(scale > 0.f) || !std::isfinite(inv)) return 0.0f;
    for (int i = 0; i < n; ++i) {
        long v = std::lrint(x[i] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        q[i] = int8_t(v);
    }
    return scale;
}

static bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}

static int pack_expert_gate_up(rk_npu_iommu_domain* domain, int H, int N,
                               const int8_t* gate_up, rk_npu_mem* cube) {
    const int cols = 2 * N;
    std::vector<int8_t> bnk(size_t(cols) * H);
    for (int col = 0; col < cols; ++col)
        for (int k = 0; k < H; ++k)
            bnk[size_t(col) * H + k] = gate_up[size_t(k) * cols + col];
    int rc = rk_npu_mem_alloc(domain, size_t(H) * cols, RK_NPU_MEM_DATA_DEFAULT, cube);
    if (!rc) rc = rk_npu_rk3576_i8_pack_b(domain, H, cols, bnk.data(), cube);
    if (rc && cube->handle) {
        rk_npu_mem_free(domain->ctx, cube);
        std::memset(cube, 0, sizeof(*cube));
    }
    return rc;
}

static int pack_expert_down(rk_npu_iommu_domain* domain, int H, int N,
                            const int8_t* down, rk_npu_mem* cube) {
    std::vector<int8_t> bnk(size_t(H) * N);
    for (int col = 0; col < H; ++col)
        for (int k = 0; k < N; ++k)
            bnk[size_t(col) * N + k] = down[size_t(k) * H + col];
    int rc = rk_npu_mem_alloc(domain, size_t(N) * H, RK_NPU_MEM_DATA_DEFAULT, cube);
    if (!rc) rc = rk_npu_rk3576_i8_pack_b(domain, N, H, bnk.data(), cube);
    if (rc && cube->handle) {
        rk_npu_mem_free(domain->ctx, cube);
        std::memset(cube, 0, sizeof(*cube));
    }
    return rc;
}

}  // namespace

struct rk_npu_moe_w8_weights {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_moe_w8_weight_config config{};
    std::vector<rk_npu_mem> gate{}, down{};
    std::vector<std::vector<float>> gate_scales{}, down_scales{};
    ~rk_npu_moe_w8_weights() {
        if (domain && domain->ctx) {
            for (auto& c : gate) if (c.handle) rk_npu_mem_free(domain->ctx, &c);
            for (auto& c : down) if (c.handle) rk_npu_mem_free(domain->ctx, &c);
        }
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

struct rk_npu_moe_w8_workspace {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_moe_w8_config config{};
    ~rk_npu_moe_w8_workspace() {
        if (domain) rknpu2_matmul_open::detail::release_domain(domain);
    }
};

extern "C" void rk_npu_moe_w8_config_init(rk_npu_moe_w8_config* c,
                                          int h, int i, int e, int shared,
                                          int top, int rows) {
    if (c) *c = {sizeof(*c), {h, i, e, shared}, rows, top, 3, 4, 0,
                 RK_NPU_MOE_MIDDLE_CPU, 1000};
}

extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w8_weights_create(
    rk_npu_iommu_domain* domain, const rk_npu_moe_w8_weight_config* config,
    const rk_npu_moe_w8_expert* experts) {
    if (!domain || !domain->ctx || domain->id != 0 || !config || !experts ||
        !valid_weight_config(*config))
        return nullptr;
    const int H = config->hidden, N = config->intermediate;
    const int experts_n = config->routed_experts + config->shared_expert;
    try {
        auto w = std::make_unique<rk_npu_moe_w8_weights>();
        w->domain = domain;
        rknpu2_matmul_open::detail::retain_domain(domain);
        w->config = *config;
        w->gate.resize(experts_n);
        w->down.resize(experts_n);
        w->gate_scales.resize(experts_n);
        w->down_scales.resize(experts_n);
        for (int e = 0; e < experts_n; ++e) {
            const auto& src = experts[e];
            if (!src.gate_up || !src.down || !src.gate_up_scales || !src.down_scales)
                throw std::runtime_error("null expert");
            w->gate_scales[e].assign(src.gate_up_scales, src.gate_up_scales + 2 * N);
            w->down_scales[e].assign(src.down_scales, src.down_scales + H);
            for (float s : w->gate_scales[e])
                if (!(s > 0.f) || !std::isfinite(s)) throw std::runtime_error("scale");
            for (float s : w->down_scales[e])
                if (!(s > 0.f) || !std::isfinite(s)) throw std::runtime_error("scale");
            if (pack_expert_gate_up(domain, H, N, src.gate_up, &w->gate[e]) != 0 ||
                pack_expert_down(domain, H, N, src.down, &w->down[e]) != 0)
                throw std::runtime_error("pack");
        }
        return w.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void rk_npu_moe_w8_weights_free(rk_npu_moe_w8_weights* weights) {
    delete weights;
}

extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_w8_workspace_create(
    rk_npu_iommu_domain* domain, const rk_npu_moe_w8_config* config) {
    if (!domain || !domain->ctx || domain->id != 0 || !config || !valid_config(*config))
        return nullptr;
    try {
        auto ws = std::make_unique<rk_npu_moe_w8_workspace>();
        ws->domain = domain;
        rknpu2_matmul_open::detail::retain_domain(domain);
        ws->config = *config;
        return ws.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void rk_npu_moe_w8_workspace_free(rk_npu_moe_w8_workspace* workspace) {
    delete workspace;
}

extern "C" uint64_t rk_npu_moe_w8_weights_device_bytes(const rk_npu_moe_w8_weights* w) {
    if (!w) return 0;
    uint64_t sum = 0;
    for (const auto& c : w->gate) sum += c.capacity;
    for (const auto& c : w->down) sum += c.capacity;
    return sum;
}

extern "C" uint64_t rk_npu_moe_w8_workspace_device_bytes(
    const rk_npu_moe_w8_workspace*) {
    return 0;
}

extern "C" int rk_npu_moe_w8_run_quantized(
    rk_npu_moe_w8_workspace* ws, const rk_npu_moe_w8_weights* w, int rows,
    const int8_t* input, const float* scales, const int32_t* ids,
    const float* routes, float* output, rk_npu_moe_w8_timings* timings) {
    if (timings) *timings = {};
    if (!ws || !w || !input || !scales || !ids || !routes || !output) return RK_NPU_ERR_PARAM;
    if (rows < 1 || rows > ws->config.max_rows || !same_weights(ws->config.weights, w->config))
        return RK_NPU_ERR_PARAM;
    const int H = w->config.hidden, N = w->config.intermediate;
    const int R = w->config.routed_experts, top = ws->config.top_k;
    const int slots = top + w->config.shared_expert;
    const size_t values = size_t(rows) * H;
    const size_t route_n = size_t(rows) * top;
    if (overlap(input, values, output, values * sizeof(float)) ||
        overlap(ids, route_n * sizeof(int32_t), output, values * sizeof(float)) ||
        overlap(routes, route_n * sizeof(float), output, values * sizeof(float)) ||
        overlap(scales, size_t(rows) * sizeof(float), output, values * sizeof(float)))
        return RK_NPU_ERR_PARAM;
    if (ws->domain->ctx->id != w->domain->ctx->id || ws->domain->id != w->domain->id)
        return RK_NPU_ERR_DOMAIN;
    for (int r = 0; r < rows; ++r)
        if (!(scales[r] > 0.f) || !std::isfinite(scales[r])) return RK_NPU_ERR_PARAM;
    for (size_t i = 0; i < route_n; ++i)
        if (ids[i] < 0 || ids[i] >= R || !std::isfinite(routes[i]) || routes[i] < 0.f)
            return RK_NPU_ERR_PARAM;

    const auto t0 = std::chrono::steady_clock::now();
    bool any_work = false;
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < top; ++s) if (routes[size_t(r) * top + s] != 0.f) any_work = true;
        if (w->config.shared_expert) any_work = true;
    }
    if (!any_work) {
        std::fill_n(output, values, 0.f);
        if (timings)
            timings->total_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
        return RK_NPU_OK;
    }

    std::vector<int32_t> gu(2 * N), dn(H);
    std::vector<float> gf(2 * N), hidden(N);
    std::vector<int8_t> hq(N);
    std::fill_n(output, values, 0.f);
    uint32_t gemm_tasks = 0;
    for (int r = 0; r < rows; ++r) {
        for (int slot = 0; slot < slots; ++slot) {
            float route = 1.0f;
            int e = R;
            if (slot < top) {
                route = routes[size_t(r) * top + slot];
                if (route == 0.f) continue;
                e = ids[size_t(r) * top + slot];
            } else if (!w->config.shared_expert) {
                continue;
            }
            const int8_t* a = input + size_t(r) * H;
            int rc = rk_npu_rk3576_i8_gemm_i32_cube(ws->domain, 1, H, 2 * N, a,
                                                    &w->gate[e], gu.data());
            ++gemm_tasks;
            if (rc) return rc;
            const float sa = scales[r];
            for (int c = 0; c < 2 * N; ++c)
                gf[c] = (float(gu[c]) * sa) * w->gate_scales[e][c];
            for (int n = 0; n < N; ++n)
                hidden[n] = (gf[n] / (1.f + std::exp(-gf[n]))) * gf[n + N];
            const float hs = quantize_row(hidden.data(), N, hq.data());
            if (!(hs > 0.f)) return RK_NPU_ERR_PARAM;
            rc = rk_npu_rk3576_i8_gemm_i32_cube(ws->domain, 1, N, H, hq.data(),
                                                &w->down[e], dn.data());
            ++gemm_tasks;
            if (rc) return rc;
            for (int c = 0; c < H; ++c) {
                const float value = (float(dn[c]) * hs) * w->down_scales[e][c];
                float& target = output[size_t(r) * H + c];
                target = std::fma(value, route, target);
            }
        }
    }
    if (timings) {
        timings->gemm_tasks = gemm_tasks;
        timings->total_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_moe_w8_run_f32(
    rk_npu_moe_w8_workspace* ws, const rk_npu_moe_w8_weights* w, int rows,
    const float* input, const int32_t* ids, const float* routes, float* output,
    rk_npu_moe_w8_timings* timings) {
    if (timings) *timings = {};
    if (!ws || !w || !input || !ids || !routes || !output) return RK_NPU_ERR_PARAM;
    if (rows < 1 || rows > ws->config.max_rows) return RK_NPU_ERR_PARAM;
    const int H = w->config.hidden;
    if (overlap(input, size_t(rows) * H * sizeof(float), output,
                size_t(rows) * H * sizeof(float)))
        return RK_NPU_ERR_PARAM;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c)
            if (!std::isfinite(input[size_t(r) * H + c])) return RK_NPU_ERR_PARAM;
    std::vector<int8_t> q(size_t(rows) * H);
    std::vector<float> scales(rows);
    for (int r = 0; r < rows; ++r) {
        scales[r] = quantize_row(input + size_t(r) * H, H, q.data() + size_t(r) * H);
        if (!(scales[r] > 0.f)) return RK_NPU_ERR_PARAM;
    }
    return rk_npu_moe_w8_run_quantized(ws, w, rows, q.data(), scales.data(), ids,
                                       routes, output, timings);
}

/* W4 / slot APIs are not implemented by the RK3576 W8 backend. */
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_weights_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_weight_config*,
    const rk_npu_moe_w8_expert*) { return nullptr; }
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_weights_create_full_k(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_weight_config*,
    const rk_npu_moe_w8_expert*) { return nullptr; }
extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_quant_workspace_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_config*) { return nullptr; }
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w4_weights_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_weight_config*,
    const rk_npu_moe_w8_expert*) { return nullptr; }
extern "C" rk_npu_moe_w8_workspace* rk_npu_moe_w4_workspace_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_config*) { return nullptr; }
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_w4_slots_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_weight_config*,
    const rk_npu_moe_w8_expert*) { return nullptr; }
extern "C" rk_npu_moe_w8_weights* rk_npu_moe_quant_slots_create(
    rk_npu_iommu_domain*, const rk_npu_moe_w8_weight_config*) { return nullptr; }
extern "C" uint64_t rk_npu_moe_quant_expert_blob_bytes(const rk_npu_moe_w8_weights*) {
    return 0;
}
extern "C" int rk_npu_moe_quant_export_expert(
    const rk_npu_moe_w8_weights*, int, void*, uint64_t) { return RK_NPU_ERR_PARAM; }
extern "C" int rk_npu_moe_quant_import_expert(
    rk_npu_moe_w8_weights*, int, const void*, uint64_t) { return RK_NPU_ERR_PARAM; }
extern "C" int rk_npu_moe_quant_import_expert_timed(
    rk_npu_moe_w8_weights*, int, const void*, uint64_t,
    rk_npu_moe_import_timings*) { return RK_NPU_ERR_PARAM; }
extern "C" int rk_npu_moe_quant_swap_slots(
    rk_npu_moe_w8_weights*, int, rk_npu_moe_w8_weights*, int) { return RK_NPU_ERR_PARAM; }
