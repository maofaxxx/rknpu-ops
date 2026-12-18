#include "rk_npu_moe_w8.h"
#include "rk_npu_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

static void require(bool ok, const char* m) { if (!ok) throw std::runtime_error(m); }
static void check(int rc) { if (rc) throw std::runtime_error(rk_npu_strerror(rc)); }

struct Expert { std::vector<int8_t> g, d; std::vector<float> gs, ds; };

static float quantize(const float* x, int n, int8_t* q) {
    float maximum = 0.f;
    for (int i = 0; i < n; ++i) maximum = std::max(maximum, std::fabs(x[i]));
    const float scale = maximum ? maximum / 127.f : 1.f, inv = 1.f / scale;
    for (int i = 0; i < n; ++i)
        q[i] = int8_t(std::max(-127L, std::min(127L, std::lrint(x[i] * inv))));
    return scale;
}

static std::vector<float> oracle(int m, int h, int n, int top, int shared,
                                 const std::vector<Expert>& experts,
                                 const std::vector<int8_t>& input,
                                 const std::vector<float>& scales,
                                 const std::vector<int32_t>& ids,
                                 const std::vector<float>& routes) {
    std::vector<float> out(size_t(m) * h, 0), g(2 * n), hidden(n);
    std::vector<int8_t> q(n);
    for (int row = 0; row < m; ++row)
        for (int slot = 0; slot < top + shared; ++slot) {
            const auto& e = experts[slot < top ? ids[row * top + slot] : experts.size() - 1];
            for (int col = 0; col < 2 * n; ++col) {
                int64_t acc = 0;
                for (int k = 0; k < h; ++k)
                    acc += int(input[size_t(row) * h + k]) * int(e.g[size_t(k) * 2 * n + col]);
                g[col] = (float(acc) * scales[row]) * e.gs[col];
            }
            for (int col = 0; col < n; ++col)
                hidden[col] = (g[col] / (1.f + std::exp(-g[col]))) * g[n + col];
            const float scale = quantize(hidden.data(), n, q.data());
            for (int col = 0; col < h; ++col) {
                int64_t acc = 0;
                for (int k = 0; k < n; ++k)
                    acc += int(q[k]) * int(e.d[size_t(k) * h + col]);
                const float value = (float(acc) * scale) * e.ds[col];
                auto& target = out[size_t(row) * h + col];
                target = std::fma(value, slot < top ? routes[row * top + slot] : 1.f, target);
            }
        }
    return out;
}

static double relative(const std::vector<float>& got, const std::vector<float>& exp) {
    double d = 0, n = 0;
    require(got.size() == exp.size(), "length");
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "nonfinite");
        const double x = double(got[i]) - exp[i];
        d += x * x; n += double(exp[i]) * exp[i];
    }
    return n ? std::sqrt(d / n) : (d ? INFINITY : 0);
}

int main(int argc, char** argv) try {
    const char* dev = argc > 1 ? argv[1] : "/dev/dri/renderD129";
    auto* ctx = rk_npu_open(dev);
    require(ctx, "open NPU");
    auto* domain = rk_npu_iommu_domain_create(ctx, 0);
    require(domain, "create domain");

    const int H = 64, N = 32, E = 3, TOP = 2, MAX = 16;
    rk_npu_moe_w8_config config;
    rk_npu_moe_w8_config_init(&config, H, N, E, 1, TOP, MAX);
    require(config.struct_size == sizeof(config), "config size");
    std::vector<Expert> a(E + 1), b(E + 1);
    std::vector<rk_npu_moe_w8_expert> av(E + 1), bv(E + 1);
    for (int e = 0; e <= E; ++e)
        for (int variant = 0; variant < 2; ++variant) {
            auto& x = (variant ? b : a)[e];
            x.g.resize(size_t(H) * 2 * N);
            x.d.resize(size_t(N) * H);
            x.gs.assign(2 * N, .0625f);
            x.ds.assign(H, .015625f);
            for (size_t i = 0; i < x.g.size(); ++i)
                x.g[i] = int8_t(int((i * 17 + i / 19 + e * 11 + variant * 3) % 7) - 3);
            for (size_t i = 0; i < x.d.size(); ++i)
                x.d[i] = int8_t(int((i * 13 + i / 7 + e * 5 + variant * 2) % 7) - 3);
            (variant ? bv : av)[e] = {x.g.data(), x.gs.data(), x.d.data(), x.ds.data()};
        }
    auto* wa = rk_npu_moe_w8_weights_create(domain, &config.weights, av.data());
    auto* wb = rk_npu_moe_w8_weights_create(domain, &config.weights, bv.data());
    require(wa && wb, "create weights");
    auto* ws = rk_npu_moe_w8_workspace_create(domain, &config);
    require(ws, "workspace");

    const int row_cases[] = {1, 5, 16};
    for (int rows : row_cases) {
        std::vector<int8_t> x(size_t(rows) * H);
        std::vector<float> scales(rows, .03125f), out(x.size(), 0);
        std::vector<int32_t> ids(size_t(rows) * TOP);
        std::vector<float> routes(ids.size());
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = int8_t(int((i * 7 + i / 5) % 255) - 127);
        for (int row = 0; row < rows; ++row)
            for (int slot = 0; slot < TOP; ++slot) {
                ids[row * TOP + slot] = (row + slot) % E;
                routes[row * TOP + slot] = slot ? .375f : .625f;
            }
        ids[0] = ids[1] = 0;
        routes[1] = 0.f;
        for (int variant : {0, 1, 0}) {
            auto* w = variant ? wb : wa;
            const auto reference = oracle(rows, H, N, TOP, 1, variant ? b : a, x, scales, ids, routes);
            rk_npu_moe_w8_timings timing{};
            check(rk_npu_moe_w8_run_quantized(ws, w, rows, x.data(), scales.data(),
                                              ids.data(), routes.data(), out.data(), &timing));
            const double error = relative(out, reference);
            require(error < 1e-6, "oracle mismatch");
            auto first = out;
            check(rk_npu_moe_w8_run_quantized(ws, w, rows, x.data(), scales.data(),
                                              ids.data(), routes.data(), out.data(), nullptr));
            require(out == first, "repeat mismatch");
            if (variant == 0)
                std::printf("rows=%d relL2=%.8g tasks=%u\n", rows, error, timing.gemm_tasks);
        }
        const auto saved = out;
        ids[0] = E;
        require(rk_npu_moe_w8_run_quantized(ws, wa, rows, x.data(), scales.data(),
                                            ids.data(), routes.data(), out.data(), nullptr) == RK_NPU_ERR_PARAM,
                "reject route");
        require(out == saved, "invalid wrote output");
        ids[0] = 0;
        scales[0] = 0;
        require(rk_npu_moe_w8_run_quantized(ws, wa, rows, x.data(), scales.data(),
                                            ids.data(), routes.data(), out.data(), nullptr) == RK_NPU_ERR_PARAM,
                "reject scale");
        scales[0] = 1;

        std::vector<float> f(x.size(), 0);
        std::vector<int8_t> fq(f.size());
        std::vector<float> fs(rows);
        const float anchors[] = {127, -127, .5f, 1.5f, 2.5f, -.5f, -1.5f, -2.5f};
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < H; ++col)
                f[size_t(row) * H + col] = col < 8 ? anchors[col]
                                                   : float((row * 13 + col * 7) % 63 - 31) / 8;
            fs[row] = quantize(f.data() + size_t(row) * H, H, fq.data() + size_t(row) * H);
        }
        check(rk_npu_moe_w8_run_quantized(ws, wa, rows, fq.data(), fs.data(),
                                          ids.data(), routes.data(), out.data(), nullptr));
        const auto even = out;
        check(rk_npu_moe_w8_run_f32(ws, wa, rows, f.data(), ids.data(), routes.data(),
                                    out.data(), nullptr));
        require(out == even, "FP32/nearest-even differs");
        std::fill(f.begin(), f.end(), 0.f);
        check(rk_npu_moe_w8_run_f32(ws, wa, rows, f.data(), ids.data(), routes.data(),
                                    out.data(), nullptr));
        require(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.f; }),
                "zero output");
        f[0] = std::numeric_limits<float>::quiet_NaN();
        require(rk_npu_moe_w8_run_f32(ws, wa, rows, f.data(), ids.data(), routes.data(),
                                      out.data(), nullptr) == RK_NPU_ERR_PARAM, "reject NaN");
        f[0] = 0;
        require(rk_npu_moe_w8_run_f32(ws, wa, rows, f.data(), ids.data(), routes.data(),
                                      f.data(), nullptr) == RK_NPU_ERR_PARAM, "reject alias");
    }

    auto single = config;
    single.weights.routed_experts = 1;
    single.weights.shared_expert = 0;
    single.top_k = 1;
    auto* one = rk_npu_moe_w8_weights_create(domain, &single.weights, av.data());
    auto* ws1 = rk_npu_moe_w8_workspace_create(domain, &single);
    require(one && ws1, "single handles");
    for (int rows : {1, 5}) {
        std::vector<int8_t> x(size_t(rows) * H, 1);
        std::vector<float> scales(rows, .03125f), routes(rows, 1), out(x.size());
        std::vector<int32_t> ids(rows, 0);
        check(rk_npu_moe_w8_run_quantized(ws1, one, rows, x.data(), scales.data(),
                                          ids.data(), routes.data(), out.data(), nullptr));
        auto reference = oracle(rows, H, N, 1, 0, {a[0]}, x, scales, ids, routes);
        require(relative(out, reference) < 1e-6, "single oracle");
        std::fill(routes.begin(), routes.end(), 0.f);
        rk_npu_moe_w8_timings timing{};
        check(rk_npu_moe_w8_run_quantized(ws1, one, rows, x.data(), scales.data(),
                                          ids.data(), routes.data(), out.data(), &timing));
        require(std::all_of(out.begin(), out.end(), [](float v) { return v == 0.f; }),
                "empty routes");
        require(!timing.gemm_tasks && !timing.gather_tasks && !timing.middle_tasks &&
                timing.sync_us == 0, "empty routes did work");
    }
    require(rk_npu_moe_w8_weights_device_bytes(wa) > 0, "bytes");
    rk_npu_moe_w8_workspace_free(ws1);
    rk_npu_moe_w8_weights_free(one);
    rk_npu_moe_w8_workspace_free(ws);
    rk_npu_moe_w8_weights_free(wb);
    rk_npu_moe_w8_weights_free(wa);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    std::puts("RK3576 W8 MoE PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
