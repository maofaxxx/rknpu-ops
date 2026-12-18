/* RK3576 multi_target_0807_complex_ep100_ema_lstm_only.onnx graph runner test.
 *
 * Usage:
 *   test_rk3576_multi_target <constants.bin> <inputs.bin> <refs.bin> [device]
 *
 * The constants/inputs/refs are produced from the ONNX model by
 * tools/plan_rk3576_graph.py, tools/emit_rk3576_graph_c.py and an ONNX Runtime
 * CPU reference run. The timing covers one full mt_graph_run (inputs copied to
 * the arena, all 457 graph nodes, outputs copied back). */
#include "rk3576_multi_target_runtime.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static bool read_file(const char* path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff n = f.tellg();
    if (n < 0) return false;
    f.seekg(0);
    out.resize(size_t(n));
    return bool(f.read(reinterpret_cast<char*>(out.data()), n));
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s constants.bin inputs.bin refs.bin [device]\n", argv[0]);
        return 2;
    }
    const char* dev = argc > 4 ? argv[4] : "/dev/dri/renderD129";

    std::vector<uint8_t> constants_raw, inputs_raw, refs_raw;
    if (!read_file(argv[1], constants_raw) || !read_file(argv[2], inputs_raw) ||
        !read_file(argv[3], refs_raw)) {
        std::fprintf(stderr, "failed to read data files\n");
        return 2;
    }
    if (constants_raw.size() != mt_graph_constants_bytes()) {
        std::fprintf(stderr, "constants size %zu does not match generated graph (%zu); regenerate the graph and constants together.\n",
                     constants_raw.size(), mt_graph_constants_bytes());
        return 2;
    }
    if (inputs_raw.size() != 139264 || refs_raw.size() != 200704) {
        std::fprintf(stderr, "unexpected input/ref sizes %zu/%zu\n",
                     inputs_raw.size(), refs_raw.size());
        return 2;
    }

    const int input_elems[] = {9216, 6400, 6400, 6400, 6400};
    const int output_elems[] = {24576, 6400, 6400, 6400, 6400};
    const char* input_names[] = {"input", "h0_1", "c0_1", "h0_2", "c0_2"};
    const char* output_names[] = {"output", "hn_1", "cn_1", "hn_2", "cn_2"};
    const int n_inputs = 5, n_outputs = 5;

    void* constants = nullptr;
    if (posix_memalign(&constants, 64, (constants_raw.size() + 63) & ~size_t(63))) {
        std::fprintf(stderr, "aligned allocation failed\n");
        return 2;
    }
    std::memcpy(constants, constants_raw.data(), constants_raw.size());

    std::vector<const float*> in_ptrs(n_inputs, nullptr);
    std::vector<std::vector<float>> out_buf(5);
    std::vector<float*> out_ptrs(n_outputs, nullptr);
    {
        const float* base = reinterpret_cast<const float*>(inputs_raw.data());
        size_t off = 0;
        for (int i = 0; i < n_inputs; ++i) {
            in_ptrs[i] = base + off;
            off += size_t(input_elems[i]);
        }
        for (int i = 0; i < n_outputs; ++i) {
            out_buf[i].assign(size_t(output_elems[i]), 0.0f);
            out_ptrs[i] = out_buf[i].data();
        }
    }

    rk_npu_ctx* ctx = rk_npu_open(dev);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) {
        std::fprintf(stderr, "open NPU/domain failed\n");
        if (ctx) rk_npu_close(ctx);
        return 2;
    }

    MtGraphRuntime rt;
    if (rt.init(ctx, domain) != 0 || rt.alloc_arena(mt_graph_arena_bytes()) != 0) {
        std::fprintf(stderr, "arena init failed\n");
        rt.release();
        rk_npu_iommu_domain_free(domain);
        rk_npu_close(ctx);
        return 3;
    }
    void* arena = rt.arena_ptr();
    const double t_init0 = now_ms();
    if (mt_graph_init(&rt, constants) != 0) {
        std::fprintf(stderr, "graph init failed\n");
        rt.release();
        rk_npu_iommu_domain_free(domain);
        rk_npu_close(ctx);
        return 3;
    }
    const double init_ms = now_ms() - t_init0;
    std::printf("graph init: %.2f ms (arena=%zu bytes, %zu chunks)\n",
                init_ms, mt_graph_arena_bytes(), rt.chunks.size());

    int rc = mt_graph_run(&rt, arena, constants, in_ptrs.data(), out_ptrs.data());
    if (rc) {
        std::fprintf(stderr, "first graph run failed rc=%d\n", rc);
        rt.release();
        rk_npu_iommu_domain_free(domain);
        rk_npu_close(ctx);
        return 4;
    }

    const float* ref_base = reinterpret_cast<const float*>(refs_raw.data());
    size_t ref_off = 0;
    bool accuracy_ok = true;
    for (int i = 0; i < n_outputs; ++i) {
        const float* ref = ref_base + ref_off;
        ref_off += size_t(output_elems[i]);
        double se = 0.0, sr = 0.0;
        float max_abs = 0.0f;
        bool finite = true;
        for (int j = 0; j < output_elems[i]; ++j) {
            const float a = out_buf[i][j];
            if (!std::isfinite(a)) finite = false;
            const double d = double(a) - ref[j];
            max_abs = std::max(max_abs, float(std::fabs(d)));
            se += d * d;
            sr += double(ref[j]) * ref[j];
        }
        const double rms = std::sqrt(se / output_elems[i]);
        const double rel = sr > 0 ? std::sqrt(se / sr) : std::sqrt(se);
        std::printf("  %-7s max_abs=%.6g rms=%.6g rel_l2=%.6g\n",
                    output_names[i], max_abs, rms, rel);
        if (!finite || max_abs > 0.05f || rel > 0.02) accuracy_ok = false;
    }

    /* Check every warmup and timed run against the first reference-validated output. */
    const std::vector<std::vector<float>> first_outputs = out_buf;
    int bad_runs = 0;
    auto check_repeat = [&]() {
        for (int i = 0; i < n_outputs; ++i) {
            if (std::memcmp(out_buf[i].data(), first_outputs[i].data(),
                            out_buf[i].size() * sizeof(float)) != 0) {
                ++bad_runs;
                return;
            }
        }
    };
    for (int i = 0; i < 4; ++i) {
        rc |= mt_graph_run(&rt, arena, constants, in_ptrs.data(), out_ptrs.data());
        check_repeat();
    }
    const int iters = 50;
    double times[iters];
    mt_prof_reset();
    for (int i = 0; i < iters; ++i) {
        const double t0 = now_ms();
        rc |= mt_graph_run(&rt, arena, constants, in_ptrs.data(), out_ptrs.data());
        times[i] = now_ms() - t0;
        check_repeat();
    }
    const bool repeat_ok = bad_runs == 0 && rc == 0;
    std::printf("repeat_bit_exact=%s (%d/%d mismatched runs)\n",
                repeat_ok ? "yes" : "no", bad_runs, iters + 4);
    std::printf("profile over %d runs:\n", iters);
    mt_prof_dump();
    std::vector<double> sorted(times, times + iters);
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double t : sorted) sum += t;
    std::printf("mt_graph_run: mean=%.3f ms median=%.3f ms min=%.3f ms max=%.3f ms (rc=%d)\n",
                sum / iters, sorted[iters / 2], sorted[0], sorted[iters - 1], rc);

    const bool ok = accuracy_ok && repeat_ok && rc == 0;
    std::printf("rk3576 multi_target: %s\n", ok ? "PASS" : "FAIL");
    rt.release();
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    std::free(constants);
    return ok ? 0 : 1;
}
