#include "rk_npu_rk3562.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    std::fflush(stdout);
    if (!ok) ++g_failures;
}

double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct QuantCase {
    int M, N, K, bits;
    std::vector<float> a;
    std::vector<float> scales_a;
    std::vector<int8_t> b;
    std::vector<float> scales_b;
};

QuantCase make_case(int M, int N, int K, int bits, bool static_scale) {
    QuantCase c;
    c.M = M; c.N = N; c.K = K; c.bits = bits;
    c.a.resize(size_t(M) * K);
    c.b.resize(size_t(K) * N);
    c.scales_b.resize(N);
    if (static_scale) c.scales_a.resize(M);
    const int bound = 1 << (bits - 1);
    for (size_t i = 0; i < c.a.size(); ++i)
        c.a[i] = float(int(i * 37 % 2001) - 1000) / 800.0f;
    for (size_t i = 0; i < c.b.size(); ++i)
        c.b[i] = int8_t(int(i * 53 % (2 * bound)) - bound);
    for (int n = 0; n < N; ++n) c.scales_b[n] = 0.001f + 0.0001f * float(n % 7);
    if (static_scale)
        for (int m = 0; m < M; ++m) c.scales_a[m] = 0.002f + 0.0002f * float(m % 5);
    return c;
}

bool quant_case(rk_npu_iommu_domain* domain, const QuantCase& c, int bits, bool static_scale) {
    std::vector<float> expected(size_t(c.M) * c.N), actual(expected.size());
    const float* sa = static_scale ? c.scales_a.data() : nullptr;
    if (rk_npu_rk3562_quant_f32(domain, c.M, c.N, c.K, bits, c.a.data(), c.b.data(),
                                sa, c.scales_b.data(), expected.data()))
        return false;
    auto* packed = rk_npu_rk3562_quant_b_create(domain, c.N, c.K, bits, 0, 0);
    if (!packed) { std::printf("packed create failed bits=%d N=%d K=%d\n", bits, c.N, c.K); return false; }
    const int up = rk_npu_rk3562_quant_b_upload(packed, c.b.data());
    const int run = rk_npu_rk3562_quant_f32_packed(domain, c.M, c.N, c.K, bits, c.a.data(), sa,
                                                   packed, c.scales_b.data(), actual.data());
    rk_npu_rk3562_quant_b_free(packed);
    if (up || run || actual != expected) {
        std::printf("quant mismatch bits=%d M=%d N=%d K=%d upload=%d run=%d\n",
                    bits, c.M, c.N, c.K, up, run);
        return false;
    }
    return true;
}

// Exercise decode -> multi-M-tile prefill -> decode on the same resident
// weights. A long K also covers the tail of the larger automatic K tile.
bool resident_prefill_decode(rk_npu_iommu_domain* domain) {
    constexpr int N = 65, K = 1153;
    auto c = make_case(129, N, K, 8, false);
    auto* packed = rk_npu_rk3562_quant_b_create(domain, N, K, 8, 0, 0);
    if (!packed) return false;
    bool ok = rk_npu_rk3562_quant_b_upload(packed, c.b.data()) == RK_NPU_OK;
    for (int rows : {1, 17, 65, 129, 1}) {
        std::vector<float> actual(size_t(rows) * N);
        ok = ok && rk_npu_rk3562_quant_f32_packed(domain, rows, N, K, 8,
            c.a.data(), nullptr, packed, c.scales_b.data(), actual.data()) == RK_NPU_OK;
        for (int m = 0; ok && m < rows; ++m) {
            const float* a = c.a.data() + size_t(m) * K;
            float max_abs = 0;
            for (int k = 0; k < K; ++k) max_abs = std::max(max_abs, std::abs(a[k]));
            const float scale = max_abs / 127.0f;
            for (int n = 0; n < N; ++n) {
                int32_t sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += int32_t(std::round(std::clamp(a[k] * (1.0f / scale), -127.0f, 127.0f))) *
                           int32_t(c.b[size_t(k) * N + n]);
                const float expected = (float(sum) * scale) * c.scales_b[n];
                if (std::abs(actual[size_t(m) * N + n] - expected) > 1e-5f * (1 + std::abs(expected))) {
                    std::printf("resident prefill mismatch rows=%d row=%d col=%d\n", rows, m, n);
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) break;
    }
    rk_npu_rk3562_quant_b_free(packed);
    return ok;
}

/* Reference of the quantized runners for a case with per-row scales: a row is
 * quantized with max_abs / 127, rounded half away from zero and clamped, and
 * the int32 accumulators are scaled by both scales. */
bool quant_matches_cpu(const QuantCase& c, int rows, const float* actual, const char* what) {
    for (int m = 0; m < rows; ++m) {
        const float* a = c.a.data() + size_t(m) * c.K;
        float max_abs = 0;
        for (int k = 0; k < c.K; ++k) max_abs = std::max(max_abs, std::abs(a[k]));
        const float scale = max_abs / 127.0f;
        for (int n = 0; n < c.N; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < c.K; ++k)
                sum += int32_t(std::round(std::clamp(a[k] * (1.0f / scale), -127.0f, 127.0f))) *
                       int32_t(c.b[size_t(k) * c.N + n]);
            const float expected = (float(sum) * scale) * c.scales_b[n];
            // Written so that an output left at NaN fails.
            const float error = std::abs(actual[size_t(m) * c.N + n] - expected);
            if (!(error <= 1e-5f * (1 + std::abs(expected)))) {
                std::printf("%s mismatch rows=%d row=%d col=%d\n", what, rows, m, n);
                return false;
            }
        }
    }
    return true;
}

/* Runs `rows` of a case through resident weights.  The outputs start as NaN,
 * so a row or column the runner leaves out cannot pass. */
bool resident_rows(rk_npu_iommu_domain* domain, const QuantCase& c, int rows,
                   const rk_npu_rk3562_quant_b* packed, const char* what) {
    std::vector<float> actual(size_t(rows) * c.N, 0.0f / 0.0f);
    const int rc = rk_npu_rk3562_quant_f32_packed(domain, rows, c.N, c.K, c.bits, c.a.data(),
                                                  nullptr, packed, c.scales_b.data(), actual.data());
    if (rc != RK_NPU_OK) {
        std::printf("%s rows=%d run rc=%d\n", what, rows, rc);
        return false;
    }
    return quant_matches_cpu(c, rows, actual.data(), what);
}

/* A handle with its weights uploaded, or nullptr. */
rk_npu_rk3562_quant_b* resident_handle(rk_npu_iommu_domain* domain, const QuantCase& c,
                                       int k_tile, int tile_n) {
    auto* packed = rk_npu_rk3562_quant_b_create(domain, c.N, c.K, c.bits, k_tile, tile_n);
    if (packed && rk_npu_rk3562_quant_b_upload(packed, c.b.data()) != RK_NPU_OK) {
        rk_npu_rk3562_quant_b_free(packed);
        return nullptr;
    }
    return packed;
}

// Automatic weights take the native layout of the streaming tile program.
// The shapes cover how it splits a call: rows padded to four, more row parts
// than one task may load, K segments with and without a tail, more columns
// than one 8176 chunk, a column count off 16, outputs around the 192 KiB the
// epilogue keeps in cache, and more K segments than the epilogue prefetches.
bool resident_shapes(rk_npu_iommu_domain* domain) {
    struct Shape { int N, K; std::vector<int> rows; };
    const Shape shapes[] = {
        {16, 64, {1, 2, 3, 5, 6, 7, 13}},
        {7, 65, {1, 4}},                // fewer columns than 16, a 64 tail of K
        {65, 4096 + 64, {1, 4}},        // two K segments
        {33, 4096 * 2 + 192, {1}},      // three K segments
        {16, 4096, {1, 100, 219, 220}}, // a task loads 48 rows
        {33, 896, {1, 220, 256}},       // a task loads 219 rows
        {48, 4096 + 512, {64}},         // two K segments of several rows
        {8209, 64, {1, 4}},             // a chunk of 33 columns after a full one
        {800, 64, {64, 201}},           // 200 KiB and 632 KiB of output
        {16, 65536 + 64, {1}},          // 17 K segments
    };
    bool ok = true;
    for (const Shape& shape : shapes) {
        const int most = *std::max_element(shape.rows.begin(), shape.rows.end());
        const QuantCase c = make_case(most, shape.N, shape.K, 8, false);
        auto* packed = resident_handle(domain, c, 0, 0);
        if (!packed) {
            std::printf("native layout create/upload failed N=%d K=%d\n", shape.N, shape.K);
            ok = false;
            continue;
        }
        for (int rows : shape.rows) ok &= resident_rows(domain, c, rows, packed, "native layout");
        rk_npu_rk3562_quant_b_free(packed);
    }
    return ok;
}

// The CBUF banks of inputs of a task follow its tile and its rows: one bank
// fewer per bank of weights up to seven while the inputs fit that many banks,
// then six or five by the K length.  Each side of every threshold of that
// rule gets a shape; `banks` is what its first task takes, and a count the
// core does not take, or inputs beyond their banks, fails the run.
bool stream_bank_counts(rk_npu_iommu_domain* domain) {
    struct Shape { int M, N, K, banks; };
    const Shape shapes[] = {
        {1, 16, 2048, 7},
        {1, 64, 1024, 6},
        {1, 80, 896, 5},
        {1, 32, 4096, 4},
        {1, 48, 3200, 3},
        {1, 48, 4096, 2},
        {1, 80, 2496, 1},
        {1, 64, 4096, 6},   // eight banks of weights, a whole ring of K
        {1, 128, 2176, 6},  // 34 K blocks
        {1, 896, 768, 6},
        {64, 896, 768, 6},
        {1, 112, 2304, 6},  // 36 blocks from seven column groups on
        {1, 96, 2560, 6},   // 40 blocks from six
        {1, 80, 3072, 6},   // 48 blocks from five
        {1, 80, 2560, 5},   // the same three lengths with fewer column groups
        {1, 96, 2432, 5},
        {1, 112, 2240, 5},
        {1, 80, 3200, 5},   // the K blocks the core rejects with six
        {13, 80, 3584, 5},
        {1, 300, 4032, 5},
        {16, 48, 4096, 2},  // two banks of inputs exactly: the narrow count holds
        {17, 48, 4096, 6},  // one row more takes six banks
        {64, 48, 4096 + 512, 6},
        {32, 48, 3072, 3},
        {36, 48, 3072, 6},
        {65, 48, 3072, 6},  // two row parts, the second back on the narrow count
        {48, 80, 2240, 6},
        {96, 80, 1536, 6},
        {128, 80, 1024, 5},
        {65, 80, 2496, 5},  // more inputs than one bank holds, and no six for 39 blocks
        {96, 112, 2496, 5},
        {200, 300, 3200, 5},  // row parts cut to what five banks hold
        {4, 8224, 64, 6},   // every column chunk keeps the banks of the whole N
        {64, 8224, 2496, 5},
    };
    bool ok = true;
    for (const Shape& shape : shapes) {
        const QuantCase c = make_case(shape.M, shape.N, shape.K, 8, false);
        auto* packed = resident_handle(domain, c, 0, 0);
        char what[80];
        std::snprintf(what, sizeof what, "input banks %d M=%d N=%d K=%d", shape.banks, shape.M,
                      shape.N, shape.K);
        if (!packed) {
            std::printf("%s create/upload failed\n", what);
            ok = false;
            continue;
        }
        ok &= resident_rows(domain, c, shape.M, packed, what);
        rk_npu_rk3562_quant_b_free(packed);
    }
    return ok;
}

// Explicit tiles keep the tiled runner: every tile a caller may pick, with
// decode and prefill rows on the same weights.
bool resident_tiled(rk_npu_iommu_domain* domain) {
    constexpr int N = 145, K = 1153;
    bool ok = true;
    for (int bits : {4, 8})
        for (int tile_n : {16, 48, 128, 256})
            for (int k_tile : {0, 64, 512, 1024}) {
                const QuantCase c = make_case(129, N, K, bits, false);
                auto* packed = resident_handle(domain, c, k_tile, tile_n);
                if (!packed) {
                    std::printf("tiled create/upload failed bits=%d tile_n=%d k_tile=%d\n",
                                bits, tile_n, k_tile);
                    ok = false;
                    continue;
                }
                char what[80];
                std::snprintf(what, sizeof what, "tiled bits=%d tile_n=%d k_tile=%d", bits, tile_n, k_tile);
                for (int rows : {1, 17, 129}) ok &= resident_rows(domain, c, rows, packed, what);
                rk_npu_rk3562_quant_b_free(packed);
            }
    return ok;
}

// f16 -> f32.
float half_to_float(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000) << 16, exponent = (bits >> 10) & 0x1f;
    const uint32_t fraction = bits & 0x3ff;
    if (exponent == 0) return std::ldexp(float(fraction), -24) * (sign ? -1.0f : 1.0f);
    const uint32_t out = sign | fraction * 0x2000u + (exponent == 31 ? 0x7f800000u : (exponent + 112) * 0x800000u);
    float value;
    std::memcpy(&value, &out, sizeof value);
    return value;
}

// Unpacked weights above one K tile.  The tile cap of the tiled runner is a
// whole number of K blocks; an unaligned cap used to misplace every column
// group but the first of the other tiles.
bool unpacked_split_k(rk_npu_iommu_domain* domain) {
    struct Shape { int M, N, K; };
    const Shape shapes[] = {
        {1, 65, 1153},     // one tile below the cap: four rows, 23 K blocks
        {13, 65, 1153},    // one tile: 16 rows, 21 K blocks
        {13, 65, 2048},    // two tiles
        {13, 65, 3200},    // three tiles
        {17, 65, 4096 + 64},
        {13, 300, 1153},   // three column tiles
        {2, 300, 2048},
    };
    bool ok = true;
    for (const Shape& shape : shapes)
        for (int bits : {4, 8})
            for (bool static_scale : {false, true}) {
                const QuantCase c = make_case(shape.M, shape.N, shape.K, bits, static_scale);
                const float* sa = static_scale ? c.scales_a.data() : nullptr;
                std::vector<float> unpacked(size_t(shape.M) * shape.N), resident(unpacked.size());
                const int plain = rk_npu_rk3562_quant_f32(domain, shape.M, shape.N, shape.K, bits,
                                                           c.a.data(), c.b.data(), sa, c.scales_b.data(),
                                                           unpacked.data());
                auto* packed = resident_handle(domain, c, 0, 0);
                const int run = packed ? rk_npu_rk3562_quant_f32_packed(
                    domain, shape.M, shape.N, shape.K, bits, c.a.data(), sa, packed,
                    c.scales_b.data(), resident.data()) : RK_NPU_ERR_PARAM;
                char what[96];
                std::snprintf(what, sizeof what, "unpacked bits=%d static=%d M=%d N=%d K=%d",
                              bits, int(static_scale), shape.M, shape.N, shape.K);
                if (plain || run || unpacked != resident) {
                    std::printf("%s: unpacked rc=%d resident rc=%d equal=%d\n", what, plain, run,
                                int(unpacked == resident));
                    ok = false;
                } else if (!static_scale) {
                    ok &= quant_matches_cpu(c, shape.M, unpacked.data(), what);
                }
                if (packed) rk_npu_rk3562_quant_b_free(packed);
            }
    return ok;
}

// The f16 entry points take halves in and write halves.  Both weight layouts
// return the same halves, and those are the f32 results rounded.
bool resident_f16(rk_npu_iommu_domain* domain) {
    constexpr int M = 13, N = 65, K = 1153;
    std::vector<uint16_t> a(size_t(M) * K);
    std::vector<float> scales_a(M);
    for (size_t i = 0; i < a.size(); ++i)
        a[i] = uint16_t((i % 3 ? 0u : 0x8000u) | uint32_t(5 + i % 10) << 10 | uint32_t(i * 53 % 1024));
    for (int m = 0; m < M; ++m) scales_a[m] = 0.002f + 0.0002f * float(m % 5);
    QuantCase c = make_case(M, N, K, 8, false);
    for (size_t i = 0; i < a.size(); ++i) c.a[i] = half_to_float(a[i]);
    auto* packed = resident_handle(domain, c, 0, 0);
    if (!packed) return false;
    std::vector<uint16_t> expected(size_t(M) * N), actual(expected.size());
    std::vector<float> reference(expected.size());
    bool ok = true;
    const float* row_scales[] = {nullptr, scales_a.data()};
    for (const float* static_scale : row_scales) {
        const int run = rk_npu_rk3562_quant_f32_packed(domain, M, N, K, 8, c.a.data(), static_scale,
                                                       packed, c.scales_b.data(), reference.data());
        const int reference_rc = rk_npu_rk3562_quant_f16(domain, M, N, K, 8, a.data(), c.b.data(),
                                                         static_scale, c.scales_b.data(), expected.data());
        const int plain = rk_npu_rk3562_quant_f16_packed(domain, M, N, K, 8, a.data(), static_scale,
                                                         packed, c.scales_b.data(), actual.data());
        if (run || reference_rc || plain || actual != expected) {
            std::printf("f16 entry points: f32 packed=%d f16 unpacked=%d f16 packed=%d equal=%d\n",
                        run, reference_rc, plain, int(actual == expected));
            ok = false;
        }
        // A half keeps eleven significant bits.
        for (size_t i = 0; i < expected.size(); ++i)
            ok &= std::abs(half_to_float(actual[i]) - reference[i]) <= 2e-3f * (1 + std::abs(reference[i]));
    }
    rk_npu_rk3562_quant_b_free(packed);
    return ok;
}

bool packed_guards(rk_npu_iommu_domain* domain) {
    std::vector<int8_t> codes(16 * 16, 1);
    codes[3] = 9;
    std::vector<float> scale(16, 0.125f), a(16), out(16);
    if (rk_npu_rk3562_quant_b_create(domain, 16, 16, 4, 0, 24)) return false;
    if (rk_npu_rk3562_quant_b_create(domain, 16, 16, 4, 0, 32) == nullptr) return false;
    auto* packed = rk_npu_rk3562_quant_b_create(domain, 16, 16, 4, 0, 16);
    if (!packed) return false;
    const bool rejected = rk_npu_rk3562_quant_b_upload(packed, codes.data()) == RK_NPU_ERR_PARAM;
    codes[3] = 7;
    const bool uploaded = rk_npu_rk3562_quant_b_upload(packed, codes.data()) == RK_NPU_OK;
    const bool wrong_bits =
        rk_npu_rk3562_quant_f32_packed(domain, 1, 16, 16, 8, a.data(), nullptr, packed,
                                       scale.data(), out.data()) == RK_NPU_ERR_PARAM;
    const bool wrong_shape =
        rk_npu_rk3562_quant_f32_packed(domain, 1, 15, 16, 4, a.data(), nullptr, packed,
                                       scale.data(), out.data()) == RK_NPU_ERR_PARAM;
    rk_npu_rk3562_quant_b_free(packed);
    return rejected && uploaded && wrong_bits && wrong_shape;
}

bool packed_roundtrip(rk_npu_iommu_domain* domain) {
    constexpr int M = 3, N = 40, K = 33;
    std::vector<float> a(size_t(M) * K), scales_b(N, 0.0078125f), c1(size_t(M) * N), c2(c1.size());
    std::vector<int8_t> b(size_t(K) * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i * 19 % 29) - 14) / 8;
    for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i * 7 % 16) - 8);
    auto* first = rk_npu_rk3562_quant_b_create(domain, N, K, 4, 0, 0);
    auto* second = rk_npu_rk3562_quant_b_create(domain, N, K, 4, 0, 0);
    if (!first || !second) return false;
    rk_npu_rk3562_quant_b_info info{};
    bool ok = rk_npu_rk3562_quant_b_upload(first, b.data()) == RK_NPU_OK &&
              rk_npu_rk3562_quant_b_info_get(first, &info) == RK_NPU_OK &&
              info.N == N && info.K == K && info.weight_bits == 4 && info.bytes > 0 &&
              rk_npu_rk3562_quant_f32_packed(domain, M, N, K, 4, a.data(), nullptr, first,
                                             scales_b.data(), c1.data()) == RK_NPU_OK;
    std::vector<uint8_t> host(info.bytes);
    ok &= rk_npu_rk3562_quant_b_export(first, host.data()) == RK_NPU_OK &&
          rk_npu_rk3562_quant_b_import(second, host.data()) == RK_NPU_OK &&
          rk_npu_rk3562_quant_f32_packed(domain, M, N, K, 4, a.data(), nullptr, second,
                                         scales_b.data(), c2.data()) == RK_NPU_OK &&
          c1 == c2;
    rk_npu_rk3562_quant_b_free(first);
    rk_npu_rk3562_quant_b_free(second);
    return ok;
}

bool flatquant_roundtrip(rk_npu_iommu_domain* domain) {
    constexpr int M = 5, N = 7, K = 33;
    std::vector<float> a(size_t(M) * K), w_scale(N, 0.0625f);
    std::vector<int8_t> b(size_t(K) * N);
    std::vector<float> c1(size_t(M) * N), c2(c1.size());
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i * 13 % 29) - 14) / 16;
    for (size_t i = 0; i < b.size(); ++i) b[i] = int8_t(int(i * 7 % 16) - 8);
    auto* packed = rk_npu_rk3562_quant_b_create(domain, N, K, 4, 0, 0);
    if (!packed || rk_npu_rk3562_quant_b_upload(packed, b.data()) != RK_NPU_OK) {
        if (packed) rk_npu_rk3562_quant_b_free(packed);
        return false;
    }
    int rc = rk_npu_rk3562_flatquant_f32(domain, M, N, K, a.data(), b.data(), w_scale.data(),
                                         nullptr, c1.data());
    rc |= rk_npu_rk3562_flatquant_f32_packed(domain, M, N, K, a.data(), packed,
                                             w_scale.data(), nullptr, c2.data());
    rk_npu_rk3562_quant_b_free(packed);
    return rc == RK_NPU_OK && c1 == c2;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    auto* ctx = rk_npu_open(nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) {
        std::printf("FAIL device open\n");
        return 2;
    }

    bool ok = true;
    for (int bits : {4, 8})
        for (bool static_scale : {false, true}) {
            std::printf("quant bits=%d static=%d M=1 K=33\n", bits, int(static_scale));
            std::fflush(stdout);
            ok &= quant_case(domain, make_case(1, 40, 33, bits, static_scale), bits, static_scale);
            std::printf("quant bits=%d static=%d M=17 K=33\n", bits, int(static_scale));
            std::fflush(stdout);
            ok &= quant_case(domain, make_case(17, 40, 33, bits, static_scale), bits, static_scale);
            std::printf("quant bits=%d static=%d M=3 K=513\n", bits, int(static_scale));
            std::fflush(stdout);
            ok &= quant_case(domain, make_case(3, 40, 513, bits, static_scale), bits, static_scale);
        }
    check(ok, "packed W4/W8 quant matches host weights");
    check(resident_prefill_decode(domain), "resident long-K decode/prefill/decode matches CPU");
    check(resident_shapes(domain), "native-layout weights match CPU across their split shapes");
    check(stream_bank_counts(domain), "native-layout tiles take the input banks of their shape");
    check(resident_tiled(domain), "explicitly tiled resident weights match CPU");
    check(unpacked_split_k(domain), "unpacked weights above one K tile match CPU");
    check(resident_f16(domain), "native-layout f16 entry point matches host weights");
    check(packed_guards(domain), "packed weight guards");
    check(packed_roundtrip(domain), "packed weight info/export/import");
    check(flatquant_roundtrip(domain), "packed FlatQuant matches host weights");

    constexpr int M = 3, K = 35, H = 23, N = 9;
    std::vector<float> a(M * K), scales_gu(H * 2, 0.125f), scales_down(N, 0.0625f);
    std::vector<int8_t> gate_up(K * H * 2), down(H * N);
    for (size_t i = 0; i < a.size(); ++i) a[i] = float(int(i * 17 % 23) - 11) / 16;
    for (size_t i = 0; i < gate_up.size(); ++i) gate_up[i] = int8_t(int(i * 7 % 16) - 8);
    for (size_t i = 0; i < down.size(); ++i) down[i] = int8_t(int(i * 11 % 16) - 8);
    std::vector<float> middle(M * H), middle_packed(middle.size()), c(M * N), c_packed(c.size());
    auto* gu = rk_npu_rk3562_quant_b_create(domain, 2 * H, K, 4, 0, 0);
    auto* dn = rk_npu_rk3562_quant_b_create(domain, N, H, 4, 0, 0);
    ok = gu && dn &&
         rk_npu_rk3562_quant_b_upload(gu, gate_up.data()) == RK_NPU_OK &&
         rk_npu_rk3562_quant_b_upload(dn, down.data()) == RK_NPU_OK &&
         rk_npu_rk3562_w4a8_swiglu(domain, M, H, K, a.data(), gate_up.data(),
                                   scales_gu.data(), middle.data()) == RK_NPU_OK &&
         rk_npu_rk3562_w4a8_swiglu_packed(domain, M, H, K, a.data(), gu,
                                          scales_gu.data(), middle_packed.data()) == RK_NPU_OK &&
         middle == middle_packed &&
         rk_npu_rk3562_w4a8_ffn(domain, M, N, K, H, a.data(), gate_up.data(), scales_gu.data(),
                                down.data(), scales_down.data(), c.data()) == RK_NPU_OK &&
         rk_npu_rk3562_w4a8_ffn_packed(domain, M, N, K, H, a.data(), gu, scales_gu.data(),
                                       dn, scales_down.data(), c_packed.data()) == RK_NPU_OK &&
         c == c_packed;
    check(ok, "packed SwiGLU and FFN match host weights");
    if (gu) rk_npu_rk3562_quant_b_free(gu);
    if (dn) rk_npu_rk3562_quant_b_free(dn);

    constexpr int Rows = 2, HMoe = 31, IMoe = 17, Experts = 2, Slots = 3;
    std::vector<float> ma(Rows * HMoe, 0), mc(Rows * HMoe, 0), mc_packed(mc.size());
    std::vector<float> mscales_gu(2 * IMoe, 0.0625f), mscales_down(HMoe, 0.03125f);
    std::vector<int8_t> mcode(Rows * HMoe);
    std::vector<int8_t> mgu[Experts], mdown[Experts];
    std::vector<float> mrow_scales = {0.00390625f, 0.015625f};
    rk_npu_rk3562_quant_b* hgu[Experts]{};
    rk_npu_rk3562_quant_b* hdown[Experts]{};
    rk_npu_rk3562_expert host_experts[Experts]{};
    rk_npu_rk3562_expert_packed packed_experts[Experts]{};
    const int32_t ids[Rows * Slots] = {0, 0, 1, 1, 0, 1};
    const float routes[Rows * Slots] = {0.125f, 0.25f, 0.625f, 0.5f, 0.0f, 0.5f};
    for (size_t i = 0; i < ma.size(); ++i) {
        ma[i] = float(int(i * 11 % 19) - 9) / 16;
        mcode[i] = int8_t(int(i * 23 % 256) - 128);
    }
    ok = true;
    for (int e = 0; e < Experts; ++e) {
        const int bits = e == 0 ? 8 : 4;
        const int bound = 1 << (bits - 1);
        mgu[e].resize(HMoe * IMoe * 2);
        mdown[e].resize(IMoe * HMoe);
        for (size_t i = 0; i < mgu[e].size(); ++i) mgu[e][i] = int8_t(int(i * 7 % (2 * bound)) - bound);
        for (size_t i = 0; i < mdown[e].size(); ++i) mdown[e][i] = int8_t(int(i * 11 % (2 * bound)) - bound);
        host_experts[e] = {bits, mgu[e].data(), mscales_gu.data(), mdown[e].data(), mscales_down.data()};
        hgu[e] = rk_npu_rk3562_quant_b_create(domain, 2 * IMoe, HMoe, bits, 0, 0);
        hdown[e] = rk_npu_rk3562_quant_b_create(domain, HMoe, IMoe, bits, 0, 0);
        ok &= hgu[e] && hdown[e] &&
              rk_npu_rk3562_quant_b_upload(hgu[e], mgu[e].data()) == RK_NPU_OK &&
              rk_npu_rk3562_quant_b_upload(hdown[e], mdown[e].data()) == RK_NPU_OK;
        packed_experts[e] = {bits, hgu[e], mscales_gu.data(), hdown[e], mscales_down.data()};
    }
    auto* workspace = rk_npu_rk3562_moe_workspace_create(domain, HMoe, IMoe);
    ok &= workspace != nullptr;
    ok &= rk_npu_rk3562_moe_f32(domain, Rows, HMoe, IMoe, ma.data(), Experts, host_experts,
                                &host_experts[0], Slots, ids, routes, mc.data()) == RK_NPU_OK;
    ok &= rk_npu_rk3562_moe_f32_packed(domain, Rows, HMoe, IMoe, ma.data(), Experts,
                                       packed_experts, &packed_experts[0], Slots, ids, routes,
                                       mc_packed.data(), workspace) == RK_NPU_OK;
    if (mc != mc_packed) {
        double worst = 0;
        size_t at = 0;
        for (size_t i = 0; i < mc.size(); ++i)
            if (std::fabs(double(mc[i]) - mc_packed[i]) > worst) { worst = std::fabs(double(mc[i]) - mc_packed[i]); at = i; }
        std::printf("MoE f32 mismatch at %zu host=%g packed=%g diff=%g\n",
                    at, mc[at], mc_packed[at], worst);
    }
    ok &= mc == mc_packed;
    mc_packed.assign(mc_packed.size(), 0.0f);
    const int i8_host = rk_npu_rk3562_moe_i8(domain, Rows, HMoe, IMoe, mcode.data(), mrow_scales.data(),
                               Experts, host_experts, &host_experts[0], Slots, ids, routes,
                               mc.data());
    const int i8_packed = rk_npu_rk3562_moe_i8_packed(domain, Rows, HMoe, IMoe, mcode.data(),
                                      mrow_scales.data(), Experts, packed_experts,
                                      &packed_experts[0], Slots, ids, routes,
                                      mc_packed.data(), workspace);
    if (i8_host != RK_NPU_OK || i8_packed != RK_NPU_OK) {
        std::printf("MoE i8 rc host=%d packed=%d\n", i8_host, i8_packed);
        ok = false;
    } else if (mc != mc_packed) {
        double worst = 0;
        size_t at = 0;
        for (size_t i = 0; i < mc.size(); ++i)
            if (std::fabs(double(mc[i]) - mc_packed[i]) > worst) { worst = std::fabs(double(mc[i]) - mc_packed[i]); at = i; }
        std::printf("MoE i8 mismatch at %zu host=%g packed=%g diff=%g\n",
                    at, mc[at], mc_packed[at], worst);
        ok = false;
    }
    check(ok, "packed MoE FP32/INT8 match host weights with workspace");

    auto* wrong_workspace = rk_npu_rk3562_moe_workspace_create(domain, HMoe + 1, IMoe);
    const bool wrong_ws =
        rk_npu_rk3562_moe_f32_packed(domain, Rows, HMoe, IMoe, ma.data(), Experts,
                                     packed_experts, &packed_experts[0], Slots, ids, routes,
                                     mc_packed.data(), wrong_workspace) == RK_NPU_ERR_PARAM;
    rk_npu_rk3562_moe_workspace_free(wrong_workspace);
    check(wrong_ws, "workspace shape guard");

    constexpr int BigRows = 130;
    std::vector<float> big_a(BigRows * HMoe), big_ref(BigRows * HMoe), big_out(big_ref.size());
    std::vector<int32_t> big_ids(BigRows * Slots);
    std::vector<float> big_routes(BigRows * Slots);
    for (size_t i = 0; i < big_a.size(); ++i) big_a[i] = float(int(i * 13 % 29) - 14) / 16;
    for (int i = 0; i < BigRows * Slots; ++i) {
        big_ids[i] = (i * 7) % Experts;
        big_routes[i] = i % 5 == 0 ? 0.0f : 0.125f * float(i % 7 + 1);
    }
    bool big_ok = true;
    for (int row = 0; row < BigRows; ++row)
        big_ok &= rk_npu_rk3562_moe_f32(domain, 1, HMoe, IMoe,
                                        big_a.data() + size_t(row) * HMoe, Experts, host_experts,
                                        &host_experts[0], Slots, big_ids.data() + size_t(row) * Slots,
                                        big_routes.data() + size_t(row) * Slots,
                                        big_ref.data() + size_t(row) * HMoe) == RK_NPU_OK;
    big_ok &= rk_npu_rk3562_moe_f32(domain, BigRows, HMoe, IMoe, big_a.data(), Experts,
                                    host_experts, &host_experts[0], Slots, big_ids.data(),
                                    big_routes.data(), big_out.data()) == RK_NPU_OK &&
              big_out == big_ref;
    big_out.assign(big_out.size(), 0.0f);
    big_ok &= rk_npu_rk3562_moe_f32_packed(domain, BigRows, HMoe, IMoe, big_a.data(), Experts,
                                           packed_experts, &packed_experts[0], Slots,
                                           big_ids.data(), big_routes.data(), big_out.data(),
                                           workspace) == RK_NPU_OK &&
              big_out == big_ref;
    check(big_ok, "grouped MoE matches per-row calls for 130 rows");

    if (bench) {
        constexpr int BM = 8, BK = 512, BH = 768, BN = 512, BE = 4, BTop = 2;
        const int blocks = BM * BTop + BM;
        std::vector<float> ba(BM * BK), bc(BM * BN);
        std::vector<float> bscales_gu(2 * BH, 0.01f), bscales_down(BN, 0.01f);
        std::vector<int8_t> bcode(BM * BK);
        std::vector<std::vector<int8_t>> bgu(BE), bdown(BE);
        std::vector<rk_npu_rk3562_quant_b*> bhgu(BE), bhdown(BE);
        std::vector<rk_npu_rk3562_expert> bhost(BE);
        std::vector<rk_npu_rk3562_expert_packed> bpacked(BE);
        std::vector<int32_t> bids(BM * BTop);
        std::vector<float> broutes(BM * BTop, 1.0f);
        for (size_t i = 0; i < ba.size(); ++i) {
            ba[i] = float(int(i * 13 % 101) - 50) / 50;
            bcode[i] = int8_t(int(i * 17 % 256) - 128);
        }
        for (int e = 0; e < BE; ++e) {
            bgu[e].resize(size_t(BK) * 2 * BH);
            bdown[e].resize(size_t(BH) * BN);
            for (size_t i = 0; i < bgu[e].size(); ++i) bgu[e][i] = int8_t(int(i * 3 % 16) - 8);
            for (size_t i = 0; i < bdown[e].size(); ++i) bdown[e][i] = int8_t(int(i * 5 % 16) - 8);
            bhost[e] = {4, bgu[e].data(), bscales_gu.data(), bdown[e].data(), bscales_down.data()};
            bhgu[e] = rk_npu_rk3562_quant_b_create(domain, 2 * BH, BK, 4, 0, 0);
            bhdown[e] = rk_npu_rk3562_quant_b_create(domain, BN, BH, 4, 0, 0);
            if (!bhgu[e] || !bhdown[e] ||
                rk_npu_rk3562_quant_b_upload(bhgu[e], bgu[e].data()) != RK_NPU_OK ||
                rk_npu_rk3562_quant_b_upload(bhdown[e], bdown[e].data()) != RK_NPU_OK)
                ok = false;
            bpacked[e] = {4, bhgu[e], bscales_gu.data(), bhdown[e], bscales_down.data()};
        }
        for (int i = 0; i < BM * BTop; ++i) bids[i] = i % BE;
        auto* bws = rk_npu_rk3562_moe_workspace_create(domain, BK, BH);
        const int reps = 5;
        double t0 = now_ms();
        for (int i = 0; i < reps; ++i)
            ok &= rk_npu_rk3562_moe_f32(domain, BM, BK, BH, ba.data(), BE, bhost.data(),
                                        &bhost[0], BTop, bids.data(), broutes.data(),
                                        bc.data()) == RK_NPU_OK;
        const double host_ms = (now_ms() - t0) / reps;
        t0 = now_ms();
        for (int i = 0; i < reps; ++i)
            ok &= rk_npu_rk3562_moe_f32_packed(domain, BM, BK, BH, ba.data(), BE, bpacked.data(),
                                               &bpacked[0], BTop, bids.data(), broutes.data(),
                                               bc.data(), bws) == RK_NPU_OK;
        const double packed_ms = (now_ms() - t0) / reps;
        std::printf("MoE rows=%d top=%d experts=%d hidden=%d intermediate=%d blocks=%d "
                    "host=%.1f ms packed=%.1f ms\n",
                    BM, BTop, BE, BK, BH, blocks, host_ms, packed_ms);
        rk_npu_rk3562_moe_workspace_free(bws);
        for (int e = 0; e < BE; ++e) {
            if (bhgu[e]) rk_npu_rk3562_quant_b_free(bhgu[e]);
            if (bhdown[e]) rk_npu_rk3562_quant_b_free(bhdown[e]);
        }
        check(ok, "packed MoE benchmark");

    {
        constexpr int QN = 1536, QK = 512;
        std::vector<float> qa(QK, 0.125f), qc(QN), qscales(QN, 0.0078125f);
        std::vector<int8_t> qb(size_t(QK) * QN);
        for (size_t i = 0; i < qb.size(); ++i) qb[i] = int8_t(int(i * 29 % 16) - 8);
        auto* qh = rk_npu_rk3562_quant_b_create(domain, QN, QK, 4, 0, 0);
        bool qok = qh && rk_npu_rk3562_quant_b_upload(qh, qb.data()) == RK_NPU_OK;
        const int reps = 50;
        double start = now_ms();
        for (int i = 0; i < reps; ++i)
            qok &= rk_npu_rk3562_quant_f32(domain, 1, QN, QK, 4, qa.data(), qb.data(), nullptr,
                                           qscales.data(), qc.data()) == RK_NPU_OK;
        const double host_ms = (now_ms() - start) / reps;
        start = now_ms();
        for (int i = 0; i < reps; ++i)
            qok &= rk_npu_rk3562_quant_f32_packed(domain, 1, QN, QK, 4, qa.data(), nullptr, qh,
                                                  qscales.data(), qc.data()) == RK_NPU_OK;
        const double packed_ms = (now_ms() - start) / reps;
        std::printf("W4A8 M=1 N=%d K=%d host=%.3f ms packed=%.3f ms\n",
                    QN, QK, host_ms, packed_ms);
        if (qh) rk_npu_rk3562_quant_b_free(qh);
        check(qok, "packed W4A8 decode benchmark");
    }
    }

    rk_npu_rk3562_moe_workspace_free(workspace);
    for (int e = 0; e < Experts; ++e) {
        if (hgu[e]) rk_npu_rk3562_quant_b_free(hgu[e]);
        if (hdown[e]) rk_npu_rk3562_quant_b_free(hdown[e]);
    }
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    std::printf("%s\n", g_failures ? "RESULT FAIL" : "RESULT PASS");
    return g_failures ? 1 : 0;
}
