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
    int M, N, K;
    std::vector<float> a;
    std::vector<float> scales_a;
    std::vector<int8_t> b;
    std::vector<float> scales_b;
};

QuantCase make_case(int M, int N, int K, int bits, bool static_scale) {
    QuantCase c;
    c.M = M; c.N = N; c.K = K;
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
