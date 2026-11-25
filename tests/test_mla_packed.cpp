#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main() {
    constexpr int Q = 2, S = 3, H = 16, Latent = 512, L = 128, Rope = 64, D = L + Rope;
    auto* ctx = rk_npu_open(nullptr);
    auto* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    if (!domain) return 2;
    std::vector<uint16_t> q(Q*H*D), latent(S*Latent), rope(S*Rope), w(H*2*L*Latent);
    std::vector<float> gate(Q*H), host(Q*H*L), packed(Q*H*L);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i*11%31)-15)/16);
    for (size_t i = 0; i < latent.size(); ++i) latent[i] = float_to_half(float(int(i*17%23)-11)/16);
    for (size_t i = 0; i < rope.size(); ++i) rope[i] = float_to_half(float(int(i*7%19)-9)/16);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = float(int(i%5)-2)/4;
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < L; ++d) {
            w[(h*2*L+d)*Latent+(h+d)%Latent] = float_to_half(0.5f);
            w[(h*2*L+L+d)*Latent+(2*h+3*d)%Latent] = float_to_half(-0.25f);
        }
    }
    auto* weights = rk_npu_rk3562_mla_weights_create(domain, w.data());
    int rc = weights ? 0 : RK_NPU_ERR_NOMEM;
    rc |= rk_npu_rk3562_mla_expanded_f16(domain, Q, S, q.data(), latent.data(), rope.data(),
                                         w.data(), gate.data(), 1, nullptr, host.data());
    rc |= rk_npu_rk3562_mla_expanded_f16_packed(domain, Q, S, q.data(), latent.data(),
                                                rope.data(), weights, gate.data(), 1, nullptr,
                                                packed.data());
    double expanded_diff = 0;
    for (size_t i = 0; i < host.size(); ++i)
        expanded_diff = std::max(expanded_diff, std::fabs(double(host[i]) - packed[i]));
    std::printf("expanded packed diff=%g rc=%d\n", expanded_diff, rc);

    rc |= rk_npu_rk3562_mla_absorbed_f16(domain, Q, S, q.data(), latent.data(), rope.data(),
                                         w.data(), gate.data(), 1, nullptr, host.data());
    rc |= rk_npu_rk3562_mla_absorbed_f16_packed(domain, Q, S, q.data(), latent.data(),
                                                rope.data(), weights, gate.data(), 1, nullptr,
                                                packed.data());
    double absorbed_diff = 0;
    for (size_t i = 0; i < host.size(); ++i)
        absorbed_diff = std::max(absorbed_diff, std::fabs(double(host[i]) - packed[i]));
    std::printf("absorbed packed diff=%g rc=%d\n", absorbed_diff, rc);

    const int reps = 10;
    double start = now_ms();
    for (int i = 0; i < reps; ++i)
        rc |= rk_npu_rk3562_mla_absorbed_f16(domain, Q, S, q.data(), latent.data(),
                                             rope.data(), w.data(), gate.data(), 1, nullptr,
                                             host.data());
    const double host_ms = (now_ms() - start) / reps;
    start = now_ms();
    for (int i = 0; i < reps; ++i)
        rc |= rk_npu_rk3562_mla_absorbed_f16_packed(domain, Q, S, q.data(), latent.data(),
                                                    rope.data(), weights, gate.data(), 1,
                                                    nullptr, packed.data());
    const double packed_ms = (now_ms() - start) / reps;
    std::printf("absorbed host=%.3f ms packed=%.3f ms\n", host_ms, packed_ms);

    rk_npu_rk3562_mla_weights_free(weights);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    return (rc || expanded_diff > 1e-5 || absorbed_diff > 1e-5) ? 1 : 0;
}
