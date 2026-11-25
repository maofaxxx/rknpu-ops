#include "rk_npu_rk3562.h"
#include "../src/rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

namespace {

using rknpu2_matmul_open::bits::float_to_half;

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d %s\n", __func__, __LINE__, #expr); return false; } } while (false)

bool attention_cache(rk_npu_iommu_domain* domain, int K = 259) {
    // Exercise promotion, tail tiles, and reuse after truncation.
    constexpr int H = 4, KV = 2, D = 33, Q = 2, Prefix = 31;
    std::unique_ptr<rk_npu_rk3562_kv_cache, decltype(&rk_npu_rk3562_kv_cache_free)>
        cache(rk_npu_rk3562_kv_cache_create(domain, K, KV, D), rk_npu_rk3562_kv_cache_free);
    REQUIRE(cache);
    std::vector<uint16_t> q(H * Q * D), k(KV * K * D), v(k.size());
    std::vector<uint16_t> prefix_k(KV * Prefix * D), prefix_v(prefix_k.size());
    std::vector<uint16_t> tail_k(KV * (K - Prefix) * D), tail_v(tail_k.size());
    std::vector<float> expected(q.size()), output(q.size());
    std::vector<uint8_t> mask(Q * K);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i % 11) - 5) / 8);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = float_to_half(float(int(i * 13 % 19) - 9) / 16);
        v[i] = float_to_half(float(int(i * 7 % 17) - 8) / 16);
    }
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = i >= K && i % 5;
    for (int h = 0; h < KV; ++h) {
        std::copy_n(k.data() + h*K*D, Prefix*D, prefix_k.data() + h*Prefix*D);
        std::copy_n(v.data() + h*K*D, Prefix*D, prefix_v.data() + h*Prefix*D);
        std::copy_n(k.data() + (h*K+Prefix)*D, (K-Prefix)*D, tail_k.data() + h*(K-Prefix)*D);
        std::copy_n(v.data() + (h*K+Prefix)*D, (K-Prefix)*D, tail_v.data() + h*(K-Prefix)*D);
    }
    REQUIRE(!rk_npu_rk3562_kv_cache_load(cache.get(), Prefix, prefix_k.data(), prefix_v.data()));
    REQUIRE(!rk_npu_rk3562_kv_cache_append(cache.get(), K-Prefix, tail_k.data(), tail_v.data()));
    REQUIRE(rk_npu_rk3562_kv_cache_length(cache.get()) == K);
    REQUIRE(rk_npu_rk3562_kv_cache_append(cache.get(), 1, tail_k.data(), tail_v.data()) == RK_NPU_ERR_NOMEM);
    const uint16_t valid = prefix_k[0];
    prefix_k[0] = 0x7e00u;
    REQUIRE(rk_npu_rk3562_kv_cache_load(cache.get(), Prefix, prefix_k.data(), prefix_v.data()) == RK_NPU_ERR_PARAM);
    REQUIRE(rk_npu_rk3562_kv_cache_length(cache.get()) == K);
    prefix_k[0] = valid;
    REQUIRE(!rk_npu_rk3562_attention_f16(domain,H,KV,Q,K,D,q.data(),k.data(),v.data(),0,33,mask.data(),expected.data()));
    REQUIRE(!rk_npu_rk3562_attention_cached_f16(cache.get(),H,Q,q.data(),0,33,mask.data(),output.data()));
    REQUIRE(output == expected);
    REQUIRE(!rk_npu_rk3562_kv_cache_truncate(cache.get(), Prefix));
    REQUIRE(!rk_npu_rk3562_attention_f16(domain,H,KV,Q,Prefix,D,q.data(),prefix_k.data(),prefix_v.data(),0,-1,nullptr,expected.data()));
    REQUIRE(!rk_npu_rk3562_attention_cached_f16(cache.get(),H,Q,q.data(),0,-1,nullptr,output.data()));
    REQUIRE(output == expected);
    const auto original_tail = tail_v[0];
    v[Prefix * D] = tail_v[0] = float_to_half(5);
    REQUIRE(original_tail != tail_v[0]);
    REQUIRE(!rk_npu_rk3562_kv_cache_append(cache.get(), K-Prefix, tail_k.data(), tail_v.data()));
    REQUIRE(!rk_npu_rk3562_attention_f16(domain,H,KV,Q,K,D,q.data(),k.data(),v.data(),0,-1,nullptr,expected.data()));
    REQUIRE(!rk_npu_rk3562_attention_cached_f16(cache.get(),H,Q,q.data(),0,-1,nullptr,output.data()));
    REQUIRE(output == expected);
    REQUIRE(!rk_npu_rk3562_kv_cache_load(cache.get(), 0, nullptr, nullptr));
    REQUIRE(rk_npu_rk3562_kv_cache_length(cache.get()) == 0);
    std::puts("Attention cache load/append/truncate/rewrite/masks and multi-chain GEMM PASS");
    return true;
}

bool mla_cache(rk_npu_iommu_domain* domain, bool absorbed, int K = 3) {
    constexpr int H = 16, Q = 2, QK = 192, D = 128, L = 512, R = 64;
    std::vector<uint16_t> q(Q * H * QK), latent(K * L), rope(K * R), w(H * 2 * D * L);
    std::vector<float> gate(Q*H), expected(Q*H*D), output(expected.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = float_to_half(float(int(i%17)-8)/8);
    for (size_t i = 0; i < latent.size(); ++i) latent[i] = float_to_half(float(int(i%11)-5)/8);
    for (size_t i = 0; i < rope.size(); ++i) rope[i] = float_to_half(float(int(i%13)-6)/8);
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = float(int(i % 5) - 2) / 2;
    for (int h = 0; h < H; ++h)
        for (int c = 0; c < 2 * D; ++c)
            w[(h * 2 * D + c) * L + (h + c * 3) % L] = float_to_half(0.5f);
    std::unique_ptr<rk_npu_rk3562_mla_cache, decltype(&rk_npu_rk3562_mla_cache_free)>
        cache(rk_npu_rk3562_mla_cache_create(domain,K,absorbed,w.data()), rk_npu_rk3562_mla_cache_free);
    REQUIRE(cache);
    const auto run = absorbed ? rk_npu_rk3562_mla_absorbed_f16 : rk_npu_rk3562_mla_expanded_f16;
    REQUIRE(!rk_npu_rk3562_mla_cache_load(cache.get(), K-1, latent.data(), rope.data()));
    REQUIRE(!rk_npu_rk3562_mla_cache_append(cache.get(), 1, latent.data()+(K-1)*L, rope.data()+(K-1)*R));
    REQUIRE(rk_npu_rk3562_mla_cache_length(cache.get()) == K);
    auto equal_prefix = [&](int keys, int offset) {
        return !run(domain,Q,keys,q.data(),latent.data(),rope.data(),w.data(),gate.data(),offset,nullptr,expected.data()) &&
               !rk_npu_rk3562_mla_cached_f16(cache.get(),Q,q.data(),gate.data(),offset,nullptr,output.data()) &&
               output == expected;
    };
    REQUIRE(equal_prefix(K, 1));
    REQUIRE(!rk_npu_rk3562_mla_cache_truncate(cache.get(), K-1));
    REQUIRE(equal_prefix(K-1, -1));
    latent[(K-1)*L] = float_to_half(2.0f);
    REQUIRE(!rk_npu_rk3562_mla_cache_append(cache.get(), 1, latent.data()+(K-1)*L, rope.data()+(K-1)*R));
    REQUIRE(equal_prefix(K, -1));
    REQUIRE(rk_npu_rk3562_mla_cache_load(cache.get(), K+1, latent.data(), rope.data()) == RK_NPU_ERR_NOMEM);
    REQUIRE(rk_npu_rk3562_mla_cache_length(cache.get()) == K);
    std::printf("MLA %s cache load/append/truncate/rewrite PASS\n", absorbed ? "absorbed" : "expanded");
    return true;
}

void gdn_reference(const rk_npu_rk3562_gdn_config& cfg, const std::vector<float>& q,
                   const std::vector<float>& k, const std::vector<float>& v, const std::vector<float>& g,
                   const std::vector<float>& beta, std::vector<double>& s, std::vector<double>& out) {
    for (int t = 0; t < cfg.tokens; ++t)
        for (int h = 0; h < cfg.value_heads; ++h) {
            const int kh = cfg.head_mapping == RK_NPU_GDN_HEAD_INTERLEAVED ? h % cfg.key_heads :
                           h / (cfg.value_heads / cfg.key_heads);
            const size_t qoff = (size_t(t) * cfg.key_heads + kh) * cfg.key_dim;
            const double decay = std::exp(double(g[t * cfg.value_heads + h]));
            for (int d = 0; d < cfg.value_dim; ++d) {
                const size_t so = (size_t(h) * cfg.value_dim + d) * cfg.key_dim;
                const size_t oi = (size_t(t) * cfg.value_heads + h) * cfg.value_dim + d;
                double predict = 0.0, result = 0.0;
                for (int i = 0; i < cfg.key_dim; ++i) {
                    s[so+i] *= decay;
                    predict += s[so+i] * k[qoff+i];
                }
                const double delta = beta[t * cfg.value_heads + h] * (v[oi] - predict);
                for (int i = 0; i < cfg.key_dim; ++i) {
                    s[so+i] += delta * k[qoff+i];
                    result += s[so+i] * q[qoff+i];
                }
                out[oi] = result / std::sqrt(double(cfg.key_dim));
            }
        }
}

bool near(const std::vector<float>& actual, const std::vector<double>& expected, double tolerance) {
    for (size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(actual[i] - expected[i]);
        if (!(error <= tolerance * (1.0 + std::abs(expected[i])))) {
            std::fprintf(stderr, "index %zu got %.10g expected %.10g tolerance %g\n",
                         i, actual[i], expected[i], tolerance);
            return false;
        }
    }
    return true;
}

bool gdn_case(rk_npu_iommu_domain* domain, const rk_npu_rk3562_gdn_config& cfg) {
    const int Q = cfg.key_heads * cfg.key_dim, V = cfg.value_heads * cfg.value_dim;
    std::vector<float> q(cfg.tokens*Q), k(q.size()), v(cfg.tokens*V),
        gates(cfg.tokens*cfg.value_heads), beta(gates.size()), initial(V*cfg.key_dim),
        state(initial.size()), out(v.size()), split_out(v.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = float(int(i * 19 % 31) - 15) / 181;
        k[i] = float(int(i * 7 % 23) - 11) / 137;
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int(i * 13 % 37) - 18) / 51;
    for (size_t i = 0; i < gates.size(); ++i) {
        gates[i] = i == 2 ? -std::numeric_limits<float>::infinity() : -float(i % 7) / 17;
        beta[i] = float(i % 8) / 7;
    }
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = float(int(i * 11 % 29) - 14) / 113;
    std::vector<double> ref_state(initial.begin(), initial.end()), ref_out(out.size());
    gdn_reference(cfg, q,k,v,gates,beta,ref_state,ref_out);
    REQUIRE(!rk_npu_rk3562_gdn(domain,&cfg,q.data(),k.data(),v.data(),gates.data(),beta.data(),
                              initial.data(),out.data(),state.data()));
    const double tol = cfg.precision == RK_NPU_GDN_TF32 ? 0.001 : 0.00001;
    REQUIRE(near(out,ref_out,tol) && near(state,ref_state,tol));
    auto split_state = initial;
    auto step = cfg;
    step.tokens = 1;
    for (int t = 0; t < cfg.tokens; ++t)
        REQUIRE(!rk_npu_rk3562_gdn(domain,&step,q.data()+t*Q,k.data()+t*Q,v.data()+t*V,
                                  gates.data()+t*cfg.value_heads,beta.data()+t*cfg.value_heads,
                                  split_state.data(),split_out.data()+t*V,split_state.data()));
    REQUIRE(split_state == state && split_out == out);
    const float prev = split_state[0];
    beta[0] = 2;
    REQUIRE(rk_npu_rk3562_gdn(domain,&step,q.data(),k.data(),v.data(),gates.data(),beta.data(),
                              split_state.data(),split_out.data(),split_state.data()) == RK_NPU_ERR_PARAM);
    REQUIRE(split_state[0] == prev);
    std::printf("GDN %s %d/%d heads %d/%d dimensions, state carry PASS\n",
        cfg.precision == RK_NPU_GDN_COMPENSATED_TF32 ? "compensated" : "TF32",
        cfg.key_heads,cfg.value_heads,cfg.key_dim,cfg.value_dim);
    return true;
}

bool projected_case(rk_npu_iommu_domain* domain) {
    const rk_npu_rk3562_gdn_config cfg{2, 1, 2, 7, 5, RK_NPU_GDN_COMPENSATED_TF32, RK_NPU_GDN_HEAD_GROUPED};
    const int Q = cfg.key_heads * cfg.key_dim, V = cfg.value_heads * cfg.value_dim;
    const int C = Q*2+V, stride = C+3;
    std::vector<float> projected(cfg.tokens*stride, std::numeric_limits<float>::quiet_NaN()),
        weight(C*4), history(C*3), next(C*3), q(cfg.tokens*Q), k(q.size()), v(cfg.tokens*V),
        gate(cfg.tokens*cfg.value_heads,-0.3f), beta(gate.size(),0.625f),
        output(v.size()), state(V*cfg.key_dim);
    for (int t = 0; t < cfg.tokens; ++t)
        for (int c = 0; c < C; ++c)
            projected[t*stride+c] = float((t*5+c*13)%23-11)/9;
    for (int c = 0; c < C*4; ++c) weight[c] = float(c%13-6)/11;
    for (int c = 0; c < C*3; ++c) history[c] = float(c%17-8)/13;
    for (int t = 0; t < cfg.tokens; ++t) {
        std::vector<double> conv(C);
        for (int c = 0; c < C; ++c) {
            double x = 0;
            for (int j = 0; j < 4; ++j) {
                const int token = t + j - 3;
                x += double(weight[c*4+j]) *
                     (token < 0 ? history[c*3+token+3] : projected[token*stride+c]);
            }
            conv[c] = x / (1 + std::exp(-x));
        }
        for (int kind = 0; kind < 2; ++kind) {
            double norm = 1e-6;
            for (int i = 0; i < Q; ++i) norm += conv[kind*Q+i]*conv[kind*Q+i];
            auto& dest = kind == 0 ? q : k;
            for (int i = 0; i < Q; ++i) dest[t*Q+i] = float(conv[kind*Q+i] / std::sqrt(norm));
        }
        for (int i = 0; i < V; ++i) v[t*V+i] = float(conv[2*Q+i]);
    }
    std::vector<double> ref_state(state.size()), ref_out(output.size());
    gdn_reference(cfg,q,k,v,gate,beta,ref_state,ref_out);
    REQUIRE(!rk_npu_rk3562_gdn_projected(domain,&cfg,projected.data(),stride,weight.data(),history.data(),
                                         gate.data(),beta.data(),nullptr,output.data(),state.data(),next.data()));
    REQUIRE(near(output,ref_out,0.00001) && near(state,ref_state,0.00001));
    for (int c = 0; c < C; ++c)
        REQUIRE(next[c*3] == history[c*3+2] && next[c*3+1] == projected[c] &&
                next[c*3+2] == projected[stride+c]);
    std::puts("GDN projected stride, convolution history and zero state PASS");
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::unique_ptr<rk_npu_ctx, decltype(&rk_npu_close)> ctx(
        rk_npu_open(argc > 1 ? argv[1] : nullptr), rk_npu_close);
    std::unique_ptr<rk_npu_iommu_domain, decltype(&rk_npu_iommu_domain_free)> domain(
        ctx ? rk_npu_iommu_domain_create(ctx.get(),0) : nullptr, rk_npu_iommu_domain_free);
    if (!domain) return 2;
    bool ok = attention_cache(domain.get());
    ok = mla_cache(domain.get(),false) && ok;
    ok = mla_cache(domain.get(),true) && ok;
    // Cross the wide-layout threshold with a one-token MLA append.
    ok = attention_cache(domain.get(), 513) && ok;
    ok = mla_cache(domain.get(),false, 128) && ok;
    ok = mla_cache(domain.get(),true, 128) && ok;
    ok = gdn_case(domain.get(),{4,2,4,19,17,RK_NPU_GDN_TF32,RK_NPU_GDN_HEAD_INTERLEAVED}) && ok;
    ok = gdn_case(domain.get(),{4,2,4,19,17,RK_NPU_GDN_COMPENSATED_TF32,RK_NPU_GDN_HEAD_GROUPED}) && ok;
    ok = gdn_case(domain.get(),{2,16,32,128,128,RK_NPU_GDN_TF32,RK_NPU_GDN_HEAD_GROUPED}) && ok;
    ok = projected_case(domain.get()) && ok;
    return ok ? 0 : 1;
}
