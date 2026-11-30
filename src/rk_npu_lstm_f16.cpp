#include "rk_npu_lstm_f16.h"
#include "rk_npu_fast_math.h"
#include "rk_npu_half_bits.h"

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#include "rk_npu_rk3562.h"
#else
#include "rk_npu_mm.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

inline float sigmoidf(float x) { return rknpu2_matmul_open::fastmath::sigmoid_approx(x); }
inline float fast_tanhf(float x) { return rknpu2_matmul_open::fastmath::tanh_approx(x); }

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
rk_npu_rk3562_gemm_plan* make_plan(rk_npu_iommu_domain* domain, int M, int N, int K,
                                   int dynamic_b = 0) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M;
    cfg.N = N;
    cfg.K = K;
    cfg.core_mask = 1;
    cfg.dynamic_b = dynamic_b;
    cfg.tile_m = std::max(16, std::min(256, (M + 15) / 16 * 16));
    cfg.tile_n = std::max(8, std::min(256, (N + 7) / 8 * 8));
    cfg.wide = -1;
    return rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
}
#else
/* RK3588: one resident pack-B plan plus a host-FP32 workspace per direction.
 * run_packed_b_f32 fuses FP16 conversion, bias and output widening. */
struct MmSlot {
    rk_npu_mm_plan* plan = nullptr;
    rk_npu_mm_packed_b* packed_b = nullptr;
    rk_npu_mm_workspace* ws = nullptr;
};

bool make_slot(rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* b,
               MmSlot& slot) {
    rk_npu_mm_desc desc;
    rk_npu_mm_desc_init(&desc, M, N, K, 1);
    rk_npu_mm_options opt;
    rk_npu_mm_options_init(&opt);
    opt.allowed_npu_core_mask = 7;
    if (rk_npu_mm_plan_create(&desc, &opt, &slot.plan)) return false;
    if (rk_npu_mm_packed_b_create(domain, slot.plan, b, uint64_t(K) * N * 2, &slot.packed_b))
        return false;
    if (rk_npu_mm_workspace_create(domain, slot.plan, RK_NPU_MM_HOST_PACKED_B, &slot.ws))
        return false;
    return true;
}

void free_slot(MmSlot& slot) {
    if (slot.ws) rk_npu_mm_workspace_free(slot.ws);
    if (slot.packed_b) rk_npu_mm_packed_b_free(slot.packed_b);
    if (slot.plan) rk_npu_mm_plan_free(slot.plan);
    slot = MmSlot{};
}
#endif

}  // namespace

struct rk_npu_lstm_f16 {
    rk_npu_lstm_f16_config cfg{};
    int dirs = 1;
    bool batched = false;
    bool fused = false;
    bool cpu_rec = false;
    rk_npu_iommu_domain* domain = nullptr;

    std::vector<uint16_t> w_in;   /* [D][I][4H] */
    std::vector<uint16_t> w_rec;  /* [D][H][4H] */
    std::vector<float> bias;      /* [D][4H]    */

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    std::vector<rk_npu_rk3562_gemm_plan*> in_plan;
    std::vector<rk_npu_rk3562_gemm_plan*> rec_plan;
    std::vector<rk_npu_rk3562_gemm_plan*> s1_plan;
    rk_npu_rk3562_f16_chain_ws* rec_ws = nullptr;
    rk_npu_rk3562_f16_chain_ws* in_ws = nullptr;
    std::vector<uint16_t> a_s1;  /* [D][B][I+H] */
#else
    std::vector<MmSlot> in_slot;
    std::vector<MmSlot> rec_slot;
    std::vector<MmSlot> s1_slot;
    std::vector<float> x32;      /* [D][S*B][I] */
    std::vector<float> a_s1_32;  /* [D][B][I+H] */
#endif
    std::vector<uint16_t> w_s1;      /* [D][I+H][4H] */
    std::vector<float> w_rec_t;      /* [D][H][4H], opt-in CPU recurrent */

    std::vector<uint16_t> x16;  /* [D][S*B][I]  */
    std::vector<float> xproj;   /* [D][S*B][4H] */
    std::vector<uint16_t> h16;  /* [D][B][H]    */
    std::vector<float> rproj;   /* [D][B][4H]   */
    std::vector<float> h;       /* [D][B][H]    */
    std::vector<float> c;       /* [D][B][H]    */
    std::vector<float> hn;      /* [D][B][H]    */
    std::vector<float> cn;      /* [D][B][H]    */
    rk_npu_lstm_f16_stats stats{};
};

extern "C" rk_npu_lstm_f16* rk_npu_lstm_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_lstm_f16_config* config,
    const uint16_t* W, const uint16_t* R, const float* B) {
    if (!domain || !config || !W || !R) return nullptr;
    const int S = config->seq_len, Bt = config->batch, I = config->input_size, H = config->hidden_size;
    if (S <= 0 || Bt <= 0 || I <= 0 || H <= 0) return nullptr;
    if (config->direction < RK_NPU_LSTM_FORWARD || config->direction > RK_NPU_LSTM_BIDIRECTIONAL)
        return nullptr;

    auto* l = new (std::nothrow) rk_npu_lstm_f16();
    if (!l) return nullptr;
    l->cfg = *config;
    l->dirs = config->direction == RK_NPU_LSTM_BIDIRECTIONAL ? 2 : 1;
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    /* A bidirectional cell batches both directions in one GEMM submit.  The
     * plan API is used because the standalone batched entry point rebuilds
     * its workspace on every call.  RK356x has no batched-plan path yet, so
     * each direction gets its own plan. */
#ifdef RK_NPU_SOC_RK356X
    l->batched = false;
#else
    l->batched = l->dirs == 2;
#endif
#endif
    l->domain = domain;

    const size_t D = size_t(l->dirs);
    const size_t H4 = size_t(4) * H;
    const size_t in_elems = D * size_t(I) * H4;
    const size_t rec_elems = D * size_t(H) * H4;
    try {
        l->w_in.resize(in_elems);
        l->w_rec.resize(rec_elems);
        l->bias.assign(D * H4, 0.0f);
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
        l->in_plan.assign(D, nullptr);
        l->rec_plan.assign(D, nullptr);
#else
        l->in_slot.resize(D);
        l->rec_slot.resize(D);
#endif

        for (int d = 0; d < l->dirs; ++d) {
            const uint16_t* wd = W + size_t(d) * H4 * size_t(I);
            const uint16_t* rd = R + size_t(d) * H4 * size_t(H);
            for (int j = 0; j < int(H4); ++j) {
                for (int i = 0; i < I; ++i)
                    l->w_in[(size_t(d) * I + i) * H4 + j] = wd[size_t(j) * I + i];
            }
            for (int j = 0; j < int(H4); ++j) {
                for (int i = 0; i < H; ++i)
                    l->w_rec[(size_t(d) * H + i) * H4 + j] = rd[size_t(j) * H + i];
            }
            if (B) {
                const float* bd = B + size_t(d) * 2 * H4;
                for (int j = 0; j < int(H4); ++j)
                    l->bias[size_t(d) * H4 + j] = bd[j] + bd[H4 + j];
            }
        }

        /* Step fusion saves a submit per layer when S is short.  A
         * bidirectional S>1 cell would have to re-stage both directions'
         * weights every step, so keep the precomputed-input path there. */
        l->fused = (S <= 8) && (I + H <= 512) && !(l->dirs == 2 && S > 1);
        /* Opt-in experiment: keep the input projection on the NPU but run the
         * tiny per-step recurrent projection on the CPU.  The NPU submit
         * floor (~30-50 us) dominates a B x 4H x H GEMM at these sizes. */
#ifdef RK_NPU_SOC_RK356X
        /* RK356x charges a full submit per recurrent step at these tiny
         * shapes; the FP32 CPU GEMV is faster unless explicitly disabled. */
        l->cpu_rec = std::getenv("RK_NPU_LSTM_ALL_NPU") == nullptr;
#else
        l->cpu_rec = std::getenv("RK_NPU_LSTM_CPU_REC") != nullptr;
#endif
        if (l->cpu_rec) {
            l->w_rec_t.resize(D * H4 * H);
            for (size_t k = 0; k < l->w_rec_t.size(); ++k)
                l->w_rec_t[k] = half_to_float(l->w_rec[k]);
        }
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
        if (l->fused) {
            l->w_s1.resize(D * size_t(I + H) * H4);
            l->a_s1.resize(D * Bt * size_t(I + H));
            l->s1_plan.assign(D, nullptr);
            for (int d = 0; d < l->dirs; ++d) {
                std::memcpy(l->w_s1.data() + size_t(d) * (I + H) * H4,
                            l->w_in.data() + size_t(d) * I * H4, size_t(I) * H4 * 2);
                std::memcpy(l->w_s1.data() + size_t(d) * (I + H) * H4 + size_t(I) * H4,
                            l->w_rec.data() + size_t(d) * H * H4, size_t(H) * H4 * 2);
            }
            if (l->dirs == 2) {
                /* Both directions share one submit: batch stride selects the
                 * second [W;R] block and the second A/C group. */
                l->s1_plan[0] = make_plan(domain, Bt, int(H4), I + H, 1);
                if (!l->s1_plan[0]) throw std::bad_alloc();
            } else {
                l->s1_plan[0] = make_plan(domain, Bt, int(H4), I + H);
                if (!l->s1_plan[0] ||
                    rk_npu_rk3562_gemm_plan_pack_b(l->s1_plan[0], l->w_s1.data()))
                    throw std::bad_alloc();
            }
        } else {
            for (int d = 0; d < l->dirs; ++d) {
                if (l->batched && d > 0) break;  /* one batched plan covers both */
                l->in_plan[d] = make_plan(domain, S * Bt, int(H4), I, l->batched ? 1 : 0);
                if (!l->in_plan[d]) throw std::bad_alloc();
                if (!l->batched &&
                    rk_npu_rk3562_gemm_plan_pack_b(l->in_plan[d],
                                                   l->w_in.data() + size_t(d) * I * H4))
                    throw std::bad_alloc();
                l->rec_plan[d] = make_plan(domain, Bt, int(H4), H, l->batched ? 1 : 0);
                if (!l->rec_plan[d]) throw std::bad_alloc();
                if (!l->batched &&
                    rk_npu_rk3562_gemm_plan_pack_b(l->rec_plan[d],
                                                   l->w_rec.data() + size_t(d) * H * H4))
                    throw std::bad_alloc();
            }
        }
        l->x16.resize(D * size_t(S) * Bt * I);
        l->h16.resize(D * Bt * H);
#else
        l->x32.resize(D * size_t(S) * Bt * I);
        if (l->fused) {
            l->w_s1.resize(D * size_t(I + H) * H4);
            l->a_s1_32.resize(D * Bt * size_t(I + H));
            l->s1_slot.resize(D);
            for (int d = 0; d < l->dirs; ++d) {
                std::memcpy(l->w_s1.data() + size_t(d) * (I + H) * H4,
                            l->w_in.data() + size_t(d) * I * H4, size_t(I) * H4 * 2);
                std::memcpy(l->w_s1.data() + size_t(d) * (I + H) * H4 + size_t(I) * H4,
                            l->w_rec.data() + size_t(d) * H * H4, size_t(H) * H4 * 2);
                if (!make_slot(domain, Bt, int(H4), I + H,
                               l->w_s1.data() + size_t(d) * (I + H) * H4, l->s1_slot[d]))
                    throw std::bad_alloc();
            }
        } else {
            for (int d = 0; d < l->dirs; ++d) {
                if (!make_slot(domain, S * Bt, int(H4), I,
                               l->w_in.data() + size_t(d) * I * H4, l->in_slot[d]))
                    throw std::bad_alloc();
                if (!make_slot(domain, Bt, int(H4), H,
                               l->w_rec.data() + size_t(d) * H * H4, l->rec_slot[d]))
                    throw std::bad_alloc();
            }
        }
        l->x16.resize(D * size_t(S) * Bt * I);
#endif

        l->xproj.resize(D * size_t(S) * Bt * H4);
        l->rproj.resize(D * Bt * H4);
        l->h.resize(D * Bt * H);
        l->c.resize(D * Bt * H);
        l->hn.resize(D * Bt * H);
        l->cn.resize(D * Bt * H);
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
        /* Bidirectional S>1: the two directions' recurrent weights stay
         * resident in one 2-item chain, so each step is one submit without
         * re-staging B. */
        if (D == 2 && S > 1) {
            rk_npu_rk3562_f16_chain_item items[2];
            for (int d = 0; d < 2; ++d)
                items[d] = {Bt, int(H4), H,
                            l->h16.data() + size_t(d) * Bt * H,
                            l->w_rec.data() + size_t(d) * H * H4,
                            l->rproj.data() + size_t(d) * Bt * H4};
            l->rec_ws = rk_npu_rk3562_f16_chain_ws_create(domain, items, 2);
            if (!l->rec_ws) throw std::bad_alloc();

            for (int d = 0; d < 2; ++d)
                items[d] = {S * Bt, int(H4), I,
                            l->x16.data() + size_t(d) * S * Bt * I,
                            l->w_in.data() + size_t(d) * I * H4,
                            l->xproj.data() + size_t(d) * S * Bt * H4};
            l->in_ws = rk_npu_rk3562_f16_chain_ws_create(domain, items, 2);
            if (!l->in_ws) throw std::bad_alloc();
        }
#endif
    } catch (...) {
        rk_npu_lstm_f16_free(l);
        return nullptr;
    }
    return l;
}

extern "C" int rk_npu_lstm_f16_run(rk_npu_lstm_f16* l, const uint16_t* X,
                                   const float* h0, const float* c0, float* Y,
                                   float* Yh, float* Yc) {
    if (!l || !X) return RK_NPU_ERR_PARAM;
    const int S = l->cfg.seq_len, Bt = l->cfg.batch, I = l->cfg.input_size, H = l->cfg.hidden_size;
    const size_t H4 = size_t(4) * H;
    const size_t D = size_t(l->dirs);
    const bool bidir = l->cfg.direction == RK_NPU_LSTM_BIDIRECTIONAL;
    const bool reverse_only = l->cfg.direction == RK_NPU_LSTM_REVERSE;

    if (l->fused) {
        /* Per-step projection fusion: [x_t, h_(t-1)] @ [W^T; R^T] computes
         * both projections in one submit.  A bidirectional cell batches both
         * directions into the same submit on RK3562. */
        std::vector<float> h(D * Bt * H), c(D * Bt * H);
        for (int d = 0; d < l->dirs; ++d)
            for (int b = 0; b < Bt; ++b)
                for (int j = 0; j < H; ++j) {
                    const size_t idx = (size_t(d) * Bt + b) * H + j;
                    h[idx] = h0 ? h0[idx] : 0.0f;
                    c[idx] = c0 ? c0[idx] : 0.0f;
                }
        const size_t a_stride = size_t(Bt) * (I + H);
        float* gates = l->rproj.data();  /* [D][B][4H] */
        for (int s = 0; s < S; ++s) {
            const double tr = now_ms();
            for (int d = 0; d < l->dirs; ++d) {
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
                uint16_t* a = l->a_s1.data() + size_t(d) * a_stride;
#else
                float* a = l->a_s1_32.data() + size_t(d) * a_stride;
#endif
                const bool rev = reverse_only || (bidir && d == 1);
                const int t = rev ? S - 1 - s : s;
                for (int b = 0; b < Bt; ++b) {
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
                    std::memcpy(a + size_t(b) * (I + H),
                                X + (size_t(t) * Bt + b) * I, size_t(I) * 2);
                    for (int j = 0; j < H; ++j)
                        a[size_t(b) * (I + H) + I + j] =
                            float_to_half(h[(size_t(d) * Bt + b) * H + j]);
#else
                    for (int i = 0; i < I; ++i)
                        a[size_t(b) * (I + H) + i] =
                            half_to_float(X[(size_t(t) * Bt + b) * I + i]);
                    for (int j = 0; j < H; ++j)
                        a[size_t(b) * (I + H) + I + j] =
                            h[(size_t(d) * Bt + b) * H + j];
#endif
                }
            }
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
            int rc;
            if (l->dirs == 2) {
                rk_npu_rk3562_gemm_layout layout{};
                layout.batches = 2;
                layout.a_batch_stride = a_stride;
                layout.b_batch_stride = size_t(I + H) * H4;
                layout.c_batch_stride = size_t(Bt) * H4;
                rc = rk_npu_rk3562_gemm_run_host_ex(
                    l->s1_plan[0], Bt, l->a_s1.data(), l->w_s1.data(),
                    gates, &layout, nullptr);
            } else {
                rc = rk_npu_rk3562_gemm_plan_run(
                    l->s1_plan[0], Bt, l->a_s1.data(), gates);
            }
#else
            int rc = 0;
            for (int d = 0; d < l->dirs && !rc; ++d)
                rc = rk_npu_mm_run_packed_b_f32(
                    l->s1_slot[d].ws, l->a_s1_32.data() + size_t(d) * a_stride,
                    l->s1_slot[d].packed_b, nullptr,
                    gates + size_t(d) * Bt * H4, Bt);
#endif
            if (rc) return rc;
            l->stats.recurrent_gemm_ms += now_ms() - tr;
            l->stats.recurrent_gemm_calls++;

            const double tg = now_ms();
            for (int d = 0; d < l->dirs; ++d) {
                const bool rev = reverse_only || (bidir && d == 1);
                const int t = rev ? S - 1 - s : s;
                const float* bd = l->bias.data() + size_t(d) * H4;
                for (int b = 0; b < Bt; ++b) {
                    const float* g = gates + (size_t(d) * Bt + b) * H4;
                    float* cp = c.data() + (size_t(d) * Bt + b) * H;
                    float* hp = h.data() + (size_t(d) * Bt + b) * H;
                    for (int j = 0; j < H; ++j) {
                        const float gi = sigmoidf(g[j] + bd[j]);
                        const float go = sigmoidf(g[H + j] + bd[H + j]);
                        const float gf = sigmoidf(g[2 * H + j] + bd[2 * H + j]);
                        const float gg = fast_tanhf(g[3 * H + j] + bd[3 * H + j]);
                        const float cc = gf * cp[j] + gi * gg;
                        cp[j] = cc;
                        hp[j] = go * fast_tanhf(cc);
                    }
                    if (Y) std::memcpy(Y + ((size_t(t) * D + d) * Bt + b) * H,
                                       hp, size_t(H) * sizeof(float));
                }
            }
            l->stats.gate_ms += now_ms() - tg;
        }
        if (Yh) std::memcpy(Yh, h.data(), D * Bt * H * sizeof(float));
        if (Yc) std::memcpy(Yc, c.data(), D * Bt * H * sizeof(float));
        return RK_NPU_OK;
    }

    const double ti = now_ms();
    /* Arrange each direction's sequence in processing order. */
    for (int d = 0; d < l->dirs; ++d) {
        const bool rev = reverse_only || (bidir && d == 1);
        uint16_t* dst = l->x16.data() + size_t(d) * S * Bt * I;
        for (int s = 0; s < S; ++s) {
            const int t = rev ? S - 1 - s : s;
            std::memcpy(dst + size_t(s) * Bt * I, X + size_t(t) * Bt * I,
                        size_t(Bt) * I * sizeof(uint16_t));
        }
    }

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    {
        int rc;
        if (l->in_ws) {
            rk_npu_rk3562_f16_chain_item items[2];
            for (int d = 0; d < 2; ++d)
                items[d] = {S * Bt, int(H4), I,
                            l->x16.data() + size_t(d) * S * Bt * I, nullptr,
                            l->xproj.data() + size_t(d) * S * Bt * H4};
            rc = rk_npu_rk3562_f16_chain_ws_run_resident_b(l->in_ws, items, 2);
        } else if (l->batched) {
            rk_npu_rk3562_gemm_layout layout{};
            layout.batches = 2;
            layout.a_batch_stride = size_t(S) * Bt * I;
            layout.b_batch_stride = size_t(I) * H4;
            layout.c_batch_stride = size_t(S) * Bt * H4;
            rc = rk_npu_rk3562_gemm_run_host_ex(l->in_plan[0], S * Bt,
                                                l->x16.data(), l->w_in.data(),
                                                l->xproj.data(), &layout, nullptr);
        } else {
            rc = 0;
            for (int d = 0; d < l->dirs && !rc; ++d)
                rc = rk_npu_rk3562_gemm_plan_run(
                    l->in_plan[d], S * Bt,
                    l->x16.data() + size_t(d) * S * Bt * I,
                    l->xproj.data() + size_t(d) * S * Bt * H4);
        }
        if (rc) return rc;
    }
#else
    for (int d = 0; d < l->dirs; ++d) {
        const uint16_t* src = l->x16.data() + size_t(d) * S * Bt * I;
        float* dst = l->x32.data() + size_t(d) * S * Bt * I;
        for (size_t i = 0; i < size_t(S) * Bt * I; ++i) dst[i] = half_to_float(src[i]);
        int rc = rk_npu_mm_run_packed_b_f32(l->in_slot[d].ws, dst, l->in_slot[d].packed_b,
                                            nullptr, l->xproj.data() + size_t(d) * S * Bt * H4,
                                            S * Bt);
        if (rc) return rc;
    }
#endif
    l->stats.input_gemm_ms += now_ms() - ti;
    l->stats.input_gemm_calls += l->batched ? 1 : l->dirs;

    for (int d = 0; d < l->dirs; ++d) {
        for (int b = 0; b < Bt; ++b) {
            for (int j = 0; j < H; ++j) {
                const size_t idx = (size_t(d) * Bt + b) * H + j;
                l->h[idx] = h0 ? h0[idx] : 0.0f;
                l->c[idx] = c0 ? c0[idx] : 0.0f;
            }
        }
    }

    float* hn = l->hn.data();
    float* cn = l->cn.data();
    for (int s = 0; s < S; ++s) {
        const double tr = now_ms();
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
        int rc = 0;
        if (l->cpu_rec) {
            for (int d = 0; d < l->dirs; ++d)
                for (int b = 0; b < Bt; ++b) {
                    float* rp = l->rproj.data() + (size_t(d) * Bt + b) * H4;
                    std::fill(rp, rp + H4, 0.0f);
                    const float* hv = l->h.data() + (size_t(d) * Bt + b) * H;
                    const float* wd = l->w_rec_t.data() + size_t(d) * H * H4;
                    for (int i = 0; i < H; ++i) {
                        const float x = hv[i];
                        const float* wr = wd + size_t(i) * H4;
                        for (int j = 0; j < int(H4); ++j) rp[j] += x * wr[j];
                    }
                }
        } else {
            for (int d = 0; d < l->dirs; ++d) {
                uint16_t* hd = l->h16.data() + size_t(d) * Bt * H;
                for (int b = 0; b < Bt; ++b)
                    for (int j = 0; j < H; ++j)
                        hd[size_t(b) * H + j] = float_to_half(l->h[(size_t(d) * Bt + b) * H + j]);
            }
            if (l->rec_ws) {
                rk_npu_rk3562_f16_chain_item items[2];
                for (int d = 0; d < 2; ++d)
                    items[d] = {Bt, int(H4), H,
                                l->h16.data() + size_t(d) * Bt * H, nullptr,
                                l->rproj.data() + size_t(d) * Bt * H4};
                rc = rk_npu_rk3562_f16_chain_ws_run_resident_b(l->rec_ws, items, 2);
            } else if (l->batched) {
                rk_npu_rk3562_gemm_layout layout{};
                layout.batches = 2;
                layout.a_batch_stride = size_t(Bt) * H;
                layout.b_batch_stride = size_t(H) * H4;
                layout.c_batch_stride = size_t(Bt) * H4;
                rc = rk_npu_rk3562_gemm_run_host_ex(l->rec_plan[0], Bt, l->h16.data(),
                                                    l->w_rec.data(), l->rproj.data(), &layout, nullptr);
            } else {
                for (int d = 0; d < l->dirs && !rc; ++d)
                    rc = rk_npu_rk3562_gemm_plan_run(
                        l->rec_plan[d], Bt, l->h16.data() + size_t(d) * Bt * H,
                        l->rproj.data() + size_t(d) * Bt * H4);
            }
        }
        if (rc) return rc;
#else
        if (l->cpu_rec) {
            for (int d = 0; d < l->dirs; ++d)
                for (int b = 0; b < Bt; ++b) {
                    float* rp = l->rproj.data() + (size_t(d) * Bt + b) * H4;
                    std::fill(rp, rp + H4, 0.0f);
                    const float* hv = l->h.data() + (size_t(d) * Bt + b) * H;
                    const float* wd = l->w_rec_t.data() + size_t(d) * H * H4;
                    for (int i = 0; i < H; ++i) {
                        const float x = hv[i];
                        const float* wr = wd + size_t(i) * H4;
                        for (int j = 0; j < int(H4); ++j) rp[j] += x * wr[j];
                    }
                }
        } else {
            for (int d = 0; d < l->dirs; ++d) {
                int rc = rk_npu_mm_run_packed_b_f32(
                    l->rec_slot[d].ws, l->h.data() + size_t(d) * Bt * H,
                    l->rec_slot[d].packed_b, nullptr,
                    l->rproj.data() + size_t(d) * Bt * H4, Bt);
                if (rc) return rc;
            }
        }
#endif
        l->stats.recurrent_gemm_ms += now_ms() - tr;
        l->stats.recurrent_gemm_calls += l->batched ? 1 : l->dirs;

        const double tg = now_ms();
        for (int d = 0; d < l->dirs; ++d) {
            const bool rev = reverse_only || (bidir && d == 1);
            const int t = rev ? S - 1 - s : s;
            const float* bd = l->bias.data() + size_t(d) * H4;
            for (int b = 0; b < Bt; ++b) {
                const float* gx = l->xproj.data() + ((size_t(d) * S + s) * Bt + b) * H4;
                const float* gr = l->rproj.data() + (size_t(d) * Bt + b) * H4;
                const float* cp = l->c.data() + (size_t(d) * Bt + b) * H;
                float* hp = hn + (size_t(d) * Bt + b) * H;
                float* cnp = cn + (size_t(d) * Bt + b) * H;
                for (int j = 0; j < H; ++j) {
                    const float gi = sigmoidf(gx[j] + gr[j] + bd[j]);
                    const float go = sigmoidf(gx[H + j] + gr[H + j] + bd[H + j]);
                    const float gf = sigmoidf(gx[2 * H + j] + gr[2 * H + j] + bd[2 * H + j]);
                    const float gg = fast_tanhf(gx[3 * H + j] + gr[3 * H + j] + bd[3 * H + j]);
                    const float cc = gf * cp[j] + gi * gg;
                    cnp[j] = cc;
                    hp[j] = go * fast_tanhf(cc);
                }
                if (Y) {
                    float* out = Y + ((size_t(t) * D + d) * Bt + b) * H;
                    std::memcpy(out, hp, size_t(H) * sizeof(float));
                }
            }
        }
        l->stats.gate_ms += now_ms() - tg;
        l->h.swap(l->hn);
        l->c.swap(l->cn);
        hn = l->hn.data();
        cn = l->cn.data();
    }

    if (Yh) std::memcpy(Yh, l->h.data(), D * Bt * H * sizeof(float));
    if (Yc) std::memcpy(Yc, l->c.data(), D * Bt * H * sizeof(float));
    return RK_NPU_OK;
}

extern "C" void rk_npu_lstm_f16_reset_stats(rk_npu_lstm_f16* l) {
    if (l) l->stats = rk_npu_lstm_f16_stats{};
}

extern "C" void rk_npu_lstm_f16_get_stats(const rk_npu_lstm_f16* l,
                                          rk_npu_lstm_f16_stats* stats) {
    if (l && stats) *stats = l->stats;
}

extern "C" void rk_npu_lstm_f16_free(rk_npu_lstm_f16* l) {
    if (!l) return;
#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
    if (l->in_ws) rk_npu_rk3562_f16_chain_ws_free(l->in_ws);
    if (l->rec_ws) rk_npu_rk3562_f16_chain_ws_free(l->rec_ws);
    for (auto* p : l->in_plan)
        if (p) rk_npu_rk3562_gemm_plan_free(p);
    for (auto* p : l->rec_plan)
        if (p) rk_npu_rk3562_gemm_plan_free(p);
    for (auto* p : l->s1_plan)
        if (p) rk_npu_rk3562_gemm_plan_free(p);
#else
    for (auto& s : l->in_slot) free_slot(s);
    for (auto& s : l->rec_slot) free_slot(s);
    for (auto& s : l->s1_slot) free_slot(s);
#endif
    delete l;
}
