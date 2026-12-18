#include "rk_npu_lstm_f16.h"
#include "rk_npu_fast_math.h"
#include "rk_npu_half_bits.h"

#if defined(RK_NPU_SOC_RK3562) || defined(RK_NPU_SOC_RK356X)
#include "rk_npu_rk3562.h"
#elif defined(RK_NPU_SOC_RK3576)
#include "rk_npu_rk3576.h"
#include "rk_npu_internal.h"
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

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

inline float sigmoidf(float x) { return rknpu2_matmul_open::fastmath::sigmoid_approx(x); }
inline float fast_tanhf(float x) { return rknpu2_matmul_open::fastmath::tanh_approx(x); }

#if defined(__aarch64__)
/* Vector sigmoid/tanh accurate to a few ulp: range-reduced exp polynomial
 * (degree 5 on [-ln2/2, ln2/2]) and one Newton reciprocal step. */
inline float32x4_t vexp4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-80.0f)), vdupq_n_f32(80.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    float32x4_t nf = vrndnq_f32(vmulq_f32(x, log2e));
    int32x4_t ni = vcvtq_s32_f32(nf);
    float32x4_t r = vfmaq_f32(x, nf, vdupq_n_f32(-0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
inline float32x4_t vrecip4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    return vmulq_f32(r, vrecpsq_f32(x, r));
}
inline float32x4_t vsigmoid4(float32x4_t x) {
    return vrecip4(vaddq_f32(vdupq_n_f32(1.0f), vexp4(vnegq_f32(x))));
}
inline float32x4_t vtanh4(float32x4_t x) {
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e = vexp4(vmulq_f32(ax, vdupq_n_f32(-2.0f)));
    float32x4_t t = vmulq_f32(vsubq_f32(vdupq_n_f32(1.0f), e),
                              vrecip4(vaddq_f32(vdupq_n_f32(1.0f), e)));
    uint32x4_t neg = vcltq_f32(x, vdupq_n_f32(0.0f));
    return vbslq_f32(neg, vnegq_f32(t), t);
}
#endif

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
#elif defined(RK_NPU_SOC_RK3576)
struct MmSlot {
    rk_npu_iommu_domain* domain = nullptr;
    int n = 0, k = 0, kp = 0, max_rows = 0;
    rk_npu_mem cube{};
    rk_npu_rk3576_f16_gemm_plan* plan = nullptr;
    std::vector<uint16_t> input;
};

bool make_slot(rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* b,
               MmSlot& slot) {
    if (!domain || !b || K <= 0 || N < 32 || (N % 16) != 0) return false;
    const int kp = (K + 31) / 32 * 32;
    if (kp > 6144 || N > 8192) return false;
    slot.domain = domain;
    rknpu2_matmul_open::detail::retain_domain(domain);
    slot.n = N;
    slot.k = K;
    slot.kp = kp;
    slot.max_rows = M;
    slot.input.assign(size_t(M) * kp, 0);
    std::vector<uint16_t> bnk(size_t(N) * kp, 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            bnk[size_t(n) * kp + k] = b[size_t(k) * N + n];
    int rc = rk_npu_mem_alloc(domain, size_t(N) * kp * sizeof(uint16_t),
                              RK_NPU_MEM_DATA_DEFAULT, &slot.cube);
    if (!rc) rc = rk_npu_rk3576_f16_pack_b(domain, kp, N, bnk.data(), &slot.cube);
    if (rc) {
        if (slot.cube.handle) rk_npu_mem_free(domain->ctx, &slot.cube);
        rknpu2_matmul_open::detail::release_domain(domain);
        slot = MmSlot{};
        return false;
    }
    return true;
}

void free_slot(MmSlot& slot) {
    if (slot.plan) rk_npu_rk3576_f16_gemm_plan_free(slot.plan);
    slot.plan = nullptr;
    if (slot.domain) {
        if (slot.cube.handle) rk_npu_mem_free(slot.domain->ctx, &slot.cube);
        rknpu2_matmul_open::detail::release_domain(slot.domain);
    }
    slot = MmSlot{};
}

int run_slot(MmSlot& slot, rk_npu_rk3576_f16_gemm_ws* ws, const float* a, float* c,
             int rows) {
    if (!ws || !slot.plan || rows > slot.max_rows) return RK_NPU_ERR_PARAM;
    for (int r = 0; r < rows; ++r) {
        const float* src = a + size_t(r) * slot.k;
        uint16_t* dst = slot.input.data() + size_t(r) * slot.kp;
        for (int k = 0; k < slot.k; ++k) dst[k] = float_to_half(src[k]);
        if (slot.kp > slot.k)
            std::fill(dst + slot.k, dst + slot.kp, uint16_t{0});
    }
    return rk_npu_rk3576_f16_gemm_plan_run(ws, slot.plan, slot.input.data(), c);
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

int run_slot(MmSlot& slot, const float* a, float* c, int rows) {
    return rk_npu_mm_run_packed_b_f32(slot.ws, a, slot.packed_b, nullptr, c, rows);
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
#ifdef RK_NPU_SOC_RK3576
    rk_npu_rk3576_f16_gemm_ws* gemm_ws = nullptr;
#endif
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
#elif defined(RK_NPU_SOC_RK3576)
        /* On RK3576 a non-fused per-step recurrent GEMM is submit-bound at
         * small B*4H*H; default it to the NEON CPU GEMV, with explicit env
         * overrides in both directions. */
        if (std::getenv("RK_NPU_LSTM_CPU_REC"))
            l->cpu_rec = true;
        else if (std::getenv("RK_NPU_LSTM_ALL_NPU"))
            l->cpu_rec = false;
        else
            l->cpu_rec = !l->fused && size_t(Bt) * H4 * size_t(H) <= 262144u;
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
                if (!l->cpu_rec &&
                    !make_slot(domain, Bt, int(H4), H,
                               l->w_rec.data() + size_t(d) * H * H4, l->rec_slot[d]))
                    throw std::bad_alloc();
            }
        }
        l->x16.resize(D * size_t(S) * Bt * I);
#ifdef RK_NPU_SOC_RK3576
        {
            int max_m = std::max(S * Bt, Bt);
            int max_k = std::max(I, H);
            if (l->fused) max_k = I + H;
            max_k = (max_k + 31) / 32 * 32;
            l->gemm_ws = rk_npu_rk3576_f16_gemm_ws_create(domain, max_m, max_k, int(H4));
            if (!l->gemm_ws) throw std::bad_alloc();
            for (auto& s : l->in_slot)
                if (s.cube.handle) {
                    s.plan = rk_npu_rk3576_f16_gemm_plan_create(
                        l->gemm_ws, s.max_rows, s.kp, s.n, &s.cube);
                    if (!s.plan) throw std::bad_alloc();
                }
            for (auto& s : l->rec_slot)
                if (s.cube.handle) {
                    s.plan = rk_npu_rk3576_f16_gemm_plan_create(
                        l->gemm_ws, s.max_rows, s.kp, s.n, &s.cube);
                    if (!s.plan) throw std::bad_alloc();
                }
            for (auto& s : l->s1_slot)
                if (s.cube.handle) {
                    s.plan = rk_npu_rk3576_f16_gemm_plan_create(
                        l->gemm_ws, s.max_rows, s.kp, s.n, &s.cube);
                    if (!s.plan) throw std::bad_alloc();
                }
        }
#endif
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
#ifdef RK_NPU_SOC_RK3576
                rc = run_slot(l->s1_slot[d], l->gemm_ws,
                    l->a_s1_32.data() + size_t(d) * a_stride,
                    gates + size_t(d) * Bt * H4, Bt);
#else
                rc = run_slot(l->s1_slot[d], l->a_s1_32.data() + size_t(d) * a_stride,
                    gates + size_t(d) * Bt * H4, Bt);
#endif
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
                    int j = 0;
#if defined(__aarch64__)
                    for (; j + 4 <= H; j += 4) {
                        float32x4_t gi = vsigmoid4(vaddq_f32(vld1q_f32(g + j), vld1q_f32(bd + j)));
                        float32x4_t go = vsigmoid4(vaddq_f32(vld1q_f32(g + H + j), vld1q_f32(bd + H + j)));
                        float32x4_t gf = vsigmoid4(vaddq_f32(vld1q_f32(g + 2 * H + j), vld1q_f32(bd + 2 * H + j)));
                        float32x4_t gg = vtanh4(vaddq_f32(vld1q_f32(g + 3 * H + j), vld1q_f32(bd + 3 * H + j)));
                        float32x4_t cc = vaddq_f32(vmulq_f32(gf, vld1q_f32(cp + j)), vmulq_f32(gi, gg));
                        vst1q_f32(cp + j, cc);
                        vst1q_f32(hp + j, vmulq_f32(go, vtanh4(cc)));
                    }
#endif
                    for (; j < H; ++j) {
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
#ifdef RK_NPU_SOC_RK3576
        int rc = run_slot(l->in_slot[d], l->gemm_ws, dst,
                          l->xproj.data() + size_t(d) * S * Bt * H4, S * Bt);
#else
        int rc = run_slot(l->in_slot[d], dst, l->xproj.data() + size_t(d) * S * Bt * H4,
                                            S * Bt);
#endif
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
                    const float* hv = l->h.data() + (size_t(d) * Bt + b) * H;
                    const float* wd = l->w_rec_t.data() + size_t(d) * H * H4;
                    int j0 = 0;
#if defined(__aarch64__)
                    for (; j0 + 16 <= int(H4); j0 += 16) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < H; ++i) {
                            const float32x4_t xv = vdupq_n_f32(hv[i]);
                            const float* wr = wd + size_t(i) * H4 + j0;
                            a0 = vfmaq_f32(a0, vld1q_f32(wr), xv);
                            a1 = vfmaq_f32(a1, vld1q_f32(wr + 4), xv);
                            a2 = vfmaq_f32(a2, vld1q_f32(wr + 8), xv);
                            a3 = vfmaq_f32(a3, vld1q_f32(wr + 12), xv);
                        }
                        vst1q_f32(rp + j0, a0);
                        vst1q_f32(rp + j0 + 4, a1);
                        vst1q_f32(rp + j0 + 8, a2);
                        vst1q_f32(rp + j0 + 12, a3);
                    }
                    for (; j0 + 4 <= int(H4); j0 += 4) {
                        float32x4_t acc = vdupq_n_f32(0.0f);
                        for (int i = 0; i < H; ++i)
                            acc = vfmaq_f32(acc, vld1q_f32(wd + size_t(i) * H4 + j0),
                                            vdupq_n_f32(hv[i]));
                        vst1q_f32(rp + j0, acc);
                    }
#endif
                    for (; j0 < int(H4); ++j0) {
                        float acc = 0.0f;
                        for (int i = 0; i < H; ++i)
                            acc += hv[i] * wd[size_t(i) * H4 + j0];
                        rp[j0] = acc;
                    }
                }
        } else {
            for (int d = 0; d < l->dirs; ++d) {
#ifdef RK_NPU_SOC_RK3576
                int rc = run_slot(l->rec_slot[d], l->gemm_ws,
                    l->h.data() + size_t(d) * Bt * H,
                    l->rproj.data() + size_t(d) * Bt * H4, Bt);
#else
                int rc = run_slot(l->rec_slot[d], l->h.data() + size_t(d) * Bt * H,
                    l->rproj.data() + size_t(d) * Bt * H4, Bt);
#endif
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
                int j = 0;
#if defined(__aarch64__)
                for (; j + 4 <= H; j += 4) {
                    float32x4_t gi = vsigmoid4(vaddq_f32(
                        vaddq_f32(vld1q_f32(gx + j), vld1q_f32(gr + j)), vld1q_f32(bd + j)));
                    float32x4_t go = vsigmoid4(vaddq_f32(
                        vaddq_f32(vld1q_f32(gx + H + j), vld1q_f32(gr + H + j)), vld1q_f32(bd + H + j)));
                    float32x4_t gf = vsigmoid4(vaddq_f32(
                        vaddq_f32(vld1q_f32(gx + 2 * H + j), vld1q_f32(gr + 2 * H + j)), vld1q_f32(bd + 2 * H + j)));
                    float32x4_t gg = vtanh4(vaddq_f32(
                        vaddq_f32(vld1q_f32(gx + 3 * H + j), vld1q_f32(gr + 3 * H + j)), vld1q_f32(bd + 3 * H + j)));
                    float32x4_t cc = vaddq_f32(vmulq_f32(gf, vld1q_f32(cp + j)), vmulq_f32(gi, gg));
                    vst1q_f32(cnp + j, cc);
                    vst1q_f32(hp + j, vmulq_f32(go, vtanh4(cc)));
                }
#endif
                for (; j < H; ++j) {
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
#ifdef RK_NPU_SOC_RK3576
    if (l->gemm_ws) rk_npu_rk3576_f16_gemm_ws_free(l->gemm_ws);
#endif
#endif
    delete l;
}
