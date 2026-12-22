#include "rk3576_multi_target_runtime.h"
#include "rk_npu_internal.h"
#include "rk_npu_half_bits.h"
#include "rk3576_lut_prog.h"
#include "rk3576_multi_target_progs.h"
#include "rk3576_multi_target_gemm_tab.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstring>
#include <sys/ioctl.h>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <type_traits>
#include <cstdio>

using namespace rknpu2_matmul_open::detail;
using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

constexpr int kChunkTasks = 256;
constexpr unsigned kStageCount = 3;
constexpr int kMaxChunkHalfs = 65536; /* 8192 W atoms * 8 lanes */

inline uint64_t RegW(uint16_t target, uint16_t reg, uint32_t val) {
    return (uint64_t(target) << 48) | (uint64_t(val) << 16) | uint64_t(reg);
}

inline int PosOf(int c) { return 8 * (c / 4) + (c % 4); }

void reg_set(std::vector<uint64_t>& w, uint32_t reg, uint32_t val) {
    for (auto& x : w) {
        uint32_t tg = uint32_t((x >> 48) & 0xffff);
        if (tg && uint32_t(x & 0xffff) == reg)
            x = (x & ~(uint64_t(0xffffffffu) << 16)) | (uint64_t(val) << 16);
    }
}

void reg_set_target(std::vector<uint64_t>& w, uint32_t target, uint32_t reg, uint32_t val) {
    for (auto& x : w) {
        uint32_t tg = uint32_t((x >> 48) & 0xffff);
        if (tg == target && uint32_t(x & 0xffff) == reg)
            x = (x & ~(uint64_t(0xffffffffu) << 16)) | (uint64_t(val) << 16);
    }
}

std::vector<uint64_t> load_template(const uint64_t* body, size_t n) {
    return std::vector<uint64_t>(body, body + n);
}

// DPU/RDMA share dependent activations throughout this graph. Keep their
// register group selection consistent with the vendor LUT program.
constexpr uint32_t kDpuPointer = 0x30u;
constexpr uint32_t kSubmitTimeoutMs = 250;

void push_trailer(std::vector<uint64_t>& w, uint32_t enable_mask) {
    w.push_back(RegW(0x0000, 0x0000, 0));
    w.push_back(RegW(0x0101, 0x0014, 0));
    w.push_back(RegW(0x0041, 0x0000, 0));
    w.push_back(RegW(0x0081, 0x0008, enable_mask));
}

void push_dpu_task(MtGraphRuntime* rt, std::vector<uint64_t>& body, uint32_t enable = 0x18,
                   uint32_t kind = 0) {
    auto w = std::move(body);
    push_trailer(w, enable);
    MtGraphRuntime::TaskProg tp;
    tp.words = std::move(w);
    tp.enable_mask = enable;
    tp.op_idx = 1;
    tp.kind = kind;
    rt->tasks.push_back(std::move(tp));
}

/* ---------------- DPU task makers ---------------- */

void choose_geom_pw(int units, int& W, int& H, int& CH) {
    /* Elementwise access is linear in memory for any equal-sized cube, so use
     * C=16 and split the pixels over width <= 128 and height. */
    CH = 16;
    int pixels = units / CH;
    int w = std::min(128, pixels);
    while (w > 1 && (pixels % w) != 0) --w;
    if (w < 1) w = 1;
    W = w;
    H = pixels / w;
}

void choose_geom_conv(int units, int& W, int& H, int& CH) {
    /* FP32->FP16 conversion writes 4-of-8 expanded atoms and stays linear for
     * H=1. Pick a factor C multiple of 16 and width <= 128. */
    H = 1;
    for (int w = std::min(128, units); w >= 1; --w) {
        if ((units % w) == 0 && ((units / w) % 16) == 0) {
            W = w;
            CH = units / w;
            return;
        }
    }
    W = 1;
    CH = units;
}

std::vector<uint64_t> make_ew_body(uint32_t ew_cfg, bool scalar_b, int nh,
                                   uint32_t a_iova, uint32_t b_iova, uint32_t d_iova,
                                   uint32_t zero_iova) {
    int Wd, Hd, CH;
    choose_geom_pw(nh, Wd, Hd, CH);
    auto w = load_template(kDpuEwBody, 89);
    reg_set(w, 0x4004, kDpuPointer);
    reg_set(w, 0x5004, kDpuPointer);
    reg_set(w, 0x4010, 0x40000002u);
    reg_set(w, 0x407c, ew_cfg);
    reg_set(w, 0x4018, d_iova);
    reg_set(w, 0x401c, uint32_t(Wd * Hd));
    reg_set(w, 0x4020, uint32_t(Wd - 1));
    reg_set(w, 0x4024, uint32_t(Hd - 1));
    reg_set(w, 0x4028, 0);
    reg_set(w, 0x402c, uint32_t(CH - 1));
    reg_set(w, 0x4030, (uint32_t(CH - 1) << 16) | 0x0f00u);
    reg_set(w, 0x4034, (uint32_t(Hd - 1) << 16) | uint32_t(Wd - 1));
    reg_set(w, 0x500c, uint32_t(Wd - 1));
    reg_set(w, 0x5010, uint32_t(Hd - 1));
    reg_set(w, 0x5014, uint32_t(CH - 1));
    reg_set(w, 0x5018, a_iova);
    reg_set(w, 0x5020, b_iova);
    reg_set(w, 0x5024, zero_iova);
    reg_set(w, 0x502c, zero_iova);
    reg_set(w, 0x5030, zero_iova);
    reg_set(w, 0x5034, scalar_b ? 0x00000048u : 0x40000048u);
    reg_set(w, 0x5038, b_iova);
    reg_set(w, 0x5040, uint32_t(Wd * Hd));
    reg_set(w, 0x5044, 0x10049u);
    reg_set(w, 0x504c, 0);
    reg_set(w, 0x506c, 0);
    return w;
}

std::vector<uint64_t> make_copy_body(int nh, uint32_t a_iova, uint32_t d_iova,
                                     uint32_t zero_iova) {
    int Wd, Hd, CH;
    choose_geom_pw(nh, Wd, Hd, CH);
    auto w = load_template(kDpuConvBody, 89);
    reg_set(w, 0x4004, kDpuPointer);
    reg_set(w, 0x5004, kDpuPointer);
    reg_set(w, 0x4010, 0x40000002u);
    reg_set(w, 0x407c, 0x010041c1u);
    reg_set(w, 0x4018, d_iova);
    reg_set(w, 0x401c, uint32_t(Wd * Hd));
    reg_set(w, 0x4020, uint32_t(Wd - 1));
    reg_set(w, 0x4024, uint32_t(Hd - 1));
    reg_set(w, 0x4028, 0);
    reg_set(w, 0x402c, uint32_t(CH - 1));
    reg_set(w, 0x4030, (uint32_t(CH - 1) << 16) | 0x0f00u);
    reg_set(w, 0x4034, (uint32_t(Hd - 1) << 16) | uint32_t(Wd - 1));
    reg_set(w, 0x500c, uint32_t(Wd - 1));
    reg_set(w, 0x5010, uint32_t(Hd - 1));
    reg_set(w, 0x5014, uint32_t(CH - 1));
    reg_set(w, 0x5018, a_iova);
    reg_set(w, 0x501c, 0);
    reg_set(w, 0x5020, zero_iova);
    reg_set(w, 0x5024, zero_iova);
    reg_set(w, 0x5028, 0);
    reg_set(w, 0x502c, zero_iova);
    reg_set(w, 0x5030, zero_iova);
    reg_set(w, 0x5034, 0x00000001u);
    reg_set(w, 0x5038, zero_iova);
    reg_set(w, 0x5040, uint32_t(Wd * Hd));
    reg_set(w, 0x5044, 0x10049u);
    reg_set(w, 0x504c, 0);
    reg_set(w, 0x506c, 0);
    return w;
}

std::vector<uint64_t> make_convert_body(int nf, uint32_t src_iova, uint32_t dst_iova,
                                        uint32_t zero_iova) {
    int Wd, Hd, CH;
    choose_geom_conv(nf, Wd, Hd, CH);
    auto w = load_template(kDpuConvBody, 89);
    reg_set(w, 0x4004, kDpuPointer);
    reg_set(w, 0x5004, kDpuPointer);
    reg_set(w, 0x4010, 0x40000005u);
    reg_set(w, 0x407c, 0x010041c1u);
    reg_set(w, 0x4018, dst_iova);
    reg_set(w, 0x401c, uint32_t(Wd * Hd));
    reg_set(w, 0x4020, uint32_t(Wd - 1));
    reg_set(w, 0x4024, uint32_t(Hd - 1));
    reg_set(w, 0x4028, 0);
    reg_set(w, 0x402c, uint32_t(CH - 1));
    reg_set(w, 0x4030, (uint32_t(CH - 1) << 16) | 0x0f00u);
    reg_set(w, 0x4034, (uint32_t(Hd - 1) << 16) | uint32_t(Wd - 1));
    reg_set(w, 0x500c, uint32_t(Wd - 1));
    reg_set(w, 0x5010, uint32_t(Hd - 1));
    reg_set(w, 0x5014, uint32_t(CH - 1));
    reg_set(w, 0x5018, src_iova);
    reg_set(w, 0x501c, 0);
    reg_set(w, 0x5020, zero_iova);
    reg_set(w, 0x5024, zero_iova);
    reg_set(w, 0x5028, 0);
    reg_set(w, 0x502c, zero_iova);
    reg_set(w, 0x5030, zero_iova);
    reg_set(w, 0x5034, 0x00000001u);
    reg_set(w, 0x5038, zero_iova);
    reg_set(w, 0x5040, uint32_t(Wd * Hd));
    reg_set(w, 0x5044, 0x280a9u);
    reg_set(w, 0x504c, 0);
    reg_set(w, 0x506c, 0);
    return w;
}

std::vector<uint64_t> make_lut_body(int mode, int nh, uint32_t src_iova,
                                    uint32_t dst_iova, uint32_t zero_iova,
                                    uint32_t lo_clamp, uint32_t hi_clamp) {
    int Wd, Hd, CH;
    choose_geom_pw(nh, Wd, Hd, CH);
    auto w = load_template(kDpuLutBody, 89);
    reg_set(w, 0x4004, kDpuPointer);
    reg_set(w, 0x5004, kDpuPointer);
    reg_set(w, 0x4010, 0x40000002u);
    reg_set(w, 0x4060, 0x903u);
    reg_set(w, 0x407c, 0x01004140u);
    reg_set(w, 0x4018, dst_iova);
    reg_set(w, 0x401c, uint32_t(Wd * Hd));
    reg_set(w, 0x4020, uint32_t(Wd - 1));
    reg_set(w, 0x4024, uint32_t(Hd - 1));
    reg_set(w, 0x4028, 0);
    reg_set(w, 0x402c, uint32_t(CH - 1));
    reg_set(w, 0x4030, (uint32_t(CH - 1) << 16) | 0x0f00u);
    reg_set(w, 0x4034, (uint32_t(Hd - 1) << 16) | uint32_t(Wd - 1));
    reg_set(w, 0x500c, uint32_t(Wd - 1));
    reg_set(w, 0x5010, uint32_t(Hd - 1));
    reg_set(w, 0x5014, uint32_t(CH - 1));
    reg_set(w, 0x5018, src_iova);
    reg_set(w, 0x501c, 0);
    reg_set(w, 0x5020, zero_iova);
    reg_set(w, 0x5024, zero_iova);
    reg_set(w, 0x502c, zero_iova);
    reg_set(w, 0x5030, zero_iova);
    reg_set(w, 0x5038, zero_iova);
    reg_set(w, 0x5040, 0);
    reg_set(w, 0x504c, 0);
    reg_set(w, 0x506c, 0);
    reg_set(w, 0x4188, lo_clamp << 16);
    reg_set(w, 0x418c, (lo_clamp << 16) | lo_clamp);
    reg_set(w, 0x4190, hi_clamp << 16);
    reg_set(w, 0x4194, (hi_clamp << 16) | hi_clamp);
    return w;
}

/* ---------------- GEMM template ---------------- */

uint32_t gemm_word(uint16_t reg, uint32_t val, unsigned m, unsigned k, unsigned n,
                   uint32_t in_iova, uint32_t w_iova, uint32_t out_iova) {
    unsigned kd = k / 32;
    switch (reg) {
    case 0x101C: return uint32_t(k * n * 2);
    case 0x1020: return k * 2;
    case 0x1024: return n - 1;
    case 0x1028: return ((kd * m) << 16) | (k - 1);
    case 0x102C: return m - 1;
    case 0x1030: return (k * 2) << 16;
    case 0x1034: return m - 1;
    case 0x103C: return kd << 16;
    case 0x1044: return 0x10000u | kd;
    case 0x1078: return m - 1;
    case 0x107C: return k - 1;
    case 0x1088: return in_iova;
    case 0x1090: return k / 8;
    case 0x1098: return (m + 3) & ~3u;
    case 0x1110: return w_iova;
    case 0x301C: return (m - 1) << 16;
    case 0x3020: return n - 1;
    case 0x4018: return out_iova;
    case 0x4024: return m - 1;
    case 0x4028: return n / 4 - 1;
    case 0x402C: return n - 1;
    case 0x4030: return ((n - 1) << 16) | 0x310u;
    case 0x4034: return (m - 1) << 16;
    case 0x40B8: return (n / 4 + 3) - (m * n) / 4;
    default: return val;
    }
}

int make_gemm_words(MtGraphRuntime* rt, unsigned m, unsigned k, unsigned n,
                    uint32_t in_iova, uint32_t w_iova, uint32_t out_iova,
                    std::vector<uint64_t>& ops) {
    if (!m || k < 32 || (k % 32) || n < 16 || (n % 16) || m * (k / 32) > 4096)
        return -1;
    ops.resize(RK3576_MM_FP16_OPS);
    for (int i = 0; i < RK3576_MM_FP16_OPS; ++i) {
        uint16_t op = kMtGemmTab[i].op, reg = kMtGemmTab[i].reg;
        uint32_t val = kMtGemmTab[i].val;
        if (op == TARGET_CNA || op == TARGET_CORE || op == TARGET_DPU)
            val = gemm_word(reg, val, m, k, n, in_iova, w_iova, out_iova);
        if (op == TARGET_DPU && reg == 0x4004) val = kDpuPointer;
        ops[i] = RegW(op, reg, val);
    }
    return 0;
}

/* ---------------- table load ---------------- */

int emit_table_load(MtGraphRuntime* rt, int kind) {
    uint32_t blob_off = kind == 1 ? rt->sig_table_blob : rt->phi_table_blob;
    const uint16_t* table = reinterpret_cast<const uint16_t*>(rt->const_base + blob_off);
    std::vector<uint64_t> w(kLutLoad, kLutLoad + sizeof(kLutLoad) / sizeof(kLutLoad[0]));
    reg_set(w, 0x4004, kDpuPointer);
    reg_set(w, 0x5004, kDpuPointer);
    struct Patch { uint32_t target, reg; uint32_t newv; };
    std::vector<Patch> patches;
    patches.push_back({0x1001, 0x4018, uint32_t(rt->arena_iova + rt->zero_off)});
    patches.push_back({0x2001, 0x5018, uint32_t(rt->arena_iova + rt->zero_off)});
    int bank = 0, idx = 0;
    for (auto& word : w) {
        uint32_t tg = uint32_t((word >> 48) & 0xffff);
        uint32_t reg = uint32_t(word & 0xffff);
        uint32_t val = uint32_t((word >> 16) & 0xffffffffu);
        if (tg == 0x1001 && reg == 0x4018) {
            word = RegW(0x1001, 0x4018, uint32_t(rt->arena_iova + rt->zero_off));
        } else if (tg == 0x2001 && reg == 0x5018) {
            word = RegW(0x2001, 0x5018, uint32_t(rt->arena_iova + rt->zero_off));
        } else if (tg == 0x1001 && reg == 0x4100) {
            bank = val == 0x20000u ? 1 : (val == 0x30000u ? 2 : 0);
            idx = 0;
        } else if (tg == 0x1001 && reg == 0x4104 && bank) {
            uint16_t v = table[(bank - 1) * 513 + idx++];
            word = RegW(0x1001, 0x4104, uint32_t(v));
        }
    }
    push_dpu_task(rt, w, 0x18, 7);
    return 0;
}

uint32_t scalar_slot(MtGraphRuntime* rt, uint32_t bits) {
    for (size_t i = 0; i < rt->scalar_bits.size(); ++i)
        if (rt->scalar_bits[i] == bits) return rt->scalar_offsets[i];
    if (rt->scalar_bits.size() >= 120) return UINT32_MAX;
    uint32_t off = rt->scalar_off + uint32_t(rt->scalar_bits.size() * 32);
    uint16_t* p = reinterpret_cast<uint16_t*>(
        static_cast<uint8_t*>(rt->arena.vaddr) + off);
    for (int k = 0; k < 16; ++k) p[k] = uint16_t(bits);
    rt->scalar_bits.push_back(bits);
    rt->scalar_offsets.push_back(off);
    return off;
}

/* ------------- profiling ------------- */
uint64_t g_prof_runs = 0, g_prof_submits = 0, g_prof_tasks = 0;
uint64_t g_prof_timeouts = 0, g_prof_recovered = 0;
uint64_t g_stage_tasks[kStageCount] = {}, g_stage_submits[kStageCount] = {};
double g_stage_ms[kStageCount] = {}, g_stage_hw_ms[kStageCount] = {};

} // namespace

/* ---------------- public runtime ---------------- */

int MtGraphRuntime::init(rk_npu_ctx* c, rk_npu_iommu_domain* d) {
    release();
    ctx = c;
    domain = d;
    return (ctx && domain) ? 0 : -1;
}

void MtGraphRuntime::release() {
    if (ctx) {
        for (auto& ch : chunks)
            if (ch.task.handle) rk_npu_mem_free(ctx, &ch.task);
        if (cmd.handle) rk_npu_mem_free(ctx, &cmd);
        if (arena.handle) rk_npu_mem_free(ctx, &arena);
    }
    chunks.clear();
    inputs.clear();
    outputs.clear();
    tasks.clear();
    scalar_bits.clear();
    scalar_offsets.clear();
    const_copies.clear();
    cmd = rk_npu_mem{};
    arena = rk_npu_mem{};
    ctx = nullptr;
    domain = nullptr;
    cur_table = 0;
}

int MtGraphRuntime::alloc_arena(size_t bytes) {
    if (!domain || !ctx || arena.handle || bytes == 0) return -1;
    int rc = rk_npu_mem_alloc(domain, bytes, RK_NPU_MEM_DATA_DEFAULT, &arena);
    if (rc) return rc;
    if (arena.dma_addr > UINT32_MAX || arena.size > UINT32_MAX - arena.dma_addr) {
        rk_npu_mem_free(ctx, &arena);
        arena = rk_npu_mem{};
        return -1;
    }
    std::memset(arena.vaddr, 0, bytes);
    rc = rk_npu_mem_sync(ctx, &arena, RK_NPU_SYNC_TO_DEVICE);
    if (rc) {
        rk_npu_mem_free(ctx, &arena);
        arena = rk_npu_mem{};
        return rc;
    }
    return 0;
}

int mt_builder_begin(MtGraphRuntime* rt, const void* constants,
                     uint32_t zero_off, uint32_t scalar_off,
                     uint32_t sig_table_blob, uint32_t phi_table_blob) {
    if (!rt || !rt->ctx || !rt->domain || !rt->arena.vaddr || !constants) return -1;
    rt->tasks.clear();
    rt->stage_ends.clear();
    rt->inputs.clear();
    rt->outputs.clear();
    rt->scalar_bits.clear();
    rt->scalar_offsets.clear();
    rt->const_copies.clear();
    rt->const_base = static_cast<const uint8_t*>(constants);
    rt->arena_iova = rt->arena.dma_addr;
    rt->zero_off = zero_off;
    rt->scalar_off = scalar_off;
    rt->sig_table_blob = sig_table_blob;
    rt->phi_table_blob = phi_table_blob;
    rt->cur_table = 0;
    return 0;
}

void mt_const_copy(MtGraphRuntime* rt, uint32_t arena_off,
                   uint32_t blob_off, uint32_t bytes) {
    if (!rt || !rt->arena.vaddr || !rt->const_base) return;
    rt->const_copies.push_back({arena_off, blob_off, bytes});
    std::memcpy(static_cast<uint8_t*>(rt->arena.vaddr) + arena_off,
                rt->const_base + blob_off, bytes);
}

int mt_emit_gemm(MtGraphRuntime* rt, int M, int K, int N,
                 uint32_t a_off, uint32_t w_off, uint32_t c_off) {
    if (!rt) return -1;
    std::vector<uint64_t> ops;
    uint32_t a = uint32_t(rt->arena_iova + a_off);
    uint32_t w = uint32_t(rt->arena_iova + w_off);
    uint32_t c = uint32_t(rt->arena_iova + c_off);
    if (make_gemm_words(rt, unsigned(M), unsigned(K), unsigned(N), a, w, c, ops))
        return -1;
    static int split_task = -1;
    if (split_task < 0) split_task = std::getenv("MT_SPLIT_TASK") ? 1 : 0;
    if (split_task) {
        uint32_t m0 = std::getenv("MT_SPLIT_M0") ? uint32_t(std::strtoul(std::getenv("MT_SPLIT_M0"), nullptr, 0))
                                                 : (split_task == 2 ? 0x1du : 0x05u);
        uint32_t m1 = std::getenv("MT_SPLIT_M1") ? uint32_t(std::strtoul(std::getenv("MT_SPLIT_M1"), nullptr, 0))
                                                 : (split_task == 2 ? 0x18u : 0x08u);
        std::vector<uint64_t> cw, dw;
        for (int i = 0; i < RK3576_MM_FP16_OPS - 4; ++i) {
            uint32_t tg = uint32_t((ops[i] >> 48) & 0xffff);
            if (tg == TARGET_CNA || tg == TARGET_CORE) cw.push_back(ops[i]);
            else if (tg == TARGET_DPU) dw.push_back(ops[i]);
        }
        if (split_task == 2) {
            uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
            auto dummy = make_copy_body(16, zero, zero, zero);
            cw.insert(cw.end(), dummy.begin(), dummy.end());
        }
        push_trailer(cw, m0);
        push_trailer(dw, m1);
        MtGraphRuntime::TaskProg t0;
        t0.words = std::move(cw);
        t0.enable_mask = m0;
        t0.op_idx = 0;
        t0.kind = 9;
        rt->tasks.push_back(std::move(t0));
        MtGraphRuntime::TaskProg t1;
        t1.words = std::move(dw);
        t1.enable_mask = m1;
        t1.op_idx = 0;
        t1.kind = 1;
        rt->tasks.push_back(std::move(t1));
        return 0;
    }
    MtGraphRuntime::TaskProg tp;
    tp.words = std::move(ops);
    tp.enable_mask = 0x0d;
    tp.op_idx = 0;
    tp.kind = 1;
    rt->tasks.push_back(std::move(tp));
    return 0;
}

int mt_emit_gemm_half(MtGraphRuntime* rt, int M, int K, int N,
                      uint32_t a_off, uint32_t w_off, uint32_t c_off) {
    if (!rt || M <= 0 || K <= 0 || N <= 0 || N % 16) return -1;
    MtGraphRuntime::TaskProg tp;
    if (make_gemm_words(rt, unsigned(M), unsigned(K), unsigned(N),
                        uint32_t(rt->arena_iova+a_off), uint32_t(rt->arena_iova+w_off),
                        uint32_t(rt->arena_iova+c_off), tp.words)) return -1;
    // Native FP16 writeback fields captured from RK3576 MatMul API output type 4.
    reg_set(tp.words, 0x4010, 0x40000002u);
    reg_set(tp.words, 0x4028, M == 1 ? 0u : uint32_t(N/8-1));
    reg_set(tp.words, 0x4030, (uint32_t(N-1)<<16)|0x710u);
    reg_set(tp.words, 0x4050, 0x00021111u);
    reg_set(tp.words, 0x40b0, 0x00010001u);
    reg_set(tp.words, 0x40b8, uint32_t(1 + N/8 - M*N/8));
    tp.enable_mask=0x0d;
    tp.op_idx=0;
    tp.kind=1;
    rt->tasks.push_back(std::move(tp));
    return 0;
}

int mt_emit_gemm_half_native8(MtGraphRuntime* rt,int M,int K,int N,int physical_width,
                              uint32_t a_off,uint32_t w_off,uint32_t c_off) {
    if(!rt || M<=0 || N<=0 || N%16 || physical_width<M || c_off%16 ||
        uint64_t(c_off)+uint64_t(N/8-1)*physical_width*16+uint64_t(M)*16>rt->arena.size) return -1;
    int rc=mt_emit_gemm_half(rt,M,K,N,a_off,w_off,c_off);
    if(rc) return rc;
    auto& words=rt->tasks.back().words;
    // FP16 NC1W8: write successive eight-channel surfaces with the full
    // physical width. The caller can offset the base for a history prefix.
    reg_set(words,0x401c,uint32_t(physical_width));
    reg_set(words,0x4028,0);
    reg_set(words,0x40b8,uint32_t(2*physical_width-M));
    return 0;
}

int mt_emit_convert(MtGraphRuntime* rt, int nf, uint32_t src_off, uint32_t dst_off) {
    if (!rt || nf <= 0 || (nf % 8)) return -1;
    uint32_t src = uint32_t(rt->arena_iova + src_off);
    uint32_t dst = uint32_t(rt->arena_iova + dst_off);
    uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
    auto body = make_convert_body(nf, src, dst, zero);
    push_dpu_task(rt, body, 0x18, 2);
    return 0;
}

int mt_emit_copy(MtGraphRuntime* rt, int nh, uint32_t src_off, uint32_t dst_off) {
    if (!rt || nh <= 0 || (nh % 8)) return -1;
    uint32_t src = uint32_t(rt->arena_iova + src_off);
    uint32_t dst = uint32_t(rt->arena_iova + dst_off);
    uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
    auto body = make_copy_body(nh, src, dst, zero);
    push_dpu_task(rt, body, 0x18, 3);
    return 0;
}

int mt_emit_native8_to_dense(MtGraphRuntime* rt,int time,int channels,int physical_width,
                             uint32_t src_off,uint32_t dst_off) {
    if(!rt || time<2 || channels<8 || channels%8 || physical_width<time || src_off%16 || dst_off%16 ||
        uint64_t(src_off)+uint64_t(channels/8-1)*physical_width*16+uint64_t(time)*16>rt->arena.size ||
        uint64_t(dst_off)+uint64_t(time)*channels*2>rt->arena.size) return -1;
    const uint32_t zero=uint32_t(rt->arena_iova+rt->zero_off);
    // One 8-channel surface per task. WDMA notch advances by one dense
    // destination row; the source surface remains contiguous in NC1W8.
    for(int group=0;group<channels/8;++group) {
        uint32_t src=uint32_t(rt->arena_iova+src_off+group*physical_width*16);
        uint32_t dst=uint32_t(rt->arena_iova+dst_off+group*16);
        auto body=make_copy_body(time*8,src,dst,zero);
        reg_set(body,0x401c,1);
        reg_set(body,0x4020,0);
        reg_set(body,0x4024,uint32_t(time-1));
        reg_set(body,0x4028,uint32_t(channels/8-1));
        reg_set(body,0x402c,7);
        reg_set(body,0x4030,0x00070f00u);
        reg_set(body,0x4034,uint32_t(time-1)<<16);
        reg_set(body,0x40b8,0);
        reg_set(body,0x500c,0);
        reg_set(body,0x5010,uint32_t(time-1));
        reg_set(body,0x5014,7);
        reg_set(body,0x5040,uint32_t(time));
        push_dpu_task(rt,body,0x18,3);
    }
    return 0;
}

int mt_emit_ew(MtGraphRuntime* rt, int op, int nh,
               uint32_t a_off, uint32_t b_off, uint32_t dst_off) {
    if (!rt || nh <= 0 || (nh % 8) || op < 0 || op > 3) return -1;
    uint32_t ew_cfg = op == 0 ? 0x0002c0c0u :
                      op == 1 ? 0x010f4194u :
                      op == 2 ? 0x0000c0c0u : 0x0001c0c0u;
    uint32_t a = uint32_t(rt->arena_iova + a_off);
    uint32_t b = uint32_t(rt->arena_iova + b_off);
    uint32_t d = uint32_t(rt->arena_iova + dst_off);
    uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
    auto body = make_ew_body(ew_cfg, false, nh, a, b, d, zero);
    push_dpu_task(rt, body, 0x18, 4);
    return 0;
}

static int emit_scalar_ew(MtGraphRuntime* rt, int nh, uint32_t src_off,
                          uint32_t scalar_bits, uint32_t dst_off, uint32_t ew_cfg) {
    if (!rt || nh <= 0 || (nh % 8)) return -1;
    uint32_t soff = scalar_slot(rt, scalar_bits);
    if (soff == UINT32_MAX) return -1;
    uint32_t a = uint32_t(rt->arena_iova + src_off);
    uint32_t d = uint32_t(rt->arena_iova + dst_off);
    uint32_t b = uint32_t(rt->arena_iova + soff);
    uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
    auto body = make_ew_body(ew_cfg, true, nh, a, b, d, zero);
    push_dpu_task(rt, body, 0x18, 5);
    return 0;
}

int mt_emit_scale(MtGraphRuntime* rt, int nh, uint32_t src_off,
                  uint32_t scalar_bits, uint32_t dst_off) {
    return emit_scalar_ew(rt, nh, src_off, scalar_bits, dst_off, 0x010f4194u);
}

int mt_emit_scalar_ew(MtGraphRuntime* rt,int op,int nh,uint32_t src_off,
                      uint32_t scalar_bits,uint32_t dst_off) {
    if(op<0 || op>3) return -1;
    const uint32_t config[]={0x0002c0c0u,0x010f4194u,0x0000c0c0u,0x0001c0c0u};
    return emit_scalar_ew(rt,nh,src_off,scalar_bits,dst_off,config[op]);
}

int mt_emit_prelu(MtGraphRuntime* rt, int nh, uint32_t src_off,
                  uint32_t scalar_bits, uint32_t dst_off) {
    // EW_MUL_PRELU (bit 5) limits the multiplication to negative values.
    return emit_scalar_ew(rt, nh, src_off, scalar_bits, dst_off, 0x010f41b4u);
}

int mt_emit_lut(MtGraphRuntime* rt, int mode, int nh,
                uint32_t src_off, uint32_t dst_off) {
    if (!rt || nh <= 0 || (nh % 8) || mode < 0 || mode > 2) return -1;
    int req_table = mode == 2 ? 2 : 1;
    if (rt->cur_table != req_table) {
        if (emit_table_load(rt, req_table)) return -1;
        rt->cur_table = req_table;
    }
    uint32_t toff = req_table == 1 ? rt->sig_table_blob : rt->phi_table_blob;
    const uint16_t* table = reinterpret_cast<const uint16_t*>(rt->const_base + toff);
    uint32_t lo = table[0];
    uint32_t hi = table[513 + 512];
    uint32_t a = uint32_t(rt->arena_iova + src_off);
    uint32_t d = uint32_t(rt->arena_iova + dst_off);
    uint32_t zero = uint32_t(rt->arena_iova + rt->zero_off);
    auto body = make_lut_body(mode, nh, a, d, zero, lo, hi);
    push_dpu_task(rt, body, 0x18, 6);
    if (mode == 1) {
        /* tanh(x) = 2*sigmoid(2x) - 1; the unsigned sigmoid decode is clean
         * at x~0 (signed affine decode has a LUT boundary spike). */
        uint32_t two = scalar_slot(rt, 0x4000u);   /* 2.0 */
        uint32_t neg1 = scalar_slot(rt, 0xbc00u);  /* -1.0 */
        if (two == UINT32_MAX || neg1 == UINT32_MAX) return -1;
        uint32_t d_iova = uint32_t(rt->arena_iova + dst_off);
        auto b1 = make_ew_body(0x010f4194u, true, nh, d_iova,
                               uint32_t(rt->arena_iova + two), d_iova, zero);
        push_dpu_task(rt, b1, 0x18, 5);
        auto b2 = make_ew_body(0x0002c0c0u, true, nh, d_iova,
                               uint32_t(rt->arena_iova + neg1), d_iova, zero);
        push_dpu_task(rt, b2, 0x18, 8);
    }
    return 0;
}

int mt_add_input(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose) {
    if (!rt) return -1;
    MtIoDesc d;
    d.off = off; d.T = T; d.C = C; d.P = P; d.transpose = transpose;
    rt->inputs.push_back(d);
    return 0;
}

int mt_add_output(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose) {
    if (!rt) return -1;
    MtIoDesc d;
    d.off = off; d.T = T; d.C = C; d.P = P; d.transpose = transpose;
    rt->outputs.push_back(d);
    return 0;
}

int mt_add_input_dense(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose,int layout) {
    int rc=mt_add_input(rt,off,T,C,P,transpose);
    if (!rc) rt->inputs.back().dense=layout;
    return rc;
}
int mt_add_output_dense(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose,int layout) {
    int rc=mt_add_output(rt,off,T,C,P,transpose);
    if (!rc) rt->outputs.back().dense=layout;
    return rc;
}
int mt_add_input_native8(MtGraphRuntime* rt,uint32_t off,int T,int C,int P,int transpose) {
    int rc=mt_add_input(rt,off,T,C,P,transpose);
    if(!rc)rt->inputs.back().dense=2;
    return rc;
}
int mt_add_output_native8(MtGraphRuntime* rt,uint32_t off,int T,int C,int P,int transpose) {
    int rc=mt_add_output(rt,off,T,C,P,transpose);
    if(!rc)rt->outputs.back().dense=2;
    return rc;
}

int mt_builder_finish(MtGraphRuntime* rt) {
    if (!rt || !rt->ctx || !rt->domain || !rt->arena.vaddr) return -1;
    const size_t ntasks = rt->tasks.size();
    if (!ntasks) return -1;
    std::vector<uint32_t> slot_words(ntasks), slot_off(ntasks);
    uint64_t total_words = 0;
    for (size_t i = 0; i < ntasks; ++i) {
        uint32_t len = uint32_t(rt->tasks[i].words.size());
        uint32_t slot = len + (len & 1u);
        slot_words[i] = slot;
        slot_off[i] = uint32_t(total_words);
        total_words += slot;
    }
    if (total_words * 8 + 64 > size_t(UINT32_MAX)) return -1;
    int rc = rk_npu_mem_alloc(rt->domain, size_t(total_words) * 8 + 64,
                              RK_NPU_MEM_DATA_DEFAULT, &rt->cmd);
    if (rc) return rc;
    if (rt->cmd.dma_addr > UINT32_MAX) return -1;
    std::memset(rt->cmd.vaddr, 0, rt->cmd.size);
    uint64_t* cmd = static_cast<uint64_t*>(rt->cmd.vaddr);
    const uint32_t cmd_iova = uint32_t(rt->cmd.dma_addr);

    int chunk_tasks = kChunkTasks;
    if (const char* e = std::getenv("MT_CHUNK")) {
        int v = std::atoi(e);
        if (v > 0) chunk_tasks = v;
    }
    std::vector<std::pair<size_t, size_t>> ranges;
    if (std::getenv("MT_SPLIT_GEMM")) {
        size_t start = 0;
        for (size_t i = 0; i < ntasks; ++i) {
            bool boundary = (rt->tasks[i].kind == 1) ||
                            (i + 1 - start >= size_t(chunk_tasks)) ||
                            std::binary_search(rt->stage_ends.begin(), rt->stage_ends.end(), i + 1);
            if (boundary || i + 1 == ntasks) {
                ranges.push_back({start, i + 1});
                start = i + 1;
            }
        }
    } else {
        size_t start = 0;
        while (start < ntasks) {
            size_t end = std::min(ntasks, start + size_t(chunk_tasks));
            // End submissions at module boundaries to preserve the handoff.
            const auto boundary = std::upper_bound(rt->stage_ends.begin(), rt->stage_ends.end(), start);
            if (boundary != rt->stage_ends.end()) end = std::min(end, *boundary);
            while (end < ntasks && rt->tasks[end - 1].kind == 9) ++end;
            ranges.push_back({start, end});
            start = end;
        }
    }
    rt->chunks.reserve(ranges.size());
    for (size_t ci = 0; ci < ranges.size(); ++ci) {
        size_t start = ranges[ci].first;
        size_t end = ranges[ci].second;
        uint32_t count = uint32_t(end - start);
        size_t bytes = size_t(count) * sizeof(rknpu_task);
        bytes = (bytes + 4095) & ~size_t(4095);
        if (bytes < 4096) bytes = 4096;
        MtChunk chunk;
        chunk.stage = unsigned(std::upper_bound(rt->stage_ends.begin(),
                                                 rt->stage_ends.end(), start) - rt->stage_ends.begin());
        if (chunk.stage >= kStageCount) return -1;
        rc = rk_npu_mem_alloc(rt->domain, bytes, RK_NPU_MEM_TASK_PAGED, &chunk.task);
        if (rc) return rc;
        chunk.count = count;
        std::memset(chunk.task.vaddr, 0, chunk.task.size);
        auto* tk = static_cast<rknpu_task*>(chunk.task.vaddr);
        for (size_t j = 0; j < count; ++j) {
            size_t ti = start + j;
            auto& words = rt->tasks[ti].words;
            uint32_t len = uint32_t(words.size());
            uint64_t* dst = cmd + slot_off[ti];
            std::memcpy(dst, words.data(), size_t(len) * 8);
            if (j + 1 < count) {
                size_t ni = ti + 1;
                uint32_t next_addr = cmd_iova + uint32_t(slot_off[ni]) * 8u;
                uint32_t next_total = uint32_t(rt->tasks[ni].words.size());
                dst[len - 4] = RegW(0x0101, 0x0010, next_addr & 0xfffffff0u);
                dst[len - 3] = RegW(0x0101, 0x0014, (next_total - 1u) / 2u);
            } else {
                dst[len - 4] = RegW(0x0000, 0x0000, 0);
                dst[len - 3] = RegW(0x0101, 0x0014, 0);
            }
            dst[len - 2] = RegW(0x0041, 0x0000, 0);
            dst[len - 1] = RegW(0x0081, 0x0008, rt->tasks[ti].enable_mask);
            std::memset(&tk[j], 0, sizeof(rknpu_task));
            tk[j].regcmd_addr = cmd_iova + uint64_t(slot_off[ti]) * 8u;
            tk[j].regcfg_amount = len - 4u;
            tk[j].op_idx = rt->tasks[ti].op_idx;
            tk[j].enable_mask = rt->tasks[ti].enable_mask;
            tk[j].int_mask = 0x300;
            tk[j].int_clear = 0x1ffff;
        }
        rt->chunks.push_back(chunk);
    }

    rc = rk_npu_mem_sync(rt->ctx, &rt->cmd, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    for (auto& ch : rt->chunks) {
        rc = rk_npu_mem_sync(rt->ctx, &ch.task, RK_NPU_SYNC_TO_DEVICE);
        if (rc) return rc;
    }
    rc = rk_npu_mem_sync(rt->ctx, &rt->arena, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rt->tasks.clear();
    rt->stage_ends.clear();
    rt->tasks.shrink_to_fit();
    rt->cur_table = 0;
    return 0;
}

extern "C" void mt_prof_reset(void) {
    g_prof_runs = g_prof_submits = g_prof_tasks = 0;
    g_prof_timeouts = g_prof_recovered = 0;
    std::fill_n(g_stage_tasks, kStageCount, 0);
    std::fill_n(g_stage_submits, kStageCount, 0);
    std::fill_n(g_stage_ms, kStageCount, 0.0);
    std::fill_n(g_stage_hw_ms, kStageCount, 0.0);
}

extern "C" void mt_prof_dump(void) {
    std::printf("  submission timeouts=%llu recovered=%llu\n",
                static_cast<unsigned long long>(g_prof_timeouts),
                static_cast<unsigned long long>(g_prof_recovered));
    if (!g_prof_runs) return;
    std::printf("  total: invocations=%llu submits=%llu tasks=%llu\n",
                static_cast<unsigned long long>(g_prof_runs),
                static_cast<unsigned long long>(g_prof_submits),
                static_cast<unsigned long long>(g_prof_tasks));
    const char* names[] = {"encoder", "enhance", "decoder"};
    for (unsigned i = 0; i < kStageCount; ++i)
        std::printf("STAGE %s ms=%.4f hw_ms=%.4f tasks=%.1f submits=%.1f\n", names[i],
                    g_stage_ms[i] / g_prof_runs, g_stage_hw_ms[i] / g_prof_runs,
                    double(g_stage_tasks[i]) / g_prof_runs,
                    double(g_stage_submits[i]) / g_prof_runs);
    std::printf("  per run: submits=%.2f tasks=%.2f\n",
                double(g_prof_submits) / double(g_prof_runs),
                double(g_prof_tasks) / double(g_prof_runs));
}

#if defined(__aarch64__)
static inline void transpose4(float32x4_t& a, float32x4_t& b, float32x4_t& c, float32x4_t& d) {
    float32x4x2_t ab=vtrnq_f32(a,b), cd=vtrnq_f32(c,d);
    a=vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(cd.val[0]));
    b=vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(cd.val[1]));
    c=vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(cd.val[0]));
    d=vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(cd.val[1]));
}
static inline void store_half_group(uint16_t* dst,float32x4_t x) {
    vst1q_u16(dst,vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(x)),vdup_n_u16(0)));
}
static inline float32x4_t load_half_group(const uint16_t* src) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src)));
}
static inline void transpose4_half(uint16x4_t& a,uint16x4_t& b,uint16x4_t& c,uint16x4_t& d) {
    auto ab=vtrn_u16(a,b),cd=vtrn_u16(c,d);
    auto even=vtrn_u32(vreinterpret_u32_u16(ab.val[0]),vreinterpret_u32_u16(cd.val[0]));
    auto odd=vtrn_u32(vreinterpret_u32_u16(ab.val[1]),vreinterpret_u32_u16(cd.val[1]));
    a=vreinterpret_u16_u32(even.val[0]); b=vreinterpret_u16_u32(odd.val[0]);
    c=vreinterpret_u16_u32(even.val[1]); d=vreinterpret_u16_u32(odd.val[1]);
}
static void pack_fast(const MtIoDesc& d,const float* src,uint16_t* dst) {
    const int row=2*d.P;
    std::memset(dst,0,size_t(d.T)*row*2);
    if (!d.transpose) {
        for (int t=0;t<d.T;++t) {
            const float* in=src+size_t(t)*d.C;
            uint16_t* out=dst+size_t(t)*row;
            int c=0;
            for (;c+4<=d.C;c+=4) store_half_group(out+PosOf(c),vld1q_f32(in+c));
            for (;c<d.C;++c) out[PosOf(c)]=float_to_half(in[c]);
        }
        return;
    }
    int t=0;
    for (;t+4<=d.T;t+=4) {
        int c=0;
        for (;c+4<=d.C;c+=4) {
            float32x4_t a=vld1q_f32(src+size_t(c)*d.T+t), b=vld1q_f32(src+size_t(c+1)*d.T+t);
            float32x4_t e=vld1q_f32(src+size_t(c+2)*d.T+t), f=vld1q_f32(src+size_t(c+3)*d.T+t);
            transpose4(a,b,e,f);
            store_half_group(dst+size_t(t)*row+PosOf(c),a);
            store_half_group(dst+size_t(t+1)*row+PosOf(c),b);
            store_half_group(dst+size_t(t+2)*row+PosOf(c),e);
            store_half_group(dst+size_t(t+3)*row+PosOf(c),f);
        }
        for (;c<d.C;++c) for (int u=0;u<4;++u) dst[size_t(t+u)*row+PosOf(c)]=float_to_half(src[size_t(c)*d.T+t+u]);
    }
    for (;t<d.T;++t) for (int c=0;c<d.C;++c) dst[size_t(t)*row+PosOf(c)]=float_to_half(src[size_t(c)*d.T+t]);
}
static void unpack_fast(const MtIoDesc& d,const uint16_t* src,float* dst) {
    const int row=2*d.P;
    if (!d.transpose) {
        for (int t=0;t<d.T;++t) {
            const uint16_t* in=src+size_t(t)*row;
            float* out=dst+size_t(t)*d.C;
            int c=0;
            for (;c+4<=d.C;c+=4) vst1q_f32(out+c,load_half_group(in+PosOf(c)));
            for (;c<d.C;++c) out[c]=half_to_float(in[PosOf(c)]);
        }
        return;
    }
    int t=0;
    for (;t+4<=d.T;t+=4) {
        int c=0;
        for (;c+4<=d.C;c+=4) {
            float32x4_t a=load_half_group(src+size_t(t)*row+PosOf(c));
            float32x4_t b=load_half_group(src+size_t(t+1)*row+PosOf(c));
            float32x4_t e=load_half_group(src+size_t(t+2)*row+PosOf(c));
            float32x4_t f=load_half_group(src+size_t(t+3)*row+PosOf(c));
            transpose4(a,b,e,f);
            vst1q_f32(dst+size_t(c)*d.T+t,a); vst1q_f32(dst+size_t(c+1)*d.T+t,b);
            vst1q_f32(dst+size_t(c+2)*d.T+t,e); vst1q_f32(dst+size_t(c+3)*d.T+t,f);
        }
        for (;c<d.C;++c) for (int u=0;u<4;++u) dst[size_t(c)*d.T+t+u]=half_to_float(src[size_t(t+u)*row+PosOf(c)]);
    }
    for (;t<d.T;++t) for (int c=0;c<d.C;++c) dst[size_t(c)*d.T+t]=half_to_float(src[size_t(t)*row+PosOf(c)]);
}
#endif

static int mt_tree_size(int time) { int size=1; while(size<time) size*=2; return size; }
static int mt_tree_row(int time,int size) { int result=0; for (;size>1;size/=2,time/=2) result=2*result+(time%2); return result; }
static uint64_t mt_io_bytes(const MtIoDesc& d) {
    if(d.dense==2) return uint64_t((d.C+7)/8)*8*d.P*2;
    return uint64_t(d.dense==3?mt_tree_size(d.T):d.T)*(d.dense?1:2)*d.P*2;
}
static void pack_half(const MtIoDesc& d,const uint16_t* src,uint16_t* dst) {
    if (d.dense==3) {
        int size=mt_tree_size(d.T);
        std::memset(dst,0,size_t(size)*d.P*2);
        for(int t=0;t<d.T;++t) std::copy_n(src+size_t(t)*d.C,d.C,dst+size_t(mt_tree_row(t,size))*d.P);
        return;
    }
    if (d.dense==2) {
        std::memset(dst,0,size_t((d.C+7)/8)*8*d.P*2);
        for(int c=0;c<d.C;c+=8) {
            int valid=std::min(8,d.C-c),t=0;
#if defined(__aarch64__)
            if(d.transpose && valid==8) for(;t+4<=d.T;t+=4) {
                uint16x4_t a[8];for(int i=0;i<8;++i)a[i]=vld1_u16(src+size_t(c+i)*d.T+t);
                transpose4_half(a[0],a[1],a[2],a[3]);transpose4_half(a[4],a[5],a[6],a[7]);
                for(int i=0;i<4;++i)vst1q_u16(dst+(size_t(c/8)*d.P+t+i)*8,vcombine_u16(a[i],a[i+4]));
            }
#endif
            for(;t<d.T;++t) {
                auto* out=dst+(size_t(c/8)*d.P+t)*8;
                if(!d.transpose)std::copy_n(src+size_t(t)*d.C+c,valid,out);
                else for(int i=0;i<valid;++i)out[i]=src[size_t(c+i)*d.T+t];
            }
        }
        return;
    }
    const int row=d.dense?d.P:2*d.P;
    if (d.dense && !d.transpose) {
        for (int t=0;t<d.T;++t) {
            if (!d.transpose) std::copy_n(src+size_t(t)*d.C,d.C,dst+size_t(t)*row); else for (int c=0;c<d.C;++c) dst[size_t(t)*row+c]=src[size_t(c)*d.T+t];
            std::fill(dst+size_t(t)*row+d.C,dst+size_t(t+1)*row,0);
        }
        return;
    }
    std::memset(dst,0,size_t(d.T)*row*2);
#if defined(__aarch64__)
    if (d.transpose) {
        int t=0;
        for (;t+4<=d.T;t+=4) {
            int c=0;
            for (;c+4<=d.C;c+=4) {
                uint16x4_t a=vld1_u16(src+size_t(c)*d.T+t),b=vld1_u16(src+size_t(c+1)*d.T+t);
                uint16x4_t e=vld1_u16(src+size_t(c+2)*d.T+t),f=vld1_u16(src+size_t(c+3)*d.T+t);
                transpose4_half(a,b,e,f);
                if(d.dense) vst1_u16(dst+size_t(t)*row+c,a); else vst1q_u16(dst+size_t(t)*row+PosOf(c),vcombine_u16(a,vdup_n_u16(0)));
                if(d.dense) vst1_u16(dst+size_t(t+1)*row+c,b); else vst1q_u16(dst+size_t(t+1)*row+PosOf(c),vcombine_u16(b,vdup_n_u16(0)));
                if(d.dense) vst1_u16(dst+size_t(t+2)*row+c,e); else vst1q_u16(dst+size_t(t+2)*row+PosOf(c),vcombine_u16(e,vdup_n_u16(0)));
                if(d.dense) vst1_u16(dst+size_t(t+3)*row+c,f); else vst1q_u16(dst+size_t(t+3)*row+PosOf(c),vcombine_u16(f,vdup_n_u16(0)));
            }
            for (;c<d.C;++c) for(int u=0;u<4;++u) dst[size_t(t+u)*row+(d.dense?c:PosOf(c))]=src[size_t(c)*d.T+t+u];
        }
        for (;t<d.T;++t) for(int c=0;c<d.C;++c) dst[size_t(t)*row+(d.dense?c:PosOf(c))]=src[size_t(c)*d.T+t];
        return;
    }
#endif
    for (int t=0;t<d.T;++t) {
        if (!d.transpose) {
            int c=0;
#if defined(__aarch64__)
            for (;c+4<=d.C;c+=4) vst1q_u16(dst+size_t(t)*row+PosOf(c),vcombine_u16(vld1_u16(src+size_t(t)*d.C+c),vdup_n_u16(0)));
#endif
            for (;c<d.C;++c) dst[size_t(t)*row+(d.dense?c:PosOf(c))]=src[size_t(t)*d.C+c];
        } else {
            for (int c=0;c<d.C;++c) dst[size_t(t)*row+(d.dense?c:PosOf(c))]=src[size_t(c)*d.T+t];
        }
    }
}
static void unpack_half(const MtIoDesc& d,const uint16_t* src,uint16_t* dst) {
    if (d.dense==3) {
        int size=mt_tree_size(d.T);
        for(int t=0;t<d.T;++t) std::copy_n(src+size_t(mt_tree_row(t,size))*d.P,d.C,dst+size_t(t)*d.C);
        return;
    }
    if (d.dense==2) {
        for(int t=0;t<d.T;++t)for(int c=0;c<d.C;c+=8) {
            int valid=std::min(8,d.C-c);
            const auto* in=src+(size_t(c/8)*d.P+t)*8;
            if(!d.transpose)std::copy_n(in,valid,dst+size_t(t)*d.C+c);
            else for(int i=0;i<valid;++i)dst[size_t(c+i)*d.T+t]=in[i];
        }
        return;
    }
    const int row=d.dense?d.P:2*d.P;
    if (d.dense && !d.transpose) {
        for (int t=0;t<d.T;++t) { if (!d.transpose) std::copy_n(src+size_t(t)*row,d.C,dst+size_t(t)*d.C); else for (int c=0;c<d.C;++c) dst[size_t(c)*d.T+t]=src[size_t(t)*row+c]; }
        return;
    }
#if defined(__aarch64__)
    if (d.transpose) {
        int t=0;
        for (;t+4<=d.T;t+=4) {
            int c=0;
            for (;c+4<=d.C;c+=4) {
                uint16x4_t a=vld1_u16(src+size_t(t)*row+(d.dense?c:PosOf(c))),b=vld1_u16(src+size_t(t+1)*row+(d.dense?c:PosOf(c)));
                uint16x4_t e=vld1_u16(src+size_t(t+2)*row+(d.dense?c:PosOf(c))),f=vld1_u16(src+size_t(t+3)*row+(d.dense?c:PosOf(c)));
                transpose4_half(a,b,e,f);
                vst1_u16(dst+size_t(c)*d.T+t,a); vst1_u16(dst+size_t(c+1)*d.T+t,b);
                vst1_u16(dst+size_t(c+2)*d.T+t,e); vst1_u16(dst+size_t(c+3)*d.T+t,f);
            }
            for (;c<d.C;++c) for(int u=0;u<4;++u) dst[size_t(c)*d.T+t+u]=src[size_t(t+u)*row+(d.dense?c:PosOf(c))];
        }
        for (;t<d.T;++t) for(int c=0;c<d.C;++c) dst[size_t(c)*d.T+t]=src[size_t(t)*row+(d.dense?c:PosOf(c))];
        return;
    }
#endif
    for (int t=0;t<d.T;++t) {
        if (!d.transpose) {
            int c=0;
#if defined(__aarch64__)
            for (;c+4<=d.C;c+=4) vst1_u16(dst+size_t(t)*d.C+c,vld1_u16(src+size_t(t)*row+(d.dense?c:PosOf(c))));
#endif
            for (;c<d.C;++c) dst[size_t(t)*d.C+c]=src[size_t(t)*row+(d.dense?c:PosOf(c))];
        } else {
            for (int c=0;c<d.C;++c) dst[size_t(c)*d.T+t]=src[size_t(t)*row+(d.dense?c:PosOf(c))];
        }
    }
}

template<typename T> static int mt_graph_run_once(MtGraphRuntime* rt, void* arena, const void* constants,
                            const T* const* inputs, T* const* outputs, bool fast) {
    if (!rt || !rt->ctx || !rt->domain || !rt->arena.vaddr || !arena ||
        !constants || !inputs || !outputs)
        return -1;
    uint8_t* base = static_cast<uint8_t*>(rt->arena.vaddr);

    /* pack inputs into expanded FP16 canonical layout */
    for (size_t idx = 0; idx < rt->inputs.size(); ++idx) {
        const MtIoDesc& d = rt->inputs[idx];
        uint16_t* dst = reinterpret_cast<uint16_t*>(base + d.off);
        if constexpr(std::is_same_v<T,uint16_t>) { pack_half(d,inputs[idx],dst); }
        else {
        const float* src = inputs[idx];
        if (d.dense) { std::vector<uint16_t> half(size_t(d.T)*d.C); for (size_t i=0;i<half.size();++i) half[i]=float_to_half(src[i]); pack_half(d,half.data(),dst); continue; }
#if defined(__aarch64__)
        if (fast) { pack_fast(d,src,dst); continue; }
#else
        (void)fast;
#endif
        const int row_halfs = 2 * d.P;
        for (int t = 0; t < d.T; ++t) {
            uint16_t* row = dst + size_t(t) * row_halfs;
            std::memset(row, 0, size_t(row_halfs) * 2);
            for (int c = 0; c < d.C; ++c) {
                float v = d.transpose ? src[size_t(c) * d.T + t]
                                      : src[size_t(t) * d.C + c];
                row[PosOf(c)] = float_to_half(v);
            }
        }
        }
    }
    /* flush input spans to device */
    for (const auto& d : rt->inputs) {
        uint64_t bytes = mt_io_bytes(d);
        rk_npu_mem view{};
        int rc = rk_npu_mem_view(&rt->arena, d.off, bytes, &view);
        if (rc) return rc;
        rc = rk_npu_mem_sync(rt->ctx, &view, RK_NPU_SYNC_TO_DEVICE);
        if (rc) return rc;
    }

    /* submit prebuilt PC-chained chunks sequentially */
    for (const auto& ch : rt->chunks) {
        rknpu_submit job{};
        job.flags = RKNPU_JOB_PC |
                    (std::getenv("MT_PP") ? (uint32_t)RKNPU_JOB_PINGPONG : 0u);
        job.timeout = kSubmitTimeoutMs;
        job.task_number = ch.count;
        job.task_obj_addr = ch.task.obj_addr;
        job.iommu_domain_id = rt->domain->id;
        job.fence_fd = -1;
        job.core_mask = 1u;
        job.subcore_task[0] = {0u, ch.count};
        errno = 0;
        auto begin = std::chrono::steady_clock::now();
        if (ioctl(rt->ctx->fd, IOCTL_SUBMIT, &job) < 0) {
            const int error = errno;
            if (error == ETIMEDOUT) ++g_prof_timeouts;
            std::fprintf(stderr, "NPU submit failed: chunk=%zu tasks=%u counter=%u errno=%d\n",
                         size_t(&ch - rt->chunks.data()), ch.count, job.task_counter, error);
            return -1000 - error;
        }
        const double elapsed = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        g_stage_ms[ch.stage] += elapsed;
        g_stage_hw_ms[ch.stage] += job.hw_elapse_time / 1e6;
        g_stage_submits[ch.stage]++;
        g_stage_tasks[ch.stage] += ch.count;
        g_prof_submits++;
        g_prof_tasks += ch.count;
    }

    /* invalidate and unpack outputs */
    for (const auto& d : rt->outputs) {
        uint64_t bytes = mt_io_bytes(d);
        rk_npu_mem view{};
        int rc = rk_npu_mem_view(&rt->arena, d.off, bytes, &view);
        if (rc) return rc;
        rc = rk_npu_mem_sync(rt->ctx, &view, RK_NPU_SYNC_FROM_DEVICE);
        if (rc) return rc;
    }
    for (size_t idx = 0; idx < rt->outputs.size(); ++idx) {
        const MtIoDesc& d = rt->outputs[idx];
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base + d.off);
        if constexpr(std::is_same_v<T,uint16_t>) { unpack_half(d,src,outputs[idx]); }
        else {
        float* dst = outputs[idx];
        if (d.dense) { std::vector<uint16_t> half(size_t(d.T)*d.C); unpack_half(d,src,half.data()); for (size_t i=0;i<half.size();++i) dst[i]=half_to_float(half[i]); continue; }
#if defined(__aarch64__)
        if (fast) { unpack_fast(d,src,dst); continue; }
#endif
        const int row_halfs = 2 * d.P;
        for (int t = 0; t < d.T; ++t) {
            const uint16_t* row = src + size_t(t) * row_halfs;
            for (int c = 0; c < d.C; ++c) {
                float v = half_to_float(row[PosOf(c)]);
                if (d.transpose) dst[size_t(c) * d.T + t] = v;
                else dst[size_t(t) * d.C + c] = v;
            }
        }
        }
    }
    static int dump_once = 0;
    if (const char* p = std::getenv("MT_DUMP_ARENA")) {
        if (!dump_once++) {
            rk_npu_mem_sync(rt->ctx, &rt->arena, RK_NPU_SYNC_FROM_DEVICE);
            if (FILE* f = std::fopen(p, "wb")) {
                std::fwrite(base, 1, rt->arena.size, f);
                std::fclose(f);
            }
        }
    }
    g_prof_runs++;
    return 0;
}

// A timed-out PC chain may have partially updated in-place tensors. Restore the
// initial arena before replaying the entire graph after the driver abort/reset.
static int mt_restore_arena(MtGraphRuntime* rt, const void* constants) {
    auto* base = static_cast<uint8_t*>(rt->arena.vaddr);
    const auto* blob = static_cast<const uint8_t*>(constants);
    std::memset(base, 0, rt->arena.size);
    for (const auto& copy : rt->const_copies)
        std::memcpy(base + copy.arena_off, blob + copy.blob_off, copy.bytes);
    for (size_t i = 0; i < rt->scalar_bits.size(); ++i) {
        auto* dst = reinterpret_cast<uint16_t*>(base + rt->scalar_offsets[i]);
        std::fill_n(dst, 16, static_cast<uint16_t>(rt->scalar_bits[i]));
    }
    return rk_npu_mem_sync(rt->ctx, &rt->arena, RK_NPU_SYNC_TO_DEVICE);
}

template<typename T> static int mt_graph_run_impl(MtGraphRuntime* rt, void* arena, const void* constants,
                            const T* const* inputs, T* const* outputs, bool fast) {
    int rc = mt_graph_run_once(rt, arena, constants, inputs, outputs, fast);
    if (rc != -1000 - ETIMEDOUT) return rc;

    std::fprintf(stderr, "NPU submit timed out; restoring arena and replaying graph once\n");
    rc = mt_restore_arena(rt, constants);
    if (rc) return rc;
    rc = mt_graph_run_once(rt, arena, constants, inputs, outputs, fast);
    if (rc == 0) ++g_prof_recovered;
    return rc;
}

extern "C" int mt_graph_run(MtGraphRuntime* rt,void* arena,const void* constants,
                            const float* const* inputs,float* const* outputs) {
    return mt_graph_run_impl(rt,arena,constants,inputs,outputs,false);
}

extern "C" int mt_graph_run_fast(MtGraphRuntime* rt,void* arena,const void* constants,
                                 const float* const* inputs,float* const* outputs) {
    return mt_graph_run_impl(rt,arena,constants,inputs,outputs,true);
}
extern "C" int mt_graph_run_half(MtGraphRuntime* rt,void* arena,const void* constants,
                                 const uint16_t* const* inputs,uint16_t* const* outputs) {
    return mt_graph_run_impl(rt,arena,constants,inputs,outputs,false);
}
