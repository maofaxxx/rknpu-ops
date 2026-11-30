/*
 * RK3566 / RK3568 (RK356x) FP16 GEMM backend.
 *
 * The RK356x NPU is a different RKNPU revision from the RK3562.  Its block
 * map is CNA 0x0201 / CMAC 0x0401 / ACCU 0x0801 / DPU 0x1001.  The register
 * program below is parameterized from a vendor librknnrt matmul capture on an
 * RK3566 and validated against an FP32 CPU reference on the board.
 *
 * This file implements the subset of the rk_npu_rk3562 plan API that the
 * generic LSTM, 1x1 convolution and GEMM-epilogue operators use.  It is not a
 * complete replacement for the RK3562 backend.
 */
#include "rk_npu_internal.h"
#include "rk_npu_rk3562.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::half_to_float;
using rknpu2_matmul_open::bits::float_to_half;
namespace d = rknpu2_matmul_open::detail;

namespace {

constexpr size_t kMaxTileM = 64;
constexpr size_t kMaxTileN = 256;
constexpr size_t kMaxTileK = 256;

/* Vendor RK3566 FP16 -> FP32 matmul body, M=4 K=64 N=32.  All fields that
 * depend on the tile geometry are patched by emit_body(). */
const uint64_t kBaseBody[113] = {
    0x02010000000e1004ull, 0x04010000000e2004ull, 0x08010000000e3004ull, 0x0201000000711040ull,
    0x10010000000e4004ull, 0x020100000220100cull, 0x0201000000401010ull, 0x0201000000091014ull,
    0x0201000000001018ull, 0x0201000100041020ull, 0x0201003f00401024ull, 0x0201000000011028ull,
    0x020100000004102cull, 0x0201000010001030ull, 0x0201000000801034ull, 0x0201010100201038ull,
    0x0201000000711040ull, 0x0201000100041044ull, 0x02010000000a104cull, 0x0201000100001050ull,
    0x0201000100001054ull, 0x0201000100001058ull, 0x020100010000105cull, 0x0201000000001060ull,
    0x0201000000001064ull, 0x0201000000001068ull, 0x0201ffc0b0001070ull, 0x0201000000001074ull,
    0x020100171c071078ull, 0x020100000010107cull, 0x0201000000011080ull, 0x0201000100041084ull,
    0x0201000000401088ull, 0x0201000000001100ull, 0x0201000000001104ull, 0x0201ffc0c0001110ull,
    0x0201000000001114ull, 0x0201000000001118ull, 0x020100000000111cull, 0x0201000000001120ull,
    0x0201000000001124ull, 0x0201000000001128ull, 0x020100000000112cull, 0x0201000000001130ull,
    0x0201000000001134ull, 0x0201000000001138ull, 0x020100000000113cull, 0x0201000000001140ull,
    0x0201000000001144ull, 0x0201000000001148ull, 0x020100000000114cull, 0x0201000000001210ull,
    0x0201000000001214ull, 0x0201000000001218ull, 0x020100000000121cull, 0x0201000000001220ull,
    0x0201000000001224ull, 0x0201000000001228ull, 0x020100000000122cull, 0x0201000000001230ull,
    0x040100002001200cull, 0x080100002000300cull, 0x0801000300003010ull, 0x08010000001f3014ull,
    0x080100000000302cull, 0x100100000108400cull, 0x1001a80000024010ull, 0x1001000000004014ull,
    0x1001ffc090004020ull, 0x1001000000104024ull, 0x1001000000004030ull, 0x1001000000034034ull,
    0x1001000e000e4038ull, 0x1001001f001f403cull, 0x1001000000534040ull, 0x1001000000004044ull,
    0x1001000000004048ull, 0x100100000000404cull, 0x1001000001264050ull, 0x1001000000004054ull,
    0x1001000000534060ull, 0x1001000000004064ull, 0x1001000000004068ull, 0x100100000000406cull,
    0x1001000003834070ull, 0x1001000000004074ull, 0x1001000000014078ull, 0x100100000000407cull,
    0x1001000000004080ull, 0x1001000000014084ull, 0x1001000000004088ull, 0x1001000000004090ull,
    0x1001000000004094ull, 0x1001000000004098ull, 0x100100000000409cull, 0x10010000000040a0ull,
    0x10010000000040a4ull, 0x10010000000040a8ull, 0x10010000000040acull, 0x10010000002040c0ull,
    0x10010000000040c4ull, 0x1001000000004100ull, 0x1001000000004104ull, 0x1001000000004108ull,
    0x100100000000410cull, 0x1001000000004110ull, 0x1001000000004114ull, 0x1001000000004118ull,
    0x100100000000411cull, 0x1001000000004120ull, 0x1001000000004124ull, 0x1001000000004128ull,
    0x100100000000412cull,
};

void set_reg(std::vector<uint64_t>& body, uint32_t target, uint32_t reg, uint32_t value) {
    for (auto& w : body)
        if ((w & 0xffff) == reg && ((w >> 48) & 0xffff) == target)
            w = E(target, reg, value);
}

size_t align_up_sz(size_t x, size_t a) { return (x + a - 1) / a * a; }

size_t b_block_bytes(size_t n, size_t k) {
    return (n / 8) * (k / 16) * 8 * 16 * sizeof(uint16_t);
}

}  // namespace

struct rk_npu_rk3562_gemm_plan {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_ctx* ctx = nullptr;
    int M = 0, N = 0, K = 0;
    int K_pad = 0;
    size_t tile_m = 0, tile_n = 0, tile_k = 0;
    size_t m_tiles = 0, n_tiles = 0, k_tiles = 0;
    int dynamic_b = 0;
    bool half_output = false;
    bool dpu_relu = false;
    size_t b_blocks = 1;
    rk_npu_mem a{}, b{}, c{}, cnorm{}, cmd{}, task{};
    std::vector<uint64_t> base_body;
};

namespace {

void patch_body(std::vector<uint64_t>& body, size_t m, size_t n, size_t k,
                uint32_t a_dma, uint32_t b_dma, uint32_t c_dma, bool half = false,
                bool relu = false) {
    body.assign(kBaseBody, kBaseBody + 113);
    set_reg(body, 0x0201, 0x1010, uint32_t(16 * std::min<size_t>(m, 18)));
    set_reg(body, 0x0201, 0x1020, 0x10000u | uint32_t(m));
    set_reg(body, 0x0201, 0x1024, (uint32_t(k - 1) << 16) | uint32_t(k));
    set_reg(body, 0x0201, 0x102c, uint32_t(m));
    set_reg(body, 0x0201, 0x1030, uint32_t(k * n * 2));
    set_reg(body, 0x0201, 0x1034, uint32_t(k * 2));
    set_reg(body, 0x0201, 0x1038, 0x01010000u | uint32_t(n));
    set_reg(body, 0x0201, 0x1044, 0x10000u | uint32_t(k / 16));
    set_reg(body, 0x0201, 0x1070, a_dma);
    set_reg(body, 0x0201, 0x107c, m == 1 ? 1u : uint32_t(k / 4));
    set_reg(body, 0x0201, 0x1084, m == 1 ? 0x00100001u : (0x10000u | uint32_t(m)));
    set_reg(body, 0x0201, 0x1088, m == 1 ? 4u : uint32_t(k));
    set_reg(body, 0x0201, 0x1110, b_dma);
    set_reg(body, 0x0801, 0x3010, uint32_t(m - 1) << 16);
    set_reg(body, 0x0801, 0x3014, uint32_t(n - 1));
    set_reg(body, 0x1001, 0x400c, m == 1 ? 0x02002108u : 0x108u);
    set_reg(body, 0x1001, 0x4020, c_dma);
    set_reg(body, 0x1001, 0x4034, uint32_t(m - 1));
    set_reg(body, 0x1001, 0x4038, (uint32_t(n / 2 - 1) << 16) | uint32_t(n / 2 - 1));
    set_reg(body, 0x1001, 0x403c, (uint32_t(n - 1) << 16) | uint32_t(n - 1));
    if (half) {
        const uint32_t groups = uint32_t((m + 3) / 4);
        set_reg(body, 0x0801, 0x3010, uint32_t(m - 1));
        set_reg(body, 0x0801, 0x3014, uint32_t(n - 1));
        set_reg(body, 0x1001, 0x400c, 0x108u);
        set_reg(body, 0x1001, 0x4010, 0x48000002u);
        set_reg(body, 0x1001, 0x4024, 32u * groups);
        set_reg(body, 0x1001, 0x4030, uint32_t(m - 1));
        set_reg(body, 0x1001, 0x4034, 0u);
        set_reg(body, 0x1001, 0x4038, 0u);
        set_reg(body, 0x1001, 0x403c, (uint32_t(n - 1) << 16) | uint32_t(n - 1));
        set_reg(body, 0x1001, 0x4050, 0x126u);
        set_reg(body, 0x1001, 0x40c0, 64u * groups);
    }
    if (relu) set_reg(body, 0x1001, 0x4040, 0x12u);
}

int submit_body(rk_npu_rk3562_gemm_plan* p, std::vector<uint64_t>& body) {
    auto* words = static_cast<uint64_t*>(p->cmd.vaddr);
    auto* tasks = static_cast<rknpu_task*>(p->task.vaddr);
    std::memset(words, 0, p->cmd.size);
    std::memset(tasks, 0, p->task.size);
    std::vector<std::vector<uint64_t>> bodies{body};
    std::vector<int> base{0};
    /* 0xf enables CNA, CMAC, ACCU and DPU on RK356x. */
    d::ChainCfg cfg{0xf, 0, 0xf};
    d::write_chain(words, tasks, p->cmd.dma_addr, bodies, base, cfg);
    int rc = rk_npu_mem_sync(p->ctx, &p->cmd, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rc = rk_npu_mem_sync(p->ctx, &p->task, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    return d::do_submit(p->ctx->fd, p->task.obj_addr, 1, 0, 6000, true);
}

/* Run all M chunks and K tiles in one PC submit.  Each body has its own A and
 * C tile; K tiles are accumulated in FP32 on the host. */
int run_plan_tiles(rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a,
                   size_t lda, float* out, size_t ldc, int b_block,
                   bool device_out, size_t row_off = 0) {
    const size_t m = p->tile_m;
    const size_t n = p->tile_n;
    const size_t k = p->tile_k;
    const size_t chunks = (size_t(M) + m - 1) / m;
    const size_t a_tile_elems = m * k;
    const size_t c_tile_elems = m * (n + 2);
    std::vector<std::vector<uint64_t>> bodies;
    bodies.reserve(chunks * p->k_tiles);
    std::vector<int> base;
    base.reserve(chunks * p->k_tiles);

    auto* a_all = static_cast<uint16_t*>(p->a.vaddr);
    std::memset(a_all, 0, p->a.size);
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            const size_t body_idx = ci * p->k_tiles + kt;
            auto* dst = a_all + body_idx * a_tile_elems;
            const size_t src_k = kt * k;
            for (size_t r = 0; r < rows; ++r)
                for (size_t c = 0; c < k; ++c) {
                    const size_t col = src_k + c;
                    dst[r * k + c] = col < size_t(p->K)
                        ? a[(ci * m + r) * lda + col] : uint16_t(0);
                }
            const uint64_t b_dma = p->b.dma_addr +
                (size_t(b_block) * p->k_tiles + kt) * b_block_bytes(n, k);
            std::vector<uint64_t> body;
            patch_body(body, m, n, k,
                       uint32_t(p->a.dma_addr + body_idx * a_tile_elems * 2),
                       uint32_t(b_dma),
                       uint32_t(p->c.dma_addr + body_idx * c_tile_elems * 4));
            bodies.push_back(std::move(body));
        }
    }
    int rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    for (auto& body : bodies) {
        rc = submit_body(p, body);
        if (rc) return rc;
    }
    rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;

    std::vector<float> accum(size_t(M) * n);
    const auto* c = static_cast<const float*>(p->c.vaddr);
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        std::fill(accum.begin() + ci * m * n, accum.begin() + (ci * m + rows) * n, 0.0f);
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            const size_t body_idx = ci * p->k_tiles + kt;
            const auto* tile = c + body_idx * c_tile_elems;
            for (size_t r = 0; r < rows; ++r)
                for (size_t col = 0; col < n; ++col)
                    accum[(ci * m + r) * n + col] += tile[r * (n + 2) + col];
        }
    }
    if (device_out) {
        auto* norm = static_cast<float*>(p->cnorm.vaddr);
        for (size_t r = 0; r < size_t(M); ++r)
            std::memcpy(norm + (row_off + r) * n, accum.data() + r * n, n * sizeof(float));
        return rk_npu_mem_sync(p->ctx, &p->cnorm, RK_NPU_SYNC_TO_DEVICE);
    }
    const size_t cols = std::min(n, size_t(p->N));
    for (size_t r = 0; r < size_t(M); ++r)
        std::memcpy(out + r * ldc, accum.data() + r * n, cols * sizeof(float));
    return RK_NPU_OK;
}

}  // namespace

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_ex(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_gemm_config* cfg) {
    if (!domain || !domain->ctx || !cfg || cfg->M <= 0 || cfg->N <= 0 || cfg->K <= 0)
        return nullptr;
    if (cfg->op != 0 || cfg->gelu || cfg->split_k) return nullptr;
    auto* p = new (std::nothrow) rk_npu_rk3562_gemm_plan();
    if (!p) return nullptr;
    p->domain = domain;
    p->ctx = domain->ctx;
    p->M = cfg->M; p->N = cfg->N; p->K = cfg->K;
    p->K_pad = int(align_up_sz(size_t(cfg->K), 16));
    p->dynamic_b = cfg->dynamic_b ? 1 : 0;
    p->b_blocks = p->dynamic_b ? 2 : 1;
    p->tile_m = std::min<size_t>(kMaxTileM, align_up_sz(std::max(16, cfg->tile_m ? cfg->tile_m : cfg->M), 16));
    p->tile_n = std::min<size_t>(kMaxTileN, align_up_sz(std::max(8, cfg->tile_n ? cfg->tile_n : cfg->N), 8));
    p->tile_k = std::min<size_t>(kMaxTileK, align_up_sz(size_t(p->K_pad), 16));
    p->m_tiles = (size_t(p->M) + p->tile_m - 1) / p->tile_m;
    p->n_tiles = (size_t(p->N) + p->tile_n - 1) / p->tile_n;
    p->k_tiles = (size_t(p->K_pad) + p->tile_k - 1) / p->tile_k;
    if (p->tile_n < size_t(p->N)) { delete p; return nullptr; }

    const size_t max_bodies = p->m_tiles * p->k_tiles;
    const size_t a_bytes = max_bodies * p->tile_m * p->tile_k * 2;
    const size_t b_bytes = p->b_blocks * p->k_tiles * b_block_bytes(p->tile_n, p->tile_k);
    const size_t c_bytes = max_bodies * p->tile_m * (p->tile_n + 2) * sizeof(float);
    const size_t norm_bytes = size_t(p->M) * p->tile_n * sizeof(float);
    const size_t cmd_bytes = std::max<size_t>(4096, max_bodies * (113 + 4) * 8 + 1024);
    const size_t task_bytes = std::max<size_t>(4096, max_bodies * sizeof(rknpu_task) + 1024);
    int rc = rk_npu_mem_alloc(domain, a_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->a);
    if (!rc) rc = rk_npu_mem_alloc(domain, b_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->b);
    if (!rc) rc = rk_npu_mem_alloc(domain, c_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->c);
    if (!rc) rc = rk_npu_mem_alloc(domain, norm_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->cnorm);
    if (!rc) rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, task_bytes, RK_NPU_MEM_TASK_PAGED, &p->task);
    if (rc) {
        if (p->a.handle) rk_npu_mem_free(p->ctx, &p->a);
        if (p->b.handle) rk_npu_mem_free(p->ctx, &p->b);
        if (p->c.handle) rk_npu_mem_free(p->ctx, &p->c);
        if (p->cnorm.handle) rk_npu_mem_free(p->ctx, &p->cnorm);
        if (p->cmd.handle) rk_npu_mem_free(p->ctx, &p->cmd);
        if (p->task.handle) rk_npu_mem_free(p->ctx, &p->task);
        delete p;
        return nullptr;
    }
    return p;
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M; cfg.N = N; cfg.K = K;
    cfg.core_mask = 1;
    cfg.dynamic_b = 1;
    return rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
}

extern "C" int rk_npu_rk3562_gemm_plan_info(const rk_npu_rk3562_gemm_plan* p,
                                            rk_npu_rk3562_gemm_info* info) {
    if (!p || !info) return RK_NPU_ERR_PARAM;
    *info = {};
    info->M = p->M; info->N = p->N; info->K = p->K;
    info->tile_m = int(p->tile_m); info->tile_n = int(p->tile_n);
    info->tile_k = p->tile_k; info->k_tiles = p->k_tiles;
    info->m_tiles = p->m_tiles; info->n_tiles = p->n_tiles;
    info->dynamic_b = p->dynamic_b;
    return RK_NPU_OK;
}

static int pack_b_impl(rk_npu_rk3562_gemm_plan* p, const uint16_t* b, size_t stride) {
    if (!p || !b) return RK_NPU_ERR_PARAM;
    auto* dst = static_cast<uint16_t*>(p->b.vaddr);
    std::memset(dst, 0, p->b.size);
    const size_t n = p->tile_n, k = p->tile_k;
    for (size_t blk = 0; blk < size_t(p->b_blocks); ++blk) {
        const uint16_t* src = b + blk * stride;
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            auto* tile = dst + (blk * p->k_tiles + kt) * (n * k);
            for (size_t kk = 0; kk < k; ++kk) {
                const size_t gk = kt * k + kk;
                if (gk >= size_t(p->K_pad)) break;
                if (gk >= size_t(p->K)) continue;
                for (size_t nn = 0; nn < n; ++nn) {
                    if (nn >= size_t(p->N)) continue;
                    const size_t idx = (nn / 8) * (k / 16) * 8 * 16 +
                                       (kk / 16) * 8 * 16 + (nn % 8) * 16 + kk % 16;
                    tile[idx] = src[gk * p->N + nn];
                }
            }
        }
    }
    return rk_npu_mem_sync(p->ctx, &p->b, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_rk3562_gemm_plan_pack_b(rk_npu_rk3562_gemm_plan* p,
                                              const uint16_t* b) {
    if (!p) return RK_NPU_ERR_PARAM;
    return pack_b_impl(p, b, size_t(p->K_pad) * p->N);
}

extern "C" int rk_npu_rk3562_gemm_plan_run(rk_npu_rk3562_gemm_plan* p, int M,
                                           const uint16_t* a, float* c) {
    if (!p || !a || !c || M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    return run_plan_tiles(p, M, a, p->K, c, p->N, 0, false);
}

extern "C" int rk_npu_rk3562_gemm_plan_run_device(rk_npu_rk3562_gemm_plan* p, int M,
                                                   const uint16_t* a) {
    if (!p || !a || M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    return run_plan_tiles(p, M, a, p->K, nullptr, 0, 0, true);
}

extern "C" void rk_npu_rk3562_gemm_plan_set_relu(rk_npu_rk3562_gemm_plan* p, int on) {
    if (p) p->dpu_relu = on != 0;
}

extern "C" int rk_npu_rk3562_gemm_plan_run_f16(rk_npu_rk3562_gemm_plan* p, int M,
                                                const uint16_t* a, uint16_t* c) {
    if (!p || !a || !c || M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    const size_t m = p->tile_m, n = p->tile_n, k = p->tile_k;
    std::vector<float> accum(size_t(M) * n);
    std::vector<uint64_t> body;
    for (size_t m0 = 0; m0 < size_t(M); m0 += m) {
        const size_t rows = std::min(m, size_t(M) - m0);
        std::fill(accum.begin(), accum.end(), 0.0f);
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            auto* dst = static_cast<uint16_t*>(p->a.vaddr);
            std::memset(dst, 0, p->a.size);
            for (size_t r = 0; r < rows; ++r)
                for (size_t col = 0; col < k; ++col) {
                    const size_t src = kt * k + col;
                    dst[r * k + col] = src < size_t(p->K)
                        ? a[(m0 + r) * p->K + src] : uint16_t(0);
                }
            int rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
            if (rc) return rc;
            const uint64_t b_dma = p->b.dma_addr + kt * b_block_bytes(n, k);
            patch_body(body, m, n, k, uint32_t(p->a.dma_addr),
                       uint32_t(b_dma), uint32_t(p->c.dma_addr), true, p->dpu_relu);
            rc = submit_body(p, body);
            if (rc) return rc;
            rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
            if (rc) return rc;
            const auto* ch = static_cast<const uint16_t*>(p->c.vaddr);
            for (size_t r = 0; r < rows; ++r)
                for (size_t col = 0; col < n; ++col)
                    accum[r * n + col] += half_to_float(
                        ch[(col / 4) * m * 4 + r * 4 + col % 4]);
        }
        const size_t cols = std::min(n, size_t(p->N));
        for (size_t r = 0; r < rows; ++r)
            for (size_t col = 0; col < cols; ++col)
                c[(m0 + r) * p->N + col] =
                    rknpu2_matmul_open::bits::float_to_half(accum[r * n + col]);
    }
    return RK_NPU_OK;
}

extern "C" const rk_npu_mem* rk_npu_rk3562_gemm_plan_output_mem(
    const rk_npu_rk3562_gemm_plan* p) {
    return p ? &p->cnorm : nullptr;
}

extern "C" int rk_npu_rk3562_gemm_plan_output_rows(const rk_npu_rk3562_gemm_plan* p) {
    return p ? int(p->tile_m) : 0;
}

extern "C" int rk_npu_rk3562_gemm_run_host_ex(
    rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a, const uint16_t* b,
    float* c, const rk_npu_rk3562_gemm_layout* layout,
    const rk_npu_rk3562_gemm_fusion* fusion) {
    (void)fusion;
    if (!p || !a || !c || !layout || layout->batches <= 0) return RK_NPU_ERR_PARAM;
    int rc = pack_b_impl(p, b, layout->b_batch_stride
                         ? size_t(layout->b_batch_stride) : size_t(p->K_pad) * p->N);
    if (rc) return rc;
    for (int batch = 0; batch < layout->batches; ++batch) {
        const uint16_t* ab = a + size_t(batch) * layout->a_batch_stride;
        float* cb = c + size_t(batch) * layout->c_batch_stride;
        rc = run_plan_tiles(p, M, ab, p->K, cb,
                            size_t(layout->ldc ? layout->ldc : p->N), batch, false);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_gemm_run_host(rk_npu_rk3562_gemm_plan* p, int M,
                                           const uint16_t* a, const uint16_t* b,
                                           float* c) {
    rk_npu_rk3562_gemm_layout layout{};
    layout.batches = 1;
    return rk_npu_rk3562_gemm_run_host_ex(p, M, a, b, c, &layout, nullptr);
}

struct rk_npu_rk3562_f16_chain_ws {
    std::vector<rk_npu_rk3562_gemm_plan*> plans;
};

extern "C" rk_npu_rk3562_f16_chain_ws* rk_npu_rk3562_f16_chain_ws_create(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_f16_chain_item* items,
    int count) {
    if (!domain || !items || count <= 0) return nullptr;
    auto* ws = new (std::nothrow) rk_npu_rk3562_f16_chain_ws();
    if (!ws) return nullptr;
    for (int i = 0; i < count; ++i) {
        rk_npu_rk3562_gemm_config cfg{};
        cfg.M = items[i].M; cfg.N = items[i].N; cfg.K = items[i].K;
        cfg.core_mask = 1; cfg.dynamic_b = 0;
        auto* plan = rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
        if (!plan || rk_npu_rk3562_gemm_plan_pack_b(plan, items[i].B)) {
            if (plan) rk_npu_rk3562_gemm_plan_free(plan);
            for (auto* p : ws->plans) rk_npu_rk3562_gemm_plan_free(p);
            delete ws;
            return nullptr;
        }
        ws->plans.push_back(plan);
    }
    return ws;
}

extern "C" int rk_npu_rk3562_f16_chain_ws_run_resident_b(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count) {
    if (!ws || !items || count != int(ws->plans.size())) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        int rc = rk_npu_rk3562_gemm_plan_run(ws->plans[i], items[i].M,
                                             items[i].A, items[i].C);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_f16_chain_ws_run(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count) {
    if (!ws || !items || count != int(ws->plans.size())) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        int rc = rk_npu_rk3562_gemm_plan_pack_b(ws->plans[i], items[i].B);
        if (!rc) rc = rk_npu_rk3562_gemm_plan_run(ws->plans[i], items[i].M,
                                                  items[i].A, items[i].C);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3562_f16_chain_ws_free(rk_npu_rk3562_f16_chain_ws* ws) {
    if (!ws) return;
    for (auto* p : ws->plans) rk_npu_rk3562_gemm_plan_free(p);
    delete ws;
}

extern "C" void rk_npu_rk3562_gemm_plan_free(rk_npu_rk3562_gemm_plan* p) {
    if (!p) return;
    if (p->a.handle) rk_npu_mem_free(p->ctx, &p->a);
    if (p->b.handle) rk_npu_mem_free(p->ctx, &p->b);
    if (p->c.handle) rk_npu_mem_free(p->ctx, &p->c);
    if (p->cnorm.handle) rk_npu_mem_free(p->ctx, &p->cnorm);
    if (p->cmd.handle) rk_npu_mem_free(p->ctx, &p->cmd);
    if (p->task.handle) rk_npu_mem_free(p->ctx, &p->task);
    delete p;
}
