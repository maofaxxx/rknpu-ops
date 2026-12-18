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
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/ioctl.h>
#include <memory>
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

int submit_tile_group(rk_npu_rk3562_gemm_plan* p,
                      std::vector<std::vector<uint64_t>>& group) {
    if (group.size() == 1) return submit_body(p, group.front());
    std::vector<int> base;
    size_t cursor = 0;
    for (const auto& body : group) {
        base.push_back(int(cursor));
        cursor += align_up_sz(body.size() + 4, 2);
    }
    if (cursor > p->cmd.size / sizeof(uint64_t) ||
        group.size() > p->task.size / sizeof(rknpu_task))
        return RK_NPU_ERR_PARAM;
    auto* words = static_cast<uint64_t*>(p->cmd.vaddr);
    auto* tasks = static_cast<rknpu_task*>(p->task.vaddr);
    std::memset(words, 0, cursor * sizeof(*words));
    std::memset(tasks, 0, group.size() * sizeof(*tasks));
    d::write_chain(words, tasks, p->cmd.dma_addr, group, base, d::ChainCfg{0xf, 0, 0xf});
    for (size_t i = 0; i + 1 < group.size(); ++i) {
        // RK356x links encode a qword count, including the PC tail, minus one.
        words[size_t(base[i]) + group[i].size() + 1] =
            E(0x0101, 0x0014, uint32_t(group[i + 1].size() + 3));
    }
    int rc = rk_npu_mem_sync(p->ctx, &p->cmd, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(p->ctx, &p->task, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = d::do_submit(p->ctx->fd, p->task.obj_addr, int(group.size()), 0, 6000, false);
    return rc;
}

/* Run M chunks and K tiles in bounded PC chains.  Each body has its own A and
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

    auto* a_all = static_cast<uint16_t*>(p->a.vaddr);
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            const size_t body_idx = ci * p->k_tiles + kt;
            auto* dst = a_all + body_idx * a_tile_elems;
            const size_t src_k = kt * k;
            const size_t valid_k = std::min(k, size_t(p->K) - src_k);
            if (rows == m && valid_k == k && lda == k) {
                std::memcpy(dst, a + ci * m * lda, a_tile_elems * sizeof(uint16_t));
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    const auto* src = a + (ci * m + r) * lda + src_k;
                    std::memcpy(dst + r * k, src, valid_k * sizeof(uint16_t));
                    std::fill_n(dst + r * k + valid_k, k - valid_k, uint16_t(0));
                }
                std::fill_n(dst + rows * k, (m - rows) * k, uint16_t(0));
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
    constexpr size_t max_group = 16;
    std::vector<std::vector<uint64_t>> group;
    group.reserve(max_group);
    for (size_t first = 0; first < bodies.size();) {
        group.clear();
        const size_t stop = std::min(first + max_group, bodies.size());
        for (; first < stop; ++first) group.push_back(std::move(bodies[first]));
        rc = submit_tile_group(p, group);
        if (rc) return rc;
    }
    rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;

    const auto* c = static_cast<const float*>(p->c.vaddr);
    float* dst = device_out ? static_cast<float*>(p->cnorm.vaddr) + row_off * n : out;
    const size_t stride = device_out ? n : ldc;
    const size_t cols = device_out ? n : std::min(n, size_t(p->N));
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        const auto* first = c + ci * p->k_tiles * c_tile_elems;
        for (size_t r = 0; r < rows; ++r) {
            auto* row = dst + (ci * m + r) * stride;
            const auto* tile = first + r * (n + 2);
            if (p->k_tiles == 1) {
                std::copy_n(tile, cols, row);
                continue;
            }
            std::fill_n(row, cols, 0.0f);
            for (size_t kt = 0; kt < p->k_tiles; ++kt) {
                const auto* part = tile + kt * c_tile_elems;
                for (size_t col = 0; col < cols; ++col)
                    row[col] += part[col];
            }
        }
    }
    if (device_out)
        return rk_npu_mem_sync(p->ctx, &p->cnorm, RK_NPU_SYNC_TO_DEVICE);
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

static int pack_b_impl(rk_npu_rk3562_gemm_plan* p, const uint16_t* b, size_t stride,
                       bool transposed = false) {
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
                    tile[idx] = transposed ? src[nn * p->K + gk] : src[gk * p->N + nn];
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

int rk356x_gemm_plan_run_strided(rk_npu_rk3562_gemm_plan* p, int M,
                                const uint16_t* a, float* c, size_t ldc) {
    if (!p || !a || !c || M <= 0 || M > p->M || ldc < size_t(p->N))
        return RK_NPU_ERR_PARAM;
    return run_plan_tiles(p, M, a, p->K, c, ldc, 0, false);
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

/* 3566 DPU LUT exp: 515-reg table task first, then the 113-reg GEMM body
 * with the LUT config but no table (the 3566 task limit is 584 regs). */
/* 69-reg DPU table-load body from the 3566 vendor capture (op=30).  The
 * table rides in the same task; the LUT itself stays bypassed (0x4108=0). */
static std::vector<uint64_t> make_lut_exp_table(uint32_t in_dma, uint32_t out_dma) {
    static const uint32_t cfg[69][3] = {
        {0x1001,0x4004,0xe}, {0x2001,0x5004,0xe},
        {0x1001,0x400c,0x109}, {0x1001,0x4010,0}, {0x1001,0x4014,0},
        {0x1001,0x4020,0}, {0x1001,0x4024,8}, {0x1001,0x4030,0},
        {0x1001,0x4034,0}, {0x1001,0x4038,0}, {0x1001,0x403c,0x70007},
        {0x1001,0x4040,0x53}, {0x1001,0x4044,0}, {0x1001,0x4048,0},
        {0x1001,0x404c,0}, {0x1001,0x4050,2}, {0x1001,0x4054,0},
        {0x1001,0x4060,0x53}, {0x1001,0x4064,0}, {0x1001,0x4068,0},
        {0x1001,0x406c,0}, {0x1001,0x4070,0x383}, {0x1001,0x4074,0},
        {0x1001,0x4078,1}, {0x1001,0x407c,0}, {0x1001,0x4080,0},
        {0x1001,0x4084,1}, {0x1001,0x4088,0}, {0x1001,0x4090,0},
        {0x1001,0x4094,0}, {0x1001,0x4098,0}, {0x1001,0x409c,0},
        {0x1001,0x40a0,0}, {0x1001,0x40a4,0}, {0x1001,0x40a8,0},
        {0x1001,0x40ac,0}, {0x1001,0x40c0,8}, {0x1001,0x40c4,0},
        {0x1001,0x4100,0}, {0x1001,0x4104,0}, {0x1001,0x4108,0},
        {0x1001,0x410c,0}, {0x1001,0x4110,0}, {0x1001,0x4114,0},
        {0x1001,0x4118,0}, {0x1001,0x411c,0}, {0x1001,0x4120,0},
        {0x1001,0x4124,0}, {0x1001,0x4128,0}, {0x1001,0x412c,0},
        {0x2001,0x500c,0}, {0x2001,0x5010,0}, {0x2001,0x5014,7},
        {0x2001,0x5018,0}, {0x2001,0x501c,1}, {0x2001,0x5020,0},
        {0x2001,0x5024,0}, {0x2001,0x5028,1}, {0x2001,0x502c,0},
        {0x2001,0x5030,0}, {0x2001,0x5034,1}, {0x2001,0x5038,0},
        {0x2001,0x503c,0}, {0x2001,0x5040,0}, {0x2001,0x5044,0x4001},
        {0x2001,0x5048,0}, {0x2001,0x504c,0}, {0x2001,0x5064,0},
        {0x2001,0x5068,0x01010101},
    };
    std::vector<uint64_t> body;
    body.reserve(69 + 514);
    for (const auto& c : cfg) {
        uint32_t val = c[2];
        if (c[1] == 0x4020) val = out_dma;
        if (c[1] == 0x5018) val = in_dma;
        body.push_back(E(c[0], c[1], val));
    }
    body.push_back(E(0x1001, 0x4100, 0x00020000u));
    for (int i = 0; i <= 512; ++i) {
        const double x = -16.0 + double(i) * (16.0 / 512.0);
        int code = int(std::nearbyint(std::exp(x) * 32768.0));
        if (code < 1) code = 1;
        if (code > 32767) code = 32767;
        body.push_back(E(0x1001, 0x4104, uint32_t(code)));
    }
    return body;
}

static void set_lut_exp_config(std::vector<uint64_t>& body) {
    set_reg(body, 0x1001, 0x400c, 0x108u);
    set_reg(body, 0x1001, 0x4010, 0xa8000002u);
    set_reg(body, 0x1001, 0x4040, 0x158u);
    set_reg(body, 0x1001, 0x4050, 0x126u);
    set_reg(body, 0x1001, 0x4060, 0x48u);
    set_reg(body, 0x1001, 0x4064, 0x80000000u);
    set_reg(body, 0x1001, 0x4068,
            uint32_t(rknpu2_matmul_open::bits::float_to_half(2040.0f)) << 16);
    set_reg(body, 0x1001, 0x4080, 0u);
    set_reg(body, 0x1001, 0x4084, 1u);
    set_reg(body, 0x1001, 0x4088, 0u);
    set_reg(body, 0x1001, 0x4108, 0x68u);
    set_reg(body, 0x1001, 0x410c, 0x50500u);
    set_reg(body, 0x1001, 0x4110, 0xffffc000u);
    set_reg(body, 0x1001, 0x4114, 0u);
    set_reg(body, 0x1001, 0x4118, 0u);
    set_reg(body, 0x1001, 0x411c, 0x4000u);
}

static int submit_one_body(rk_npu_rk3562_gemm_plan* p,
                           const std::vector<uint64_t>& body, uint32_t op_enable,
                           uint32_t op_idx) {
    rk_npu_mem cmd{}, task{};
    int rc = rk_npu_mem_alloc(p->domain, (body.size() + 8) * sizeof(uint64_t),
                              RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(p->domain, sizeof(rknpu_task),
                                   RK_NPU_MEM_TASK_PAGED, &task);
    if (!rc) {
        std::vector<std::vector<uint64_t>> bodies{body};
        const std::vector<int> base{0};
        d::ChainCfg cfg{op_enable, op_idx, op_enable};
        d::write_chain(static_cast<uint64_t*>(cmd.vaddr),
                       static_cast<rknpu_task*>(task.vaddr), cmd.dma_addr,
                       bodies, base, cfg);
        rc = rk_npu_mem_sync(p->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = rk_npu_mem_sync(p->ctx, &task, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = d::do_submit(p->ctx->fd, task.obj_addr, 1,
                                   p->domain->id, 500, true);
    }
    if (cmd.handle) rk_npu_mem_free(p->ctx, &cmd);
    if (task.handle) rk_npu_mem_free(p->ctx, &task);
    return rc;
}

static int run_f16_two_tiles(rk_npu_rk3562_gemm_plan* p, const uint16_t* a,
                             uint16_t* c, uint64_t device_a) {
    const size_t m = p->tile_m, n = p->tile_n, k = p->tile_k;
    const size_t a_bytes = m * k * sizeof(uint16_t);
    const size_t c_bytes = m * (n + 2) * sizeof(float);
    std::vector<std::vector<uint64_t>> bodies(2);
    const std::vector<int> base{0, 128};
    for (size_t i = 0; i < 2; ++i)
        patch_body(bodies[i], m, n, k,
                   uint32_t((device_a ? device_a : p->a.dma_addr) + i * a_bytes),
                   uint32_t(p->b.dma_addr), uint32_t(p->c.dma_addr + i * c_bytes),
                   true, p->dpu_relu);
    if (!device_a) {
        std::memcpy(p->a.vaddr, a, 2 * a_bytes);
        const int rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
        if (rc) return rc;
    }
    auto* words = static_cast<uint64_t*>(p->cmd.vaddr);
    auto* tasks = static_cast<rknpu_task*>(p->task.vaddr);
    std::memset(words, 0, p->cmd.size);
    std::memset(tasks, 0, 2 * sizeof(*tasks));
    d::write_chain(words, tasks, p->cmd.dma_addr, bodies, base, d::ChainCfg{0xf, 0, 0xf});
    words[bodies[0].size() + 1] = E(0x0101, 0x0014, uint32_t(bodies[1].size() + 3));
    int rc = rk_npu_mem_sync(p->ctx, &p->cmd, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = rk_npu_mem_sync(p->ctx, &p->task, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) rc = d::do_submit(p->ctx->fd, p->task.obj_addr, 2, 0, 1500, false);
    if (!rc) rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* raw = static_cast<const uint8_t*>(p->c.vaddr);
    for (size_t i = 0; i < 2; ++i) {
        const auto* tile = reinterpret_cast<const uint16_t*>(raw + i * c_bytes);
        for (size_t r = 0; r < m; ++r)
            for (size_t col = 0; col < size_t(p->N); ++col)
                c[(i * m + r) * p->N + col] = tile[(col / 4) * m * 4 + r * 4 + col % 4];
    }
    return RK_NPU_OK;
}

static int run_f16_chained(rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a,
                            uint16_t* c) {
    const size_t m = p->tile_m, n = p->tile_n, k = p->tile_k;
    const size_t chunks = (size_t(M) + m - 1) / m;
    if (chunks <= 1) return RK_NPU_ERR_PARAM;
    const size_t a_tile_elems = m * k;
    const size_t c_bytes = m * (n + 2) * sizeof(float);
    std::vector<std::vector<uint64_t>> bodies;
    bodies.reserve(chunks);
    auto* a_all = static_cast<uint16_t*>(p->a.vaddr);
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        auto* dst = a_all + ci * a_tile_elems;
        if (rows == m && k == size_t(p->K)) {
            std::memcpy(dst, a + ci * m * k, a_tile_elems * sizeof(uint16_t));
        } else {
            for (size_t r = 0; r < rows; ++r) {
                const size_t valid = std::min(k, size_t(p->K));
                std::copy_n(a + (ci * m + r) * p->K, valid, dst + r * k);
                std::fill_n(dst + r * k + valid, k - valid, uint16_t(0));
            }
            std::fill_n(dst + rows * k, (m - rows) * k, uint16_t(0));
        }
        std::vector<uint64_t> body;
        patch_body(body, m, n, k,
                   uint32_t(p->a.dma_addr + ci * a_tile_elems * 2),
                   uint32_t(p->b.dma_addr),
                   uint32_t(p->c.dma_addr + ci * c_bytes),
                   true, p->dpu_relu);
        bodies.push_back(std::move(body));
    }
    int rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rc = submit_tile_group(p, bodies);
    if (rc) return rc;
    rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* raw = static_cast<const uint8_t*>(p->c.vaddr);
    for (size_t ci = 0; ci < chunks; ++ci) {
        const size_t rows = std::min(m, size_t(M) - ci * m);
        const auto* tile = reinterpret_cast<const uint16_t*>(raw + ci * c_bytes);
        for (size_t r = 0; r < rows; ++r)
            for (size_t col = 0; col < size_t(p->N); ++col)
                c[(ci * m + r) * p->N + col] = tile[(col / 4) * m * 4 + r * 4 + col % 4];
    }
    return RK_NPU_OK;
}

static int run_f16_impl(rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a,
                        uint16_t* c, bool lut_exp, uint64_t device_a = 0) {
    if (!p || (!a && !device_a) || !c || M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    if (!lut_exp && p->k_tiles == 1 && size_t(p->K) == p->tile_k &&
        size_t(M) == 2 * p->tile_m)
        return run_f16_two_tiles(p, a, c, device_a);
    /* Same multi-body PC chain as the 3562 FP32 path: all M tiles share one
     * A sync, one submit and one C sync instead of one round trip per tile. */
    if (!lut_exp && !device_a && p->k_tiles == 1 && size_t(p->K) <= p->tile_k &&
        size_t(M) > p->tile_m) {
        const int rc = run_f16_chained(p, M, a, c);
        if (rc != RK_NPU_ERR_PARAM) return rc;
    }
    if (lut_exp) {
        rk_npu_mem tin{}, tout{};
        int trc = rk_npu_mem_alloc(p->domain, 64, RK_NPU_MEM_DATA_DEFAULT, &tin);
        if (!trc) trc = rk_npu_mem_alloc(p->domain, 64, RK_NPU_MEM_DATA_DEFAULT, &tout);
        if (!trc) {
            std::memset(tin.vaddr, 0, 64);
            trc = rk_npu_mem_sync(p->ctx, &tin, RK_NPU_SYNC_TO_DEVICE);
        }
        if (!trc)
            trc = submit_one_body(p, make_lut_exp_table(tin.dma_addr, tout.dma_addr),
                                  0x18u, 30u);
        std::fprintf(stderr, "lut table rc=%d\n", trc);
        if (tin.handle) rk_npu_mem_free(p->ctx, &tin);
        if (tout.handle) rk_npu_mem_free(p->ctx, &tout);
        if (trc) return trc;
    }
    const size_t m = p->tile_m, n = p->tile_n, k = p->tile_k;
    std::vector<float> accum(p->k_tiles > 1 ? m * n : 0);
    std::vector<uint64_t> body;
    for (size_t m0 = 0; m0 < size_t(M); m0 += m) {
        const size_t rows = std::min(m, size_t(M) - m0);
        std::fill(accum.begin(), accum.end(), 0.0f);
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            uint64_t a_dma = device_a + m0 * p->K * sizeof(uint16_t);
            int rc = RK_NPU_OK;
            if (!device_a) {
                auto* dst = static_cast<uint16_t*>(p->a.vaddr);
                const size_t start_k = kt * k;
                const size_t valid_k = std::min(k, size_t(p->K) - start_k);
                if (rows == m && k == size_t(p->K)) {
                    std::memcpy(dst, a + m0 * k, m * k * sizeof(uint16_t));
                } else {
                    for (size_t r = 0; r < rows; ++r) {
                        const auto* src = a + (m0 + r) * p->K + start_k;
                        std::copy_n(src, valid_k, dst + r * k);
                        std::fill_n(dst + r * k + valid_k, k - valid_k, uint16_t(0));
                    }
                    std::fill_n(dst + rows * k, (m - rows) * k, uint16_t(0));
                }
                rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
                a_dma = p->a.dma_addr;
            }
            if (rc) return rc;
            const uint64_t b_dma = p->b.dma_addr + kt * b_block_bytes(n, k);
            patch_body(body, m, n, k, uint32_t(a_dma),
                       uint32_t(b_dma), uint32_t(p->c.dma_addr), true, p->dpu_relu);
            if (lut_exp) set_lut_exp_config(body);
            rc = submit_body(p, body);
            if (lut_exp) std::fprintf(stderr, "lut gemm rc=%d\n", rc);
            if (rc) return rc;
            rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
            if (rc) return rc;
            const auto* ch = static_cast<const uint16_t*>(p->c.vaddr);
            if (p->k_tiles == 1) {
                for (size_t r = 0; r < rows; ++r)
                    for (size_t col = 0; col < size_t(p->N); ++col)
                        c[(m0 + r) * p->N + col] = ch[(col / 4) * m * 4 + r * 4 + col % 4];
                continue;
            }
            for (size_t r = 0; r < rows; ++r)
                for (size_t col = 0; col < n; ++col)
                    accum[r * n + col] += half_to_float(
                        ch[(col / 4) * m * 4 + r * 4 + col % 4]);
        }
        if (p->k_tiles == 1) continue;
        const size_t cols = std::min(n, size_t(p->N));
        for (size_t r = 0; r < rows; ++r)
            for (size_t col = 0; col < cols; ++col)
                c[(m0 + r) * p->N + col] =
                    rknpu2_matmul_open::bits::float_to_half(accum[r * n + col]);
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_gemm_plan_run_f16(rk_npu_rk3562_gemm_plan* p, int M,
                                                const uint16_t* a, uint16_t* c) {
    return run_f16_impl(p, M, a, c, false);
}

extern "C" int rk_npu_rk3562_gemm_plan_run_f16_lut_exp(
    rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a, uint16_t* c) {
    return run_f16_impl(p, M, a, c, true);
}

/* Run a captured 3566 conv+LUT body with this plan's A/B/C buffers.  The
 * body must already have the target M/N/K geometry; only the DMA pointers and
 * the exp LUT constants are patched. */
extern "C" int rk_npu_rk3562_submit_raw(
    rk_npu_iommu_domain* domain, const uint64_t* words, int len,
    uint32_t op_enable, uint32_t op_idx, uint32_t int_mask) {
    if (!domain || !domain->ctx || !words || len <= 4) return RK_NPU_ERR_PARAM;
    rk_npu_mem cmd{}, task{};
    int rc = rk_npu_mem_alloc(domain, size_t(len) * sizeof(uint64_t),
                              RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, sizeof(rknpu_task),
                                   RK_NPU_MEM_KERNEL_MAPPING, &task);
    if (!rc) {
        auto* w = static_cast<uint64_t*>(cmd.vaddr);
        std::memcpy(w, words, size_t(len) * sizeof(uint64_t));
        for (int i = 0; i < len; ++i)
            if ((w[i] & 0xffff) == 0x0010 && ((w[i] >> 48) & 0xffff) == 0x0101)
                w[i] = E(0x0101, 0x0010, uint32_t(cmd.dma_addr));
        rc = rk_npu_mem_sync(domain->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) {
            auto* t = static_cast<rknpu_task*>(task.vaddr);
            std::memset(t, 0, sizeof(*t));
            const char* rs = std::getenv("RAW_REGS");
            const int sub = rs ? std::atoi(rs) : 4;
            t->regcmd_addr = cmd.dma_addr;
            t->regcfg_amount = uint32_t(len - sub);
            t->op_idx = op_idx;
            t->enable_mask = op_enable;
            t->int_mask = int_mask;
            t->int_clear = 0x1ffff;
        }
        if (!rc) {
            rknpu_submit job{};
            const char* fl = std::getenv("RAW_FLAGS");
            job.flags = fl ? uint32_t(std::strtoul(fl, nullptr, 0))
                           : uint32_t(RKNPU_JOB_PC | RKNPU_JOB_PINGPONG);
            const char* cm = std::getenv("RAW_CORE");
            job.core_mask = cm ? uint32_t(std::strtoul(cm, nullptr, 0)) : 0u;
            job.timeout = 500;
            job.task_number = 1;
            job.task_obj_addr = task.obj_addr;
            job.subcore_task[0] = {0, 1};
            job.fence_fd = -1;
            if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) rc = RK_NPU_ERR_SUBMIT;
        }
    }
    if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
    if (task.handle) rk_npu_mem_free(domain->ctx, &task);
    return rc;
}

int rk356x_submit_lut3_with_buffers(
    rk_npu_iommu_domain* domain, const rk_npu_mem& cmd, const rk_npu_mem& task,
    const uint64_t* p0, int n0, const uint64_t* p1, int n1,
    const uint64_t* p2, int n2) {
    if (n0 < 4 || n1 < 4 || n2 < 4 || n0 > 592 || n1 > 592 || n2 > 720)
        return RK_NPU_ERR_PARAM;
    const uint32_t off[3] = {0x2480, 0x3700, 0x4980};
    const uint64_t* src[3] = {p0, p1, p2};
    const int len[3] = {n0, n1, n2};
    auto* w = static_cast<uint64_t*>(cmd.vaddr);
    std::memset(w, 0, 0x6000);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(reinterpret_cast<uint8_t*>(w) + off[i], src[i],
                    size_t(len[i]) * sizeof(uint64_t));
        auto* prog = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(w) + off[i]);
        for (int j = 0; j < len[i]; ++j)
            if ((prog[j] & 0xffff) == 0x0010 && ((prog[j] >> 48) & 0xffff) == 0x0101)
                prog[j] = E(0x0101, 0x0010,
                            i + 1 < 3 ? uint32_t(cmd.dma_addr + off[i + 1]) : 0u);
    }
    int rc = rk_npu_mem_sync(domain->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
    auto* t = static_cast<rknpu_task*>(task.vaddr);
    std::memset(t, 0, 3 * sizeof(rknpu_task));
    for (int i = 0; i < 3; ++i) {
        t[i].regcmd_addr = cmd.dma_addr + off[i];
        t[i].regcfg_amount = uint32_t(len[i] - 4);
        t[i].op_idx = 1;
        t[i].enable_mask = i == 2 ? 0x38u : 0x18u;
        t[i].int_mask = i == 2 ? 0xc00u : 0x300u;
        t[i].int_clear = 0x1ffff;
        t[i].regcfg_offset = i == 1 ? 584u : 0u;
    }
    if (!rc) rc = rk_npu_mem_sync(domain->ctx, &task, RK_NPU_SYNC_TO_DEVICE);
    if (!rc) {
        rknpu_submit job{};
        job.flags = RKNPU_JOB_PC;
        job.timeout = 6000;
        job.task_number = 3;
        job.task_obj_addr = task.obj_addr;
        job.core_mask = 0;
        job.subcore_task[0] = {0, 3};
        job.fence_fd = -1;
        if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) {
            std::fprintf(stderr, "lut3 ioctl errno=%d\n", errno);
            rc = RK_NPU_ERR_SUBMIT;
        }
    }
    return rc;
}

extern "C" int rk_npu_rk3562_submit_lut3(
    rk_npu_iommu_domain* domain,
    const uint64_t* p0, int n0, const uint64_t* p1, int n1,
    const uint64_t* p2, int n2) {
    if (!domain || !domain->ctx || !p0 || !p1 || !p2) return RK_NPU_ERR_PARAM;
    rk_npu_mem cmd{}, task{};
    const size_t cmd_bytes = 0x6000;
    int rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 8192,
                                   RK_NPU_MEM_TASK_PAGED, &task);
    if (rc) {
        if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
        if (task.handle) rk_npu_mem_free(domain->ctx, &task);
        return rc;
    }
    rc = rk356x_submit_lut3_with_buffers(domain, cmd, task, p0, n0, p1, n1, p2, n2);
    rk_npu_mem_free(domain->ctx, &cmd);
    rk_npu_mem_free(domain->ctx, &task);
    return rc;
}

extern "C" int rk_npu_rk3562_submit_body(
    rk_npu_iommu_domain* domain, const uint64_t* words, int len,
    uint32_t op_enable, uint32_t op_idx) {
    if (!domain || !domain->ctx || !words || len <= 0) return RK_NPU_ERR_PARAM;
    rk_npu_mem cmd{}, task{};
    int rc = rk_npu_mem_alloc(domain, (size_t(len) + 8) * sizeof(uint64_t),
                              RK_NPU_MEM_DATA_DEFAULT, &cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, sizeof(rknpu_task),
                                   RK_NPU_MEM_TASK_PAGED, &task);
    if (!rc) {
        std::vector<std::vector<uint64_t>> bodies{
            std::vector<uint64_t>(words, words + len)};
        const std::vector<int> base{0};
        d::ChainCfg cfg{op_enable, op_idx, op_enable};
        d::write_chain(static_cast<uint64_t*>(cmd.vaddr),
                       static_cast<rknpu_task*>(task.vaddr), cmd.dma_addr,
                       bodies, base, cfg);
        rc = rk_npu_mem_sync(domain->ctx, &cmd, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = rk_npu_mem_sync(domain->ctx, &task, RK_NPU_SYNC_TO_DEVICE);
        if (!rc) rc = d::do_submit(domain->ctx->fd, task.obj_addr, 1,
                                   domain->id, 500, true);
    }
    if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
    if (task.handle) rk_npu_mem_free(domain->ctx, &task);
    return rc;
}

extern "C" int rk_npu_rk3562_gemm_plan_run_f16_custom(
    rk_npu_rk3562_gemm_plan* p, int M, const uint16_t* a, uint16_t* c,
    const uint64_t* body_words, int body_len) {
    if (!p || !a || !c || !body_words || body_len <= 0 || M <= 0 || M > p->M)
        return RK_NPU_ERR_PARAM;
    const size_t m = p->tile_m, n = p->tile_n, k = p->tile_k;
    auto* dst = static_cast<uint16_t*>(p->a.vaddr);
    std::memset(dst, 0, p->a.size);
    for (size_t r = 0; r < size_t(M); ++r)
        for (size_t col = 0; col < k; ++col)
            dst[r * k + col] = col < size_t(p->K)
                ? a[r * p->K + col] : uint16_t(0);
    int rc = rk_npu_mem_sync(p->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rk_npu_mem tin{}, tout{};
    rc = rk_npu_mem_alloc(p->domain, 64, RK_NPU_MEM_DATA_DEFAULT, &tin);
    if (!rc) rc = rk_npu_mem_alloc(p->domain, 64, RK_NPU_MEM_DATA_DEFAULT, &tout);
    if (!rc) {
        std::memset(tin.vaddr, 0, 64);
        rc = rk_npu_mem_sync(p->ctx, &tin, RK_NPU_SYNC_TO_DEVICE);
    }
    if (!rc)
        rc = submit_one_body(p, make_lut_exp_table(tin.dma_addr, tout.dma_addr),
                             0x18u, 30u);
    std::fprintf(stderr, "custom table rc=%d\n", rc);
    if (tin.handle) rk_npu_mem_free(p->ctx, &tin);
    if (tout.handle) rk_npu_mem_free(p->ctx, &tout);
    if (rc) return rc;
    std::vector<uint64_t> body(body_words, body_words + body_len);
    auto patch = [&](uint32_t target, uint32_t reg, uint32_t value) {
        for (auto& w : body)
            if ((w & 0xffff) == reg && ((w >> 48) & 0xffff) == target)
                w = E(target, reg, value);
    };
    patch(0x0201, 0x1070, uint32_t(p->a.dma_addr));
    patch(0x0201, 0x1110, uint32_t(p->b.dma_addr));
    patch(0x1001, 0x4020, uint32_t(p->c.dma_addr));
    patch(0x2001, 0x501c, 0);
    patch(0x2001, 0x5020, 0);
    patch(0x1001, 0x4068,
          uint32_t(rknpu2_matmul_open::bits::float_to_half(2040.0f)) << 16);
    patch(0x1001, 0x4080, 0);
    patch(0x1001, 0x4084, 1);
    patch(0x1001, 0x4088, 0);
    const char* en_s = std::getenv("CUSTOM_EN");
    const char* op_s = std::getenv("CUSTOM_OP");
    const uint32_t en = en_s ? uint32_t(std::strtoul(en_s, nullptr, 0)) : 0x1fu;
    const uint32_t op = op_s ? uint32_t(std::strtoul(op_s, nullptr, 0)) : 157u;
    rc = submit_one_body(p, body, en, op);
    std::fprintf(stderr, "custom body rc=%d en=%u op=%u\n", rc, en, op);
    if (rc) return rc;
    rc = rk_npu_mem_sync(p->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* ch = static_cast<const uint16_t*>(p->c.vaddr);
    for (size_t r = 0; r < size_t(M); ++r)
        for (size_t col = 0; col < n; ++col)
            c[r * p->N + col] = rknpu2_matmul_open::bits::float_to_half(
                half_to_float(ch[(col / 4) * m * 4 + r * 4 + col % 4]));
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


static int run_bmm_transposed(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* A, const uint16_t* B, uint16_t* C, uint64_t device_dma, size_t device_stride) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || batches <= 0 ||
        (!A && !device_dma) || !B || !C || size_t(N) > kMaxTileN)
        return RK_NPU_ERR_PARAM;
    const size_t a_count = size_t(M) * K;
    const size_t b_count = size_t(K) * N;
    const size_t c_count = size_t(M) * N;
    if (std::max({a_count, b_count, c_count}) > SIZE_MAX / sizeof(uint16_t) / size_t(batches))
        return RK_NPU_ERR_PARAM;
    try {
        rk_npu_rk3562_gemm_config cfg{};
        cfg.M = M;
        cfg.N = N;
        cfg.K = K;
        cfg.core_mask = 1;
        std::unique_ptr<rk_npu_rk3562_gemm_plan, decltype(&rk_npu_rk3562_gemm_plan_free)> plan(
            rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg), rk_npu_rk3562_gemm_plan_free);
        if (!plan) return RK_NPU_ERR_NOMEM;
        int rc = RK_NPU_OK;
        for (int batch = 0; batch < batches && !rc; ++batch) {
            const auto* bt = B + size_t(batch) * b_count;
            rc = pack_b_impl(plan.get(), bt, b_count, true);
            if (!rc) rc = run_f16_impl(
                plan.get(), M, A ? A + size_t(batch) * a_count : nullptr,
                C + size_t(batch) * c_count, false,
                device_dma ? device_dma + size_t(batch) * device_stride * sizeof(uint16_t) : 0);
        }

        return rc;
    } catch (const std::bad_alloc&) {
        return RK_NPU_ERR_NOMEM;
    }
}

extern "C" int rk_npu_rk3562_f16f16f16_tb_tiled(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* A, const uint16_t* B, uint16_t* C) {
    return run_bmm_transposed(domain, M, N, K, batches, A, B, C, 0, 0);
}

extern "C" int rk_npu_rk3562_f16f16f16_tb_tiled_device_a(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const rk_npu_mem* A, int a_batch_stride, const uint16_t* B, uint16_t* C) {
    if (!domain || !domain->ctx || !A || !B || !C ||
        M <= 0 || N <= 0 || K <= 0 || batches <= 0 ||
        A->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    const size_t count = size_t(M) * K;
    const size_t stride = a_batch_stride > 0 ? size_t(a_batch_stride) : count;
    const size_t available = A->size / sizeof(uint16_t);
    if (stride < count || available < count ||
        size_t(batches - 1) > (available - count) / stride)
        return RK_NPU_ERR_PARAM;
    // A is already in the CNA's contiguous row-major layout for complete tiles.
    const size_t tile_m = std::min(kMaxTileM, align_up_sz(size_t(M), 16));
    const uint64_t bytes = (size_t(batches - 1) * stride + count) * sizeof(uint16_t);
    if (A->dma_addr && A->dma_addr % 16 == 0 && stride % 8 == 0 &&
        M % tile_m == 0 && K % 16 == 0 && size_t(K) <= kMaxTileK &&
        A->dma_addr <= UINT32_MAX && bytes - 1 <= UINT32_MAX - A->dma_addr)
        return run_bmm_transposed(domain, M, N, K, batches, nullptr, B, C,
                                  A->dma_addr, stride);
    if (!A->vaddr) return RK_NPU_ERR_PARAM;
    const int rc = rk_npu_mem_sync(domain->ctx, A, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const auto* host = static_cast<const uint16_t*>(A->vaddr);
    if (stride == count)
        return rk_npu_rk3562_f16f16f16_tb_tiled(domain, M, N, K, batches, host, B, C);
    try {
        std::vector<uint16_t> packed(count * size_t(batches));
        for (int batch = 0; batch < batches; ++batch)
            std::copy_n(host + size_t(batch) * stride, count, packed.data() + size_t(batch) * count);
        return rk_npu_rk3562_f16f16f16_tb_tiled(domain, M, N, K, batches, packed.data(), B, C);
    } catch (const std::bad_alloc&) {
        return RK_NPU_ERR_NOMEM;
    }
}
