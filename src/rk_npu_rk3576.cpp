#include "rk_npu_rk3576.h"
#include "rk_npu_internal.h"
#include "rk3576_fp16_gemm_prog.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <new>
#include <sys/ioctl.h>

namespace {
constexpr int TileK = 32, MaxTileM = 128, MaxTileN = 256;

struct TileBuffers {
    rk_npu_ctx* ctx;
    int tile_m = 4;
    int tile_n = 16;
    rk_npu_mem a{}, b{}, c{}, commands{}, descriptor{};
    ~TileBuffers() {
        for (auto* mem : {&descriptor, &commands, &c, &b, &a})
            if (mem->handle) rk_npu_mem_free(ctx, mem);
    }
};

int prepare(rk_npu_iommu_domain* domain, TileBuffers& buffers, int tile_m, int tile_n) {
    buffers.tile_m = tile_m;
    buffers.tile_n = tile_n;
    auto& ctx = buffers.ctx;
    auto& a = buffers.a;
    auto& b = buffers.b;
    auto& c = buffers.c;
    auto& commands = buffers.commands;
    auto& descriptor = buffers.descriptor;
    const size_t sizes[] = {size_t(tile_m)*TileK*2, size_t(tile_n)*TileK*2,
                            size_t(tile_m)*tile_n*4,
                            122*sizeof(uint64_t), sizeof(rknpu_task)};
    rk_npu_mem* allocations[] = {&a, &b, &c, &commands, &descriptor};
    for (size_t i = 0; i < 5; ++i) {
        const int rc = rk_npu_mem_alloc(domain, sizes[i],
            i == 4 ? RK_NPU_MEM_KERNEL_MAPPING : RK_NPU_MEM_DATA_DEFAULT, allocations[i]);
        if (rc) return rc;
        if (allocations[i]->dma_addr > UINT32_MAX ||
            sizes[i] - 1 > UINT32_MAX - allocations[i]->dma_addr) return RK_NPU_ERR_DOMAIN;
    }
    // Board capture for the FP16 (4,16,32) tile. See the RK3576 geometry
    // notes at github.com/gregordinary/rockchip-npu-notes/blob/main/chips/rk3576-regcmd.md.
    // Retain the captured order, including duplicate enable words and PC tail.
    const uint64_t packet[] = {
        E(0x0201, 0x1004, 0x0000000e),
        E(0x0801, 0x3004, 0x0000000e),
        E(0x0201, 0x1038, 0x00000007),
        E(0x1001, 0x4004, 0x0000000e),
        E(0x0201, 0x100c, 0x20200120),
        E(0x0201, 0x1010, 0x00000fff),
        E(0x0201, 0x1014, 0x00000009),
        E(0x0201, 0x1018, 0x40000404),
        E(0x0201, 0x101c, 0x00000400),
        E(0x0201, 0x1020, 0x00000040),
        E(0x0201, 0x1024, 0x0000000f),
        E(0x0201, 0x1028, 0x0004001f),
        E(0x0201, 0x102c, 0x00000003),
        E(0x0201, 0x1030, 0x00400000),
        E(0x0201, 0x1034, 0x00000003),
        E(0x0201, 0x1038, 0x00000007),
        E(0x0201, 0x103c, 0x00010000),
        E(0x0201, 0x1040, 0x10000000),
        E(0x0201, 0x1044, 0x00010001),
        E(0x0201, 0x1048, 0x0000000b),
        E(0x0201, 0x104c, 0x00010001),
        E(0x0201, 0x1050, 0x00010001),
        E(0x0201, 0x1054, 0x00000000),
        E(0x0201, 0x1058, 0x00000000),
        E(0x0201, 0x105c, 0x00000000),
        E(0x0201, 0x1060, 0x00000000),
        E(0x0201, 0x1064, 0x00000000),
        E(0x0201, 0x1068, 0x00000000),
        E(0x0201, 0x106c, 0x00000000),
        E(0x0201, 0x1070, 0x00000000),
        E(0x0201, 0x1074, 0x00000000),
        E(0x0201, 0x1078, 0x00000003),
        E(0x0201, 0x107c, 0x0000001f),
        E(0x0201, 0x1080, 0x00000000),
        E(0x0201, 0x1084, 0x00000000),
        E(0x0201, 0x1088, uint32_t(a.dma_addr)),
        E(0x0201, 0x108c, 0x000f000f),
        E(0x0201, 0x1090, 0x00000004),
        E(0x0201, 0x1094, 0x00000001),
        E(0x0201, 0x1098, 0x00000004),
        E(0x0201, 0x109c, 0x00000000),
        E(0x0201, 0x1100, 0x00000000),
        E(0x0201, 0x1104, 0x00000000),
        E(0x0201, 0x1110, uint32_t(b.dma_addr)),
        E(0x0201, 0x1140, 0x00000000),
        E(0x0201, 0x1144, 0x00000000),
        E(0x0201, 0x118c, 0x00000000),
        E(0x0801, 0x3018, 0x10000200),
        E(0x0801, 0x301c, 0x00030000),
        E(0x0801, 0x3020, 0x0000000f),
        E(0x0801, 0x3024, 0x00000000),
        E(0x1001, 0x400c, 0x40000004),
        E(0x1001, 0x4010, 0xa0000002),
        E(0x1001, 0x4014, 0x00000000),
        E(0x1001, 0x4018, uint32_t(c.dma_addr)),
        E(0x1001, 0x401c, 0x00000001),
        E(0x1001, 0x4020, 0x00000000),
        E(0x1001, 0x4024, 0x00000003),
        E(0x1001, 0x4028, 0x00000003),
        E(0x1001, 0x402c, 0x0000000f),
        E(0x1001, 0x4030, 0x000f0310),
        E(0x1001, 0x4034, 0x00030000),
        E(0x1001, 0x4038, 0x00000053),
        E(0x1001, 0x403c, 0x00000000),
        E(0x1001, 0x4044, 0x00000002),
        E(0x1001, 0x4048, 0x80000000),
        E(0x1001, 0x404c, 0x7fffffff),
        E(0x1001, 0x4050, 0x00023333),
        E(0x1001, 0x4058, 0x80000000),
        E(0x1001, 0x405c, 0x7fffffff),
        E(0x1001, 0x4060, 0x00000903),
        E(0x1001, 0x406c, 0x80000000),
        E(0x1001, 0x4070, 0x7fffffff),
        E(0x1001, 0x4074, 0x80000000),
        E(0x1001, 0x4078, 0x7fffffff),
        E(0x1001, 0x407c, 0x010041c1),
        E(0x1001, 0x4080, 0x00000000),
        E(0x1001, 0x4084, 0x00000001),
        E(0x1001, 0x4088, 0x80000000),
        E(0x1001, 0x408c, 0x7fffffff),
        E(0x1001, 0x4090, 0x00000000),
        E(0x1001, 0x4094, 0x00000000),
        E(0x1001, 0x409c, 0x00000000),
        E(0x1001, 0x40a4, 0x80000000),
        E(0x1001, 0x40a8, 0x7fffffff),
        E(0x1001, 0x40ac, 0x00000000),
        E(0x1001, 0x40b0, 0x00000001),
        E(0x1001, 0x40b4, 0x00000000),
        E(0x1001, 0x40b8, 0xfffffff7),
        E(0x1001, 0x40bc, 0x00000000),
        E(0x1001, 0x40c0, 0x04440100),
        E(0x1001, 0x40c8, 0x00000000),
        E(0x1001, 0x40cc, 0x00000000),
        E(0x1001, 0x40d0, 0x0040ffff),
        E(0x1001, 0x4100, 0x00000000),
        E(0x1001, 0x4104, 0x00000000),
        E(0x1001, 0x4108, 0x00000000),
        E(0x1001, 0x410c, 0x00000000),
        E(0x1001, 0x4110, 0x00000000),
        E(0x1001, 0x4114, 0x00000000),
        E(0x1001, 0x4118, 0x00000000),
        E(0x1001, 0x411c, 0x00000000),
        E(0x1001, 0x4120, 0x00000000),
        E(0x1001, 0x4130, 0x00000000),
        E(0x1001, 0x4140, 0x00000000),
        E(0x1001, 0x4144, 0x00000000),
        E(0x1001, 0x4148, 0x00000000),
        E(0x1001, 0x414c, 0x00000000),
        E(0x1001, 0x4150, 0x00000000),
        E(0x1001, 0x4154, 0x00000000),
        E(0x1001, 0x4160, 0x00000000),
        E(0x1001, 0x4170, 0x00000000),
        E(0x1001, 0x4174, 0x00000000),
        E(0x1001, 0x4184, 0x00000000),
        E(0x1001, 0x4188, 0x00000000),
        E(0x1001, 0x418c, 0x00000000),
        E(0x1001, 0x4190, 0x00000000),
        E(0x1001, 0x4194, 0x00000000),
        E(0x0000, 0x0000, 0x00000000),
        E(0x0101, 0x0014, 0x00000000),
        E(0x0041, 0x0000, 0x00000000),
        E(0x0081, 0x0008, 0x0000000d),
    };
    static_assert(sizeof(packet) == 122 * sizeof(uint64_t));
    std::memcpy(commands.vaddr, packet, sizeof(packet));
    auto patch = [&](uint32_t target, uint32_t reg, uint32_t value) {
        auto* words = static_cast<uint64_t*>(commands.vaddr);
        for (size_t i = 0; i < 122; ++i)
            if (((words[i] >> 48) & 0xffff) == target && (words[i] & 0xffff) == reg)
                words[i] = E(target, reg, value);
    };
    patch(0x0201, 0x101c, uint32_t(tile_n * TileK * 2));
    patch(0x0201, 0x1024, uint32_t(tile_n - 1));
    patch(0x0201, 0x1028, (uint32_t(tile_m * (TileK / 32)) << 16) | uint32_t(TileK - 1));
    patch(0x0201, 0x102c, uint32_t(tile_m - 1));
    patch(0x0201, 0x1034, uint32_t(tile_m - 1));
    patch(0x0201, 0x1078, uint32_t(tile_m - 1));
    patch(0x0201, 0x1098, uint32_t(tile_m));
    patch(0x0801, 0x301c, uint32_t(tile_m - 1) << 16);
    patch(0x0801, 0x3020, uint32_t(tile_n - 1));
    patch(0x1001, 0x4024, uint32_t(tile_m - 1));
    patch(0x1001, 0x4028, uint32_t(tile_n / 4 - 1));
    patch(0x1001, 0x402c, uint32_t(tile_n - 1));
    patch(0x1001, 0x4030, (uint32_t(tile_n - 1) << 16) | 0x0310u);
    patch(0x1001, 0x4034, uint32_t(tile_m - 1) << 16);
    patch(0x1001, 0x40b8, uint32_t(3 - tile_n * (tile_m - 1) / 4));
    auto* task = static_cast<rknpu_task*>(descriptor.vaddr);
    *task = {};
    task->enable_mask = 0xd;
    task->int_mask = 0x300;
    task->int_clear = 0x1ffff;
    task->regcfg_amount = 118;
    task->regcmd_addr = commands.dma_addr;
    return rk_npu_mem_sync(ctx, &commands, RK_NPU_SYNC_TO_DEVICE);
}

int submit(TileBuffers& buffers) {
    for (auto* mem : {&buffers.a, &buffers.b}) {
        const int rc = rk_npu_mem_sync(buffers.ctx, mem, RK_NPU_SYNC_TO_DEVICE);
        if (rc) return rc;
    }
    // A timed-out tile has not been accumulated by the caller. Replay it
    // after the synchronous driver timeout/reset; a successful tile writes
    // the full partial output before it is read by run_tile_gemm.
    for (int attempt = 0; attempt < 2; ++attempt) {
        rknpu_submit job{};
        job.flags = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
        job.timeout = 600;
        job.task_number = 1;
        job.task_obj_addr = buffers.descriptor.obj_addr;
        job.core_mask = 1;
        job.fence_fd = -1;
        job.subcore_task[0] = {0, 1};
        if (ioctl(buffers.ctx->fd, IOCTL_SUBMIT, &job) == 0)
            return rk_npu_mem_sync(buffers.ctx, &buffers.c, RK_NPU_SYNC_FROM_DEVICE);
        if (errno != ETIMEDOUT) return RK_NPU_ERR_SUBMIT;
    }
    return RK_NPU_ERR_SUBMIT;
}
int run_tile_gemm(TileBuffers& buffers, int M, int N, int K,
                  const uint16_t* a, const uint16_t* b, float* c) {
    auto* pa = static_cast<uint16_t*>(buffers.a.vaddr);
    auto* pb = static_cast<uint16_t*>(buffers.b.vaddr);
    const auto* pc = static_cast<const float*>(buffers.c.vaddr);
    const size_t tm = size_t(buffers.tile_m);
    const size_t tn = size_t(buffers.tile_n);
    for (size_t m = 0; m < size_t(M); m += tm) {
        const size_t rows = std::min<size_t>(tm, size_t(M) - m);
        for (size_t n = 0; n < size_t(N); n += tn) {
            const size_t cols = std::min<size_t>(tn, size_t(N) - n);
            for (size_t k = 0; k < size_t(K); k += TileK) {
                const size_t inner = std::min<size_t>(TileK, size_t(K) - k);
                std::fill_n(pa, tm*TileK, uint16_t{0});
                std::fill_n(pb, tn*TileK, uint16_t{0});
                for (size_t row = 0; row < rows; ++row)
                    std::copy_n(a + (m + row)*K + k, inner, pa + row*TileK);
                for (size_t col = 0; col < cols; ++col)
                    for (size_t j = 0; j < inner; ++j)
                        pb[col*TileK + j] = b[(k + j)*N + n + col];
                if (const int rc = submit(buffers)) return rc;
                for (size_t row = 0; row < rows; ++row)
                    for (size_t col = 0; col < cols; ++col) {
                        auto& out = c[(m + row)*N + n + col];
                        const float partial = pc[row*tn + col];
                        out = k == 0 ? partial : out + partial;
                    }
            }
        }
    }
    return RK_NPU_OK;
}
}  // namespace

extern "C" int rk_npu_rk3576_f16f16f32_batched(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, float* c) {
    if (!domain || !domain->ctx || !a || !b || !c ||
        M <= 0 || N <= 0 || K <= 0 || batches <= 0)
        return RK_NPU_ERR_PARAM;
    const uint64_t as = uint64_t(M) * K, bs = uint64_t(K) * N, cs = uint64_t(M) * N;
    if (as > PTRDIFF_MAX / sizeof(*a) / batches ||
        bs > PTRDIFF_MAX / sizeof(*b) / batches ||
        cs > PTRDIFF_MAX / sizeof(*c) / batches)
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    int tile_m = std::min(MaxTileM, std::max(4, ((M + 3) / 4) * 4));
    int tile_n = std::min(MaxTileN, ((N + 15) / 16) * 16);
    if (tile_n < 16) tile_n = 16;
    TileBuffers buffers{domain->ctx};
    buffers.tile_m = tile_m;
    buffers.tile_n = tile_n;
    if (const int rc = prepare(domain, buffers, tile_m, tile_n)) return rc;
    for (int batch = 0; batch < batches; ++batch) {
        const int rc = run_tile_gemm(buffers, M, N, K, a + batch * as, b + batch * bs, c + batch * cs);
        if (rc) return rc;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3576_f16f16f32(rk_npu_iommu_domain* domain, int M, int N, int K,
                                      const uint16_t* a, const uint16_t* b, float* c) {
    return rk_npu_rk3576_f16f16f32_batched(domain, M, N, K, 1, a, b, c);
}

namespace {

constexpr int kMmFp16MinN = 16;
constexpr int kMmFp16MaxK = 6144;
constexpr int kMmFp16MaxN = 8192;
constexpr int kMmFp16Window = 4096;  /* (K/32)*rows per task */

bool valid_mm_fp16_shape(int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0) return false;
    if ((K % 32) != 0 || K > kMmFp16MaxK) return false;
    if ((N % 16) != 0 || N < kMmFp16MinN || N > kMmFp16MaxN) return false;
    return true;
}

}  // namespace

struct rk_npu_rk3576_f16_gemm_ws {
    rk_npu_iommu_domain* domain = nullptr;
    int max_m = 0, max_k = 0, max_n = 0;
    rk_npu_mem input{}, output{}, cmd{}, task{};
    ~rk_npu_rk3576_f16_gemm_ws() {
        if (domain) {
            if (task.handle) rk_npu_mem_free(domain->ctx, &task);
            if (cmd.handle) rk_npu_mem_free(domain->ctx, &cmd);
            if (output.handle) rk_npu_mem_free(domain->ctx, &output);
            if (input.handle) rk_npu_mem_free(domain->ctx, &input);
            rknpu2_matmul_open::detail::release_domain(domain);
        }
    }
};

extern "C" int rk_npu_rk3576_f16_pack_b(rk_npu_iommu_domain* domain, int K, int N,
                                       const uint16_t* B_nk, rk_npu_mem* cube) {
    if (!domain || !domain->ctx || domain->id != 0 || !cube || !B_nk || !cube->vaddr)
        return RK_NPU_ERR_PARAM;
    if (!valid_mm_fp16_shape(1, K, N)) return RK_NPU_ERR_PARAM;
    if (cube->iommu_domain_id != domain->id ||
        cube->capacity < size_t(K) * size_t(N) * sizeof(uint16_t) ||
        cube->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;
    if (rocket_rk3576_mm_fp16_pack_weights(cube->vaddr, cube->capacity, B_nk,
                                           unsigned(K), unsigned(N)) != 0)
        return RK_NPU_ERR_PARAM;
    return rk_npu_mem_sync(domain->ctx, cube, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" rk_npu_rk3576_f16_gemm_ws* rk_npu_rk3576_f16_gemm_ws_create(
    rk_npu_iommu_domain* domain, int max_M, int max_K, int max_N) {
    if (!domain || !domain->ctx || domain->id != 0) return nullptr;
    if (max_M <= 0 || max_K <= 0 || max_N <= 0) return nullptr;
    if ((max_K % 32) != 0 || (max_N % 16) != 0 || max_K > kMmFp16MaxK ||
        max_N > kMmFp16MaxN || max_N < kMmFp16MinN)
        return nullptr;
    auto* ws = new (std::nothrow) rk_npu_rk3576_f16_gemm_ws();
    if (!ws) return nullptr;
    ws->domain = domain;
    rknpu2_matmul_open::detail::retain_domain(domain);
    ws->max_m = max_M;
    ws->max_k = max_K;
    ws->max_n = max_N;
    const uint64_t in_bytes = uint64_t(max_M) * max_K * 2 + 4096;
    const uint64_t out_bytes = uint64_t(max_M) * max_N * 4 + 4096;
    const uint64_t cmd_bytes = uint64_t(RK3576_MM_FP16_OPS) * sizeof(uint64_t);
    int rc = rk_npu_mem_alloc(domain, in_bytes, RK_NPU_MEM_DATA_DEFAULT, &ws->input);
    if (!rc) rc = rk_npu_mem_alloc(domain, out_bytes, RK_NPU_MEM_DATA_DEFAULT, &ws->output);
    if (!rc) rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &ws->cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_TASK_PAGED, &ws->task);
    if (rc || ws->input.dma_addr > UINT32_MAX || ws->output.dma_addr > UINT32_MAX ||
        ws->cmd.dma_addr > UINT32_MAX) {
        delete ws;
        return nullptr;
    }
    std::memset(ws->input.vaddr, 0, size_t(in_bytes));
    /* Push the zeroed guard region once; output is written by the device only and
     * must not be dirtied by the CPU before its first FROM_DEVICE invalidation. */
    if (rk_npu_mem_sync(domain->ctx, &ws->input, RK_NPU_SYNC_TO_DEVICE)) {
        delete ws;
        return nullptr;
    }
    return ws;
}

extern "C" int rk_npu_rk3576_f16_gemm_run(rk_npu_rk3576_f16_gemm_ws* ws, int M, int K, int N,
                                          const uint16_t* A, const rk_npu_mem* b_cube, float* C) {
    if (!ws || !ws->domain || !A || !b_cube || !C) return RK_NPU_ERR_PARAM;
    rk_npu_iommu_domain* domain = ws->domain;
    if (!domain->ctx || domain->id != 0) return RK_NPU_ERR_PARAM;
    if (!valid_mm_fp16_shape(M, K, N)) return RK_NPU_ERR_PARAM;
    if (M > ws->max_m || K > ws->max_k || N > ws->max_n) return RK_NPU_ERR_PARAM;
    if (!b_cube->vaddr || b_cube->iommu_domain_id != domain->id ||
        b_cube->capacity < size_t(K) * size_t(N) * sizeof(uint16_t) ||
        b_cube->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;

    const size_t in_elems = size_t(M) * size_t(K);
    const size_t out_elems = size_t(M) * size_t(N);
    std::memcpy(ws->input.vaddr, A, in_elems * sizeof(uint16_t));
    /* The task's input surface is rounded to a 4096-byte guard/tail. */
    const size_t in_total = in_elems * sizeof(uint16_t);
    if (ws->input.size > in_total)
        std::memset(static_cast<uint8_t*>(ws->input.vaddr) + in_total, 0,
                    std::min<size_t>(4096, size_t(ws->input.size) - in_total));

    uint64_t* ops = static_cast<uint64_t*>(ws->cmd.vaddr);
    auto* tk = static_cast<rknpu_task*>(ws->task.vaddr);
    /* Sync only the active spans, not the workspace's maximum allocation. Keep a
     * cache-line of tail after the input so a burst overread still sees zeros. */
    auto sync_view = [&](const rk_npu_mem& mem, uint64_t bytes, rk_npu_sync_dir dir) {
        rk_npu_mem view{};
        if (bytes > mem.size) bytes = mem.size;
        if (rk_npu_mem_view(&mem, 0, bytes, &view)) return RK_NPU_ERR_PARAM;
        return rk_npu_mem_sync(domain->ctx, &view, dir);
    };
    const uint64_t in_sync = std::min<uint64_t>(
        ws->input.size, ((in_total + 63u) & ~uint64_t(63u)) + 64u);
    const uint64_t out_sync = std::min<uint64_t>(
        ws->output.size, ((out_elems * sizeof(float) + 63u) & ~uint64_t(63u)) + 64u);
    const uint64_t cmd_sync = size_t(RK3576_MM_FP16_OPS) * sizeof(uint64_t);
    const uint64_t task_sync = sizeof(rknpu_task);
    int rc = sync_view(ws->input, in_sync, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;

    int rows_per_task = kMmFp16Window / (K / 32);
    if (rows_per_task <= 0) return RK_NPU_ERR_PARAM;
    if (rows_per_task > ws->max_m) rows_per_task = ws->max_m;

    const uint32_t in_base = uint32_t(ws->input.dma_addr);
    const uint32_t out_base = uint32_t(ws->output.dma_addr);
    const uint32_t w_base = uint32_t(b_cube->dma_addr);
    for (int m0 = 0; m0 < M; m0 += rows_per_task) {
        const int rows = std::min(rows_per_task, M - m0);
        const int nops = N >= 64
            ? gen_gemm_fp16_rk3576(ops, unsigned(rows), unsigned(K), unsigned(N),
                                   in_base + uint32_t(size_t(m0) * K * 2), w_base,
                                   out_base + uint32_t(size_t(m0) * N * 4))
            : gen_gemm_fp16_rk3576_unchecked(ops, unsigned(rows), unsigned(K), unsigned(N),
                                             in_base + uint32_t(size_t(m0) * K * 2), w_base,
                                             out_base + uint32_t(size_t(m0) * N * 4));
        if (nops != RK3576_MM_FP16_OPS) return RK_NPU_ERR_PARAM;
        std::memset(tk, 0, sizeof(rknpu_task));
        tk->regcmd_addr = ws->cmd.dma_addr;
        tk->regcfg_amount = RK3576_MM_FP16_OPS - 4;
        tk->op_idx = 0;
        tk->enable_mask = 0xd;
        tk->int_mask = 0x300;
        tk->int_clear = 0x1ffff;
        if ((rc = sync_view(ws->cmd, cmd_sync, RK_NPU_SYNC_TO_DEVICE))) return rc;
        if ((rc = sync_view(ws->task, task_sync, RK_NPU_SYNC_TO_DEVICE))) return rc;

        rknpu_submit job{};
        job.flags = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
        job.timeout = 2000;
        job.task_number = 1;
        job.task_obj_addr = ws->task.obj_addr;
        job.core_mask = 1;
        job.fence_fd = -1;
        job.subcore_task[0] = {0, 1};
        if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) return RK_NPU_ERR_SUBMIT;
    }
    rc = sync_view(ws->output, out_sync, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    std::memcpy(C, ws->output.vaddr, out_elems * sizeof(float));
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3576_f16_gemm_ws_free(rk_npu_rk3576_f16_gemm_ws* ws) {
    delete ws;
}

struct rk_npu_rk3576_f16_gemm_plan {
    rk_npu_rk3576_f16_gemm_ws* ws = nullptr;
    rk_npu_ctx* ctx = nullptr;
    int M = 0, K = 0, N = 0;
    rk_npu_mem cmd{}, task{};
    ~rk_npu_rk3576_f16_gemm_plan() {
        if (ctx) {
            if (task.handle) rk_npu_mem_free(ctx, &task);
            if (cmd.handle) rk_npu_mem_free(ctx, &cmd);
        }
    }
};

extern "C" rk_npu_rk3576_f16_gemm_plan* rk_npu_rk3576_f16_gemm_plan_create(
    rk_npu_rk3576_f16_gemm_ws* ws, int M, int K, int N, const rk_npu_mem* b_cube) {
    if (!ws || !ws->domain || !ws->domain->ctx || !b_cube || !b_cube->vaddr) return nullptr;
    rk_npu_iommu_domain* domain = ws->domain;
    if (domain->id != 0 || !valid_mm_fp16_shape(M, K, N)) return nullptr;
    if (M > ws->max_m || K > ws->max_k || N > ws->max_n) return nullptr;
    if (!b_cube->vaddr || b_cube->iommu_domain_id != domain->id ||
        b_cube->capacity < size_t(K) * size_t(N) * sizeof(uint16_t) ||
        b_cube->dma_addr > UINT32_MAX)
        return nullptr;
    const int rows_per_task = kMmFp16Window / (K / 32);
    if (rows_per_task <= 0 || M > rows_per_task) return nullptr;
    auto* plan = new (std::nothrow) rk_npu_rk3576_f16_gemm_plan();
    if (!plan) return nullptr;
    plan->ws = ws;
    plan->ctx = domain->ctx;
    plan->M = M; plan->K = K; plan->N = N;
    const uint64_t cmd_bytes = uint64_t(RK3576_MM_FP16_OPS) * sizeof(uint64_t);
    int rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &plan->cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, 4096, RK_NPU_MEM_TASK_PAGED, &plan->task);
    if (rc || plan->cmd.dma_addr > UINT32_MAX) {
        delete plan;
        return nullptr;
    }
    std::memset(plan->cmd.vaddr, 0, cmd_bytes);
    auto* ops = static_cast<uint64_t*>(plan->cmd.vaddr);
    const int nops = N >= 64
        ? gen_gemm_fp16_rk3576(ops, unsigned(M), unsigned(K), unsigned(N),
                               uint32_t(ws->input.dma_addr), uint32_t(b_cube->dma_addr),
                               uint32_t(ws->output.dma_addr))
        : gen_gemm_fp16_rk3576_unchecked(ops, unsigned(M), unsigned(K), unsigned(N),
                                         uint32_t(ws->input.dma_addr),
                                         uint32_t(b_cube->dma_addr),
                                         uint32_t(ws->output.dma_addr));
    if (nops != RK3576_MM_FP16_OPS) {
        delete plan;
        return nullptr;
    }
    auto* tk = static_cast<rknpu_task*>(plan->task.vaddr);
    std::memset(tk, 0, sizeof(rknpu_task));
    tk->regcmd_addr = plan->cmd.dma_addr;
    tk->regcfg_amount = RK3576_MM_FP16_OPS - 4;
    tk->op_idx = 0;
    tk->enable_mask = 0xd;
    tk->int_mask = 0x300;
    tk->int_clear = 0x1ffff;
    if (rk_npu_mem_sync(domain->ctx, &plan->cmd, RK_NPU_SYNC_TO_DEVICE) ||
        rk_npu_mem_sync(domain->ctx, &plan->task, RK_NPU_SYNC_TO_DEVICE)) {
        delete plan;
        return nullptr;
    }
    return plan;
}

extern "C" uint16_t* rk_npu_rk3576_f16_gemm_ws_input(rk_npu_rk3576_f16_gemm_ws* ws) {
    return ws ? static_cast<uint16_t*>(ws->input.vaddr) : nullptr;
}

extern "C" const float* rk_npu_rk3576_f16_gemm_ws_output(const rk_npu_rk3576_f16_gemm_ws* ws) {
    return ws ? static_cast<const float*>(ws->output.vaddr) : nullptr;
}

extern "C" int rk_npu_rk3576_f16_gemm_plan_submit(rk_npu_rk3576_f16_gemm_ws* ws,
                                                  rk_npu_rk3576_f16_gemm_plan* plan) {
    if (!ws || !ws->domain || !ws->domain->ctx || !plan) return RK_NPU_ERR_PARAM;
    if (plan->ws != ws || ws->domain->id != 0) return RK_NPU_ERR_PARAM;
    rk_npu_iommu_domain* domain = ws->domain;
    const size_t in_total = size_t(plan->M) * size_t(plan->K) * sizeof(uint16_t);
    const size_t out_bytes = size_t(plan->M) * size_t(plan->N) * sizeof(float);
    if (ws->input.size > in_total) {
        const size_t tail = std::min<size_t>(4096, size_t(ws->input.size) - in_total);
        std::memset(static_cast<uint8_t*>(ws->input.vaddr) + in_total, 0, tail);
    }
    rk_npu_mem in_view{}, out_view{};
    const uint64_t in_sync = std::min<uint64_t>(
        ws->input.size, ((in_total + 63u) & ~uint64_t(63u)) + 64u);
    const uint64_t out_sync = std::min<uint64_t>(
        ws->output.size, ((out_bytes + 63u) & ~uint64_t(63u)) + 64u);
    if (rk_npu_mem_view(&ws->input, 0, in_sync, &in_view)) return RK_NPU_ERR_PARAM;
    if (rk_npu_mem_view(&ws->output, 0, out_sync, &out_view)) return RK_NPU_ERR_PARAM;
    int rc = rk_npu_mem_sync(domain->ctx, &in_view, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
    job.timeout = 2000;
    job.task_number = 1;
    job.task_obj_addr = plan->task.obj_addr;
    job.core_mask = 1;
    job.fence_fd = -1;
    job.subcore_task[0] = {0, 1};
    if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) return RK_NPU_ERR_SUBMIT;
    rc = rk_npu_mem_sync(domain->ctx, &out_view, RK_NPU_SYNC_FROM_DEVICE);
    return rc;
}

extern "C" int rk_npu_rk3576_f16_gemm_plan_run(rk_npu_rk3576_f16_gemm_ws* ws,
                                               rk_npu_rk3576_f16_gemm_plan* plan,
                                               const uint16_t* A, float* C) {
    if (!A || !C) return RK_NPU_ERR_PARAM;
    if (!ws || !plan || plan->ws != ws) return RK_NPU_ERR_PARAM;
    const size_t in_bytes = size_t(plan->M) * size_t(plan->K) * sizeof(uint16_t);
    const size_t out_bytes = size_t(plan->M) * size_t(plan->N) * sizeof(float);
    std::memcpy(ws->input.vaddr, A, in_bytes);
    int rc = rk_npu_rk3576_f16_gemm_plan_submit(ws, plan);
    if (rc) return rc;
    std::memcpy(C, ws->output.vaddr, out_bytes);
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3576_f16_gemm_plan_free(rk_npu_rk3576_f16_gemm_plan* plan) {
    delete plan;
}

struct rk_npu_rk3576_f16_gemm_batch {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_ctx* ctx = nullptr;
    int max_tasks = 0, count = 0;
    rk_npu_mem cmd{}, task{};
    bool synced = false;
    ~rk_npu_rk3576_f16_gemm_batch() {
        if (ctx) {
            if (task.handle) rk_npu_mem_free(ctx, &task);
            if (cmd.handle) rk_npu_mem_free(ctx, &cmd);
        }
    }
};

extern "C" rk_npu_rk3576_f16_gemm_batch* rk_npu_rk3576_f16_gemm_batch_create(
    rk_npu_iommu_domain* domain, int max_tasks) {
    if (!domain || !domain->ctx || domain->id != 0 || max_tasks <= 0 || max_tasks > 64)
        return nullptr;
    auto* batch = new (std::nothrow) rk_npu_rk3576_f16_gemm_batch();
    if (!batch) return nullptr;
    batch->domain = domain;
    batch->ctx = domain->ctx;
    batch->max_tasks = max_tasks;
    const uint64_t cmd_bytes = uint64_t(max_tasks) * RK3576_MM_FP16_OPS * sizeof(uint64_t);
    const uint64_t task_bytes = 4096;
    int rc = rk_npu_mem_alloc(domain, cmd_bytes, RK_NPU_MEM_DATA_DEFAULT, &batch->cmd);
    if (!rc) rc = rk_npu_mem_alloc(domain, task_bytes, RK_NPU_MEM_TASK_PAGED, &batch->task);
    if (rc || batch->cmd.dma_addr > UINT32_MAX) {
        delete batch;
        return nullptr;
    }
    std::memset(batch->cmd.vaddr, 0, cmd_bytes);
    std::memset(batch->task.vaddr, 0, task_bytes);
    return batch;
}

extern "C" int rk_npu_rk3576_f16_gemm_batch_add(
    rk_npu_rk3576_f16_gemm_batch* batch, int M, int K, int N,
    const rk_npu_mem* b_cube, uint32_t input_iova, uint32_t output_iova) {
    if (!batch || !batch->domain || !b_cube || !b_cube->vaddr) return RK_NPU_ERR_PARAM;
    if (!valid_mm_fp16_shape(M, K, N) || batch->count >= batch->max_tasks)
        return RK_NPU_ERR_PARAM;
    if (M * (K / 32) > kMmFp16Window) return RK_NPU_ERR_PARAM;
    if (b_cube->iommu_domain_id != batch->domain->id ||
        b_cube->capacity < size_t(K) * size_t(N) * sizeof(uint16_t) ||
        b_cube->dma_addr > UINT32_MAX)
        return RK_NPU_ERR_PARAM;
    const int t = batch->count;
    auto* ops = static_cast<uint64_t*>(batch->cmd.vaddr) +
                size_t(t) * RK3576_MM_FP16_OPS;
    const int nops = N >= 64
        ? gen_gemm_fp16_rk3576(ops, unsigned(M), unsigned(K), unsigned(N),
                               input_iova, uint32_t(b_cube->dma_addr), output_iova)
        : gen_gemm_fp16_rk3576_unchecked(ops, unsigned(M), unsigned(K), unsigned(N),
                                         input_iova, uint32_t(b_cube->dma_addr), output_iova);
    if (nops != RK3576_MM_FP16_OPS) return RK_NPU_ERR_PARAM;
    auto* tk = static_cast<rknpu_task*>(batch->task.vaddr);
    std::memset(&tk[t], 0, sizeof(rknpu_task));
    tk[t].regcmd_addr = batch->cmd.dma_addr +
                        uint64_t(t) * RK3576_MM_FP16_OPS * sizeof(uint64_t);
    tk[t].regcfg_amount = RK3576_MM_FP16_OPS - 4;
    tk[t].op_idx = 0;
    tk[t].enable_mask = 0xd;
    tk[t].int_mask = 0x300;
    tk[t].int_clear = 0x1ffff;
    batch->count++;
    batch->synced = false;
    return 0;
}

extern "C" int rk_npu_rk3576_f16_gemm_batch_submit(rk_npu_rk3576_f16_gemm_batch* batch) {
    if (!batch || !batch->domain || !batch->domain->ctx) return RK_NPU_ERR_PARAM;
    if (batch->count <= 0) return 0;
    const uint64_t cmd_bytes = uint64_t(batch->count) * RK3576_MM_FP16_OPS * sizeof(uint64_t);
    const uint64_t task_bytes = uint64_t(batch->count) * sizeof(rknpu_task);
    auto sync_view = [&](const rk_npu_mem& mem, uint64_t bytes) {
        rk_npu_mem view{};
        if (rk_npu_mem_view(&mem, 0, bytes, &view)) return RK_NPU_ERR_PARAM;
        return rk_npu_mem_sync(batch->ctx, &view, RK_NPU_SYNC_TO_DEVICE);
    };
    /* One core executes the whole task range as a PC chain.  RK3576's two
     * NPU cores share the CBUF staging datapath; two independent multi-task
     * streams in flight at once corrupt each other's output, and the vendor
     * RKNN runtime likewise submits core_mask=1 here.  Chain tasks with the
     * same PC trailers as write_chain, closing the tail at the last task. */
    if (!batch->synced) {
        if (batch->cmd.dma_addr > UINT32_MAX) return RK_NPU_ERR_PARAM;
        const uint32_t base = uint32_t(batch->cmd.dma_addr);
        const uint32_t body = RK3576_MM_FP16_OPS - 4;
        const uint32_t next_amount = uint32_t((body + 1) / 2 + 1);
        for (int t = 0; t < batch->count; ++t) {
            uint64_t* ops = static_cast<uint64_t*>(batch->cmd.vaddr) +
                            size_t(t) * RK3576_MM_FP16_OPS;
            if (t + 1 < batch->count) {
                const uint32_t next_addr = uint32_t(base +
                    uint64_t(t + 1) * RK3576_MM_FP16_OPS * sizeof(uint64_t));
                ops[RK3576_MM_FP16_OPS - 4] =
                    REGCMD(TARGET_PC, 0x0010u, next_addr & 0xFFFFFFF0u);
                ops[RK3576_MM_FP16_OPS - 3] =
                    REGCMD(TARGET_PC, REG_PC_REGISTER_AMOUNTS, next_amount);
            } else {
                ops[RK3576_MM_FP16_OPS - 4] = REGCMD(TARGET_NONE, 0x0000u, 0u);
                ops[RK3576_MM_FP16_OPS - 3] =
                    REGCMD(TARGET_PC, REG_PC_REGISTER_AMOUNTS, 0u);
            }
        }
        int rc = sync_view(batch->cmd, cmd_bytes);
        if (!rc) rc = sync_view(batch->task, task_bytes);
        if (rc) return rc;
        batch->synced = true;
    }
    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC | RKNPU_JOB_PINGPONG;
    job.timeout = 2000;
    job.task_number = uint32_t(batch->count);
    job.task_obj_addr = batch->task.obj_addr;
    job.iommu_domain_id = batch->domain->id;
    job.fence_fd = -1;
    job.core_mask = 1u;
    job.subcore_task[0] = {0u, uint32_t(batch->count)};
    if (ioctl(batch->ctx->fd, IOCTL_SUBMIT, &job) < 0) return RK_NPU_ERR_SUBMIT;
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3576_f16_gemm_batch_free(rk_npu_rk3576_f16_gemm_batch* batch) {
    delete batch;
}
