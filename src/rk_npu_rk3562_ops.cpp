#include "rk_npu_rk3562_ops.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/ioctl.h>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

namespace {

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

bool valid_shape(int rows, int cols, size_t element) {
    return rows > 0 && cols > 0 &&
           uint64_t(rows) * cols <= PTRDIFF_MAX / element;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

constexpr size_t ElementwiseTile = 16 * 32;
constexpr size_t ElementwiseBytes = ElementwiseTile * sizeof(uint16_t);
constexpr size_t ElementwiseBodyWords = 82;
constexpr size_t ElementwiseCommandWords = ElementwiseBodyWords + 4;
constexpr size_t ElementwiseCommandBytes = ElementwiseCommandWords * sizeof(uint64_t);
constexpr size_t ElementwiseChainTiles = 64;

struct ElementwiseBuffers {
    rk_npu_ctx* ctx;
    rk_npu_mem lhs{}, rhs{}, output{}, commands{}, task{};

    ~ElementwiseBuffers() {
        for (auto* mem : {&task, &commands, &output, &rhs, &lhs})
            if (mem->handle) rk_npu_mem_free(ctx, mem);
    }
};

int alloc_elementwise(rk_npu_iommu_domain* domain, ElementwiseBuffers& buffers, bool host, size_t tiles = 1) {
    if (host) {
        for (auto* mem : {&buffers.lhs, &buffers.rhs, &buffers.output}) {
            const int rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, mem);
            if (rc) return rc;
        }
    }
    const int rc = rk_npu_mem_alloc(domain, tiles * ElementwiseCommandBytes, RK_NPU_MEM_DATA_DEFAULT, &buffers.commands);
    if (rc) return rc;
    return rk_npu_mem_alloc(domain, tiles * sizeof(rknpu_task), RK_NPU_MEM_KERNEL_MAPPING, &buffers.task);
}

/* DPU LUT exponent for a [rows][cols] FP16 block, cols <= 128.
 *
 * Geometry and register values come from two on-board vendor captures:
 *   cols=21,  rows=84    (tsa_256_opt3.rknn, exSoftmax13)
 *   cols=128, rows=3584  (sdp_28x128x128x64.rknn, fused SDPA softmax)
 * Both compile the exponent into ONE tile task per block plus one 1110-word
 * setup task that loads the Q15 exponential table, so the formula is:
 *   0x401c = rows, 0x4020 = cols-1, 0x4024 = rows/cols - 1,
 *   0x4030 = (cols-1)<<16 | 1, 0x4034 = (rows/cols-1)<<16 | (cols-1),
 *   0x40b8 = rows, RDMA 0x500c = cols-1, 0x5010 = rows/cols-1,
 *   0x5014 = cols-1.
 * The carrier table covers [-16, 0] and produces approximately 32640*exp(x)+16. */
#include "rk_npu_rk3562_lut_packet.inc"

constexpr size_t LutSetupWords = 1110;
constexpr size_t LutPrefixWords = 1120;
constexpr size_t LutTileWords = 86;

static void emit_lut_tile(uint64_t* w, int rows, int cols, uint64_t in, uint64_t out) {
    auto d = [&](int i, unsigned r, unsigned x) { w[i] = E(T_DPU, r, x); };
    auto rd = [&](int i, unsigned a, unsigned x) { w[i] = E(T_RDMA, a, x); };
    const bool wide = cols == 128;
    const unsigned repeat = unsigned(wide ? rows / cols : rows) - 1u;
    const unsigned inner = wide ? unsigned(cols) - 1u : 0;
    const unsigned cm1 = unsigned(cols) - 1u;
    d(0, 0x4004, 0x00000030);
    rd(1, 0x5004, 0x00000030);
    d(2, 0x400c, 0x000001e5);
    d(3, 0x4010, 0x40000002);
    d(4, 0x4014, 0);
    d(5, 0x4018, uint32_t(out));
    d(6, 0x401c, unsigned(rows));
    d(7, 0x4020, inner);
    d(8, 0x4024, repeat);
    d(9, 0x4028, 0);
    d(10, 0x402c, cm1);
    d(11, 0x4030, (cm1 << 16) | 1u);
    d(12, 0x4034, (repeat << 16) | inner);
    d(13, 0x4038, 0x00000053);
    d(14, 0x403c, 0);
    d(15, 0x4040, 0);
    d(16, 0x4044, 0);
    d(17, 0x4048, 0x80000000);
    d(18, 0x404c, 0x7fffffff);
    d(19, 0x4050, 0x00000002);
    d(20, 0x4054, 0);
    d(21, 0x4058, 0x80000000);
    d(22, 0x405c, 0x7fffffff);
    d(23, 0x4060, 0x00020000);
    d(24, 0x4064, 0x80000000);
    d(25, 0x4068, uint32_t(rknpu2_matmul_open::bits::float_to_half(2040.f)) << 16);
    d(26, 0x406c, 0x80000000);
    d(27, 0x4070, 0x7fffffff);
    d(28, 0x4074, 0x80000000);
    d(29, 0x4078, 0x7fffffff);
    d(30, 0x407c, 0x01004140);
    d(31, 0x4080, 0);
    d(32, 0x4084, 0x00010001);
    d(33, 0x4088, 0x8000f000);
    d(34, 0x408c, 0x7fffffff);
    d(35, 0x4090, 0);
    d(36, 0x4094, 0);
    d(37, 0x4098, 0);
    d(38, 0x409c, 0);
    d(39, 0x40a0, 0);
    d(40, 0x40a4, 0x80000000);
    d(41, 0x40a8, 0x7fffffff);
    d(42, 0x40ac, 0);
    d(43, 0x40b0, 0x00010001);
    d(44, 0x40b4, 0);
    d(45, 0x40b8, unsigned(rows));
    d(46, 0x40bc, 0);
    d(47, 0x40c0, 0x00000002);
    d(48, 0x40c8, 0);
    d(49, 0x40cc, 0);
    d(50, 0x4100, 0);
    d(51, 0x4104, 0);
    d(52, 0x4108, 0x00000160);
    d(53, 0x410c, 0x00050500);
    d(54, 0x4110, 0xffff8080);
    d(55, 0x4114, 0xffffc040);
    d(56, 0x4118, 0xffffc040);
    d(57, 0x411c, 0x00000040);
    d(58, 0x4120, 0);
    d(59, 0x4124, 0);
    d(60, 0x4128, 0);
    d(61, 0x412c, 0);
    rd(62, 0x500c, inner);
    rd(63, 0x5010, repeat);
    rd(64, 0x5014, cm1);
    rd(65, 0x5018, uint32_t(in));
    rd(66, 0x501c, 0);
    rd(67, 0x5020, 0);
    rd(68, 0x5028, 0);
    rd(69, 0x502c, 0);
    rd(70, 0x5034, 0x00000001);
    rd(71, 0x5038, 0);
    rd(72, 0x5040, 0);
    rd(73, 0x5044, 0x00017849);
    rd(74, 0x5048, 0);
    rd(75, 0x504c, 0);
    rd(76, 0x5064, 0);
    rd(77, 0x506c, 0);
    rd(78, 0x5078, 0);
    rd(79, 0x507c, 0);
    w[80] = E(T_CORE, 0x8028, 0x0000000c);
    w[81] = E(T_CORE, 0x802c, 0xffffffff);
}

int prepare_lut_table(ElementwiseBuffers& buffers, int rows, int cols, uint64_t input,
                      uint64_t output, const uint16_t* table, int32_t offset,
                      uint16_t scale, const rk_npu_ctx* ctx, rk_npu_mem* task_mem) {
    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
    for (size_t i = 0; i < 82; ++i) {
        const auto& c = kLutExpConfig[i];
        uint64_t val = c[2];
        if (c[0] == 0x1001 && c[1] == 0x4018) val = uint32_t(output);
        if (c[0] == 0x2001 && c[1] == 0x5018) val = uint32_t(input);
        if (table && c[0] == 0x1001 && c[1] == 0x4110) val = uint32_t(offset);
        if (table && c[0] == 0x1001 && c[1] == 0x4068) val = uint32_t(scale) << 16;
        words[i] = E(c[0], c[1], val);
    }
    for (int bank = 0; bank < 2; ++bank) {
        words[82 + bank * 514] = E(T_DPU, 0x4100, unsigned(2 | bank) << 16);
        for (int i = 0; i < 513; ++i) {
            unsigned code;
            if (table) {
                code = table[size_t(bank) * 513 + i];
            } else {
                /* carrier exponential round(32640*exp(x))+16 over [-16, 0]. */
                const double x = -16. + bank * 8. + std::min(i, 510) * (8. / 510.);
                code = unsigned(int(std::nearbyint(std::exp(x) * 32640.)) + 16);
            }
            words[83 + bank * 514 + i] = E(T_DPU, 0x4104, code);
        }
    }
    words[LutSetupWords + 0] =
        E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(buffers.commands.dma_addr +
                                                LutPrefixWords * sizeof(uint64_t)));
    words[LutSetupWords + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, 42);
    words[LutSetupWords + 2] = E(0x0041, 0x0000, 0x00000000);
    words[LutSetupWords + 3] = E(0x0081, 0x0008, 0x00000018);
    uint64_t* w = words + LutPrefixWords;
    emit_lut_tile(w, rows, cols, input, output);
    w[82] = 0;
    w[83] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, 0);
    w[84] = E(0x0041, 0x0000, 0x00000000);
    w[85] = E(0x0081, 0x0008, 0x00000018);
    auto* tasks = static_cast<rknpu_task*>(task_mem->vaddr);
    std::memset(tasks, 0, 2 * sizeof(rknpu_task));
    for (int i = 0; i < 2; ++i) {
        tasks[i].op_idx = 1;
        tasks[i].enable_mask = 0x18;
        tasks[i].int_mask = 0x300;
        tasks[i].int_clear = 0x1ffff;
        tasks[i].regcfg_amount = i == 0 ? uint32_t(LutSetupWords) : 82;
        tasks[i].regcmd_addr = buffers.commands.dma_addr +
                               (i == 0 ? 0 : LutPrefixWords) * sizeof(uint64_t);
    }
    rk_npu_mem sync{};
    const int rc = rk_npu_mem_view(&buffers.commands, 0,
                                   (LutPrefixWords + LutTileWords) * sizeof(uint64_t),
                                   &sync);
    if (rc) return rc;
    if (rk_npu_mem_sync(const_cast<rk_npu_ctx*>(ctx), &sync, RK_NPU_SYNC_TO_DEVICE)) return RK_NPU_ERR_IO;
    (void)task_mem;
    return RK_NPU_OK;
}

int prepare_elementwise(ElementwiseBuffers& buffers, bool multiply,
                        uint64_t lhs, uint64_t rhs, uint64_t output, size_t tiles = 1) {
    // Standalone 1x16x32 FP16 surface, with both operands supplied by RDMA.
    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
    auto* tasks = static_cast<rknpu_task*>(buffers.task.vaddr);
    for (size_t tile = 0; tile < tiles; ++tile) {
        const size_t offset = tile * ElementwiseBytes;
        const uint64_t next = tile + 1 < tiles
            ? buffers.commands.dma_addr + (tile + 1) * ElementwiseCommandBytes
            : 0;
        const uint64_t commands[] = {
            E(0x1001, 0x4004, 0x0000000e),
            E(0x2001, 0x5004, 0x0000000e),
            E(0x1001, 0x400c, 0x000001e5),
            E(0x1001, 0x4010, 0x40000002),
            E(0x1001, 0x4014, 0x00000000),
            E(0x1001, 0x4018, uint32_t(output + offset)),
            E(0x1001, 0x401c, 0x00000010),
            E(0x1001, 0x4020, 0x00000000),
            E(0x1001, 0x4024, 0x0000000f),
            E(0x1001, 0x4028, 0x00000000),
            E(0x1001, 0x402c, 0x0000001f),
            E(0x1001, 0x4030, 0x001f0001),
            E(0x1001, 0x4034, 0x000f0000),
            E(0x1001, 0x4038, 0x00000053),
            E(0x1001, 0x403c, 0x00000000),
            E(0x1001, 0x4040, 0x00000000),
            E(0x1001, 0x4044, 0x00000000),
            E(0x1001, 0x4048, 0x80000000),
            E(0x1001, 0x404c, 0x7fffffff),
            E(0x1001, 0x4050, 0x00000002),
            E(0x1001, 0x4054, 0x00000000),
            E(0x1001, 0x4058, 0x80000000),
            E(0x1001, 0x405c, 0x7fffffff),
            E(0x1001, 0x4060, 0x00000013),
            E(0x1001, 0x4064, 0x00000000),
            E(0x1001, 0x4068, 0x00000000),
            E(0x1001, 0x406c, 0x80000000),
            E(0x1001, 0x4070, 0x7fffffff),
            E(0x1001, 0x4074, 0x80000000),
            E(0x1001, 0x4078, 0x7fffffff),
            E(0x1001, 0x407c, multiply ? 0x01004194 : 0x0002c0c0),
            E(0x1001, 0x4080, 0x00000000),
            E(0x1001, 0x4084, 0x00000001),
            E(0x1001, 0x4088, 0x80000000),
            E(0x1001, 0x408c, 0x7fffffff),
            E(0x1001, 0x4090, 0x00000000),
            E(0x1001, 0x4094, 0x00000000),
            E(0x1001, 0x4098, 0x00000000),
            E(0x1001, 0x409c, 0x00000000),
            E(0x1001, 0x40a0, 0x00000000),
            E(0x1001, 0x40a4, 0x80000000),
            E(0x1001, 0x40a8, 0x7fffffff),
            E(0x1001, 0x40ac, 0x00000000),
            E(0x1001, 0x40b0, 0x00010001),
            E(0x1001, 0x40b4, 0x00000000),
            E(0x1001, 0x40b8, 0x00000010),
            E(0x1001, 0x40bc, 0x00000000),
            E(0x1001, 0x40c0, 0x00000002),
            E(0x1001, 0x40c8, 0x00000000),
            E(0x1001, 0x40cc, 0x00000000),
            E(0x1001, 0x4100, 0x00000000),
            E(0x1001, 0x4104, 0x00000000),
            E(0x1001, 0x4108, 0x00000000),
            E(0x1001, 0x410c, 0x00000000),
            E(0x1001, 0x4110, 0x00000000),
            E(0x1001, 0x4114, 0x00000000),
            E(0x1001, 0x4118, 0x00000000),
            E(0x1001, 0x411c, 0x00000000),
            E(0x1001, 0x4120, 0x00000000),
            E(0x1001, 0x4124, 0x00000000),
            E(0x1001, 0x4128, 0x00000000),
            E(0x1001, 0x412c, 0x00000000),
            E(0x2001, 0x500c, 0x00000000),
            E(0x2001, 0x5010, 0x0000000f),
            E(0x2001, 0x5014, 0x0000001f),
            E(0x2001, 0x5018, uint32_t(lhs + offset)),
            E(0x2001, 0x501c, 0x00000000),
            E(0x2001, 0x5020, 0x00000000),
            E(0x2001, 0x5028, 0x00000000),
            E(0x2001, 0x502c, 0x00000000),
            E(0x2001, 0x5034, 0x40000008),
            E(0x2001, 0x5038, uint32_t(rhs + offset)),
            E(0x2001, 0x5040, 0x00000010),
            E(0x2001, 0x5044, 0x00017849),
            E(0x2001, 0x5048, 0x00000000),
            E(0x2001, 0x504c, 0x00000000),
            E(0x2001, 0x5064, 0x00000000),
            E(0x2001, 0x506c, 0x00000000),
            E(0x2001, 0x5078, 0x00000000),
            E(0x2001, 0x507c, 0x00000000),
            E(0x0401, 0x8028, 0x0000000c),
            E(0x0401, 0x802c, 0xffffffff),
            next ? E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(next)) : E(T_NOP, 0, 0),
            E(T_PC_REG, R_PC_REGISTER_AMOUNTS, next ? (ElementwiseBodyWords + 1) / 2 + 1 : 0),
            E(0x0041, 0x0000, 0x00000000),
            E(0x0081, 0x0008, 0x00000018),
        };
        static_assert(sizeof(commands) == ElementwiseCommandBytes);
        std::memcpy(words + tile * ElementwiseCommandWords, commands, sizeof(commands));
        auto& task = tasks[tile];
        task = {};
        task.op_idx = 2;
        task.enable_mask = 0x18;
        task.int_mask = 0x300;
        task.int_clear = 0x1ffff;
        task.regcmd_addr = buffers.commands.dma_addr + tile * ElementwiseCommandBytes;
        task.regcfg_amount = ElementwiseBodyWords;
    }
    rk_npu_mem active{};
    const int rc = rk_npu_mem_view(&buffers.commands, 0, tiles * ElementwiseCommandBytes, &active);
    return rc ? rc : rk_npu_mem_sync(buffers.ctx, &active, RK_NPU_SYNC_TO_DEVICE);
}

uint16_t elementwise_cpu(uint16_t a, uint16_t b, bool multiply) {
    const float x = half_to_float(a), y = half_to_float(b);
    return float_to_half(multiply ? x * y : x + y);
}

int elementwise(rk_npu_iommu_domain* domain, int count, const uint16_t* a,
                const uint16_t* b, uint16_t* c, bool multiply) {
    if (!valid_shape(1, count, sizeof(*a)) || !a || !b || !c) return RK_NPU_ERR_PARAM;
    size_t pos = 0;
    if (domain && domain->id == 0 && size_t(count) > ElementwiseTile) {
        ElementwiseBuffers buffers{domain->ctx};
        int rc = alloc_elementwise(domain, buffers, true);
        if (!rc) rc = prepare_elementwise(buffers, multiply, buffers.lhs.dma_addr,
                                          buffers.rhs.dma_addr, buffers.output.dma_addr);
        for (; rc == RK_NPU_OK && size_t(count) - pos >= ElementwiseTile; pos += ElementwiseTile) {
            std::memcpy(buffers.lhs.vaddr, a + pos, ElementwiseBytes);
            std::memcpy(buffers.rhs.vaddr, b + pos, ElementwiseBytes);
            rc = rk_npu_mem_sync(buffers.ctx, &buffers.lhs, RK_NPU_SYNC_TO_DEVICE);
            if (!rc) rc = rk_npu_mem_sync(buffers.ctx, &buffers.rhs, RK_NPU_SYNC_TO_DEVICE);
            if (!rc) rc = rknpu2_matmul_open::detail::do_submit(
                buffers.ctx->fd, buffers.task.obj_addr, 1, domain->id, 6000, true);
            if (!rc) rc = rk_npu_mem_sync(buffers.ctx, &buffers.output, RK_NPU_SYNC_FROM_DEVICE);
            if (rc) break;
            const auto* output = static_cast<const uint16_t*>(buffers.output.vaddr);
            for (size_t i = 0; i < ElementwiseTile; ++i) {
                const uint16_t x = a[pos + i], y = b[pos + i], result = output[i];
                // Match host NaN propagation and signed-zero rounding.
                c[pos + i] = ((x & 0x7c00) == 0x7c00 || (y & 0x7c00) == 0x7c00 ||
                              (result & 0x7fff) == 0) ? elementwise_cpu(x, y, multiply) : result;
            }
        }
    }
    for (; pos < size_t(count); ++pos) c[pos] = elementwise_cpu(a[pos], b[pos], multiply);
    return RK_NPU_OK;
}

}  // namespace

extern "C" int rk_npu_rk3562_add_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, const uint16_t* b,
    uint16_t* c) {
    return elementwise(domain, count, a, b, c, false);
}

extern "C" int rk_npu_rk3562_mul_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, const uint16_t* b,
    uint16_t* c) {
    return elementwise(domain, count, a, b, c, true);
}

extern "C" int rk_npu_rk3562_elementwise_f16_device(
    rk_npu_iommu_domain* domain, int count, rk_npu_fuse_op op,
    const rk_npu_mem* a, const rk_npu_mem* b, const rk_npu_mem* c) {
    if (!domain || !domain->ctx || !a || !b || !c || count <= 0 ||
        size_t(count) % ElementwiseTile || (op != RK_NPU_FUSE_ADD && op != RK_NPU_FUSE_MUL))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    const uint64_t bytes = uint64_t(count) * sizeof(uint16_t);
    for (const auto* mem : {a, b, c}) {
        if (!mem->handle || mem->ctx_id != domain->ctx->id || !mem->dma_addr ||
            mem->dma_addr % 16 || mem->dma_addr > UINT32_MAX ||
            bytes > (UINT64_C(1) << 32) - mem->dma_addr) return RK_NPU_ERR_PARAM;
        if (mem->iommu_domain_id != domain->id) return RK_NPU_ERR_DOMAIN;
        if (mem->size < bytes) return RK_NPU_ERR_NOMEM;
    }
    for (const auto* input : {a, b}) {
        if (c->dma_addr < input->dma_addr + bytes && input->dma_addr < c->dma_addr + bytes)
            return RK_NPU_ERR_PARAM;
    }

    ElementwiseBuffers buffers{domain->ctx};
    const size_t chain_tiles = std::min<uint64_t>(bytes / ElementwiseBytes, ElementwiseChainTiles);
    const uint64_t chain_bytes = chain_tiles * ElementwiseBytes;
    int rc = alloc_elementwise(domain, buffers, false, chain_tiles);
    for (uint64_t offset = 0; !rc && offset < bytes; offset += chain_bytes) {
        const size_t tiles = std::min(chain_bytes, bytes - offset) / ElementwiseBytes;
        rc = prepare_elementwise(buffers, op == RK_NPU_FUSE_MUL,
                                 a->dma_addr + offset, b->dma_addr + offset, c->dma_addr + offset, tiles);
        if (!rc) rc = rknpu2_matmul_open::detail::do_submit(
            buffers.ctx->fd, buffers.task.obj_addr, int(tiles), domain->id, 6000, true);
    }
    return rc;
}

extern "C" int rk_npu_rk3562_scale_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, float scale,
    uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !c || !std::isfinite(scale)) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i)
        c[i] = float_to_half(half_to_float(a[i]) * scale);
    return RK_NPU_OK;
}

static int lut_device_run(rk_npu_iommu_domain* domain, int rows, int cols,
                          const rk_npu_mem* a, const rk_npu_mem* c,
                          const uint16_t* table, int32_t offset, uint16_t scale) try {
    if (!domain || !a || !c ||
        !((rows == 16 && cols == 32) || (rows == 3584 && cols == 128)))
        return RK_NPU_ERR_PARAM;
    if (a->iommu_domain_id != domain->id || c->iommu_domain_id != domain->id)
        return RK_NPU_ERR_DOMAIN;
    const size_t bytes = size_t(rows) * size_t(cols) * 2;
    if (a->size < bytes || c->size < bytes || a->dma_addr > UINT32_MAX ||
        c->dma_addr > UINT32_MAX || a->size - 1 > UINT32_MAX - a->dma_addr ||
        c->size - 1 > UINT32_MAX - c->dma_addr)
        return RK_NPU_ERR_PARAM;
    const size_t command_words = LutPrefixWords + LutTileWords;
    ElementwiseBuffers buffers{domain->ctx};
    int step = rk_npu_mem_alloc(domain, command_words * sizeof(uint64_t),
                                RK_NPU_MEM_DATA_DEFAULT, &buffers.commands);
    if (step) { std::fprintf(stderr, "lut cmd alloc rc=%d\n", step); return RK_NPU_ERR_NOMEM; }
    step = rk_npu_mem_alloc(domain, 2 * sizeof(rknpu_task),
                            RK_NPU_MEM_KERNEL_MAPPING, &buffers.task);
    if (step) { std::fprintf(stderr, "lut task alloc rc=%d\n", step); return RK_NPU_ERR_NOMEM; }
    const int prepared = prepare_lut_table(buffers, rows, cols, a->dma_addr, c->dma_addr,
                                           table, offset, scale, domain->ctx, &buffers.task);
    if (prepared) { std::fprintf(stderr, "lut prepare rc=%d\n", prepared); return prepared; }
    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC;
    job.timeout = 500;
    job.task_number = 2;
    job.task_obj_addr = buffers.task.obj_addr;
    job.subcore_task[0] = {0, 2};
    job.fence_fd = -1;
    if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) {
        std::fprintf(stderr, "lut submit ioctl failed\n");
        return RK_NPU_ERR_SUBMIT;
    }
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_lut_exp_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols, const rk_npu_mem* a,
    const rk_npu_mem* c) {
    return lut_device_run(domain, rows, cols, a, c, nullptr, 0, 0);
}

extern "C" int rk_npu_rk3562_lut_exp_f16_chain(
    rk_npu_iommu_domain* domain, int count, const rk_npu_mem* a,
    const rk_npu_mem* c) try {
    if (!domain || !domain->ctx || !a || !c || count <= 0 || count % 512 ||
        count / 512 > 4094) return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    const uint64_t bytes = uint64_t(count) * sizeof(uint16_t);
    for (const auto* mem : {a, c}) {
        if (!mem->handle || mem->ctx_id != domain->ctx->id || !mem->dma_addr ||
            mem->dma_addr % 16 || mem->dma_addr > UINT32_MAX ||
            bytes > (UINT64_C(1) << 32) - mem->dma_addr || mem->size < bytes)
            return RK_NPU_ERR_PARAM;
        if (mem->iommu_domain_id != domain->id) return RK_NPU_ERR_DOMAIN;
    }
    if (a->dma_addr < c->dma_addr + bytes && c->dma_addr < a->dma_addr + bytes)
        return RK_NPU_ERR_PARAM;
    const int tiles = count / 512;
    ElementwiseBuffers buffers{domain->ctx};
    const size_t words = LutPrefixWords + size_t(tiles) * LutTileWords;
    int rc = rk_npu_mem_alloc(domain, words * sizeof(uint64_t),
                             RK_NPU_MEM_DATA_DEFAULT, &buffers.commands);
    if (!rc) rc = rk_npu_mem_alloc(domain, size_t(tiles + 1) * sizeof(rknpu_task),
                                  RK_NPU_MEM_KERNEL_MAPPING, &buffers.task);
    if (rc) return rc;
    rc = prepare_lut_table(buffers, 16, 32, a->dma_addr, c->dma_addr,
                           nullptr, 0, 0, domain->ctx, &buffers.task);
    if (rc) return rc;
    auto* commands = static_cast<uint64_t*>(buffers.commands.vaddr);
    auto* tasks = static_cast<rknpu_task*>(buffers.task.vaddr);
    std::memset(tasks + 1, 0, size_t(tiles) * sizeof(rknpu_task));
    for (int i = 0; i < tiles; ++i) {
        auto* body = commands + LutPrefixWords + size_t(i) * LutTileWords;
        emit_lut_tile(body, 16, 32, a->dma_addr + size_t(i) * 1024,
                       c->dma_addr + size_t(i) * 1024);
        const bool next = i + 1 < tiles;
        body[82] = next ? E(T_PC_REG, R_PC_BASE_ADDRESS,
            uint32_t(buffers.commands.dma_addr +
                (LutPrefixWords + size_t(i + 1) * LutTileWords) * sizeof(uint64_t))) : 0;
        body[83] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, next ? 42 : 0);
        body[84] = E(0x0041, 0x0000, 0);
        body[85] = E(0x0081, 0x0008, 0x18);
        tasks[i + 1].op_idx = 1;
        tasks[i + 1].enable_mask = 0x18;
        tasks[i + 1].int_mask = 0x300;
        tasks[i + 1].int_clear = 0x1ffff;
        tasks[i + 1].regcfg_amount = 82;
        tasks[i + 1].regcmd_addr = buffers.commands.dma_addr +
            (LutPrefixWords + size_t(i) * LutTileWords) * sizeof(uint64_t);
    }
    rc = rk_npu_mem_sync(domain->ctx, &buffers.commands, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC;
    job.timeout = 500;
    job.task_number = tiles + 1;
    job.task_obj_addr = buffers.task.obj_addr;
    job.subcore_task[0] = {0, uint32_t(tiles + 1)};
    job.fence_fd = -1;
    return ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0 ? RK_NPU_ERR_SUBMIT : RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_lut_table_f16_device(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* table,
    int32_t offset, uint16_t scale, const rk_npu_mem* a, const rk_npu_mem* c) {
    if (!table) return RK_NPU_ERR_PARAM;
    return lut_device_run(domain, rows, cols, a, c, table, offset, scale);
}

namespace {

void build_sigmoid_table(uint16_t* table) {
    for (int i = 0; i < 2 * 513; ++i) {
        const int bank = i / 513;
        const int entry = i % 513;
        const int logical = bank == 0 ? entry : 510 + entry;
        const int j = std::min(logical, 1020);
        const float x = (float(j) * 32.0f - 32640.0f) / 2040.0f;
        const float y = 1.0f / (1.0f + std::exp(-x));
        table[i] = uint16_t(std::nearbyint(y * 32767.0f));
    }
}

void build_mask_table(uint16_t* table) {
    for (int i = 0; i < 2 * 513; ++i) {
        const int bank = i / 513;
        const int entry = i % 513;
        const int logical = bank == 0 ? entry : 510 + entry;
        const int j = std::min(logical, 1020);
        const float x = (float(j) * 32.0f - 32640.0f) / 2040.0f;
        table[i] = uint16_t(x < 0.0f ? 32767 : 0);
    }
}

int copy_lut_bodies(rk_npu_iommu_domain* domain, const uint16_t* table,
                    uint64_t input, uint64_t output,
                    std::vector<uint64_t>& setup, std::vector<uint64_t>& tile) {
    ElementwiseBuffers b{domain->ctx};
    int rc = rk_npu_mem_alloc(domain, (LutPrefixWords + LutTileWords) * sizeof(uint64_t),
                              RK_NPU_MEM_DATA_DEFAULT, &b.commands);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, 2 * sizeof(rknpu_task),
                              RK_NPU_MEM_KERNEL_MAPPING, &b.task);
    if (rc == RK_NPU_OK)
        rc = prepare_lut_table(b, 16, 32, input, output, table, 0, 0,
                               domain->ctx, &b.task);
    if (rc == RK_NPU_OK) {
        auto* words = static_cast<uint64_t*>(b.commands.vaddr);
        setup.assign(words, words + LutSetupWords);
        tile.assign(words + LutPrefixWords, words + LutPrefixWords + 82);
    }
    return rc;
}

int copy_ew_body(rk_npu_iommu_domain* domain, bool multiply, uint64_t lhs,
                 uint64_t rhs, uint64_t output, std::vector<uint64_t>& body) {
    ElementwiseBuffers b{domain->ctx};
    int rc = rk_npu_mem_alloc(domain, ElementwiseCommandBytes,
                              RK_NPU_MEM_DATA_DEFAULT, &b.commands);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, sizeof(rknpu_task),
                              RK_NPU_MEM_KERNEL_MAPPING, &b.task);
    if (rc == RK_NPU_OK)
        rc = prepare_elementwise(b, multiply, lhs, rhs, output);
    if (rc == RK_NPU_OK)
        body.assign(static_cast<uint64_t*>(b.commands.vaddr),
                    static_cast<uint64_t*>(b.commands.vaddr) + ElementwiseBodyWords);
    return rc;
}

}  // namespace

extern "C" int rk_npu_rk3562_sigmoid_f16_device(
    rk_npu_iommu_domain* domain, int count, const rk_npu_mem* a,
    const rk_npu_mem* c) try {
    if (!domain || !a || !c || count <= 0 || count % int(ElementwiseTile) != 0)
        return RK_NPU_ERR_PARAM;
    const size_t bytes = size_t(count) * sizeof(uint16_t);
    if (a->size < bytes || c->size < bytes || a->iommu_domain_id != domain->id ||
        c->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;

    const int tiles = count / int(ElementwiseTile);
    if (tiles != 1) return RK_NPU_ERR_PARAM;  /* first cut: one 16x32 tile */
    rk_npu_mem scratch[11]{};
    for (auto& m : scratch) {
        const int rc = rk_npu_mem_alloc(domain, ElementwiseBytes,
                                        RK_NPU_MEM_DATA_DEFAULT, &m);
        if (rc) {
            for (auto& q : scratch)
                if (q.handle) rk_npu_mem_free(domain->ctx, &q);
            return rc;
        }
    }
    rk_npu_mem cneg{}, cone{}, cinv{};
    int rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &cneg);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &cone);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &cinv);
    if (rc == RK_NPU_OK) {
        for (int i = 0; i < int(ElementwiseTile); ++i) {
            static_cast<uint16_t*>(cneg.vaddr)[i] = float_to_half(-1.0f);
            static_cast<uint16_t*>(cone.vaddr)[i] = float_to_half(1.0f);
            static_cast<uint16_t*>(cinv.vaddr)[i] = float_to_half(1.0f / 32768.0f);
        }
        rc = rk_npu_mem_sync(domain->ctx, &cneg, RK_NPU_SYNC_TO_DEVICE);
        if (rc == RK_NPU_OK) rc = rk_npu_mem_sync(domain->ctx, &cone, RK_NPU_SYNC_TO_DEVICE);
        if (rc == RK_NPU_OK) rc = rk_npu_mem_sync(domain->ctx, &cinv, RK_NPU_SYNC_TO_DEVICE);
    }
    rk_npu_mem& neg = scratch[0];
    rk_npu_mem& sneg = scratch[1];
    rk_npu_mem& spos = scratch[2];
    rk_npu_mem& mask = scratch[3];
    rk_npu_mem& sneg_n = scratch[4];
    rk_npu_mem& spos_n = scratch[5];
    rk_npu_mem& mask_n = scratch[6];
    rk_npu_mem& sum = scratch[7];
    rk_npu_mem& t1 = scratch[8];
    rk_npu_mem& t2 = scratch[9];
    rk_npu_mem& tmp = scratch[10];

    std::vector<std::vector<uint64_t>> bodies;
    std::vector<int> op_idx;
    uint16_t sig_table[2 * 513], mask_table[2 * 513];
    build_sigmoid_table(sig_table);
    build_mask_table(mask_table);
    auto add_ew = [&](bool mul, const rk_npu_mem& lhs, const rk_npu_mem& rhs,
                      const rk_npu_mem& out) {
        bodies.emplace_back();
        if (rc == RK_NPU_OK)
            rc = copy_ew_body(domain, mul, lhs.dma_addr, rhs.dma_addr, out.dma_addr,
                              bodies.back());
        op_idx.push_back(2);
    };
    auto add_lut = [&](const uint16_t* table, uint64_t in, uint64_t out) {
        std::vector<uint64_t> setup, tile;
        if (rc == RK_NPU_OK)
            rc = copy_lut_bodies(domain, table, in, out, setup, tile);
        bodies.push_back(std::move(setup));
        op_idx.push_back(1);
        bodies.push_back(std::move(tile));
        op_idx.push_back(1);
    };

    add_ew(true, *a, cneg, neg);
    add_lut(sig_table, a->dma_addr, sneg.dma_addr);
    add_lut(sig_table, neg.dma_addr, spos.dma_addr);
    add_lut(mask_table, neg.dma_addr, mask.dma_addr);
    add_ew(true, sneg, cinv, sneg_n);
    add_ew(true, spos, cinv, spos_n);
    add_ew(true, mask, cinv, mask_n);
    add_ew(false, spos_n, sneg_n, sum);
    add_ew(true, sum, cneg, t1);
    add_ew(false, t1, cone, t2);
    add_ew(true, t2, mask_n, tmp);
    add_ew(false, sneg_n, tmp, *c);
    if (!rc && bodies.size() == op_idx.size()) {
        int words = 0;
        std::vector<int> bases;
        for (auto& b : bodies) {
            bases.push_back(words);
            words += int((b.size() + 4 + 1) & ~size_t(1));
        }
        rk_npu_mem commands{}, tasks{};
        rc = rk_npu_mem_alloc(domain, size_t(words) * sizeof(uint64_t),
                              RK_NPU_MEM_DATA_DEFAULT, &commands);
        if (rc == RK_NPU_OK)
            rc = rk_npu_mem_alloc(domain, bodies.size() * sizeof(rknpu_task),
                                  RK_NPU_MEM_KERNEL_MAPPING, &tasks);
        if (rc == RK_NPU_OK) {
            auto* cmd = static_cast<uint64_t*>(commands.vaddr);
            auto* tk = static_cast<rknpu_task*>(tasks.vaddr);
            std::memset(tk, 0, bodies.size() * sizeof(rknpu_task));
            rknpu2_matmul_open::detail::write_chain(
                cmd, tk, commands.dma_addr, bodies, bases, {0x18u, 1u, 0x18u});
            for (size_t i = 0; i < bodies.size(); ++i) {
                tk[i].op_idx = op_idx[i];
                tk[i].int_mask = 0x300;
                tk[i].int_clear = 0x1ffff;
            }
            rc = rk_npu_mem_sync(domain->ctx, &commands, RK_NPU_SYNC_TO_DEVICE);
            if (rc == RK_NPU_OK) {
                rknpu_submit job{};
                job.flags = RKNPU_JOB_PC;
                job.timeout = 500;
                job.task_number = int(bodies.size());
                job.task_obj_addr = tasks.obj_addr;
                job.subcore_task[0] = {0u, uint32_t(bodies.size())};
                job.fence_fd = -1;
                if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) rc = RK_NPU_ERR_SUBMIT;
            }
        }
        if (tasks.handle) rk_npu_mem_free(domain->ctx, &tasks);
        if (commands.handle) rk_npu_mem_free(domain->ctx, &commands);
    }
    for (auto& m : scratch)
        if (m.handle) rk_npu_mem_free(domain->ctx, &m);
    for (auto* m : {&cneg, &cone, &cinv})
        if (m->handle) rk_npu_mem_free(domain->ctx, m);
    return rc;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

struct rk_npu_rk3562_sigmoid_op {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_mem a{}, c{};
    rk_npu_mem scratch[11]{};
    rk_npu_mem cneg{}, cone{}, cinv{};
    rk_npu_mem commands{}, tasks{};
    int task_count = 0;
};

extern "C" rk_npu_rk3562_sigmoid_op* rk_npu_rk3562_sigmoid_op_create(
    rk_npu_iommu_domain* domain, int count, const rk_npu_mem* a,
    const rk_npu_mem* c) try {
    if (!domain || !a || !c || count != int(ElementwiseTile))
        return nullptr;
    const size_t bytes = size_t(count) * sizeof(uint16_t);
    if (a->size < bytes || c->size < bytes || a->iommu_domain_id != domain->id ||
        c->iommu_domain_id != domain->id)
        return nullptr;
    auto* op = new (std::nothrow) rk_npu_rk3562_sigmoid_op();
    if (!op) return nullptr;
    op->domain = domain;
    op->a = *a;
    op->c = *c;
    int rc = RK_NPU_OK;
    for (auto& m : op->scratch) {
        rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &m);
        if (rc) { rk_npu_rk3562_sigmoid_op_free(op); return nullptr; }
    }
    rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &op->cneg);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &op->cone);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &op->cinv);
    if (rc) { rk_npu_rk3562_sigmoid_op_free(op); return nullptr; }
    for (int i = 0; i < int(ElementwiseTile); ++i) {
        static_cast<uint16_t*>(op->cneg.vaddr)[i] = float_to_half(-1.0f);
        static_cast<uint16_t*>(op->cone.vaddr)[i] = float_to_half(1.0f);
        static_cast<uint16_t*>(op->cinv.vaddr)[i] = float_to_half(1.0f / 32768.0f);
    }
    if (rk_npu_mem_sync(domain->ctx, &op->cneg, RK_NPU_SYNC_TO_DEVICE) ||
        rk_npu_mem_sync(domain->ctx, &op->cone, RK_NPU_SYNC_TO_DEVICE) ||
        rk_npu_mem_sync(domain->ctx, &op->cinv, RK_NPU_SYNC_TO_DEVICE)) {
        rk_npu_rk3562_sigmoid_op_free(op);
        return nullptr;
    }
    rk_npu_mem& neg = op->scratch[0];
    rk_npu_mem& sneg = op->scratch[1];
    rk_npu_mem& spos = op->scratch[2];
    rk_npu_mem& mask = op->scratch[3];
    rk_npu_mem& sneg_n = op->scratch[4];
    rk_npu_mem& spos_n = op->scratch[5];
    rk_npu_mem& mask_n = op->scratch[6];
    rk_npu_mem& sum = op->scratch[7];
    rk_npu_mem& t1 = op->scratch[8];
    rk_npu_mem& t2 = op->scratch[9];
    rk_npu_mem& tmp = op->scratch[10];

    std::vector<std::vector<uint64_t>> bodies;
    std::vector<int> op_idx;
    uint16_t sig_table[2 * 513], mask_table[2 * 513];
    build_sigmoid_table(sig_table);
    build_mask_table(mask_table);
    auto add_ew = [&](bool mul, const rk_npu_mem& lhs, const rk_npu_mem& rhs,
                      const rk_npu_mem& out) {
        bodies.emplace_back();
        if (rc == RK_NPU_OK)
            rc = copy_ew_body(domain, mul, lhs.dma_addr, rhs.dma_addr, out.dma_addr,
                              bodies.back());
        op_idx.push_back(2);
    };
    auto add_lut = [&](const uint16_t* table, uint64_t in, uint64_t out) {
        std::vector<uint64_t> setup, tile;
        if (rc == RK_NPU_OK)
            rc = copy_lut_bodies(domain, table, in, out, setup, tile);
        bodies.push_back(std::move(setup));
        op_idx.push_back(1);
        bodies.push_back(std::move(tile));
        op_idx.push_back(1);
    };
    add_ew(true, op->a, op->cneg, neg);
    add_lut(sig_table, op->a.dma_addr, sneg.dma_addr);
    add_lut(sig_table, neg.dma_addr, spos.dma_addr);
    add_lut(mask_table, neg.dma_addr, mask.dma_addr);
    add_ew(true, sneg, op->cinv, sneg_n);
    add_ew(true, spos, op->cinv, spos_n);
    add_ew(true, mask, op->cinv, mask_n);
    add_ew(false, spos_n, sneg_n, sum);
    add_ew(true, sum, op->cneg, t1);
    add_ew(false, t1, op->cone, t2);
    add_ew(true, t2, mask_n, tmp);
    add_ew(false, sneg_n, tmp, op->c);
    if (rc || bodies.size() != op_idx.size()) {
        rk_npu_rk3562_sigmoid_op_free(op);
        return nullptr;
    }
    int words = 0;
    std::vector<int> bases;
    for (auto& b : bodies) {
        bases.push_back(words);
        words += int((b.size() + 4 + 1) & ~size_t(1));
    }
    rc = rk_npu_mem_alloc(domain, size_t(words) * sizeof(uint64_t),
                          RK_NPU_MEM_DATA_DEFAULT, &op->commands);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, bodies.size() * sizeof(rknpu_task),
                              RK_NPU_MEM_KERNEL_MAPPING, &op->tasks);
    if (rc) { rk_npu_rk3562_sigmoid_op_free(op); return nullptr; }
    auto* cmd = static_cast<uint64_t*>(op->commands.vaddr);
    auto* tk = static_cast<rknpu_task*>(op->tasks.vaddr);
    std::memset(tk, 0, bodies.size() * sizeof(rknpu_task));
    rknpu2_matmul_open::detail::write_chain(
        cmd, tk, op->commands.dma_addr, bodies, bases, {0x18u, 1u, 0x18u});
    for (size_t i = 0; i < bodies.size(); ++i) {
        tk[i].op_idx = op_idx[i];
        tk[i].int_mask = 0x300;
        tk[i].int_clear = 0x1ffff;
    }
    if (rk_npu_mem_sync(domain->ctx, &op->commands, RK_NPU_SYNC_TO_DEVICE)) {
        rk_npu_rk3562_sigmoid_op_free(op);
        return nullptr;
    }
    op->task_count = int(bodies.size());
    return op;
} catch (const std::bad_alloc&) {
    return nullptr;
}

extern "C" int rk_npu_rk3562_sigmoid_op_run(rk_npu_rk3562_sigmoid_op* op) {
    if (!op || !op->domain || !op->tasks.obj_addr) return RK_NPU_ERR_PARAM;
    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC;
    job.timeout = 500;
    job.task_number = op->task_count;
    job.task_obj_addr = op->tasks.obj_addr;
    job.subcore_task[0] = {0u, uint32_t(op->task_count)};
    job.fence_fd = -1;
    if (ioctl(op->domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) return RK_NPU_ERR_SUBMIT;
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3562_sigmoid_op_free(rk_npu_rk3562_sigmoid_op* op) {
    if (!op) return;
    if (op->domain) {
        for (auto& m : op->scratch)
            if (m.handle) rk_npu_mem_free(op->domain->ctx, &m);
        for (auto* m : {&op->cneg, &op->cone, &op->cinv})
            if (m->handle) rk_npu_mem_free(op->domain->ctx, m);
        if (op->tasks.handle) rk_npu_mem_free(op->domain->ctx, &op->tasks);
        if (op->commands.handle) rk_npu_mem_free(op->domain->ctx, &op->commands);
    }
    delete op;
}

struct SigmoidBodies {
    rk_npu_mem scratch[11]{};
    rk_npu_mem cneg{}, cone{}, cinv{};
};

static int build_sigmoid_bodies(rk_npu_iommu_domain* domain, uint64_t a_addr,
                                uint64_t c_addr, SigmoidBodies& sb,
                                std::vector<std::vector<uint64_t>>& bodies,
                                std::vector<int>& op_idx) {
    int rc = RK_NPU_OK;
    for (auto& m : sb.scratch) {
        rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &m);
        if (rc) return rc;
    }
    rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &sb.cneg);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &sb.cone);
    if (rc == RK_NPU_OK) rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &sb.cinv);
    if (rc) return rc;
    for (int i = 0; i < int(ElementwiseTile); ++i) {
        static_cast<uint16_t*>(sb.cneg.vaddr)[i] = float_to_half(-1.0f);
        static_cast<uint16_t*>(sb.cone.vaddr)[i] = float_to_half(1.0f);
        static_cast<uint16_t*>(sb.cinv.vaddr)[i] = float_to_half(1.0f / 32768.0f);
    }
    if (rk_npu_mem_sync(domain->ctx, &sb.cneg, RK_NPU_SYNC_TO_DEVICE) ||
        rk_npu_mem_sync(domain->ctx, &sb.cone, RK_NPU_SYNC_TO_DEVICE) ||
        rk_npu_mem_sync(domain->ctx, &sb.cinv, RK_NPU_SYNC_TO_DEVICE))
        return RK_NPU_ERR_IO;
    rk_npu_mem& neg = sb.scratch[0];
    rk_npu_mem& sneg = sb.scratch[1];
    rk_npu_mem& spos = sb.scratch[2];
    rk_npu_mem& mask = sb.scratch[3];
    rk_npu_mem& sneg_n = sb.scratch[4];
    rk_npu_mem& spos_n = sb.scratch[5];
    rk_npu_mem& mask_n = sb.scratch[6];
    rk_npu_mem& sum = sb.scratch[7];
    rk_npu_mem& t1 = sb.scratch[8];
    rk_npu_mem& t2 = sb.scratch[9];
    rk_npu_mem& tmp = sb.scratch[10];
    uint16_t sig_table[2 * 513], mask_table[2 * 513];
    build_sigmoid_table(sig_table);
    build_mask_table(mask_table);
    auto add_ew = [&](bool mul, uint64_t lhs, uint64_t rhs, uint64_t out) {
        bodies.emplace_back();
        if (rc == RK_NPU_OK)
            rc = copy_ew_body(domain, mul, lhs, rhs, out, bodies.back());
        op_idx.push_back(2);
    };
    auto add_lut = [&](const uint16_t* table, uint64_t in, uint64_t out) {
        std::vector<uint64_t> setup, tile;
        if (rc == RK_NPU_OK)
            rc = copy_lut_bodies(domain, table, in, out, setup, tile);
        bodies.push_back(std::move(setup));
        op_idx.push_back(1);
        bodies.push_back(std::move(tile));
        op_idx.push_back(1);
    };
    add_ew(true, a_addr, sb.cneg.dma_addr, neg.dma_addr);
    add_lut(sig_table, a_addr, sneg.dma_addr);
    add_lut(sig_table, neg.dma_addr, spos.dma_addr);
    add_lut(mask_table, neg.dma_addr, mask.dma_addr);
    add_ew(true, sneg.dma_addr, sb.cinv.dma_addr, sneg_n.dma_addr);
    add_ew(true, spos.dma_addr, sb.cinv.dma_addr, spos_n.dma_addr);
    add_ew(true, mask.dma_addr, sb.cinv.dma_addr, mask_n.dma_addr);
    add_ew(false, spos_n.dma_addr, sneg_n.dma_addr, sum.dma_addr);
    add_ew(true, sum.dma_addr, sb.cneg.dma_addr, t1.dma_addr);
    add_ew(false, t1.dma_addr, sb.cone.dma_addr, t2.dma_addr);
    add_ew(true, t2.dma_addr, mask_n.dma_addr, tmp.dma_addr);
    add_ew(false, sneg_n.dma_addr, tmp.dma_addr, c_addr);
    return rc;
}

static void free_sigmoid_bodies(rk_npu_iommu_domain* domain, SigmoidBodies& sb) {
    for (auto& m : sb.scratch)
        if (m.handle) rk_npu_mem_free(domain->ctx, &m);
    for (auto* m : {&sb.cneg, &sb.cone, &sb.cinv})
        if (m->handle) rk_npu_mem_free(domain->ctx, m);
}

extern "C" int rk_npu_rk3562_gemm_sigmoid_f16_device(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const uint16_t* a, const rk_npu_mem* out) try {
    if (!domain || !plan || !a || !out || M <= 0) return RK_NPU_ERR_PARAM;
    if (out->size < ElementwiseBytes || out->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    const rk_npu_mem* gate = rk_npu_rk3562_gemm_plan_output_mem(plan);
    if (!gate || gate->size < ElementwiseBytes || gate->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    constexpr size_t MaxBody = 8192;
    std::vector<uint64_t> gemm_body(MaxBody);
    size_t gemm_words = 0;
    int rc = rk_npu_rk3562_gemm_plan_capture_body(
        plan, M, a, gemm_body.data(), gemm_body.size(), &gemm_words);
    if (rc) return rc;
    gemm_body.resize(gemm_words);
    std::vector<std::vector<uint64_t>> bodies;
    std::vector<int> op_idx;
    bodies.push_back(std::move(gemm_body));
    op_idx.push_back(0);
    SigmoidBodies sb;
    rc = build_sigmoid_bodies(domain, gate->dma_addr, out->dma_addr, sb, bodies, op_idx);
    if (rc) { free_sigmoid_bodies(domain, sb); return rc; }
    int words = 0;
    std::vector<int> bases;
    for (auto& b : bodies) {
        bases.push_back(words);
        words += int((b.size() + 4 + 1) & ~size_t(1));
    }
    rk_npu_mem commands{}, tasks{};
    rc = rk_npu_mem_alloc(domain, size_t(words) * sizeof(uint64_t),
                          RK_NPU_MEM_DATA_DEFAULT, &commands);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, bodies.size() * sizeof(rknpu_task),
                              RK_NPU_MEM_KERNEL_MAPPING, &tasks);
    if (rc == RK_NPU_OK) {
        auto* cmd = static_cast<uint64_t*>(commands.vaddr);
        auto* tk = static_cast<rknpu_task*>(tasks.vaddr);
        std::memset(tk, 0, bodies.size() * sizeof(rknpu_task));
        rknpu2_matmul_open::detail::write_chain(
            cmd, tk, commands.dma_addr, bodies, bases, {0x0du, 0u, 0x0du});
        for (size_t i = 0; i < bodies.size(); ++i) {
            tk[i].int_mask = 0x300;
            tk[i].int_clear = 0x1ffff;
            if (i == 0) continue;
            tk[i].op_idx = op_idx[i];
            tk[i].enable_mask = 0x18;
            cmd[bases[i] + bodies[i].size() + 3] =
                E(T_PC, R_OPERATION_ENABLE, 0x18);
        }
        rc = rk_npu_mem_sync(domain->ctx, &commands, RK_NPU_SYNC_TO_DEVICE);
        if (rc == RK_NPU_OK) {
            rknpu_submit job{};
            job.flags = RKNPU_JOB_PC;
            job.timeout = 500;
            job.task_number = int(bodies.size());
            job.task_obj_addr = tasks.obj_addr;
            job.subcore_task[0] = {0u, uint32_t(bodies.size())};
            job.fence_fd = -1;
            if (ioctl(domain->ctx->fd, IOCTL_SUBMIT, &job) < 0) rc = RK_NPU_ERR_SUBMIT;
        }
    }
    if (tasks.handle) rk_npu_mem_free(domain->ctx, &tasks);
    if (commands.handle) rk_npu_mem_free(domain->ctx, &commands);
    free_sigmoid_bodies(domain, sb);
    return rc;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

static constexpr size_t LstmCellGemmWords = 8192;

struct rk_npu_rk3562_lstm_cell_op {
    rk_npu_iommu_domain* domain;
    rk_npu_rk3562_gemm_plan* plan;
    int rows;
    size_t gemm_words = 0;
    bool gemm_dirty = false;
    rk_npu_mem scratch[12]{};
    SigmoidBodies sigmoid[5]{};
    rk_npu_mem commands{}, tasks{};
    rknpu_submit job{};
    std::vector<uint64_t> gemm_body;

    rk_npu_rk3562_lstm_cell_op(rk_npu_iommu_domain* d, rk_npu_rk3562_gemm_plan* p, int m)
        : domain(d), plan(p), rows(m) {}

    ~rk_npu_rk3562_lstm_cell_op() {
        if (!domain) return;
        for (auto& s : sigmoid) free_sigmoid_bodies(domain, s);
        for (auto& m : scratch)
            if (m.handle) rk_npu_mem_free(domain->ctx, &m);
        for (auto* m : {&tasks, &commands})
            if (m->handle) rk_npu_mem_free(domain->ctx, m);
    }
};

static int prepare_lstm_cell(rk_npu_rk3562_lstm_cell_op& op, const uint16_t* a,
                             const rk_npu_mem* c_in, const rk_npu_mem* c_out,
                             const rk_npu_mem* h_out) {
    auto* domain = op.domain;
    auto* plan = op.plan;
    const int M = op.rows;
    if (!domain || !plan || !a || !c_in || !c_out || !h_out || M <= 0)
        return RK_NPU_ERR_PARAM;
    for (auto* m : {c_in, c_out, h_out})
        if (m->size < ElementwiseBytes || m->iommu_domain_id != domain->id)
            return RK_NPU_ERR_PARAM;
    const rk_npu_mem* gate = rk_npu_rk3562_gemm_plan_output_mem(plan);
    if (!gate || gate->size < 4 * ElementwiseBytes ||
        gate->iommu_domain_id != domain->id)
        return RK_NPU_ERR_PARAM;
    std::vector<uint64_t> gemm_body(LstmCellGemmWords);
    size_t gemm_words = 0;
    int rc = rk_npu_rk3562_gemm_plan_capture_body(
        plan, M, a, gemm_body.data(), gemm_body.size(), &gemm_words);
    if (rc) return rc;
    gemm_body.resize(gemm_words);
    std::vector<std::vector<uint64_t>> bodies;
    std::vector<int> op_idx;
    bodies.push_back(std::move(gemm_body));
    op_idx.push_back(0);

    auto& [act_i, act_o, act_f, g2, gs, gt, fc, ig, tc2, tcs, tct, two] = op.scratch;
    for (auto& m : op.scratch) {
        rc = rk_npu_mem_alloc(domain, ElementwiseBytes, RK_NPU_MEM_DATA_DEFAULT, &m);
        if (rc) return rc;
    }
    if (rc == RK_NPU_OK) {
        for (int i = 0; i < int(ElementwiseTile); ++i)
            static_cast<uint16_t*>(two.vaddr)[i] = float_to_half(2.0f);
        rc = rk_npu_mem_sync(domain->ctx, &two, RK_NPU_SYNC_TO_DEVICE);
    }
    auto& sb = op.sigmoid;
    auto sig_chain = [&](uint64_t in, uint64_t out, int k) {
        if (rc == RK_NPU_OK)
            rc = build_sigmoid_bodies(domain, in, out, sb[k], bodies, op_idx);
    };
    auto add_ew = [&](bool mul, uint64_t lhs, uint64_t rhs, uint64_t out) {
        bodies.emplace_back();
        if (rc == RK_NPU_OK)
            rc = copy_ew_body(domain, mul, lhs, rhs, out, bodies.back());
        op_idx.push_back(2);
    };
    const uint64_t g = gate->dma_addr;
    const uint64_t step = ElementwiseBytes;
    sig_chain(g + 0 * step, act_i.dma_addr, 0);
    sig_chain(g + 1 * step, act_o.dma_addr, 1);
    sig_chain(g + 2 * step, act_f.dma_addr, 2);
    add_ew(true, g + 3 * step, two.dma_addr, g2.dma_addr);
    sig_chain(g2.dma_addr, gs.dma_addr, 3);
    add_ew(true, gs.dma_addr, two.dma_addr, gt.dma_addr);
    add_ew(false, gt.dma_addr, sb[3].cneg.dma_addr, gs.dma_addr);
    add_ew(true, act_f.dma_addr, c_in->dma_addr, fc.dma_addr);
    add_ew(true, act_i.dma_addr, gs.dma_addr, ig.dma_addr);
    add_ew(false, fc.dma_addr, ig.dma_addr, c_out->dma_addr);
    add_ew(true, c_out->dma_addr, two.dma_addr, tc2.dma_addr);
    sig_chain(tc2.dma_addr, tcs.dma_addr, 4);
    add_ew(true, tcs.dma_addr, two.dma_addr, tct.dma_addr);
    add_ew(false, tct.dma_addr, sb[4].cneg.dma_addr, tc2.dma_addr);
    add_ew(true, act_o.dma_addr, tc2.dma_addr, h_out->dma_addr);
    if (rc) return rc;

    int words = 0;
    std::vector<int> bases;
    for (auto& b : bodies) {
        bases.push_back(words);
        words += int((b.size() + 4 + 1) & ~size_t(1));
    }
    auto& commands = op.commands;
    auto& tasks = op.tasks;
    rc = rk_npu_mem_alloc(domain, size_t(words) * sizeof(uint64_t),
                          RK_NPU_MEM_DATA_DEFAULT, &commands);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, bodies.size() * sizeof(rknpu_task),
                              RK_NPU_MEM_KERNEL_MAPPING, &tasks);
    if (rc == RK_NPU_OK) {
        auto* cmd = static_cast<uint64_t*>(commands.vaddr);
        auto* tk = static_cast<rknpu_task*>(tasks.vaddr);
        std::memset(tk, 0, bodies.size() * sizeof(rknpu_task));
        rknpu2_matmul_open::detail::write_chain(
            cmd, tk, commands.dma_addr, bodies, bases, {0x0du, 0u, 0x0du});
        for (size_t i = 0; i < bodies.size(); ++i) {
            tk[i].int_mask = 0x300;
            tk[i].int_clear = 0x1ffff;
            if (i == 0) continue;
            tk[i].op_idx = op_idx[i];
            tk[i].enable_mask = 0x18;
            cmd[bases[i] + bodies[i].size() + 3] =
                E(T_PC, R_OPERATION_ENABLE, 0x18);
        }
    }
    if (rc) return rc;
    rc = rk_npu_mem_sync(domain->ctx, &commands, RK_NPU_SYNC_TO_DEVICE);
    if (rc) return rc;
    op.gemm_words = gemm_words;
    op.job.flags = RKNPU_JOB_PC;
    op.job.timeout = 1000;
    op.job.task_number = uint32_t(bodies.size());
    op.job.task_obj_addr = tasks.obj_addr;
    op.job.subcore_task[0] = {0u, op.job.task_number};
    op.job.fence_fd = -1;
    return RK_NPU_OK;
}

static int submit_lstm_cell(rk_npu_rk3562_lstm_cell_op& op) {
    auto job = op.job;
    if (ioctl(op.domain->ctx->fd, IOCTL_SUBMIT, &job) < 0)
        return RK_NPU_ERR_SUBMIT;
    return RK_NPU_OK;
}

extern "C" rk_npu_rk3562_lstm_cell_op* rk_npu_rk3562_lstm_cell_op_create(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const rk_npu_mem* c_in, const rk_npu_mem* c_out,
    const rk_npu_mem* h_out) try {
    rk_npu_rk3562_gemm_info info{};
    if (!domain || !c_in || !c_out || !h_out ||
        rk_npu_rk3562_gemm_plan_info(plan, &info) ||
        M != 1 || M > info.M || info.K <= 0 || info.N != 4 * int(ElementwiseTile))
        return nullptr;

    auto op = std::make_unique<rk_npu_rk3562_lstm_cell_op>(domain, plan, M);
    std::vector<uint16_t> initial(size_t(M) * info.K);
    if (prepare_lstm_cell(*op, initial.data(), c_in, c_out, h_out))
        return nullptr;
    op->gemm_body.resize(op->gemm_words);
    return op.release();
} catch (const std::bad_alloc&) {
    return nullptr;
}

extern "C" int rk_npu_rk3562_lstm_cell_op_run(
    rk_npu_rk3562_lstm_cell_op* op, const uint16_t* a) try {
    if (!op || !a) return RK_NPU_ERR_PARAM;
    size_t words = 0;
    int rc = rk_npu_rk3562_gemm_plan_capture_body(
        op->plan, op->rows, a, op->gemm_body.data(), op->gemm_body.size(), &words);
    if (rc) return rc;
    if (words != op->gemm_words) return RK_NPU_ERR_PARAM;

    const size_t bytes = words * sizeof(uint64_t);
    if (std::memcmp(op->commands.vaddr, op->gemm_body.data(), bytes) != 0) {
        std::memcpy(op->commands.vaddr, op->gemm_body.data(), bytes);
        op->gemm_dirty = true;
    }
    if (op->gemm_dirty) {
        rk_npu_mem view{};
        rc = rk_npu_mem_view(&op->commands, 0, bytes, &view);
        if (rc) return rc;
        rc = rk_npu_mem_sync(op->domain->ctx, &view, RK_NPU_SYNC_TO_DEVICE);
        if (rc) return rc;
        op->gemm_dirty = false;
    }
    return submit_lstm_cell(*op);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" void rk_npu_rk3562_lstm_cell_op_free(rk_npu_rk3562_lstm_cell_op* op) {
    delete op;
}

extern "C" int rk_npu_rk3562_lstm_cell_f16_device(
    rk_npu_iommu_domain* domain, rk_npu_rk3562_gemm_plan* plan, int M,
    const uint16_t* a, const rk_npu_mem* c_in, const rk_npu_mem* c_out,
    const rk_npu_mem* h_out) try {
    rk_npu_rk3562_lstm_cell_op op(domain, plan, M);
    const int rc = prepare_lstm_cell(op, a, c_in, c_out, h_out);
    return rc ? rc : submit_lstm_cell(op);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_silu_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !c) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const float value = half_to_float(a[i]);
        if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
        c[i] = float_to_half(silu(value));
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_swiglu_f16(
    rk_npu_iommu_domain* domain, int rows, int width, const uint16_t* gate_up,
    uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, width, sizeof(uint16_t)) || width > std::numeric_limits<int>::max() / 2 ||
        !gate_up || !c)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const uint16_t* row = gate_up + size_t(m) * width * 2;
        for (int h = 0; h < width; ++h) {
            const float gate = half_to_float(row[h]);
            const float up = half_to_float(row[width + h]);
            if (!std::isfinite(gate) || !std::isfinite(up)) return RK_NPU_ERR_PARAM;
            c[size_t(m) * width + h] = float_to_half(silu(gate) * up);
        }
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_softmax_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const float* x, float scale,
    float* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(float)) || !x || !c ||
        !std::isfinite(scale) || !(scale > 0))
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const float* src = x + size_t(m) * cols;
        float* dst = c + size_t(m) * cols;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int col = 0; col < cols; ++col) {
            const float value = src[col] * scale;
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            maximum = std::max(maximum, value);
        }
        float total = 0;
        for (int col = 0; col < cols; ++col) {
            dst[col] = std::exp(src[col] * scale - maximum);
            total += dst[col];
        }
        const float inverse = 1.0f / total;
        for (int col = 0; col < cols; ++col) dst[col] *= inverse;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_softmax_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float scale,
    uint16_t* c) try {
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !c) return RK_NPU_ERR_PARAM;
    const size_t count = size_t(rows) * cols;
    std::vector<float> input(count), output(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = half_to_float(x[i]);
        if (!std::isfinite(input[i])) return RK_NPU_ERR_PARAM;
    }
    const int rc = rk_npu_rk3562_softmax_f32(domain, rows, cols, input.data(), scale,
                                             output.data());
    if (rc != RK_NPU_OK) return rc;
    for (size_t i = 0; i < count; ++i) c[i] = float_to_half(output[i]);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_rope_f16(
    rk_npu_iommu_domain* domain, int tokens, int heads, int dim, int rotary_dim,
    int position, float theta, const uint16_t* x, uint16_t* c) {
    (void)domain;
    if (tokens <= 0 || heads <= 0 || dim <= 0 || rotary_dim <= 0 ||
        rotary_dim > dim || rotary_dim % 2 != 0 || position < 0 ||
        !std::isfinite(theta) || !(theta > 1.0f) || !x || !c)
        return RK_NPU_ERR_PARAM;
    if (uint64_t(tokens) * heads > PTRDIFF_MAX / sizeof(uint16_t) / dim)
        return RK_NPU_ERR_PARAM;
    const int half = rotary_dim / 2;
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t(t) * heads + h) * dim;
            std::copy_n(x + base, dim, c + base);
            for (int i = 0; i < half; ++i) {
                const double frequency =
                    std::pow(double(theta), -2.0 * double(i) / double(rotary_dim));
                const double angle = double(position + t) * frequency;
                const float cosine = float(std::cos(angle));
                const float sine = float(std::sin(angle));
                const float x0 = half_to_float(x[base + i]);
                const float x1 = half_to_float(x[base + half + i]);
                c[base + i] = float_to_half(x0 * cosine - x1 * sine);
                c[base + half + i] = float_to_half(x0 * sine + x1 * cosine);
            }
        }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_reduce_sum_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float* sum) try {
    if (!domain || !valid_shape(rows, cols, sizeof(uint16_t)) || !x || !sum)
        return RK_NPU_ERR_PARAM;
    std::vector<uint16_t> ones(cols, float_to_half(1.0f));
    return rk_npu_rk3562_f16f16f32(domain, rows, 1, cols, 1, x, ones.data(), sum);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_reduce_max_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float* max) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !max) return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        float value = -std::numeric_limits<float>::infinity();
        for (int col = 0; col < cols; ++col) {
            const float item = half_to_float(x[size_t(m) * cols + col]);
            if (!std::isfinite(item)) return RK_NPU_ERR_PARAM;
            value = std::max(value, item);
        }
        max[m] = value;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_transpose_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !c) return RK_NPU_ERR_PARAM;
    constexpr int Block = 16;
    for (int r0 = 0; r0 < rows; r0 += Block)
        for (int c0 = 0; c0 < cols; c0 += Block) {
            const int rmax = std::min(Block, rows - r0);
            const int cmax = std::min(Block, cols - c0);
            for (int r = 0; r < rmax; ++r)
                for (int col = 0; col < cmax; ++col)
                    c[size_t(c0 + col) * rows + r0 + r] = x[size_t(r0 + r) * cols + c0 + col];
        }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_gather_rows_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x,
    const int32_t* indices, int count, uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || count <= 0 || !x || !indices || !c)
        return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const int32_t index = indices[i];
        if (index < 0 || index >= rows) return RK_NPU_ERR_PARAM;
        std::copy_n(x + size_t(index) * cols, cols, c + size_t(i) * cols);
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_scatter_add_rows_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const float* src,
    const int32_t* indices, int count, float* out) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(float)) || count <= 0 || !src || !indices || !out)
        return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const int32_t index = indices[i];
        if (index < 0 || index >= rows) return RK_NPU_ERR_PARAM;
        float* dst = out + size_t(index) * cols;
        const float* value = src + size_t(i) * cols;
        for (int col = 0; col < cols; ++col) {
            if (!std::isfinite(value[col]) || !std::isfinite(dst[col]))
                return RK_NPU_ERR_PARAM;
            dst[col] += value[col];
        }
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_quant_i8_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, int8_t* codes,
    float* row_scale) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !codes || !row_scale)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        float maximum = 0;
        for (int col = 0; col < cols; ++col) {
            const float value = half_to_float(x[size_t(m) * cols + col]);
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            maximum = std::max(maximum, std::abs(value));
        }
        const float scale =
            maximum == 0 ? 1.0f : std::max(maximum / 127.0f, std::numeric_limits<float>::min());
        row_scale[m] = scale;
        const float inverse = 1.0f / scale;
        for (int col = 0; col < cols; ++col) {
            const float value = half_to_float(x[size_t(m) * cols + col]);
            const float scaled = std::isfinite(inverse) ? value * inverse : value / scale;
            codes[size_t(m) * cols + col] =
                int8_t(std::round(std::clamp(scaled, -127.0f, 127.0f)));
        }
    }
    return RK_NPU_OK;
}

namespace {

template <typename Output>
int dequant_impl(int rows, int cols, const int8_t* codes, const float* row_scale,
                 const float* col_scale, Output* c) {
    if (!valid_shape(rows, cols, sizeof(int8_t)) || !codes || !row_scale || !c)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const float row = row_scale[m];
        if (!std::isfinite(row) || !(row > 0)) return RK_NPU_ERR_PARAM;
        for (int col = 0; col < cols; ++col) {
            const float column = col_scale ? col_scale[col] : 1.0f;
            if (!std::isfinite(column) || !(column > 0)) return RK_NPU_ERR_PARAM;
            const float value = float(codes[size_t(m) * cols + col]) * row * column;
            if constexpr (std::is_same_v<Output, uint16_t>)
                c[size_t(m) * cols + col] = float_to_half(value);
            else
                c[size_t(m) * cols + col] = value;
        }
    }
    return RK_NPU_OK;
}

}  // namespace

extern "C" int rk_npu_rk3562_dequant_i8_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const int8_t* codes,
    const float* row_scale, const float* col_scale, uint16_t* c) {
    (void)domain;
    return dequant_impl(rows, cols, codes, row_scale, col_scale, c);
}

extern "C" int rk_npu_rk3562_dequant_i8_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const int8_t* codes,
    const float* row_scale, const float* col_scale, float* c) {
    (void)domain;
    return dequant_impl(rows, cols, codes, row_scale, col_scale, c);
}
