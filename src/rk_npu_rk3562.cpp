#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_gemm.h"
#include "rk_npu_rk3562_packed_kv.h"
#include "rk_npu_internal.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_bfloat_bits.h"
#include "rk_npu_cpu_kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr size_t TileM = 256;
constexpr size_t TileN = 128;
constexpr size_t TileK = rknpu2_matmul_open::rk3562::KvTile;
constexpr size_t Tf32TileK = 16;
constexpr size_t HalfSurfaceChannels = 8;
constexpr size_t BufferBytes = 4096;
constexpr size_t ChainSlots = 16;
constexpr size_t TileOutputBytes = TileM * TileN * sizeof(float);
constexpr size_t MaxHalfTileK = 4096;  // legacy 16x32 reduction limit
constexpr size_t MaxInt8TileK = 8192;  // legacy 16x32 reduction limit
constexpr size_t MaxWideTileM = 384;   // vendor FP16 full-N/K row chunk
constexpr size_t GeluLoadStride = 1120;
constexpr size_t GeluBiasBytes = TileN * sizeof(float);
constexpr float GeluScale = 8192.0f;
constexpr size_t FusionOperandBytes = TileM * TileN * sizeof(uint16_t);
constexpr uint16_t InputAddressReg = 0x1088;
constexpr uint16_t OutputAddressReg = 0x4018;
constexpr uint16_t WeightAddressReg = 0x1110;
/* The vendor FP16 matmul allocates every streaming surface with a cacheable,
 * page-mapped IOVA so the CPU can pack A and read C at full memcpy speed. */
constexpr uint32_t WideDataFlags = RK_NPU_MEM_NON_CONTIGUOUS | RK_NPU_MEM_CACHEABLE |
                                   RK_NPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT;
constexpr uint32_t WideTaskFlags = WideDataFlags | RK_NPU_MEM_KERNEL_MAPPING;
using rknpu2_matmul_open::rk3562::PackedKv;

struct TileBuffers {
    rk_npu_ctx* ctx;
    rk_npu_mem a{}, b{}, c{}, commands{}, task{};
    rk_npu_mem bias{};
    rk_npu_mem operand{};
    size_t a_stride = 0, b_stride = 0;
    size_t operand_stride = 0;
    size_t weight_word = 0;
    size_t input_word = 0;
    size_t command_stride = 0;
    size_t body_words = 0;
    size_t full_tasks = 0;   /* leading full-body tasks; 0 = all full */
    size_t patch_words = 0;  /* patch body length when full_tasks != 0 */
    uint32_t enable = 0xd;   /* T_PC operation-enable mask */
    size_t tile_m = TileM, tile_n = TileN, tile_k = 0;
    size_t c_stride = TileOutputBytes;
    bool gelu = false;
    bool wide = false;
    bool has_bias = false;
    bool fuse_add = false;
    bool bias_static = false;
    bool c_shared = false;
    bool a_shared = false;

    ~TileBuffers() { reset(); }

    void reset() {
        for (auto* buffer : {&task, &commands, &c, &b, &a, &bias, &operand}) {
            if ((buffer == &c && c_shared) || (buffer == &a && a_shared)) {
                *buffer = rk_npu_mem{};
                continue;
            }
            if (buffer->handle) rk_npu_mem_free(ctx, buffer);
            *buffer = rk_npu_mem{};
        }
        a_stride = b_stride = operand_stride = 0;
        weight_word = input_word = command_stride = body_words = 0;
        full_tasks = patch_words = 0;
        enable = 0xd;
        c_stride = TileOutputBytes;
        tile_m = TileM;
        tile_n = TileN;
        tile_k = 0;
        gelu = false;
        wide = false;
        has_bias = false;
        fuse_add = false;
        bias_static = false;
        c_shared = false;
        a_shared = false;
    }
};

enum class TilePrecision : uint32_t { INT8 = 0, FP16 = 2, BF16 = 3, TF32 = 5 };

size_t reduction_tile(size_t k, TilePrecision precision) {
    const bool tf32 = precision == TilePrecision::TF32;
    const size_t limit = precision == TilePrecision::INT8 ? MaxInt8TileK :
                         tf32 ? MaxHalfTileK / 2 : MaxHalfTileK;
    size_t size = tf32 ? Tf32TileK : TileK;
    while (size < k && size < limit) size *= 2;
    return size;
}

/* The 256x128 path keeps A+B in the CBUF, so K is capped by the 192 KiB
 * tile budget.  Actual limits: INT8 512, FP16/BF16 256, TF32 128.  The
 * Max*TileK constants above belong to the legacy 16x32 path. */
size_t k_element_size(TilePrecision precision) {
    return precision == TilePrecision::TF32 ? sizeof(float) :
           precision == TilePrecision::INT8 ? sizeof(int8_t) : sizeof(uint16_t);
}

size_t k_tile_cap_for(size_t tile_m, size_t tile_n, TilePrecision precision) {
    return (192 * 1024) / ((tile_m + tile_n) * k_element_size(precision));
}

size_t k_tile_cap(TilePrecision precision) {
    return k_tile_cap_for(TileM, TileN, precision);
}

size_t k_tile_align(TilePrecision precision) {
    return 64 / k_element_size(precision);
}

size_t k_align_up(size_t value, size_t align) {
    return align ? (value + align - 1) / align * align : value;
}

/* Quantized calls are often decode-shaped (M = 1).  Shrink the A/C tile to
 * the next multiple of 16 rows instead of computing a full 256-row tile. */
size_t quant_tile_m(size_t rows) {
    return std::min(TileM, std::max<size_t>(16, (rows + 15) / 16 * 16));
}

size_t resolve_k_tile(size_t K, int k_tile, int split_k, TilePrecision precision,
                      size_t tile_m = TileM, size_t tile_n = TileN) {
    const size_t cap = k_tile_cap_for(tile_m, tile_n, precision);
    const size_t align = k_tile_align(precision);
    if (k_tile != 0 && split_k != 0) return 0;
    if (k_tile < -1 || split_k < 0) return 0;
    if (split_k > 0) {
        if (K == 0) return 0;
        size_t tile = (K + size_t(split_k) - 1) / size_t(split_k);
        tile = k_align_up(tile, align);
        return tile <= cap ? tile : 0;
    }
    if (k_tile == -1) {
        const size_t tile = k_align_up(K, align);
        return tile <= cap ? tile : 0;
    }
    if (k_tile > 0) {
        if (size_t(k_tile) > cap || size_t(k_tile) % align != 0) return 0;
        return size_t(k_tile);
    }
    size_t tile = reduction_tile(K, precision);
    if (tile > cap) {
        tile = cap / align * align;
        if (tile >= align) {
            size_t power = align;
            while (power * 2 <= tile) power *= 2;
            tile = power;
        }
    }
    return tile < 1 ? 1 : tile;
}

struct SharedActivation {
    rk_npu_ctx* ctx;
    size_t bytes;
    uint32_t flags;
    int role;
    rk_npu_mem mem;
};

int shared_activation_get(rk_npu_iommu_domain* domain, size_t bytes,
                          uint32_t flags, int role, rk_npu_mem* out) {
    static std::vector<SharedActivation> pool;
    for (const auto& entry : pool)
        if (entry.ctx == domain->ctx && entry.bytes == bytes &&
            entry.flags == flags && entry.role == role) {
            *out = entry.mem;
            return RK_NPU_OK;
        }
    SharedActivation entry{domain->ctx, bytes, flags, role, rk_npu_mem{}};
    const int rc = rk_npu_mem_alloc(domain, bytes, flags, &entry.mem);
    if (rc != RK_NPU_OK) return rc;
    pool.push_back(entry);
    *out = entry.mem;
    return RK_NPU_OK;
}

static int g_share_c = 1;
extern "C" void rk_npu_set_share_c(int enable) { g_share_c = enable; }

int prepare_tile(rk_npu_iommu_domain* domain, TileBuffers& buffers, TilePrecision precision,
                 size_t tile_k, bool resident, bool half_output = false,
                 rk_npu_fuse_op op = RK_NPU_FUSE_NONE, size_t slots = ChainSlots,
                 bool standalone_add = false, bool gelu = false, size_t tile_m = TileM, size_t tile_n = TileN,
                 bool wide = false, const float* bias_host = nullptr, bool fuse_residual = false,
                 bool share_ac = false) {
    buffers.tile_m = tile_m;
    buffers.tile_n = tile_n;
    buffers.tile_k = tile_k;
    buffers.wide = wide;
    buffers.c_stride = tile_m * tile_n * (wide && half_output ? sizeof(uint16_t) : sizeof(float));
    const bool fused = op != RK_NPU_FUSE_NONE || (wide && fuse_residual);
    const bool wide_add = wide && fused;
    const bool has_bias = bias_host != nullptr;
    const bool rdma_active = fused || gelu;
    buffers.gelu = gelu;
    buffers.has_bias = has_bias;
    buffers.fuse_add = wide_add;
    const bool floating = precision != TilePrecision::INT8;
    const bool tf32 = precision == TilePrecision::TF32;
    const size_t element_bytes = tf32 ? sizeof(float) : floating ? sizeof(uint16_t) : sizeof(int8_t);
    const size_t k_bytes = tile_k * element_bytes;
    const size_t operand_offset = tile_m * k_bytes;
    const size_t operand_bytes = tile_m * tile_n * sizeof(uint16_t);
    const size_t weight_offset = operand_offset + operand_bytes;
    const size_t weight_bytes = tile_n * k_bytes;
    const uint32_t k_blocks = uint32_t(std::max<size_t>(1, k_bytes / 64));
    uint32_t cbuf_banks = wide ? 6 :
                          k_blocks == 64 || (!floating && k_blocks == 128) ? 4 :
                          k_blocks >= 32 ? 6 : 7;
    const size_t tile_bytes = tile_m * k_bytes + tile_n * k_bytes;
    const uint32_t need_banks = uint32_t((tile_bytes + 32767) / 32768);
    if (!wide && need_banks > cbuf_banks) cbuf_banks = std::min<uint32_t>(11, need_banks);
    const uint32_t line_grains = 512 / k_blocks;
    const uint32_t feature_grains = wide ? 0x000f : uint32_t(tile_m - 1);
    const uint32_t mode = static_cast<uint32_t>(precision);
    buffers.a_stride = standalone_add ? 2 * operand_bytes :
                       wide_add ? operand_offset :
                       fused ? weight_offset + weight_bytes : operand_offset + (gelu ? (tile_n * sizeof(float)) : 0);
    buffers.b_stride = resident || fused || wide ? 0 : weight_bytes;
    buffers.operand_stride = wide_add ? operand_bytes : 0;
    for (auto* buffer : {&buffers.a, &buffers.b, &buffers.c, &buffers.task}) {
        if ((resident || fused) && buffer == &buffers.b) continue;
        uint32_t flags = buffer == &buffers.task ? RK_NPU_MEM_KERNEL_MAPPING : RK_NPU_MEM_DATA_DEFAULT;
        if (wide) {
            flags = buffer == &buffers.task ? WideTaskFlags : WideDataFlags;
        }
        size_t bytes = BufferBytes;
        if (buffer == &buffers.a) bytes = slots * buffers.a_stride;
        if (buffer == &buffers.b) bytes = wide ? weight_bytes : slots * buffers.b_stride;
        if (buffer == &buffers.c) bytes = slots * buffers.c_stride;
        if (share_ac && buffer == &buffers.c) {
            const int result = shared_activation_get(domain, bytes, flags, 1, buffer);
            if (result != RK_NPU_OK) return result;
            buffers.c_shared = true;
            continue;
        }
        if (share_ac && buffer == &buffers.a && !(fused && !wide)) {
            const int result = shared_activation_get(domain, bytes, flags, 0, buffer);
            if (result != RK_NPU_OK) return result;
            buffers.a_shared = true;
            continue;
        }
        const int result = rk_npu_mem_alloc(domain, bytes, flags, buffer);
        if (result != RK_NPU_OK) return result;
    }
    if (has_bias) {
        const size_t bias_bytes = size_t(tile_n) * sizeof(float);
        const int result = rk_npu_mem_alloc(domain, bias_bytes,
                                            RK_NPU_MEM_DATA_DEFAULT, &buffers.bias);
        if (result != RK_NPU_OK) return result;
        std::memcpy(buffers.bias.vaddr, bias_host, bias_bytes);
        if (rk_npu_mem_sync(buffers.ctx, &buffers.bias, RK_NPU_SYNC_TO_DEVICE) != RK_NPU_OK)
            return RK_NPU_ERR_IO;
    }
    if (wide_add) {
        /* Bias-only operands are written once at plan creation, so the RDMA
         * can read them uncached.  Per-run residual staging is CPU-written and
         * benefits from the cacheable mapping. */
        const uint32_t operand_flags = (has_bias && !fuse_residual)
            ? RK_NPU_MEM_DATA_DEFAULT : WideDataFlags;
        const int result = rk_npu_mem_alloc(domain, slots * buffers.operand_stride,
                                            operand_flags, &buffers.operand);
        if (result != RK_NPU_OK) return result;
        if (has_bias && !fuse_residual) {
            /* Bias-only epilogue: the operand is constant, so stage the
             * broadcast half-surface tile once at plan creation. */
            buffers.bias_static = true;
            auto* base = static_cast<uint16_t*>(buffers.operand.vaddr);
            for (size_t s = 0; s < slots; ++s) {
                uint16_t* tile = base + s * (operand_bytes / sizeof(uint16_t));
                for (size_t cb = 0; cb < tile_n / HalfSurfaceChannels; ++cb) {
                    uint16_t hb[HalfSurfaceChannels];
                    for (size_t c = 0; c < HalfSurfaceChannels; ++c)
                        hb[c] = rknpu2_matmul_open::bits::float_to_half(
                            bias_host[cb * HalfSurfaceChannels + c]);
                    for (size_t r = 0; r < tile_m; ++r)
                        std::memcpy(tile + cb * tile_m * HalfSurfaceChannels + r * HalfSurfaceChannels,
                                    hb, sizeof(hb));
                }
            }
            if (rk_npu_mem_sync(buffers.ctx, &buffers.operand, RK_NPU_SYNC_TO_DEVICE) != RK_NPU_OK)
                return RK_NPU_ERR_IO;
        }
    }

    // RK3562 uses different CNA, accumulator and DPU offsets from RK3588.
    // The tile shape is tile_m x tile_n; K is capped by k_tile_cap() so the
    // A+B tile fits the 192 KiB CBUF budget.
    const uint64_t weight_dma = (fused && !wide) ? buffers.a.dma_addr + weight_offset
                                                 : buffers.b.dma_addr;
    const uint64_t gemm[] = {
        E(0x0201, 0x1004, 0x0000000e),
        E(0x0801, 0x3004, 0x0000000e),
        E(0x0201, 0x1038, 0x00000008),
        E(0x1001, 0x4004, 0x0000000e),
        E(0x0201, 0x100c, floating ? 0x30200000 | (mode << 7) | (mode << 4) : 0x30000000),
        E(0x0201, 0x1010, 0x3c + line_grains),
        E(0x0201, 0x1014, 0x00000009),
        E(0x0201, 0x1018, 0x00180000 | (cbuf_banks << 8) | cbuf_banks),
        E(0x0201, 0x101c, weight_bytes),
        E(0x0201, 0x1020, 0x20000000 | k_bytes),
        E(0x0201, 0x1024, 0x01010000 | uint32_t(tile_n)),
        E(0x0201, 0x1028, tile_k),
        E(0x0201, 0x102c, 0x00010000 | uint32_t(tile_m)),
        E(0x0201, 0x1030, 0x00000001),
        E(0x0201, 0x1034, uint32_t(tile_m)),
        E(0x0201, 0x1038, 0x00000008),
        E(0x0201, 0x103c, k_blocks << 16),
        E(0x0201, 0x1040, cbuf_banks << 25),
        E(0x0201, 0x1044, 0x00010000 | k_blocks),
        E(0x0201, 0x1048, 0x0000000b),
        E(0x0201, 0x104c, 0x00010001),
        E(0x0201, 0x1050, 0x00010001),
        E(0x0201, 0x1054, 0x00000000),
        E(0x0201, 0x1058, 0x00000000),
        E(0x0201, 0x105c, 0x00000000),
        E(0x0201, 0x1060, 0x00000000),
        E(0x0201, 0x1064, 0x00000000),
        E(0x0201, 0x1068, 0x00000000),
        E(0x0201, 0x106c, 0x00000020),
        E(0x0201, 0x1070, 0x00000000),
        E(0x0201, 0x1074, 0x00000000),
        E(0x0201, 0x1078, 0x00010000 | uint32_t(tile_m)),
        E(0x0201, 0x107c, tile_k),
        E(0x0201, 0x1080, 0x00000000),
        E(0x0201, 0x1084, 0x00000000),
        E(0x0201, InputAddressReg, uint32_t(buffers.a.dma_addr)),
        E(0x0201, 0x108c, (feature_grains << 16) | 0x400f),
        E(0x0201, 0x1090, k_bytes / 16),
        E(0x0201, 0x1094, 0x00000001),
        E(0x0201, 0x1098, uint32_t(tile_m)),
        E(0x0201, 0x1100, 0x00000000),
        E(0x0201, 0x1104, 0x00000000),
        E(0x0201, WeightAddressReg, uint32_t(weight_dma)),
        E(0x0201, 0x1140, 0x00000000),
        E(0x0201, 0x1144, 0x00000000),
        E(0x0201, 0x118c, 0x00000000),
        // Accumulator output geometry.
        E(0x0801, 0x3018, floating ? mode << 8 : 0x00000001),
        E(0x0801, 0x301c, uint32_t(tile_m-1) << 16),
        E(0x0801, 0x3020, uint32_t(tile_n-1)),
        E(0x0801, 0x3024, 0x00000000),
        // DPU output and elementwise configuration.
        E(0x1001, 0x400c, standalone_add ? 0x000001e5 : 0x000001e4),
        E(0x1001, 0x4010, half_output ? 0x40000002 : tf32 ? 0xb4000005 : floating ? 0xa0000000 | mode : 0x80000000),
        E(0x1001, 0x4014, 0x00000000),
        E(0x1001, OutputAddressReg, uint32_t(buffers.c.dma_addr)),
        E(0x1001, 0x401c, 1),
        E(0x1001, 0x4020, 0x00000000),
        E(0x1001, 0x4024, uint32_t(tile_m-1)),
        E(0x1001, 0x4028, half_output ? uint32_t(tile_n/8 - 1) : uint32_t(tile_n/4 - 1)),
        E(0x1001, 0x402c, uint32_t(tile_n-1)),
        E(0x1001, 0x4030, floating ? (uint32_t(tile_n-1) << 16) | 1 : (uint32_t(tile_n-1) << 16) | 3),
        E(0x1001, 0x4034, uint32_t(tile_m-1) << 16),
        E(0x1001, 0x4038, gelu ? 0x00100092 : floating ? 0x00000053 : 0x00020040),
        E(0x1001, 0x403c, 0x00000000),
        E(0x1001, 0x4040, 0x00000000),
        E(0x1001, 0x4044, 0x00000000),
        E(0x1001, 0x4048, 0x80000000),
        E(0x1001, 0x404c, 0x7fffffff),
        E(0x1001, 0x4050, half_output ? 2 : floating ? 0x00000126 : 0x0000036e),
        E(0x1001, 0x4054, floating ? 0x00000000 : 0x80000000),
        E(0x1001, 0x4058, 0x80000000),
        E(0x1001, 0x405c, 0x7fffffff),
        E(0x1001, 0x4060, gelu ? 0x00020000 : 0x00000013),
        E(0x1001, 0x4064, gelu ? 0x80000000 : 0),
        E(0x1001, 0x4068, gelu ? 0x6c000000 : 0),
        E(0x1001, 0x406c, 0x80000000),
        E(0x1001, 0x4070, 0x7fffffff),
        E(0x1001, 0x4074, 0x80000000),
        E(0x1001, 0x4078, 0x7fffffff),
        E(0x1001, 0x407c, gelu ? 0x01004140 : op == RK_NPU_FUSE_ADD ? 0x0002c0c0 : op == RK_NPU_FUSE_MUL ? 0x01004194 : 0x010041c1),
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
        E(0x1001, 0x40b0, half_output ? 0x00010001 : 1),
        E(0x1001, 0x40b4, 0x00000000),
        E(0x1001, 0x40b8, half_output ? 1 : floating ? 2 : 4),
        E(0x1001, 0x40bc, 0x00000000),
        E(0x1001, 0x40c0, standalone_add ? 2 : 0x04440102),
        E(0x1001, 0x40c8, 0x00000000),
        E(0x1001, 0x40cc, 0x00000000),
        E(0x1001, 0x4100, 0x00000000),
        E(0x1001, 0x4104, 0x00000000),
        E(0x1001, 0x4108, gelu ? 0x160 : 0),
        E(0x1001, 0x410c, gelu ? 0x50500 : 0),
        E(0x1001, 0x4110, gelu ? uint32_t(-16384) : 0),
        E(0x1001, 0x4114, 0x00000000),
        E(0x1001, 0x4118, 0x00000000),
        E(0x1001, 0x411c, gelu ? 16384 : 0),
        E(0x1001, 0x4120, 0x00000000),
        E(0x1001, 0x4124, 0x00000000),
        E(0x1001, 0x4128, gelu ? 0x40000000 : 0),
        E(0x1001, 0x412c, gelu ? 0x1a0 : 0),
    };
    // In flying mode the GEMM accumulator supplies the first operand directly.
    // ERDMA only reads the FP16 operand, in blocks of eight output channels.
    const uint64_t rdma[] = {
        E(0x2001, 0x500c, 0),
        E(0x2001, 0x5010, tile_m - 1),
        E(0x2001, 0x5014, tile_n - 1),
        E(0x2001, 0x5018, 0),
        E(0x2001, 0x501c, gelu ? 2 : 0),
        E(0x2001, 0x5020, 0),
        E(0x2001, 0x5028, 0),
        E(0x2001, 0x502c, 0),
        E(0x2001, 0x5034, gelu ? 1 : (fused || standalone_add) ? 0x40000008 : 1),
        E(0x2001, 0x5038, gelu || wide_add || !fused ? 0 : uint32_t(buffers.a.dma_addr + operand_offset)),
        E(0x2001, 0x5040, gelu || wide_add || !fused ? 0 : 0x10),
        E(0x2001, 0x5044, gelu ? 0x00017850 : standalone_add ? 0x00017849 : fused ? 0x00017858 : 0),
        E(0x2001, 0x5048, 0),
        E(0x2001, 0x504c, 0),
        E(0x2001, 0x5064, 0),
        E(0x2001, 0x506c, 0),
        E(0x2001, 0x5078, 0),
        E(0x2001, 0x507c, 0),
    };
    const uint32_t enable = standalone_add ? 0x18 : rdma_active ? 0x1d : 0xd;
    buffers.enable = enable;
    const uint64_t tail[] = {
        E(0x0401, 0x8028, 0x0000000c),
        E(0x0401, 0x802c, 0xffffffff),
        // PC chain termination and operation enable.
        E(0x0000, 0x0000, 0x00000000),
        E(0x0101, 0x0014, 0x00000000),
        E(0x0041, 0x0000, 0x00000000),
        E(0x0081, 0x0008, enable),
    };
    constexpr size_t chain_words = 4;
    uint64_t commands[std::size(gemm) + std::size(rdma) + std::size(tail) + 2]{};
    auto* next_word = commands;
    for (uint64_t word : gemm) {
        if (standalone_add && (word >> 48) != 0x1001) continue;
        if (rdma_active && uint16_t(word) == 0x100c) *next_word++ = E(0x2001, 0x5004, 0xe);
        *next_word++ = word;
        if (standalone_add && uint16_t(word) == 0x4004) *next_word++ = E(0x2001, 0x5004, 0xe);
    }
    if (rdma_active) next_word = std::copy(std::begin(rdma), std::end(rdma), next_word);
    next_word = std::copy(std::begin(tail), std::end(tail), next_word);
    const size_t word_count = size_t(next_word - commands);
    const size_t stride = (word_count + 1) & ~size_t(1);
    static_assert(sizeof(commands) <= BufferBytes);
    static_assert((ChainSlots + 1) * sizeof(rknpu_task) <= BufferBytes);
    const int result = rk_npu_mem_alloc(domain, (slots * stride + (gelu ? GeluLoadStride : 0)) * sizeof(uint64_t),
                                       RK_NPU_MEM_DATA_DEFAULT, &buffers.commands);
    if (result != RK_NPU_OK) return result;
    buffers.command_stride = stride;
    buffers.body_words = word_count - chain_words;

    const auto word_index = [&](uint16_t reg) {
        return size_t(std::find_if(commands, next_word,
            [reg](uint64_t word) { return uint16_t(word) == reg; }) - commands);
    };
    const size_t input_word = word_index(standalone_add ? 0x5018 : InputAddressReg);
    const size_t output_word = word_index(OutputAddressReg);
    buffers.weight_word = word_index(WeightAddressReg);
    buffers.input_word = input_word;
    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
    auto* tasks = static_cast<rknpu_task*>(buffers.task.vaddr);
    const size_t prefix = gelu ? GeluLoadStride : 0;
    for (size_t i = 0; i < slots; ++i) {
        auto* slot = words + prefix + i * stride;
        std::copy_n(commands, stride, slot);
        const uint64_t input_dma = buffers.a.dma_addr + i * buffers.a_stride;
        if (standalone_add) {
            slot[input_word] = E(0x2001, 0x5018, uint32_t(input_dma));
        } else {
            slot[input_word] = E(0x0201, InputAddressReg, uint32_t(input_dma));
            slot[buffers.weight_word] = E(0x0201, WeightAddressReg,
                uint32_t((fused && !wide) ? input_dma + weight_offset
                                           : weight_dma + i * buffers.b_stride));
        }
        if (wide_add) {
            slot[word_index(0x5038)] = E(0x2001, 0x5038,
                uint32_t(buffers.operand.dma_addr + i * buffers.operand_stride));
        } else if (fused) {
            slot[word_index(0x5038)] = E(0x2001, 0x5038, uint32_t(input_dma + operand_offset));
        }
        slot[output_word] = E(0x1001, OutputAddressReg, uint32_t(buffers.c.dma_addr + i * buffers.c_stride));
        if (gelu) slot[word_index(0x5020)] = E(0x2001, 0x5020, uint32_t(input_dma + operand_offset));
        auto& task = tasks[i + size_t(gelu)];
        task = {};
        task.regcmd_addr = buffers.commands.dma_addr + (prefix + i * stride) * sizeof(uint64_t);
        task.regcfg_amount = buffers.body_words;
        task.int_mask = 0x300;  // DPU completion
        task.int_clear = 0x1ffff;
        task.enable_mask = enable;
        if (rdma_active) task.op_idx = standalone_add ? 2 : gelu ? 1 : 3;
    }

    if (gelu) {
        // Select the LUT port in a separate DPU/RDMA task. Its 16-byte copy
        // occupies the first output slot, which the following GEMM overwrites.
        const uint64_t loader[] = {
            E(0x1001, 0x4004, 0x0000000e),
            E(0x2001, 0x5004, 0x0000000e),
            E(0x1001, 0x400c, 0x000001e5),
            E(0x1001, 0x4010, 0x00000000),
            E(0x1001, 0x4014, 0x00000000),
            E(0x1001, 0x4018, 0x00000000),
            E(0x1001, 0x401c, 0x00000001),
            E(0x1001, 0x4020, 0x00000000),
            E(0x1001, 0x4024, 0x00000000),
            E(0x1001, 0x4028, 0x00000000),
            E(0x1001, 0x402c, 0x0000000f),
            E(0x1001, 0x4030, 0x000f0003),
            E(0x1001, 0x4034, 0x00000000),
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
            E(0x1001, 0x407c, 0x010041c1),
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
            E(0x1001, 0x40b8, 0x00000001),
            E(0x1001, 0x40bc, 0x00000000),
            E(0x1001, 0x40c0, 0x00000002),
            E(0x1001, 0x40c8, 0x00000000),
            E(0x1001, 0x40cc, 0x00000000),
            E(0x1001, 0x4100, 0x00000000),
            E(0x1001, 0x4104, 0x00000000),
            E(0x1001, 0x4108, 0x00000001),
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
            E(0x2001, 0x5010, 0x00000000),
            E(0x2001, 0x5014, 0x0000000f),
            E(0x2001, 0x5018, 0x00000000),
            E(0x2001, 0x501c, 0x00000000),
            E(0x2001, 0x5020, 0x00000000),
            E(0x2001, 0x5028, 0x00000000),
            E(0x2001, 0x502c, 0x00000000),
            E(0x2001, 0x5034, 0x00000001),
            E(0x2001, 0x5038, 0x00000000),
            E(0x2001, 0x5040, 0x00000000),
            E(0x2001, 0x5044, 0x00007809),
            E(0x2001, 0x5048, 0x00000000),
            E(0x2001, 0x504c, 0x00000000),
            E(0x2001, 0x5064, 0x00000000),
            E(0x2001, 0x506c, 0x00000000),
            E(0x2001, 0x5078, 0x00000000),
            E(0x2001, 0x507c, 0x00000000),
            E(0x0401, 0x8028, 0x0000000c),
            E(0x0401, 0x802c, 0xffffffff),
        };
        std::copy(std::begin(loader), std::end(loader), words);
        for (size_t i = 0; i < std::size(loader); ++i) {
            if (uint16_t(words[i]) == 0x4018) words[i] = E(0x1001, 0x4018, uint32_t(buffers.c.dma_addr));
            if (uint16_t(words[i]) == 0x5018) words[i] = E(0x2001, 0x5018, uint32_t(buffers.a.dma_addr));
        }
        static const auto table = [] {
            std::array<uint64_t, 2 * 514> result{};
            auto it = result.begin();
            for (int bank = 0; bank < 2; ++bank) {
                *it++ = E(0x1001, 0x4100, uint32_t(2 | bank) << 16);
                for (int index = 0; index <= 512; ++index) {
                    const double x = double(index + (bank ? 0 : -512)) / 128.0;
                    const double y = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
                    const int code = std::clamp(int(std::round(y * GeluScale)), -32768, 32767);
                    *it++ = E(0x1001, 0x4104, uint32_t(code));
                }
            }
            return result;
        }();
        auto* tail = std::copy(table.begin(), table.end(), words + std::size(loader));
        tail[0] = E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(tasks[1].regcmd_addr));
        tail[1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, (buffers.body_words + 1) / 2 + 1);
        tail[2] = E(T_VERSION, 0, 0);
        tail[3] = E(T_PC, R_OPERATION_ENABLE, 0x18);
        tasks[0] = tasks[1];
        tasks[0].regcmd_addr = buffers.commands.dma_addr;
        tasks[0].regcfg_amount = uint32_t(tail - words);
        tasks[0].enable_mask = 0x18;
    }
    return RK_NPU_OK;
}

int sync_prefix(rk_npu_ctx* ctx, const rk_npu_mem& memory, size_t bytes, rk_npu_sync_dir direction) {
    rk_npu_mem view{};
    const int result = rk_npu_mem_view(&memory, 0, bytes, &view);
    return result == RK_NPU_OK ? rk_npu_mem_sync(ctx, &view, direction) : result;
}

struct DeferredChain {
    const uint64_t* body;
    size_t body_words;
    size_t stride;
    size_t count;
};

/* When set, submit_chain packs and synchronizes a plan but records its body
 * pointers instead of submitting.  The chain API below copies the bodies into
 * one regcmd arena and PC-links them. */
thread_local std::vector<DeferredChain>* g_deferred_chains = nullptr;

int submit_chain(TileBuffers& buffers, size_t count, bool sync_output = true,
                 bool sync_input = true) {
    const size_t stride = buffers.command_stride;
    const size_t body_words = buffers.body_words;
    const size_t prefix = buffers.gelu ? GeluLoadStride : 0;
    const size_t full = buffers.full_tasks ? std::min(buffers.full_tasks, count) : count;
    const size_t patch_body = buffers.patch_words ? buffers.patch_words : body_words;
    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr) + prefix;
    auto* tasks = static_cast<rknpu_task*>(buffers.task.vaddr);
    for (size_t i = 0; i < count; ++i) {
        const size_t body = i < full ? body_words : patch_body;
        const size_t next_body = i + 1 < full ? body_words : patch_body;
        auto* tail = words + i * stride + body;
        const bool has_next = i + 1 < count;
        const auto next = uint32_t(buffers.commands.dma_addr + (prefix + (i + 1) * stride) * sizeof(uint64_t));
        tail[0] = has_next ? E(T_PC_REG, R_PC_BASE_ADDRESS, next) : E(T_NOP, 0, 0);
        tail[1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, has_next ? (next_body + 1) / 2 + 1 : 0);
        tail[2] = E(T_VERSION, 0, 0);
        tail[3] = E(T_PC, R_OPERATION_ENABLE, buffers.enable);
        if (!buffers.gelu) tasks[i].regcfg_amount = uint32_t(body);
    }
    int rc = sync_input ?
        sync_prefix(buffers.ctx, buffers.a, count * buffers.a_stride, RK_NPU_SYNC_TO_DEVICE) :
        RK_NPU_OK;
    if (rc != RK_NPU_OK) return rc;
    if (buffers.b_stride) {
        rc = sync_prefix(buffers.ctx, buffers.b, count * buffers.b_stride, RK_NPU_SYNC_TO_DEVICE);
        if (rc != RK_NPU_OK) return rc;
    }
    rc = sync_prefix(buffers.ctx, buffers.commands, (prefix + count * stride) * sizeof(uint64_t), RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;
    if (g_deferred_chains) {
        g_deferred_chains->push_back({words, body_words, stride, count});
        return RK_NPU_OK;
    }
    rc = rknpu2_matmul_open::detail::do_submit(buffers.ctx->fd, buffers.task.obj_addr, int(count) + int(buffers.gelu), 0, 6000, !buffers.gelu);
    if (rc != RK_NPU_OK) return rc;
    if (!sync_output) return RK_NPU_OK;
    return sync_prefix(buffers.ctx, buffers.c, count * buffers.c_stride, RK_NPU_SYNC_FROM_DEVICE);
}

int run_resident_gemm(TileBuffers& buffers, int M, int N, int K,
                      const uint16_t* a, const PackedKv& b, int head, float* c, size_t slots) {
    const size_t k_tiles = (size_t(K) + buffers.tile_k - 1) / buffers.tile_k;
    const size_t n_tiles = (size_t(N) + buffers.tile_n - 1) / buffers.tile_n;
    const size_t tile_count = n_tiles * k_tiles;
    const size_t stride = buffers.command_stride;
    auto* inputs = static_cast<uint16_t*>(buffers.a.vaddr);
    const auto* outputs = static_cast<const float*>(buffers.c.vaddr);
    auto* commands = static_cast<uint64_t*>(buffers.commands.vaddr);
    for (size_t m = 0; m < size_t(M); m += buffers.tile_m) {
        const size_t rows = std::min(buffers.tile_m, size_t(M) - m);
        for (size_t first = 0; first < tile_count; first += slots) {
            const size_t count = std::min(slots, tile_count - first);
            for (size_t i = 0; i < count; ++i) {
                const size_t n = (first + i) / k_tiles * buffers.tile_n;
                const size_t k = (first + i) % k_tiles * buffers.tile_k;
                const size_t reduction = std::min(buffers.tile_k, size_t(K) - k);
                auto* input = inputs + i * buffers.tile_m * buffers.tile_k;
                for (size_t row = 0; row < rows; ++row) {
                    auto* dst = input + row * buffers.tile_k;
                    std::copy_n(a + (m + row) * K + k, reduction, dst);
                    std::fill(dst + reduction, dst + buffers.tile_k, uint16_t(0));
                }
                std::fill(input + rows * buffers.tile_k, input + buffers.tile_m * buffers.tile_k, uint16_t(0));

                auto* slot = commands + i * stride;
                slot[buffers.weight_word] = E(0x0201, WeightAddressReg, uint32_t(b.dma_address(head, n, k)));
            }
            const int result = submit_chain(buffers, count);
            if (result != RK_NPU_OK) return result;

            // Accumulate each output tile in FP32 across its K blocks.
            for (size_t i = 0; i < count; ++i) {
                const size_t n = (first + i) / k_tiles * buffers.tile_n;
                const bool first_k = (first + i) % k_tiles == 0;
                const size_t cols = std::min(buffers.tile_n, size_t(N) - n);
                const auto* output = outputs + i * buffers.tile_m * buffers.tile_n;
                for (size_t row = 0; row < rows; ++row) {
                    auto* dst = c + (m + row) * N + n;
                    for (size_t col = 0; col < cols; ++col)
                        dst[col] = (first_k ? 0.0f : dst[col]) + output[row * buffers.tile_n + col];
                }
            }
        }
    }
    return RK_NPU_OK;
}

// FP16 DPU input packing uses tight 8-channel surfaces.
size_t half_surface_offset(size_t row, size_t col, size_t tile_m = TileM) {
    return (col / HalfSurfaceChannels * tile_m + row) * HalfSurfaceChannels + col % HalfSurfaceChannels;
}

// Packed-B address source: maps (N tile, K tile) to a DMA address across one
// or more GEM segments.  A single caller-owned device buffer is represented as
// one segment with tiles_per_segment = n_tiles*k_tiles.
struct BSource {
    const rk_npu_mem* segments;
    size_t segment_count;
    size_t tiles_per_segment;
    size_t tile_bytes;
    size_t k_tiles;

    uint64_t dma(size_t nt, size_t kt) const {
        const size_t tile = nt * k_tiles + kt;
        const size_t seg = tile / tiles_per_segment;
        const size_t off = (tile % tiles_per_segment) * tile_bytes;
        return segments[seg].dma_addr + off;
    }
};

template <typename Input, typename Accumulator, bool HalfOutput = false, typename Output, typename Epilogue>
int run_gemm(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
             const Input* a, const Input* b, Output* c, Epilogue epilogue,
             TilePrecision precision = std::is_same_v<Input, uint16_t> ? TilePrecision::FP16 : TilePrecision::INT8,
             rk_npu_fuse_op op = RK_NPU_FUSE_NONE, const uint16_t* operand = nullptr,
             TileBuffers* scratch = nullptr, bool transpose_b = false, const float* gelu_bias = nullptr,
             const BSource* resident_b = nullptr, size_t k_tile_override = 0, size_t tile_m = TileM, size_t tile_n = TileN,
             bool transpose_a = false, int lda = 0, int ldb = 0, int ldc = 0,
             size_t a_batch_stride = 0, size_t b_batch_stride = 0, size_t c_batch_stride = 0,
             bool b_broadcast = false, bool copy_output = true,
             const rk_npu_mem* device_a = nullptr, bool reuse_b = false) {
    if (!domain || !domain->ctx || M <= 0 || N <= 0 || K <= 0 || batches <= 0 ||
        (!a && !device_a) || (!b && !resident_b && !reuse_b) || (!c && copy_output))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (uint64_t(M) * K > PTRDIFF_MAX / sizeof(*a) / batches ||
        uint64_t(K) * N > PTRDIFF_MAX / sizeof(*b) / batches ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c) / batches)
        return RK_NPU_ERR_PARAM;
    const int a_ld = lda > 0 ? lda : (transpose_a ? M : K);
    const int b_ld = ldb > 0 ? ldb : (transpose_b ? K : N);
    const int c_ld = ldc > 0 ? ldc : N;
    if (a_ld < (transpose_a ? M : K) || b_ld < (transpose_b ? K : N) || c_ld < N)
        return RK_NPU_ERR_PARAM;
    const size_t a_bstride = a_batch_stride ? a_batch_stride :
                             (transpose_a ? size_t(K) * a_ld : size_t(M) * a_ld);
    const size_t b_bstride = b_batch_stride ? b_batch_stride :
                             (transpose_b ? size_t(N) * b_ld : size_t(K) * b_ld);
    const size_t c_bstride = c_batch_stride ? c_batch_stride : size_t(M) * c_ld;

    const bool want_wide = (tile_m == TileM && tile_n == TileN && k_tile_override == 0) &&
                           !HalfOutput &&
                           std::getenv("RK_NPU_GEMM_NO_WIDE") == nullptr &&
                           precision == TilePrecision::FP16 && op == RK_NPU_FUSE_NONE &&
                           !gelu_bias && !transpose_a && !transpose_b && batches == 1 &&
                           !scratch && K % 32 == 0 && N % 8 == 0 && N >= 256 && N <= 65535;
    if (want_wide) {
        tile_n = size_t(N);
        const size_t chunk = std::min(MaxWideTileM, (192 * 1024) / (size_t(K) * 2));
        size_t rows = std::min<size_t>(size_t(M), chunk);
        rows = std::max<size_t>(16, rows / 16 * 16);
        tile_m = rows;
    }
    // The wide chain shares one packed B across all tasks.
    const bool per_batch_device_b = device_a && batches > 1 && !b_broadcast && !resident_b;
    const bool wide = !per_batch_device_b && (want_wide ||
                      (scratch ? scratch->wide
                               : (tile_n == size_t(N) && tile_n >= 256)));
    const size_t element_size = k_element_size(precision);
    const size_t tile_k_cap = k_tile_cap_for(tile_m, tile_n, precision);
    size_t tile_k = wide ? size_t(K) :
                    k_tile_override ? k_tile_override : reduction_tile(K, precision);
    if (!wide && tile_k > tile_k_cap) tile_k = tile_k_cap;
    if (tile_k < 1) tile_k = 1;
    const size_t weight_tile_n = precision == TilePrecision::INT8 ? 16 : 8;
    const size_t weight_tile_k = precision == TilePrecision::TF32 ? Tf32TileK : TileK;
    const size_t k_tiles = (size_t(K) + tile_k - 1) / tile_k;
    const size_t n_tiles = (size_t(N) + tile_n - 1) / tile_n;
    const size_t m_tiles = (size_t(M) + tile_m - 1) / tile_m;
    if (device_a) {
        const size_t need = m_tiles * tile_m * size_t(K) * sizeof(Input);
        const size_t batch_need = size_t(batches - 1) * a_bstride * sizeof(Input) + need;
        if (k_tiles != 1 || size_t(M) % tile_m || tile_k != size_t(K) ||
            device_a->iommu_domain_id != domain->id ||
            device_a->dma_addr % 64 != 0 || device_a->size < batch_need ||
            device_a->dma_addr > UINT32_MAX ||
            device_a->size - 1 > UINT32_MAX - device_a->dma_addr)
            return RK_NPU_ERR_PARAM;
    }
    const size_t per_matrix = m_tiles * n_tiles;
    TileBuffers local{domain->ctx};
    auto& buffers = scratch ? *scratch : local;
    // Scratch users can vary M/N/batch between calls. Keep their full chain.
    size_t slots = scratch ? ChainSlots : std::min(ChainSlots,
        std::min(per_matrix, ChainSlots) * std::min(k_tiles, ChainSlots) * std::min(size_t(batches), ChainSlots));
    if (wide) {
        slots = std::min<size_t>(ChainSlots, std::max<size_t>(1, m_tiles * size_t(batches)));
    } else {
        const size_t k_bytes = tile_k * element_size;
        const size_t operand_offset = tile_m * k_bytes;
        const size_t weight_offset = operand_offset + (tile_m * tile_n * sizeof(uint16_t));
        const size_t weight_bytes = tile_n * k_bytes;
        const size_t a_bytes = (op != RK_NPU_FUSE_NONE) ? weight_offset + weight_bytes :
                               operand_offset + (gelu_bias ? (tile_n * sizeof(float)) : 0);
        const size_t b_bytes = (op != RK_NPU_FUSE_NONE) ? 0 : weight_bytes;
        const size_t c_bytes = tile_m * tile_n * sizeof(float);
        constexpr size_t max_dma_bytes = 512 * 1024;
        if (a_bytes) slots = std::min(slots, max_dma_bytes / a_bytes);
        if (b_bytes) slots = std::min(slots, max_dma_bytes / b_bytes);
        if (c_bytes) slots = std::min(slots, max_dma_bytes / c_bytes);
        if (slots < 1) slots = 1;
    }
    if (!buffers.commands.handle) {
        const int prepared = prepare_tile(domain, buffers, precision, tile_k, false,
                                          HalfOutput, op, slots, false, gelu_bias != nullptr, tile_m, tile_n, wide);
        if (prepared != RK_NPU_OK) return prepared;
    } else if (buffers.tile_m != tile_m || buffers.tile_n != tile_n ||
               buffers.tile_k != tile_k || buffers.wide != wide) {
        return RK_NPU_ERR_PARAM;
    }

    struct Tile { size_t batch, m, n, k; };
    Tile queued[ChainSlots];
    size_t count = 0;
    std::vector<Accumulator> partial(k_tiles > 1 ? size_t(tile_m) * tile_n : 0);
    using TileOutput = std::conditional_t<HalfOutput, uint16_t, Accumulator>;
    const auto flush = [&]() -> int {
        /* On this driver/mapping, NPU-written output is visible to the CPU
         * without an explicit FROM_DEVICE sync (verified with an 8 MiB C
         * buffer and changing A).  RK_NPU_GEMM_C_SYNC=1 forces the
         * conservative sync. */
        const bool sync_c = copy_output &&
                            (!wide || std::getenv("RK_NPU_GEMM_C_SYNC") != nullptr);
        buffers.full_tasks = (wide && count > 2) ? 2 : 0;
        buffers.patch_words = (wide && count > 2) ? (buffers.fuse_add ? 14 : 13) : 0;
        const int rc = submit_chain(buffers, count, sync_c, device_a == nullptr);
        if (rc != RK_NPU_OK) return rc;
        if (!copy_output) {
            count = 0;
            return RK_NPU_OK;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto [batch, m, n, k] = queued[i];
            const size_t rows = std::min(tile_m, size_t(M) - m);
            const size_t cols = std::min(tile_n, size_t(N) - n);
            const auto* output = reinterpret_cast<const TileOutput*>(
                static_cast<const char*>(buffers.c.vaddr) + i * buffers.c_stride);
            if constexpr (!HalfOutput && std::is_same_v<Input, uint16_t> &&
                          std::is_same_v<Output, float>) {
                if (op == RK_NPU_FUSE_NONE && !gelu_bias && k_tiles == 1 &&
                    n == 0 && tile_n == size_t(N) && cols == tile_n && c_ld == N) {
                    std::memcpy(c + size_t(batch) * c_bstride + size_t(m) * size_t(N),
                                output, rows * size_t(N) * sizeof(float));
                    continue;
                }
            }
            for (size_t row = 0; row < rows; ++row) {
                const size_t offset = size_t(batch) * c_bstride + size_t(m + row) * c_ld + n;
                if constexpr (!HalfOutput && std::is_same_v<Input, uint16_t> &&
                              std::is_same_v<Output, float>) {
                    if (op == RK_NPU_FUSE_NONE && !gelu_bias && k_tiles == 1) {
                        std::memcpy(c + offset, output + row * tile_n, cols * sizeof(float));
                        continue;
                    }
                }
                for (size_t col = 0; col < cols; ++col) {
                    if constexpr (HalfOutput) {
                        c[offset + col] = output[row * tile_n + col];
                    } else {
                        if (k_tiles == 1) {
                            c[offset + col] = epilogue(output[row * tile_n + col], offset + col, n + col);
                        } else {
                            auto& sum = partial[size_t(row) * tile_n + col];
                            sum = (k == 0 ? Accumulator{} : sum) + output[row * tile_n + col];
                            if (k + tile_k >= size_t(K)) c[offset + col] = epilogue(sum, offset + col, n + col);
                        }
                    }
                }
            }
        }
        count = 0;
        return RK_NPU_OK;
    };

    bool b_packed = false;
    for (size_t batch = 0; batch < size_t(batches); ++batch) {
        const auto* batch_a = device_a ? nullptr :
                              (a ? a + batch * a_bstride : nullptr);
        const auto* batch_b = b ? (b_broadcast ? b : b + batch * b_bstride) : nullptr;
        for (size_t m = 0; m < size_t(M); m += tile_m) {
            const size_t rows = std::min(tile_m, size_t(M) - m);
            for (size_t n = 0; n < size_t(N); n += tile_n) {
                const size_t cols = std::min(tile_n, size_t(N) - n);
                for (size_t k = 0; k < size_t(K); k += tile_k) {
                    const size_t reduction = std::min(tile_k, size_t(K) - k);
                    auto* packed_a = reinterpret_cast<Input*>(static_cast<char*>(buffers.a.vaddr) + count * buffers.a_stride);
                    Input* packed_b_slot = nullptr;
                    if (operand) {
                        auto* packed_operand = packed_a + tile_m * tile_k;
                        std::fill_n(packed_operand, tile_m * tile_n, Input{});
                        for (size_t row = 0; row < rows; ++row) {
                            const auto* src = operand + size_t(batch) * c_bstride + size_t(m + row) * c_ld + n;
                            for (size_t col = 0; col < cols; ++col)
                                packed_operand[half_surface_offset(row, col, tile_m)] = src[col];
                        }
                        packed_b_slot = packed_operand + tile_m * tile_n;
                    } else if (!resident_b) {
                        packed_b_slot = reinterpret_cast<Input*>(static_cast<char*>(buffers.b.vaddr) + count * buffers.b_stride);
                    }
                    if (gelu_bias) {
                        auto* channel_bias = reinterpret_cast<float*>(packed_a + tile_m * tile_k);
                        std::copy_n(gelu_bias + n, cols, channel_bias);
                        std::fill(channel_bias + cols, channel_bias + tile_n, 0.0f);
                    }
                    if (!device_a && (rows != tile_m || reduction != tile_k))
                        std::fill_n(packed_a, tile_m * tile_k, Input{});
                    if (device_a) {
                        auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
                        const uint64_t a_dma = device_a->dma_addr +
                                               (size_t(batch) * a_bstride +
                                                size_t(m) * size_t(K)) * sizeof(Input);
                        words[count * buffers.command_stride + buffers.input_word] =
                            E(0x0201, InputAddressReg, uint32_t(a_dma));
                    } else if (transpose_a) {
                        for (size_t row = 0; row < rows; ++row)
                            for (size_t z = 0; z < reduction; ++z)
                                packed_a[row * tile_k + z] = batch_a[(k + z) * a_ld + m + row];
                    } else if (a_ld == int(K) && reduction == tile_k) {
                        std::memcpy(packed_a, batch_a + size_t(m) * size_t(K),
                                    rows * tile_k * sizeof(Input));
                        if (rows < tile_m)
                            std::fill_n(packed_a + rows * tile_k,
                                        (tile_m - rows) * tile_k, Input{});
                    } else {
                        for (size_t row = 0; row < rows; ++row)
                            std::copy_n(batch_a + (m + row) * a_ld + k, reduction, packed_a + row * tile_k);
                    }
                    if (!resident_b && !reuse_b) {
                        if (!wide || !b_packed) {
                            if (cols != tile_n || reduction != tile_k) std::fill_n(packed_b_slot, tile_n * tile_k, Input{});
                            for (size_t start = 0; start < reduction; start += weight_tile_k) {
                                const size_t span = std::min(weight_tile_k, reduction - start);
                                for (size_t col = 0; col < cols; ++col) {
                                    const size_t surface = col / weight_tile_n * tile_k + start;
                                    auto* dst = packed_b_slot + surface * weight_tile_n + col % weight_tile_n * weight_tile_k;
                                    if (transpose_b) {
                                        std::copy_n(batch_b + (n + col) * b_ld + k + start, span, dst);
                                    } else {
                                        const auto* src = batch_b + (k + start) * b_ld + n + col;
                                        for (size_t inner = 0; inner < span; ++inner) dst[inner] = src[inner * b_ld];
                                    }
                                }
                            }
                            if (wide) {
                                const int sync_rc = rk_npu_mem_sync(
                                    domain->ctx, &buffers.b, RK_NPU_SYNC_TO_DEVICE);
                                if (sync_rc != RK_NPU_OK) return sync_rc;
                                b_packed = true;
                            }
                        }
                    } else if (resident_b) {
                        const size_t nt = n / tile_n;
                        const size_t kt = k / tile_k;
                        auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
                        words[count * buffers.command_stride + buffers.weight_word] =
                            E(0x0201, WeightAddressReg, uint32_t(resident_b->dma(nt, kt)));
                    }
                    if (!resident_b && !operand) {
                        auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
                        words[count * buffers.command_stride + buffers.weight_word] =
                            E(0x0201, WeightAddressReg,
                              uint32_t(buffers.b.dma_addr + count * buffers.b_stride));
                    }
                    if (wide && count >= 2) {
                        /* The vendor chain reuses the CNA/DPU setup from the
                         * second full task and patches only addresses and the
                         * output cube for the remaining M chunks. */
                        auto* slot = static_cast<uint64_t*>(buffers.commands.vaddr) +
                                     count * buffers.command_stride;
                        const uint64_t b_dma = resident_b ? resident_b->dma(0, 0)
                                                          : buffers.b.dma_addr;
                        const uint64_t a_dma = device_a
                            ? device_a->dma_addr + (batch * a_bstride + m * size_t(K)) * sizeof(Input)
                            : buffers.a.dma_addr + count * buffers.a_stride;
                        const uint64_t c_dma = buffers.c.dma_addr + count * buffers.c_stride;
                        const uint64_t operand_dma = buffers.fuse_add
                            ? buffers.operand.dma_addr + count * buffers.operand_stride : 0;
                        const uint64_t patch[] = {
                            E(0x0201, 0x1004, 0x0000000e),
                            E(0x0801, 0x3004, 0x0000000e),
                            E(0x0201, 0x1038, 0x00000008),
                            E(0x1001, 0x4004, 0x0000000e),
                            E(0x0201, 0x1078, 0x00010000 | uint32_t(tile_m)),
                            E(0x0201, 0x107c, uint32_t(tile_k)),
                            E(0x0201, InputAddressReg, uint32_t(a_dma)),
                            E(0x0201, WeightAddressReg, uint32_t(b_dma)),
                            E(0x1001, OutputAddressReg, uint32_t(c_dma)),
                            E(0x1001, 0x4030, (uint32_t(tile_n - 1) << 16) | 1),
                            E(0x1001, 0x4034, uint32_t(tile_m - 1) << 16),
                            buffers.fuse_add ? E(0x2001, 0x5038, uint32_t(operand_dma))
                                             : E(0x0000, 0x0000, 0x00000000),
                            E(0x0401, 0x8028, 0x0000000c),
                            E(0x0401, 0x802c, 0xffffffff),
                        };
                        static_assert(std::size(patch) == 14);
                        std::copy_n(patch, 14, slot);
                    }
                    queued[count++] = {batch, m, n, k};
                    if (count == slots) {
                        const int rc = flush();
                        if (rc != RK_NPU_OK) return rc;
                    }
                }
            }
        }
    }
    return count ? flush() : RK_NPU_OK;
}

int32_t signed_accumulator(uint32_t bits) {
    int32_t value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct PlanImpl {
    rk_npu_iommu_domain* domain;
    int M = 0, N = 0, K = 0;
    size_t tile_k = 0, slots = 0, m_tiles = 0, n_tiles = 0, k_tiles = 0;
    size_t tile_m = TileM, tile_n = TileN;
    TileBuffers buffers;
    rk_npu_rk3562_packed_b* owned_b = nullptr;
    bool dynamic_b = true;
    bool half_output = false;
    int op = 0;
    int gelu = 0;

    explicit PlanImpl(rk_npu_iommu_domain* d) : domain(d), buffers{d->ctx} {}
    ~PlanImpl() {
        if (owned_b) rk_npu_rk3562_packed_b_free(owned_b);
    }
};

}  // namespace

struct rk_npu_rk3562_gemm_plan {
    void* impl;
};

struct PackedBImpl {
    rk_npu_iommu_domain* domain;
    int N = 0, K = 0;
    size_t tile_k = 0, tile_n = 0, n_tiles = 0, k_tiles = 0;
    size_t tile_bytes = 0, tiles_per_segment = 0;
    TilePrecision precision = TilePrecision::FP16;
    int weight_bits = 8;
    std::vector<rk_npu_mem> segments;
    bool uploaded = false;
    mutable TileBuffers scratch;

    explicit PackedBImpl(rk_npu_iommu_domain* d) : domain(d), scratch{d->ctx} {}
    ~PackedBImpl() {
        for (auto& segment : segments)
            if (segment.handle) rk_npu_mem_free(domain->ctx, &segment);
    }
};

struct rk_npu_rk3562_packed_b {
    void* impl;
};

struct rk_npu_rk3562_quant_b {
    void* impl;
};

extern "C" int rk_npu_rk3562_i8i8i32(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const int8_t* a, const int8_t* b, int32_t* c) {
    return run_gemm<int8_t, uint32_t>(domain, M, N, K, 1, a, b, c,
        [](uint32_t value, size_t, size_t) { return signed_accumulator(value); });
}

extern "C" int rk_npu_rk3562_i8i8f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const int8_t* a, const int8_t* b, float* c) {
    return run_gemm<int8_t, uint32_t>(domain, M, N, K, batches, a, b, c,
        [](uint32_t value, size_t, size_t) { return float(signed_accumulator(value)); });
}

extern "C" int rk_npu_rk3562_f16f16f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, float* c) {
    return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; });
}

/* Same batched FP16 GEMM with B stored as [N][K] (dot-product rows, the
 * natural attention-key layout).  One submit carries up to ChainSlots tasks,
 * so a whole head batch runs per submit instead of one head per submit. */
extern "C" int rk_npu_rk3562_f16f16f32_tb(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, float* c) {
    /* Only M x N tile shapes are useful here (attention score blocks); keeping
     * tile_m at the 256-row default would pad every 128-row query block. */
    const size_t tm = size_t(M) <= 256 ? size_t(M) : TileM;
    const size_t tn = size_t(N) <= 256 ? size_t(N) : TileN;
    return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, nullptr, /*transpose_b=*/true, nullptr, nullptr,
        0, tm, tn);
}

extern "C" int rk_npu_rk3562_f16_chain(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_f16_chain_item* items, int count) {
    if (!domain || !domain->ctx || domain->id != 0 || !items || count <= 0)
        return RK_NPU_ERR_PARAM;

    struct Scratch {
        std::unique_ptr<TileBuffers> tb;
        int M, N, K;
        float* C;
    };
    struct Guard {
        std::vector<DeferredChain>* prev;
        explicit Guard(std::vector<DeferredChain>* p) : prev(g_deferred_chains) {
            g_deferred_chains = p;
        }
        ~Guard() { g_deferred_chains = prev; }
    };

    std::vector<Scratch> scratch;
    std::vector<DeferredChain> deferred;
    Guard guard(&deferred);
    try {
        for (int i = 0; i < count; ++i) {
            const auto& it = items[i];
            if (it.M <= 0 || it.N <= 0 || it.K <= 0 || !it.A || !it.B || !it.C)
                return RK_NPU_ERR_PARAM;
            const size_t tm = std::max<size_t>(16, std::min<size_t>(256, (size_t(it.M) + 15) / 16 * 16));
            const size_t tn = std::max<size_t>(8, std::min<size_t>(256, (size_t(it.N) + 7) / 8 * 8));
            std::unique_ptr<TileBuffers> tb(new TileBuffers{domain->ctx});
            const size_t before = deferred.size();
            const int rc = run_gemm<uint16_t, float>(
                domain, it.M, it.N, it.K, 1, it.A, it.B, it.C,
                [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
                RK_NPU_FUSE_NONE, nullptr, tb.get(), false, nullptr, nullptr,
                0, tm, tn, false, 0, 0, 0, 0, 0, 0, false, /*copy_output=*/false,
                nullptr);
            if (rc) return rc;
            if (deferred.size() != before + 1 || tb->tile_m < size_t(it.M) ||
                tb->tile_n < size_t(it.N) || tb->tile_k < size_t(it.K))
                return RK_NPU_ERR_PARAM;
            scratch.push_back({std::move(tb), it.M, it.N, it.K, it.C});
        }
    } catch (const std::bad_alloc&) {
        return RK_NPU_ERR_NOMEM;
    }

    std::vector<std::vector<uint64_t>> bodies;
    std::vector<int> bases;
    int qwords = 0;
    for (const auto& d : deferred) {
        for (size_t i = 0; i < d.count; ++i) {
            const uint64_t* src = d.body + i * d.stride;
            bodies.emplace_back(src, src + d.body_words);
            bases.push_back(qwords);
            qwords += int((d.body_words + 4 + 1) & ~size_t(1));
        }
    }
    const size_t total = bodies.size();
    if (!total) return RK_NPU_ERR_PARAM;

    rk_npu_mem arena{};
    rk_npu_mem task{};
    int rc = rk_npu_mem_alloc(domain, size_t(qwords) * sizeof(uint64_t),
                              RK_NPU_MEM_REGCMD_PAGED, &arena);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, total * sizeof(rknpu_task), RK_NPU_MEM_TASK_PAGED, &task);
    if (rc == RK_NPU_OK) {
        rknpu2_matmul_open::detail::write_chain(
            static_cast<uint64_t*>(arena.vaddr), static_cast<rknpu_task*>(task.vaddr),
            arena.dma_addr, bodies, bases, {0xdu, 0u, 0xdu});
        rc = sync_prefix(domain->ctx, arena, size_t(qwords) * sizeof(uint64_t),
                         RK_NPU_SYNC_TO_DEVICE);
        if (rc == RK_NPU_OK)
            rc = sync_prefix(domain->ctx, task, total * sizeof(rknpu_task),
                             RK_NPU_SYNC_TO_DEVICE);
    }
    if (rc == RK_NPU_OK)
        rc = rknpu2_matmul_open::detail::do_submit(
            domain->ctx->fd, task.obj_addr, int(total), 0, 6000, true);
    if (rc == RK_NPU_OK) {
        for (auto& s : scratch) {
            TileBuffers& tb = *s.tb;
            rc = sync_prefix(domain->ctx, tb.c, tb.tile_m * tb.tile_n * sizeof(float),
                             RK_NPU_SYNC_FROM_DEVICE);
            if (rc != RK_NPU_OK) break;
            const auto* src = static_cast<const float*>(tb.c.vaddr);
            for (int row = 0; row < s.M; ++row)
                std::memcpy(s.C + size_t(row) * s.N, src + size_t(row) * tb.tile_n,
                            size_t(s.N) * sizeof(float));
        }
    }
    if (task.handle) rk_npu_mem_free(domain->ctx, &task);
    if (arena.handle) rk_npu_mem_free(domain->ctx, &arena);
    return rc;
}

struct rk_npu_rk3562_f16_chain_ws {
    rk_npu_iommu_domain* domain = nullptr;
    std::vector<std::unique_ptr<TileBuffers>> tb;
    std::vector<int> M, N, K;
    std::vector<int> bases;
    std::vector<size_t> body_words;
    std::vector<int> tile_m, tile_n;
    rk_npu_mem arena{}, task{};
    int total = 0;
};

extern "C" rk_npu_rk3562_f16_chain_ws* rk_npu_rk3562_f16_chain_ws_create(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_f16_chain_item* items, int count) {
    if (!domain || !domain->ctx || domain->id != 0 || !items || count <= 0)
        return nullptr;
    auto* ws = new (std::nothrow) rk_npu_rk3562_f16_chain_ws();
    if (!ws) return nullptr;
    ws->domain = domain;

    struct Guard {
        std::vector<DeferredChain>* prev;
        explicit Guard(std::vector<DeferredChain>* p) : prev(g_deferred_chains) {
            g_deferred_chains = p;
        }
        ~Guard() { g_deferred_chains = prev; }
    };
    std::vector<DeferredChain> deferred;
    Guard guard(&deferred);
    try {
        for (int i = 0; i < count; ++i) {
            const auto& it = items[i];
            if (it.M <= 0 || it.N <= 0 || it.K <= 0 || !it.A || !it.B || !it.C) {
                rk_npu_rk3562_f16_chain_ws_free(ws);
                return nullptr;
            }
            const size_t tm = std::max<size_t>(16, std::min<size_t>(256, (size_t(it.M) + 15) / 16 * 16));
            const size_t tn = std::max<size_t>(8, std::min<size_t>(256, (size_t(it.N) + 7) / 8 * 8));
            std::unique_ptr<TileBuffers> tb(new TileBuffers{domain->ctx});
            const size_t before = deferred.size();
            const int rc = run_gemm<uint16_t, float>(
                domain, it.M, it.N, it.K, 1, it.A, it.B, it.C,
                [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
                RK_NPU_FUSE_NONE, nullptr, tb.get(), false, nullptr, nullptr,
                0, tm, tn, false, 0, 0, 0, 0, 0, 0, false, /*copy_output=*/false,
                nullptr);
            if (rc || deferred.size() != before + 1 || tb->tile_m < size_t(it.M) ||
                tb->tile_n < size_t(it.N) || tb->tile_k < size_t(it.K)) {
                rk_npu_rk3562_f16_chain_ws_free(ws);
                return nullptr;
            }
            ws->tile_m.push_back(int(tb->tile_m));
            ws->tile_n.push_back(int(tb->tile_n));
            ws->tb.push_back(std::move(tb));
            ws->M.push_back(it.M);
            ws->N.push_back(it.N);
            ws->K.push_back(it.K);
        }
    } catch (const std::bad_alloc&) {
        rk_npu_rk3562_f16_chain_ws_free(ws);
        return nullptr;
    }

    std::vector<std::vector<uint64_t>> bodies;
    int qwords = 0;
    for (const auto& d : deferred) {
        for (size_t i = 0; i < d.count; ++i) {
            const uint64_t* src = d.body + i * d.stride;
            bodies.emplace_back(src, src + d.body_words);
            ws->bases.push_back(qwords);
            ws->body_words.push_back(d.body_words);
            qwords += int((d.body_words + 4 + 1) & ~size_t(1));
        }
    }
    ws->total = int(bodies.size());
    if (!ws->total) {
        rk_npu_rk3562_f16_chain_ws_free(ws);
        return nullptr;
    }
    int rc = rk_npu_mem_alloc(domain, size_t(qwords) * sizeof(uint64_t),
                              RK_NPU_MEM_REGCMD_PAGED, &ws->arena);
    if (rc == RK_NPU_OK)
        rc = rk_npu_mem_alloc(domain, size_t(ws->total) * sizeof(rknpu_task),
                              RK_NPU_MEM_TASK_PAGED, &ws->task);
    if (rc == RK_NPU_OK) {
        rknpu2_matmul_open::detail::write_chain(
            static_cast<uint64_t*>(ws->arena.vaddr), static_cast<rknpu_task*>(ws->task.vaddr),
            ws->arena.dma_addr, bodies, ws->bases, {0xdu, 0u, 0xdu});
        rc = sync_prefix(domain->ctx, ws->arena, size_t(qwords) * sizeof(uint64_t),
                         RK_NPU_SYNC_TO_DEVICE);
        if (rc == RK_NPU_OK)
            rc = sync_prefix(domain->ctx, ws->task, size_t(ws->total) * sizeof(rknpu_task),
                             RK_NPU_SYNC_TO_DEVICE);
    }
    if (rc != RK_NPU_OK) {
        rk_npu_rk3562_f16_chain_ws_free(ws);
        return nullptr;
    }
    return ws;
}

static int chain_ws_run_impl(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count, bool reuse_b) {
    if (!ws || !items || count != int(ws->tb.size())) return RK_NPU_ERR_PARAM;
    struct Guard {
        std::vector<DeferredChain>* prev;
        explicit Guard(std::vector<DeferredChain>* p) : prev(g_deferred_chains) {
            g_deferred_chains = p;
        }
        ~Guard() { g_deferred_chains = prev; }
    };
    std::vector<DeferredChain> ignored;
    Guard guard(&ignored);
    for (int i = 0; i < count; ++i) {
        const auto& it = items[i];
        if (it.M != ws->M[size_t(i)] || it.N != ws->N[size_t(i)] ||
            it.K != ws->K[size_t(i)] || !it.A || (!reuse_b && !it.B) || !it.C)
            return RK_NPU_ERR_PARAM;
        const size_t tm = std::max<size_t>(16, std::min<size_t>(256, (size_t(it.M) + 15) / 16 * 16));
        const size_t tn = std::max<size_t>(8, std::min<size_t>(256, (size_t(it.N) + 7) / 8 * 8));
        const int rc = run_gemm<uint16_t, float>(
            ws->domain, it.M, it.N, it.K, 1, it.A,
            reuse_b ? static_cast<const uint16_t*>(nullptr) : it.B, it.C,
            [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
            RK_NPU_FUSE_NONE, nullptr, ws->tb[size_t(i)].get(), false, nullptr, nullptr,
            0, tm, tn, false, 0, 0, 0, 0, 0, 0, false, /*copy_output=*/false,
            nullptr, reuse_b);
        if (rc) return rc;
    }
    int rc = rknpu2_matmul_open::detail::do_submit(
        ws->domain->ctx->fd, ws->task.obj_addr, ws->total, 0, 6000, true);
    if (rc != RK_NPU_OK) return rc;
    for (int i = 0; i < count; ++i) {
        TileBuffers& tb = *ws->tb[size_t(i)];
        rc = sync_prefix(ws->domain->ctx, tb.c, tb.tile_m * tb.tile_n * sizeof(float),
                         RK_NPU_SYNC_FROM_DEVICE);
        if (rc != RK_NPU_OK) return rc;
        const auto* src = static_cast<const float*>(tb.c.vaddr);
        for (int row = 0; row < items[i].M; ++row)
            std::memcpy(items[i].C + size_t(row) * items[i].N,
                        src + size_t(row) * tb.tile_n, size_t(items[i].N) * sizeof(float));
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_f16_chain_ws_run(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count) {
    return chain_ws_run_impl(ws, items, count, false);
}

extern "C" int rk_npu_rk3562_f16_chain_ws_run_resident_b(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count) {
    return chain_ws_run_impl(ws, items, count, true);
}

extern "C" int rk_npu_rk3562_f16_chain_ws_run_dev_c(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_dev_item* items,
    int count) {
    if (!ws || !items || count != int(ws->tb.size())) return RK_NPU_ERR_PARAM;
    struct Guard {
        std::vector<DeferredChain>* prev;
        explicit Guard(std::vector<DeferredChain>* p) : prev(g_deferred_chains) {
            g_deferred_chains = p;
        }
        ~Guard() { g_deferred_chains = prev; }
    };
    std::vector<DeferredChain> ignored;
    Guard guard(&ignored);
    for (int i = 0; i < count; ++i) {
        const auto& it = items[i];
        if (it.M != ws->M[size_t(i)] || it.N != ws->N[size_t(i)] ||
            it.K != ws->K[size_t(i)] || !it.A || !it.B || !it.C)
            return RK_NPU_ERR_PARAM;
        const size_t need = size_t(ws->tile_m[size_t(i)]) * size_t(ws->tile_n[size_t(i)]) * sizeof(float);
        if (!it.C->vaddr || it.C->size < need || it.C->iommu_domain_id != ws->domain->id ||
            (it.C->dma_addr & 15) || ws->tile_n[size_t(i)] != it.N)
            return RK_NPU_ERR_PARAM;
        const size_t tm = std::max<size_t>(16, std::min<size_t>(256, (size_t(it.M) + 15) / 16 * 16));
        const size_t tn = std::max<size_t>(8, std::min<size_t>(256, (size_t(it.N) + 7) / 8 * 8));
        const int rc = run_gemm<uint16_t, float>(
            ws->domain, it.M, it.N, it.K, 1, it.A, it.B, static_cast<float*>(nullptr),
            [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
            RK_NPU_FUSE_NONE, nullptr, ws->tb[size_t(i)].get(), false, nullptr, nullptr,
            0, tm, tn, false, 0, 0, 0, 0, 0, 0, false, /*copy_output=*/false,
            nullptr);
        if (rc) return rc;
    }

    auto* words = static_cast<uint64_t*>(ws->arena.vaddr);
    for (int i = 0; i < count; ++i) {
        uint64_t* body = words + ws->bases[size_t(i)];
        for (size_t j = 0; j < ws->body_words[size_t(i)]; ++j)
            if ((body[j] & 0xffff) == OutputAddressReg)
                body[j] = E(0x1001, OutputAddressReg, uint32_t(items[i].C->dma_addr));
    }
    int rc = sync_prefix(ws->domain->ctx, ws->arena, ws->arena.size, RK_NPU_SYNC_TO_DEVICE);
    if (rc == RK_NPU_OK)
        rc = rknpu2_matmul_open::detail::do_submit(
            ws->domain->ctx->fd, ws->task.obj_addr, ws->total, 0, 6000, true);

    /* Restore the cached host-output addresses for the next ws_run. */
    for (int i = 0; i < count; ++i) {
        uint64_t* body = words + ws->bases[size_t(i)];
        for (size_t j = 0; j < ws->body_words[size_t(i)]; ++j)
            if ((body[j] & 0xffff) == OutputAddressReg)
                body[j] = E(0x1001, OutputAddressReg,
                            uint32_t(ws->tb[size_t(i)]->c.dma_addr));
    }
    (void)sync_prefix(ws->domain->ctx, ws->arena, ws->arena.size, RK_NPU_SYNC_TO_DEVICE);
    return rc;
}

extern "C" void rk_npu_rk3562_f16_chain_ws_free(rk_npu_rk3562_f16_chain_ws* ws) {
    if (!ws) return;
    if (ws->task.handle) rk_npu_mem_free(ws->domain->ctx, &ws->task);
    if (ws->arena.handle) rk_npu_mem_free(ws->domain->ctx, &ws->arena);
    ws->tb.clear();
    delete ws;
}

rk_npu_rk3562_packed_b* packed_b_create_impl(
    rk_npu_iommu_domain* domain, int N, int K, size_t tile_k, size_t tile_n,
    size_t segment_bytes, TilePrecision precision = TilePrecision::FP16,
    int weight_bits = 8) {
    if (!domain || !domain->ctx || N <= 0 || K <= 0 || tile_k == 0) return nullptr;
    if (tile_n < 8 || tile_n > 65536 || tile_n % 8 != 0) return nullptr;
    if (precision == TilePrecision::INT8) {
        if ((weight_bits != 4 && weight_bits != 8) || tile_n % 16 != 0) return nullptr;
    } else if (precision != TilePrecision::FP16) {
        return nullptr;
    }
    if (segment_bytes == 0) segment_bytes = 512 * 1024;
    const bool wide = tile_n == size_t(N) && tile_n >= 256;
    auto* p = new (std::nothrow) PackedBImpl(domain);
    if (!p) return nullptr;
    p->N = N; p->K = K;
    p->tile_k = tile_k;
    p->tile_n = tile_n;
    p->precision = precision;
    p->weight_bits = weight_bits;
    p->n_tiles = (size_t(N) + tile_n - 1) / tile_n;
    p->k_tiles = (size_t(K) + tile_k - 1) / tile_k;
    const size_t element_size = k_element_size(precision);
    p->tile_bytes = tile_n * tile_k * element_size;
    if (segment_bytes < p->tile_bytes) segment_bytes = p->tile_bytes;
    p->tiles_per_segment = p->tile_bytes ? segment_bytes / p->tile_bytes : 0;
    if (p->tile_bytes == 0 || p->tiles_per_segment == 0) { delete p; return nullptr; }
    const size_t total_tiles = p->n_tiles * p->k_tiles;
    const size_t segment_count = (total_tiles + p->tiles_per_segment - 1) / p->tiles_per_segment;
    p->segments.resize(segment_count, rk_npu_mem{});
    for (size_t i = 0; i < segment_count; ++i) {
        const size_t tiles_here = std::min(p->tiles_per_segment,
                                           total_tiles - i * p->tiles_per_segment);
        const size_t bytes = tiles_here * p->tile_bytes;
        const uint32_t b_flags = wide ? WideDataFlags : RK_NPU_MEM_DATA_DEFAULT;
        if (rk_npu_mem_alloc(domain, bytes, b_flags, &p->segments[i]) != RK_NPU_OK) {
            delete p;
            return nullptr;
        }
    }
    auto* handle = new (std::nothrow) rk_npu_rk3562_packed_b{};
    if (!handle) { delete p; return nullptr; }
    handle->impl = p;
    return handle;
}

extern "C" rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create(
    rk_npu_iommu_domain* domain, int N, int K) {
    const size_t tile_k = resolve_k_tile(K, 0, 0, TilePrecision::FP16, TileM, TileN);
    if (!tile_k) return nullptr;
    return packed_b_create_impl(domain, N, K, tile_k, TileN, 512 * 1024);
}

extern "C" rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_ex(
    rk_npu_iommu_domain* domain, int N, int K, int k_tile) {
    const size_t tile_k = resolve_k_tile(K, k_tile, 0, TilePrecision::FP16, TileM, TileN);
    if (!tile_k) return nullptr;
    return packed_b_create_impl(domain, N, K, tile_k, TileN, 512 * 1024);
}

extern "C" rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_seg(
    rk_npu_iommu_domain* domain, int N, int K, int k_tile, size_t segment_bytes) {
    const size_t tile_k = resolve_k_tile(K, k_tile, 0, TilePrecision::FP16, TileM, TileN);
    if (!tile_k) return nullptr;
    return packed_b_create_impl(domain, N, K, tile_k, TileN, segment_bytes);
}

extern "C" rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_config(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_packed_b_config* cfg) {
    if (!cfg || cfg->N <= 0 || cfg->K <= 0) return nullptr;
    const size_t tile_m = cfg->tile_m ? size_t(cfg->tile_m) : TileM;
    const size_t tile_n = cfg->tile_n ? size_t(cfg->tile_n) : TileN;
    const bool wide = tile_n == size_t(cfg->N) && tile_n >= 256;
    if (tile_m < 16 || tile_m > (wide ? MaxWideTileM : 256u) ||
        (!wide && tile_m % 16 != 0)) return nullptr;
    if (tile_n < 8 || tile_n > 65536 || tile_n % 8 != 0) return nullptr;
    const size_t tile_k = wide ? size_t(cfg->K) :
        resolve_k_tile(cfg->K, cfg->k_tile, 0, TilePrecision::FP16, tile_m, tile_n);
    if (!tile_k) return nullptr;
    return packed_b_create_impl(domain, cfg->N, cfg->K, tile_k, tile_n,
                                cfg->segment_bytes);
}

template <typename Element>
int packed_b_upload_impl(PackedBImpl* p, const Element* b) {
    const size_t weight_tile_n = p->precision == TilePrecision::INT8 ? 16 : 8;
    const size_t weight_tile_k = TileK;
    for (size_t nt = 0; nt < p->n_tiles; ++nt) {
        for (size_t kt = 0; kt < p->k_tiles; ++kt) {
            const size_t tile_index = nt * p->k_tiles + kt;
            const size_t seg = tile_index / p->tiles_per_segment;
            const size_t off = (tile_index % p->tiles_per_segment) * p->tile_bytes;
            auto* tile = reinterpret_cast<Element*>(
                static_cast<char*>(p->segments[seg].vaddr) + off);
            std::fill_n(tile, p->tile_n * p->tile_k, Element(0));
            for (size_t start = 0; start < p->tile_k; start += weight_tile_k) {
                const size_t span = std::min(weight_tile_k, p->tile_k - start);
                const size_t abs_k = kt * p->tile_k + start;
                if (abs_k >= size_t(p->K)) break;
                const size_t valid = std::min(span, size_t(p->K) - abs_k);
                for (size_t col = 0; col < p->tile_n; ++col) {
                    const size_t src_col = nt * p->tile_n + col;
                    if (src_col >= size_t(p->N)) continue;
                    const size_t surface = col / weight_tile_n * p->tile_k + start;
                    auto* dst = tile + surface * weight_tile_n + col % weight_tile_n * weight_tile_k;
                    const auto* src = b + abs_k * size_t(p->N) + src_col;
                    for (size_t inner = 0; inner < valid; ++inner)
                        dst[inner] = src[inner * size_t(p->N)];
                }
            }
        }
    }
    for (auto& segment : p->segments) {
        const int rc = rk_npu_mem_sync(p->domain->ctx, &segment, RK_NPU_SYNC_TO_DEVICE);
        if (rc != RK_NPU_OK) return rc;
    }
    p->uploaded = true;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_packed_b_upload(
    rk_npu_rk3562_packed_b* packed_b, const uint16_t* b) {
    if (!packed_b || !packed_b->impl || !b) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PackedBImpl*>(packed_b->impl);
    if (p->precision != TilePrecision::FP16) return RK_NPU_ERR_PARAM;
    return packed_b_upload_impl(p, b);
}

extern "C" rk_npu_rk3562_quant_b* rk_npu_rk3562_quant_b_create(
    rk_npu_iommu_domain* domain, int N, int K, int weight_bits, int k_tile, int tile_n) {
    if ((weight_bits != 4 && weight_bits != 8) || N <= 0 || K <= 0) return nullptr;
    const size_t tn = tile_n ? size_t(tile_n) : TileN;
    if (tn < 16 || tn > 256 || tn % 16 != 0) return nullptr;
    const size_t tk = resolve_k_tile(K, k_tile, 0, TilePrecision::INT8, TileM, tn);
    if (!tk) return nullptr;
    auto* created = packed_b_create_impl(domain, N, K, tk, tn, 512 * 1024,
                                         TilePrecision::INT8, weight_bits);
    if (!created) return nullptr;
    auto* handle = new (std::nothrow) rk_npu_rk3562_quant_b{};
    if (!handle) { delete static_cast<PackedBImpl*>(created->impl); delete created; return nullptr; }
    handle->impl = created->impl;
    delete created;
    return handle;
}

extern "C" int rk_npu_rk3562_quant_b_upload(
    rk_npu_rk3562_quant_b* packed_b, const int8_t* b) {
    if (!packed_b || !packed_b->impl || !b) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PackedBImpl*>(packed_b->impl);
    if (p->precision != TilePrecision::INT8) return RK_NPU_ERR_PARAM;
    if (p->weight_bits == 4 &&
        !std::all_of(b, b + size_t(p->K) * p->N,
                     [](int8_t code) { return code >= -8 && code <= 7; }))
        return RK_NPU_ERR_PARAM;
    return packed_b_upload_impl(p, b);
}

extern "C" void rk_npu_rk3562_quant_b_free(rk_npu_rk3562_quant_b* packed_b) {
    if (!packed_b) return;
    delete static_cast<PackedBImpl*>(packed_b->impl);
    delete packed_b;
}

extern "C" int rk_npu_rk3562_quant_b_info_get(
    const rk_npu_rk3562_quant_b* packed_b, rk_npu_rk3562_quant_b_info* info) {
    if (!packed_b || !packed_b->impl || !info) return RK_NPU_ERR_PARAM;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    if (p->precision != TilePrecision::INT8) return RK_NPU_ERR_PARAM;
    size_t bytes = 0;
    for (const auto& segment : p->segments) bytes += segment.size;
    info->N = p->N;
    info->K = p->K;
    info->weight_bits = p->weight_bits;
    info->tile_n = p->tile_n;
    info->tile_k = p->tile_k;
    info->segments = p->segments.size();
    info->bytes = bytes;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_quant_b_export(
    const rk_npu_rk3562_quant_b* packed_b, void* host) {
    if (!packed_b || !packed_b->impl || !host) return RK_NPU_ERR_PARAM;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    if (p->precision != TilePrecision::INT8 || !p->uploaded) return RK_NPU_ERR_PARAM;
    auto* out = static_cast<char*>(host);
    for (const auto& segment : p->segments) {
        const int rc = rk_npu_mem_sync(p->domain->ctx, &segment, RK_NPU_SYNC_FROM_DEVICE);
        if (rc != RK_NPU_OK) return rc;
        std::memcpy(out, segment.vaddr, segment.size);
        out += segment.size;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_quant_b_import(
    rk_npu_rk3562_quant_b* packed_b, const void* host) {
    if (!packed_b || !packed_b->impl || !host) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PackedBImpl*>(packed_b->impl);
    if (p->precision != TilePrecision::INT8) return RK_NPU_ERR_PARAM;
    const auto* in = static_cast<const char*>(host);
    for (auto& segment : p->segments) {
        std::memcpy(segment.vaddr, in, segment.size);
        const int rc = rk_npu_mem_sync(p->domain->ctx, &segment, RK_NPU_SYNC_TO_DEVICE);
        if (rc != RK_NPU_OK) return rc;
        in += segment.size;
    }
    p->uploaded = true;
    return RK_NPU_OK;
}

extern "C" void rk_npu_rk3562_packed_b_free(rk_npu_rk3562_packed_b* packed_b) {
    if (!packed_b) return;
    delete static_cast<PackedBImpl*>(packed_b->impl);
    delete packed_b;
}

extern "C" const rk_npu_mem* rk_npu_rk3562_packed_b_mem(
    const rk_npu_rk3562_packed_b* packed_b) {
    if (!packed_b || !packed_b->impl) return nullptr;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    return p->segments.empty() ? nullptr : &p->segments[0];
}

extern "C" size_t rk_npu_rk3562_packed_b_segment_count(
    const rk_npu_rk3562_packed_b* packed_b) {
    if (!packed_b || !packed_b->impl) return 0;
    return static_cast<const PackedBImpl*>(packed_b->impl)->segments.size();
}

extern "C" const rk_npu_mem* rk_npu_rk3562_packed_b_segment(
    const rk_npu_rk3562_packed_b* packed_b, size_t index) {
    if (!packed_b || !packed_b->impl) return nullptr;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    return index < p->segments.size() ? &p->segments[index] : nullptr;
}

extern "C" int rk_npu_rk3562_packed_b_info_get(
    const rk_npu_rk3562_packed_b* packed_b, rk_npu_rk3562_packed_b_info* info) {
    if (!packed_b || !packed_b->impl || !info) return RK_NPU_ERR_PARAM;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    info->N = p->N;
    info->K = p->K;
    info->tile_n = int(p->tile_n);
    info->tile_k = p->tile_k;
    info->n_tiles = p->n_tiles;
    info->k_tiles = p->k_tiles;
    info->segments = p->segments.size();
    return RK_NPU_OK;
}

struct FusionEpilogue {
    int op = 0;
    bool gelu = false;
    const uint16_t* operand = nullptr;
    const float* bias = nullptr;

    float operator()(float value, size_t index, size_t col) const {
        if (op == RK_NPU_FUSE_MUL) value *= rknpu2_matmul_open::bits::half_to_float(operand[index]);
        else if (op == RK_NPU_FUSE_ADD) value += rknpu2_matmul_open::bits::half_to_float(operand[index]);
        if (gelu) {
            const float x = value + bias[col];
            value = 0.5f * x * (1.0f + std::tanh(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
        }
        return value;
    }
};

rk_npu_rk3562_gemm_plan* plan_create_impl(
    rk_npu_iommu_domain* domain, int M, int N, int K, size_t tile_k,
    size_t tile_m, size_t tile_n, bool dynamic_b, int op, int gelu, bool half_output = false,
    const float* bias = nullptr, bool fuse_residual = false, bool force_wide = false) {
    if (!domain || !domain->ctx || M <= 0 || N <= 0 || K <= 0 || tile_k == 0) return nullptr;
    const bool wide = tile_n == size_t(N) && (tile_n >= 256 || force_wide);
    if (tile_m < 16 || tile_m > (wide ? MaxWideTileM : 256u) ||
        (!wide && tile_m % 16 != 0)) return nullptr;
    if (tile_n < 8 || tile_n > 65536 || tile_n % 8 != 0) return nullptr;
    if (op < 0 || op > 2 || gelu < 0 || gelu > 1) return nullptr;
    auto* p = new (std::nothrow) PlanImpl(domain);
    if (!p) return nullptr;
    p->M = M; p->N = N; p->K = K;
    p->tile_k = tile_k;
    p->tile_m = tile_m;
    p->tile_n = tile_n;
    p->dynamic_b = dynamic_b;
    p->half_output = half_output;
    p->op = op;
    p->gelu = gelu;
    p->k_tiles = (size_t(K) + tile_k - 1) / tile_k;
    p->n_tiles = (size_t(N) + tile_n - 1) / tile_n;
    p->m_tiles = (size_t(M) + tile_m - 1) / tile_m;

    const size_t element_size = k_element_size(TilePrecision::FP16);
    size_t slots = wide ? std::min<size_t>(ChainSlots, p->m_tiles) : ChainSlots;
    const size_t a_bytes = tile_m * tile_k * element_size;
    const size_t b_bytes = dynamic_b ? tile_n * tile_k * element_size : 0;
    const size_t c_bytes = tile_m * tile_n * sizeof(float);
    constexpr size_t max_dma_bytes = 512 * 1024;
    if (!wide) {
        if (a_bytes) slots = std::min(slots, max_dma_bytes / a_bytes);
        if (b_bytes) slots = std::min(slots, max_dma_bytes / b_bytes);
        if (c_bytes) slots = std::min(slots, max_dma_bytes / c_bytes);
    }
    if (slots < 1) slots = 1;
    p->slots = slots;
    const int rc = prepare_tile(domain, p->buffers, TilePrecision::FP16, tile_k,
                                !dynamic_b, half_output, static_cast<rk_npu_fuse_op>(op), slots, false, false,
                                tile_m, tile_n, wide, bias, fuse_residual, g_share_c != 0);
    if (rc != RK_NPU_OK) { delete p; return nullptr; }
    auto* plan = new (std::nothrow) rk_npu_rk3562_gemm_plan{};
    if (!plan) { delete p; return nullptr; }
    plan->impl = p;
    return plan;
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K) {
    rk_npu_rk3562_gemm_config cfg{};
    cfg.M = M; cfg.N = N; cfg.K = K;
    cfg.core_mask = 1;
    cfg.dynamic_b = 1;
    return rk_npu_rk3562_gemm_plan_create_ex(domain, &cfg);
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_ex(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_gemm_config* cfg) {
    if (!cfg || cfg->M <= 0 || cfg->N <= 0 || cfg->K <= 0) return nullptr;
    if (cfg->core_mask != 0 && cfg->core_mask != 1) return nullptr;
    const bool wide_shape = cfg->op == 0 && cfg->gelu == 0 && cfg->split_k == 0 &&
                            cfg->K % 32 == 0 && cfg->N % 8 == 0 && cfg->N >= 256 &&
                            cfg->N <= 65535;
    const bool auto_tiles = cfg->tile_m == 0 && cfg->tile_n == 0 && cfg->k_tile == 0;
    const bool no_wide = std::getenv("RK_NPU_GEMM_NO_WIDE") != nullptr;
    const bool wide = !no_wide && wide_shape &&
                      (cfg->wide > 0 || (cfg->wide == 0 && auto_tiles));
    size_t tile_m = cfg->tile_m ? size_t(cfg->tile_m) : TileM;
    size_t tile_n = cfg->tile_n ? size_t(cfg->tile_n) : TileN;
    size_t tile_k = 0;
    if (wide) {
        tile_n = size_t(cfg->N);
        const size_t chunk = std::min(MaxWideTileM, (192 * 1024) / (size_t(cfg->K) * 2));
        tile_m = std::max<size_t>(16, std::min<size_t>(size_t(cfg->M), chunk) / 16 * 16);
        tile_k = size_t(cfg->K);
    } else {
        if (tile_m < 16 || tile_m > 256 || tile_m % 16 != 0) return nullptr;
        if (tile_n < 8 || tile_n > 256 || tile_n % 8 != 0) return nullptr;
        tile_k = resolve_k_tile(cfg->K, cfg->k_tile, cfg->split_k,
                                TilePrecision::FP16, tile_m, tile_n);
        if (!tile_k) return nullptr;
    }
    return plan_create_impl(domain, cfg->M, cfg->N, cfg->K, tile_k, tile_m, tile_n,
                            cfg->dynamic_b != 0, cfg->op, cfg->gelu);
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device(
    rk_npu_iommu_domain* domain, int M, int N, int K) {
    /* N < 256 uses the tiled (non-wide) half-output path, which is valid as
     * long as N is a whole number of 8-channel groups.  Needed for 128-key
     * attention score blocks. */
    if (!domain || domain->id != 0 || M <= 0 || N < 8 || N > 65535 || N % 8 ||
        K <= 0 || K % 32 || std::getenv("RK_NPU_GEMM_NO_WIDE")) return nullptr;
    const size_t chunk = std::min(MaxWideTileM, (192 * 1024) / (size_t(K) * 2));
    if (chunk < 16) return nullptr;
    const size_t tile_m = std::max<size_t>(16, std::min<size_t>(M, chunk) / 16 * 16);
    if (size_t(M) > tile_m * ChainSlots) return nullptr;
    return plan_create_impl(domain, M, N, K, K, tile_m, N, false, 0, 0, true, nullptr,
                            false, true);
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device_ep(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_rk3562_gemm_epilogue* epilogue) {
    if (!domain || domain->id != 0 || M <= 0 || N < 8 || N > 65535 || N % 8 ||
        K <= 0 || K % 32 || std::getenv("RK_NPU_GEMM_NO_WIDE")) return nullptr;
    if (!epilogue) return nullptr;
    const size_t chunk = std::min(MaxWideTileM, (192 * 1024) / (size_t(K) * 2));
    if (chunk < 16) return nullptr;
    const size_t tile_m = std::max<size_t>(16, std::min<size_t>(M, chunk) / 16 * 16);
    if (size_t(M) > tile_m * ChainSlots) return nullptr;
    const bool fuse = epilogue->fuse_residual != 0 || epilogue->bias != nullptr;
    return plan_create_impl(domain, M, N, K, K, tile_m, N, false,
                            fuse ? int(RK_NPU_FUSE_ADD) : int(RK_NPU_FUSE_NONE), 0,
                            true, epilogue->bias, epilogue->fuse_residual != 0, true);
}

extern "C" rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device_exact(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_rk3562_gemm_epilogue* epilogue) {
    if (!domain || domain->id != 0 || M < 16 || N < 8 || N > 65535 ||
        N % 8 || K <= 0 || K % 32 || !epilogue) return nullptr;
    const size_t chunk = std::min(MaxWideTileM, (192 * 1024) / (size_t(K) * 2));
    if (size_t(M) > chunk) return nullptr;
    const bool fuse = epilogue->fuse_residual != 0 || epilogue->bias != nullptr;
    return plan_create_impl(domain, M, N, K, K, size_t(M), N, false,
                            fuse ? int(RK_NPU_FUSE_ADD) : int(RK_NPU_FUSE_NONE), 0,
                            true, epilogue->bias, epilogue->fuse_residual != 0, true);
}

extern "C" int rk_npu_rk3562_gemm_plan_info(
    const rk_npu_rk3562_gemm_plan* plan, rk_npu_rk3562_gemm_info* info) {
    if (!plan || !plan->impl || !info) return RK_NPU_ERR_PARAM;
    const auto* p = static_cast<const PlanImpl*>(plan->impl);
    info->M = p->M;
    info->N = p->N;
    info->K = p->K;
    info->tile_m = int(p->tile_m);
    info->tile_n = int(p->tile_n);
    info->tile_k = p->tile_k;
    info->k_tiles = p->k_tiles;
    info->m_tiles = p->m_tiles;
    info->n_tiles = p->n_tiles;
    info->slots = p->slots;
    info->dynamic_b = p->dynamic_b ? 1 : 0;
    info->op = p->op;
    info->gelu = p->gelu;
    return RK_NPU_OK;
}

template <typename Epilogue>
int run_plan_gemm(PlanImpl* p, int M, int batches, const uint16_t* a, const uint16_t* b,
                  float* c, bool transpose_b, int ldb, bool b_broadcast,
                  size_t b_batch_stride, const BSource* resident_b,
                  const rk_npu_rk3562_gemm_layout* layout, Epilogue epi,
                  bool copy_output = true, const rk_npu_mem* device_a = nullptr) {
    if (p->half_output) {
        if (copy_output) return RK_NPU_ERR_PARAM;
        return run_gemm<uint16_t, float, true>(p->domain, M, p->N, p->K, batches, a, b,
            static_cast<uint16_t*>(nullptr), [](float, size_t, size_t) { return uint16_t{}; },
            TilePrecision::FP16, RK_NPU_FUSE_NONE, nullptr, &p->buffers,
            transpose_b, nullptr, resident_b, p->tile_k, p->tile_m, p->tile_n,
            layout->transpose_a != 0, layout->lda, ldb, layout->ldc,
            layout->a_batch_stride, b_batch_stride, layout->c_batch_stride, b_broadcast,
            false, device_a);
    }
    return run_gemm<uint16_t, float>(p->domain, M, p->N, p->K, batches, a, b, c, epi,
        TilePrecision::FP16, RK_NPU_FUSE_NONE, nullptr, &p->buffers,
        transpose_b, nullptr, resident_b, p->tile_k, p->tile_m, p->tile_n,
        layout->transpose_a != 0, layout->lda, ldb, layout->ldc,
        layout->a_batch_stride, b_batch_stride, layout->c_batch_stride, b_broadcast,
        copy_output, device_a);
}

extern "C" int rk_npu_rk3562_gemm_run_host_ex(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a, const uint16_t* b,
    float* c, const rk_npu_rk3562_gemm_layout* layout,
    const rk_npu_rk3562_gemm_fusion* fusion) {
    if (!plan || !plan->impl || !a || !b || !c || !layout) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->dynamic_b || M <= 0 || M > p->M || layout->batches <= 0)
        return RK_NPU_ERR_PARAM;
    if (p->op == 0 && p->gelu == 0) {
        return run_plan_gemm(p, M, layout->batches, a, b, c,
                             layout->transpose_b != 0, layout->ldb,
                             layout->b_broadcast != 0, layout->b_batch_stride,
                             nullptr, layout,
                             [](float value, size_t, size_t) { return value; });
    }
    if ((p->op != 0 && (!fusion || !fusion->operand)) ||
        (p->gelu && (!fusion || !fusion->gelu_bias)))
        return RK_NPU_ERR_PARAM;
    FusionEpilogue epi{p->op, p->gelu != 0,
                       fusion ? fusion->operand : nullptr,
                       fusion ? fusion->gelu_bias : nullptr};
    return run_plan_gemm(p, M, layout->batches, a, b, c,
                         layout->transpose_b != 0, layout->ldb,
                         layout->b_broadcast != 0, layout->b_batch_stride,
                         nullptr, layout, epi);
}

extern "C" int rk_npu_rk3562_gemm_run_host(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const uint16_t* b, float* c) {
    const rk_npu_rk3562_gemm_layout layout{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return rk_npu_rk3562_gemm_run_host_ex(plan, M, a, b, c, &layout, nullptr);
}

extern "C" int rk_npu_rk3562_gemm_run_packed_ex(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const rk_npu_rk3562_packed_b* packed_b, float* c,
    const rk_npu_rk3562_gemm_layout* layout,
    const rk_npu_rk3562_gemm_fusion* fusion) {
    if (!plan || !plan->impl || !packed_b || !packed_b->impl || !a || !c || !layout)
        return RK_NPU_ERR_PARAM;
    if (layout->transpose_b || layout->batches <= 0) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    const auto* pb = static_cast<const PackedBImpl*>(packed_b->impl);
    if (!pb->uploaded || pb->domain != p->domain || pb->precision != TilePrecision::FP16 ||
        pb->N != p->N || pb->K != p->K || pb->tile_k != p->tile_k ||
        pb->tile_n != p->tile_n ||
        pb->segments.empty() || pb->tiles_per_segment == 0 || pb->tile_bytes == 0)
        return RK_NPU_ERR_PARAM;
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    BSource src{pb->segments.data(), pb->segments.size(), pb->tiles_per_segment,
                pb->tile_bytes, pb->k_tiles};
    if (p->op == 0 && p->gelu == 0) {
        return run_plan_gemm(p, M, layout->batches, a,
                             reinterpret_cast<const uint16_t*>(pb->segments[0].vaddr), c,
                             false, 0, false, 0, &src, layout,
                             [](float value, size_t, size_t) { return value; });
    }
    if ((p->op != 0 && (!fusion || !fusion->operand)) ||
        (p->gelu && (!fusion || !fusion->gelu_bias)))
        return RK_NPU_ERR_PARAM;
    FusionEpilogue epi{p->op, p->gelu != 0,
                       fusion ? fusion->operand : nullptr,
                       fusion ? fusion->gelu_bias : nullptr};
    return run_plan_gemm(p, M, layout->batches, a,
                         reinterpret_cast<const uint16_t*>(pb->segments[0].vaddr), c,
                         false, 0, false, 0, &src, layout, epi);
}

extern "C" int rk_npu_rk3562_gemm_run_packed(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const rk_npu_rk3562_packed_b* packed_b, float* c) {
    const rk_npu_rk3562_gemm_layout layout{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return rk_npu_rk3562_gemm_run_packed_ex(plan, M, a, packed_b, c, &layout, nullptr);
}

extern "C" int rk_npu_rk3562_gemm_run_packed_device(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const rk_npu_rk3562_packed_b* packed_b) {
    if (!plan || !plan->impl || !packed_b || !packed_b->impl || !a)
        return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    const auto* pb = static_cast<const PackedBImpl*>(packed_b->impl);
    if (!pb->uploaded || pb->domain != p->domain || pb->precision != TilePrecision::FP16 ||
        pb->N != p->N || pb->K != p->K || pb->tile_k != p->tile_k ||
        pb->tile_n != p->tile_n || pb->segments.empty() ||
        pb->tiles_per_segment == 0 || pb->tile_bytes == 0)
        return RK_NPU_ERR_PARAM;
    if (!p->buffers.wide || p->n_tiles != 1 || p->k_tiles != 1)
        return RK_NPU_ERR_PARAM;
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    BSource src{pb->segments.data(), pb->segments.size(), pb->tiles_per_segment,
                pb->tile_bytes, pb->k_tiles};
    const rk_npu_rk3562_gemm_layout layout{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return run_plan_gemm(p, M, 1, a,
                         reinterpret_cast<const uint16_t*>(pb->segments[0].vaddr),
                         nullptr, false, 0, false, 0, &src, &layout,
                         [](float value, size_t, size_t) { return value; }, false);
}

extern "C" const rk_npu_mem* rk_npu_rk3562_gemm_plan_output_mem(
    const rk_npu_rk3562_gemm_plan* plan) {
    if (!plan || !plan->impl) return nullptr;
    const auto* p = static_cast<const PlanImpl*>(plan->impl);
    return (p->buffers.wide || p->half_output) ? &p->buffers.c : nullptr;
}

extern "C" const rk_npu_mem* rk_npu_rk3562_gemm_plan_b_mem(
    const rk_npu_rk3562_gemm_plan* plan) {
    if (!plan || !plan->impl) return nullptr;
    const auto* p = static_cast<const PlanImpl*>(plan->impl);
    if (!p->owned_b) return nullptr;
    const auto* pb = static_cast<const PackedBImpl*>(p->owned_b->impl);
    if (!pb->uploaded || pb->segments.empty()) return nullptr;
    return &pb->segments[0];
}

extern "C" int rk_npu_rk3562_gemm_plan_output_rows(
    const rk_npu_rk3562_gemm_plan* plan) {
    if (!plan || !plan->impl) return 0;
    const auto* p = static_cast<const PlanImpl*>(plan->impl);
    return p->buffers.wide ? int(p->m_tiles * p->tile_m) : 0;
}

extern "C" int rk_npu_rk3562_gemm_run_device_b_ex(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a, const rk_npu_mem* b,
    float* c, const rk_npu_rk3562_gemm_layout* layout,
    const rk_npu_rk3562_gemm_fusion* fusion) {
    if (!plan || !plan->impl || !a || !b || !c || !layout) return RK_NPU_ERR_PARAM;
    if (layout->transpose_b || layout->batches <= 0) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    if ((b->ctx_id != 0 && b->ctx_id != uint64_t(uintptr_t(p->domain->ctx))) ||
        b->dma_addr % 64 != 0 || b->dma_addr > UINT32_MAX || b->size == 0 ||
        b->size - 1 > UINT32_MAX - b->dma_addr)
        return RK_NPU_ERR_PARAM;
    if (b->iommu_domain_id != p->domain->id) return RK_NPU_ERR_DOMAIN;
    const size_t tile_bytes = p->tile_n * p->tile_k * sizeof(uint16_t);
    const size_t total_tiles = p->n_tiles * p->k_tiles;
    if (b->size < total_tiles * tile_bytes) return RK_NPU_ERR_PARAM;
    BSource src{b, 1, total_tiles, tile_bytes, p->k_tiles};
    if (p->op == 0 && p->gelu == 0) {
        return run_plan_gemm(p, M, layout->batches, a,
                             reinterpret_cast<const uint16_t*>(b->vaddr), c,
                             false, 0, false, 0, &src, layout,
                             [](float value, size_t, size_t) { return value; });
    }
    if ((p->op != 0 && (!fusion || !fusion->operand)) ||
        (p->gelu && (!fusion || !fusion->gelu_bias)))
        return RK_NPU_ERR_PARAM;
    FusionEpilogue epi{p->op, p->gelu != 0,
                       fusion ? fusion->operand : nullptr,
                       fusion ? fusion->gelu_bias : nullptr};
    return run_plan_gemm(p, M, layout->batches, a,
                         reinterpret_cast<const uint16_t*>(b->vaddr), c,
                         false, 0, false, 0, &src, layout, epi);
}

extern "C" int rk_npu_rk3562_gemm_run_device_b(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const rk_npu_mem* b, float* c) {
    const rk_npu_rk3562_gemm_layout layout{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return rk_npu_rk3562_gemm_run_device_b_ex(plan, M, a, b, c, &layout, nullptr);
}

extern "C" int rk_npu_rk3562_gemm_plan_pack_b(
    rk_npu_rk3562_gemm_plan* plan, const uint16_t* b) {
    if (!plan || !plan->impl || !b) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b)
        p->owned_b = packed_b_create_impl(p->domain, p->N, p->K, p->tile_k, p->tile_n,
                                          512 * 1024);
    if (!p->owned_b) return RK_NPU_ERR_NOMEM;
    return rk_npu_rk3562_packed_b_upload(p->owned_b, b);
}

extern "C" int rk_npu_rk3562_gemm_plan_run(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a, float* c) {
    if (!plan || !plan->impl || !a || !c) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b) return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_gemm_run_packed(plan, M, a, p->owned_b, c);
}

extern "C" int rk_npu_rk3562_gemm_plan_run_device(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a) {
    if (!plan || !plan->impl || !a) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b) return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_gemm_run_packed_device(plan, M, a, p->owned_b);
}

/* Experimental: build the plan's register body for this A but do not submit.
 * The caller can append DPU bodies and write one mixed PC chain. */
extern "C" int rk_npu_rk3562_gemm_plan_capture_body(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    uint64_t* out, size_t capacity, size_t* words) {
    if (!plan || !plan->impl || !a || !out || !words) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b) return RK_NPU_ERR_PARAM;
    struct Guard {
        std::vector<DeferredChain>* prev;
        explicit Guard(std::vector<DeferredChain>* v) : prev(g_deferred_chains) {
            g_deferred_chains = v;
        }
        ~Guard() { g_deferred_chains = prev; }
    };
    std::vector<DeferredChain> deferred;
    Guard guard(&deferred);
    const int rc = rk_npu_rk3562_gemm_run_packed_device(plan, M, a, p->owned_b);
    if (rc) return rc;
    if (deferred.size() != 1) return RK_NPU_ERR_PARAM;
    const DeferredChain& d = deferred[0];
    if (d.count != 1 || d.body_words > capacity) {
        *words = d.body_words;
        return RK_NPU_ERR_NOMEM;
    }
    std::memcpy(out, d.body, d.body_words * sizeof(uint64_t));
    *words = d.body_words;
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_gemm_plan_run_device_a(
    rk_npu_rk3562_gemm_plan* plan, int M, const rk_npu_mem* a) {
    if (!plan || !plan->impl || !a) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b || !p->buffers.wide) return RK_NPU_ERR_PARAM;
    if (a->iommu_domain_id != p->domain->id) return RK_NPU_ERR_DOMAIN;
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    const auto* pb = static_cast<const PackedBImpl*>(p->owned_b->impl);
    if (!pb->uploaded || pb->N != p->N || pb->K != p->K ||
        pb->tile_k != p->tile_k || pb->tile_n != p->tile_n ||
        pb->segments.empty() || pb->tiles_per_segment == 0 || pb->tile_bytes == 0)
        return RK_NPU_ERR_PARAM;
    BSource src{pb->segments.data(), pb->segments.size(), pb->tiles_per_segment,
                pb->tile_bytes, pb->k_tiles};
    const rk_npu_rk3562_gemm_layout layout{1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    return run_plan_gemm(p, M, 1, nullptr,
                         reinterpret_cast<const uint16_t*>(pb->segments[0].vaddr),
                         nullptr, false, 0, false, 0, &src, &layout,
                         [](float value, size_t, size_t) { return value; }, false, a);
}

static int stage_epilogue_operand(PlanImpl* p, int M, const uint16_t* src) {
    if (!p->buffers.fuse_add || p->buffers.bias_static) return RK_NPU_OK;
    const size_t tile_m = p->buffers.tile_m;
    const size_t operand_bytes = p->buffers.operand_stride;
    auto* dst = static_cast<uint16_t*>(p->buffers.operand.vaddr);
    const auto* bias = p->buffers.has_bias
                           ? static_cast<const float*>(p->buffers.bias.vaddr) : nullptr;
    const size_t col_blocks = size_t(p->N) / HalfSurfaceChannels;
    static const uint16_t zero8[8] = {};
    const auto pack8 = [&](const uint16_t* s, uint16_t* d, const float* b) {
#if defined(__aarch64__)
        const float16x4_t h0 = vld1_f16(reinterpret_cast<const __fp16*>(s));
        const float16x4_t h1 = vld1_f16(reinterpret_cast<const __fp16*>(s + 4));
        float32x4_t f0 = b ? vaddq_f32(vcvt_f32_f16(h0), vld1q_f32(b))
                           : vcvt_f32_f16(h0);
        float32x4_t f1 = b ? vaddq_f32(vcvt_f32_f16(h1), vld1q_f32(b + 4))
                           : vcvt_f32_f16(h1);
        vst1_f16(reinterpret_cast<__fp16*>(d), vcvt_f16_f32(f0));
        vst1_f16(reinterpret_cast<__fp16*>(d + 4), vcvt_f16_f32(f1));
#else
        for (size_t c = 0; c < 8; ++c) {
            float value = b ? b[c] : 0.0f;
            value += rknpu2_matmul_open::bits::half_to_float(s[c]);
            d[c] = rknpu2_matmul_open::bits::float_to_half(value);
        }
#endif
    };
    for (size_t i = 0; i < p->m_tiles; ++i) {
        const size_t rows = std::min(tile_m, size_t(M) - i * tile_m);
        uint16_t* tile = dst + i * tile_m * size_t(p->N);
        if (rows < tile_m) std::memset(tile, 0, operand_bytes);
        if (src) {
            /* Row-major source: walk it sequentially and scatter 8-column
             * blocks into the DPU half-surface layout. */
            for (size_t r = 0; r < rows; ++r) {
                const uint16_t* line = src + (i * tile_m + r) * size_t(p->N);
                for (size_t cb = 0; cb < col_blocks; ++cb) {
                    const float* b = bias ? bias + cb * HalfSurfaceChannels : nullptr;
                    uint16_t* d = tile + cb * tile_m * HalfSurfaceChannels + r * HalfSurfaceChannels;
                    const uint16_t* s = line + cb * HalfSurfaceChannels;
                    if (!b) {
                        std::memcpy(d, s, HalfSurfaceChannels * sizeof(uint16_t));
                    } else {
                        pack8(s, d, b);
                    }
                }
            }
        } else {
            /* Bias-only: the destination is contiguous for a fixed block. */
            for (size_t cb = 0; cb < col_blocks; ++cb) {
                const float* b = bias + cb * HalfSurfaceChannels;
                for (size_t r = 0; r < rows; ++r) {
                    uint16_t* d = tile + cb * tile_m * HalfSurfaceChannels + r * HalfSurfaceChannels;
                    pack8(zero8, d, b);
                }
            }
        }
    }
    return rk_npu_mem_sync(p->domain->ctx, &p->buffers.operand,
                           RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_rk3562_gemm_plan_run_host_a_ep(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    const uint16_t* residual) {
    if (!plan || !plan->impl || !a) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b || !p->buffers.wide) return RK_NPU_ERR_PARAM;
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    if (p->buffers.fuse_add && !p->buffers.bias_static) {
        if (!residual && !p->buffers.has_bias) return RK_NPU_ERR_PARAM;
        const int rc = stage_epilogue_operand(p, M, residual);
        if (rc != RK_NPU_OK) return rc;
    }
    return rk_npu_rk3562_gemm_plan_run_device(plan, M, a);
}

extern "C" int rk_npu_rk3562_gemm_plan_run_device_a_ep(
    rk_npu_rk3562_gemm_plan* plan, int M, const rk_npu_mem* a,
    const rk_npu_mem* residual) {
    if (!plan || !plan->impl || !a) return RK_NPU_ERR_PARAM;
    auto* p = static_cast<PlanImpl*>(plan->impl);
    if (!p->owned_b || !p->buffers.wide) return RK_NPU_ERR_PARAM;
    if (M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    if (p->buffers.fuse_add && !p->buffers.bias_static) {
        if (!residual && !p->buffers.has_bias) return RK_NPU_ERR_PARAM;
        if (residual) {
            if (residual->iommu_domain_id != p->domain->id) return RK_NPU_ERR_DOMAIN;
            if (residual->size < size_t(M) * size_t(p->N) * sizeof(uint16_t) ||
                residual->dma_addr > UINT32_MAX ||
                residual->size - 1 > UINT32_MAX - residual->dma_addr)
                return RK_NPU_ERR_PARAM;
        }
        const int rc = stage_epilogue_operand(
            p, M, residual ? static_cast<const uint16_t*>(residual->vaddr) : nullptr);
        if (rc != RK_NPU_OK) return rc;
    }
    return rk_npu_rk3562_gemm_plan_run_device_a(plan, M, a);
}

extern "C" void rk_npu_rk3562_gemm_plan_free(rk_npu_rk3562_gemm_plan* plan) {
    if (!plan) return;
    delete static_cast<PlanImpl*>(plan->impl);
    delete plan;
}

extern "C" int rk_npu_rk3562_bf16bf16f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, float* c) {
    return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::BF16);
}

extern "C" int rk_npu_rk3562_bf16bf16bf16(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, uint16_t* c) {
    return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return rknpu2_matmul_open::bits::float_to_bfloat(value); },
        TilePrecision::BF16);
}

extern "C" int rk_npu_rk3562_tf32tf32f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const float* a, const float* b, float* c) {
    return run_gemm<float, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::TF32);
}
extern "C" int rk_npu_rk3562_f16f16f16(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, rk_npu_fuse_op op,
    const uint16_t* operand, uint16_t* c) {
    if ((op != RK_NPU_FUSE_NONE && op != RK_NPU_FUSE_MUL && op != RK_NPU_FUSE_ADD) ||
        (op != RK_NPU_FUSE_NONE && !operand))
        return RK_NPU_ERR_PARAM;
    const auto epilogue = [op, operand](float value, size_t index, size_t) {
        if (op == RK_NPU_FUSE_MUL) value *= rknpu2_matmul_open::bits::half_to_float(operand[index]);
        if (op == RK_NPU_FUSE_ADD) value += rknpu2_matmul_open::bits::half_to_float(operand[index]);
        return rknpu2_matmul_open::bits::float_to_half(value);
    };
    // The DPU FP16 output cube only emits one eight-channel surface per
    // elementwise pass; wider N must use the FP32 accumulator with a single
    // CPU rounding instead of the truncated half-output layout.
    if (K <= int(k_tile_cap(TilePrecision::FP16))) {
        if (N <= 8)
            return run_gemm<uint16_t, float, true>(domain, M, N, K, batches, a, b, c,
                epilogue, TilePrecision::FP16, op, op == RK_NPU_FUSE_NONE ? nullptr : operand);
        // Wide N: let the DPU apply MUL/ADD to the FP32 accumulator and round
        // once. Larger K keeps the CPU epilogue so split-K applies the operand
        // exactly once.
        if (op != RK_NPU_FUSE_NONE)
            return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c,
                [](float value, size_t, size_t) {
                    return rknpu2_matmul_open::bits::float_to_half(value);
                }, TilePrecision::FP16, op, operand);
    }
    return run_gemm<uint16_t, float>(domain, M, N, K, batches, a, b, c, epilogue);
}

/* Batched FP16 GEMM with exact M/N tiles and FP16 output.  The generic entry
 * keeps the 256x128 tile, which wastes 4x the DPU output traffic when the
 * caller's N is 64 (attention value matmul). */
extern "C" int rk_npu_rk3562_f16f16f16_tiled(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, uint16_t* c) {
    const size_t tm = size_t(M) <= 256 ? size_t(M) : TileM;
    const size_t tn = size_t(N) <= 256 ? size_t(N) : TileN;
    /* HalfOutput makes the DPU write FP16 directly and the copy a raw walk,
     * instead of one float->half epilogue call per element. */
    return run_gemm<uint16_t, float, true>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, nullptr, false, nullptr, nullptr, 0, tm, tn);
}

/* Batched FP16 GEMM, B as [N][K], exact tiles, FP16 output. */
extern "C" int rk_npu_rk3562_f16f16f16_tb_tiled(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const uint16_t* a, const uint16_t* b, uint16_t* c) {
    const size_t tm = size_t(M) <= 256 ? size_t(M) : TileM;
    const size_t tn = size_t(N) <= 256 ? size_t(N) : TileN;
    return run_gemm<uint16_t, float, true>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, nullptr, /*transpose_b=*/true, nullptr, nullptr,
        0, tm, tn);
}

/* Batched FP16 GEMM reading A from device memory (per-batch stride honoured),
 * B as [N][K], exact tiles, FP16 output.  Lets a device-resident probability
 * block feed the value matmul without a host round trip. */
extern "C" int rk_npu_rk3562_f16f16f16_tb_tiled_device_a(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const rk_npu_mem* a, int a_batch_stride, const uint16_t* b, uint16_t* c) {
    const size_t tm = size_t(M) <= 256 ? size_t(M) : TileM;
    const size_t tn = size_t(N) <= 256 ? size_t(N) : TileN;
    // Reuse one persistent tile buffer: per-call allocation of the A/B/C DMA
    // planes dominated the small batched attention PV.  Calls are serialized.
    static TileBuffers* scratch = nullptr;
    static int last_m = -1, last_n = -1, last_k = -1, last_batches = -1;
    if (!scratch) scratch = new TileBuffers();
    if (scratch->ctx != domain->ctx || last_m != M || last_n != N ||
        last_k != K || last_batches != batches) {
        scratch->reset();
        scratch->ctx = domain->ctx;
        last_m = M;
        last_n = N;
        last_k = K;
        last_batches = batches;
    }
    return run_gemm<uint16_t, float, true>(domain, M, N, K, batches, nullptr, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, scratch, /*transpose_b=*/true, nullptr, nullptr,
        0, tm, tn, /*transpose_a=*/false, /*lda=*/0, /*ldb=*/0, /*ldc=*/0,
        /*a_batch_stride=*/size_t(a_batch_stride > 0 ? a_batch_stride : M * K),
        /*b_batch_stride=*/0, /*c_batch_stride=*/0, /*b_broadcast=*/false,
        /*copy_output=*/true, a);
}

extern "C" int rk_npu_rk3562_f16_gelu(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const uint16_t* a, const uint16_t* b, const float* bias, uint16_t* c) {
    if (!bias) return RK_NPU_ERR_PARAM;
    // The DPU GELU LUT is inaccurate for small negative sums (it can return
    // O(1) where the tanh GELU is near zero), so keep the tanh epilogue on
    // the CPU until that table is corrected.
    return run_gemm<uint16_t, float>(domain, M, N, K, 1, a, b, c,
        [bias](float value, size_t, size_t col) {
            const float x = value + bias[col];
            const float gelu = 0.5f * x * (1.0f + std::tanh(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
            return rknpu2_matmul_open::bits::float_to_half(gelu);
        });
}

namespace {

bool i4_codes(const int8_t* data, size_t count) {
    return std::all_of(data, data + count, [](int8_t code) { return code >= -8 && code <= 7; });
}

template <typename Input>
float activation_value(Input input) {
    if constexpr (std::is_same_v<Input, uint16_t>)
        return rknpu2_matmul_open::bits::half_to_float(input);
    else
        return input;
}

template <typename Output>
int run_quant_codes(rk_npu_iommu_domain* domain, int M, int N, int K,
                    const int8_t* codes, const int8_t* b, const float* row_scale,
                    const float* scales_b, Output* c, TileBuffers* scratch,
                    const BSource* resident_b, size_t k_tile_override,
                    size_t tile_m, size_t tile_n) {
    return run_gemm<int8_t, uint32_t>(domain, M, N, K, 1, codes,
        resident_b ? nullptr : b, c,
        [row_scale, scales_b, N](uint32_t bits, size_t index, size_t col) -> Output {
            const float value =
                (float(signed_accumulator(bits)) * row_scale[index / N]) * scales_b[col];
            if constexpr (std::is_same_v<Output, uint16_t>)
                return rknpu2_matmul_open::bits::float_to_half(value);
            else
                return value;
        }, TilePrecision::INT8, RK_NPU_FUSE_NONE, nullptr, scratch, false, nullptr,
        resident_b, k_tile_override, tile_m, tile_n);
}

template <typename Input, typename Output>
int run_quant(rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
              const Input* a, const int8_t* b, const float* scales_a,
              const float* scales_b, Output* c, bool nearest_even = false,
              TileBuffers* scratch = nullptr, const BSource* resident_b = nullptr,
              size_t k_tile_override = 0, size_t tile_m = 0, size_t tile_n = TileN) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || (!b && !resident_b) || !scales_b || !c ||
        (weight_bits != 4 && weight_bits != 8) ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(*a) || uint64_t(K) * N > PTRDIFF_MAX ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (tile_m == 0) tile_m = quant_tile_m(M);
    if (weight_bits == 4 && !resident_b && !i4_codes(b, size_t(K) * N)) return RK_NPU_ERR_PARAM;
    for (int n = 0; n < N; ++n)
        if (!std::isfinite(scales_b[n]) || !(scales_b[n] > 0)) return RK_NPU_ERR_PARAM;

    std::vector<int8_t> codes(size_t(M) * K);
    std::vector<float> row_scale(M);
    for (int m = 0; m < M; ++m) {
        float max_abs = 0;
        for (int k = 0; k < K; ++k) {
            const float value = activation_value(a[size_t(m) * K + k]);
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            max_abs = std::max(max_abs, std::abs(value));
        }
        const float scale = scales_a ? scales_a[m] :
            (max_abs == 0 ? 1.0f : std::max(max_abs / 127.0f, std::numeric_limits<float>::min()));
        if (!std::isfinite(scale) || !(scale > 0)) return RK_NPU_ERR_PARAM;
        row_scale[m] = scale;
    }

    const bool small_scale = std::any_of(row_scale.begin(), row_scale.end(), [](float scale) {
        return !std::isfinite(1.0f / scale);
    });
    if (nearest_even || small_scale) {
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) {
                const float value = activation_value(a[size_t(m) * K + k]);
                const float inverse = 1.0f / row_scale[m];
                const float scaled = nearest_even || !std::isfinite(inverse)
                    ? value / row_scale[m] : value * inverse;
                const float normalized = std::clamp(scaled, -127.0f, 127.0f);
                if (!nearest_even) {
                    codes[size_t(m) * K + k] = int8_t(std::round(normalized));
                    continue;
                }
                const float lower = std::floor(normalized);
                const float fraction = normalized - lower;
                const bool up = fraction > 0.5f || (fraction == 0.5f && int(lower) % 2 != 0);
                codes[size_t(m) * K + k] = int8_t(int(lower) + up);
            }
    } else {
        // Use the same symmetric INT8 packing as the typed RK3588 W8A8 path.
        if constexpr (std::is_same_v<Input, uint16_t>)
            rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_normal_strided(M, K, K, a, K,
                                                                     row_scale.data(), codes.data());
        else
            rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_normal_strided(M, K, K, a, K,
                                                                     row_scale.data(), codes.data());
    }

    return run_quant_codes<Output>(domain, M, N, K, codes.data(), b, row_scale.data(),
                                   scales_b, c, scratch, resident_b, k_tile_override,
                                   tile_m, tile_n);
}

}  // namespace

extern "C" int rk_npu_rk3562_i4i4i32(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const int8_t* a, const int8_t* b, int32_t* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || !b || !c ||
        uint64_t(M) * K > PTRDIFF_MAX || uint64_t(K) * N > PTRDIFF_MAX ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c))
        return RK_NPU_ERR_PARAM;
    if (!i4_codes(a, size_t(M) * K) || !i4_codes(b, size_t(K) * N))
        return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_i8i8i32(domain, M, N, K, a, b, c);
}

extern "C" int rk_npu_rk3562_quant_f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const float* a, const int8_t* b, const float* scales_a, const float* scales_b, float* c) try {
    return run_quant(domain, M, N, K, weight_bits, a, b, scales_a, scales_b, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_quant_f16(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const uint16_t* a, const int8_t* b, const float* scales_a, const float* scales_b, uint16_t* c) try {
    return run_quant(domain, M, N, K, weight_bits, a, b, scales_a, scales_b, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

namespace {

const PackedBImpl* quant_handle(const rk_npu_rk3562_quant_b* packed_b, int N, int K,
                                int weight_bits) {
    if (!packed_b || !packed_b->impl) return nullptr;
    const auto* p = static_cast<const PackedBImpl*>(packed_b->impl);
    if (!p->uploaded || p->precision != TilePrecision::INT8 || p->N != N || p->K != K ||
        p->weight_bits != weight_bits || p->segments.empty() ||
        p->tiles_per_segment == 0 || p->tile_bytes == 0)
        return nullptr;
    return p;
}

BSource quant_source(const PackedBImpl* p) {
    return BSource{p->segments.data(), p->segments.size(), p->tiles_per_segment,
                   p->tile_bytes, p->k_tiles};
}

/* Reuse one scratch chain per resident-weight handle.  The tile geometry only
 * changes when the caller changes M or the handle's tile_n. */
TileBuffers* ensure_scratch(TileBuffers* scratch, size_t tile_m, size_t tile_n,
                            size_t tile_k) {
    if (scratch->commands.handle &&
        (scratch->tile_m != tile_m || scratch->tile_n != tile_n ||
         scratch->tile_k != tile_k))
        scratch->reset();
    return scratch;
}

TileBuffers* quant_scratch(const PackedBImpl* p, size_t tile_m, size_t tile_n) {
    return ensure_scratch(&p->scratch, tile_m, tile_n, p->tile_k);
}

}  // namespace

namespace rknpu2_matmul_open::rk3562 {

int i4_codes_packed(rk_npu_iommu_domain* domain, int M, int N, int K,
                    const int8_t* codes, const float* row_scales,
                    const float* col_scales, const rk_npu_rk3562_quant_b* packed,
                    float* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !codes || !row_scales ||
        !col_scales || !packed || !c)
        return RK_NPU_ERR_PARAM;
    const auto* p = quant_handle(packed, N, K, 4);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    return run_quant_codes<float>(domain, M, N, K, codes, nullptr, row_scales, col_scales,
                                  c, quant_scratch(p, tile_m, p->tile_n), &src,
                                  p->tile_k, tile_m, p->tile_n);
}

namespace {

const PackedBImpl* packed_fp16_handle(const rk_npu_rk3562_packed_b* packed, int N, int K) {
    if (!packed || !packed->impl) return nullptr;
    const auto* p = static_cast<const PackedBImpl*>(packed->impl);
    if (!p->uploaded || p->precision != TilePrecision::FP16 || p->N != N || p->K != K ||
        p->segments.empty() || p->tiles_per_segment == 0 || p->tile_bytes == 0)
        return nullptr;
    return p;
}

}  // namespace

int f16f16f32_packed_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                       const uint16_t* a, const rk_npu_rk3562_packed_b* packed, float* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || !c) return RK_NPU_ERR_PARAM;
    const auto* p = packed_fp16_handle(packed, N, K);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    return run_gemm<uint16_t, float>(domain, M, N, K, 1, a, nullptr, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, quant_scratch(p, tile_m, p->tile_n), false, nullptr,
        &src, p->tile_k, tile_m, p->tile_n);
}

int f16f16f16_packed_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                       const uint16_t* a, const rk_npu_rk3562_packed_b* packed, uint16_t* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || !c) return RK_NPU_ERR_PARAM;
    const auto* p = packed_fp16_handle(packed, N, K);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    return run_gemm<uint16_t, float>(domain, M, N, K, 1, a, nullptr, c,
        [](float value, size_t, size_t) {
            return rknpu2_matmul_open::bits::float_to_half(value);
        }, TilePrecision::FP16, RK_NPU_FUSE_NONE, nullptr,
        quant_scratch(p, tile_m, p->tile_n), false, nullptr, &src, p->tile_k, tile_m,
        p->tile_n);
}

}  // namespace rknpu2_matmul_open::rk3562

extern "C" int rk_npu_rk3562_quant_f32_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const float* a, const float* scales_a, const rk_npu_rk3562_quant_b* packed_b,
    const float* scales_b, float* c) try {
    const auto* p = quant_handle(packed_b, N, K, weight_bits);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    return run_quant(domain, M, N, K, weight_bits, a, nullptr, scales_a, scales_b, c,
                     false, quant_scratch(p, tile_m, p->tile_n), &src, p->tile_k,
                     tile_m, p->tile_n);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_quant_f16_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const uint16_t* a, const float* scales_a, const rk_npu_rk3562_quant_b* packed_b,
    const float* scales_b, uint16_t* c) try {
    const auto* p = quant_handle(packed_b, N, K, weight_bits);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    return run_quant(domain, M, N, K, weight_bits, a, nullptr, scales_a, scales_b, c,
                     false, quant_scratch(p, tile_m, p->tile_n), &src, p->tile_k,
                     tile_m, p->tile_n);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

namespace {

int w4a8_swiglu_impl(rk_npu_iommu_domain* domain, int M, int H, int K, const float* a,
                     const int8_t* gate_up, const rk_npu_rk3562_quant_b* packed,
                     const float* gate_up_scale, float* middle, int8_t* codes,
                     float* row_scales) {
    if (!domain || M <= 0 || H <= 0 || K <= 0 || H > std::numeric_limits<int>::max() / 2 ||
        uint64_t(M) * H * 2 > PTRDIFF_MAX / sizeof(float) || !a ||
        (!gate_up && !packed) || !gate_up_scale ||
        (!middle && !codes) || (codes && !row_scales) || (!codes && row_scales))
        return RK_NPU_ERR_PARAM;
    std::vector<float> projected(size_t(M) * H * 2);
    int result;
    if (packed) {
        const auto* p = quant_handle(packed, 2 * H, K, 4);
        if (!p) return RK_NPU_ERR_PARAM;
        const size_t tile_m = quant_tile_m(M);
        const BSource src = quant_source(p);
        result = run_quant(domain, M, H * 2, K, 4, a, nullptr, nullptr, gate_up_scale,
                           projected.data(), false, quant_scratch(p, tile_m, p->tile_n),
                           &src, p->tile_k, tile_m, p->tile_n);
    } else {
        result = run_quant(domain, M, H * 2, K, 4, a, gate_up, nullptr, gate_up_scale,
                           projected.data());
    }
    if (result != RK_NPU_OK) return result;
    std::vector<float> values(codes ? size_t(H) : 0);
    for (int m = 0; m < M; ++m) {
        const float* row = projected.data() + size_t(m) * H * 2;
        if (!codes) {
            for (int h = 0; h < H; ++h) {
                const float gate = row[h];
                middle[size_t(m) * H + h] =
                    (gate / (1.0f + std::exp(-gate))) * row[H + h];
            }
            continue;
        }
        float max_abs = 0;
        for (int h = 0; h < H; ++h) {
            const float gate = row[h];
            const float value = (gate / (1.0f + std::exp(-gate))) * row[H + h];
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            values[h] = value;
            max_abs = std::max(max_abs, std::abs(value));
        }
        const float scale =
            max_abs == 0 ? 1.0f : std::max(max_abs / 127.0f, std::numeric_limits<float>::min());
        row_scales[m] = scale;
        const float inverse = 1.0f / scale;
        for (int h = 0; h < H; ++h) {
            const float scaled = std::isfinite(inverse) ? values[h] * inverse
                                                        : values[h] / scale;
            codes[size_t(m) * H + h] =
                int8_t(std::round(std::clamp(scaled, -127.0f, 127.0f)));
        }
    }
    return RK_NPU_OK;
}

int w4a8_ffn_impl(rk_npu_iommu_domain* domain, int M, int N, int K, int H, const float* a,
                  const int8_t* gate_up, const rk_npu_rk3562_quant_b* packed_gate_up,
                  const float* gate_up_scale, const int8_t* down,
                  const rk_npu_rk3562_quant_b* packed_down, const float* down_scale, float* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || H <= 0 ||
        uint64_t(M) * H > PTRDIFF_MAX / sizeof(float) || !a ||
        (!gate_up && !packed_gate_up) || !gate_up_scale ||
        (!down && !packed_down) || !down_scale || !c)
        return RK_NPU_ERR_PARAM;
    std::vector<int8_t> codes(size_t(M) * H);
    std::vector<float> row_scales(M);
    const int result = w4a8_swiglu_impl(domain, M, H, K, a, gate_up, packed_gate_up,
                                        gate_up_scale, nullptr, codes.data(),
                                        row_scales.data());
    if (result != RK_NPU_OK) return result;
    const size_t tile_m = quant_tile_m(M);
    if (packed_down) {
        const auto* p = quant_handle(packed_down, N, H, 4);
        if (!p) return RK_NPU_ERR_PARAM;
        const BSource src = quant_source(p);
        return run_quant_codes<float>(domain, M, N, H, codes.data(), nullptr,
                                      row_scales.data(), down_scale, c,
                                      quant_scratch(p, tile_m, p->tile_n), &src,
                                      p->tile_k, tile_m, p->tile_n);
    }
    return run_quant_codes<float>(domain, M, N, H, codes.data(), down,
                                  row_scales.data(), down_scale, c, nullptr, nullptr, 0,
                                  tile_m, TileN);
}

}  // namespace

extern "C" int rk_npu_rk3562_w4a8_swiglu(
    rk_npu_iommu_domain* domain, int M, int H, int K, const float* a,
    const int8_t* gate_up, const float* gate_up_scale, float* middle) try {
    return w4a8_swiglu_impl(domain, M, H, K, a, gate_up, nullptr, gate_up_scale, middle,
                            nullptr, nullptr);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_w4a8_swiglu_packed(
    rk_npu_iommu_domain* domain, int M, int H, int K, const float* a,
    const rk_npu_rk3562_quant_b* gate_up, const float* gate_up_scale, float* middle) try {
    return w4a8_swiglu_impl(domain, M, H, K, a, nullptr, gate_up, gate_up_scale, middle,
                            nullptr, nullptr);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_w4a8_ffn(
    rk_npu_iommu_domain* domain, int M, int N, int K, int H, const float* a,
    const int8_t* gate_up, const float* gate_up_scale,
    const int8_t* down, const float* down_scale, float* c) try {
    return w4a8_ffn_impl(domain, M, N, K, H, a, gate_up, nullptr, gate_up_scale,
                         down, nullptr, down_scale, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_w4a8_ffn_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, int H, const float* a,
    const rk_npu_rk3562_quant_b* gate_up, const float* gate_up_scale,
    const rk_npu_rk3562_quant_b* down, const float* down_scale, float* c) try {
    return w4a8_ffn_impl(domain, M, N, K, H, a, nullptr, gate_up, gate_up_scale,
                         nullptr, down, down_scale, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

struct rk_npu_rk3562_moe_workspace {
    rk_npu_iommu_domain* domain;
    int hidden, intermediate;
    size_t tile_m = 0;
    TileBuffers gate_up, down;

    rk_npu_rk3562_moe_workspace(rk_npu_iommu_domain* d, int h, int i)
        : domain(d), hidden(h), intermediate(i), gate_up{d->ctx}, down{d->ctx} {}

    void use_tile_m(size_t tile) {
        if (tile_m == tile) return;
        gate_up.reset();
        down.reset();
        tile_m = tile;
    }
};

namespace {

struct ExpertData {
    int weight_bits = 8;
    const int8_t* gate_up = nullptr;
    const float* gate_up_scale = nullptr;
    const int8_t* down = nullptr;
    const float* down_scale = nullptr;
    const rk_npu_rk3562_quant_b* gate_up_packed = nullptr;
    const rk_npu_rk3562_quant_b* down_packed = nullptr;
};

ExpertData make_expert(const rk_npu_rk3562_expert& expert) {
    ExpertData out;
    out.weight_bits = expert.weight_bits;
    out.gate_up = expert.gate_up;
    out.gate_up_scale = expert.gate_up_scale;
    out.down = expert.down;
    out.down_scale = expert.down_scale;
    return out;
}

ExpertData make_expert(const rk_npu_rk3562_expert_packed& expert) {
    ExpertData out;
    out.weight_bits = expert.weight_bits;
    out.gate_up_scale = expert.gate_up_scale;
    out.down_scale = expert.down_scale;
    out.gate_up_packed = expert.gate_up;
    out.down_packed = expert.down;
    return out;
}

template <typename Input>
int run_moe_impl(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const Input* input, const float* row_scales, int expert_count, const ExpertData* experts,
    const ExpertData* shared, int top_k, const int32_t* expert_ids,
    const float* route_weights, float* output, rk_npu_rk3562_moe_workspace* workspace) {
    if (!domain || !domain->ctx || rows <= 0 || hidden <= 0 || intermediate <= 0 ||
        intermediate > std::numeric_limits<int>::max() / 2 || expert_count <= 0 ||
        top_k <= 0 || !input || !experts || !expert_ids || !route_weights || !output ||
        uint64_t(rows) * hidden > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(rows) * top_k > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(hidden) * intermediate * 2 > PTRDIFF_MAX)
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    for (size_t i = 0; i < size_t(rows) * top_k; ++i)
        if (expert_ids[i] < 0 || expert_ids[i] >= expert_count ||
            !std::isfinite(route_weights[i]) || route_weights[i] < 0)
            return RK_NPU_ERR_PARAM;

    if constexpr (std::is_same_v<Input, int8_t>) {
        if (!row_scales) return RK_NPU_ERR_PARAM;
        for (int row = 0; row < rows; ++row)
            if (!std::isfinite(row_scales[row]) || row_scales[row] <= 0)
                return RK_NPU_ERR_PARAM;
    }

    // Group rows by expert so one GEMM covers every route of an expert within
    // a chunk.  Per-route results are staged and combined in the original
    // (row, slot) order, so the output is bit-identical to the per-row loop.
    constexpr size_t TempBudget = 32 * 1024 * 1024;
    const size_t bytes_per_row =
        ((2 * size_t(top_k) + 1) * hidden + 3 * size_t(top_k) * intermediate) * sizeof(float);
    size_t chunk_size = bytes_per_row ? TempBudget / bytes_per_row : size_t(rows);
    chunk_size = std::max<size_t>(1, std::min<size_t>(64, std::min<size_t>(chunk_size, rows)));
    const int chunk = int(chunk_size);
    const size_t group_capacity = chunk_size * size_t(top_k);
    const size_t group_span = std::max(size_t(2) * intermediate, size_t(hidden));
    if (group_capacity > PTRDIFF_MAX / sizeof(float) / group_span) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(group_capacity);

    TileBuffers local_gate_up{domain->ctx}, local_down{domain->ctx};
    TileBuffers* gate_up_scratch = &local_gate_up;
    TileBuffers* down_scratch = &local_down;
    if (workspace) {
        if (workspace->domain != domain || workspace->hidden != hidden ||
            workspace->intermediate != intermediate)
            return RK_NPU_ERR_PARAM;
        workspace->use_tile_m(tile_m);
        gate_up_scratch = &workspace->gate_up;
        down_scratch = &workspace->down;
    }

    std::vector<Input> gathered(group_capacity * hidden);
    std::vector<float> gathered_scales(group_capacity);
    std::vector<float> projected(group_capacity * 2 * intermediate);
    std::vector<float> middle(group_capacity * intermediate);
    std::vector<float> down(group_capacity * hidden);
    std::vector<float> route_temp(size_t(chunk) * top_k * hidden);
    std::vector<float> shared_temp(size_t(chunk) * hidden);
    std::vector<std::vector<int>> groups(expert_count);

    auto run_expert = [&](const ExpertData& expert, int count) -> int {
        if ((expert.weight_bits != 4 && expert.weight_bits != 8) ||
            !expert.gate_up_scale || !expert.down_scale)
            return RK_NPU_ERR_PARAM;
        const bool packed = expert.gate_up_packed || expert.down_packed;
        const PackedBImpl* gu = nullptr;
        const PackedBImpl* dn = nullptr;
        if (packed) {
            if (!expert.gate_up_packed || !expert.down_packed) return RK_NPU_ERR_PARAM;
            gu = quant_handle(expert.gate_up_packed, 2 * intermediate, hidden, expert.weight_bits);
            dn = quant_handle(expert.down_packed, hidden, intermediate, expert.weight_bits);
            if (!gu || !dn) return RK_NPU_ERR_PARAM;
        }

        int rc;
        if constexpr (std::is_same_v<Input, int8_t>) {
            if (!packed) {
                if (!expert.gate_up ||
                    (expert.weight_bits == 4 &&
                     !i4_codes(expert.gate_up, size_t(hidden) * intermediate * 2)))
                    return RK_NPU_ERR_PARAM;
            }
            for (size_t col = 0; col < size_t(intermediate) * 2; ++col)
                if (!std::isfinite(expert.gate_up_scale[col]) || expert.gate_up_scale[col] <= 0)
                    return RK_NPU_ERR_PARAM;
            const auto epilogue = [&](uint32_t bits, size_t index, size_t col) {
                return (float(signed_accumulator(bits)) * gathered_scales[index / (2 * intermediate)]) *
                       expert.gate_up_scale[col];
            };
            if (packed) {
                const BSource src = quant_source(gu);
                TileBuffers* scratch = ensure_scratch(gate_up_scratch, tile_m, gu->tile_n, gu->tile_k);
                rc = run_gemm<int8_t, uint32_t>(domain, count, 2 * intermediate, hidden, 1,
                    gathered.data(), nullptr, projected.data(), epilogue,
                    TilePrecision::INT8, RK_NPU_FUSE_NONE, nullptr, scratch,
                    false, nullptr, &src, gu->tile_k, tile_m, gu->tile_n);
            } else {
                rc = run_gemm<int8_t, uint32_t>(domain, count, 2 * intermediate, hidden, 1,
                    gathered.data(), expert.gate_up, projected.data(), epilogue,
                    TilePrecision::INT8, RK_NPU_FUSE_NONE, nullptr, gate_up_scratch,
                    false, nullptr, nullptr, 0, tile_m, TileN);
            }
        } else {
            if (!packed && !expert.gate_up) return RK_NPU_ERR_PARAM;
            if (packed) {
                const BSource src = quant_source(gu);
                TileBuffers* scratch = ensure_scratch(gate_up_scratch, tile_m, gu->tile_n, gu->tile_k);
                rc = run_quant(domain, count, 2 * intermediate, hidden, expert.weight_bits,
                               gathered.data(), nullptr, nullptr, expert.gate_up_scale,
                               projected.data(), true, scratch, &src, gu->tile_k,
                               tile_m, gu->tile_n);
            } else {
                rc = run_quant(domain, count, 2 * intermediate, hidden, expert.weight_bits,
                               gathered.data(), expert.gate_up, nullptr,
                               expert.gate_up_scale, projected.data(), true, gate_up_scratch,
                               nullptr, 0, tile_m, TileN);
            }
        }
        if (rc != RK_NPU_OK) return rc;
        for (int m = 0; m < count; ++m) {
            const float* row = projected.data() + size_t(m) * intermediate * 2;
            float* out = middle.data() + size_t(m) * intermediate;
            for (int h = 0; h < intermediate; ++h) {
                const float gate = row[h];
                out[h] = (gate / (1.0f + std::exp(-gate))) * row[intermediate + h];
            }
        }
        if (packed) {
            const BSource src = quant_source(dn);
            TileBuffers* scratch = ensure_scratch(down_scratch, tile_m, dn->tile_n, dn->tile_k);
            rc = run_quant(domain, count, hidden, intermediate, expert.weight_bits,
                           middle.data(), nullptr, nullptr, expert.down_scale, down.data(),
                           true, scratch, &src, dn->tile_k, tile_m, dn->tile_n);
        } else {
            if (!expert.down) return RK_NPU_ERR_PARAM;
            rc = run_quant(domain, count, hidden, intermediate, expert.weight_bits,
                           middle.data(), expert.down, nullptr, expert.down_scale,
                           down.data(), true, down_scratch, nullptr, 0, tile_m, TileN);
        }
        return rc;
    };

    for (int base = 0; base < rows; base += chunk) {
        const int count = std::min(chunk, rows - base);
        for (auto& group : groups) group.clear();
        for (int r = 0; r < count; ++r)
            for (int slot = 0; slot < top_k; ++slot) {
                const size_t i = size_t(base + r) * top_k + slot;
                if (route_weights[i] == 0) continue;
                groups[expert_ids[i]].push_back(r * top_k + slot);
            }

        for (int e = 0; e < expert_count; ++e) {
            const auto& routes = groups[e];
            if (routes.empty()) continue;
            for (size_t m = 0; m < routes.size(); ++m) {
                const int row = routes[m] / top_k;
                const Input* src = input + size_t(base + row) * hidden;
                std::copy_n(src, hidden, gathered.data() + m * hidden);
                if constexpr (std::is_same_v<Input, int8_t>)
                    gathered_scales[m] = row_scales[base + row];
            }
            const int rc = run_expert(experts[e], int(routes.size()));
            if (rc != RK_NPU_OK) return rc;
            for (size_t m = 0; m < routes.size(); ++m)
                std::copy_n(down.data() + m * hidden, hidden,
                            route_temp.data() + size_t(routes[m]) * hidden);
        }

        if (shared) {
            for (int r = 0; r < count; ++r) {
                const Input* src = input + size_t(base + r) * hidden;
                std::copy_n(src, hidden, gathered.data() + size_t(r) * hidden);
                if constexpr (std::is_same_v<Input, int8_t>)
                    gathered_scales[r] = row_scales[base + r];
            }
            const int rc = run_expert(*shared, count);
            if (rc != RK_NPU_OK) return rc;
            std::copy_n(down.data(), size_t(count) * hidden, shared_temp.data());
        }

        for (int r = 0; r < count; ++r) {
            float* out = output + size_t(base + r) * hidden;
            std::fill_n(out, hidden, 0.0f);
            for (int slot = 0; slot < top_k; ++slot) {
                const float coefficient = route_weights[size_t(base + r) * top_k + slot];
                if (coefficient == 0) continue;
                const float* value = route_temp.data() + size_t(r * top_k + slot) * hidden;
                for (int d = 0; d < hidden; ++d) out[d] += coefficient * value[d];
            }
            if (shared) {
                const float* value = shared_temp.data() + size_t(r) * hidden;
                for (int d = 0; d < hidden; ++d) out[d] += 1.0f * value[d];
            }
        }
    }
    return RK_NPU_OK;
}

template <typename Input, typename Expert>
int run_moe(rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
            const Input* input, const float* row_scales, int expert_count,
            const Expert* experts, const Expert* shared, int top_k,
            const int32_t* expert_ids, const float* route_weights, float* output,
            rk_npu_rk3562_moe_workspace* workspace) {
    if (!experts || expert_count <= 0) return RK_NPU_ERR_PARAM;
    std::vector<ExpertData> converted(expert_count);
    for (int i = 0; i < expert_count; ++i) converted[i] = make_expert(experts[i]);
    ExpertData shared_data;
    if (shared) shared_data = make_expert(*shared);
    return run_moe_impl(domain, rows, hidden, intermediate, input, row_scales, expert_count,
                        converted.data(), shared ? &shared_data : nullptr, top_k,
                        expert_ids, route_weights, output, workspace);
}

}  // namespace

extern "C" rk_npu_rk3562_moe_workspace* rk_npu_rk3562_moe_workspace_create(
    rk_npu_iommu_domain* domain, int hidden, int intermediate) {
    if (!domain || !domain->ctx || hidden <= 0 || intermediate <= 0) return nullptr;
    return new (std::nothrow) rk_npu_rk3562_moe_workspace(domain, hidden, intermediate);
}

extern "C" void rk_npu_rk3562_moe_workspace_free(rk_npu_rk3562_moe_workspace* workspace) {
    delete workspace;
}

extern "C" int rk_npu_rk3562_moe_f32(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const float* input, int expert_count, const rk_npu_rk3562_expert* experts,
    const rk_npu_rk3562_expert* shared, int top_k, const int32_t* expert_ids,
    const float* route_weights, float* output) try {
    return run_moe(domain, rows, hidden, intermediate, input, nullptr, expert_count, experts,
                   shared, top_k, expert_ids, route_weights, output, nullptr);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_moe_i8(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const int8_t* input, const float* row_scales, int expert_count,
    const rk_npu_rk3562_expert* experts, const rk_npu_rk3562_expert* shared,
    int top_k, const int32_t* expert_ids, const float* route_weights, float* output) try {
    return run_moe(domain, rows, hidden, intermediate, input, row_scales, expert_count, experts,
                   shared, top_k, expert_ids, route_weights, output, nullptr);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_moe_f32_packed(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const float* input, int expert_count, const rk_npu_rk3562_expert_packed* experts,
    const rk_npu_rk3562_expert_packed* shared, int top_k, const int32_t* expert_ids,
    const float* route_weights, float* output,
    rk_npu_rk3562_moe_workspace* workspace) try {
    return run_moe(domain, rows, hidden, intermediate, input, nullptr, expert_count, experts,
                   shared, top_k, expert_ids, route_weights, output, workspace);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_moe_i8_packed(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const int8_t* input, const float* row_scales, int expert_count,
    const rk_npu_rk3562_expert_packed* experts, const rk_npu_rk3562_expert_packed* shared,
    int top_k, const int32_t* expert_ids, const float* route_weights, float* output,
    rk_npu_rk3562_moe_workspace* workspace) try {
    return run_moe(domain, rows, hidden, intermediate, input, row_scales, expert_count, experts,
                   shared, top_k, expert_ids, route_weights, output, workspace);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}


namespace rknpu2_matmul_open::rk3562 {
namespace {
size_t blocks(size_t count, size_t tile) { return (count + tile - 1) / tile; }
}  // namespace

PackedKv::~PackedKv() {
    if (memory_.handle) rk_npu_mem_free(ctx_, &memory_);
}

int PackedKv::allocate(rk_npu_iommu_domain* domain, int heads, int capacity, int channels, bool key, bool wide) {
    if (memory_.handle || !domain || !domain->ctx || heads <= 0 || capacity <= 0 || channels <= 0)
        return RK_NPU_ERR_PARAM;
    key_ = key;
    wide_ = wide;
    // Wide QK packs more keys per tile and keeps the common head dimension
    // in one reduction. Wide PV increases K along the token axis instead.
    if (wide) {
        tile_n_ = key ? 128 : std::min<size_t>(128, k_align_up(channels, KvTile));
        tile_k_ = key ? std::min<size_t>(256, reduction_tile(channels, TilePrecision::FP16)) : 256;
    }
    const size_t tb = blocks(capacity, token_tile()), cb = blocks(channels, channel_tile());
    if (uint64_t(heads) * tb > PTRDIFF_MAX / tile_bytes() / cb) return RK_NPU_ERR_PARAM;

    const uint64_t bytes = uint64_t(heads) * tb * cb * tile_bytes();
    const int result = rk_npu_mem_alloc(domain, bytes, RK_NPU_MEM_DATA_DEFAULT, &memory_);
    if (result != RK_NPU_OK) return result;
    ctx_ = domain->ctx;
    domain_ = domain;
    heads_ = heads;
    capacity_ = capacity;
    channels_ = channels;
    token_blocks_ = tb;
    channel_blocks_ = cb;
    std::memset(memory_.vaddr, 0, bytes);
    return rk_npu_mem_sync(ctx_, &memory_, RK_NPU_SYNC_TO_DEVICE);
}

int PackedKv::copy_to(PackedKv& dst, int capacity, int tokens, bool wide) const {
    if (tokens < 0 || tokens > capacity_ || tokens > capacity) return RK_NPU_ERR_PARAM;
    int result = dst.allocate(domain_, heads_, capacity, channels_, key_, wide);
    if (result != RK_NPU_OK || !tokens) return result;

    if (wide != wide_) {
        // Promotion reads each valid row from the existing 32x32 tiles.
        // Padding and any truncated rows are left zero in the new allocation.
        std::vector<uint16_t> row(channels_);
        const auto* data = static_cast<const uint8_t*>(memory_.vaddr);
        for (int head = 0; head < heads_; ++head) {
            for (int token = 0; token < tokens; ++token) {
                for (size_t channel = 0; channel < size_t(channels_); channel += KvTile) {
                    const size_t count = std::min(KvTile, size_t(channels_) - channel);
                    const auto* tile = reinterpret_cast<const uint16_t*>(data + tile_offset(
                        head, key_ ? token : channel, key_ ? channel : token));
                    if (key_) {
                        std::copy_n(tile + (token % KvTile) * KvTile, count, row.data() + channel);
                    } else {
                        for (size_t n = 0; n < count; ++n)
                            row[channel + n] = tile[n * KvTile + token % KvTile];
                    }
                }
                dst.write(head, token, 1, row.data());
            }
            result = dst.sync(head, 0, tokens);
            if (result != RK_NPU_OK) return result;
        }
        return RK_NPU_OK;
    }

    const size_t copied_bytes = blocks(tokens, token_tile()) * channel_blocks_ * tile_bytes();
    const size_t src_stride = token_blocks_ * channel_blocks_ * tile_bytes();
    const size_t dst_stride = dst.token_blocks_ * channel_blocks_ * tile_bytes();
    auto* output = static_cast<uint8_t*>(dst.memory_.vaddr);
    const auto* input = static_cast<const uint8_t*>(memory_.vaddr);
    for (int head = 0; head < heads_; ++head) {
        std::memcpy(output + head * dst_stride, input + head * src_stride, copied_bytes);
        result = dst.sync(head, 0, tokens);
        if (result != RK_NPU_OK) return result;
    }
    return RK_NPU_OK;
}

void PackedKv::swap(PackedKv& other) noexcept {
    using std::swap;
    swap(domain_, other.domain_);
    swap(ctx_, other.ctx_);
    swap(memory_, other.memory_);
    swap(heads_, other.heads_);
    swap(capacity_, other.capacity_);
    swap(channels_, other.channels_);
    swap(token_blocks_, other.token_blocks_);
    swap(channel_blocks_, other.channel_blocks_);
    swap(key_, other.key_);
    swap(wide_, other.wide_);
    swap(tile_n_, other.tile_n_);
    swap(tile_k_, other.tile_k_);
}

size_t PackedKv::tile_offset(int head, size_t n, size_t k) const {
    const size_t token_block = (key_ ? n : k) / token_tile();
    const size_t channel_block = (key_ ? k : n) / channel_tile();
    return ((size_t(head) * token_blocks_ + token_block) * channel_blocks_ + channel_block) * tile_bytes();
}

void PackedKv::write(int head, int start, int tokens, const uint16_t* rows) {
    auto* data = static_cast<uint8_t*>(memory_.vaddr);
    for (int i = 0; i < tokens; ++i) {
        const size_t token = size_t(start) + i;
        const auto* row = rows + size_t(i) * channels_;
        for (size_t channel = 0; channel < size_t(channels_); channel += channel_tile()) {
            const size_t count = std::min(channel_tile(), size_t(channels_) - channel);
            auto* tile = reinterpret_cast<uint16_t*>(data + tile_offset(
                head, key_ ? token : channel, key_ ? channel : token));
            if (key_) {
                const size_t n = token % tile_n_;
                auto* group = tile + n / 8 * 8 * tile_k_ + n % 8 * KvTile;
                for (size_t k = 0; k < count; k += KvTile)
                    std::copy_n(row + channel + k, std::min(KvTile, count - k), group + 8 * k);
            } else {
                const size_t k = token % tile_k_;
                auto* surface = tile + k / KvTile * 8 * KvTile + k % KvTile;
                for (size_t n = 0; n < count; ++n)
                    surface[n / 8 * 8 * tile_k_ + n % 8 * KvTile] = row[channel + n];
            }
        }
    }
}

int PackedKv::sync(int head, int start, int tokens) const {
    const size_t first = size_t(start) / token_tile();
    const size_t end = blocks(size_t(start) + tokens, token_tile());
    const size_t offset = (size_t(head) * token_blocks_ + first) * channel_blocks_ * tile_bytes();
    rk_npu_mem view{};
    const int result = rk_npu_mem_view(&memory_, offset, (end - first) * channel_blocks_ * tile_bytes(), &view);
    return result == RK_NPU_OK ? rk_npu_mem_sync(ctx_, &view, RK_NPU_SYNC_TO_DEVICE) : result;
}

uint64_t PackedKv::dma_address(int head, size_t n, size_t k) const {
    return memory_.dma_addr + tile_offset(head, n, k);
}

bool PackedKv::matches(rk_npu_iommu_domain* domain, int head, int n, int k) const {
    return domain == domain_ && head >= 0 && head < heads_ && n > 0 && k > 0 &&
           (key_ ? n <= capacity_ && k == channels_ : k <= capacity_ && n == channels_);
}

int gram_fp16(rk_npu_iommu_domain* domain, int rows, int columns, const uint16_t* a, float* c) {
    return run_gemm<uint16_t, float>(domain, rows, rows, columns, 1, a, a, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, nullptr, true);
}

int f16f16f32_transpose_b(rk_npu_iommu_domain* domain, int M, int N, int K,
                          const uint16_t* a, const uint16_t* b, float* c) {
    return run_gemm<uint16_t, float>(domain, M, N, K, 1, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::FP16,
        RK_NPU_FUSE_NONE, nullptr, nullptr, true);
}

struct Tf32GemmWorkspace::Impl {
    rk_npu_iommu_domain* domain;
    int K;
    TileBuffers buffers;
};

Tf32GemmWorkspace::~Tf32GemmWorkspace() { delete impl_; }

int Tf32GemmWorkspace::run(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                           const float* a, const float* b, float* c) {
    if (!domain || !domain->ctx) return RK_NPU_ERR_PARAM;
    if (impl_ && (impl_->domain != domain || impl_->K != K)) return RK_NPU_ERR_PARAM;
    if (!impl_) {
        impl_ = new (std::nothrow) Impl{domain, K, TileBuffers{domain->ctx}};
        if (!impl_) return RK_NPU_ERR_NOMEM;
    }
    const int result = run_gemm<float, float>(domain, M, N, K, batches, a, b, c,
        [](float value, size_t, size_t) { return value; }, TilePrecision::TF32,
        RK_NPU_FUSE_NONE, nullptr, &impl_->buffers);
    if (result != RK_NPU_OK) {
        delete impl_;
        impl_ = nullptr;
    }
    return result;
}

struct PackedGemmWorkspace::Impl {
    rk_npu_iommu_domain* domain;
    TileBuffers buffers;
};

PackedGemmWorkspace::~PackedGemmWorkspace() { delete impl_; }

int PackedGemmWorkspace::run(rk_npu_iommu_domain* domain, int M, int N, int K,
                              const uint16_t* a, const PackedKv& b, int head, float* c) {
    if (!domain || !domain->ctx || M <= 0 || !a || !c || !b.matches(domain, head, N, K) ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(*a) || uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (impl_ && impl_->domain != domain) return RK_NPU_ERR_DOMAIN;
    const size_t tile_n = b.tile_n(), tile_k = b.tile_k();
    const bool wide = tile_n > KvTile || tile_k > KvTile;
    const size_t tile_m = wide && M > 16 ? std::min<size_t>(128, k_align_up(M, 16)) : 16;
    constexpr size_t dma_budget = 512 * 1024;
    const size_t slots = std::min({ChainSlots, dma_budget / (tile_m * tile_k * sizeof(uint16_t)),
                                  dma_budget / (tile_m * tile_n * sizeof(float))});
    if (!impl_ || impl_->buffers.tile_m != tile_m ||
        impl_->buffers.tile_n != tile_n || impl_->buffers.tile_k != tile_k) {
        std::unique_ptr<Impl> prepared(new (std::nothrow) Impl{domain, TileBuffers{domain->ctx}});
        if (!prepared) return RK_NPU_ERR_NOMEM;
        const int error = prepare_tile(domain, prepared->buffers, TilePrecision::FP16, tile_k, true,
                                       false, RK_NPU_FUSE_NONE, slots, false, false, tile_m, tile_n);
        if (error != RK_NPU_OK) return error;
        delete impl_;
        impl_ = prepared.release();
    }
    const int result = run_resident_gemm(impl_->buffers, M, N, K, a, b, head, c, slots);
    if (result != RK_NPU_OK) {
        delete impl_;
        impl_ = nullptr;
    }
    return result;
}

}  // namespace rknpu2_matmul_open::rk3562

/* ---- common device-plan API, RK3562 backend ---- */
struct rk_npu_matmul_f16_device_plan {
    rk_npu_rk3562_gemm_plan* impl;
};

extern "C" rk_npu_matmul_f16_device_plan* rk_npu_matmul_f16_device_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_matmul_f16_epilogue* epilogue) {
    if (!epilogue) return nullptr;
    rk_npu_rk3562_gemm_epilogue ep{};
    ep.bias = epilogue->bias;
    ep.fuse_residual = epilogue->fuse_residual;
    rk_npu_rk3562_gemm_plan* impl =
        rk_npu_rk3562_gemm_plan_create_f16_device_ep(domain, M, N, K, &ep);
    if (!impl) return nullptr;
    auto* plan = new (std::nothrow) rk_npu_matmul_f16_device_plan{impl};
    if (!plan) {
        rk_npu_rk3562_gemm_plan_free(impl);
        return nullptr;
    }
    return plan;
}

extern "C" int rk_npu_matmul_f16_device_plan_pack_b(
    rk_npu_matmul_f16_device_plan* plan, const uint16_t* B_rowmajor_kn) {
    if (!plan || !plan->impl || !B_rowmajor_kn) return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_gemm_plan_pack_b(plan->impl, B_rowmajor_kn);
}

extern "C" int rk_npu_matmul_f16_device_plan_run_host_a(
    rk_npu_matmul_f16_device_plan* plan, int M, const uint16_t* A_rowmajor_mk,
    const uint16_t* residual_mn) {
    if (!plan || !plan->impl || !A_rowmajor_mk) return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_gemm_plan_run_host_a_ep(plan->impl, M, A_rowmajor_mk,
                                                 residual_mn);
}

extern "C" int rk_npu_matmul_f16_device_plan_run_device_a(
    rk_npu_matmul_f16_device_plan* plan, int M, const rk_npu_mem* A,
    const rk_npu_mem* residual_mn) {
    if (!plan || !plan->impl || !A) return RK_NPU_ERR_PARAM;
    return rk_npu_rk3562_gemm_plan_run_device_a_ep(plan->impl, M, A, residual_mn);
}

extern "C" const rk_npu_mem* rk_npu_matmul_f16_device_plan_output_mem(
    const rk_npu_matmul_f16_device_plan* plan) {
    if (!plan || !plan->impl) return nullptr;
    return rk_npu_rk3562_gemm_plan_output_mem(plan->impl);
}

extern "C" int rk_npu_matmul_f16_device_plan_output_rows(
    const rk_npu_matmul_f16_device_plan* plan) {
    if (!plan || !plan->impl) return 0;
    return rk_npu_rk3562_gemm_plan_output_rows(plan->impl);
}

extern "C" void rk_npu_matmul_f16_device_plan_free(
    rk_npu_matmul_f16_device_plan* plan) {
    if (!plan) return;
    if (plan->impl) rk_npu_rk3562_gemm_plan_free(plan->impl);
    delete plan;
}

extern "C" int rk_npu_attention_f16_run_compact(
    rk_npu_iommu_domain* domain, int heads, int kv_heads, int queries,
    int keys, int dim, const uint16_t* Q, const uint16_t* K,
    const uint16_t* V, float scale, uint16_t* output) {
    return rk_npu_rk3562_attention_f16_half(domain, heads, kv_heads, queries,
                                            keys, dim, Q, K, V, scale, 0,
                                            nullptr, output);
}
