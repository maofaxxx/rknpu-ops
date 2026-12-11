#include "rk_npu_rk3562.h"
#include "rk_npu_swiglu_fp32_neon.h"
#include "rk_npu_rk3562_gemm.h"
#include "rk_npu_rk3562_packed_kv.h"
#include "rk_npu_rk3562_softmax.h"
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
#include <sys/ioctl.h>
#include <type_traits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct PackedBImpl;
// INT8 matmul over weights in the native layout, see "Streaming INT8 matmul".
template <typename Output, typename Epilogue>
int run_stream_gemm(rk_npu_iommu_domain* domain, const PackedBImpl* p, int M, int N, int K,
                    const int8_t* codes, Output* c, Epilogue epilogue, bool swiglu = false);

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
    size_t a_slots = 0;       /* staged A slots of the pending chain; 0 = one per task */
    bool share_input = false; /* single M tile: one staged A slot per K tile */
    bool resident = false;    /* weights stay in their own memory: no B staging buffer */
    bool stage_b = true;      /* the current call stages B; resident weights never do */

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
        a_slots = 0;
        share_input = false;
        resident = false;
        stage_b = true;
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

/* Resident INT8 weights use most of the CBUF for one tile: eleven 32 KiB banks.
 * Each task costs a fixed amount on top of its bytes, so bigger tiles stream
 * weights faster; the 192 KiB generic budget would leave the banks idle. */
constexpr size_t QuantTileBytes = 11 * 32 * 1024;

size_t k_tile_cap(TilePrecision precision) {
    return k_tile_cap_for(TileM, TileN, precision);
}

size_t k_tile_align(TilePrecision precision) {
    return 64 / k_element_size(precision);
}

size_t k_align_up(size_t value, size_t align) {
    return align ? (value + align - 1) / align * align : value;
}

/* Quantized calls use small row tiles instead of unconditionally computing a
 * full 256-row tile.  A decode step has one row; the NPU accepts a four-row
 * feature grain and every empty row of the 16-row tile costs time (one and
 * two rows are slower again). */
size_t quant_tile_m(size_t rows) {
    if (rows <= 4) return 4;
    return std::min(TileM, (rows + 15) / 16 * 16);
}

// Resident weights fix K at upload time. Split larger prefill batches along M
// rather than changing that packed K stride to fit the CBUF budget.
size_t quant_resident_tile_m(size_t rows, size_t tile_k, size_t tile_n) {
    const size_t capacity = QuantTileBytes / tile_k;
    if (capacity <= tile_n) return 0;
    const size_t limit = std::min(TileM, (capacity - tile_n) / 16 * 16);
    return std::min(rows, limit);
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
    buffers.resident = resident;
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
    // The upper field of 0x1040 is the CBUF bank the weights start at, so
    // they start right after the banks the input tile fills: for INT8 one
    // 32 KiB bank per 512 input lines.  Starting them after the tile-sized
    // count starved the weight stream; board sweeps show 10-18% faster
    // weights with the minimum and wrong results when more than 512 lines
    // share a bank.  Other precisions keep the previous count until their
    // line layout is measured.
    const size_t input_banks = std::max<size_t>(1, (tile_m * k_bytes + 32767) / 32768);
    const uint32_t weight_start_bank = precision == TilePrecision::INT8 && !wide ? uint32_t(input_banks) : cbuf_banks;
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
        E(0x0201, 0x1040, weight_start_bank << 25),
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
    // Only this chain's bodies were written: the clean stops at its last tail
    // instead of covering every slot of the buffer.
    const size_t command_bytes =
        (prefix + (count - 1) * stride + (count <= full ? body_words : patch_body) + 4) * sizeof(uint64_t);
    int rc = sync_input ?
        sync_prefix(buffers.ctx, buffers.a, (buffers.a_slots ? buffers.a_slots : count) * buffers.a_stride,
                    RK_NPU_SYNC_TO_DEVICE) : RK_NPU_OK;
    if (rc != RK_NPU_OK) return rc;
    rc = sync_prefix(buffers.ctx, buffers.commands, command_bytes, RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;
    if (buffers.b_stride && buffers.stage_b) {
        rc = sync_prefix(buffers.ctx, buffers.b, count * buffers.b_stride, RK_NPU_SYNC_TO_DEVICE);
        if (rc != RK_NPU_OK) return rc;
    }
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
    // Set for weights in the native layout: run_gemm takes the streaming path.
    const PackedBImpl* stream = nullptr;

    uint64_t dma(size_t nt, size_t kt) const {
        const size_t tile = nt * k_tiles + kt;
        const size_t seg = tile / tiles_per_segment;
        const size_t off = (tile % tiles_per_segment) * tile_bytes;
        return segments[seg].dma_addr + off;
    }
};

/* INT8 accumulator with one scale per matrix row (row stride ld) and one per
 * column.  run_gemm stores it with a loop the compiler can vectorize. */
template <typename Output>
struct QuantEpilogue {
    const float* row_scale;
    const float* col_scale;
    size_t ld;

    static Output scale(uint32_t bits, float rows, float cols) {
        int32_t value;
        std::memcpy(&value, &bits, sizeof(value));
        const float scaled = (float(value) * rows) * cols;
        if constexpr (std::is_same_v<Output, float>) return scaled;
        else return rknpu2_matmul_open::bits::float_to_half(scaled);
    }
    Output operator()(uint32_t bits, size_t index, size_t col) const {
        return scale(bits, row_scale[index / ld], col_scale[col]);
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
             const rk_npu_mem* device_a = nullptr, bool reuse_b = false, bool swiglu = false) {
    if (!domain || !domain->ctx || M <= 0 || N <= 0 || K <= 0 || batches <= 0 ||
        (!a && !device_a) || (!b && !resident_b && !reuse_b) || (!c && copy_output))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (uint64_t(M) * K > PTRDIFF_MAX / sizeof(*a) / batches ||
        uint64_t(K) * N > PTRDIFF_MAX / sizeof(*b) / batches ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c) / batches)
        return RK_NPU_ERR_PARAM;
    if (resident_b && resident_b->stream) {
        // Native-layout weights only run as a plain single-batch INT8 matmul.
        if (precision != TilePrecision::INT8 || !std::is_same_v<Input, int8_t> ||
            !std::is_same_v<Accumulator, uint32_t> || HalfOutput || batches != 1 ||
            op != RK_NPU_FUSE_NONE || operand || gelu_bias || transpose_a || transpose_b ||
            device_a || reuse_b || !copy_output || lda || ldb || ldc || a_batch_stride ||
            b_batch_stride || c_batch_stride) {
            return RK_NPU_ERR_PARAM;
        }
        return run_stream_gemm<Output>(domain, resident_b->stream, M, N, K,
                                       reinterpret_cast<const int8_t*>(a), c, epilogue, swiglu);
    }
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

    if (resident_b && precision == TilePrecision::INT8 && k_tile_override) {
        tile_m = quant_resident_tile_m(tile_m, k_tile_override, tile_n);
        if (!tile_m) return RK_NPU_ERR_PARAM;
    }
    // Wide FP16 allocates 6 CBUF banks (192 KiB) for data and 6 banks (192 KiB)
    // for weights; larger weight tiles overflow the weight CBUF banks and race
    // with the MAC pipeline (causing non-deterministic output corruption).
    const bool want_wide = (tile_m == TileM && tile_n == TileN && k_tile_override == 0) &&
                           !HalfOutput &&
                           std::getenv("RK_NPU_GEMM_NO_WIDE") == nullptr &&
                           precision == TilePrecision::FP16 && op == RK_NPU_FUSE_NONE &&
                           !gelu_bias && !transpose_a && !transpose_b && batches == 1 &&
                           !scratch && K % 32 == 0 && N % 8 == 0 && N >= 256 && N <= 65535 &&
                           uint64_t(N) * uint64_t(K) * sizeof(uint16_t) <= 192u * 1024u;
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
    // The core addresses weights and inputs in whole K blocks.  A tile cut to
    // an unaligned cap misplaces every column group but the first, so the cap
    // is a whole number of blocks, as in resolve_k_tile.
    const size_t k_align = k_tile_align(precision);
    const size_t tile_k_cap = (resident_b && precision == TilePrecision::INT8 ?
        QuantTileBytes / (tile_m + tile_n) : k_tile_cap_for(tile_m, tile_n, precision)) / k_align * k_align;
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
        const size_t b_bytes = (op != RK_NPU_FUSE_NONE || resident_b) ? 0 : weight_bytes;
        const size_t c_bytes = tile_m * tile_n * sizeof(float);
        constexpr size_t max_dma_bytes = 512 * 1024;
        if (a_bytes) slots = std::min(slots, max_dma_bytes / a_bytes);
        if (b_bytes) slots = std::min(slots, max_dma_bytes / b_bytes);
        if (c_bytes) slots = std::min(slots, max_dma_bytes / c_bytes);
        if (slots < 1) slots = 1;
    }
    // Resident weights are read from their own memory, so the chain never
    // stages B: no B buffer, and no B cache clean before each submit.
    const bool resident = resident_b != nullptr;
    if (!buffers.commands.handle || (!resident && buffers.resident)) {
        if (buffers.commands.handle) buffers.reset();
        const int prepared = prepare_tile(domain, buffers, precision, tile_k, resident,
                                          HalfOutput, op, slots, false, gelu_bias != nullptr, tile_m, tile_n, wide);
        if (prepared != RK_NPU_OK) return prepared;
    } else if (buffers.tile_m != tile_m || buffers.tile_n != tile_n ||
               buffers.tile_k != tile_k || buffers.wide != wide) {
        return RK_NPU_ERR_PARAM;
    }
    buffers.stage_b = !resident;

    // A call without a fused operand stages one packed input slot per (M, K)
    // tile inside a chain and points every task of that tile at it, instead of
    // restaging the same rows for each N tile.  Slots are renumbered per chain.
    const size_t a_tiles = m_tiles * k_tiles;
    buffers.share_input = batches == 1 && a_tiles <= ChainSlots && !operand && !gelu_bias &&
                          !device_a && !wide;
    std::vector<unsigned char> staged(buffers.share_input ? a_tiles : 0, 0);
    std::vector<size_t> slot_of(buffers.share_input ? a_tiles : 0, 0);
    struct Tile { size_t batch, m, n, k, a_slot; };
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
        if (buffers.share_input) {
            size_t used = 0;
            for (size_t i = 0; i < count; ++i) used = std::max(used, queued[i].a_slot + 1);
            buffers.a_slots = used;
        }
        const int rc = submit_chain(buffers, count, sync_c, device_a == nullptr);
        if (rc != RK_NPU_OK) return rc;
        if (!copy_output) {
            count = 0;
            return RK_NPU_OK;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto [batch, m, n, k, a_slot] = queued[i];
            (void)a_slot;
            const size_t rows = std::min(tile_m, size_t(M) - m);
            const size_t cols = std::min(tile_n, size_t(N) - n);
            const auto* output = reinterpret_cast<const TileOutput*>(
                static_cast<const char*>(buffers.c.vaddr) + i * buffers.c_stride);
            // Output slots are cold after the FROM_DEVICE sync; start the misses early.
            if (i + 2 < count) __builtin_prefetch(static_cast<const char*>(buffers.c.vaddr) + (i + 2) * buffers.c_stride);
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
                if constexpr (std::is_same_v<Epilogue, QuantEpilogue<Output>> && !HalfOutput) {
                    // One row scale for the whole row: no per-element division.
                    const float row_scale = epilogue.row_scale[offset / c_ld];
                    const float* col_scale = epilogue.col_scale + n;
                    const auto* values = reinterpret_cast<const uint32_t*>(output + row * tile_n);
                    Output* dst = c + offset;
                    if (k_tiles == 1) {
                        for (size_t col = 0; col < cols; ++col)
                            dst[col] = QuantEpilogue<Output>::scale(values[col], row_scale, col_scale[col]);
                    } else {
                        Accumulator* sum = partial.data() + row * tile_n;
                        const bool first = k == 0;
                        const bool last = k + tile_k >= size_t(K);
                        for (size_t col = 0; col < cols; ++col)
                            sum[col] = (first ? Accumulator{} : sum[col]) + values[col];
                        if (last)
                            for (size_t col = 0; col < cols; ++col)
                                dst[col] = QuantEpilogue<Output>::scale(sum[col], row_scale, col_scale[col]);
                    }
                    continue;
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
        buffers.a_slots = 0;
        std::fill(staged.begin(), staged.end(), 0);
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
                    size_t a_slot = count;
                    if (buffers.share_input) {
                        const size_t tile = m / tile_m * k_tiles + k / tile_k;
                        if (staged[tile]) a_slot = slot_of[tile];
                        else slot_of[tile] = a_slot;
                        staged[tile] = 1;
                    }
                    const bool stage = a_slot == count;
                    auto* packed_a = reinterpret_cast<Input*>(static_cast<char*>(buffers.a.vaddr) + a_slot * buffers.a_stride);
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
                    if (stage && !device_a && (rows != tile_m || reduction != tile_k))
                        std::fill_n(packed_a, tile_m * tile_k, Input{});
                    if (device_a) {
                        auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
                        const uint64_t a_dma = device_a->dma_addr +
                                               (size_t(batch) * a_bstride +
                                                size_t(m) * size_t(K)) * sizeof(Input);
                        words[count * buffers.command_stride + buffers.input_word] =
                            E(0x0201, InputAddressReg, uint32_t(a_dma));
                    } else if (!stage) {
                        // The input slot already holds this K tile.
                    } else if (transpose_a) {
                        for (size_t row = 0; row < rows; ++row)
                            for (size_t z = 0; z < reduction; ++z)
                                packed_a[row * tile_k + z] = batch_a[(k + z) * a_ld + m + row];
                    } else if (a_ld == int(K) && reduction == tile_k) {
                        // K tiles are strided by the full row width in row-major A.
                        for (size_t row = 0; row < rows; ++row) {
                            std::memcpy(packed_a + row * tile_k,
                                        batch_a + (m + row) * size_t(K) + k,
                                        tile_k * sizeof(Input));
                        }
                        if (rows < tile_m) {
                            std::fill_n(packed_a + rows * tile_k,
                                        (tile_m - rows) * tile_k, Input{});
                        }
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
                    if (buffers.share_input) {
                        auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
                        words[count * buffers.command_stride + buffers.input_word] =
                            E(0x0201, InputAddressReg,
                              uint32_t(buffers.a.dma_addr + a_slot * buffers.a_stride));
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
                    queued[count++] = {batch, m, n, k, a_slot};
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
    // Weights in the native layout of the streaming tile program (one buffer).
    bool stream = false;
    // Column scales checked by run_quant; they never change after the upload.
    mutable const float* checked_scales = nullptr;

    explicit PackedBImpl(rk_npu_iommu_domain* d) : domain(d) {}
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

namespace {

/* Streaming INT8 matmul.
 *
 * A decode step is bounded by how fast the core streams weights, and the
 * vendor runtime gets more out of that stream than the tiled path above: a
 * task keeps whole column chunks (up to 8176) in flight, the weights sit in
 * the vendor's native layout (N/16, K/32, 16, 32), the inputs of a row part
 * are loaded once and every column chunk after the first reads them back,
 * and from the third task on a submit only patches addresses.
 * The register program is the one the vendor runtime sends for these shapes,
 * read off the kernel driver interface of vendor matmul calls; its limits
 * come from the same observation:
 *   - K above 4096 is split into segments with one partial output each;
 *   - the inputs of a task have to fit the CBUF banks given to them, so the
 *     row count of a task is capped by the K length (StreamInputBlocks
 *     below);
 *   - the first two tasks of a submit carry the full tile setup. */
constexpr size_t StreamTileN = 8176;
constexpr size_t StreamSegmentK = 4096;
/* Input blocks (64 K each) that fit five 32 KiB banks. */
constexpr size_t StreamInputBlocks = 2560;
constexpr size_t StreamChainTasks = 64;
constexpr size_t StreamScratchCount = 24;
constexpr size_t StreamFullWords = 112;
constexpr size_t StreamPatchWords = 13;   // 0x8028 and 0x802c included
constexpr uint32_t StreamReuseFlag = 0x00001008;   // 0x1038 of every task but the first: bit 12 reads back loaded inputs
static_assert(StreamChainTasks * sizeof(rknpu_task) <= BufferBytes);

struct StreamSegment {
    size_t k, tile_k;
};

struct StreamPlan {
    struct Task {
        size_t rows, tile_k, tile_n;
        size_t part, chunk, seg;
        size_t weight;          // byte offset in the weight buffer
        size_t output;          // byte offset in the int32 output buffer
        size_t output_bytes;
        size_t word, words;     // register body in the command buffer
        size_t weight_word;
    };
    size_t n_pad = 0, k_pad = 0, chunks = 0;
    std::vector<StreamSegment> segments;
    // Every row part holds a multiple of four rows, so an accumulator line
    // holds whole rows; the padding rows carry zero input and are not stored.
    std::vector<size_t> part_rows, part_real, part_offset;   // A slot of every row part
    std::vector<Task> tasks;                      // row part, column chunk, K segment
    std::vector<size_t> chain_start;
    size_t command_words = 0, output_bytes = 0, input_bytes = 0;
};

/* CBUF banks of inputs of the tasks of one row part and K segment: 0x1018
 * takes the count in both of its bank fields and 0x1040 the bank the weights
 * start at.  Every column chunk of the row part keeps the banks of its first
 * chunk, because it reads the loaded inputs back: the vendor runtime counts
 * the whole N, not the chunk.  A weight tile of up to seven banks is loaded
 * whole and leaves the inputs 8 - ceil(n * tile_k / 32768) banks.  A larger
 * tile streams through the banks after the inputs, and three of them stream
 * faster than the two the vendor runtime's six leave: for one row, the four
 * projections of Qwen2.5-0.5B together take 9 percent less time and its
 * 151936-column head 7, with identical outputs. */
uint32_t stream_input_banks(size_t rows, size_t n, size_t tile_k) {
    const size_t banks = (n * tile_k + 32767) / 32768;
    if (banks >= 8 || rows * tile_k > (8 - banks) * 32768) return 5;
    return uint32_t(8 - banks);
}

StreamPlan make_stream_plan(size_t M, size_t N, size_t K) {
    StreamPlan plan;
    plan.n_pad = k_align_up(N, 16);
    for (size_t k = 0; k < K; k += StreamSegmentK) {
        const size_t tile_k = k_align_up(std::min(StreamSegmentK, K - k), 64);
        plan.segments.push_back({k, tile_k});
    }
    plan.k_pad = plan.segments.back().k + plan.segments.back().tile_k;
    size_t limit = std::numeric_limits<size_t>::max();
    for (const StreamSegment& segment : plan.segments) {
        // What the inputs of a task may fill: five banks.
        limit = std::min(limit, StreamInputBlocks / (segment.tile_k / 64));
    }
    limit = limit / 4 * 4;
    const size_t parts = (std::max(M, size_t(4)) - 1) / limit + 1;
    for (size_t part = 0; part < parts; ++part) {
        const size_t rows = (part + 1) * M / parts - part * M / parts;
        const size_t padded = rows == 1 ? 1 : k_align_up(std::max(rows, size_t(4)), 4);
        plan.part_offset.push_back(plan.input_bytes);
        plan.part_real.push_back(rows);
        plan.part_rows.push_back(padded);
        plan.input_bytes += padded * plan.k_pad;
    }
    plan.chunks = (plan.n_pad - 1) / StreamTileN + 1;
    const size_t chunks_per_chain = std::max<size_t>(1, StreamChainTasks / plan.segments.size());
    for (size_t part = 0; part < parts; ++part) {
        for (size_t chunk = 0; chunk < plan.chunks; ++chunk) {
            if (chunk % chunks_per_chain == 0) plan.chain_start.push_back(plan.tasks.size());
            const size_t tile_n = std::min(StreamTileN, plan.n_pad - chunk * StreamTileN);
            for (const StreamSegment& segment : plan.segments) {
                plan.tasks.push_back({plan.part_rows[part], segment.tile_k, tile_n, part, chunk,
                                      size_t(&segment - plan.segments.data()),
                                      segment.k * plan.n_pad + chunk * StreamTileN * segment.tile_k,
                                      plan.output_bytes, tile_n * plan.part_rows[part] * sizeof(int32_t),
                                      0, 0, 0});
                plan.output_bytes += tile_n * plan.part_rows[part] * sizeof(int32_t);
            }
        }
    }
    return plan;
}

/* Loader timing register (0x1010) of a task, in grains of four.  The vendor
 * runtime's values for 64 K blocks and row counts 1, 2, 4 and 8 are all
 * 14 + ceil(128 / (rows * k_blocks) + a) with a = 1 for one row, 0 for two to
 * seven rows and -1 from eight rows on, never below 14. */
uint32_t stream_grains(size_t rows, size_t tile_k) {
    const size_t blocks = rows * (tile_k / 64);
    const long long bias = rows == 1 ? 1 : rows >= 8 ? -1 : 0;
    const long long width = static_cast<long long>(blocks);
    const long long scaled = 128 + bias * width;
    const long long extra = scaled <= 0 ? 0 : (scaled + width - 1) / width;
    return uint32_t(4 * (14 + extra));
}

struct StreamScratch {
    TileBuffers buffers{nullptr};
    StreamPlan plan;
    const rk_npu_iommu_domain* owner = nullptr;
    size_t M = 0, N = 0, K = 0;
    bool ready = false;
    uint64_t used = 0;
};

/* One workspace per (rows, N, K) and thread, shared by every handle: the
 * command stream only depends on the shape, so a call patches the weight
 * addresses of its own matrix into a stream that is already built.  Like the
 * tiled chains, the entries live as long as the thread. */
StreamScratch& stream_scratch(rk_npu_iommu_domain* domain, size_t M, size_t N, size_t K) {
    static thread_local StreamScratch* const cache = new StreamScratch[StreamScratchCount];
    uint64_t clock = 0;
    for (size_t i = 0; i < StreamScratchCount; ++i) clock = std::max(clock, cache[i].used);
    StreamScratch* chosen = nullptr;
    for (size_t i = 0; i < StreamScratchCount; ++i) {
        StreamScratch& entry = cache[i];
        if (!entry.owner) {
            chosen = &entry;
            break;
        }
        if (entry.owner == domain && entry.M == M && entry.N == N && entry.K == K) {
            entry.used = ++clock;
            return entry;
        }
        if (!chosen || entry.used < chosen->used) chosen = &entry;
    }
    StreamScratch& entry = *chosen;
    entry.buffers.reset();
    entry.plan = make_stream_plan(M, N, K);
    entry.buffers.ctx = domain->ctx;
    entry.owner = domain;
    entry.M = M;
    entry.N = N;
    entry.K = K;
    entry.ready = false;
    entry.used = ++clock;
    return entry;
}

/* Writes the register bodies, their PC tails and the buffer sizes of a shape. */
int stream_prepare(rk_npu_iommu_domain* domain, StreamScratch& scratch) {
    StreamPlan& plan = scratch.plan;
    TileBuffers& buffers = scratch.buffers;
    // Pass 1: body lengths and offsets.  The first two tasks of a submit and
    // every task whose tile differs from the one before it carry a full body.
    size_t next = 0;
    for (size_t c = 0; c < plan.chain_start.size(); ++c) {
        const size_t first = plan.chain_start[c];
        const size_t last = c + 1 < plan.chain_start.size() ? plan.chain_start[c + 1] : plan.tasks.size();
        for (size_t i = first; i < last; ++i) {
            StreamPlan::Task& task = plan.tasks[i];
            const StreamPlan::Task& previous = plan.tasks[i - 1];
            const bool same = i - first >= 2 && task.part == previous.part &&
                              task.seg == previous.seg && task.rows == previous.rows &&
                              task.tile_k == previous.tile_k && task.tile_n == previous.tile_n;
            task.words = same ? StreamPatchWords + (i - first == 2 ? 1 : 0) : StreamFullWords;
            task.word = next;
            next = k_align_up(task.word + task.words + 4, 8);   // four tail words
        }
    }
    plan.command_words = next;

    int result = rk_npu_mem_alloc(domain, plan.input_bytes, WideDataFlags, &buffers.a);
    if (result != RK_NPU_OK) return result;
    result = rk_npu_mem_alloc(domain, plan.output_bytes, WideDataFlags, &buffers.c);
    if (result != RK_NPU_OK) return result;
    result = rk_npu_mem_alloc(domain, BufferBytes, RK_NPU_MEM_KERNEL_MAPPING, &buffers.task);
    if (result != RK_NPU_OK) return result;
    result = rk_npu_mem_alloc(domain, plan.command_words * sizeof(uint64_t), WideDataFlags,
                              &buffers.commands);
    if (result != RK_NPU_OK) return result;

    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
    std::fill_n(words, plan.command_words, uint64_t(0));
    // Pass 2: bodies and tails.
    for (size_t c = 0; c < plan.chain_start.size(); ++c) {
        const size_t first = plan.chain_start[c];
        const size_t last = c + 1 < plan.chain_start.size() ? plan.chain_start[c + 1] : plan.tasks.size();
        for (size_t i = first; i < last; ++i) {
            StreamPlan::Task& task = plan.tasks[i];
            uint64_t* body = words + task.word;
            const uint32_t rows = uint32_t(task.rows), tile_k = uint32_t(task.tile_k);
            const uint32_t tile_n = uint32_t(task.tile_n), blocks = tile_k / 64;
            const uint64_t input = buffers.a.dma_addr + plan.part_offset[task.part] +
                                   plan.segments[task.seg].k * task.rows;
            const uint64_t output = buffers.c.dma_addr + task.output;
            // Each K segment of a row part starts a pass and loads the
            // inputs; its column chunks continue it and read them back.
            const uint32_t flag = task.chunk == 0 ? 0x00000008u : StreamReuseFlag;
            if (task.words == StreamFullWords) {
                const uint32_t grains = stream_grains(task.rows, task.tile_k);
                const uint32_t input_banks = stream_input_banks(task.rows, plan.n_pad, task.tile_k);
                const uint64_t full[] = {
                    E(0x0201, 0x1004, 0x0000000e),
                    E(0x0801, 0x3004, 0x0000000e),
                    E(0x0201, 0x1038, flag),
                    E(0x1001, 0x4004, 0x0000000e),
                    E(0x0201, 0x100c, 0x10000000),
                    E(0x0201, 0x1010, grains),
                    E(0x0201, 0x1014, 0x00000009),
                    E(0x0201, 0x1018, 0x00180000 | (input_banks << 8) | input_banks),
                    E(0x0201, 0x101c, tile_n * tile_k),
                    E(0x0201, 0x1020, 0x20000000 | tile_k),
                    E(0x0201, 0x1024, 0x01010000 | tile_n),
                    E(0x0201, 0x1028, tile_k),
                    E(0x0201, 0x102c, rows << 16 | 1),
                    E(0x0201, 0x1030, rows),
                    E(0x0201, 0x1034, rows),
                    E(0x0201, 0x1038, flag),
                    E(0x0201, 0x103c, (rows * blocks) << 16),
                    E(0x0201, 0x1040, input_banks << 25),
                    E(0x0201, 0x1044, rows << 16 | rows * blocks),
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
                    E(0x0201, 0x1078, rows << 16 | 1),
                    E(0x0201, 0x107c, tile_k),
                    E(0x0201, 0x1080, 0x00000000),
                    E(0x0201, 0x1084, 0x00000000),
                    E(0x0201, InputAddressReg, uint32_t(input)),
                    E(0x0201, 0x108c, 0x000f400f),
                    E(0x0201, 0x1090, 4 * rows),
                    E(0x0201, 0x1094, rows),
                    E(0x0201, 0x1098, rows),
                    E(0x0201, 0x1100, 0x00000000),
                    E(0x0201, 0x1104, 0x00000000),
                    E(0x0201, WeightAddressReg, 0),
                    E(0x0201, 0x1140, 0x00000000),
                    E(0x0201, 0x1144, 0x00000000),
                    E(0x0201, 0x118c, (rows - 1) << 16 | (rows - 1)),
                    E(0x0801, 0x3018, 0x00000001),
                    E(0x0801, 0x301c, rows - 1),
                    E(0x0801, 0x3020, tile_n - 1),
                    E(0x0801, 0x3024, 0x00000000),
                    E(0x1001, 0x400c, 0x000001e4),
                    E(0x1001, 0x4010, 0x80000000),
                    E(0x1001, 0x4014, 0x00000000),
                    E(0x1001, OutputAddressReg, uint32_t(output)),
                    E(0x1001, 0x401c, rows),
                    E(0x1001, 0x4020, rows - 1),
                    E(0x1001, 0x4024, 0x00000000),
                    E(0x1001, 0x4028, 0x00000000),
                    E(0x1001, 0x402c, tile_n - 1),
                    E(0x1001, 0x4030, (tile_n - 1) << 16 | 3),
                    E(0x1001, 0x4034, rows - 1),
                    E(0x1001, 0x4038, 0x00020040),
                    E(0x1001, 0x403c, 0x00000000),
                    E(0x1001, 0x4040, 0x00000000),
                    E(0x1001, 0x4044, 0x00000000),
                    E(0x1001, 0x4048, 0x80000000),
                    E(0x1001, 0x404c, 0x7fffffff),
                    E(0x1001, 0x4050, 0x0000036e),
                    E(0x1001, 0x4054, 0x80000000),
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
                    E(0x1001, 0x40b0, 0x00000001),
                    E(0x1001, 0x40b4, 0x00000000),
                    E(0x1001, 0x40b8, 4 * rows),
                    E(0x1001, 0x40bc, 0x00000000),
                    E(0x1001, 0x40c0, 0x04440102),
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
                    E(0x0401, 0x8028, 0x0000000c),
                    E(0x0401, 0x802c, 0xffffffff),
                };
                static_assert(std::size(full) == StreamFullWords);
                std::copy(std::begin(full), std::end(full), body);
                task.weight_word = task.word + size_t(std::find_if(std::begin(full), std::end(full),
                    [](uint64_t word) { return uint16_t(word) == WeightAddressReg; }) - full);
            } else {
                // The units keep the tile setup of the task before; only the
                // enables, the input geometry, the addresses and the output
                // cube are sent again.
                size_t at = 0;
                body[at++] = E(0x0201, 0x1004, 0x0000000e);
                body[at++] = E(0x0801, 0x3004, 0x0000000e);
                body[at++] = E(0x0201, 0x1038, StreamReuseFlag);
                body[at++] = E(0x1001, 0x4004, 0x0000000e);
                // The first patched task of a submit sends the 0x1038 flag twice.
                if (task.words != StreamPatchWords) body[at++] = E(0x0201, 0x1038, StreamReuseFlag);
                body[at++] = E(0x0201, 0x1078, rows << 16 | 1);
                body[at++] = E(0x0201, 0x107c, tile_k);
                body[at++] = E(0x0201, InputAddressReg, uint32_t(input));
                task.weight_word = task.word + at;
                body[at++] = E(0x0201, WeightAddressReg, 0);
                body[at++] = E(0x1001, OutputAddressReg, uint32_t(output));
                body[at++] = E(0x1001, 0x4030, (tile_n - 1) << 16 | 3);
                body[at++] = E(0x1001, 0x4034, rows - 1);
                body[at++] = E(0x0401, 0x8028, 0x0000000c);
                body[at++] = E(0x0401, 0x802c, 0xffffffff);
                if (at != task.words) return RK_NPU_ERR_PARAM;
            }
            uint64_t* tail = body + task.words;
            const bool has_next = i + 1 < last;
            const StreamPlan::Task& following = plan.tasks[i + 1];
            tail[0] = has_next ? E(T_PC_REG, R_PC_BASE_ADDRESS,
                                   uint32_t(buffers.commands.dma_addr + following.word * sizeof(uint64_t))) :
                                 E(T_NOP, 0, 0);
            tail[1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS,
                        has_next ? uint32_t((following.words + 1) / 2 + 1) : 0);
            tail[2] = E(T_VERSION, 0, 0);
            tail[3] = E(T_PC, R_OPERATION_ENABLE, 0x0000000d);
        }
    }
    scratch.ready = true;
    return RK_NPU_OK;
}

/* Feed-forward gate_up output read in place: the accumulators of columns
 * [0, N / 2) are the gates and of [N / 2, N) the up inputs, and every row of
 * `c` gets silu(gate) * up, N / 2 floats.  A four-row block of a column group
 * is one 64-byte line on each side, so the accumulators are read the way the
 * core wrote them and no gate or up value is stored on the way.  The values
 * equal those of the float output followed by the library's FP32 SwiGLU
 * (std::exp stands in for that kernel where there is no NEON). */
int stream_swiglu(const StreamPlan& plan, const TileBuffers& buffers,
                  const QuantEpilogue<float>& epilogue, float* c, size_t N) {
    const size_t width = N / 2;
    // One K segment only: several have one partial accumulator each.
    if (plan.segments.size() != 1 || width % 16 != 0) return RK_NPU_ERR_PARAM;
    const auto* outputs = static_cast<const int32_t*>(buffers.c.vaddr);
    const float* col = epilogue.col_scale;
    const float* row_scale = epilogue.row_scale;
    // First accumulator of column `n` of a row part.  The column chunks of a
    // part are tasks in part order, each in (tile_n/4, rows, 4) order.
    auto column = [&](size_t part, size_t n) {
        const size_t chunk = n / StreamTileN;
        return outputs + plan.tasks[part * plan.chunks + chunk].output / sizeof(int32_t) +
               (n - chunk * StreamTileN) / 4 * plan.part_rows[part] * 4;
    };
#if !defined(__aarch64__)
    const auto activate = [](float gate, float up) {
        return (gate / (1.0f + std::exp(-gate))) * up;
    };
#endif
    size_t part = 0, first_row = 0;
    for (const size_t rows : plan.part_rows) {
        const size_t live = plan.part_real[part];
#if !defined(__aarch64__)
        for (size_t row = 0; row < live; ++row) {
            const float scale = row_scale[first_row + row];
            float* dst = c + (first_row + row) * width;
            for (size_t n = 0; n < width; ++n) {
                const float gate = (float(column(part, n)[row * 4 + n % 4]) * scale) * col[n];
                const float up =
                    (float(column(part, width + n)[row * 4 + n % 4]) * scale) * col[width + n];
                dst[n] = activate(gate, up);
            }
        }
#else
        // A four-row block of a column group is one 64-byte line on each
        // side.  silu(gate) * up is sixteen elements at a time, the width of
        // the FP32 SwiGLU kernel, and its four results go to the four rows.
        const auto block = [&](size_t part, size_t first, size_t n, float* const (&line)[4],
                               const float32x4_t (&scale)[4], size_t count) {
            const int32x4x4_t g = vld1q_s32_x4(column(part, n) + first * 4);
            const int32x4x4_t u = vld1q_s32_x4(column(part, width + n) + first * 4);
            const float32x4_t gate_col = vld1q_f32(col + n), up_col = vld1q_f32(col + width + n);
            alignas(16) float gates[16], ups[16], y[16];
            for (size_t r = 0; r < 4; ++r) {
                vst1q_f32(gates + r * 4,
                          vmulq_f32(vmulq_f32(vcvtq_f32_s32(g.val[r]), scale[r]), gate_col));
                vst1q_f32(ups + r * 4,
                          vmulq_f32(vmulq_f32(vcvtq_f32_s32(u.val[r]), scale[r]), up_col));
            }
            rknpu2_matmul_open::detail::swiglu_fp32::apply16<false>(gates, ups, y);
            for (size_t r = 0; r < count; ++r) vst1q_f32(line[r] + n, vld1q_f32(y + r * 4));
        };
        if (rows == 1) {
            // A single row: sixteen columns of each side are four lines.
            const float32x4_t scale = vdupq_n_f32(row_scale[first_row]);
            float* line = c + first_row * width;
            for (size_t n = 0; n < width; n += 16) {
                const int32x4x4_t g = vld1q_s32_x4(column(part, n));
                const int32x4x4_t u = vld1q_s32_x4(column(part, width + n));
                alignas(16) float gates[16], ups[16], y[16];
                for (size_t i = 0; i < 4; ++i) {
                    vst1q_f32(gates + i * 4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(g.val[i]), scale),
                                                       vld1q_f32(col + n + i * 4)));
                    vst1q_f32(ups + i * 4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(u.val[i]), scale),
                                                     vld1q_f32(col + width + n + i * 4)));
                }
                rknpu2_matmul_open::detail::swiglu_fp32::apply16<false>(gates, ups, y);
                vst1q_f32_x4(line + n, {vld1q_f32(y), vld1q_f32(y + 4), vld1q_f32(y + 8),
                                        vld1q_f32(y + 12)});
            }
        } else if (rows >= 16 && width >= 1024) {
            // Prefill: a column group's rows are one run of the accumulators
            // on each side, so a thread reads a range of column groups from
            // start to end and the runs stream sixteen lines ahead.
            const size_t units = ((width / 4) + 63) / 64;   // 256 columns per unit
            const float* scales = row_scale + first_row;
            float* out = c + first_row * width;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (std::ptrdiff_t unit = 0; unit < std::ptrdiff_t(units); ++unit) {
                const size_t begin = size_t(unit) * 256;
                const size_t end = std::min(width, begin + 256);
                for (size_t n = begin; n < end; n += 4) {
                    const int32_t* gates = column(part, n);
                    const int32_t* ups = column(part, width + n);
                    const float32x4_t gate_col = vld1q_f32(col + n), up_col = vld1q_f32(col + width + n);
                    for (size_t first = 0; first < live; first += 4) {
                        __builtin_prefetch(gates + first * 4 + 256);
                        __builtin_prefetch(ups + first * 4 + 256);
                        const int32x4x4_t g = vld1q_s32_x4(gates + first * 4);
                        const int32x4x4_t u = vld1q_s32_x4(ups + first * 4);
                        alignas(16) float gate[16], up[16], y[16];
                        // Padded rows of a part have no row scale and are not
                        // stored.
                        const size_t count = std::min<size_t>(4, live - first);
                        for (size_t r = 0; r < 4; ++r) {
                            const float32x4_t scale = vdupq_n_f32(scales[first + std::min(r, count - 1)]);
                            vst1q_f32(gate + r * 4,
                                      vmulq_f32(vmulq_f32(vcvtq_f32_s32(g.val[r]), scale), gate_col));
                            vst1q_f32(up + r * 4,
                                      vmulq_f32(vmulq_f32(vcvtq_f32_s32(u.val[r]), scale), up_col));
                        }
                        rknpu2_matmul_open::detail::swiglu_fp32::apply16<false>(gate, up, y);
                        for (size_t r = 0; r < count; ++r)
                            vst1q_f32(out + (first + r) * width + n, vld1q_f32(y + r * 4));
                    }
                }
            }
        } else {
            // The blocks of four rows are independent.
            const size_t blocks = (live + 3) / 4;
            const float* scales = row_scale + first_row;
            float* out = c + first_row * width;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (blocks >= 8 && width >= 1024)
#endif
            for (std::ptrdiff_t b = 0; b < std::ptrdiff_t(blocks); ++b) {
                const size_t first = size_t(b) * 4;
                const size_t count = std::min<size_t>(4, live - first);
                float* line[4];
                float32x4_t scale[4];
                for (size_t r = 0; r < count; ++r) {
                    scale[r] = vdupq_n_f32(scales[first + r]);
                    line[r] = out + (first + r) * width;
                }
                for (size_t r = count; r < 4; ++r) {
                    // Padded rows of a part have no row scale; they are not stored.
                    scale[r] = scale[count - 1];
                    line[r] = line[count - 1];
                }
                // A cold strided line costs a memory latency here, and lines
                // requested further ahead than these are gone again by the
                // time they are read: four column groups at a time.
                for (size_t n = 0; n < width; n += 4) {
                    if ((n / 4 & 3) == 0) {
                        for (size_t e = 4; e < 8 && n + e * 4 < width; ++e) {
                            __builtin_prefetch(column(part, n + e * 4) + first * 4);
                            __builtin_prefetch(column(part, width + n + e * 4) + first * 4);
                        }
                    }
                    block(part, first, n, line, scale, count);
                }
            }
        }
#endif
        first_row += live;
        ++part;
    }
    return RK_NPU_OK;
}

int sync_offset(rk_npu_ctx* ctx, const rk_npu_mem& memory, size_t offset, size_t bytes,
                rk_npu_sync_dir direction) {
    rk_npu_mem view{};
    const int result = rk_npu_mem_view(&memory, offset, bytes, &view);
    return result == RK_NPU_OK ? rk_npu_mem_sync(ctx, &view, direction) : result;
}

/* Stages `real` quantized rows in the input layout of the tile program,
 * (K/16, rows, 16); rows up to `rows` stay zero. */
void stream_stage_a(uint8_t* slot, size_t rows, size_t real, size_t k_pad,
                    const int8_t* codes, size_t K) {
    for (size_t block = 0; block < k_pad / 16; ++block)
        std::fill(slot + block * rows * 16 + real * 16, slot + (block + 1) * rows * 16, 0);
    if (rows == 1) {
        std::memcpy(slot, codes, K);
        std::fill(slot + K, slot + k_pad, 0);
        return;
    }
#if !defined(__aarch64__)
    for (size_t row = 0; row < real; ++row) {
        uint8_t* target = slot + row * 16;
        for (size_t block = 0; block < k_pad / 16; ++block, target += rows * 16) {
            const size_t k = block * 16;
            const size_t count = k < K ? std::min<size_t>(16, K - k) : 0;
            std::memcpy(target, codes + row * K + k, count);
            std::fill(target + count, target + 16, 0);
        }
    }
}
#else
    for (size_t row = 0; row < real; ++row) {
        const int8_t* source = codes + row * K;
        uint8_t* target = slot + row * 16;
        size_t block = 0;
        for (; block + 16 <= k_pad / 16; block += 16) {
            __builtin_prefetch(target + 512, 1, 3);
            for (size_t i = 0; i < 16; ++i, target += rows * 16)
                std::memcpy(target, source + (block + i) * 16, 16);
        }
        for (; block < k_pad / 16; ++block, target += rows * 16) {
            const size_t k = block * 16;
            if (k + 16 <= K) {
                std::memcpy(target, source + k, 16);
                continue;
            }
            const size_t count = k < K ? K - k : 0;
            std::memcpy(target, source + k, count);
            std::fill(target + count, target + 16, 0);
        }
    }
}
#endif

int stream_submit(StreamScratch& scratch, size_t first, size_t last) {
    const StreamPlan& plan = scratch.plan;
    TileBuffers& buffers = scratch.buffers;
    auto* descriptors = static_cast<rknpu_task*>(buffers.task.vaddr);
    for (size_t i = first; i < last; ++i) {
        auto& descriptor = descriptors[i - first];
        descriptor = {};
        descriptor.regcmd_addr = buffers.commands.dma_addr + plan.tasks[i].word * sizeof(uint64_t);
        descriptor.regcfg_amount = uint32_t(plan.tasks[i].words);
        descriptor.int_mask = 0x300;  // DPU completion
        descriptor.int_clear = 0x1ffff;
        descriptor.enable_mask = 0x0000000d;
    }
    const StreamPlan::Task& lead = plan.tasks[first];
    int rc = sync_offset(buffers.ctx, buffers.a, plan.part_offset[lead.part],
                         lead.rows * plan.k_pad, RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;
    // The weight address of every task is written before each call.
    rc = sync_prefix(buffers.ctx, buffers.commands, plan.command_words * sizeof(uint64_t),
                     RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;
    rc = rknpu2_matmul_open::detail::do_submit(buffers.ctx->fd, buffers.task.obj_addr,
                                               int(last - first), 0, 6000, true);
    if (rc != RK_NPU_OK) return rc;
    const StreamPlan::Task& tail = plan.tasks[last - 1];
    return sync_offset(buffers.ctx, buffers.c, lead.output,
                       tail.output + tail.output_bytes - lead.output, RK_NPU_SYNC_FROM_DEVICE);
}

/* A matrix in the native layout of the tile program: one buffer of
 * n_pad * k_pad bytes holding every K segment as (N/16, K/32, 16, 32). */
rk_npu_rk3562_quant_b* stream_b_create(rk_npu_iommu_domain* domain, int N, int K,
                                       int weight_bits) {
    const StreamPlan plan = make_stream_plan(1, size_t(N), size_t(K));
    const size_t bytes = plan.n_pad * plan.k_pad;
    if (bytes > UINT32_MAX) return nullptr;
    auto* p = new (std::nothrow) PackedBImpl(domain);
    if (!p) return nullptr;
    p->N = N;
    p->K = K;
    p->precision = TilePrecision::INT8;
    p->weight_bits = weight_bits;
    p->stream = true;
    p->tile_k = plan.k_pad;
    p->tile_n = std::min(plan.n_pad, StreamTileN);
    p->n_tiles = plan.chunks;
    p->k_tiles = plan.segments.size();
    p->segments.resize(1, rk_npu_mem{});
    if (rk_npu_mem_alloc(domain, bytes, WideDataFlags, &p->segments[0]) != RK_NPU_OK) {
        delete p;
        return nullptr;
    }
    auto* handle = new (std::nothrow) rk_npu_rk3562_quant_b{};
    if (!handle) {
        delete p;
        return nullptr;
    }
    handle->impl = p;
    return handle;
}

/* Packs [K][N] codes into the native layout; padded columns and K rows stay
 * zero, so they add nothing to the accumulators. */
int stream_b_upload(PackedBImpl* p, const int8_t* b) {
    auto* out = static_cast<int8_t*>(p->segments[0].vaddr);
    std::fill_n(out, p->segments[0].size, int8_t(0));
    const size_t N = size_t(p->N), K = size_t(p->K), n_pad = k_align_up(N, 16);
    for (size_t k = 0; k < K; k += StreamSegmentK) {
        const size_t tile_k = k_align_up(std::min(StreamSegmentK, K - k), 64);
        const size_t blocks = tile_k / 32;
        int8_t* segment = out + k * n_pad;
        for (size_t n = 0; n < N; n += 16) {
            const size_t columns = std::min<size_t>(16, N - n);
            for (size_t block = 0; block * 32 < K - k; ++block) {
                const size_t rows = std::min<size_t>(32, K - k - block * 32);
                int8_t* tile = segment + (n / 16 * blocks + block) * 512;
                for (size_t i = 0; i < rows; ++i) {
                    const int8_t* source = b + (k + block * 32 + i) * N + n;
                    for (size_t column = 0; column < columns; ++column)
                        tile[column * 32 + i] = source[column];
                }
            }
        }
    }
    const int rc = rk_npu_mem_sync(p->domain->ctx, &p->segments[0], RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;
    p->uploaded = true;
    return RK_NPU_OK;
}

}  // namespace

template <typename Output, typename Epilogue>
int run_stream_gemm(rk_npu_iommu_domain* domain, const PackedBImpl* p, int M, int N, int K,
                    const int8_t* codes, Output* c, Epilogue epilogue, bool swiglu) {
    StreamScratch& scratch = stream_scratch(domain, size_t(M), size_t(N), size_t(K));
    if (!scratch.ready) {
        const int prepared = stream_prepare(domain, scratch);
        if (prepared != RK_NPU_OK) {
            scratch.owner = nullptr;
            return prepared;
        }
    }
    StreamPlan& plan = scratch.plan;
    TileBuffers& buffers = scratch.buffers;
    const uint64_t weights = p->segments[0].dma_addr;
    auto* words = static_cast<uint64_t*>(buffers.commands.vaddr);
    for (const StreamPlan::Task& task : plan.tasks)
        words[task.weight_word] = E(0x0201, WeightAddressReg, uint32_t(weights + task.weight));
    auto* input = static_cast<uint8_t*>(buffers.a.vaddr);
    size_t row = 0;
    for (size_t part = 0; part < plan.part_rows.size(); ++part) {
        stream_stage_a(input + plan.part_offset[part], plan.part_rows[part], plan.part_real[part],
                       plan.k_pad, codes + row * size_t(K), size_t(K));
        row += plan.part_real[part];
    }
    for (size_t chain = 0; chain < plan.chain_start.size(); ++chain) {
        const size_t first = plan.chain_start[chain];
        const size_t last = chain + 1 < plan.chain_start.size() ? plan.chain_start[chain + 1] :
                           plan.tasks.size();
        const int rc = stream_submit(scratch, first, last);
        if (rc != RK_NPU_OK) return rc;
    }
    if (swiglu) {
        if constexpr (std::is_same_v<Epilogue, QuantEpilogue<float>>)
            return stream_swiglu(plan, buffers, epilogue, c, size_t(N));
        return RK_NPU_ERR_PARAM;
    }

    // Every task wrote int32 accumulators in (tile_n/4, rows, 4) order, the K
    // segments of a tile back to back: element (n, row) of a tile sits at
    // n / 4 * rows * 4 + row * 4 + n % 4.
    const auto* outputs = static_cast<const int32_t*>(buffers.c.vaddr);
    const size_t segments = plan.segments.size();
    const auto accumulate = [&](const int32_t* const* base, size_t rows, size_t n, size_t row) {
        const size_t index = n / 4 * rows * 4 + row * 4 + n % 4;
        uint32_t sum = uint32_t(base[0][index]);
        for (size_t s = 1; s < segments; ++s) sum += uint32_t(base[s][index]);
        return sum;
    };
    size_t task = 0, first_row = 0, part = 0;
    for (const size_t rows : plan.part_rows) {
        const size_t real = plan.part_real[part];
        ++part;
        for (size_t chunk = 0; chunk < plan.chunks; ++chunk, task += segments) {
            const StreamPlan::Task& lead = plan.tasks[task];
            const size_t n0 = chunk * StreamTileN;
            const size_t cols = std::min(lead.tile_n, size_t(N) - n0);
            const size_t live = std::min(rows, real);
            const int32_t* base[16];
            const bool direct = segments <= 16;
            for (size_t s = 0; direct && s < segments; ++s)
                base[s] = outputs + plan.tasks[task + s].output / sizeof(int32_t);
            bool done = false;
            if constexpr (std::is_same_v<Epilogue, QuantEpilogue<float>>) {
                if (direct && epilogue.ld == size_t(N)) {
                    done = true;
                    const float* col_scale = epilogue.col_scale + n0;
#if defined(__aarch64__)
                    // The accumulators come straight from memory the NPU just
                    // wrote and the core has no data prefetcher, so every line
                    // is requested ahead: sixteen at a time, 2 KiB early.
                    const auto pull = [&](const int32_t* address) {
                        for (size_t line = 0; line < 16; ++line)
                            __builtin_prefetch(address + line * 16);
                    };
                    if (rows == 1) {
                        float* dst = c + first_row * size_t(N) + n0;
                        const float32x4_t row_scale = vdupq_n_f32(epilogue.row_scale[first_row]);
                        size_t col = 0;
                        for (; col + 16 <= cols; col += 16) {
                            if ((col & 255) == 0)
                                for (size_t s = 0; s < segments; ++s) pull(base[s] + col + 512);
                            int32x4_t sum[4];
                            for (size_t g = 0; g < 4; ++g) sum[g] = vld1q_s32(base[0] + col + g * 4);
                            for (size_t s = 1; s < segments; ++s)
                                for (size_t g = 0; g < 4; ++g)
                                    sum[g] = vaddq_s32(sum[g], vld1q_s32(base[s] + col + g * 4));
                            for (size_t g = 0; g < 4; ++g) {
                                const float32x4_t value = vmulq_f32(vcvtq_f32_s32(sum[g]), row_scale);
                                vst1q_f32(dst + col + g * 4,
                                          vmulq_f32(value, vld1q_f32(col_scale + col + g * 4)));
                            }
                        }
                        for (; col + 4 <= cols; col += 4) {
                            int32x4_t sum = vld1q_s32(base[0] + col);
                            for (size_t s = 1; s < segments; ++s)
                                sum = vaddq_s32(sum, vld1q_s32(base[s] + col));
                            const float32x4_t value = vmulq_f32(vcvtq_f32_s32(sum), row_scale);
                            vst1q_f32(dst + col, vmulq_f32(value, vld1q_f32(col_scale + col)));
                        }
                        for (; col < cols; ++col)
                            dst[col] = QuantEpilogue<float>::scale(accumulate(base, rows, col, 0),
                                epilogue.row_scale[first_row], col_scale[col]);
                    } else if (rows * cols * sizeof(float) <= 192 * 1024) {
                        // The output stays in the L2 cache, so every row of a
                        // column group can be written at once.
                        const size_t groups = cols / 4, stride = rows * 4;
                        for (size_t col = 0; col < groups; ++col) {
                            if ((col & 15) == 0)
                                for (size_t g = col + 16; g < std::min(col + 32, groups); ++g)
                                    for (size_t s = 0; s < segments; ++s)
                                        __builtin_prefetch(base[s] + g * stride);
                            const float32x4_t columns = vld1q_f32(col_scale + col * 4);
                            size_t row = 0;
                            for (; row + 4 <= rows; row += 4) {
                                const size_t offset = col * stride + row * 4;
                                int32x4x4_t sum = vld1q_s32_x4(base[0] + offset);
                                for (size_t s = 1; s < segments; ++s) {
                                    const int32x4x4_t more = vld1q_s32_x4(base[s] + offset);
                                    sum.val[0] = vaddq_s32(sum.val[0], more.val[0]);
                                    sum.val[1] = vaddq_s32(sum.val[1], more.val[1]);
                                    sum.val[2] = vaddq_s32(sum.val[2], more.val[2]);
                                    sum.val[3] = vaddq_s32(sum.val[3], more.val[3]);
                                }
                                for (size_t i = 0; i < 4 && row + i < live; ++i) {
                                    const float32x4_t value = vmulq_f32(vcvtq_f32_s32(sum.val[i]),
                                        vdupq_n_f32(epilogue.row_scale[first_row + row + i]));
                                    vst1q_f32(c + (first_row + row + i) * size_t(N) + n0 + col * 4,
                                              vmulq_f32(value, columns));
                                }
                            }
                            for (; row < live; ++row) {
                                int32x4_t sum = vld1q_s32(base[0] + col * stride + row * 4);
                                for (size_t s = 1; s < segments; ++s)
                                    sum = vaddq_s32(sum, vld1q_s32(base[s] + col * stride + row * 4));
                                const float32x4_t value = vmulq_f32(vcvtq_f32_s32(sum),
                                    vdupq_n_f32(epilogue.row_scale[first_row + row]));
                                vst1q_f32(c + (first_row + row) * size_t(N) + n0 + col * 4,
                                          vmulq_f32(value, columns));
                            }
                        }
                    } else {
                        // Four rows at a time: an accumulator line holds exactly
                        // those rows of one column group, and every four groups
                        // complete an output line of each row.
                        const size_t groups = cols / 4, stride = rows * 4;
                        for (size_t first = 0; first + 4 <= rows && first < live; first += 4) {
                            float* line[4];
                            for (size_t i = 0; i < 4; ++i)
                                line[i] = c + (first_row + first + i) * size_t(N) + n0;
                            for (size_t col = 0; col < groups; ++col) {
                                if ((col & 15) == 0)
                                    for (size_t g = col + 16; g < std::min(col + 32, groups); ++g)
                                        for (size_t s = 0; s < segments; ++s)
                                            __builtin_prefetch(base[s] + g * stride + first * 4);
                                const size_t offset = col * stride + first * 4;
                                int32x4x4_t sum = vld1q_s32_x4(base[0] + offset);
                                for (size_t s = 1; s < segments; ++s) {
                                    const int32x4x4_t more = vld1q_s32_x4(base[s] + offset);
                                    sum.val[0] = vaddq_s32(sum.val[0], more.val[0]);
                                    sum.val[1] = vaddq_s32(sum.val[1], more.val[1]);
                                    sum.val[2] = vaddq_s32(sum.val[2], more.val[2]);
                                    sum.val[3] = vaddq_s32(sum.val[3], more.val[3]);
                                }
                                const float32x4_t columns = vld1q_f32(col_scale + col * 4);
                                for (size_t i = 0; i < 4 && first + i < live; ++i) {
                                    const float32x4_t value = vmulq_f32(vcvtq_f32_s32(sum.val[i]),
                                        vdupq_n_f32(epilogue.row_scale[first_row + first + i]));
                                    vst1q_f32(line[i] + col * 4, vmulq_f32(value, columns));
                                }
                            }
                        }
                    }
                    // Leftover columns, element by element.
                    for (size_t n = cols & ~size_t(3); n < cols; ++n)
                        for (size_t row = 0; row < live; ++row)
                            c[(first_row + row) * size_t(N) + n0 + n] =
                                QuantEpilogue<float>::scale(accumulate(base, rows, n, row),
                                    epilogue.row_scale[first_row + row], col_scale[n]);
#else
                    for (size_t row = 0; row < live; ++row) {
                        float* dst = c + (first_row + row) * size_t(N) + n0;
                        for (size_t n = 0; n < cols; ++n)
                            dst[n] = QuantEpilogue<float>::scale(accumulate(base, rows, n, row),
                                epilogue.row_scale[first_row + row], col_scale[n]);
                    }
#endif
                }
            }
            if (done) continue;
            for (size_t row = 0; row < live; ++row) {
                Output* dst = c + (first_row + row) * size_t(N) + n0;
                for (size_t n = 0; n < cols; ++n) {
                    uint32_t sum = 0;
                    if (direct) {
                        sum = accumulate(base, rows, n, row);
                    } else {
                        // More than 16 K segments have no prefetched bases.
                        const size_t index = n / 4 * rows * 4 + row * 4 + n % 4;
                        for (size_t s = 0; s < segments; ++s)
                            sum += uint32_t(outputs[plan.tasks[task + s].output / sizeof(int32_t) + index]);
                    }
                    dst[n] = epilogue(sum, (first_row + row) * size_t(N) + n0 + n, n0 + n);
                }
            }
        }
        first_row += real;
    }
    return RK_NPU_OK;
}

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

/* Pick the weight tile of a resident matrix.  A decode step reads every weight
 * once and each task costs about 3 us on top of its bytes (0.17 us per KiB,
 * measured on RK3562 at 1 GHz), so the model below rates a tiling by its
 * padded weight and task count.  Ties go to the tiling that leaves more rows
 * for a prefill tile, then to the longer K tile.  A given tile_n or tile_k is
 * kept and only the other one is chosen. */
void quant_auto_tiles(size_t N, size_t K, size_t& tile_n, size_t& tile_k) {
    const size_t min_rows = 32;                 // prefill rows a tile must leave room for
    size_t best_n = 0, best_k = 0, best_rows = 0;
    double best_cost = 0;
    for (size_t kt = 64; (min_rows + 16) * kt <= QuantTileBytes; kt += 64) {
        if (tile_k && kt != tile_k) continue;
        const size_t room = QuantTileBytes / kt > min_rows + 16 ? QuantTileBytes / kt - min_rows : 0;
        const size_t max_n = std::min<size_t>(512, room / 16 * 16);
        for (size_t tn = 16; tn <= max_n; tn += 16) {
            if (tile_n && tn != tile_n) continue;
            const double tasks = double((K + kt - 1) / kt) * double((N + tn - 1) / tn);
            const double cost = tasks * (3.0 + 0.17 * double(tn) * double(kt) / 1024);
            const size_t rows = std::min<size_t>(TileM, (QuantTileBytes / kt - tn) / 16 * 16);
            if (!best_k || cost < best_cost - 1e-9 ||
                (std::abs(cost - best_cost) <= 1e-9 &&
                 (rows > best_rows || (rows == best_rows && kt > best_k)))) {
                best_cost = cost;
                best_n = tn;
                best_k = kt;
                best_rows = rows;
            }
        }
    }
    tile_n = best_n;
    tile_k = best_k;
}

extern "C" rk_npu_rk3562_quant_b* rk_npu_rk3562_quant_b_create(
    rk_npu_iommu_domain* domain, int N, int K, int weight_bits, int k_tile, int tile_n) {
    if ((weight_bits != 4 && weight_bits != 8) || N <= 0 || K <= 0) return nullptr;
    size_t tn = tile_n ? size_t(tile_n) : 0;
    if (tile_n && (tn < 16 || tn > 256 || tn % 16 != 0)) return nullptr;
    if (k_tile < 0) return nullptr;
    size_t tk = k_tile ? size_t(k_tile) : 0;
    if (tk && tk % 64 != 0) return nullptr;
    // Without an explicit tile the weights take the native layout.
    if (!tk && !tn) return stream_b_create(domain, N, K, weight_bits);
    if (!tk || !tn) quant_auto_tiles(size_t(N), size_t(K), tn, tk);
    // The tile leaves room for a 16-row prefill tile next to the N tile.
    if (!tk || (16 + tn) * tk > QuantTileBytes) return nullptr;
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
    if (p->stream) return stream_b_upload(p, b);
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
    if (p->n_tiles != 1 || p->k_tiles != 1)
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
    return p->buffers.c.handle ? &p->buffers.c : nullptr;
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

/* Every column scale must be finite and positive.  The scan also pulls the
 * scales into the cache ahead of the epilogue, which reads them once more after
 * the NPU is done: a cold line there costs a DDR latency each. */
bool scales_valid(const float* scales, int N) {
    int bad = 0;
    for (int n = 0; n < N; ++n) {
        if (n + 256 < N) __builtin_prefetch(scales + n + 256);
        const float scale = scales[n];
        bad += !(scale > 0.0f && scale <= std::numeric_limits<float>::max());
    }
    return bad == 0;
}

#if defined(__aarch64__)
// Largest |value| of a float row, and whether every value is finite.  FMAX
// returns the larger operand, so the order of the reduction cannot change
// the result; NaN and +-Inf fail the `<= FLT_MAX` test.
bool row_max_abs_f32(const float* a, int K, float& max_abs) {
    float32x4_t high = vdupq_n_f32(0.0f);
    const float32x4_t finite = vdupq_n_f32(std::numeric_limits<float>::max());
    uint32x4_t bad = vdupq_n_u32(0);
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        for (int part = 0; part < 4; ++part) {
            const float32x4_t magnitude = vabsq_f32(vld1q_f32(a + k + part * 4));
            high = vmaxq_f32(high, magnitude);
            bad = vorrq_u32(bad, vmvnq_u32(vcleq_f32(magnitude, finite)));
        }
    }
    max_abs = vmaxvq_f32(high);
    if (vmaxvq_u32(bad)) return false;
    for (; k < K; ++k) {
        const float magnitude = std::abs(a[k]);
        max_abs = std::max(max_abs, magnitude);
        if (!(magnitude < INFINITY)) return false;
    }
    return true;
}
#endif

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
                    size_t tile_m, size_t tile_n, bool swiglu = false) {
    return run_gemm<int8_t, uint32_t>(domain, M, N, K, 1, codes,
        resident_b ? nullptr : b, c, QuantEpilogue<Output>{row_scale, scales_b, size_t(N)},
        TilePrecision::INT8, RK_NPU_FUSE_NONE, nullptr, scratch, false, nullptr,
        resident_b, k_tile_override, tile_m, tile_n, false, 0, 0, 0, 0, 0, 0, false, true,
        nullptr, false, swiglu);
}

template <typename Input, typename Output>
int run_quant(rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
              const Input* a, const int8_t* b, const float* scales_a,
              const float* scales_b, Output* c, bool nearest_even = false,
              TileBuffers* scratch = nullptr, const BSource* resident_b = nullptr,
              size_t k_tile_override = 0, size_t tile_m = 0, size_t tile_n = TileN,
              bool scales_checked = false, bool swiglu = false) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || (!b && !resident_b) || !scales_b || !c ||
        (weight_bits != 4 && weight_bits != 8) ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(*a) || uint64_t(K) * N > PTRDIFF_MAX ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(*c))
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (tile_m == 0) tile_m = quant_tile_m(M);
    if (weight_bits == 4 && !resident_b && !i4_codes(b, size_t(K) * N)) return RK_NPU_ERR_PARAM;
    // A resident handle checks its column scales once (see quant_handle).
    if (!scales_checked && !scales_valid(scales_b, N)) return RK_NPU_ERR_PARAM;

    // Reused between calls: a fresh allocation would fault in its pages each time.
    static thread_local std::vector<int8_t> codes;
    static thread_local std::vector<float> row_scale;
    if (codes.size() < size_t(M) * K) codes.resize(size_t(M) * K);
    if (row_scale.size() < size_t(M)) row_scale.resize(size_t(M));
    for (int m = 0; m < M; ++m) {
        float max_abs = 0;
        bool finite = false;
#if defined(__aarch64__)
        if constexpr (std::is_same_v<Input, float>)
            finite = row_max_abs_f32(a + size_t(m) * K, K, max_abs);
        else
#endif
        {
            int nonfinite = 0;
            for (int k = 0; k < K; ++k) {
                const float value = activation_value(a[size_t(m) * K + k]);
                const float magnitude = std::abs(value);
                max_abs = std::max(max_abs, magnitude);
                nonfinite += !(magnitude < INFINITY);   // false for NaN and +-Inf
            }
            finite = nonfinite == 0;
        }
        if (!finite) return RK_NPU_ERR_PARAM;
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
        // Row by row where a thread team would cost more than the packing.
        const int step = uint64_t(M) * K < (1u << 16) ? 1 : M;
        for (int m = 0; m < M; m += step) {
            if constexpr (std::is_same_v<Input, uint16_t>)
                rknpu2_matmul_open::cpu::i8_pack_a_f16_quant_normal_strided(step, K, K, a + size_t(m) * K, K,
                                                                     row_scale.data() + m, codes.data() + size_t(m) * K);
            else
                rknpu2_matmul_open::cpu::i8_pack_a_f32_quant_normal_strided(step, K, K, a + size_t(m) * K, K,
                                                                     row_scale.data() + m, codes.data() + size_t(m) * K);
        }
    }

    return run_quant_codes<Output>(domain, M, N, K, codes.data(), b, row_scale.data(),
                                   scales_b, c, scratch, resident_b, k_tile_override,
                                   tile_m, tile_n, swiglu);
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
        (!p->stream && (p->tiles_per_segment == 0 || p->tile_bytes == 0)))
        return nullptr;
    return p;
}

BSource quant_source(const PackedBImpl* p) {
    return BSource{p->segments.data(), p->segments.size(), p->tiles_per_segment,
                   p->tile_bytes, p->k_tiles, p->stream ? p : nullptr};
}

/* Reuse a caller's scratch chain until its tile geometry changes. */
TileBuffers* ensure_scratch(TileBuffers* scratch, size_t tile_m, size_t tile_n,
                            size_t tile_k) {
    if (scratch->commands.handle &&
        (scratch->tile_m != tile_m || scratch->tile_n != tile_n ||
         scratch->tile_k != tile_k))
        scratch->reset();
    return scratch;
}

/* One chain workspace per tile geometry and thread, shared by every handle.
 * Calls are serialized on their thread and a model needs a handful of
 * geometries (one per layer shape, for decode and for prefill), so a switch
 * between decode and prefill re-prepares a few chains instead of the scratch
 * of all of its handles.  The entries live as long as the thread: nothing
 * frees them once the NPU context is closed. */
struct ScratchEntry {
    TileBuffers buffers{nullptr};
    const rk_npu_iommu_domain* owner = nullptr;
    size_t tile_m = 0, tile_n = 0, tile_k = 0;
    TilePrecision precision = TilePrecision::INT8;
    uint64_t used = 0;
};

TileBuffers* shared_scratch(rk_npu_iommu_domain* domain, size_t tile_m, size_t tile_n,
                            size_t tile_k, TilePrecision precision) {
    static thread_local ScratchEntry* const cache = new ScratchEntry[12];
    uint64_t clock = 0;
    for (int i = 0; i < 12; ++i) clock = std::max(clock, cache[i].used);
    ScratchEntry* chosen = nullptr;
    for (int i = 0; i < 12; ++i) {
        ScratchEntry& entry = cache[i];
        if (!entry.owner) {
            chosen = &entry;
            break;
        }
        if (entry.owner == domain && entry.precision == precision &&
            entry.tile_m == tile_m && entry.tile_n == tile_n && entry.tile_k == tile_k) {
            entry.used = ++clock;
            return &entry.buffers;
        }
        if (!chosen || entry.used < chosen->used) chosen = &entry;
    }
    chosen->buffers.reset();
    chosen->buffers.ctx = domain->ctx;
    chosen->owner = domain;
    chosen->tile_m = tile_m;
    chosen->tile_n = tile_n;
    chosen->tile_k = tile_k;
    chosen->precision = precision;
    chosen->used = ++clock;
    return &chosen->buffers;
}

TileBuffers* packed_scratch(const PackedBImpl* p, size_t tile_m, TilePrecision precision) {
    tile_m = quant_resident_tile_m(tile_m, p->tile_k, p->tile_n);
    return shared_scratch(p->domain, tile_m, p->tile_n, p->tile_k, precision);
}

TileBuffers* quant_scratch(const PackedBImpl* p, size_t tile_m, size_t tile_n) {
    tile_m = quant_resident_tile_m(tile_m, p->tile_k, tile_n);
    return shared_scratch(p->domain, tile_m, tile_n, p->tile_k, TilePrecision::INT8);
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
        RK_NPU_FUSE_NONE, nullptr, packed_scratch(p, tile_m, TilePrecision::FP16), false, nullptr,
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
        packed_scratch(p, tile_m, TilePrecision::FP16), false, nullptr, &src, p->tile_k, tile_m,
        p->tile_n);
}

}  // namespace rknpu2_matmul_open::rk3562

namespace {

int quant_f32_packed(rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
                     const float* a, const float* scales_a, const rk_npu_rk3562_quant_b* packed_b,
                     const float* scales_b, float* c, bool swiglu) {
    const auto* p = quant_handle(packed_b, N, K, weight_bits);
    if (!p) return RK_NPU_ERR_PARAM;
    const size_t tile_m = quant_tile_m(M);
    const BSource src = quant_source(p);
    if (p->checked_scales != scales_b) {
        if (!scales_valid(scales_b, N)) return RK_NPU_ERR_PARAM;
        p->checked_scales = scales_b;
    }
    return run_quant(domain, M, N, K, weight_bits, a, nullptr, scales_a, scales_b, c,
                     false, quant_scratch(p, tile_m, p->tile_n), &src, p->tile_k,
                     tile_m, p->tile_n, true, swiglu);
}

}  // namespace

extern "C" int rk_npu_rk3562_quant_f32_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const float* a, const float* scales_a, const rk_npu_rk3562_quant_b* packed_b,
    const float* scales_b, float* c) try {
    return quant_f32_packed(domain, M, N, K, weight_bits, a, scales_a, packed_b, scales_b, c, false);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

/* SwiGLU of a gate_up projection: `c` gets M rows of N / 2 floats, each
 * silu(gate) * up, with the gates in columns [0, N / 2) of the weights and the
 * up inputs in [N / 2, N).  The values equal those of the float output of
 * rk_npu_rk3562_quant_f32_packed followed by the library's FP32 SwiGLU kernel;
 * the accumulators are read where the core wrote them, so the 2 * N floats of
 * a row never exist. */
extern "C" int rk_npu_rk3562_quant_f32_packed_swiglu(
    rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
    const float* a, const float* scales_a, const rk_npu_rk3562_quant_b* packed_b,
    const float* scales_b, float* c) try {
    return quant_f32_packed(domain, M, N, K, weight_bits, a, scales_a, packed_b, scales_b, c, true);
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
    if (p->checked_scales != scales_b) {
        if (!scales_valid(scales_b, N)) return RK_NPU_ERR_PARAM;
        p->checked_scales = scales_b;
    }
    return run_quant(domain, M, N, K, weight_bits, a, nullptr, scales_a, scales_b, c,
                     false, quant_scratch(p, tile_m, p->tile_n), &src, p->tile_k,
                     tile_m, p->tile_n, true);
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

namespace {

void emit_resident_gemm_task(uint64_t* w, int rows_m, int slice_stride, size_t tile_n, size_t tile_k,
                             uint32_t a_dma, uint32_t b_dma, uint32_t c_dma,
                             bool a_nc1hwc0, bool c_half_nc1hwc0) {
    const size_t k_bytes = tile_k * sizeof(uint16_t);
    const size_t weight_bytes = tile_n * k_bytes;
    const uint32_t k_blocks = uint32_t(std::max<size_t>(1, k_bytes / 64));
    uint32_t cbuf_banks = (k_blocks == 64) ? 4u : (k_blocks >= 32 ? 6u : 7u);
    const size_t tile_bytes = size_t(slice_stride) * k_bytes + weight_bytes;
    const uint32_t need_banks = uint32_t((tile_bytes + 32767) / 32768);
    if (need_banks > cbuf_banks) cbuf_banks = std::min<uint32_t>(11u, need_banks);
    // Ensure enough banks remain for weights (total 12 banks on RK3562).
    const uint32_t weight_banks = uint32_t((weight_bytes + 32767) / 32768);
    if (cbuf_banks + weight_banks > 12u) cbuf_banks = 12u - weight_banks;
    const uint32_t line_grains = 512u / k_blocks;
    const uint32_t r1010 = 0x3cu + line_grains;
    const uint32_t m_eff = uint32_t(a_nc1hwc0 ? rows_m : slice_stride);

    int i = 0;
    w[i++] = E(T_CNA,  0x1004, 0x0000000e);
    w[i++] = E(T_CORE, 0x3004, 0x0000000e);
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_DPU,  0x4004, 0x0000000e);
    w[i++] = E(T_CNA,  0x100c, a_nc1hwc0 ? 0x10200120u : 0x30200120u);
    w[i++] = E(T_CNA,  0x1010, r1010);
    w[i++] = E(T_CNA,  0x1014, 0x00000009);
    w[i++] = E(T_CNA,  0x1018, 0x00180000u | (cbuf_banks << 8) | cbuf_banks);
    w[i++] = E(T_CNA,  0x101c, uint32_t(weight_bytes));
    w[i++] = E(T_CNA,  0x1020, 0x20000000u | uint32_t(k_bytes));
    w[i++] = E(T_CNA,  0x1024, 0x01010000u | uint32_t(tile_n));
    w[i++] = E(T_CNA,  0x1028, uint32_t(tile_k));
    w[i++] = E(T_CNA,  0x102c, 0x00010000u | m_eff);
    w[i++] = E(T_CNA,  0x1030, 0x00000001);
    w[i++] = E(T_CNA,  0x1034, m_eff);
    w[i++] = E(T_CNA,  0x1038, 0x00000008);
    w[i++] = E(T_CNA,  0x103c, k_blocks << 16);
    w[i++] = E(T_CNA,  0x1040, cbuf_banks << 25);
    w[i++] = E(T_CNA,  0x1044, 0x00010000u | k_blocks);
    w[i++] = E(T_CNA,  0x1048, 0x0000000b);
    w[i++] = E(T_CNA,  0x104c, 0x00010001);
    w[i++] = E(T_CNA,  0x1050, 0x00010001);
    for (uint32_t r : {0x1054u, 0x1058u, 0x105cu, 0x1060u, 0x1064u, 0x1068u}) w[i++] = E(T_CNA, r, 0);
    w[i++] = E(T_CNA,  0x106c, 0x00000020);
    w[i++] = E(T_CNA,  0x1070, 0);
    w[i++] = E(T_CNA,  0x1074, 0);
    w[i++] = E(T_CNA,  0x1078, 0x00010000u | m_eff);
    w[i++] = E(T_CNA,  0x107c, uint32_t(tile_k));
    w[i++] = E(T_CNA,  0x1080, 0);
    w[i++] = E(T_CNA,  0x1084, 0);
    w[i++] = E(T_CNA,  0x1088, a_dma);
    w[i++] = E(T_CNA,  0x108c, a_nc1hwc0 ? 0x000f400fu : (((m_eff - 1u) << 16) | 0x400fu));
    w[i++] = E(T_CNA,  0x1090, a_nc1hwc0 ? 0x00000004u : uint32_t(k_bytes / 16));
    w[i++] = E(T_CNA,  0x1094, a_nc1hwc0 ? uint32_t(slice_stride) : 1u);
    w[i++] = E(T_CNA,  0x1098, uint32_t(slice_stride));
    w[i++] = E(T_CNA,  0x1100, 0);
    w[i++] = E(T_CNA,  0x1104, 0);
    w[i++] = E(T_CNA,  0x1110, b_dma);
    w[i++] = E(T_CNA,  0x1140, 0);
    w[i++] = E(T_CNA,  0x1144, 0);
    w[i++] = E(T_CNA,  0x118c, 0);
    w[i++] = E(T_CORE, 0x3018, 0x00000200);
    w[i++] = E(T_CORE, 0x301c, (m_eff - 1u) << 16);
    w[i++] = E(T_CORE, 0x3020, uint32_t(tile_n - 1));
    w[i++] = E(T_CORE, 0x3024, 0);
    w[i++] = E(T_DPU,  0x400c, 0x000001e4);
    w[i++] = E(T_DPU,  0x4010, c_half_nc1hwc0 ? 0x40000002u : 0xa0000002u);
    w[i++] = E(T_DPU,  0x4014, 0);
    w[i++] = E(T_DPU,  0x4018, c_dma);
    w[i++] = E(T_DPU,  0x401c, c_half_nc1hwc0 ? uint32_t(slice_stride) : 1u);
    w[i++] = E(T_DPU,  0x4020, 0);
    w[i++] = E(T_DPU,  0x4024, m_eff - 1u);
    w[i++] = E(T_DPU,  0x4028, c_half_nc1hwc0 ? 0u : uint32_t(tile_n / 4 - 1));
    w[i++] = E(T_DPU,  0x402c, uint32_t(tile_n - 1));
    w[i++] = E(T_DPU,  0x4030, (uint32_t(tile_n - 1) << 16) | 1u);
    w[i++] = E(T_DPU,  0x4034, (m_eff - 1u) << 16);
    w[i++] = E(T_DPU,  0x4038, 0x00000053);
    w[i++] = E(T_DPU,  0x403c, 0);
    w[i++] = E(T_DPU,  0x4040, 0);
    w[i++] = E(T_DPU,  0x4044, 0);
    w[i++] = E(T_DPU,  0x4048, 0x80000000);
    w[i++] = E(T_DPU,  0x404c, 0x7fffffff);
    w[i++] = E(T_DPU,  0x4050, c_half_nc1hwc0 ? 0x00000002u : 0x00000126u);
    w[i++] = E(T_DPU,  0x4054, 0);
    w[i++] = E(T_DPU,  0x4058, 0x80000000);
    w[i++] = E(T_DPU,  0x405c, 0x7fffffff);
    w[i++] = E(T_DPU,  0x4060, 0x00000013);
    w[i++] = E(T_DPU,  0x4064, 0);
    w[i++] = E(T_DPU,  0x4068, 0);
    w[i++] = E(T_DPU,  0x406c, 0x80000000);
    w[i++] = E(T_DPU,  0x4070, 0x7fffffff);
    w[i++] = E(T_DPU,  0x4074, 0x80000000);
    w[i++] = E(T_DPU,  0x4078, 0x7fffffff);
    w[i++] = E(T_DPU,  0x407c, 0x010041c1);
    w[i++] = E(T_DPU,  0x4080, 0);
    w[i++] = E(T_DPU,  0x4084, 0x00000001);
    w[i++] = E(T_DPU,  0x4088, 0x80000000);
    w[i++] = E(T_DPU,  0x408c, 0x7fffffff);
    for (uint32_t r = 0x4090; r <= 0x40a0; r += 4) w[i++] = E(T_DPU, r, 0);
    w[i++] = E(T_DPU,  0x40a4, 0x80000000);
    w[i++] = E(T_DPU,  0x40a8, 0x7fffffff);
    w[i++] = E(T_DPU,  0x40ac, 0);
    w[i++] = E(T_DPU,  0x40b0, c_half_nc1hwc0 ? 0x00010001u : 1u);
    w[i++] = E(T_DPU,  0x40b4, 0);
    w[i++] = E(T_DPU,  0x40b8, c_half_nc1hwc0 ? uint32_t(slice_stride) : 2u);
    w[i++] = E(T_DPU,  0x40bc, 0);
    w[i++] = E(T_DPU,  0x40c0, 0x04440102);
    w[i++] = E(T_DPU,  0x40c8, 0);
    w[i++] = E(T_DPU,  0x40cc, 0);
    for (uint32_t r = 0x4100; r <= 0x412c; r += 4) w[i++] = E(T_DPU, r, 0);
    w[i++] = E(0x0401, 0x8028, 0x0000000c);
    w[i++] = E(0x0401, 0x802c, 0xffffffff);
    // Total i == 112 words.
}

static int sync_range(rk_npu_ctx* ctx, const rk_npu_mem& mem, size_t offset, size_t bytes, rk_npu_sync_dir dir) {
    if (bytes == 0) return RK_NPU_OK;
    const size_t off = offset & ~size_t(63);
    const size_t end = std::min<size_t>(mem.size, ((offset + bytes + 63u) & ~size_t(63)));
    if (end <= off) return RK_NPU_OK;
    rk_npu_mem view{};
    int rc = rk_npu_mem_view(&mem, off, end - off, &view);
    if (rc != RK_NPU_OK) return rc;
    return rk_npu_mem_sync(ctx, &view, dir);
}

static size_t grow_alloc_bytes(size_t need, size_t cap, size_t min_cap = 4096) {
    if (need <= cap) return cap;
    const size_t grown = std::max({need, min_cap, cap + cap / 2});
    return (grown + 4095u) & ~size_t(4095);
}

}  // namespace

struct ResidentAttentionChain::Impl {
    std::mutex mutex;
    rk_npu_ctx* ctx = nullptr;
    rk_npu_mem q_dev{};
    rk_npu_mem scores_dev{};
    rk_npu_mem probs_dev{};
    rk_npu_mem scratch_a{};
    rk_npu_mem scratch_b{};
    rk_npu_mem scratch_s{};
    rk_npu_mem mask_bias{};
    rk_npu_mem mask_mul{};
    rk_npu_mem ones_w{};
    rk_npu_mem pv_out{};
    rk_npu_mem commands{};
    rk_npu_mem tasks{};
    size_t q_cap = 0, slice_cap = 0, mask_cap = 0, weight_cap = 0, pv_cap = 0, cmd_cap = 0;
    int tasks_cap = 0;
    int last_keys = 0;
    int last_slice_rows = 0;
    bool unmasked_mode = false;
    int unmasked_slice_rows = 0;
    int unmasked_filled_surfs = 0;
    int unmasked_dirty_surf = -1;
    int unmasked_cached_keys = -1;

    ~Impl() {
        if (!ctx) return;
        for (auto* m : {&tasks, &commands, &pv_out, &ones_w, &mask_mul, &mask_bias,
                        &scratch_s, &scratch_b, &scratch_a, &probs_dev, &scores_dev, &q_dev})
            if (m->handle) rk_npu_mem_free(ctx, m);
    }

    int ensure(rk_npu_iommu_domain* dom, size_t q_bytes, size_t slice_bytes, size_t mask_bytes,
               size_t weight_bytes, size_t pv_bytes, size_t cmd_words, int ntasks) {
        if (ctx && ctx != dom->ctx) return RK_NPU_ERR_DOMAIN;
        ctx = dom->ctx;
        auto realloc_if = [&](rk_npu_mem& m, size_t& cap, size_t need, uint32_t flags, bool zero, size_t min_cap) -> int {
            if (need <= cap) return RK_NPU_OK;
            const size_t alloc_sz = grow_alloc_bytes(need, cap, min_cap);
            if (m.handle) rk_npu_mem_free(ctx, &m);
            m = {};
            int rc = rk_npu_mem_alloc(dom, alloc_sz, flags, &m);
            if (rc) { cap = 0; return rc; }
            if (zero) {
                std::memset(m.vaddr, 0, alloc_sz);
                if (flags == RK_NPU_MEM_DATA_DEFAULT) rk_npu_mem_sync(ctx, &m, RK_NPU_SYNC_TO_DEVICE);
            }
            cap = alloc_sz;
            return RK_NPU_OK;
        };
        int rc = realloc_if(q_dev, q_cap, q_bytes, RK_NPU_MEM_DATA_DEFAULT, false, 4096);
        if (!rc && slice_bytes > slice_cap) {
            const size_t alloc_sz = grow_alloc_bytes(slice_bytes, slice_cap, 65536);
            if (scores_dev.handle) rk_npu_mem_free(ctx, &scores_dev);
            if (probs_dev.handle) rk_npu_mem_free(ctx, &probs_dev);
            if (scratch_a.handle) rk_npu_mem_free(ctx, &scratch_a);
            if (scratch_b.handle) rk_npu_mem_free(ctx, &scratch_b);
            scores_dev = {}; probs_dev = {}; scratch_a = {}; scratch_b = {};
            rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &scores_dev);
            if (!rc) rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &probs_dev);
            if (!rc) rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &scratch_a);
            if (!rc) rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &scratch_b);
            if (!rc) {
                for (auto* m : {&scores_dev, &probs_dev, &scratch_a, &scratch_b}) {
                    std::memset(m->vaddr, 0, alloc_sz);
                    rk_npu_mem_sync(ctx, m, RK_NPU_SYNC_TO_DEVICE);
                }
                slice_cap = alloc_sz;
            } else {
                slice_cap = 0;
            }
        }
        if (!rc && !scratch_s.handle)
            rc = rk_npu_mem_alloc(dom, 16384, RK_NPU_MEM_DATA_DEFAULT, &scratch_s);
        if (!rc && mask_bytes > mask_cap) {
            const size_t alloc_sz = grow_alloc_bytes(mask_bytes, mask_cap, 65536);
            if (mask_bias.handle) rk_npu_mem_free(ctx, &mask_bias);
            if (mask_mul.handle) rk_npu_mem_free(ctx, &mask_mul);
            mask_bias = {}; mask_mul = {};
            rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &mask_bias);
            if (!rc) rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &mask_mul);
            mask_cap = rc ? 0 : alloc_sz;
            unmasked_mode = false;
            unmasked_filled_surfs = 0;
            unmasked_dirty_surf = -1;
            unmasked_cached_keys = -1;
        }
        if (!rc && weight_bytes > weight_cap) {
            const size_t alloc_sz = grow_alloc_bytes(weight_bytes, weight_cap, 32768);
            if (ones_w.handle) rk_npu_mem_free(ctx, &ones_w);
            ones_w = {};
            rc = rk_npu_mem_alloc(dom, alloc_sz, RK_NPU_MEM_DATA_DEFAULT, &ones_w);
            if (!rc) {
                std::fill_n(static_cast<uint16_t*>(ones_w.vaddr), alloc_sz / 2,
                            rknpu2_matmul_open::bits::float_to_half(1.0f));
                rc = rk_npu_mem_sync(ctx, &ones_w, RK_NPU_SYNC_TO_DEVICE);
            }
            weight_cap = rc ? 0 : alloc_sz;
        }
        if (!rc) rc = realloc_if(pv_out, pv_cap, pv_bytes, RK_NPU_MEM_DATA_DEFAULT, false, 16384);
        if (!rc) rc = realloc_if(commands, cmd_cap, cmd_words * sizeof(uint64_t), RK_NPU_MEM_DATA_DEFAULT, false, 65536);
        if (!rc && ntasks > tasks_cap) {
            const int alloc_tasks = std::max({ntasks, 64, tasks_cap + tasks_cap / 2});
            if (tasks.handle) rk_npu_mem_free(ctx, &tasks);
            tasks = {};
            rc = rk_npu_mem_alloc(dom, size_t(alloc_tasks) * sizeof(rknpu_task), RK_NPU_MEM_KERNEL_MAPPING, &tasks);
            tasks_cap = rc ? 0 : alloc_tasks;
        }
        return rc;
    }
};

ResidentAttentionChain::ResidentAttentionChain() : impl_(new (std::nothrow) Impl{}) {}

ResidentAttentionChain::~ResidentAttentionChain() { delete impl_; }

int ResidentAttentionChain::run(rk_npu_iommu_domain* domain, int rows, int keys, int dim, int value_dim,
                                const uint16_t* q_scaled_rowmajor, const PackedKv& packed_key,
                                const PackedKv& packed_value, int kv_head,
                                const uint8_t* allowed_mask, float* output_rowmajor) {
    if (!domain || !domain->ctx || rows <= 0 || keys <= 0 || keys > SoftmaxMaxCols ||
        dim <= 0 || value_dim <= 0 || !q_scaled_rowmajor || !output_rowmajor)
        return RK_NPU_ERR_PARAM;
    if (domain->id != 0) return RK_NPU_ERR_DOMAIN;
    if (!packed_key.matches(domain, kv_head, keys, dim) ||
        !packed_value.matches(domain, kv_head, value_dim, keys))
        return RK_NPU_ERR_PARAM;

    const size_t qk_tile_n = packed_key.tile_n();
    const size_t qk_tile_k = packed_key.tile_k();
    const size_t pv_tile_n = packed_value.tile_n();
    const size_t pv_tile_k = packed_value.tile_k();
    // Single-reduction QK (true for all wide KV caches with dim <= 256).
    if (size_t(dim) > qk_tile_k) return RK_NPU_ERR_PARAM;

    static const int max_slice_rows = [] {
        if (const char* v = std::getenv("OPEN_RKNPU2_RK3562_SLICE_ROWS")) {
            int n = std::atoi(v);
            if (n == 16 || n == 32 || n == 64 || n == 128) return n;
        }
        return 64;
    }();
    // Keep CNA row_sum8 input within its 7-bank (224 KiB) CBUF budget (5 banks = 160 KiB when K > 2048).
    const int k_pad32 = align_up(keys, 32);
    const size_t sum_cbuf_bytes = (k_pad32 > 2048) ? (160u * 1024u) : (224u * 1024u);
    const int cbuf_max_rows = std::max(16, int(sum_cbuf_bytes / (size_t(k_pad32) * sizeof(uint16_t))));
    int slice_rows = SoftmaxSliceRows;
    if (rows > 16) {
        int want = (rows <= 32) ? 32 : 64;
        want = std::min({want, max_slice_rows, cbuf_max_rows});
        slice_rows = (want >= 64) ? 64 : (want >= 32 ? 32 : 16);
    }

    const int slices = (rows + slice_rows - 1) / slice_rows;
    const size_t qk_n_tiles = (size_t(keys) + qk_tile_n - 1) / qk_tile_n;
    const size_t pv_n_tiles = (size_t(value_dim) + pv_tile_n - 1) / pv_tile_n;
    const size_t pv_k_tiles = (size_t(keys) + pv_tile_k - 1) / pv_tile_k;
    const int keys_pad_qk = int(qk_n_tiles * qk_tile_n);
    const int keys_pad_pv = int(pv_k_tiles * pv_tile_k);
    const int keys_pad = std::max({align_up(keys, 32), keys_pad_qk, keys_pad_pv});

    const bool need_mask = (allowed_mask != nullptr) || (keys % 8 != 0);
    const size_t q_slice_bytes = size_t(slice_rows) * qk_tile_k * sizeof(uint16_t);
    const size_t q_total_bytes = size_t(slices) * q_slice_bytes;
    const size_t slice_bytes = size_t(keys_pad) * size_t(slice_rows) * sizeof(uint16_t);
    const size_t mask_total_bytes = need_mask ? size_t(slices) * slice_bytes : 0;
    const size_t weight_bytes = std::max<size_t>(4096, size_t(8) * size_t(align_up(keys, 32)) * sizeof(uint16_t));
    const size_t pv_tile_elems = size_t(slice_rows) * pv_tile_n;
    const size_t pv_slice_tiles = pv_n_tiles * pv_k_tiles;
    const size_t pv_total_bytes = size_t(slices) * pv_slice_tiles * pv_tile_elems * sizeof(float);

    const int tasks_per_slice = int(qk_n_tiles) + 6 + (need_mask ? 2 : 0) + int(pv_slice_tiles);
    const int total_tasks = 1 + slices * tasks_per_slice;
    if (total_tasks > 4094) return RK_NPU_ERR_PARAM;

    if (!impl_) return RK_NPU_ERR_NOMEM;
    std::lock_guard<std::mutex> chain_lock(impl_->mutex);

    const size_t cmd_words = 1120 + size_t(total_tasks) * 128;
    int rc = impl_->ensure(domain, q_total_bytes, slice_bytes, mask_total_bytes,
                           weight_bytes, pv_total_bytes, cmd_words, total_tasks);
    if (rc != RK_NPU_OK) return rc;

    // If keys shrank or slice_rows changed, zero probs_dev tail so PV K-tile padding never sees stale data.
    if (keys < impl_->last_keys || slice_rows != impl_->last_slice_rows) {
        std::memset(impl_->probs_dev.vaddr, 0, slice_bytes);
        sync_range(impl_->ctx, impl_->probs_dev, 0, slice_bytes, RK_NPU_SYNC_TO_DEVICE);
    }
    impl_->last_keys = keys;
    impl_->last_slice_rows = slice_rows;

    // Stage Q (tiny: rows * dim FP16s)
    auto* q_dst = static_cast<uint16_t*>(impl_->q_dev.vaddr);
    for (int s = 0; s < slices; ++s) {
        const int r0 = s * slice_rows;
        const int slice_r = std::min(slice_rows, rows - r0);
        auto* q_slice = q_dst + size_t(s) * size_t(slice_rows) * qk_tile_k;
        for (int r = 0; r < slice_r; ++r) {
            std::copy_n(q_scaled_rowmajor + size_t(r0 + r) * dim, dim, q_slice + size_t(r) * qk_tile_k);
            if (size_t(dim) < qk_tile_k)
                std::fill(q_slice + size_t(r) * qk_tile_k + dim,
                          q_slice + size_t(r + 1) * qk_tile_k, uint16_t(0));
        }
        if (slice_r < slice_rows)
            std::fill(q_slice + size_t(slice_r) * qk_tile_k,
                      q_slice + size_t(slice_rows) * qk_tile_k, uint16_t(0));
    }
    rc = sync_range(impl_->ctx, impl_->q_dev, 0, q_total_bytes, RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;

    // Stage mask buffers only when masking or non-multiple-of-8 keys are present.
    std::vector<uint8_t> row_all_masked;
    if (need_mask) {
        const uint16_t h_zero = 0;
        const uint16_t h_one = rknpu2_matmul_open::bits::float_to_half(1.0f);
        const uint16_t h_bias = rknpu2_matmul_open::bits::float_to_half(SoftmaxMaskBias);
        auto* pmb = static_cast<uint16_t*>(impl_->mask_bias.vaddr);
        auto* pmm = static_cast<uint16_t*>(impl_->mask_mul.vaddr);
        const size_t kSurfElems = size_t(slice_rows) * 8;
        const size_t kSurfBytes = kSurfElems * sizeof(uint16_t);
        const int full_surfs = keys / 8;
        const int rem = keys % 8;

        if (!allowed_mask && slices == 1) {
            if (impl_->unmasked_mode && impl_->unmasked_slice_rows != slice_rows)
                impl_->unmasked_mode = false;
            if (!(impl_->unmasked_mode && impl_->unmasked_cached_keys == keys)) {
                int min_surf = full_surfs;
                int max_surf = full_surfs;
                if (!impl_->unmasked_mode) {
                    if (full_surfs > 0) {
                        std::memset(pmb, 0, size_t(full_surfs) * kSurfBytes);
                        std::fill_n(pmm, size_t(full_surfs) * kSurfElems, h_one);
                        min_surf = 0;
                    }
                    impl_->unmasked_filled_surfs = full_surfs;
                } else {
                    if (impl_->unmasked_dirty_surf >= 0 && impl_->unmasked_dirty_surf < full_surfs) {
                        const size_t ds = size_t(impl_->unmasked_dirty_surf);
                        std::memset(pmb + ds * kSurfElems, 0, kSurfBytes);
                        std::fill_n(pmm + ds * kSurfElems, kSurfElems, h_one);
                        min_surf = std::min(min_surf, impl_->unmasked_dirty_surf);
                        max_surf = std::max(max_surf, impl_->unmasked_dirty_surf);
                    }
                    if (full_surfs > impl_->unmasked_filled_surfs) {
                        const size_t s0 = size_t(impl_->unmasked_filled_surfs);
                        const size_t cnt = size_t(full_surfs - impl_->unmasked_filled_surfs);
                        std::memset(pmb + s0 * kSurfElems, 0, cnt * kSurfBytes);
                        std::fill_n(pmm + s0 * kSurfElems, cnt * kSurfElems, h_one);
                        min_surf = std::min(min_surf, impl_->unmasked_filled_surfs);
                        impl_->unmasked_filled_surfs = full_surfs;
                    }
                }
                uint16_t* mb_p = pmb + size_t(full_surfs) * kSurfElems;
                uint16_t* mm_p = pmm + size_t(full_surfs) * kSurfElems;
                for (int r = 0; r < slice_rows; ++r) {
                    for (int c = 0; c < rem; ++c) {
                        mb_p[r * 8 + c] = h_zero;
                        mm_p[r * 8 + c] = h_one;
                    }
                    for (int c = rem; c < 8; ++c) {
                        mb_p[r * 8 + c] = h_bias;
                        mm_p[r * 8 + c] = h_zero;
                    }
                }
                impl_->unmasked_mode = true;
                impl_->unmasked_slice_rows = slice_rows;
                impl_->unmasked_dirty_surf = full_surfs;
                impl_->unmasked_cached_keys = keys;
                const size_t sync_off = size_t(min_surf) * kSurfBytes;
                const size_t sync_len = size_t(max_surf - min_surf + 1) * kSurfBytes;
                rc = sync_range(impl_->ctx, impl_->mask_bias, sync_off, sync_len, RK_NPU_SYNC_TO_DEVICE);
                if (!rc) rc = sync_range(impl_->ctx, impl_->mask_mul, sync_off, sync_len, RK_NPU_SYNC_TO_DEVICE);
                if (rc != RK_NPU_OK) return rc;
            }
        } else {
            impl_->unmasked_mode = false;
            impl_->unmasked_slice_rows = 0;
            impl_->unmasked_filled_surfs = 0;
            impl_->unmasked_dirty_surf = -1;
            impl_->unmasked_cached_keys = -1;
            row_all_masked.assign(size_t(rows), 1);
            const uint64_t h_one64 = uint64_t(h_one) | (uint64_t(h_one) << 16) |
                                     (uint64_t(h_one) << 32) | (uint64_t(h_one) << 48);
            const uint64_t h_bias64 = uint64_t(h_bias) | (uint64_t(h_bias) << 16) |
                                      (uint64_t(h_bias) << 32) | (uint64_t(h_bias) << 48);
            const int total_surfs = (keys + 7) / 8;
            for (int s = 0; s < slices; ++s) {
                const int r0 = s * slice_rows;
                const int slice_r = std::min(slice_rows, rows - r0);
                auto* mb_s = pmb + size_t(s) * (slice_bytes / 2);
                auto* mm_s = pmm + size_t(s) * (slice_bytes / 2);
                if (!allowed_mask) {
                    if (full_surfs > 0) {
                        std::memset(mb_s, 0, size_t(full_surfs) * kSurfBytes);
                        std::fill_n(mm_s, size_t(full_surfs) * kSurfElems, h_one);
                    }
                    if (rem > 0) {
                        uint16_t* mb_p = mb_s + size_t(full_surfs) * kSurfElems;
                        uint16_t* mm_p = mm_s + size_t(full_surfs) * kSurfElems;
                        for (int r = 0; r < slice_rows; ++r) {
                            for (int c = 0; c < rem; ++c) { mb_p[r * 8 + c] = h_zero; mm_p[r * 8 + c] = h_one; }
                            for (int c = rem; c < 8; ++c) { mb_p[r * 8 + c] = h_bias; mm_p[r * 8 + c] = h_zero; }
                        }
                    }
                    for (int r = 0; r < slice_r; ++r) row_all_masked[size_t(r0 + r)] = 0;
                    continue;
                }
                for (int r = 0; r < slice_r; ++r) {
                    const uint8_t* mrow = allowed_mask + size_t(r0 + r) * keys;
                    bool any_ok = false;
                    for (int sf = 0; sf < full_surfs; ++sf) {
                        uint64_t m8 = 0;
                        std::memcpy(&m8, mrow + sf * 8, 8);
                        uint16_t* mb_e = mb_s + size_t(sf) * kSurfElems + size_t(r) * 8;
                        uint16_t* mm_e = mm_s + size_t(sf) * kSurfElems + size_t(r) * 8;
                        if (m8 == 0x0101010101010101ULL) {
                            any_ok = true;
                            std::memset(mb_e, 0, 16);
                            auto* mm64 = reinterpret_cast<uint64_t*>(mm_e);
                            mm64[0] = h_one64; mm64[1] = h_one64;
                        } else if (m8 == 0) {
                            auto* mb64 = reinterpret_cast<uint64_t*>(mb_e);
                            mb64[0] = h_bias64; mb64[1] = h_bias64;
                            std::memset(mm_e, 0, 16);
                        } else {
                            for (int c = 0; c < 8; ++c) {
                                if (mrow[sf * 8 + c]) { any_ok = true; mb_e[c] = h_zero; mm_e[c] = h_one; }
                                else { mb_e[c] = h_bias; mm_e[c] = h_zero; }
                            }
                        }
                    }
                    if (rem > 0) {
                        uint16_t* mb_e = mb_s + size_t(full_surfs) * kSurfElems + size_t(r) * 8;
                        uint16_t* mm_e = mm_s + size_t(full_surfs) * kSurfElems + size_t(r) * 8;
                        for (int c = 0; c < rem; ++c) {
                            if (mrow[full_surfs * 8 + c]) { any_ok = true; mb_e[c] = h_zero; mm_e[c] = h_one; }
                            else { mb_e[c] = h_bias; mm_e[c] = h_zero; }
                        }
                        for (int c = rem; c < 8; ++c) { mb_e[c] = h_bias; mm_e[c] = h_zero; }
                    }
                    row_all_masked[size_t(r0 + r)] = any_ok ? 0 : 1;
                    if (!any_ok) {
                        mb_s[size_t(r) * 8] = h_zero;
                        mm_s[size_t(r) * 8] = h_one;
                    }
                }
                for (int r = slice_r; r < slice_rows; ++r) {
                    for (int sf = 0; sf < total_surfs; ++sf) {
                        uint16_t* mb_e = mb_s + size_t(sf) * kSurfElems + size_t(r) * 8;
                        uint16_t* mm_e = mm_s + size_t(sf) * kSurfElems + size_t(r) * 8;
                        auto* mb64 = reinterpret_cast<uint64_t*>(mb_e);
                        mb64[0] = h_bias64; mb64[1] = h_bias64;
                        std::memset(mm_e, 0, 16);
                    }
                }
            }
            rc = sync_range(impl_->ctx, impl_->mask_bias, 0, mask_total_bytes, RK_NPU_SYNC_TO_DEVICE);
            if (!rc) rc = sync_range(impl_->ctx, impl_->mask_mul, 0, mask_total_bytes, RK_NPU_SYNC_TO_DEVICE);
            if (rc != RK_NPU_OK) return rc;
        }
    }

    // Build ONE single PC-chain: LUT load + per-slice (QK -> Softmax -> PV)
    auto* cmd = static_cast<uint64_t*>(impl_->commands.vaddr);
    auto* tasks = static_cast<rknpu_task*>(impl_->tasks.vaddr);
    std::memset(tasks, 0, size_t(total_tasks) * sizeof(rknpu_task));

    const uint32_t max_raw_dma = uint32_t(impl_->scratch_s.dma_addr + 0x0000);
    const uint32_t max_1s_dma  = uint32_t(impl_->scratch_s.dma_addr + 0x1000);
    const uint32_t sum_1s_dma  = uint32_t(impl_->scratch_s.dma_addr + 0x2000);
    const uint32_t dummy_dma   = uint32_t(impl_->scratch_s.dma_addr + 0x3000);
    const uint32_t scores_dma  = uint32_t(impl_->scores_dev.dma_addr);
    const uint32_t probs_dma   = uint32_t(impl_->probs_dev.dma_addr);
    const uint32_t a_dma       = uint32_t(impl_->scratch_a.dma_addr);
    const uint32_t b_dma       = uint32_t(impl_->scratch_b.dma_addr);
    const uint32_t ones_dma    = uint32_t(impl_->ones_w.dma_addr);

    struct TaskSpan { size_t word_off; int body_words; uint32_t enable_mask; };
    std::vector<TaskSpan> spans;
    spans.reserve(size_t(total_tasks));
    size_t cursor = 0;

    auto push_task = [&](int body_words, uint32_t enable_mask) -> uint64_t* {
        spans.push_back({cursor, body_words, enable_mask});
        uint64_t* ptr = cmd + cursor;
        cursor += size_t(align_up(body_words + 4, 16));
        return ptr;
    };

    emit_rk3562_dpu_lut_load_q15_exp(push_task(1110, 0x18), dummy_dma);

    for (int s = 0; s < slices; ++s) {
        const int slice_r = std::min(slice_rows, rows - s * slice_rows);
        const uint32_t q_slice_dma = uint32_t(impl_->q_dev.dma_addr + size_t(s) * q_slice_bytes);

        // 1. QK GEMM tiles -> scores_dev (NC1HWC0 FP16)
        for (size_t nt = 0; nt < qk_n_tiles; ++nt) {
            const uint32_t b_tile_dma = uint32_t(packed_key.dma_address(kv_head, nt * qk_tile_n, 0));
            const uint32_t c_tile_dma = scores_dma + uint32_t(nt * qk_tile_n * size_t(slice_rows) * sizeof(uint16_t));
            emit_resident_gemm_task(push_task(112, 0x0d), slice_r, slice_rows, qk_tile_n, qk_tile_k,
                                    q_slice_dma, b_tile_dma, c_tile_dma,
                                    /*a_nc1hwc0=*/false, /*c_half_nc1hwc0=*/true);
        }

        // 2. Device-resident Softmax: scores_dev -> probs_dev (NC1HWC0 FP16)
        uint32_t cur_scores = scores_dma;
        if (need_mask) {
            const uint32_t mb_dma = uint32_t(impl_->mask_bias.dma_addr + size_t(s) * slice_bytes);
            emit_rk3562_dpu_add_mask(push_task(82, 0x18), slice_r, keys, slice_rows,
                                     scores_dma, mb_dma, a_dma);
            cur_scores = a_dma;
        }
        emit_rk3562_dpu_row_max(push_task(82, 0x18), slice_rows, keys, slice_rows,
                                cur_scores, max_raw_dma);
        emit_rk3562_cna_bcast_max_1surf(push_task(112, 0x0d), slice_rows, slice_rows,
                                        max_raw_dma, ones_dma, max_1s_dma);
        emit_rk3562_dpu_sub_bcast(push_task(82, 0x18), slice_r, keys, slice_rows,
                                  cur_scores, max_1s_dma, b_dma);
        emit_rk3562_dpu_lut_exp_q15(push_task(82, 0x18), slice_r, keys, slice_rows,
                                    b_dma, a_dma);
        uint32_t cur_exp = a_dma;
        if (need_mask) {
            const uint32_t mm_dma = uint32_t(impl_->mask_mul.dma_addr + size_t(s) * slice_bytes);
            emit_rk3562_dpu_mul_mask(push_task(82, 0x18), slice_r, keys, slice_rows,
                                     a_dma, mm_dma, b_dma);
            cur_exp = b_dma;
        }
        emit_rk3562_cna_row_sum8(push_task(112, 0x0d), slice_r, keys, slice_rows,
                                 cur_exp, ones_dma, sum_1s_dma);
        emit_rk3562_dpu_div_bcast(push_task(82, 0x18), slice_r, keys, slice_rows,
                                  cur_exp, sum_1s_dma, probs_dma);

        // 3. PV GEMM tiles: probs_dev (NC1HWC0 FP16) x packed_value -> pv_out (FP32)
        for (size_t nt = 0; nt < pv_n_tiles; ++nt) {
            for (size_t kt = 0; kt < pv_k_tiles; ++kt) {
                const uint32_t a_tile_dma = probs_dma + uint32_t(kt * pv_tile_k * size_t(slice_rows) * sizeof(uint16_t));
                const uint32_t b_tile_dma = uint32_t(packed_value.dma_address(kv_head, nt * pv_tile_n, kt * pv_tile_k));
                const size_t tile_idx = size_t(s) * pv_slice_tiles + nt * pv_k_tiles + kt;
                const uint32_t c_tile_dma = uint32_t(impl_->pv_out.dma_addr + tile_idx * pv_tile_elems * sizeof(float));
                emit_resident_gemm_task(push_task(112, 0x0d), slice_r, slice_rows, pv_tile_n, pv_tile_k,
                                        a_tile_dma, b_tile_dma, c_tile_dma,
                                        /*a_nc1hwc0=*/true, /*c_half_nc1hwc0=*/false);
            }
        }
    }

    const int n = int(spans.size());
    for (int t = 0; t < n; ++t) {
        const uint64_t next_dma = (t + 1 < n)
            ? (impl_->commands.dma_addr + spans[size_t(t + 1)].word_off * sizeof(uint64_t))
            : 0;
        const int next_amt = (t + 1 < n) ? spans[size_t(t + 1)].body_words : 0;
        uint64_t* body = cmd + spans[size_t(t)].word_off;
        const int bw = spans[size_t(t)].body_words;
        if (next_dma) {
            body[bw + 0] = E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(next_dma));
            body[bw + 1] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, uint32_t((next_amt + 1) / 2 + 1));
        } else {
            body[bw + 0] = 0;
            body[bw + 1] = 0;
        }
        body[bw + 2] = E(T_VERSION, 0x0000, 0);
        body[bw + 3] = E(T_PC, R_OPERATION_ENABLE, spans[size_t(t)].enable_mask);

        tasks[t].op_idx = 2;
        tasks[t].enable_mask = spans[size_t(t)].enable_mask;
        tasks[t].int_mask = 0x300;
        tasks[t].int_clear = 0x1ffff;
        tasks[t].regcfg_amount = uint32_t(bw);
        tasks[t].regcmd_addr = impl_->commands.dma_addr + spans[size_t(t)].word_off * sizeof(uint64_t);
    }

    rc = sync_range(impl_->ctx, impl_->commands, 0, cursor * sizeof(uint64_t), RK_NPU_SYNC_TO_DEVICE);
    if (rc != RK_NPU_OK) return rc;

    rknpu_submit job{};
    job.flags = RKNPU_JOB_PC;
    job.timeout = 500;
    job.task_number = uint32_t(n);
    job.task_obj_addr = impl_->tasks.obj_addr;
    job.subcore_task[0] = {0, uint32_t(n)};
    job.fence_fd = -1;
    if (ioctl(impl_->ctx->fd, IOCTL_SUBMIT, &job) < 0) return RK_NPU_ERR_SUBMIT;

    rc = sync_range(impl_->ctx, impl_->pv_out, 0, pv_total_bytes, RK_NPU_SYNC_FROM_DEVICE);
    if (rc != RK_NPU_OK) return rc;

    // Accumulate FP32 PV K-tile partials into output_rowmajor
    const auto* pv_src = static_cast<const float*>(impl_->pv_out.vaddr);
    for (int s = 0; s < slices; ++s) {
        const int r0 = s * slice_rows;
        const int slice_r = std::min(slice_rows, rows - r0);
        for (int r = 0; r < slice_r; ++r) {
            float* dst = output_rowmajor + size_t(r0 + r) * value_dim;
            if (!row_all_masked.empty() && row_all_masked[size_t(r0 + r)]) {
                std::fill_n(dst, value_dim, 0.0f);
                continue;
            }
            for (size_t nt = 0; nt < pv_n_tiles; ++nt) {
                const size_t n0 = nt * pv_tile_n;
                const size_t cols = std::min(pv_tile_n, size_t(value_dim) - n0);
                for (size_t kt = 0; kt < pv_k_tiles; ++kt) {
                    const size_t tile_idx = size_t(s) * pv_slice_tiles + nt * pv_k_tiles + kt;
                    const float* tile = pv_src + tile_idx * pv_tile_elems + size_t(r) * pv_tile_n;
                    if (kt == 0) {
                        std::copy_n(tile, cols, dst + n0);
                    } else {
                        for (size_t c = 0; c < cols; ++c) dst[n0 + c] += tile[c];
                    }
                }
            }
        }
    }
    return RK_NPU_OK;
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
