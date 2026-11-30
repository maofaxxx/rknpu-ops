#include "rk_npu_dw_sep_f16.h"
#include "rk_npu_dw_sep_f16_packets.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {

constexpr size_t kBodyWords = 131;
constexpr size_t kStrideWords = 136;

size_t align64(size_t value) { return (value + 63) & ~size_t(63); }
size_t align16(size_t value) { return (value + 15) & ~size_t(15); }

const DwSepPacket* find_packet(const rk_npu_dw_sep_config& cfg) {
    for (const auto& packet : kDwSepPackets) {
        if (packet.channels == cfg.channels && packet.width == cfg.width &&
            packet.kernel == cfg.kernel && packet.channels_out == cfg.channels_out)
            return &packet;
    }
    return nullptr;
}

void patch_reg(uint64_t* body, uint32_t target, uint32_t reg, uint64_t addr) {
    for (size_t i = 0; i + 3 < kBodyWords; ++i) {
        if (((body[i] >> 48) & 0xffff) == target && (body[i] & 0xffff) == reg)
            body[i] = (body[i] & 0xffff00000000ffffull) | (addr << 16);
    }
}

}  // namespace

struct rk_npu_dw_sep_f16 {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_dw_sep_config cfg{};
    const DwSepPacket* packet = nullptr;
    rk_npu_mem input{}, weights{}, middle{}, output{}, commands{}, tasks{};
    size_t weight_bytes = 0;
    size_t dw_bias_off = 0;
    size_t pw_off = 0;
    size_t pw_bias_off = 0;
    int input_groups = 0;
    int output_groups = 0;
    std::vector<uint16_t> float_out;
    bool ready = false;
};

extern "C" int rk_npu_dw_sep_f16_supported(const rk_npu_dw_sep_config* config) {
    if (!config) return 0;
    return find_packet(*config) ? 1 : 0;
}

extern "C" rk_npu_dw_sep_f16* rk_npu_dw_sep_f16_create(
    rk_npu_iommu_domain* domain, const rk_npu_dw_sep_config* config,
    const rk_npu_dw_sep_weights* weights) {
    if (!domain || !domain->ctx || !config || !weights || !weights->dw_weight ||
        !weights->pw_weight)
        return nullptr;
    const DwSepPacket* packet = find_packet(*config);
    if (!packet) return nullptr;

    auto* op = new (std::nothrow) rk_npu_dw_sep_f16();
    if (!op) return nullptr;
    op->domain = domain;
    op->cfg = *config;
    op->packet = packet;

    const int C = config->channels;
    const int W = config->width;
    const int K = config->kernel;
    const int D = config->channels_out;
    op->input_groups = (C + 7) / 8;
    op->output_groups = (D + 7) / 8;

    const size_t dw_bytes = align16(size_t(C)) * size_t(K) * sizeof(uint16_t);
    op->dw_bias_off = align64(dw_bytes);
    const size_t dw_bias_bytes = align64(std::max(C, 16) * sizeof(float));
    op->pw_off = op->dw_bias_off + dw_bias_bytes;
    const size_t pw_bytes = size_t(packet->pw_bytes);
    op->pw_bias_off = op->pw_off + align64(pw_bytes);
    op->weight_bytes = op->pw_bias_off + align64(std::max(D, 16) * sizeof(float));

    const auto alloc = [&](rk_npu_mem& memory, size_t bytes, uint32_t flags) {
        return rk_npu_mem_alloc(domain, bytes, flags, &memory) == RK_NPU_OK &&
               memory.vaddr && memory.dma_addr <= UINT32_MAX;
    };
    const size_t input_bytes =
        size_t(op->input_groups) * size_t(W) * 8 * sizeof(uint16_t);
    const size_t output_bytes =
        size_t(op->output_groups) * size_t(packet->out_width) * 8 * sizeof(uint16_t);
    const size_t middle_bytes = std::max<size_t>(
        size_t(packet->out_width) * 8 * 8 * sizeof(uint16_t),
        size_t(packet->out_width) * size_t(op->input_groups) * 8 * sizeof(uint16_t));

    if (!alloc(op->input, input_bytes, RK_NPU_MEM_DATA_DEFAULT) ||
        !alloc(op->weights, op->weight_bytes + 16384, RK_NPU_MEM_DATA_DEFAULT) ||
        !alloc(op->middle, middle_bytes, RK_NPU_MEM_DATA_DEFAULT) ||
        !alloc(op->output, output_bytes, RK_NPU_MEM_DATA_DEFAULT) ||
        !alloc(op->commands, 2 * kStrideWords * sizeof(uint64_t),
               RK_NPU_MEM_DATA_DEFAULT) ||
        !alloc(op->tasks, 2 * sizeof(rknpu_task), RK_NPU_MEM_KERNEL_MAPPING)) {
        rk_npu_dw_sep_f16_free(op);
        return nullptr;
    }

    auto* base = static_cast<uint8_t*>(op->weights.vaddr);
    std::memset(base, 0, op->weight_bytes + 16384);
    auto* dw = reinterpret_cast<uint16_t*>(base);
    for (int g = 0; g < (C + 15) / 16; ++g)
        for (int t = 0; t < K; ++t)
            for (int j = 0; j < 16; ++j) {
                const int c = g * 16 + j;
                dw[(g * K + t) * 16 + j] =
                    c < C ? weights->dw_weight[c * K + t] : 0;
            }
    auto* dw_bias = reinterpret_cast<float*>(base + op->dw_bias_off);
    for (int c = 0; c < C; ++c)
        dw_bias[c] = weights->dw_bias ? weights->dw_bias[c] : 0.0f;
    auto* pw = reinterpret_cast<uint16_t*>(base + op->pw_off);
    const char* mode_env = std::getenv("DW_SEP_PW_MODE");
    const int pw_mode = mode_env ? std::atoi(mode_env) : packet->pw_mode;
    const int S = packet->pw_stride;
    for (int d = 0; d < D; ++d)
        for (int c = 0; c < C; ++c) {
            const uint16_t value = weights->pw_weight[size_t(d) * C + c];
            switch (pw_mode) {
            case -1: {
                // Each eight-output tile stores 32 input channels at a time.
                const int c_block = c / 32 * 32;
                const int block_width = std::min(32, C - c_block);
                const size_t offset = size_t(d / 8) * 8 * C + c_block * 8
                                    + (d % 8) * block_width + c % 32;
                pw[offset] = value;
                break;
            }
            case 8: pw[(size_t(d / 8) * S + c) * 8 + d % 8] = value; break;
            case 16: pw[(size_t(d / 16) * S + c) * 16 + d % 16] = value; break;
            case 108: pw[(size_t(c) * (D / 8) + d / 8) * 8 + d % 8] = value; break;
            case 808: pw[(size_t(c / 8) * D + d) * 8 + c % 8] = value; break;
            case 880:
                pw[((size_t(c / 8) * (D / 8) + d / 8) * 8 + c % 8) * 8 + d % 8] = value;
                break;
            default: pw[size_t(d) * S + c] = value; break;
            }
        }
    auto* pw_bias = reinterpret_cast<float*>(base + op->pw_bias_off);
    for (int d = 0; d < D; ++d)
        pw_bias[d] = weights->pw_bias ? weights->pw_bias[d] : 0.0f;

    uint64_t body0[kBodyWords], body1[kBodyWords];
    std::memcpy(body0, packet->body[0], sizeof(body0));
    std::memcpy(body1, packet->body[1], sizeof(body1));
    patch_reg(body0, 0x0201, 0x1088, op->input.dma_addr);
    patch_reg(body0, 0x0201, 0x1110, op->weights.dma_addr);
    patch_reg(body0, 0x1001, 0x4018, op->middle.dma_addr);
    patch_reg(body0, 0x2001, 0x5020, op->weights.dma_addr + op->dw_bias_off);
    patch_reg(body1, 0x0201, 0x1088, op->middle.dma_addr);
    patch_reg(body1, 0x0201, 0x1110, op->weights.dma_addr + op->pw_off);
    patch_reg(body1, 0x1001, 0x4018, op->output.dma_addr);
    patch_reg(body1, 0x2001, 0x5020, op->weights.dma_addr + op->pw_bias_off);

    auto* cmd = static_cast<uint64_t*>(op->commands.vaddr);
    std::memset(cmd, 0, 2 * kStrideWords * sizeof(uint64_t));
    std::memcpy(cmd, body0, 127 * sizeof(uint64_t));
    std::memcpy(cmd + kStrideWords, body1, 127 * sizeof(uint64_t));
    const uint64_t next = op->commands.dma_addr + kStrideWords * sizeof(uint64_t);
    cmd[127] = E(T_PC_REG, R_PC_BASE_ADDRESS, uint32_t(next));
    cmd[128] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, (kBodyWords + 1) / 2 + 1);
    cmd[129] = E(T_VERSION, 0, 0);
    cmd[130] = E(T_PC, R_OPERATION_ENABLE, 0x1d);
    cmd[kStrideWords + 127] = E(T_NOP, 0, 0);
    cmd[kStrideWords + 128] = E(T_PC_REG, R_PC_REGISTER_AMOUNTS, 0);
    cmd[kStrideWords + 129] = E(T_VERSION, 0, 0);
    cmd[kStrideWords + 130] = E(T_PC, R_OPERATION_ENABLE, 0x1d);

    auto* task = static_cast<rknpu_task*>(op->tasks.vaddr);
    std::memset(task, 0, 2 * sizeof(rknpu_task));
    task[0].op_idx = 1;
    task[0].enable_mask = 0x1d;
    task[0].int_mask = 0x300;
    task[0].int_clear = 0x1ffff;
    task[0].regcfg_amount = uint32_t(kBodyWords);
    task[0].regcmd_addr = op->commands.dma_addr;
    task[1].op_idx = 2;
    task[1].enable_mask = 0x1d;
    task[1].int_mask = 0x300;
    task[1].int_clear = 0x1ffff;
    task[1].regcfg_amount = uint32_t(kBodyWords);
    task[1].regcmd_addr = op->commands.dma_addr +
                          kStrideWords * sizeof(uint64_t);

    op->float_out.resize(size_t(D) * W);
    op->ready =
        rk_npu_mem_sync(domain->ctx, &op->weights, RK_NPU_SYNC_TO_DEVICE) ==
            RK_NPU_OK &&
        rk_npu_mem_sync(domain->ctx, &op->commands, RK_NPU_SYNC_TO_DEVICE) ==
            RK_NPU_OK;
    if (!op->ready) {
        rk_npu_dw_sep_f16_free(op);
        return nullptr;
    }
    return op;
}

static int run_packed(rk_npu_dw_sep_f16* op, uint16_t* output) {
    if (rk_npu_mem_sync(op->domain->ctx, &op->input, RK_NPU_SYNC_TO_DEVICE) !=
        RK_NPU_OK)
        return RK_NPU_ERR_IO;
    const int rc = rknpu2_matmul_open::detail::do_submit(
        op->domain->ctx->fd, op->tasks.obj_addr, 2, 0, 6000, true);
    if (rc != RK_NPU_OK) return rc;
    if (rk_npu_mem_sync(op->domain->ctx, &op->output,
                        RK_NPU_SYNC_FROM_DEVICE) != RK_NPU_OK)
        return RK_NPU_ERR_IO;
    const auto* src = static_cast<const uint16_t*>(op->output.vaddr);
    const int D = op->cfg.channels_out;
    const int W = op->cfg.width;
    const int stride = op->packet->out_width * 8;
    for (int d = 0; d < D; ++d)
        for (int m = 0; m < W; ++m)
            output[d * W + m] =
                src[(d / 8) * stride + m * 8 + d % 8];
    return RK_NPU_OK;
}

extern "C" int rk_npu_dw_sep_f16_run_h(rk_npu_dw_sep_f16* op,
                                       const uint16_t* input, uint16_t* output) {
    if (!op || !op->ready || !input || !output) return RK_NPU_ERR_PARAM;
    auto* dst = static_cast<uint16_t*>(op->input.vaddr);
    const int C = op->cfg.channels;
    const int W = op->cfg.width;
    for (int c = 0; c < C; ++c)
        for (int m = 0; m < W; ++m)
            dst[(c / 8) * W * 8 + m * 8 + c % 8] = input[c * W + m];
    return run_packed(op, output);
}

extern "C" int rk_npu_dw_sep_f16_run(rk_npu_dw_sep_f16* op,
                                     const float* input, float* output) {
    if (!op || !op->ready || !input || !output) return RK_NPU_ERR_PARAM;
    auto* dst = static_cast<uint16_t*>(op->input.vaddr);
    const int C = op->cfg.channels;
    const int W = op->cfg.width;
    const int D = op->cfg.channels_out;
    for (int c = 0; c < C; ++c)
        for (int m = 0; m < W; ++m)
            dst[(c / 8) * W * 8 + m * 8 + c % 8] =
                float_to_half(input[c * W + m]);
    const int rc = run_packed(op, op->float_out.data());
    if (rc != RK_NPU_OK) return rc;
    for (int i = 0; i < D * W; ++i) output[i] = half_to_float(op->float_out[i]);
    return RK_NPU_OK;
}

extern "C" int rk_npu_dw_sep_f16_read_middle(rk_npu_dw_sep_f16* op, uint16_t* out,
                                            size_t capacity) {
    if (!op || !op->ready || !out) return 0;
    const size_t count = size_t(op->packet->out_width) * op->input_groups * 8;
    if (capacity < count) return 0;
    if (rk_npu_mem_sync(op->domain->ctx, &op->middle,
                        RK_NPU_SYNC_FROM_DEVICE) != RK_NPU_OK)
        return 0;
    std::memcpy(out, op->middle.vaddr, count * sizeof(uint16_t));
    return int(count);
}

extern "C" void rk_npu_dw_sep_f16_free(rk_npu_dw_sep_f16* op) {
    if (!op) return;
    if (op->domain) {
        for (auto* memory : {&op->tasks, &op->commands, &op->output,
                             &op->middle, &op->weights, &op->input})
            if (memory->handle) rk_npu_mem_free(op->domain->ctx, memory);
    }
    delete op;
}
