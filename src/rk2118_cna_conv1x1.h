#ifndef RK2118_CNA_CONV1X1_H
#define RK2118_CNA_CONV1X1_H

#include <stddef.h>
#include <stdint.h>

enum {
    RK2118_CNA_CONV1X1_REGS = 99,
    RK2118_CNA_CONV1X1_WORDS = RK2118_CNA_CONV1X1_REGS + 4,
    RK2118_CNA_CONV1X1_LINK = 0x340,
    RK2118_CNA_CONV1X1_COMMAND_CAPACITY = 0x800
};

static inline uint64_t rk2118_cna_reg(uint16_t tag, uint16_t reg, uint32_t value)
{
    return ((uint64_t)tag << 48) | ((uint64_t)value << 16) | reg;
}

/* Single-task FP16 profile. Only the hardware-validated geometry is accepted. */
static inline int rk2118_cna_build_conv1x1(
    uint64_t *commands, size_t capacity, unsigned height, unsigned width,
    unsigned input_channels, unsigned output_channels, uint32_t dma_base,
    uint32_t input, uint32_t weights, uint32_t output)
{
    if (!commands || capacity < RK2118_CNA_CONV1X1_WORDS ||
        !((width == 4 && (height == 4 || height == 8 || height == 16 || height == 32)) ||
          (width == 8 && height == 8)) || input_channels != 32 || output_channels != 64)
        return -1;

    const uint32_t tile = ((height - 1) << 16) | (width - 1);
    const uint32_t pixels = height * width;
    /* The validated FP16 profiles encode the input stride using tile height. */
    const uint32_t input_stride = height;
    const uint32_t output_last = output_channels - 1;
    const uint32_t input_last = input_channels - 1;
    const uint32_t weight_bytes = input_channels * output_channels * sizeof(uint16_t);
    const uint32_t output_channels_pair = (output_last << 16) | output_last;
    size_t n = 0;
#define EMIT(tag, reg, value) (commands[n++] = rk2118_cna_reg(tag, reg, value))
#define CNA(reg, value) EMIT(0x0201, reg, value)
#define DPU(reg, value) EMIT(0x1001, reg, value)
#define RDMA(reg, value) EMIT(0x2001, reg, value)

    CNA(0x1004, 0x0e);
    CNA(0x102c, pixels << 16);
    DPU(0x4004, 0x0e);
    RDMA(0x5004, 0x0e);

    CNA(0x100c, 0x11);
    CNA(0x1010, weight_bytes);
    CNA(0x1014, output_channels);
    CNA(0x1018, output_last);
    CNA(0x101c, tile);
    CNA(0x1020, (output_last << 16) | input_last);
    CNA(0x1024, (output_channels << 16) | (height - 1));
    CNA(0x1028, 0x80400000 | (pixels - 1));
    CNA(0x102c, pixels << 16);
    CNA(0x1030, 0x10000000);
    CNA(0x1034, input - dma_base);
    CNA(0x1038, weights - dma_base);
    CNA(0x103c, 0x20000000 | (pixels - 1));
    CNA(0x1040, 0x000108c0);
    CNA(0x1044, 0x02000808);
    CNA(0x1048, 0x0a);
    CNA(0x104c, (input_stride << 16) | pixels);
    CNA(0x1070, 0);
    CNA(0x1074, 0);
    CNA(0x1078, 0);
    CNA(0x107c, tile);
    CNA(0x1080, input_last);
    CNA(0x1084, 0);
    CNA(0x1088, 0);
    CNA(0x108c, ((pixels - 1) << 16) | (pixels - 1));
    CNA(0x1090, input_stride);
    CNA(0x1094, pixels);
    CNA(0x1184, 0);

    DPU(0x400c, 0x1134);
    DPU(0x4010, output - dma_base);
    DPU(0x4014, pixels);
    DPU(0x4018, tile);
    DPU(0x401c, output_channels_pair);
    DPU(0x4020, 0x33001111);
    DPU(0x4024, 0);
    DPU(0x4028, pixels);
    DPU(0x402c, 0);
    DPU(0x4030, 0x00020062);
    DPU(0x4034, 0);
    DPU(0x4038, 0x00040000);
    for (uint16_t reg = 0x403c; reg <= 0x4048; reg += 4)
        DPU(reg, reg & 4 ? 0x80000000 : 0x7fffffff);
    DPU(0x404c, 0x0002489c);
    for (uint16_t reg = 0x4050; reg <= 0x4058; reg += 4)
        DPU(reg, 0);
    for (uint16_t reg = 0x405c; reg <= 0x4068; reg += 4)
        DPU(reg, reg & 4 ? 0x80000000 : 0x7fffffff);
    DPU(0x406c, pixels);
    DPU(0x4070, pixels);
    DPU(0x4074, 0x003000ff);
    DPU(0x4078, 0);
    DPU(0x407c, tile);
    for (uint16_t reg = 0x4100; reg <= 0x4120; reg += 4)
        DPU(reg, 0);
    DPU(0x4130, 0);
    for (uint16_t reg = 0x4140; reg <= 0x4154; reg += 4)
        DPU(reg, 0);
    DPU(0x4160, 0);
    DPU(0x4170, 0);
    DPU(0x4174, 0);
    for (uint16_t reg = 0x4184; reg <= 0x4194; reg += 4)
        DPU(reg, 0);

    RDMA(0x500c, tile);
    RDMA(0x5010, tile);
    RDMA(0x5014, output_last);
    RDMA(0x5018, 0);
    RDMA(0x501c, 0);
    RDMA(0x5020, 0);
    RDMA(0x5034, 0x3000000e);
    RDMA(0x5038, weights + weight_bytes - dma_base);
    RDMA(0x5040, 0x20);
    RDMA(0x5044, 0x01000018);
    RDMA(0x504c, 0);
    RDMA(0x506c, 0);
    RDMA(0x5078, 0);
    RDMA(0x507c, 0);

    EMIT(0x0101, 0x0010, RK2118_CNA_CONV1X1_LINK);
    EMIT(0x0101, 0x0014, 0x48);
    EMIT(0x0041, 0x0000, 0);
    EMIT(0x0081, 0x0008, 0x19);

#undef RDMA
#undef DPU
#undef CNA
#undef EMIT
    return n == RK2118_CNA_CONV1X1_WORDS ? 0 : -1;
}

#endif
