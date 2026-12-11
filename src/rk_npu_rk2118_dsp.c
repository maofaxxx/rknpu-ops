#include "rk_npu_rk2118.h"
#include "rk2118_cna_conv1x1.h"

#include "drv_rknpu.h"
#include "rk_utility.h"
#include <string.h>

/* The DSP platform owns one hardware queue and its DMA-visible staging. */
enum {
    TILE_WIDTH = 4,
    TILE_HEIGHT = RK2118_LINEAR_TILE_ROWS / TILE_WIDTH,
    INPUT_ELEMENTS = RK2118_LINEAR_TILE_ROWS * RK2118_LINEAR_TILE_INPUTS,
    OUTPUT_ELEMENTS = RK2118_LINEAR_TILE_ROWS * RK2118_LINEAR_TILE_OUTPUTS
};
#define DDR_BUFFER __attribute__((section(".ddr.data"), aligned(64)))
#define DTCM_BUFFER __attribute__((section(".dram0.data"), aligned(64)))

static uint16_t input[INPUT_ELEMENTS] DDR_BUFFER;
static uint16_t output[OUTPUT_ELEMENTS] DDR_BUFFER;
static uint8_t weights[RK2118_LINEAR_PACKED_BYTES] DTCM_BUFFER;
static uint64_t commands[RK2118_CNA_CONV1X1_COMMAND_CAPACITY / sizeof(uint64_t)] DTCM_BUFFER;

static uint32_t dma(const void *ptr)
{
    return rk_local_addr_to_pub_addr((uintptr_t)ptr, rk_core_id());
}

int rk2118_dsp_init(void)
{
    return rknpu_device_init();
}

int rk2118_dsp_submit(void *device, const uint16_t *tile_input,
                      const void *packed_weights, uint16_t *tile_output)
{
    (void)device;
    memcpy(input, tile_input, sizeof(input));
    memcpy(weights, packed_weights, sizeof(weights));
    memset(commands, 0, sizeof(commands));
    uint32_t base = dma(commands);
    if (rk2118_cna_build_conv1x1(commands, sizeof(commands) / sizeof(*commands),
                                TILE_HEIGHT, TILE_WIDTH, RK2118_LINEAR_TILE_INPUTS,
                                RK2118_LINEAR_TILE_OUTPUTS, base, dma(input),
                                dma(weights), dma(output)))
        return -1;
    struct HAL_RKNPU_TASK task = {
        .opIdx = 1,
        .enableMask = 0x19,
        .intMask = 0x300,
        .intClear = 0x1ffff,
        .regcfgAmount = RK2118_CNA_CONV1X1_REGS,
        .regcmdAddr = base,
    };
    rknpu_device_flush_cache(input, sizeof(input));
    rknpu_device_flush_cache(weights, sizeof(weights));
    rknpu_device_flush_cache(commands, sizeof(commands));
    int status = rknpu_direct_submit_task_array(&task, 1);
    if (status)
        return status;
    rknpu_device_invalidate_cache(output, sizeof(output));
    memcpy(tile_output, output, sizeof(output));
    return 0;
}
