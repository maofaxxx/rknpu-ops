#include <stdint.h>
#include <string.h>

#include "drv_rknpu.h"
#include "rk_utility.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_cna_weight_pack.h"

enum { H = 8, W = 4, IC = 32, OC = 64, INPUT = H * W * IC, OUTPUT = H * W * OC };
#define DSP_DDR __attribute__((section(".ddr.data"), aligned(64)))
#define DSP_DTCM __attribute__((section(".dram0.data"), aligned(64)))
static uint16_t input[INPUT] DSP_DDR;
static uint16_t output[OUTPUT] DSP_DDR;
static uint16_t weights[IC * OC];
static uint8_t packed[IC * OC * sizeof(uint16_t) + OC * sizeof(float)] DSP_DTCM;
static uint64_t programs[2][RK2118_CNA_CONV1X1_COMMAND_CAPACITY / sizeof(uint64_t)] DSP_DTCM;

static uint32_t bus_address(const void *buffer)
{
    return rk_local_addr_to_pub_addr((uintptr_t)buffer, rk_core_id());
}

int main(void)
{
    HAL_DBG("CNA_SMOKE boot standalone\n");
    for (size_t oc = 0; oc < OC; ++oc)
        weights[oc * IC + oc % IC] = 0x3c00;
    if (rk2118_cna_pack_conv1x1_weights(packed, sizeof(packed), weights, NULL, IC, OC))
        return 1;
    if (rknpu_device_init() != HAL_OK)
        return 2;

    unsigned failures = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        const unsigned height = pass ? 8 : 4;
        const unsigned input_count = height * W * IC;
        const unsigned output_count = height * W * OC;
        uint16_t expected = pass ? 0x4000 : 0x3c00;
        for (size_t i = 0; i < input_count; ++i)
            input[i] = expected;
        memset(output, 0x5a, sizeof(output));
        memset(programs[pass], 0, sizeof(programs[pass]));
        uint32_t base = bus_address(programs[pass]);
        if (rk2118_cna_build_conv1x1(programs[pass], sizeof(programs[pass]) / sizeof(uint64_t),
                                    height, W, IC, OC, base, bus_address(input),
                                    bus_address(packed), bus_address(output)))
            return 3;
        struct HAL_RKNPU_TASK task = {
            .opIdx = 1, .enableMask = 0x19, .intMask = 0x300, .intClear = 0x1ffff,
            .regcfgAmount = RK2118_CNA_CONV1X1_REGS, .regcmdAddr = base,
        };
        rknpu_device_flush_cache(input, sizeof(input));
        rknpu_device_flush_cache(output, sizeof(output));
        rknpu_device_flush_cache(packed, sizeof(packed));
        rknpu_device_flush_cache(programs[pass], sizeof(programs[pass]));
        int ret = rknpu_direct_submit_task_array(&task, 1);
        rknpu_device_invalidate_cache(output, sizeof(output));
        unsigned matches = 0;
        for (size_t i = 0; i < output_count; ++i)
            matches += output[i] == expected;
        HAL_DBG("CNA_SMOKE shape=%ux4 cmd=%08x ret=%d matches=%u/%u first=%04x expected=%04x\n",
                height, base, ret, matches, output_count, output[0], expected);
        if (ret != HAL_OK || matches != output_count)
            failures++;
    }

    HAL_DBG("CNA_SMOKE finished failures=%u\n", failures);
    return failures ? 4 : 0;
}
