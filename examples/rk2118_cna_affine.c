#include <stdint.h>
#include <string.h>

#include "drv_rknpu.h"
#include "rk_utility.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_cna_weight_pack.h"

enum { IC = 32, OC = 64, WIDTH = 4, PIXELS = 32, REPEATS = 64 };
#define DDR __attribute__((section(".ddr.data"), aligned(64)))
#define DTCM __attribute__((section(".dram0.data"), aligned(64)))

static uint16_t input[PIXELS * IC] DDR;
static uint16_t output[PIXELS * OC] DDR;
static uint16_t filter[IC * OC];
static uint8_t packed[OC * (IC * sizeof(uint16_t) + sizeof(float))] DTCM;
static uint64_t program[RK2118_CNA_CONV1X1_COMMAND_CAPACITY / sizeof(uint64_t)] DTCM;

static uint32_t bus(const void *ptr)
{
    return rk_local_addr_to_pub_addr((uintptr_t)ptr, rk_core_id());
}

static unsigned index_c2(unsigned pixel, unsigned channel, unsigned pixels)
{
    return ((channel / 4) * pixels + pixel) * 4 + channel % 4;
}

/* Exact FP16 fixture: scale=2, original bias=1, affine offset=-1.
 * Folded output is 2*x+1. The last input lane carries FP16 1, so the
 * convolution applies the folded bias inside CNA, without a DSP epilogue. */
static int run_case(unsigned height)
{
    const unsigned pixels = height * WIDTH;
    for (unsigned p = 0; p < pixels; ++p) {
        for (unsigned c = 0; c < 16; ++c)
            input[index_c2(p, c, pixels)] = (p + c) % 2 ? 0xbc00 : 0x3c00;
        input[index_c2(p, IC - 1, pixels)] = 0x3c00;
    }
    memset(output, 0xa5, sizeof(output));
    const uint32_t base = bus(program);
    if (rk2118_cna_build_conv1x1(program, sizeof(program) / sizeof(*program),
                                height, WIDTH, IC, OC, base,
                                bus(input), bus(packed), bus(output)))
        return -1;
    struct HAL_RKNPU_TASK task = {
        .opIdx = 1, .enableMask = 0x19, .intMask = 0x300, .intClear = 0x1ffff,
        .regcfgAmount = RK2118_CNA_CONV1X1_REGS, .regcmdAddr = base,
    };
    rknpu_device_flush_cache(input, sizeof(input));
    rknpu_device_flush_cache(output, sizeof(output));
    rknpu_device_flush_cache(program, sizeof(program));
    const uint32_t start = HAL_GetTick();
    const unsigned jobs = REPEATS * PIXELS / pixels;
    for (unsigned i = 0; i < jobs; ++i) {
        int rc = rknpu_direct_submit_task_array(&task, 1);
        if (rc) {
            HAL_DBG("CNA_AFFINE height=%u job=%u submit=%d\n", height, i, rc);
            return rc;
        }
    }
    const uint32_t elapsed = HAL_GetTick() - start;
    rknpu_device_invalidate_cache(output, sizeof(output));
    unsigned errors = 0;
    for (unsigned p = 0; p < pixels; ++p)
        for (unsigned c = 0; c < OC; ++c) {
            const uint16_t expected = (p + c) % 2 ? 0xbc00 : 0x4200;
            errors += output[index_c2(p, c, pixels)] != expected;
        }
    HAL_DBG("CNA_AFFINE tile=%ux4 jobs=%u ms=%u checked=%u errors=%u\n",
            height, jobs, elapsed, pixels * OC, errors);
    return errors ? -1 : 0;
}

int main(void)
{
    if (rknpu_device_init())
        return -1;
    for (unsigned c = 0; c < OC; ++c) {
        filter[c * IC + c % 16] = 0x4000;
        filter[c * IC + IC - 1] = 0x3c00;
    }
    if (rk2118_cna_pack_conv1x1_weights(packed, sizeof(packed), filter, NULL, IC, OC))
        return -1;
    rknpu_device_flush_cache(packed, sizeof(packed));
    int small = run_case(4);
    int large = run_case(8);
    return small ? small : large;
}
