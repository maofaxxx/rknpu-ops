#include <stdint.h>
#include <string.h>

#include "drv_rknpu.h"
#include "float16.h"
#include "rk_utility.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_cna_weight_pack.h"

enum { TILE_H = 4, TILE_W = 4, P = TILE_H * TILE_W, IC = 32, OC = 64, C2 = 4 };

#define DSP_DDR __attribute__((section(".ddr.data"), aligned(64)))
#define DSP_DTCM __attribute__((section(".dram0.data"), aligned(64)))
static uint16_t input[P * IC] DSP_DDR;
static float16 output[P * OC] DSP_DDR;
static uint16_t weights[IC * OC];
static uint8_t packed[IC * OC * sizeof(uint16_t) + OC * sizeof(float)] DSP_DTCM;
static uint64_t program[RK2118_CNA_CONV1X1_COMMAND_CAPACITY / sizeof(uint64_t)] DSP_DTCM;
static float accum[P * OC];

static uint32_t bus_address(const void *buffer)
{
    return rk_local_addr_to_pub_addr((uintptr_t)buffer, rk_core_id());
}

/* Exact +/-1 operands make the reference insensitive to roundoff. */
static int operand(unsigned a, unsigned b, uint32_t salt)
{
    uint32_t x = (a + 1) * UINT32_C(0x9e3779b1) ^
                 (b + 1) * UINT32_C(0x85ebca6b) ^ salt;
    x ^= x >> 15;
    x *= UINT32_C(0x27d4eb2d);
    return (x >> 31) ? 1 : -1;
}

static uint16_t fp16_sign(int value)
{
    return value > 0 ? 0x3c00 : 0xbc00;
}

static unsigned native_index(unsigned channel, unsigned pixel)
{
    return ((channel / C2) * P + pixel) * C2 + channel % C2;
}

static int run_case(unsigned in_channels, unsigned out_channels, unsigned height, unsigned width)
{
    const unsigned pixels = height * width;
    unsigned matches = 0;
    unsigned jobs = 0;
    unsigned max_error = 0;
    uint32_t start = HAL_GetTick();

    for (unsigned out0 = 0; out0 < out_channels; out0 += OC) {
        for (unsigned pixel0 = 0; pixel0 < pixels; pixel0 += P) {
            memset(accum, 0, sizeof(accum));
            for (unsigned in0 = 0; in0 < in_channels; in0 += IC) {
                for (unsigned ic = 0; ic < IC; ++ic)
                    for (unsigned pixel = 0; pixel < P; ++pixel)
                        input[native_index(ic, pixel)] =
                            fp16_sign(operand(in0 + ic, pixel0 + pixel, 0x31415926));
                for (unsigned oc = 0; oc < OC; ++oc)
                    for (unsigned ic = 0; ic < IC; ++ic)
                        weights[oc * IC + ic] =
                            fp16_sign(operand(out0 + oc, in0 + ic, 0x27182818));
                if (rk2118_cna_pack_conv1x1_weights(packed, sizeof(packed), weights, NULL, IC, OC))
                    return 1;

                memset(output, 0x5a, sizeof(output));
                memset(program, 0, sizeof(program));
                uint32_t base = bus_address(program);
                if (rk2118_cna_build_conv1x1(program, sizeof(program) / sizeof(*program),
                                            TILE_H, TILE_W, IC, OC, base,
                                            bus_address(input), bus_address(packed),
                                            bus_address(output)))
                    return 2;
                struct HAL_RKNPU_TASK task = {
                    .opIdx = 1, .enableMask = 0x19, .intMask = 0x300, .intClear = 0x1ffff,
                    .regcfgAmount = RK2118_CNA_CONV1X1_REGS, .regcmdAddr = base,
                };
                rknpu_device_flush_cache(input, sizeof(input));
                rknpu_device_flush_cache(output, sizeof(output));
                rknpu_device_flush_cache(packed, sizeof(packed));
                rknpu_device_flush_cache(program, sizeof(program));
                int ret = rknpu_direct_submit_task_array(&task, 1);
                if (ret != HAL_OK) {
                    HAL_DBG("CNA_TILED submit failed job=%u ret=%d\n", jobs, ret);
                    return 3;
                }
                rknpu_device_invalidate_cache(output, sizeof(output));
                ++jobs;
                for (unsigned oc = 0; oc < OC; ++oc)
                    for (unsigned pixel = 0; pixel < P; ++pixel)
                        accum[oc * P + pixel] += fp16_to_fp32(output[native_index(oc, pixel)]);
            }
            for (unsigned oc = 0; oc < OC; ++oc) {
                for (unsigned pixel = 0; pixel < P; ++pixel) {
                    int expected = 0;
                    for (unsigned ic = 0; ic < in_channels; ++ic)
                        expected += operand(ic, pixel0 + pixel, 0x31415926) *
                                    operand(out0 + oc, ic, 0x27182818);
                    float actual = accum[oc * P + pixel];
                    if (actual == expected) {
                        ++matches;
                    } else {
                        float error = actual > expected ? actual - expected : expected - actual;
                        if (error > max_error && error < 65536.0f)
                            max_error = (unsigned)error;
                    }
                }
            }
        }
    }

    HAL_DBG("CNA_TILED shape=%u->%u %ux%u jobs=%u matches=%u/%u max_abs=%u ms=%u\n",
            in_channels, out_channels, height, width, jobs, matches, pixels * out_channels,
            max_error, (unsigned)(HAL_GetTick() - start));
    return matches == pixels * out_channels ? 0 : 4;
}

int main(void)
{
    HAL_DBG("CNA_TILED boot standalone\n");
    if (rknpu_device_init() != HAL_OK)
        return 1;
    int small = run_case(32, 64, 4, 4);
    int large = run_case(256, 256, 16, 16);
    HAL_DBG("CNA_TILED finished small=%d large=%d\n", small, large);
    return small || large;
}
