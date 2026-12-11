#include <math.h>
#include <stdint.h>

#include "drv_rknpu.h"
#include "rk2118_fp16.h"
#include "rk_utility.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_cna_weight_pack.h"
#include "rk2118_decoder_conv_fixture.h"

enum { IC = 32, OC = 64, USED_OC = 16, PIXELS = 1536 };
#define DDR __attribute__((section(".ddr.data"), aligned(64)))
#define DTCM __attribute__((section(".dram0.data"), aligned(64)))

/* Each descriptor targets its final FP16 tile in DDR. No output copy or
 * layout conversion is needed between hardware tasks. */
static uint16_t output[PIXELS * OC] DDR;
static uint8_t packed[OC * (IC * sizeof(uint16_t) + sizeof(float))] DTCM;
static uint64_t program[RK2118_CNA_CONV1X1_COMMAND_CAPACITY / sizeof(uint64_t)] DTCM;

static uint32_t bus(const void *ptr)
{
    return rk_local_addr_to_pub_addr((uintptr_t)ptr, rk_core_id());
}

static int run_conv(unsigned pixels, const uint16_t *input)
{
    const uint32_t base = bus(program);
    struct HAL_RKNPU_TASK task = {
        .opIdx = 1, .enableMask = 0x19, .intMask = 0x300, .intClear = 0x1ffff,
        .regcfgAmount = RK2118_CNA_CONV1X1_REGS, .regcmdAddr = base,
    };
    rknpu_device_flush_cache((void *)input, PIXELS * IC * sizeof(*input));
    rknpu_device_flush_cache(output, sizeof(output));
    const uint32_t start = HAL_GetTick();
    for (unsigned p = 0; p < PIXELS; p += pixels) {
        if (rk2118_cna_build_conv1x1(program, sizeof(program) / sizeof(*program),
                                    pixels / 4, 4, IC, OC, base,
                                    bus(input + p * IC), bus(packed), bus(output + p * OC)))
            return -1;
        rknpu_device_flush_cache(program, sizeof(program));
        int rc = rknpu_direct_submit_task_array(&task, 1);
        if (rc) {
            HAL_DBG("DEC_CONV pixels=%u tile=%u submit=%d\n", pixels, p / pixels, rc);
            return rc;
        }
    }
    const uint32_t elapsed = HAL_GetTick() - start;
    rknpu_device_invalidate_cache(output, sizeof(output));

    float max_error = 0, square_error = 0;
    for (unsigned p = 0; p < PIXELS; p += pixels)
        for (unsigned i = 0; i < pixels; ++i)
            for (unsigned c = 0; c < USED_OC; ++c) {
                unsigned index = p * OC + ((c / 4) * pixels + i) * 4 + c % 4;
                float actual = rk2118_half_to_float(output[index]);
                float reference = rk2118_half_to_float(decoder_reference[(p + i) * USED_OC + c]);
                float error = fabsf(actual - reference);
                if (!isfinite(error))
                    return -1;
                if (error > max_error)
                    max_error = error;
                square_error += error * error;
            }
    const float rmse = sqrtf(square_error / (PIXELS * USED_OC));
    const int pass = max_error <= 0.002f && rmse <= 0.0005f;
    HAL_DBG("DEC_CONV tile=%ux4 jobs=%u ms=%u max_abs=%f rmse=%f result=%s\n",
            pixels / 4, PIXELS / pixels, elapsed, (double)max_error, (double)rmse,
            pass ? "PASS" : "FAIL");
    return pass ? 0 : -1;
}

int main(void)
{
    if (rknpu_device_init())
        return 1;
    if (rk2118_cna_pack_conv1x1_weights(packed, sizeof(packed), decoder_kernel, NULL, IC, OC))
        return 1;
    rknpu_device_flush_cache(packed, sizeof(packed));
    int small = run_conv(16, decoder_input_16);
    int large = run_conv(32, decoder_input_32);
    return small || large;
}
