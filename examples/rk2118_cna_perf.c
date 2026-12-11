#include "rk2118_perf_models.h"
#include "hal_base.h"

#include <stdint.h>
#include <string.h>

#define DDR_BUFFER __attribute__((section(".ddr.data"), aligned(64)))

static uint16_t input[large_conv_input_rows * large_conv_inputs] DDR_BUFFER;
static float output[large_conv_output_rows * large_conv_outputs] DDR_BUFFER;

static int bench(const char *name, const rk2118_layer *layers, size_t count,
                 size_t max_rows, size_t batch, size_t height, size_t width,
                 size_t input_elements, size_t output_elements, unsigned iterations)
{
    rk2118_model *model = rk2118_model_create(layers, count, max_rows,
                                              rk2118_dsp_submit, 0);
    if (!model)
        return -1;
    for (size_t i = 0; i < input_elements; ++i)
        input[i] = 0x3c00;

    size_t out_h = 0, out_w = 0;
    int status = rk2118_model_run_conv(model, batch, height, width, input,
                                       input_elements, output, output_elements,
                                       &out_h, &out_w);
    if (status) {
        rk2118_model_destroy(model);
        return status;
    }

    uint32_t start = HAL_GetTick();
    for (unsigned i = 0; i < iterations; ++i) {
        status = rk2118_model_run_conv(model, batch, height, width, input,
                                       input_elements, output, output_elements,
                                       &out_h, &out_w);
        if (status)
            break;
    }
    uint32_t elapsed = HAL_GetTick() - start;
    rk2118_model_destroy(model);
    HAL_DBG("C_BENCH %s iters=%u total_ms=%u avg_us=%u out=%ux%u\n",
            name, iterations, (unsigned)elapsed,
            (unsigned)(elapsed * 1000 / iterations),
            (unsigned)out_h, (unsigned)out_w);
    return status;
}

int main(void)
{
    HAL_DBG("C_BENCH boot standalone\n");
    int status = rk2118_dsp_init();
    if (status) {
        HAL_DBG("C_BENCH init=%d\n", status);
        return 1;
    }
    int small = bench("small_1x1", small_conv_layers, small_conv_layer_count,
                      small_conv_rows, small_conv_batch, small_conv_height,
                      small_conv_width, small_conv_input_rows * small_conv_inputs,
                      small_conv_output_rows * small_conv_outputs, 1000);
    int large = bench("large_1x1", large_conv_layers, large_conv_layer_count,
                      large_conv_rows, large_conv_batch, large_conv_height,
                      large_conv_width, large_conv_input_rows * large_conv_inputs,
                      large_conv_output_rows * large_conv_outputs, 20);
    HAL_DBG("C_BENCH DONE small=%d large=%d\n", small, large);
    return small || large;
}
