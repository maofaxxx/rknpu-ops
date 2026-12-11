#include "rk_npu_rk2118.h"
#include "hal_base.h"

enum { ROWS = 17, IN = 33, HIDDEN = 65, OUT = 7 };
static uint16_t first[HIDDEN * IN], second[OUT * HIDDEN];
static uint16_t input[ROWS * IN];
static float output[ROWS * OUT], bias[OUT];

int main(void)
{
    HAL_DBG("CNA_MODEL boot standalone\n");
    for (unsigned i = 0; i < HIDDEN; ++i)
        first[i * IN + i % IN] = 0x3c00;
    for (unsigned o = 0; o < OUT; ++o) {
        second[o * HIDDEN + 64 - o] = 0x3c00;
        bias[o] = -(float)o;
    }
    const rk2118_layer layers[] = {
        {.input_channels = IN, .output_channels = HIDDEN, .weights = first,
         .bias = 0, .activation = RK2118_ACT_RELU},
        {.input_channels = HIDDEN, .output_channels = OUT, .weights = second,
         .bias = bias, .activation = RK2118_ACT_NONE}
    };
    int status = rk2118_dsp_init();
    if (status) {
        HAL_DBG("CNA_MODEL init=%d\n", status);
        return 1;
    }
    rk2118_model *model = rk2118_model_create(layers, 2, ROWS, rk2118_dsp_submit, 0);
    if (!model) {
        HAL_DBG("CNA_MODEL create failed\n");
        return 2;
    }
    unsigned matches = 0;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned row = 0; row < ROWS; ++row)
            for (unsigned i = 0; i < IN; ++i)
                input[row * IN + i] = ((row + i + pass) & 1) ? 0xc000 : 0x4000;
        status = rk2118_model_run(model, ROWS, input, ROWS * IN, output, ROWS * OUT);
        if (status) {
            HAL_DBG("CNA_MODEL run=%d pass=%u\n", status, pass);
            rk2118_model_destroy(model);
            return 3;
        }
        for (unsigned row = 0; row < ROWS; ++row)
            for (unsigned o = 0; o < OUT; ++o) {
                unsigned channel = (64 - o) % IN;
                float expected = ((row + channel + pass) & 1) ? 0 : 2;
                matches += output[row * OUT + o] == expected - (float)o;
            }
    }
    rk2118_model_destroy(model);
    HAL_DBG("CNA_MODEL matches=%u/%u result=%s\n", matches, 2 * ROWS * OUT,
            matches == 2 * ROWS * OUT ? "PASS" : "FAIL");
    return matches == 2 * ROWS * OUT ? 0 : 4;
}
