/* The fixture header is generated from the source ONNX models and inputs. */
#include "rk2118_onnx_fixtures.h"
#include "hal_base.h"

#include <math.h>

static float output[large_rows * large_outputs]
    __attribute__((section(".ddr.data"), aligned(64)));

static int check(const char *name, const rk2118_layer *layers, size_t count,
                 size_t max_rows, size_t batch, size_t height, size_t width,
                 const uint16_t *input, size_t input_elements,
                 const float *reference, size_t output_rows, size_t outputs)
{
    rk2118_model *model = rk2118_model_create(layers, count, max_rows,
                                              rk2118_dsp_submit, 0);
    if (!model)
        return -1;
    size_t out_height = 0, out_width = 0;
    int status = rk2118_model_run_conv(model, batch, height, width, input,
                                       input_elements, output,
                                       output_rows * outputs,
                                       &out_height, &out_width);
    rk2118_model_destroy(model);
    if (status)
        return status;

    size_t matches = 0;
    float max_abs = 0.0f;
    size_t elements = output_rows * outputs;
    for (size_t i = 0; i < elements; ++i) {
        float error = fabsf(output[i] - reference[i]);
        matches += error <= 0.003f + 0.003f * fabsf(reference[i]);
        if (error > max_abs)
            max_abs = error;
    }
    HAL_DBG("CNA_ONNX %s %ux%u matches=%u/%u max_abs=%f\n",
            name, (unsigned)out_height, (unsigned)out_width, (unsigned)matches,
            (unsigned)elements, (double)max_abs);
    return matches != elements;
}

int main(void)
{
    HAL_DBG("CNA_ONNX boot standalone\n");
    int status = rk2118_dsp_init();
    if (status) {
        HAL_DBG("CNA_ONNX init failed=%d\n", status);
        return 1;
    }
    int s = check("small", small_layers, small_layer_count, small_rows,
                  small_batch, small_height, small_width,
                  small_input, small_input_rows * small_inputs,
                  small_reference, small_output_rows, small_outputs);
    int l = check("large", large_layers, large_layer_count, large_rows,
                  large_batch, large_height, large_width,
                  large_input, large_input_rows * large_inputs,
                  large_reference, large_output_rows, large_outputs);
    HAL_DBG("CNA_ONNX DONE small=%d large=%d\n", s, l);
    return s || l;
}
