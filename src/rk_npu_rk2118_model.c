#include "rk_npu_rk2118.h"

#include <stdlib.h>
#include <string.h>

struct model_layer {
    rk2118_layer_kind kind;
    rk2118_linear *linear;
    rk2118_conv2d *conv;
    size_t inputs, outputs;
    rk2118_activation activation;
};

struct rk2118_model {
    struct model_layer *layers;
    size_t count, max_rows, inputs, outputs;
    uint16_t *activation;
    float *scratch;
    rk2118_linear_submit submit;
    void *device;
};

static uint32_t round_even(uint32_t value, unsigned shift)
{
    uint32_t half = UINT32_C(1) << (shift - 1);
    return (value + half - 1 + ((value >> shift) & 1)) >> shift;
}

static uint16_t to_half(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000);
    unsigned exponent = (bits >> 23) & 255;
    uint32_t fraction = bits & 0x7fffff;
    if (exponent == 255)
        return sign | (fraction ? 0x7e00 : 0x7c00);
    if (exponent > 142)
        return sign | 0x7c00;
    if (exponent >= 113)
        return (uint16_t)(sign | (((exponent - 112) << 10) + round_even(fraction, 13)));
    if (exponent < 102)
        return sign;
    return (uint16_t)(sign | round_even(fraction | 0x800000, 126 - exponent));
}

void rk2118_model_destroy(rk2118_model *model)
{
    if (!model)
        return;
    for (size_t i = 0; i < model->count; ++i) {
        rk2118_linear_destroy(model->layers[i].linear);
        rk2118_conv2d_destroy(model->layers[i].conv);
    }
    free(model->layers);
    free(model->activation);
    free(model->scratch);
    free(model);
}

rk2118_model *rk2118_model_create(const rk2118_layer *layers, size_t count,
                                 size_t max_rows, rk2118_linear_submit submit,
                                 void *device)
{
    if (!layers || !count || !max_rows || !submit || count > SIZE_MAX / sizeof(struct model_layer))
        return NULL;
    size_t intermediate = 0;
    for (size_t i = 0; i < count; ++i) {
        const rk2118_layer *layer = &layers[i];
        if (!layer->weights || !layer->input_channels || !layer->output_channels ||
            (i && layers[i - 1].output_channels != layer->input_channels) ||
            (layer->activation != RK2118_ACT_NONE && layer->activation != RK2118_ACT_RELU) ||
            (layer->kind != RK2118_LAYER_LINEAR && layer->kind != RK2118_LAYER_CONV2D))
            return NULL;
        if (layer->kind == RK2118_LAYER_CONV2D &&
            (!layer->kernel_h || !layer->kernel_w || !layer->stride_h ||
             !layer->stride_w || !layer->dilation_h || !layer->dilation_w ||
             !layer->groups))
            return NULL;
        if (i + 1 < count && layer->output_channels > intermediate)
            intermediate = layer->output_channels;
    }
    if (max_rows > SIZE_MAX / sizeof(float) / layers[count - 1].output_channels ||
        max_rows > SIZE_MAX / sizeof(uint16_t) / layers[0].input_channels ||
        (intermediate && max_rows > SIZE_MAX / sizeof(float) / intermediate))
        return NULL;

    rk2118_model *model = calloc(1, sizeof(*model));
    if (!model)
        return NULL;
    model->layers = calloc(count, sizeof(*model->layers));
    if (!model->layers)
        goto fail;
    model->count = count;
    model->max_rows = max_rows;
    model->inputs = layers[0].input_channels;
    model->outputs = layers[count - 1].output_channels;
    model->submit = submit;
    model->device = device;
    if (intermediate) {
        model->activation = malloc(max_rows * intermediate * sizeof(*model->activation));
        model->scratch = malloc(max_rows * intermediate * sizeof(*model->scratch));
        if (!model->activation || !model->scratch)
            goto fail;
    }
    for (size_t i = 0; i < count; ++i) {
        const rk2118_layer *layer = &layers[i];
        model->layers[i].kind = layer->kind;
        model->layers[i].inputs = layer->input_channels;
        model->layers[i].outputs = layer->output_channels;
        model->layers[i].activation = layer->activation;
        if (layer->kind == RK2118_LAYER_CONV2D) {
            rk2118_conv2d_desc desc = {
                .input_channels = layer->input_channels,
                .output_channels = layer->output_channels,
                .kernel_h = layer->kernel_h,
                .kernel_w = layer->kernel_w,
                .stride_h = layer->stride_h,
                .stride_w = layer->stride_w,
                .dilation_h = layer->dilation_h,
                .dilation_w = layer->dilation_w,
                .pad_top = layer->pad_top,
                .pad_left = layer->pad_left,
                .pad_bottom = layer->pad_bottom,
                .pad_right = layer->pad_right,
                .groups = layer->groups,
                .weights = layer->weights,
                .bias = layer->bias,
                .activation = RK2118_ACT_NONE
            };
            model->layers[i].conv = rk2118_conv2d_create(&desc);
            if (!model->layers[i].conv)
                goto fail;
        } else {
            model->layers[i].linear = rk2118_linear_create(layer->input_channels,
                layer->output_channels, layer->weights, layer->bias);
            if (!model->layers[i].linear)
                goto fail;
        }
    }
    return model;

fail:
    rk2118_model_destroy(model);
    return NULL;
}

int rk2118_model_run(rk2118_model *model, size_t rows, const uint16_t *input,
                     size_t input_elements, float *output, size_t output_elements)
{
    if (!model || !input || !output || !rows || rows > model->max_rows ||
        input_elements < rows * model->inputs || output_elements < rows * model->outputs)
        return -1;
    for (size_t i = 0; i < model->count; ++i)
        if (model->layers[i].kind != RK2118_LAYER_LINEAR)
            return -1;
    for (size_t i = 0; i < model->count; ++i) {
        const struct model_layer *layer = &model->layers[i];
        int last = i + 1 == model->count;
        float *values = last ? output : model->scratch;
        int result = rk2118_linear_run(layer->linear, rows, input, values,
                                       model->submit, model->device);
        if (result)
            return result;
        size_t elements = rows * layer->outputs;
        if (layer->activation == RK2118_ACT_RELU)
            for (size_t j = 0; j < elements; ++j)
                if (values[j] < 0)
                    values[j] = 0;
        if (!last) {
            for (size_t j = 0; j < elements; ++j)
                model->activation[j] = to_half(values[j]);
            input = model->activation;
        }
    }
    return 0;
}

int rk2118_model_run_conv(rk2118_model *model, size_t batch, size_t height, size_t width,
                          const uint16_t *input, size_t input_elements,
                          float *output, size_t output_elements,
                          size_t *out_height, size_t *out_width)
{
    if (!model || !batch || !height || !width || !input || !output ||
        height > SIZE_MAX / width || batch > SIZE_MAX / (height * width))
        return -1;
    size_t pixels = batch * height * width;
    if (pixels > model->max_rows || pixels > SIZE_MAX / model->inputs ||
        input_elements < pixels * model->inputs)
        return -1;

    const uint16_t *current = input;
    size_t current_h = height, current_w = width, current_pixels = pixels;
    for (size_t i = 0; i < model->count; ++i) {
        const struct model_layer *layer = &model->layers[i];
        int last = i + 1 == model->count;
        float *values = last ? output : model->scratch;
        size_t next_h = current_h, next_w = current_w, next_pixels = current_pixels;
        if (layer->kind == RK2118_LAYER_CONV2D) {
            next_h = rk2118_conv2d_output_height(layer->conv, current_h);
            next_w = rk2118_conv2d_output_width(layer->conv, current_w);
            if (!next_h || !next_w || next_h > SIZE_MAX / next_w ||
                batch > SIZE_MAX / (next_h * next_w))
                return -1;
            next_pixels = batch * next_h * next_w;
            if (next_pixels > model->max_rows)
                return -1;
        }
        if (next_pixels > SIZE_MAX / layer->outputs)
            return -1;
        size_t elements = next_pixels * layer->outputs;
        if (last && elements > output_elements)
            return -1;

        int result;
        if (layer->kind == RK2118_LAYER_CONV2D)
            result = rk2118_conv2d_run(layer->conv, batch, current_h, current_w,
                                       current, values, model->submit, model->device);
        else
            result = rk2118_linear_run(layer->linear, current_pixels, current, values,
                                       model->submit, model->device);
        if (result)
            return result;
        if (layer->activation == RK2118_ACT_RELU)
            for (size_t j = 0; j < elements; ++j)
                if (values[j] < 0)
                    values[j] = 0;
        if (!last) {
            for (size_t j = 0; j < elements; ++j)
                model->activation[j] = to_half(values[j]);
            current = model->activation;
        }
        current_h = next_h;
        current_w = next_w;
        current_pixels = next_pixels;
    }
    if (out_height)
        *out_height = current_h;
    if (out_width)
        *out_width = current_w;
    return 0;
}
