#include "rk_npu_rk2118.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct rk2118_conv2d {
    size_t input_channels, output_channels;
    size_t kernel_h, kernel_w;
    size_t stride_h, stride_w;
    size_t dilation_h, dilation_w;
    size_t pad_top, pad_left, pad_bottom, pad_right;
    size_t groups;
    size_t kernel_elements, columns;
    rk2118_activation activation;
    rk2118_linear *linear;
    uint16_t *im2col;
    size_t im2col_elements;
};

static size_t conv_output(size_t size, size_t kernel, size_t stride,
                          size_t dilation, size_t pad_before, size_t pad_after)
{
    if (!size || !kernel || !stride || !dilation ||
        kernel - 1 > (SIZE_MAX - 1) / dilation)
        return 0;
    size_t effective = (kernel - 1) * dilation + 1;
    if (pad_before > SIZE_MAX - size || pad_after > SIZE_MAX - size - pad_before)
        return 0;
    size_t padded = size + pad_before + pad_after;
    if (padded < effective)
        return 0;
    return (padded - effective) / stride + 1;
}

size_t rk2118_conv2d_output_height(const rk2118_conv2d *plan, size_t height)
{
    if (!plan)
        return 0;
    return conv_output(height, plan->kernel_h, plan->stride_h,
                       plan->dilation_h, plan->pad_top, plan->pad_bottom);
}

size_t rk2118_conv2d_output_width(const rk2118_conv2d *plan, size_t width)
{
    if (!plan)
        return 0;
    return conv_output(width, plan->kernel_w, plan->stride_w,
                       plan->dilation_w, plan->pad_left, plan->pad_right);
}

void rk2118_conv2d_destroy(rk2118_conv2d *plan)
{
    if (!plan)
        return;
    rk2118_linear_destroy(plan->linear);
    free(plan->im2col);
    free(plan);
}

rk2118_conv2d *rk2118_conv2d_create(const rk2118_conv2d_desc *desc)
{
    if (!desc || !desc->weights || !desc->input_channels || !desc->output_channels ||
        !desc->kernel_h || !desc->kernel_w || !desc->stride_h || !desc->stride_w ||
        !desc->dilation_h || !desc->dilation_w || !desc->groups ||
        desc->input_channels % desc->groups || desc->output_channels % desc->groups ||
        (desc->activation != RK2118_ACT_NONE && desc->activation != RK2118_ACT_RELU))
        return NULL;
    if (desc->kernel_h > SIZE_MAX / desc->kernel_w)
        return NULL;
    size_t kernel_elements = desc->kernel_h * desc->kernel_w;
    if (desc->input_channels > SIZE_MAX / kernel_elements)
        return NULL;
    size_t columns = desc->input_channels * kernel_elements;
    size_t input_group = desc->input_channels / desc->groups;
    if (input_group > SIZE_MAX / kernel_elements ||
        desc->output_channels > SIZE_MAX / (input_group * kernel_elements))
        return NULL;

    rk2118_conv2d *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return NULL;
    plan->input_channels = desc->input_channels;
    plan->output_channels = desc->output_channels;
    plan->kernel_h = desc->kernel_h;
    plan->kernel_w = desc->kernel_w;
    plan->stride_h = desc->stride_h;
    plan->stride_w = desc->stride_w;
    plan->dilation_h = desc->dilation_h;
    plan->dilation_w = desc->dilation_w;
    plan->pad_top = desc->pad_top;
    plan->pad_left = desc->pad_left;
    plan->pad_bottom = desc->pad_bottom;
    plan->pad_right = desc->pad_right;
    plan->groups = desc->groups;
    plan->kernel_elements = kernel_elements;
    plan->columns = columns;
    plan->activation = desc->activation;

    const uint16_t *matrix = desc->weights;
    uint16_t *grouped = NULL;
    if (desc->groups > 1) {
        if (columns > SIZE_MAX / desc->output_channels / sizeof(*grouped))
            goto fail;
        grouped = calloc(desc->output_channels * columns, sizeof(*grouped));
        if (!grouped)
            goto fail;
        size_t group_inputs = desc->input_channels / desc->groups;
        size_t output_group = desc->output_channels / desc->groups;
        for (size_t oc = 0; oc < desc->output_channels; ++oc) {
            size_t group = oc / output_group;
            for (size_t ic = 0; ic < group_inputs; ++ic) {
                const uint16_t *source =
                    desc->weights + (oc * group_inputs + ic) * kernel_elements;
                uint16_t *destination =
                    grouped + oc * columns + (group * group_inputs + ic) * kernel_elements;
                memcpy(destination, source, kernel_elements * sizeof(*source));
            }
        }
        matrix = grouped;
    }

    plan->linear = rk2118_linear_create(columns, desc->output_channels,
                                        matrix, desc->bias);
    free(grouped);
    if (!plan->linear)
        goto fail;
    return plan;

fail:
    rk2118_conv2d_destroy(plan);
    return NULL;
}

static int conv_reserve(rk2118_conv2d *plan, size_t elements)
{
    if (elements <= plan->im2col_elements)
        return 0;
    if (elements > SIZE_MAX / sizeof(*plan->im2col))
        return -1;
    uint16_t *buffer = realloc(plan->im2col, elements * sizeof(*buffer));
    if (!buffer)
        return -1;
    plan->im2col = buffer;
    plan->im2col_elements = elements;
    return 0;
}

static void conv_activate(rk2118_activation activation, float *values, size_t count)
{
    if (activation == RK2118_ACT_RELU) {
        for (size_t i = 0; i < count; ++i)
            if (values[i] < 0)
                values[i] = 0;
    }
}

int rk2118_conv2d_run(rk2118_conv2d *plan, size_t batch, size_t height, size_t width,
                      const uint16_t *input, float *output,
                      rk2118_linear_submit submit, void *device)
{
    if (!plan || !plan->linear || !batch || !height || !width || !input || !output || !submit)
        return -1;
    size_t out_h = rk2118_conv2d_output_height(plan, height);
    size_t out_w = rk2118_conv2d_output_width(plan, width);
    if (!out_h || !out_w)
        return -1;
    if (height > SIZE_MAX / width ||
        height * width > SIZE_MAX / plan->input_channels ||
        batch > SIZE_MAX / (height * width * plan->input_channels) ||
        out_h > SIZE_MAX / out_w ||
        out_h * out_w > SIZE_MAX / plan->output_channels ||
        batch > SIZE_MAX / (out_h * out_w * plan->output_channels))
        return -1;
    /* NHWC pointwise input is already a contiguous matrix of spatial rows. */
    if (plan->kernel_elements == 1 && plan->stride_h == 1 && plan->stride_w == 1 &&
        !plan->pad_top && !plan->pad_left && !plan->pad_bottom && !plan->pad_right) {
        const size_t rows = batch * height * width;
        int status = rk2118_linear_run(plan->linear, rows, input, output, submit, device);
        if (!status)
            conv_activate(plan->activation, output, rows * plan->output_channels);
        return status;
    }
    if (out_w > SIZE_MAX / plan->columns ||
        conv_reserve(plan, out_w * plan->columns))
        return -1;

    const size_t in_plane = height * width * plan->input_channels;
    const size_t out_plane = out_h * out_w * plan->output_channels;
    const size_t kernel_elements = plan->kernel_elements;
    const int64_t stride_h = (int64_t)plan->stride_h;
    const int64_t stride_w = (int64_t)plan->stride_w;
    const int64_t dilation_h = (int64_t)plan->dilation_h;
    const int64_t dilation_w = (int64_t)plan->dilation_w;

    for (size_t b = 0; b < batch; ++b) {
        const uint16_t *batch_input = input + b * in_plane;
        float *batch_output = output + b * out_plane;
        for (size_t oh = 0; oh < out_h; ++oh) {
            memset(plan->im2col, 0, out_w * plan->columns * sizeof(*plan->im2col));
            for (size_t ow = 0; ow < out_w; ++ow) {
                uint16_t *patch = plan->im2col + ow * plan->columns;
                int64_t input_w0 = (int64_t)ow * stride_w - (int64_t)plan->pad_left;
                for (size_t kh = 0; kh < plan->kernel_h; ++kh) {
                    int64_t input_h = (int64_t)oh * stride_h - (int64_t)plan->pad_top +
                                      (int64_t)kh * dilation_h;
                    if (input_h < 0 || input_h >= (int64_t)height)
                        continue;
                    for (size_t kw = 0; kw < plan->kernel_w; ++kw) {
                        int64_t input_w = input_w0 + (int64_t)kw * dilation_w;
                        if (input_w < 0 || input_w >= (int64_t)width)
                            continue;
                        const uint16_t *source =
                            batch_input + ((size_t)input_h * width + (size_t)input_w) *
                                              plan->input_channels;
                        uint16_t *destination = patch + kh * plan->kernel_w + kw;
                        for (size_t ic = 0; ic < plan->input_channels; ++ic)
                            destination[ic * kernel_elements] = source[ic];
                    }
                }
            }
            float *row_output = batch_output + oh * out_w * plan->output_channels;
            int result = rk2118_linear_run(plan->linear, out_w, plan->im2col,
                                           row_output, submit, device);
            if (result)
                return result;
            conv_activate(plan->activation, row_output, out_w * plan->output_channels);
        }
    }
    return 0;
}
