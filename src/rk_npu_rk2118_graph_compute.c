#include "rk2118_graph_compute.h"
#include "rk2118_fp16.h"

#include <stdlib.h>

static void nchw_to_nhwc(const float *input, float *output, size_t batch,
                         size_t channels, size_t pixels)
{
    for (size_t b = 0; b < batch; ++b)
        for (size_t p = 0; p < pixels; ++p)
            for (size_t c = 0; c < channels; ++c)
                output[(b * pixels + p) * channels + c] = input[(b * channels + c) * pixels + p];
}

static void nhwc_to_nchw(const float *input, float *output, size_t batch,
                         size_t channels, size_t pixels)
{
    for (size_t b = 0; b < batch; ++b)
        for (size_t c = 0; c < channels; ++c)
            for (size_t p = 0; p < pixels; ++p)
                output[(b * channels + c) * pixels + p] = input[(b * pixels + p) * channels + c];
}

static int conv_cpu(const rk2118_conv_transpose_desc *d,
                    const struct rk2118_shape *in, const struct rk2118_shape *out,
                    const float *x, float *y)
{
    size_t h = in->dim[2], w = in->dim[3], oh = out->dim[2], ow = out->dim[3];
    size_t ic = d->input_channels, oc = d->output_channels;
    size_t ig = ic / d->groups, og = oc / d->groups;
    for (size_t b = 0; b < in->dim[0]; ++b)
        for (size_t o = 0; o < oc; ++o)
            for (size_t row = 0; row < oh; ++row)
                for (size_t col = 0; col < ow; ++col) {
                    float sum = d->bias ? d->bias[o] : 0;
                    for (size_t i = 0; i < ig; ++i) {
                        size_t channel = (o / og) * ig + i;
                        for (size_t kr = 0; kr < d->kernel_h; ++kr) {
                            size_t ir = row * d->stride_h + kr * d->dilation_h - d->pad_top;
                            if (ir >= h) continue;
                            for (size_t kc = 0; kc < d->kernel_w; ++kc) {
                                size_t ix = col * d->stride_w + kc * d->dilation_w - d->pad_left;
                                if (ix >= w) continue;
                                size_t weight = ((o * ig + i) * d->kernel_h + kr) * d->kernel_w + kc;
                                sum += x[((b * ic + channel) * h + ir) * w + ix] * d->weights[weight];
                            }
                        }
                    }
                    y[((b * oc + o) * oh + row) * ow + col] = sum;
                }
    return 0;
}

int rk2118_graph_conv_f32(const rk2118_conv_transpose_desc *d,
                           const struct rk2118_shape *in, const struct rk2118_shape *out,
                           const float *x, float *y, int transpose,
                           rk2118_linear_submit submit, void *device)
{
    if (!transpose && (!submit || d->groups != 1))
        return conv_cpu(d, in, out, x, y);
    size_t batch = in->dim[0];
    size_t pixels = in->dim[2] * in->dim[3];
    size_t out_pixels = out->dim[2] * out->dim[3];
    size_t ic = d->input_channels, oc = d->output_channels;
    float *input = malloc(batch * pixels * ic * sizeof(*input));
    float *output = malloc(batch * out_pixels * oc * sizeof(*output));
    if (!input || !output) {
        free(input);
        free(output);
        return -1;
    }
    nchw_to_nhwc(x, input, batch, ic, pixels);
    int status = -1;
    if (transpose) {
        status = rk2118_conv_transpose_f32(d, batch, in->dim[2], in->dim[3],
                                           input, output, batch * out_pixels * oc);
    } else {
        size_t count = oc * ic * d->kernel_h * d->kernel_w;
        uint16_t *weights = malloc(count * sizeof(*weights));
        uint16_t *half = malloc(batch * pixels * ic * sizeof(*half));
        if (weights && half) {
            for (size_t k = 0; k < count; ++k)
                weights[k] = rk2118_float_to_half(d->weights[k]);
            for (size_t k = 0; k < batch * pixels * ic; ++k)
                half[k] = rk2118_float_to_half(input[k]);
            rk2118_conv2d_desc cfg = {
                ic, oc, d->kernel_h, d->kernel_w, d->stride_h, d->stride_w,
                d->dilation_h, d->dilation_w, d->pad_top, d->pad_left,
                d->pad_bottom, d->pad_right, 1, weights, d->bias, RK2118_ACT_NONE
            };
            rk2118_conv2d *plan = rk2118_conv2d_create(&cfg);
            if (plan) {
                status = rk2118_conv2d_run(plan, batch, in->dim[2], in->dim[3],
                                           half, output, submit, device);
                rk2118_conv2d_destroy(plan);
            }
        }
        free(weights);
        free(half);
    }
    if (!status)
        nhwc_to_nchw(output, y, batch, oc, out_pixels);
    free(input);
    free(output);
    return status;
}

int rk2118_graph_matmul_f32(size_t rows, size_t inputs, size_t outputs,
                             const float *x, const float *right, float *y,
                             rk2118_linear_submit submit, void *device)
{
    if (!submit) {
        for (size_t i = 0; i < rows; ++i)
            for (size_t o = 0; o < outputs; ++o) {
                float sum = 0;
                for (size_t k = 0; k < inputs; ++k)
                    sum += x[i * inputs + k] * right[k * outputs + o];
                y[i * outputs + o] = sum;
            }
        return 0;
    }
    uint16_t *weights = malloc(inputs * outputs * sizeof(*weights));
    uint16_t *half = malloc(rows * inputs * sizeof(*half));
    int status = -1;
    if (weights && half) {
        for (size_t o = 0; o < outputs; ++o)
            for (size_t k = 0; k < inputs; ++k)
                weights[o * inputs + k] = rk2118_float_to_half(right[k * outputs + o]);
        for (size_t k = 0; k < rows * inputs; ++k)
            half[k] = rk2118_float_to_half(x[k]);
        rk2118_linear *plan = rk2118_linear_create(inputs, outputs, weights, NULL);
        if (plan) {
            status = rk2118_linear_run(plan, rows, half, y, submit, device);
            rk2118_linear_destroy(plan);
        }
    }
    free(weights);
    free(half);
    return status;
}
