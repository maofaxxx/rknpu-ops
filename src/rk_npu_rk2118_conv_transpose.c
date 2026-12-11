#include "rk_npu_rk2118.h"

static size_t output_dim(size_t input, size_t kernel, size_t stride, size_t dilation,
                         size_t before, size_t after, size_t padding)
{
    if (!input || !kernel || !stride || !dilation ||
        (padding >= stride && padding >= dilation) ||
        input - 1 > SIZE_MAX / stride || kernel - 1 > (SIZE_MAX - 1) / dilation)
        return 0;
    size_t span = (input - 1) * stride;
    size_t extent = (kernel - 1) * dilation + 1;
    if (extent > SIZE_MAX - span || padding > SIZE_MAX - span - extent)
        return 0;
    size_t full = span + extent + padding;
    if (before >= full || after >= full - before)
        return 0;
    return full - before - after;
}

int rk2118_conv_transpose_f32(const rk2118_conv_transpose_desc *d, size_t batch,
                              size_t h, size_t w, const float *x,
                              float *y, size_t capacity)
{
    if (!d || !d->weights || !x || !y || !batch || !d->groups ||
        !d->input_channels || !d->output_channels ||
        d->input_channels % d->groups || d->output_channels % d->groups)
        return -1;
    size_t oh = output_dim(h, d->kernel_h, d->stride_h, d->dilation_h,
                           d->pad_top, d->pad_bottom, d->output_padding_h);
    size_t ow = output_dim(w, d->kernel_w, d->stride_w, d->dilation_w,
                           d->pad_left, d->pad_right, d->output_padding_w);
    size_t ic = d->input_channels;
    size_t oc = d->output_channels;
    size_t per_input = ic / d->groups;
    size_t per_output = oc / d->groups;
    if (!oh || !ow || batch > SIZE_MAX / sizeof(float) / h / w / ic ||
        batch > capacity / oh / ow / oc ||
        ic > SIZE_MAX / sizeof(float) / per_output / d->kernel_h / d->kernel_w)
        return -1;
    size_t filter_size = d->kernel_h * d->kernel_w;
    for (size_t b = 0; b < batch; ++b) {
        float *output = y + b * oh * ow * oc;
        for (size_t p = 0; p < oh * ow; ++p)
            for (size_t c = 0; c < oc; ++c)
                output[p * oc + c] = d->bias ? d->bias[c] : 0.0f;
        for (size_t ih = 0; ih < h; ++ih)
            for (size_t iw = 0; iw < w; ++iw) {
                const float *pixel = x + ((b * h + ih) * w + iw) * ic;
                for (size_t kh = 0; kh < d->kernel_h; ++kh) {
                    size_t row = ih * d->stride_h + kh * d->dilation_h - d->pad_top;
                    if (row >= oh)
                        continue;
                    for (size_t kw = 0; kw < d->kernel_w; ++kw) {
                        size_t col = iw * d->stride_w + kw * d->dilation_w - d->pad_left;
                        if (col >= ow)
                            continue;
                        float *dst = output + (row * ow + col) * oc;
                        size_t tap = kh * d->kernel_w + kw;
                        for (size_t group = 0; group < d->groups; ++group)
                            for (size_t in = 0; in < per_input; ++in) {
                                size_t channel = group * per_input + in;
                                const float *filter = d->weights + channel * per_output * filter_size;
                                float value = pixel[channel];
                                for (size_t out = 0; out < per_output; ++out)
                                    dst[group * per_output + out] += value * filter[out * filter_size + tap];
                            }
                    }
                }
            }
    }
    return 0;
}
