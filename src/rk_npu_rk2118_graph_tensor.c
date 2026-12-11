#include "rk2118_graph_tensor.h"

#include <math.h>
#include <stdint.h>

static size_t strides(const struct rk2118_shape *shape, size_t *stride)
{
    if (!shape || shape->rank > RK2118_GRAPH_MAX_RANK)
        return 0;
    size_t count = 1;
    for (size_t axis = shape->rank; axis > 0; --axis) {
        size_t n = shape->dim[axis - 1];
        if (!n || n > PTRDIFF_MAX / count)
            return 0;
        stride[axis - 1] = count;
        count *= n;
    }
    return count;
}

int rk2118_tensor_gather_f32(const float *input, const struct rk2118_shape *in,
                             float *output, const struct rk2118_shape *out,
                             const struct rk2118_axis_map *map, float pad)
{
    size_t is[RK2118_GRAPH_MAX_RANK], os[RK2118_GRAPH_MAX_RANK];
    if (!input || !output || !map || !strides(in, is))
        return -1;
    size_t count = strides(out, os);
    if (!count)
        return -1;

    unsigned assigned = 0;
    for (size_t a = 0; a < out->rank; ++a) {
        int axis = map[a].input_axis;
        if (axis < -1 || axis >= (int)in->rank)
            return -1;
        if (axis < 0)
            continue;
        unsigned bit = 1U << axis;
        if (assigned & bit)
            return -1;
        assigned |= bit;
        size_t extent = out->dim[a];
        if (map[a].period && map[a].period < extent)
            extent = map[a].period;
        if (extent > 1) {
            ptrdiff_t step = map[a].step;
            if (step > PTRDIFF_MAX / (ptrdiff_t)(extent - 1) ||
                step < PTRDIFF_MIN / (ptrdiff_t)(extent - 1))
                return -1;
            ptrdiff_t span = (ptrdiff_t)(extent - 1) * step;
            if ((span > 0 && map[a].start > PTRDIFF_MAX - span) ||
                (span < 0 && map[a].start < PTRDIFF_MIN - span))
                return -1;
        }
    }
    for (size_t n = 0; n < count; ++n) {
        size_t offset = 0;
        int inside = 1;
        for (size_t a = 0; a < out->rank; ++a) {
            const struct rk2118_axis_map *entry = &map[a];
            if (entry->input_axis < 0)
                continue;
            size_t index = (n / os[a]) % out->dim[a];
            if (entry->period)
                index %= entry->period;
            ptrdiff_t src = entry->start + (ptrdiff_t)index * entry->step;
            size_t axis = (size_t)entry->input_axis;
            if (src < 0 || (size_t)src >= in->dim[axis]) {
                inside = 0;
                break;
            }
            offset += (size_t)src * is[axis];
        }
        output[n] = inside ? input[offset] : pad;
    }
    return 0;
}

static int broadcast(const struct rk2118_shape *input, const struct rk2118_shape *output,
                     size_t *out_stride)
{
    size_t stride[RK2118_GRAPH_MAX_RANK];
    if (!strides(input, stride) || input->rank > output->rank)
        return -1;
    size_t lead = output->rank - input->rank;
    for (size_t i = 0; i < output->rank; ++i) {
        out_stride[i] = 0;
        if (i < lead || input->dim[i - lead] == 1)
            continue;
        if (input->dim[i - lead] != output->dim[i])
            return -1;
        out_stride[i] = stride[i - lead];
    }
    return 0;
}

int rk2118_tensor_elementwise_f32(enum rk2118_elementwise_op op,
                                  const float *a, const struct rk2118_shape *as,
                                  const float *b, const struct rk2118_shape *bs,
                                  float *out, const struct rk2118_shape *os)
{
    size_t output_stride[RK2118_GRAPH_MAX_RANK];
    size_t a_stride[RK2118_GRAPH_MAX_RANK], b_stride[RK2118_GRAPH_MAX_RANK] = {0};
    size_t count = strides(os, output_stride);
    int binary = op <= RK2118_EW_PRELU;
    if (!a || !out || !count || op < RK2118_EW_ADD || op > RK2118_EW_ERF ||
        broadcast(as, os, a_stride) || (binary && (!b || broadcast(bs, os, b_stride))))
        return -1;
    for (size_t n = 0; n < count; ++n) {
        size_t ai = 0, bi = 0;
        for (size_t d = 0; d < os->rank; ++d) {
            size_t coordinate = (n / output_stride[d]) % os->dim[d];
            ai += coordinate * a_stride[d];
            bi += coordinate * b_stride[d];
        }
        float x = a[ai];
        float y = binary ? b[bi] : 0.0f;
        switch (op) {
            case RK2118_EW_ADD: out[n] = x + y; break;
            case RK2118_EW_MUL: out[n] = x * y; break;
            case RK2118_EW_DIV: out[n] = x / y; break;
            case RK2118_EW_PRELU: out[n] = x < 0 ? x * y : x; break;
            case RK2118_EW_SIGMOID: {
                float e = expf(-fabsf(x));
                out[n] = x < 0 ? e / (1.0f + e) : 1.0f / (1.0f + e);
                break;
            }
            case RK2118_EW_TANH: out[n] = tanhf(x); break;
            case RK2118_EW_ERF: out[n] = erff(x); break;
        }
    }
    return 0;
}

int rk2118_tensor_bn_f32(const float *input, float *output,
                        const struct rk2118_shape *shape, const float *scale,
                        const float *bias, const float *mean, const float *variance,
                        float epsilon)
{
    size_t stride[RK2118_GRAPH_MAX_RANK];
    if (!input || !output || !scale || !bias || !mean || !variance ||
        !strides(shape, stride) || shape->rank < 2 || epsilon < 0.0f)
        return -1;
    size_t channels = shape->dim[1];
    size_t inner = stride[1];
    for (size_t batch = 0; batch < shape->dim[0]; ++batch)
        for (size_t channel = 0; channel < channels; ++channel) {
            float factor = scale[channel] / sqrtf(variance[channel] + epsilon);
            size_t base = (batch * channels + channel) * inner;
            for (size_t i = 0; i < inner; ++i)
                output[base + i] = (input[base + i] - mean[channel]) * factor + bias[channel];
        }
    return 0;
}
