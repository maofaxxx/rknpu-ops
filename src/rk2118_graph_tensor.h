#ifndef RK2118_GRAPH_TENSOR_H
#define RK2118_GRAPH_TENSOR_H

#include <stddef.h>

enum { RK2118_GRAPH_MAX_RANK = 4 };

struct rk2118_shape {
    size_t rank;
    size_t dim[RK2118_GRAPH_MAX_RANK];
};

/* Index each output axis into an input axis, or ignore it for broadcasting.
 * Negative source coordinates and the upper edge are filled by pad.
 * A positive period repeats output coordinates for Tile.
 */
struct rk2118_axis_map {
    int input_axis;
    ptrdiff_t start, step;
    size_t period;
};

enum rk2118_elementwise_op {
    RK2118_EW_ADD, RK2118_EW_MUL, RK2118_EW_DIV, RK2118_EW_PRELU,
    RK2118_EW_SIGMOID, RK2118_EW_TANH, RK2118_EW_ERF
};

int rk2118_tensor_gather_f32(const float *input, const struct rk2118_shape *in,
                             float *output, const struct rk2118_shape *out,
                             const struct rk2118_axis_map *map, float pad);
int rk2118_tensor_elementwise_f32(enum rk2118_elementwise_op op,
                                  const float *a, const struct rk2118_shape *as,
                                  const float *b, const struct rk2118_shape *bs,
                                  float *out, const struct rk2118_shape *os);
int rk2118_tensor_bn_f32(const float *input, float *output,
                        const struct rk2118_shape *shape, const float *scale,
                        const float *bias, const float *mean, const float *variance,
                        float epsilon);

#endif
