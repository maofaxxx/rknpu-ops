#ifndef RK2118_GRAPH_COMPUTE_H
#define RK2118_GRAPH_COMPUTE_H

#include "rk2118_graph_tensor.h"
#include "rk_npu_rk2118.h"

/* Internal kernels called by generated, shape-checked graph code. */
int rk2118_graph_conv_f32(const rk2118_conv_transpose_desc *d,
                           const struct rk2118_shape *in, const struct rk2118_shape *out,
                           const float *x, float *y, int transpose,
                           rk2118_linear_submit submit, void *device);
int rk2118_graph_matmul_f32(size_t rows, size_t inputs, size_t outputs,
                             const float *x, const float *right, float *y,
                             rk2118_linear_submit submit, void *device);

#endif
