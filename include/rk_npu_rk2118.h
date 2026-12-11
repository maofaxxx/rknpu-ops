#ifndef RK_NPU_RK2118_H
#define RK_NPU_RK2118_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* This option must match in the linear implementation and its submitter. */
#ifndef RK2118_LINEAR_SPATIAL_ROWS
#define RK2118_LINEAR_SPATIAL_ROWS 16
#endif
/* Full 32-input/64-output tiles are validated up to 64 spatial rows. */
#if RK2118_LINEAR_SPATIAL_ROWS != 16 && RK2118_LINEAR_SPATIAL_ROWS != 32 && RK2118_LINEAR_SPATIAL_ROWS != 64
#error "Unsupported RK2118 CNA spatial tile size"
#endif

enum {
    RK2118_LINEAR_TILE_ROWS = RK2118_LINEAR_SPATIAL_ROWS,
    RK2118_LINEAR_TILE_INPUTS = 32,
    RK2118_LINEAR_TILE_OUTPUTS = 64,
    RK2118_LINEAR_PACKED_BYTES = 4352
};

typedef struct rk2118_linear rk2118_linear;

/* Synchronous CNA tile execution. Input and output are NC1HWC2 with C2=4.
 * The platform copies the packed weights and tensors to accessible memory,
 * submits a task, and returns zero only after writing all output elements.
 */
typedef int (*rk2118_linear_submit)(void *device, const uint16_t *input,
                                   const void *packed_weights, uint16_t *output);

/* FP16 bit patterns, weights in [output_channels][input_channels] order,
 * optional FP32 bias. The plan owns its packed copy of both.
 */
rk2118_linear *rk2118_linear_create(size_t input_channels, size_t output_channels,
                                   const uint16_t *weights, const float *bias);
void rk2118_linear_destroy(rk2118_linear *plan);

/* Replace the packed filter of an existing plan. The shape cannot change.
 * Useful for attention and other runtime-provided weights.
 */
int rk2118_linear_set_weights(rk2118_linear *plan, const uint16_t *weights,
                              const float *bias);

/* Non-overlapping row-major [rows][channels] buffers. Output is FP32.
 * The plan contains workspace and must not be run concurrently.
 */
int rk2118_linear_run(rk2118_linear *plan, size_t rows, const uint16_t *input,
                      float *output, rk2118_linear_submit submit, void *device);

typedef enum {
    RK2118_ACT_NONE = 0,
    RK2118_ACT_RELU = 1
} rk2118_activation;

typedef struct rk2118_conv2d rk2118_conv2d;

typedef struct {
    size_t input_channels;
    size_t output_channels;
    size_t kernel_h, kernel_w;
    size_t stride_h, stride_w;
    size_t dilation_h, dilation_w;
    size_t pad_top, pad_left, pad_bottom, pad_right;
    size_t groups;
    /* ONNX Conv layout: [output_channels][input_channels / groups][kh][kw],
     * FP16 bit patterns. Bias is [output_channels] FP32 or NULL.
     */
    const uint16_t *weights;
    const float *bias;
    rk2118_activation activation;
} rk2118_conv2d_desc;

/* Generic FP16 NHWC convolution lowered to the CNA linear kernel with an
 * im2col staging buffer. Supports arbitrary kernel, stride, padding, dilation
 * and grouped convolution. Output is FP32 NHWC.
 */
rk2118_conv2d *rk2118_conv2d_create(const rk2118_conv2d_desc *desc);
void rk2118_conv2d_destroy(rk2118_conv2d *plan);

size_t rk2118_conv2d_output_height(const rk2118_conv2d *plan, size_t height);
size_t rk2118_conv2d_output_width(const rk2118_conv2d *plan, size_t width);

/* Input is FP16 [batch][height][width][input_channels]; output is FP32
 * [batch][output_height][output_width][output_channels]. The plan owns its
 * im2col workspace and must not be run concurrently.
 */
int rk2118_conv2d_run(rk2118_conv2d *plan, size_t batch, size_t height, size_t width,
                      const uint16_t *input, float *output,
                      rk2118_linear_submit submit, void *device);

typedef struct rk2118_attention rk2118_attention;

typedef struct {
    size_t heads;
    size_t head_dim;
    size_t max_query_rows;
    size_t max_key_rows;
    int causal;
    /* Zero selects 1/sqrt(head_dim). */
    float scale;
} rk2118_attention_desc;

/* Scaled dot-product attention for one batch. Q/K/V use compact FP16
 * [heads][rows][head_dim] storage; output is FP32 [heads][query_rows][head_dim].
 * QK and PV run on CNA, while the numerically sensitive softmax runs on the
 * DSP. GQA/MQA and additive masks are not part of this primitive yet.
 */
rk2118_attention *rk2118_attention_create(const rk2118_attention_desc *desc);
void rk2118_attention_destroy(rk2118_attention *plan);

/* query_start is the absolute position of the first query row. It only affects
 * the causal mask, so decode can pass the full K/V cache and one new row.
 */
int rk2118_attention_run(rk2118_attention *plan, size_t query_rows, size_t key_rows,
                         size_t query_start, const uint16_t *query, const uint16_t *key,
                         const uint16_t *value, float *output,
                         rk2118_linear_submit submit, void *device);

typedef struct rk2118_model rk2118_model;

typedef enum {
    RK2118_LAYER_LINEAR = 0,
    RK2118_LAYER_CONV2D = 1
} rk2118_layer_kind;

typedef struct {
    size_t input_channels;
    size_t output_channels;
    const uint16_t *weights;
    const float *bias;
    rk2118_activation activation;
    /* Linear layers leave the remaining fields zero. Conv2D uses the same
     * weight layout and geometry as rk2118_conv2d_desc.
     */
    rk2118_layer_kind kind;
    size_t kernel_h, kernel_w;
    size_t stride_h, stride_w;
    size_t dilation_h, dilation_w;
    size_t pad_top, pad_left, pad_bottom, pad_right;
    size_t groups;
} rk2118_layer;

/* Sequential FP16 Linear/Conv2D layers. The model owns its packed weights.
 * max_rows sets the workspace capacity (rows, or batch*height*width for Conv).
 * The device must outlive the model.
 */
rk2118_model *rk2118_model_create(const rk2118_layer *layers, size_t layer_count,
                                 size_t max_rows, rk2118_linear_submit submit,
                                 void *device);
void rk2118_model_destroy(rk2118_model *model);

/* Input is FP16 [rows][first layer inputs], output is FP32 [rows][last layer
 * outputs]. Intermediate activations are rounded to FP16. Buffer sizes count
 * elements. Serialize calls on one model and on models sharing a DSP adapter.
 */
int rk2118_model_run(rk2118_model *model, size_t rows, const uint16_t *input,
                     size_t input_elements, float *output, size_t output_elements);

/* Spatial entry point for chains that contain Conv2D. Input and output are
 * FP16/FP32 NHWC. max_rows passed to rk2118_model_create is the maximum
 * batch*height*width of any intermediate tensor. out_height/out_width may be
 * NULL when the caller does not need the final geometry.
 */
int rk2118_model_run_conv(rk2118_model *model, size_t batch, size_t height, size_t width,
                          const uint16_t *input, size_t input_elements,
                          float *output, size_t output_elements,
                          size_t *out_height, size_t *out_width);

/* RK2118 HiFi4 SDK adapter. Initialize once and serialize submissions. */
int rk2118_dsp_init(void);
int rk2118_dsp_submit(void *device, const uint16_t *input,
                      const void *packed_weights, uint16_t *output);

/* ONNX layout=0 LSTM with default activations and IOFC gate order.
 * directions=1 is forward; directions=2 is bidirectional.
 * Optional bias/initial states are zero when NULL. X is [T,B,I], Y is
 * [T,D,B,H], and states are [D,B,H]. Output buffers must not overlap.
 */
int rk2118_lstm_f32(size_t steps, size_t batch, size_t inputs, size_t hidden,
                   size_t directions, const float *x, const float *w,
                   const float *r, const float *bias, const float *initial_h,
                   const float *initial_c, float *y, float *final_h, float *final_c);

/* FP32 NHWC transposed convolution. Weights use ONNX layout
 * [input_channels][output_channels / groups][kernel_h][kernel_w].
 * Output capacity is in float elements. Input and output must not overlap.
 */
typedef struct {
    size_t input_channels, output_channels, kernel_h, kernel_w;
    size_t stride_h, stride_w, dilation_h, dilation_w;
    size_t pad_top, pad_left, pad_bottom, pad_right;
    size_t output_padding_h, output_padding_w, groups;
    const float *weights, *bias;
} rk2118_conv_transpose_desc;

int rk2118_conv_transpose_f32(const rk2118_conv_transpose_desc *desc, size_t batch,
                              size_t height, size_t width, const float *input,
                              float *output, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
