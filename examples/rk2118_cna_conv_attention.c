#include "hal_base.h"
#include "rk_npu_rk2118.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

enum {
    CONV_H = 4, CONV_W = 5, CONV_C = 4, CONV_OC = 6,
    CONV_KH = 3, CONV_KW = 3, CONV_STRIDE = 2, CONV_PAD = 1, CONV_GROUPS = 2,
    CONV_OH = 2, CONV_OW = 3,
    HEADS = 2, HEAD_DIM = 4, QROWS = 4, KROWS = 4
};

#define DDR_BUFFER __attribute__((section(".ddr.data"), aligned(64)))

static uint16_t conv_input[CONV_H * CONV_W * CONV_C] DDR_BUFFER;
static uint16_t conv_weights[CONV_OC * (CONV_C / CONV_GROUPS) * CONV_KH * CONV_KW];
static float conv_output[CONV_OH * CONV_OW * CONV_OC] DDR_BUFFER;

static uint16_t query[HEADS * QROWS * HEAD_DIM] DDR_BUFFER;
static uint16_t key[HEADS * KROWS * HEAD_DIM] DDR_BUFFER;
static uint16_t value[HEADS * KROWS * HEAD_DIM] DDR_BUFFER;
static float attention_output[HEADS * QROWS * HEAD_DIM] DDR_BUFFER;

static int operand(unsigned a, unsigned b, uint32_t salt)
{
    uint32_t x = (a + 1) * UINT32_C(0x9e3779b1) ^
                 (b + 1) * UINT32_C(0x85ebca6b) ^ salt;
    x ^= x >> 15;
    x *= UINT32_C(0x27d4eb2d);
    return (x >> 31) ? 1 : -1;
}

static uint16_t fp16_sign(int value)
{
    return value > 0 ? 0x3c00 : 0xbc00;
}

static int conv_reference(void)
{
    size_t matches = 0;
    for (int oc = 0; oc < CONV_OC; ++oc) {
        int group = oc / (CONV_OC / CONV_GROUPS);
        for (int oh = 0; oh < CONV_OH; ++oh) {
            for (int ow = 0; ow < CONV_OW; ++ow) {
                int expected = 0;
                for (int icg = 0; icg < CONV_C / CONV_GROUPS; ++icg) {
                    int ic = group * (CONV_C / CONV_GROUPS) + icg;
                    for (int kh = 0; kh < CONV_KH; ++kh) {
                        int ih = oh * CONV_STRIDE - CONV_PAD + kh;
                        if (ih < 0 || ih >= CONV_H)
                            continue;
                        for (int kw = 0; kw < CONV_KW; ++kw) {
                            int iw = ow * CONV_STRIDE - CONV_PAD + kw;
                            if (iw < 0 || iw >= CONV_W)
                                continue;
                            expected += operand(ic, ih * CONV_W + iw, 0x12345678) *
                                        operand(oc, icg * 9 + kh * 3 + kw, 0x87654321);
                        }
                    }
                }
                float actual = conv_output[(oh * CONV_OW + ow) * CONV_OC + oc];
                matches += actual == (float)expected;
            }
        }
    }
    HAL_DBG("CNA_EXT conv matches=%u/%u\n", (unsigned)matches,
            (unsigned)(CONV_OH * CONV_OW * CONV_OC));
    return matches != CONV_OH * CONV_OW * CONV_OC;
}

static int run_conv(void)
{
    for (int ih = 0; ih < CONV_H; ++ih)
        for (int iw = 0; iw < CONV_W; ++iw)
            for (int ic = 0; ic < CONV_C; ++ic)
                conv_input[(ih * CONV_W + iw) * CONV_C + ic] =
                    fp16_sign(operand(ic, ih * CONV_W + iw, 0x12345678));
    for (int oc = 0; oc < CONV_OC; ++oc)
        for (int icg = 0; icg < CONV_C / CONV_GROUPS; ++icg)
            for (int k = 0; k < CONV_KH * CONV_KW; ++k)
                conv_weights[(oc * (CONV_C / CONV_GROUPS) + icg) * 9 + k] =
                    fp16_sign(operand(oc, icg * 9 + k, 0x87654321));

    const rk2118_layer layer = {
        CONV_C, CONV_OC, conv_weights, 0, RK2118_ACT_NONE,
        RK2118_LAYER_CONV2D,
        CONV_KH, CONV_KW, CONV_STRIDE, CONV_STRIDE, 1, 1,
        CONV_PAD, CONV_PAD, CONV_PAD, CONV_PAD, CONV_GROUPS
    };
    rk2118_model *model = rk2118_model_create(&layer, 1, CONV_H * CONV_W,
                                              rk2118_dsp_submit, 0);
    if (!model)
        return -1;
    size_t out_h = 0, out_w = 0;
    int status = rk2118_model_run_conv(model, 1, CONV_H, CONV_W, conv_input,
                                       sizeof(conv_input) / sizeof(conv_input[0]),
                                       conv_output, sizeof(conv_output) / sizeof(conv_output[0]),
                                       &out_h, &out_w);
    rk2118_model_destroy(model);
    if (status)
        return status;
    if (out_h != CONV_OH || out_w != CONV_OW)
        return -1;
    return conv_reference();
}

static int attention_reference(void)
{
    size_t matches = 0;
    float max_abs = 0.0f;
    for (int head = 0; head < HEADS; ++head) {
        for (int row = 0; row < QROWS; ++row) {
            float scores[KROWS];
            float maximum = -3.402823466e+38F;
            for (int column = 0; column < KROWS; ++column) {
                float sum = 0.0f;
                if (column <= row) {
                    for (int d = 0; d < HEAD_DIM; ++d)
                        sum += operand(head, row * HEAD_DIM + d, 0x11111111) *
                               operand(head, column * HEAD_DIM + d, 0x22222222);
                    sum *= 0.5f;
                } else {
                    sum = -3.402823466e+38F;
                }
                scores[column] = sum;
                if (sum > maximum)
                    maximum = sum;
            }
            float total = 0.0f;
            for (int column = 0; column < KROWS; ++column) {
                scores[column] = column <= row ? expf(scores[column] - maximum) : 0.0f;
                total += scores[column];
            }
            for (int d = 0; d < HEAD_DIM; ++d) {
                float expected = 0.0f;
                for (int column = 0; column < KROWS; ++column)
                    expected += scores[column] / total *
                                operand(head, column * HEAD_DIM + d, 0x33333333);
                float actual = attention_output[(head * QROWS + row) * HEAD_DIM + d];
                float error = fabsf(actual - expected);
                matches += error <= 0.004f;
                if (error > max_abs)
                    max_abs = error;
            }
        }
    }
    HAL_DBG("CNA_EXT attention matches=%u/%u max_abs=%f\n", (unsigned)matches,
            (unsigned)(HEADS * QROWS * HEAD_DIM), (double)max_abs);
    return matches != HEADS * QROWS * HEAD_DIM;
}

static int run_attention(void)
{
    for (int head = 0; head < HEADS; ++head) {
        for (int row = 0; row < QROWS; ++row)
            for (int d = 0; d < HEAD_DIM; ++d)
                query[(head * QROWS + row) * HEAD_DIM + d] =
                    fp16_sign(operand(head, row * HEAD_DIM + d, 0x11111111));
        for (int row = 0; row < KROWS; ++row)
            for (int d = 0; d < HEAD_DIM; ++d) {
                key[(head * KROWS + row) * HEAD_DIM + d] =
                    fp16_sign(operand(head, row * HEAD_DIM + d, 0x22222222));
                value[(head * KROWS + row) * HEAD_DIM + d] =
                    fp16_sign(operand(head, row * HEAD_DIM + d, 0x33333333));
            }
    }
    rk2118_attention_desc desc = {
        .heads = HEADS,
        .head_dim = HEAD_DIM,
        .max_query_rows = QROWS,
        .max_key_rows = KROWS,
        .causal = 1,
        .scale = 0.5f,
    };
    rk2118_attention *plan = rk2118_attention_create(&desc);
    if (!plan)
        return -1;
    int status = rk2118_attention_run(plan, QROWS, KROWS, 0, query, key, value,
                                      attention_output, rk2118_dsp_submit, 0);
    rk2118_attention_destroy(plan);
    if (status)
        return status;
    return attention_reference();
}

int main(void)
{
    HAL_DBG("CNA_EXT boot standalone\n");
    int status = rk2118_dsp_init();
    if (status) {
        HAL_DBG("CNA_EXT init=%d\n", status);
        return 1;
    }
    int conv = run_conv();
    int attention = run_attention();
    HAL_DBG("CNA_EXT DONE conv=%d attention=%d\n", conv, attention);
    return conv || attention;
}
