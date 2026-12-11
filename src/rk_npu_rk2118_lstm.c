#include "rk_npu_rk2118.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float sigmoid(float x)
{
    float e = expf(-fabsf(x));
    return x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
}

int rk2118_lstm_f32(size_t steps, size_t batch, size_t inputs, size_t hidden,
                   size_t directions, const float *x, const float *w,
                   const float *r, const float *bias, const float *initial_h,
                   const float *initial_c, float *y, float *final_h, float *final_c)
{
    if (!steps || !batch || !inputs || !hidden || (directions != 1 && directions != 2) ||
        !x || !w || !r || !y || !final_h || !final_c ||
        steps > SIZE_MAX / sizeof(float) / batch / inputs ||
        steps > SIZE_MAX / sizeof(float) / directions / batch / hidden ||
        hidden > SIZE_MAX / sizeof(float) / directions / 8 ||
        inputs > SIZE_MAX / sizeof(float) / directions / hidden / 4 ||
        hidden > SIZE_MAX / sizeof(float) / directions / hidden / 4)
        return -1;

    const size_t gates = 4 * hidden;
    float *values = malloc(gates * sizeof(*values));
    if (!values)
        return -1;
    const size_t state_bytes = directions * batch * hidden * sizeof(float);
    if (initial_h)
        memmove(final_h, initial_h, state_bytes);
    else
        memset(final_h, 0, state_bytes);
    if (initial_c)
        memmove(final_c, initial_c, state_bytes);
    else
        memset(final_c, 0, state_bytes);

    for (size_t d = 0; d < directions; ++d) {
        const float *dw = w + d * gates * inputs;
        const float *dr = r + d * gates * hidden;
        const float *db = bias ? bias + d * gates * 2 : NULL;
        for (size_t step = 0; step < steps; ++step) {
            size_t time = d ? steps - step - 1 : step;
            for (size_t b = 0; b < batch; ++b) {
                const float *in = x + (time * batch + b) * inputs;
                float *h = final_h + (d * batch + b) * hidden;
                float *c = final_c + (d * batch + b) * hidden;
                float *out = y + ((time * directions + d) * batch + b) * hidden;
                for (size_t g = 0; g < gates; ++g) {
                    float sum = db ? db[g] + db[g + gates] : 0.0f;
                    for (size_t k = 0; k < inputs; ++k)
                        sum += dw[g * inputs + k] * in[k];
                    for (size_t k = 0; k < hidden; ++k)
                        sum += dr[g * hidden + k] * h[k];
                    values[g] = sum;
                }
                for (size_t k = 0; k < hidden; ++k) {
                    const float gate_i = sigmoid(values[k]);
                    const float gate_o = sigmoid(values[hidden + k]);
                    const float gate_f = sigmoid(values[2 * hidden + k]);
                    const float candidate = tanhf(values[3 * hidden + k]);
                    c[k] = gate_f * c[k] + gate_i * candidate;
                    out[k] = h[k] = gate_o * tanhf(c[k]);
                }
            }
        }
    }
    free(values);
    return 0;
}
