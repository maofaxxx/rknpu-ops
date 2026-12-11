#include "rk_npu_rk2118.h"
#include "rk2118_cna_weight_pack.h"

#include <stdlib.h>
#include <string.h>

enum { M = RK2118_LINEAR_TILE_ROWS, K = RK2118_LINEAR_TILE_INPUTS,
       N = RK2118_LINEAR_TILE_OUTPUTS, C2 = 4 };

struct rk2118_linear {
    size_t inputs, outputs, k_tiles, n_tiles;
    uint16_t tile_input[M * K];
    uint16_t tile_output[M * N];
    float accum[M * N];
    float *bias;
    uint8_t *packed;
    uint16_t *tile;
};

static size_t tile_count(size_t count, size_t tile)
{
    return count / tile + (count % tile != 0);
}

static size_t native_index(size_t row, size_t channel)
{
    return ((channel / C2) * M + row) * C2 + channel % C2;
}

static float half_to_float(uint16_t value)
{
    uint32_t exponent = (value >> 10) & 31;
    uint32_t fraction = value & 1023;
    uint32_t bits = (uint32_t)(value & 0x8000) << 16;
    if (exponent == 0 && fraction != 0) {
        exponent = 113;
        while ((fraction & 1024) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 1023;
    } else if (exponent != 0) {
        exponent = exponent == 31 ? 255 : exponent + 112;
    }
    bits |= (exponent << 23) | (fraction << 13);
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

void rk2118_linear_destroy(rk2118_linear *plan)
{
    if (!plan)
        return;
    free(plan->bias);
    free(plan->packed);
    free(plan->tile);
    free(plan);
}

int rk2118_linear_set_weights(rk2118_linear *plan, const uint16_t *weights,
                              const float *bias)
{
    if (!plan || !weights)
        return -1;
    if (bias)
        memcpy(plan->bias, bias, plan->outputs * sizeof(*bias));
    else
        memset(plan->bias, 0, plan->outputs * sizeof(*bias));

    uint16_t *tile = plan->tile;
    if (!tile)
        return -1;
    for (size_t n = 0; n < plan->n_tiles; ++n) {
        size_t out_count = plan->outputs - n * N < N ? plan->outputs - n * N : N;
        for (size_t k = 0; k < plan->k_tiles; ++k) {
            size_t in_count = plan->inputs - k * K < K ? plan->inputs - k * K : K;
            memset(tile, 0, K * N * sizeof(*tile));
            for (size_t i = 0; i < out_count; ++i)
                memcpy(tile + i * K, weights + (n * N + i) * plan->inputs + k * K,
                       in_count * sizeof(*tile));
            uint8_t *dst = plan->packed + (n * plan->k_tiles + k) * RK2118_LINEAR_PACKED_BYTES;
            if (rk2118_cna_pack_conv1x1_weights(dst, RK2118_LINEAR_PACKED_BYTES,
                                               tile, NULL, K, N))
                return -1;
        }
    }
    return 0;
}

rk2118_linear *rk2118_linear_create(size_t inputs, size_t outputs,
                                   const uint16_t *weights, const float *bias)
{
    if (!weights || !inputs || !outputs || inputs > SIZE_MAX / sizeof(*weights) / outputs ||
        outputs > SIZE_MAX / sizeof(float))
        return NULL;
    size_t kt = tile_count(inputs, K);
    size_t nt = tile_count(outputs, N);
    if (kt > SIZE_MAX / RK2118_LINEAR_PACKED_BYTES / nt)
        return NULL;
    rk2118_linear *plan = calloc(1, sizeof(*plan));
    if (!plan)
        return NULL;
    plan->inputs = inputs;
    plan->outputs = outputs;
    plan->k_tiles = kt;
    plan->n_tiles = nt;
    plan->packed = malloc(kt * nt * RK2118_LINEAR_PACKED_BYTES);
    plan->bias = calloc(outputs, sizeof(*plan->bias));
    plan->tile = malloc(K * N * sizeof(*plan->tile));
    if (!plan->packed || !plan->bias || !plan->tile ||
        rk2118_linear_set_weights(plan, weights, bias)) {
        rk2118_linear_destroy(plan);
        return NULL;
    }
    return plan;
}

int rk2118_linear_run(rk2118_linear *plan, size_t rows, const uint16_t *input,
                      float *output, rk2118_linear_submit submit, void *device)
{
    if (!plan || !rows || !input || !output || !submit ||
        rows > SIZE_MAX / sizeof(*input) / plan->inputs ||
        rows > SIZE_MAX / sizeof(*output) / plan->outputs)
        return -1;

    for (size_t m = 0; m < rows; m += M) {
        size_t m_count = rows - m < M ? rows - m : M;
        for (size_t n = 0; n < plan->n_tiles; ++n) {
            size_t n_count = plan->outputs - n * N < N ? plan->outputs - n * N : N;
            memset(plan->accum, 0, sizeof(plan->accum));
            for (size_t k = 0; k < plan->k_tiles; ++k) {
                size_t k_count = plan->inputs - k * K < K ? plan->inputs - k * K : K;
                memset(plan->tile_input, 0, sizeof(plan->tile_input));
                for (size_t row = 0; row < m_count; ++row)
                    for (size_t c = 0; c < k_count; ++c)
                        plan->tile_input[native_index(row, c)] =
                            input[(m + row) * plan->inputs + k * K + c];
                const uint8_t *packed =
                    plan->packed + (n * plan->k_tiles + k) * RK2118_LINEAR_PACKED_BYTES;
                int result = submit(device, plan->tile_input, packed, plan->tile_output);
                if (result)
                    return result;
                for (size_t row = 0; row < m_count; ++row)
                    for (size_t c = 0; c < n_count; ++c)
                        plan->accum[row * N + c] +=
                            half_to_float(plan->tile_output[native_index(row, c)]);
            }
            for (size_t row = 0; row < m_count; ++row)
                for (size_t c = 0; c < n_count; ++c)
                    output[(m + row) * plan->outputs + n * N + c] =
                        plan->accum[row * N + c] + plan->bias[n * N + c];
        }
    }
    return 0;
}
