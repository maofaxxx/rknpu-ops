#ifndef RK2118_CNA_WEIGHT_PACK_H
#define RK2118_CNA_WEIGHT_PACK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Pack an aligned FP16 1x1 filter from [out_channel][in_channel] into
 * [out_block][in_block][out_lane][in_lane]. Append FP32 biases.
 * The target and source scalar buffers use little-endian byte order.
 */
static inline int rk2118_cna_pack_conv1x1_weights(
    void *destination, size_t destination_size, const uint16_t *weights,
    const float *bias, size_t input_channels, size_t output_channels)
{
    if (!destination || !weights || !input_channels || !output_channels ||
        input_channels % 4 || output_channels % 8 ||
        input_channels > (SIZE_MAX - sizeof(float)) / sizeof(uint16_t))
        return -1;

    size_t bytes_per_output = input_channels * sizeof(uint16_t) + sizeof(float);
    if (output_channels > destination_size / bytes_per_output)
        return -1;

    uint8_t *packed = (uint8_t *)destination;
    for (size_t out = 0; out < output_channels; out += 8) {
        for (size_t in = 0; in < input_channels; in += 4) {
            for (size_t lane = 0; lane < 8; ++lane) {
                const uint16_t *row = weights + (out + lane) * input_channels + in;
                memcpy(packed, row, 4 * sizeof(*row));
                packed += 4 * sizeof(*row);
            }
        }
    }

    size_t bias_bytes = output_channels * sizeof(float);
    if (bias)
        memcpy(packed, bias, bias_bytes);
    else
        memset(packed, 0, bias_bytes);

    return 0;
}

#endif
