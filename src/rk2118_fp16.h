#ifndef RK2118_FP16_H
#define RK2118_FP16_H

#include <stdint.h>
#include <string.h>

/* Small scalar FP16 helpers shared by the RK2118 C model files. */
static inline float rk2118_half_to_float(uint16_t value)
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

static inline uint16_t rk2118_float_to_half(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000);
    unsigned exponent = (bits >> 23) & 255;
    uint32_t fraction = bits & 0x7fffff;
    if (exponent == 255)
        return sign | (fraction ? 0x7e00 : 0x7c00);
    if (exponent > 142)
        return sign | 0x7c00;
    if (exponent >= 113) {
        uint32_t half = UINT32_C(1) << 12;
        uint32_t rounded = fraction + half - 1 + ((fraction >> 13) & 1);
        return (uint16_t)(sign | (((exponent - 112) << 10) + (rounded >> 13)));
    }
    if (exponent < 102)
        return sign;
    {
        uint32_t mantissa = fraction | 0x800000;
        unsigned shift = 126 - exponent;
        uint32_t half = UINT32_C(1) << (shift - 1);
        uint32_t rounded = mantissa + half - 1 + ((mantissa >> shift) & 1);
        return (uint16_t)(sign | (rounded >> shift));
    }
}

#endif
