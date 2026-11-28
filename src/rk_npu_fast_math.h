#ifndef RK_NPU_FAST_MATH_H
#define RK_NPU_FAST_MATH_H

#include <cmath>

namespace rknpu2_matmul_open::fastmath {

/* 1024-entry tanh table over [-8, 8] with linear interpolation.  Max error is
 * about 2e-5, which is far below the FP16 GEMM error in the LSTM paths.
 * Saturation outside the table is exact to FP32. */
struct TanhTable {
    float v[1025];
    TanhTable() {
        for (int i = 0; i <= 1024; ++i)
            v[i] = std::tanh(-8.0f + float(i) * (16.0f / 1024.0f));
    }
};

inline const TanhTable& tanh_table() {
    static const TanhTable table;
    return table;
}

inline float tanh_approx(float x) {
    if (x <= -8.0f) return -1.0f;
    if (x >= 8.0f) return 1.0f;
    const float p = (x + 8.0f) * 64.0f;
    const int i = int(p);
    const float f = p - float(i);
    const float* t = tanh_table().v;
    return t[i] + (t[i + 1] - t[i]) * f;
}

inline float sigmoid_approx(float x) {
    return 0.5f + 0.5f * tanh_approx(0.5f * x);
}

}  // namespace rknpu2_matmul_open::fastmath

#endif
