#include "rk_npu_rk3562_ops.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace {

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

bool valid_shape(int rows, int cols, size_t element) {
    return rows > 0 && cols > 0 &&
           uint64_t(rows) * cols <= PTRDIFF_MAX / element;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

}  // namespace

extern "C" int rk_npu_rk3562_add_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, const uint16_t* b,
    uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !b || !c) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i)
        c[i] = float_to_half(half_to_float(a[i]) + half_to_float(b[i]));
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_mul_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, const uint16_t* b,
    uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !b || !c) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i)
        c[i] = float_to_half(half_to_float(a[i]) * half_to_float(b[i]));
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_scale_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, float scale,
    uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !c || !std::isfinite(scale)) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i)
        c[i] = float_to_half(half_to_float(a[i]) * scale);
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_silu_f16(
    rk_npu_iommu_domain* domain, int count, const uint16_t* a, uint16_t* c) {
    (void)domain;
    if (count <= 0 || !a || !c) return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const float value = half_to_float(a[i]);
        if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
        c[i] = float_to_half(silu(value));
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_swiglu_f16(
    rk_npu_iommu_domain* domain, int rows, int width, const uint16_t* gate_up,
    uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, width, sizeof(uint16_t)) || width > std::numeric_limits<int>::max() / 2 ||
        !gate_up || !c)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const uint16_t* row = gate_up + size_t(m) * width * 2;
        for (int h = 0; h < width; ++h) {
            const float gate = half_to_float(row[h]);
            const float up = half_to_float(row[width + h]);
            if (!std::isfinite(gate) || !std::isfinite(up)) return RK_NPU_ERR_PARAM;
            c[size_t(m) * width + h] = float_to_half(silu(gate) * up);
        }
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_softmax_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const float* x, float scale,
    float* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(float)) || !x || !c ||
        !std::isfinite(scale) || !(scale > 0))
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const float* src = x + size_t(m) * cols;
        float* dst = c + size_t(m) * cols;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int col = 0; col < cols; ++col) {
            const float value = src[col] * scale;
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            maximum = std::max(maximum, value);
        }
        float total = 0;
        for (int col = 0; col < cols; ++col) {
            dst[col] = std::exp(src[col] * scale - maximum);
            total += dst[col];
        }
        const float inverse = 1.0f / total;
        for (int col = 0; col < cols; ++col) dst[col] *= inverse;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_softmax_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float scale,
    uint16_t* c) try {
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !c) return RK_NPU_ERR_PARAM;
    const size_t count = size_t(rows) * cols;
    std::vector<float> input(count), output(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = half_to_float(x[i]);
        if (!std::isfinite(input[i])) return RK_NPU_ERR_PARAM;
    }
    const int rc = rk_npu_rk3562_softmax_f32(domain, rows, cols, input.data(), scale,
                                             output.data());
    if (rc != RK_NPU_OK) return rc;
    for (size_t i = 0; i < count; ++i) c[i] = float_to_half(output[i]);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_rope_f16(
    rk_npu_iommu_domain* domain, int tokens, int heads, int dim, int rotary_dim,
    int position, float theta, const uint16_t* x, uint16_t* c) {
    (void)domain;
    if (tokens <= 0 || heads <= 0 || dim <= 0 || rotary_dim <= 0 ||
        rotary_dim > dim || rotary_dim % 2 != 0 || position < 0 ||
        !std::isfinite(theta) || !(theta > 1.0f) || !x || !c)
        return RK_NPU_ERR_PARAM;
    if (uint64_t(tokens) * heads > PTRDIFF_MAX / sizeof(uint16_t) / dim)
        return RK_NPU_ERR_PARAM;
    const int half = rotary_dim / 2;
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t(t) * heads + h) * dim;
            std::copy_n(x + base, dim, c + base);
            for (int i = 0; i < half; ++i) {
                const double frequency =
                    std::pow(double(theta), -2.0 * double(i) / double(rotary_dim));
                const double angle = double(position + t) * frequency;
                const float cosine = float(std::cos(angle));
                const float sine = float(std::sin(angle));
                const float x0 = half_to_float(x[base + i]);
                const float x1 = half_to_float(x[base + half + i]);
                c[base + i] = float_to_half(x0 * cosine - x1 * sine);
                c[base + half + i] = float_to_half(x0 * sine + x1 * cosine);
            }
        }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_reduce_sum_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float* sum) try {
    if (!domain || !valid_shape(rows, cols, sizeof(uint16_t)) || !x || !sum)
        return RK_NPU_ERR_PARAM;
    std::vector<uint16_t> ones(cols, float_to_half(1.0f));
    return rk_npu_rk3562_f16f16f32(domain, rows, 1, cols, 1, x, ones.data(), sum);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_reduce_max_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, float* max) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !max) return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        float value = -std::numeric_limits<float>::infinity();
        for (int col = 0; col < cols; ++col) {
            const float item = half_to_float(x[size_t(m) * cols + col]);
            if (!std::isfinite(item)) return RK_NPU_ERR_PARAM;
            value = std::max(value, item);
        }
        max[m] = value;
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_transpose_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !c) return RK_NPU_ERR_PARAM;
    constexpr int Block = 16;
    for (int r0 = 0; r0 < rows; r0 += Block)
        for (int c0 = 0; c0 < cols; c0 += Block) {
            const int rmax = std::min(Block, rows - r0);
            const int cmax = std::min(Block, cols - c0);
            for (int r = 0; r < rmax; ++r)
                for (int col = 0; col < cmax; ++col)
                    c[size_t(c0 + col) * rows + r0 + r] = x[size_t(r0 + r) * cols + c0 + col];
        }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_gather_rows_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x,
    const int32_t* indices, int count, uint16_t* c) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || count <= 0 || !x || !indices || !c)
        return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const int32_t index = indices[i];
        if (index < 0 || index >= rows) return RK_NPU_ERR_PARAM;
        std::copy_n(x + size_t(index) * cols, cols, c + size_t(i) * cols);
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_scatter_add_rows_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const float* src,
    const int32_t* indices, int count, float* out) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(float)) || count <= 0 || !src || !indices || !out)
        return RK_NPU_ERR_PARAM;
    for (int i = 0; i < count; ++i) {
        const int32_t index = indices[i];
        if (index < 0 || index >= rows) return RK_NPU_ERR_PARAM;
        float* dst = out + size_t(index) * cols;
        const float* value = src + size_t(i) * cols;
        for (int col = 0; col < cols; ++col) {
            if (!std::isfinite(value[col]) || !std::isfinite(dst[col]))
                return RK_NPU_ERR_PARAM;
            dst[col] += value[col];
        }
    }
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_quant_i8_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const uint16_t* x, int8_t* codes,
    float* row_scale) {
    (void)domain;
    if (!valid_shape(rows, cols, sizeof(uint16_t)) || !x || !codes || !row_scale)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        float maximum = 0;
        for (int col = 0; col < cols; ++col) {
            const float value = half_to_float(x[size_t(m) * cols + col]);
            if (!std::isfinite(value)) return RK_NPU_ERR_PARAM;
            maximum = std::max(maximum, std::abs(value));
        }
        const float scale =
            maximum == 0 ? 1.0f : std::max(maximum / 127.0f, std::numeric_limits<float>::min());
        row_scale[m] = scale;
        const float inverse = 1.0f / scale;
        for (int col = 0; col < cols; ++col) {
            const float value = half_to_float(x[size_t(m) * cols + col]);
            const float scaled = std::isfinite(inverse) ? value * inverse : value / scale;
            codes[size_t(m) * cols + col] =
                int8_t(std::round(std::clamp(scaled, -127.0f, 127.0f)));
        }
    }
    return RK_NPU_OK;
}

namespace {

template <typename Output>
int dequant_impl(int rows, int cols, const int8_t* codes, const float* row_scale,
                 const float* col_scale, Output* c) {
    if (!valid_shape(rows, cols, sizeof(int8_t)) || !codes || !row_scale || !c)
        return RK_NPU_ERR_PARAM;
    for (int m = 0; m < rows; ++m) {
        const float row = row_scale[m];
        if (!std::isfinite(row) || !(row > 0)) return RK_NPU_ERR_PARAM;
        for (int col = 0; col < cols; ++col) {
            const float column = col_scale ? col_scale[col] : 1.0f;
            if (!std::isfinite(column) || !(column > 0)) return RK_NPU_ERR_PARAM;
            const float value = float(codes[size_t(m) * cols + col]) * row * column;
            if constexpr (std::is_same_v<Output, uint16_t>)
                c[size_t(m) * cols + col] = float_to_half(value);
            else
                c[size_t(m) * cols + col] = value;
        }
    }
    return RK_NPU_OK;
}

}  // namespace

extern "C" int rk_npu_rk3562_dequant_i8_f16(
    rk_npu_iommu_domain* domain, int rows, int cols, const int8_t* codes,
    const float* row_scale, const float* col_scale, uint16_t* c) {
    (void)domain;
    return dequant_impl(rows, cols, codes, row_scale, col_scale, c);
}

extern "C" int rk_npu_rk3562_dequant_i8_f32(
    rk_npu_iommu_domain* domain, int rows, int cols, const int8_t* codes,
    const float* row_scale, const float* col_scale, float* c) {
    (void)domain;
    return dequant_impl(rows, cols, codes, row_scale, col_scale, c);
}
