#include "rk_npu_rk3562.h"
#include "rk_npu_rk3562_gemm.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <vector>

namespace {
using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

bool valid_scale(float value) {
    return value > 0.0f && std::isfinite(value);
}

bool finite_half(uint16_t value) {
    return (value & 0x7c00u) != 0x7c00u;
}

int quantize_i4(float value, float scale) {
    const float inverse = 1.0f / scale;
    const float normalized = std::clamp(std::isfinite(inverse) ? value * inverse : value / scale, -8.0f, 7.0f);
    const float lower = std::floor(normalized);
    const float fraction = normalized - lower;
    return int(lower) + (fraction > 0.5f || (fraction == 0.5f && int(lower) % 2 != 0));
}
}  // namespace

int flatquant_f32_impl(
    rk_npu_iommu_domain* domain, int M, int N, int K, const float* a, const int8_t* b,
    const float* w_scale, const rk_npu_w4a4_transform* transform,
    const rk_npu_rk3562_quant_b* packed, float* c) {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || (!b && !packed) ||
        !w_scale || !c ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(float) || uint64_t(K) * N > PTRDIFF_MAX)
        return RK_NPU_ERR_PARAM;
    for (int n = 0; n < N; ++n)
        if (!valid_scale(w_scale[n])) return RK_NPU_ERR_PARAM;
    if (!std::all_of(a, a + size_t(M) * K, [](float value) { return std::isfinite(value); }) ||
        (b && !std::all_of(b, b + size_t(K) * N,
                           [](int8_t code) { return code >= -8 && code <= 7; })))
        return RK_NPU_ERR_PARAM;

    float neg_clip = 1.0f, pos_clip = 1.0f;
    std::vector<uint16_t> transformed;
    if (transform) {
        if (transform->struct_size != sizeof(*transform)) return RK_NPU_ERR_PARAM;
        neg_clip = transform->negative_clip_ratio;
        pos_clip = transform->positive_clip_ratio;
        if (!valid_scale(neg_clip) || neg_clip > 1 || !valid_scale(pos_clip) || pos_clip > 1)
            return RK_NPU_ERR_PARAM;
        const int L = transform->left_dim;
        const int R = transform->right_dim;
        if (L || R) {
            if (L < 1 || R < 1 || L > 128 || R > 128 || L*R != K ||
                !transform->left || !transform->right)
                return RK_NPU_ERR_PARAM;
            if (uint64_t(M) * L > std::numeric_limits<int>::max()) return RK_NPU_ERR_PARAM;
            std::vector<uint16_t> input(size_t(M) * K), temp(input.size());
            std::vector<uint16_t> left(size_t(L) * L), right(size_t(R) * R);
            transformed.resize(input.size());
            std::transform(a, a + input.size(), input.begin(), float_to_half);
            for (int i = 0; i < L; ++i)
                for (int j = 0; j < L; ++j)
                    left[size_t(i) * L + j] = float_to_half(transform->left[size_t(j) * L + i]);
            std::transform(transform->right, transform->right + right.size(), right.begin(), float_to_half);
            if (!std::all_of(input.begin(), input.end(), finite_half) ||
                !std::all_of(left.begin(), left.end(), finite_half) ||
                !std::all_of(right.begin(), right.end(), finite_half))
                return RK_NPU_ERR_PARAM;
            // The left transform comes first so its intermediate rounds
            // before the right transform, matching the FlatQuant contract.
            for (int m = 0; m < M; ++m) {
                const int result = rk_npu_rk3562_f16f16f16(
                    domain, L, R, L, 1, left.data(), input.data() + size_t(m)*K,
                    RK_NPU_FUSE_NONE, nullptr, temp.data() + size_t(m)*K);
                if (result != RK_NPU_OK) return result;
            }
            if (!std::all_of(temp.begin(), temp.end(), finite_half)) return RK_NPU_ERR_PARAM;
            const int result = rk_npu_rk3562_f16f16f16(domain, M*L, R, R, 1,
                temp.data(), right.data(), RK_NPU_FUSE_NONE, nullptr, transformed.data());
            if (result != RK_NPU_OK) return result;
            if (!std::all_of(transformed.begin(), transformed.end(), finite_half)) return RK_NPU_ERR_PARAM;
        }
    }

    std::vector<int8_t> codes(size_t(M) * K);
    std::vector<float> scales(M);
    const auto value_at = [&](size_t index) {
        return transformed.empty() ? a[index] : half_to_float(transformed[index]);
    };
    for (int m = 0; m < M; ++m) {
        float min_value = 0, max_value = 0;
        for (int k = 0; k < K; ++k) {
            const float value = value_at(size_t(m)*K+k);
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
        }
        const float absmax = std::max(-min_value * neg_clip, max_value * pos_clip);
        const float scale = absmax == 0 ? 1.0f : std::max(absmax / 7, std::numeric_limits<float>::min());
        scales[m] = scale;
        for (int k = 0; k < K; ++k) {
            const size_t index = size_t(m)*K+k;
            codes[index] = int8_t(quantize_i4(value_at(index), scale));
        }
    }
    if (packed)
        return rknpu2_matmul_open::rk3562::i4_codes_packed(
            domain, M, N, K, codes.data(), scales.data(), w_scale, packed, c);
    std::vector<int32_t> sums(size_t(M)*N);
    const int result = rk_npu_rk3562_i4i4i32(domain, M, N, K, codes.data(), b, sums.data());
    if (result != RK_NPU_OK) return result;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
            c[size_t(m)*N+n] = (float(sums[size_t(m)*N+n]) * scales[m]) * w_scale[n];
    return RK_NPU_OK;
}

extern "C" int rk_npu_rk3562_flatquant_f32(
    rk_npu_iommu_domain* domain, int M, int N, int K, const float* a, const int8_t* b,
    const float* w_scale, const rk_npu_w4a4_transform* transform, float* c) try {
    return flatquant_f32_impl(domain, M, N, K, a, b, w_scale, transform, nullptr, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_flatquant_f32_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, const float* a,
    const rk_npu_rk3562_quant_b* packed, const float* w_scale,
    const rk_npu_w4a4_transform* transform, float* c) try {
    return flatquant_f32_impl(domain, M, N, K, a, nullptr, w_scale, transform, packed, c);
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_add_rmsnorm_f16(
    rk_npu_iommu_domain* domain, int M, int D, float eps, const uint16_t* x,
    const uint16_t* residual, const uint16_t* gamma, uint16_t* sum, uint16_t* norm) try {
    if (!domain || M <= 0 || D <= 0 || !valid_scale(eps) || !x || !residual ||
        !gamma || !sum || !norm || uint64_t(M)*D > PTRDIFF_MAX / sizeof(*sum))
        return RK_NPU_ERR_PARAM;
    constexpr int RowBlock = 16;
    if (!std::all_of(gamma, gamma + D, finite_half)) return RK_NPU_ERR_PARAM;
    const size_t count = size_t(M)*D;
    // The standalone DPU Add cube currently emits only one eight-channel
    // surface, so keep the residual add on the CPU until that geometry is
    // understood; the gram still runs on the NPU.
    for (size_t i = 0; i < count; ++i) {
        sum[i] = float_to_half(half_to_float(x[i]) + half_to_float(residual[i]));
        if (!finite_half(sum[i])) return RK_NPU_ERR_PARAM;
    }

    float products[RowBlock*RowBlock];
    for (size_t start = 0; start < size_t(M); start += RowBlock) {
        const int rows = int(std::min(size_t(RowBlock), size_t(M) - start));
        const uint16_t* block = sum + start*D;
        const int result = rknpu2_matmul_open::rk3562::gram_fp16(domain, rows, D, block, products);
        if (result != RK_NPU_OK) return result;
        for (int row = 0; row < rows; ++row) {
            const float inverse = 1.0f / std::sqrt(products[row*rows+row] / D + eps);
            for (int d = 0; d < D; ++d) {
                const size_t index = (start+row)*D+d;
                norm[index] = float_to_half(half_to_float(sum[index]) * inverse * half_to_float(gamma[d]));
            }
        }
    }
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_flatquant_f16(
    rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* a, const int8_t* b,
    const float* w_scale, const rk_npu_w4a4_transform* transform, uint16_t* c) try {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || !b || !w_scale || !c ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(float) || uint64_t(K) * N > PTRDIFF_MAX)
        return RK_NPU_ERR_PARAM;
    std::vector<float> input(size_t(M) * K), output(size_t(M) * N);
    std::transform(a, a + input.size(), input.begin(), half_to_float);
    const int result = rk_npu_rk3562_flatquant_f32(domain, M, N, K, input.data(), b,
                                                  w_scale, transform, output.data());
    if (result != RK_NPU_OK) return result;
    std::transform(output.begin(), output.end(), c, float_to_half);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}

extern "C" int rk_npu_rk3562_flatquant_f16_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* a,
    const rk_npu_rk3562_quant_b* packed, const float* w_scale,
    const rk_npu_w4a4_transform* transform, uint16_t* c) try {
    if (!domain || M <= 0 || N <= 0 || K <= 0 || !a || !packed || !w_scale || !c ||
        uint64_t(M) * K > PTRDIFF_MAX / sizeof(float) ||
        uint64_t(M) * N > PTRDIFF_MAX / sizeof(float) || uint64_t(K) * N > PTRDIFF_MAX)
        return RK_NPU_ERR_PARAM;
    std::vector<float> input(size_t(M) * K), output(size_t(M) * N);
    std::transform(a, a + input.size(), input.begin(), half_to_float);
    const int result = rk_npu_rk3562_flatquant_f32_packed(
        domain, M, N, K, input.data(), packed, w_scale, transform, output.data());
    if (result != RK_NPU_OK) return result;
    std::transform(output.begin(), output.end(), c, float_to_half);
    return RK_NPU_OK;
} catch (const std::bad_alloc&) {
    return RK_NPU_ERR_NOMEM;
}