#include "rk_npu_matmul_f16.h"
#include "rk_npu_gemm_epilogue_f16.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"

#include <algorithm>
#include <new>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <vector>

using rknpu2_matmul_open::bits::half_to_float;
// Adapt the RK356x GEMM backend to the common row-major device buffer ABI.
// The epilogue and layout conversion are staged on the host.
int rk356x_gemm_epilogue_repack(rk_npu_gemm_epilogue_f16*, const uint16_t*);

int rk356x_gemm_epilogue_run_rows(rk_npu_gemm_epilogue_f16*, int, const uint16_t*, float*);

struct rk_npu_matmul_f16_device_plan {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_gemm_epilogue_config config{};
    rk_npu_gemm_epilogue_f16* gemm = nullptr;
    rk_npu_mem out{};
    std::vector<float> bias, result;
    std::vector<uint16_t> input;
    bool fuse_residual = false;
    bool ready = false;
};

extern "C" rk_npu_matmul_f16_device_plan* rk_npu_matmul_f16_device_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_matmul_f16_epilogue* epilogue) {
    if (!domain || !domain->ctx || !epilogue || M <= 0 || N <= 0 || K <= 0 ||
        int64_t(M) * N > INT32_MAX)
        return nullptr;
    auto* plan = new (std::nothrow) rk_npu_matmul_f16_device_plan;
    if (!plan) return nullptr;
    plan->domain = domain;
    plan->config = {M, N, K, RK_NPU_GEMM_ACT_NONE};
    plan->fuse_residual = epilogue->fuse_residual != 0;
    try {
        if (epilogue->bias) plan->bias.assign(epilogue->bias, epilogue->bias + N);
        plan->input.resize(size_t(M) * K);
        plan->result.resize(size_t(M) * N);
    } catch (...) {
        rk_npu_matmul_f16_device_plan_free(plan);
        return nullptr;
    }
    if (rk_npu_mem_alloc(domain, size_t(M) * N * sizeof(uint16_t),
                         RK_NPU_MEM_DATA_DEFAULT, &plan->out)) {
        rk_npu_matmul_f16_device_plan_free(plan);
        return nullptr;
    }
    return plan;
}

extern "C" int rk_npu_matmul_f16_device_plan_pack_b(
    rk_npu_matmul_f16_device_plan* plan, const uint16_t* B) {
    if (!plan || !B) return RK_NPU_ERR_PARAM;
    if (plan->gemm) {
        const int rc = rk356x_gemm_epilogue_repack(plan->gemm, B);
        plan->ready = rc == RK_NPU_OK;
        return rc;
    }
    const rk_npu_gemm_epilogue_weights weights{B, plan->bias.empty() ? nullptr : plan->bias.data(), nullptr};
    auto* gemm = rk_npu_gemm_epilogue_f16_create(plan->domain, &plan->config, &weights);
    if (!gemm) return RK_NPU_ERR_NOMEM;
    plan->gemm = gemm;
    plan->ready = true;
    return RK_NPU_OK;
}

extern "C" int rk_npu_matmul_f16_device_plan_run_host_a(
    rk_npu_matmul_f16_device_plan* plan, int M, const uint16_t* A,
    const uint16_t* residual) {
    if (!plan || !plan->ready || !A || M <= 0 || M > plan->config.M)
        return RK_NPU_ERR_PARAM;
    if (M < plan->config.M) {
        auto tail = std::copy_n(A, size_t(M) * plan->config.K, plan->input.begin());
        std::fill(tail, plan->input.end(), uint16_t(0));
        A = plan->input.data();
    }
    int rc = rk356x_gemm_epilogue_run_rows(plan->gemm, plan->config.M, A, plan->result.data());
    if (rc) return rc;
    auto* out = static_cast<uint16_t*>(plan->out.vaddr);
    const size_t count = size_t(M) * plan->config.N;
    size_t i = 0;
#if defined(__aarch64__)
    if (!plan->fuse_residual || !residual) {
        for (; i + 8 <= count; i += 8) {
            const float32x4_t lo = vld1q_f32(plan->result.data() + i);
            const float32x4_t hi = vld1q_f32(plan->result.data() + i + 4);
            vst1q_u16(out + i, vreinterpretq_u16_f16(
                vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))));
        }
    }
#endif
    for (; i < count; ++i) {
        float value = plan->result[i];
        if (plan->fuse_residual && residual) value += half_to_float(residual[i]);
        out[i] = rknpu2_matmul_open::bits::float_to_half(value);
    }
    return rk_npu_mem_sync(plan->domain->ctx, &plan->out, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_matmul_f16_device_plan_run_device_a(
    rk_npu_matmul_f16_device_plan* plan, int M, const rk_npu_mem* A,
    const rk_npu_mem* residual) {
    if (!plan || !A || M <= 0 || M > plan->config.M ||
        !A->vaddr || A->iommu_domain_id != plan->domain->id ||
        A->size < size_t(M) * plan->config.K * sizeof(uint16_t))
        return RK_NPU_ERR_PARAM;
    if (plan->fuse_residual && residual &&
        (!residual->vaddr || residual->iommu_domain_id != plan->domain->id ||
         residual->size < size_t(M) * plan->config.N * sizeof(uint16_t)))
        return RK_NPU_ERR_PARAM;
    auto* ctx = plan->domain->ctx;
    int rc = rk_npu_mem_sync(ctx, A, RK_NPU_SYNC_FROM_DEVICE);
    if (rc) return rc;
    const uint16_t* host_residual = nullptr;
    if (plan->fuse_residual && residual) {
        rc = rk_npu_mem_sync(ctx, residual, RK_NPU_SYNC_FROM_DEVICE);
        if (rc) return rc;
        host_residual = static_cast<const uint16_t*>(residual->vaddr);
    }
    return rk_npu_matmul_f16_device_plan_run_host_a(
        plan, M, static_cast<const uint16_t*>(A->vaddr), host_residual);
}

extern "C" const rk_npu_mem* rk_npu_matmul_f16_device_plan_output_mem(
    const rk_npu_matmul_f16_device_plan* plan) {
    return plan ? &plan->out : nullptr;
}

extern "C" int rk_npu_matmul_f16_device_plan_output_rows(
    const rk_npu_matmul_f16_device_plan* plan) {
    return plan ? plan->config.M : 0;
}

extern "C" void rk_npu_matmul_f16_device_plan_free(rk_npu_matmul_f16_device_plan* plan) {
    if (!plan) return;
    rk_npu_gemm_epilogue_f16_free(plan->gemm);
    if (plan->out.handle) rk_npu_mem_free(plan->domain->ctx, &plan->out);
    delete plan;
}
