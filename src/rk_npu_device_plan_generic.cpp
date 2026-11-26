/* Generic implementation of the common FP16 device-plan API for SoC
 * backends that do not provide a native wide device-output datapath.  It is
 * built on the portable rk_npu_matmul_f16 plan and keeps the same C ABI:
 * the caller sees row-major A and row-major FP16 C in device memory.
 *
 * Correctness first: A and the epilogue operand are staged on the CPU through
 * the portable packers, and C is unpacked to a row-major device buffer.  A
 * native backend (rk3562) overrides this file entirely. */
#include "rk_npu_matmul_f16.h"
#include "rk_npu_common.h"
#include "rk_npu_half_bits.h"
#include "rk_npu_internal.h"
#include "rk_npu_attention_f16.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

using rknpu2_matmul_open::bits::float_to_half;

struct rk_npu_matmul_f16_device_plan {
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_matmul_f16_config cfg{};
    rk_npu_matmul_f16_plan* plan = nullptr;
    rk_npu_mem a{}, b{}, c{}, operand{}, out{};
    std::vector<float> bias;
    int M = 0, N = 0, K = 0;
    bool fuse = false;
    bool ready_b = false;
};

extern "C" rk_npu_matmul_f16_device_plan* rk_npu_matmul_f16_device_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_matmul_f16_epilogue* epilogue) {
    if (!domain || !domain->ctx || M <= 0 || N <= 0 || K <= 0 || !epilogue)
        return nullptr;
    const bool fuse = epilogue->fuse_residual != 0 || epilogue->bias != nullptr;
    auto* p = new (std::nothrow) rk_npu_matmul_f16_device_plan{};
    if (!p) return nullptr;
    p->domain = domain;
    p->M = M; p->N = N; p->K = K;
    p->fuse = fuse;
    if (epilogue->bias) p->bias.assign(epilogue->bias, epilogue->bias + N);
    rk_npu_matmul_f16_config_init(&p->cfg, M, N, K,
                                  fuse ? RK_NPU_FUSE_ADD : RK_NPU_FUSE_NONE);
    p->cfg.core_mask = 7;
    p->cfg.a_layout = RK_NPU_F16_A_LAYOUT_NORMAL;
    p->cfg.d_layout = RK_NPU_F16_D_LAYOUT_NORMAL_PADDED;
    p->cfg.n_tile = 0;
    rk_npu_matmul_sizes sz{};
    if (rk_npu_matmul_f16_query(&p->cfg, &sz)) goto fail;
    if (rk_npu_mem_alloc(domain, sz.input_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->a))
        goto fail;
    if (rk_npu_mem_alloc(domain, sz.weight_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->b))
        goto fail;
    if (rk_npu_mem_alloc(domain, sz.output_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->c))
        goto fail;
    if (sz.operand_bytes &&
        rk_npu_mem_alloc(domain, sz.operand_bytes, RK_NPU_MEM_DATA_DEFAULT, &p->operand))
        goto fail;
    if (rk_npu_mem_alloc(domain, size_t(M) * N * sizeof(uint16_t),
                         RK_NPU_MEM_DATA_DEFAULT, &p->out))
        goto fail;
    p->plan = rk_npu_matmul_f16_prepare(domain, &p->cfg);
    if (!p->plan) goto fail;
    return p;
fail:
    rk_npu_matmul_f16_device_plan_free(p);
    return nullptr;
}

static int stage_epilogue(rk_npu_matmul_f16_device_plan* p,
                          const uint16_t* residual) {
    if (!p->fuse) return RK_NPU_OK;
    std::vector<uint16_t> tile(size_t(p->M) * size_t(p->N));
    for (int i = 0; i < p->M; ++i) {
        for (int j = 0; j < p->N; ++j) {
            float v = p->bias.empty() ? 0.0f : p->bias[size_t(j)];
            if (residual)
                v += rknpu2_matmul_open::bits::half_to_float(
                    residual[size_t(i) * p->N + j]);
            tile[size_t(i) * p->N + j] = float_to_half(v);
        }
    }
    if (rk_npu_matmul_f16_pack_operand(&p->cfg, tile.data(), &p->operand))
        return RK_NPU_ERR_PARAM;
    return rk_npu_mem_sync(p->domain->ctx, &p->operand, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_matmul_f16_device_plan_pack_b(
    rk_npu_matmul_f16_device_plan* p, const uint16_t* B) {
    if (!p || !p->plan || !B) return RK_NPU_ERR_PARAM;
    if (rk_npu_matmul_f16_pack_b(&p->cfg, B, &p->b)) return RK_NPU_ERR_PARAM;
    if (rk_npu_mem_sync(p->domain->ctx, &p->b, RK_NPU_SYNC_TO_DEVICE))
        return RK_NPU_ERR_IO;
    p->ready_b = true;
    return RK_NPU_OK;
}

static int run_common(rk_npu_matmul_f16_device_plan* p, int M,
                      const uint16_t* A, const uint16_t* residual) {
    if (!p || !p->plan || !p->ready_b || M <= 0 || M > p->M) return RK_NPU_ERR_PARAM;
    if (rk_npu_matmul_f16_pack_a(&p->cfg, A, &p->a)) return RK_NPU_ERR_PARAM;
    if (rk_npu_mem_sync(p->domain->ctx, &p->a, RK_NPU_SYNC_TO_DEVICE))
        return RK_NPU_ERR_IO;
    const int stage = stage_epilogue(p, residual);
    if (stage != RK_NPU_OK) return stage;
    if (rk_npu_matmul_f16_run(p->domain->ctx, p->plan, &p->a, &p->b,
                              p->fuse ? &p->operand : nullptr, &p->c))
        return RK_NPU_ERR_SUBMIT;
    if (rk_npu_mem_sync(p->domain->ctx, &p->c, RK_NPU_SYNC_FROM_DEVICE))
        return RK_NPU_ERR_IO;
    auto* dst = static_cast<uint16_t*>(p->out.vaddr);
    if (rk_npu_matmul_f16_unpack_d(&p->cfg, &p->c, dst)) return RK_NPU_ERR_PARAM;
    /* The caller may hand this buffer straight to another NPU task. */
    return rk_npu_mem_sync(p->domain->ctx, &p->out, RK_NPU_SYNC_TO_DEVICE);
}

extern "C" int rk_npu_matmul_f16_device_plan_run_host_a(
    rk_npu_matmul_f16_device_plan* p, int M, const uint16_t* A,
    const uint16_t* residual) {
    if (!p || !A) return RK_NPU_ERR_PARAM;
    return run_common(p, M, A, residual);
}

extern "C" int rk_npu_matmul_f16_device_plan_run_device_a(
    rk_npu_matmul_f16_device_plan* p, int M, const rk_npu_mem* A,
    const rk_npu_mem* residual) {
    if (!p || !A || A->iommu_domain_id != p->domain->id) return RK_NPU_ERR_PARAM;
    const size_t bytes = size_t(M) * size_t(p->K) * sizeof(uint16_t);
    if (A->size < bytes) return RK_NPU_ERR_PARAM;
    std::vector<uint16_t> host_a(bytes / 2);
    std::memcpy(host_a.data(), A->vaddr, bytes);
    std::vector<uint16_t> host_r;
    const uint16_t* rptr = nullptr;
    if (p->fuse && residual) {
        const size_t rbytes = size_t(M) * size_t(p->N) * sizeof(uint16_t);
        if (residual->size < rbytes) return RK_NPU_ERR_PARAM;
        host_r.resize(rbytes / 2);
        std::memcpy(host_r.data(), residual->vaddr, rbytes);
        rptr = host_r.data();
    }
    return run_common(p, M, host_a.data(), rptr);
}

extern "C" const rk_npu_mem* rk_npu_matmul_f16_device_plan_output_mem(
    const rk_npu_matmul_f16_device_plan* p) {
    return p ? &p->out : nullptr;
}

extern "C" int rk_npu_matmul_f16_device_plan_output_rows(
    const rk_npu_matmul_f16_device_plan* p) {
    return p ? p->M : 0;
}

extern "C" void rk_npu_matmul_f16_device_plan_free(
    rk_npu_matmul_f16_device_plan* p) {
    if (!p) return;
    if (p->plan) rk_npu_matmul_f16_plan_free(p->plan);
    if (p->a.handle) rk_npu_mem_free(p->domain->ctx, &p->a);
    if (p->b.handle) rk_npu_mem_free(p->domain->ctx, &p->b);
    if (p->c.handle) rk_npu_mem_free(p->domain->ctx, &p->c);
    if (p->operand.handle) rk_npu_mem_free(p->domain->ctx, &p->operand);
    if (p->out.handle) rk_npu_mem_free(p->domain->ctx, &p->out);
    delete p;
}

extern "C" int rk_npu_attention_f16_run_compact(
    rk_npu_iommu_domain* domain, int heads, int kv_heads, int queries,
    int keys, int dim, const uint16_t* Q, const uint16_t* K,
    const uint16_t* V, float scale, uint16_t* output) {
    if (!domain || heads <= 0 || kv_heads <= 0 || queries <= 0 ||
        keys <= 0 || dim <= 0 || !Q || !K || !V || !output)
        return RK_NPU_ERR_PARAM;
    rk_npu_attention_f16_config cfg;
    rk_npu_attention_f16_config_init(&cfg);
    cfg.query_heads = heads;
    cfg.kv_heads = kv_heads;
    cfg.head_dim = dim;
    cfg.max_query_rows = queries;
    cfg.kv_tile = 256;
    cfg.initial_capacity = (keys + 31) / 32 * 32;
    cfg.max_capacity = cfg.initial_capacity;
    cfg.core_mask = 7;
    cfg.flags = RK_NPU_ATTENTION_F16_STABLE_SOFTMAX;
    cfg.mask_mode = RK_NPU_ATTENTION_F16_NO_MASK;
    cfg.softmax_scale = scale;
    rk_npu_attention_f16_cache* cache = nullptr;
    rk_npu_attention_f16_workspace* work = nullptr;
    int rc = rk_npu_attention_f16_cache_create(domain, &cfg, &cache);
    if (!rc) rc = rk_npu_attention_f16_cache_reserve(domain->ctx, cache,
                                                    cfg.initial_capacity);
    if (!rc) rc = rk_npu_attention_f16_cache_load(domain->ctx, cache, K, V, keys);
    if (!rc) rc = rk_npu_attention_f16_prepare(domain, &cfg, &work);
    if (!rc) rc = rk_npu_attention_f16_prepare_query(domain->ctx, work, cache,
                                                     queries, 0);
    if (!rc) rc = rk_npu_attention_f16_run_half(domain->ctx, work, cache, Q,
                                                queries, 0, output, nullptr,
                                                nullptr);
    if (work) rk_npu_attention_f16_workspace_free(work);
    if (cache) rk_npu_attention_f16_cache_free(cache);
    return rc;
}
