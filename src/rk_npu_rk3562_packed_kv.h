#ifndef RK_NPU_RK3562_PACKED_KV_H
#define RK_NPU_RK3562_PACKED_KV_H

#include "rk_npu_common.h"

namespace rknpu2_matmul_open::rk3562 {

constexpr size_t KvTile = 32;

// Token blocks are outermost, so an append syncs a contiguous range per head.
class PackedKv {
public:
    PackedKv() = default;
    ~PackedKv();
    PackedKv(const PackedKv&) = delete;
    PackedKv& operator=(const PackedKv&) = delete;

    int allocate(rk_npu_iommu_domain* domain, int heads, int capacity, int channels, bool key, bool wide);
    int copy_to(PackedKv& dst, int capacity, int tokens, bool wide) const;
    bool wide() const { return wide_; }
    void swap(PackedKv& other) noexcept;
    void write(int head, int start, int tokens, const uint16_t* rows);
    int sync(int head, int start, int tokens) const;
    uint64_t dma_address(int head, size_t n, size_t k) const;
    size_t tile_n() const { return tile_n_; }
    size_t tile_k() const { return tile_k_; }
    bool matches(rk_npu_iommu_domain* domain, int head, int n, int k) const;

private:
    size_t tile_offset(int head, size_t n, size_t k) const;

    rk_npu_iommu_domain* domain_ = nullptr;
    rk_npu_ctx* ctx_ = nullptr;
    rk_npu_mem memory_{};
    int heads_ = 0, capacity_ = 0, channels_ = 0;
    size_t token_blocks_ = 0, channel_blocks_ = 0;
    size_t tile_n_ = KvTile, tile_k_ = KvTile;
    size_t token_tile() const { return key_ ? tile_n_ : tile_k_; }
    size_t channel_tile() const { return key_ ? tile_k_ : tile_n_; }
    size_t tile_bytes() const { return tile_n_ * tile_k_ * sizeof(uint16_t); }
    bool key_ = false;
    bool wide_ = false;
};

// Mutable tile scratch, private to one serialized cache. Buffers are
// allocated lazily and reused across heads of one GEMM stage.
class PackedGemmWorkspace {
public:
    PackedGemmWorkspace() = default;
    ~PackedGemmWorkspace();
    PackedGemmWorkspace(const PackedGemmWorkspace&) = delete;
    PackedGemmWorkspace& operator=(const PackedGemmWorkspace&) = delete;

    int run(rk_npu_iommu_domain* domain, int M, int N, int K,
            const uint16_t* a, const PackedKv& b, int head, float* c);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Device-resident single-submit QK -> DPU/CNA Softmax -> PV chain for one KV group.
// Reuses all device scratch, command buffers, and task descriptors across calls.
class ResidentAttentionChain {
public:
    ResidentAttentionChain() = default;
    ~ResidentAttentionChain();
    ResidentAttentionChain(const ResidentAttentionChain&) = delete;
    ResidentAttentionChain& operator=(const ResidentAttentionChain&) = delete;

    // Returns RK_NPU_OK on success. Mask buffers (optional) are host-staged only
    // when has_mask is true; otherwise the unmasked decode hot path runs with
    // zero mask overhead.
    int run(rk_npu_iommu_domain* domain, int rows, int keys, int dim, int value_dim,
            const uint16_t* q_scaled_rowmajor, const PackedKv& packed_key,
            const PackedKv& packed_value, int kv_head,
            const uint8_t* allowed_mask, float* output_rowmajor);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace rknpu2_matmul_open::rk3562
#endif
