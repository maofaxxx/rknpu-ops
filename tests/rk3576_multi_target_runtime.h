/* Runtime builder for the all-NPU RK3576 multi_target graph.
 *
 * The generated graph file emits a static, self-contained PC-chained NPU
 * command stream (direct FP16 GEMM, DPU elementwise and
 * LUT activation tasks) over one device-resident arena BO.  Graph execution
 * only packs the five graph inputs into the arena, submits the prebuilt
 * chunks, and unpacks the five graph outputs. */
#ifndef RK3576_MULTI_TARGET_RUNTIME_H
#define RK3576_MULTI_TARGET_RUNTIME_H

#include "rk_npu_common.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct MtChunk {
    rk_npu_mem task{};
    uint32_t count = 0;
    unsigned stage = 0;
};

struct MtIoDesc {
    uint32_t off = 0;
    int T = 0, C = 0, P = 0;
    int transpose = 0;
    // 0: expanded, 1: dense, 2: NC1W8, 3: bit-reversed time rows.
    int dense = 0;
};

struct MtGraphRuntime {
    rk_npu_ctx* ctx = nullptr;
    rk_npu_iommu_domain* domain = nullptr;
    rk_npu_mem arena{};
    rk_npu_mem cmd{};
    std::vector<MtChunk> chunks;
    std::vector<MtIoDesc> inputs;
    std::vector<MtIoDesc> outputs;

    /* Command builder state */
    struct TaskProg {
        std::vector<uint64_t> words; /* includes 4-word trailer */
        uint32_t enable_mask = 0;
        uint32_t op_idx = 0;
        uint32_t kind = 0;
    };
    std::vector<TaskProg> tasks;
    std::vector<size_t> stage_ends;
    const uint8_t* const_base = nullptr;
    uint64_t arena_iova = 0;
    uint32_t zero_off = 0, scalar_off = 0;
    uint32_t sig_table_blob = 0, phi_table_blob = 0;
    /* Retained arena initialization data for timeout recovery. */
    std::vector<uint32_t> scalar_bits;
    std::vector<uint32_t> scalar_offsets;
    struct ConstCopy {
        uint32_t arena_off, blob_off, bytes;
    };
    std::vector<ConstCopy> const_copies;
    int cur_table = 0;

    ~MtGraphRuntime() { release(); }
    int init(rk_npu_ctx* c, rk_npu_iommu_domain* d);
    void release();
    int alloc_arena(size_t bytes);
    void* arena_ptr() { return arena.vaddr; }
};

/* builder API used by generated rk3576_multi_target_graph.cpp */
int mt_builder_begin(MtGraphRuntime* rt, const void* constants,
                     uint32_t zero_off, uint32_t scalar_off,
                     uint32_t sig_table_blob, uint32_t phi_table_blob);
void mt_const_copy(MtGraphRuntime* rt, uint32_t arena_off,
                   uint32_t blob_off, uint32_t bytes);
int mt_emit_gemm(MtGraphRuntime* rt, int M, int K, int N,
                 uint32_t a_off, uint32_t w_off, uint32_t c_off);
int mt_emit_gemm_half(MtGraphRuntime* rt, int M, int K, int N,
                      uint32_t a_off, uint32_t w_off, uint32_t c_off);
// Direct FP16 NC1W8 writeback with a physical time extent larger than M.
int mt_emit_gemm_half_native8(MtGraphRuntime* rt,int M,int K,int N,int physical_width,
                              uint32_t a_off,uint32_t w_off,uint32_t c_off);
int mt_emit_native8_to_dense(MtGraphRuntime* rt,int time,int channels,int physical_width,
                             uint32_t src_off,uint32_t dst_off);
int mt_emit_convert(MtGraphRuntime* rt, int nf,
                    uint32_t src_off, uint32_t dst_off);
int mt_emit_copy(MtGraphRuntime* rt, int nh,
                 uint32_t src_off, uint32_t dst_off);
int mt_emit_ew(MtGraphRuntime* rt, int op, int nh,
               uint32_t a_off, uint32_t b_off, uint32_t dst_off);
int mt_emit_scale(MtGraphRuntime* rt, int nh, uint32_t src_off,
                  uint32_t scalar_bits, uint32_t dst_off);
int mt_emit_scalar_ew(MtGraphRuntime* rt,int op,int nh,uint32_t src_off,
                      uint32_t scalar_bits,uint32_t dst_off);
int mt_emit_prelu(MtGraphRuntime* rt, int nh, uint32_t src_off,
                  uint32_t scalar_bits, uint32_t dst_off);
int mt_emit_lut(MtGraphRuntime* rt, int mode, int nh,
                uint32_t src_off, uint32_t dst_off);
int mt_add_input(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose);
int mt_add_output(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose);
int mt_add_input_dense(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose=0,int layout=1);
int mt_add_output_dense(MtGraphRuntime* rt, uint32_t off, int T, int C, int P, int transpose=0,int layout=1);
int mt_add_input_native8(MtGraphRuntime* rt, uint32_t off, int T, int C, int physical_width, int transpose);
int mt_add_output_native8(MtGraphRuntime* rt, uint32_t off, int T, int C, int physical_width, int transpose);
int mt_builder_finish(MtGraphRuntime* rt);

extern "C" size_t mt_graph_arena_bytes(void);
extern "C" size_t mt_graph_constants_bytes(void);
extern "C" int mt_graph_init(MtGraphRuntime* rt, const void* constants);
extern "C" int mt_graph_run(MtGraphRuntime* rt, void* arena, const void* constants,
                            const float* const* inputs, float* const* outputs);
/* Same submission and retry policy, with vectorized expanded-half I/O packing
 * on AArch64. Intended for finite FP32 inference tensors. */
extern "C" int mt_graph_run_fast(MtGraphRuntime* rt, void* arena, const void* constants,
                                 const float* const* inputs, float* const* outputs);
extern "C" int mt_graph_run_half(MtGraphRuntime* rt, void* arena, const void* constants,
                                 const uint16_t* const* inputs, uint16_t* const* outputs);

/* lightweight profiling counters for the test harness */
extern "C" void mt_prof_reset(void);
extern "C" void mt_prof_dump(void);

#endif
