#ifndef RK_NPU_RK3562_H
#define RK_NPU_RK3562_H

#include "rk_npu_matmul_f16.h"
#include "rk_npu_gdn.h"
#include "rk_npu_w4a4_linear.h"

#ifdef __cplusplus
extern "C" {

void rk_npu_set_share_c(int enable);
#endif

/* RK3562 GEMM entry points use compact row-major or batch-major host
 * pointers.  FP16/BF16 have FP32-output entries and dedicated FP16/BF16
 * output entries; INT8 has INT32 and FP32 output entries.  Floating-point
 * cross-K reduction returns partials to the CPU and accumulates them in K
 * order in FP32; INT8 accumulates modulo 2^32.  Device-side Add trees and
 * integer reductions are RK3588 features.  Transpose, positive stride,
 * padding and batch broadcast are available through the plan's run_*_ex
 * layout descriptor; native/panel layouts are not part of this API.
 * run_device_b() expects an already CNA-packed B. */

/* Single-core RK3562 INT8 GEMM, available with RK_NPU_SOC=rk3562.
 * A is M x K, B is K x N and C is M x N. All matrices are row-major
 * and must not overlap. Domain 0 is required. On error C may be partial.
 * Partial K tiles accumulate modulo 2^32.
 */
int rk_npu_rk3562_i8i8i32(rk_npu_iommu_domain* domain, int M, int N, int K,
                          const int8_t* A, const int8_t* B, int32_t* C);


/* Batch-major compact INT8 inputs, FP32 output. Conversion runs on the CPU. */
int rk_npu_rk3562_i8i8f32(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                         const int8_t* A, const int8_t* B, float* C);

/* Batch-major compact FP16 bit patterns, FP32 output. A and B may have distinct
 * values for every batch. Partial K tiles are accumulated in FP32 on the CPU.
 */
int rk_npu_rk3562_f16f16f32(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                           const uint16_t* A, const uint16_t* B, float* C);
/* Same, with B laid out as [N][K] per batch (K contiguous) instead of [K][N]. */
int rk_npu_rk3562_f16f16f32_tb(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                              const uint16_t* A, const uint16_t* B, float* C);

/* Experimental single-submit chain of independent FP16 GEMMs.
 * Each item is C[M,N] = A[M,K] @ B[K,N] with A/B FP16 and C FP32.  Every item
 * must fit one M/N/K tile (M <= 256, N <= 256, K within the selected reduction
 * tile); otherwise the call returns RK_NPU_ERR_PARAM.  Bodies are copied into
 * one regcmd arena and PC-linked, then all tasks are submitted once. */
typedef struct {
    int M, N, K;
    const uint16_t* A;  /* [M][K] */
    const uint16_t* B;  /* [K][N] */
    float* C;           /* [M][N] */
} rk_npu_rk3562_f16_chain_item;

int rk_npu_rk3562_f16_chain(rk_npu_iommu_domain* domain,
                            const rk_npu_rk3562_f16_chain_item* items, int count);

/* Reusable chain workspace.  Create pre-builds each item's plan/body and the
 * shared regcmd/task arena; run only packs A/B, submits once and collects C.
 * Item shapes must match the create call; pointers may change per run. */
typedef struct rk_npu_rk3562_f16_chain_ws rk_npu_rk3562_f16_chain_ws;

rk_npu_rk3562_f16_chain_ws* rk_npu_rk3562_f16_chain_ws_create(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_f16_chain_item* items,
    int count);
int rk_npu_rk3562_f16_chain_ws_run(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count);
/* Weight-resident variant.  create() already packed each item's B into its
 * tile buffer; run only packs A, so items[i].B may be NULL.  Use it for
 * fixed-weight multi-GEMM (MoE experts, QKV blocks) to avoid re-uploading B
 * every call.  Shapes must match create. */
int rk_npu_rk3562_f16_chain_ws_run_resident_b(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_item* items,
    int count);
/* Device-output variant: C is an FP32 NPU buffer instead of host memory.  The
 * buffer must hold the plan's padded rows (tile_m * N floats); only the first
 * M rows are meaningful.  A/B are still packed from host.  The caller owns the
 * cache sync of C. */
typedef struct {
    int M, N, K;
    const uint16_t* A;
    const uint16_t* B;
    rk_npu_mem* C;
} rk_npu_rk3562_f16_chain_dev_item;

int rk_npu_rk3562_f16_chain_ws_run_dev_c(
    rk_npu_rk3562_f16_chain_ws* ws, const rk_npu_rk3562_f16_chain_dev_item* items,
    int count);
void rk_npu_rk3562_f16_chain_ws_free(rk_npu_rk3562_f16_chain_ws* ws);


/* Batch-major BF16 bit patterns, native BF16 NPU products. Partial K tiles
 * are accumulated in FP32 on CPU. BF16 output rounds once after accumulation.
 */
int rk_npu_rk3562_bf16bf16f32(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                             const uint16_t* A, const uint16_t* B, float* C);
int rk_npu_rk3562_bf16bf16bf16(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                              const uint16_t* A, const uint16_t* B, uint16_t* C);

/* FP32 containers with the low 13 fraction bits truncated by the RK3562
 * NPU on input. Output and cross-tile accumulation use FP32.
 */
int rk_npu_rk3562_tf32tf32f32(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                             const float* A, const float* B, float* C);
/* For K <= k_tile_cap(FP16) (256 on the 256x128 path), the NPU applies
 * optional multiply/add.  With N <= 8 the result is written as FP16 directly;
 * with wider N the DPU writes the FP32 accumulator and the CPU rounds once.
 * Larger K accumulates FP32 partials in K order on the CPU and applies the
 * fused operation once after the last tile.
 */
int rk_npu_rk3562_f16f16f16(rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
                           const uint16_t* A, const uint16_t* B, rk_npu_fuse_op op,
                           const uint16_t* operand, uint16_t* C);
/* Same without the fused operand, using exact MxN tiles (no 256x128 padding). */
int rk_npu_rk3562_f16f16f16_tiled(rk_npu_iommu_domain* domain, int M, int N, int K,
                                 int batches, const uint16_t* A, const uint16_t* B,
                                 uint16_t* C);
/* Same with B as [N][K] per batch (attention key/value dot-product rows). */
int rk_npu_rk3562_f16f16f16_tb_tiled(rk_npu_iommu_domain* domain, int M, int N, int K,
                                    int batches, const uint16_t* A, const uint16_t* B,
                                    uint16_t* C);
/* Same with A in device memory ([batches][M][K] FP16, per-batch stride in
 * elements).  Nothing is copied from A to the host. */
int rk_npu_rk3562_f16f16f16_tb_tiled_device_a(
    rk_npu_iommu_domain* domain, int M, int N, int K, int batches,
    const rk_npu_mem* A, int a_batch_stride, const uint16_t* B, uint16_t* C);

/* FP16 GEMM with FP32 channel bias and tanh GELU.  The bias+GELU epilogue runs
 * on the CPU in FP32 with one final rounding; the DPU LUT path stays disabled
 * until its near-zero negative accuracy is fixed.  Returns compact FP16. */
int rk_npu_rk3562_f16_gelu(rk_npu_iommu_domain* domain, int M, int N, int K,
                         const uint16_t* A, const uint16_t* B, const float* bias, uint16_t* C);

/* Signed INT4 codes [-8,7], one code per input byte, exact accumulation using
 * the INT8 NPU kernel. Partial K tiles accumulate modulo 2^32.
 */
int rk_npu_rk3562_i4i4i32(rk_npu_iommu_domain* domain, int M, int N, int K,
                          const int8_t* A, const int8_t* B, int32_t* C);

/* W8A8 (weight_bits=8) or W4A8 (weight_bits=4), one signed code per weight byte.
 * CPU per-row quantization and per-column dequantization wrap the INT8 GEMM.
 * A_scale[M] may be NULL to compute dynamic scales. B_scale[N] is required.
 * A and both scale arrays must be finite; scales must be positive.
 */
int rk_npu_rk3562_quant_f32(rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
                           const float* A, const int8_t* B, const float* A_scale,
                           const float* B_scale, float* C);
int rk_npu_rk3562_quant_f16(rk_npu_iommu_domain* domain, int M, int N, int K, int weight_bits,
                           const uint16_t* A, const int8_t* B, const float* A_scale,
                           const float* B_scale, uint16_t* C);

/* Resident packed quantized weights.  weight_bits=4 validates [-8,7] once at
 * upload; codes still occupy one int8_t each and use the INT8 kernel.  k_tile
 * and tile_n select the GEMM tiling (0 = default); tile_n must be a multiple
 * of 16. Without a tiling the weights take the native layout of the NPU tile
 * program and every run is a plain INT8 matmul. Automatic K tiling budgets
 * for 64-row prefill blocks; larger M is split into blocks that fit the CBUF
 * without changing packed weight strides.
 * A handle matches a run when N, K, weight_bits and tiling agree.
 * GEMM scratch is reused between calls on the thread that runs it; a handle
 * is not thread-safe. */
typedef struct rk_npu_rk3562_quant_b rk_npu_rk3562_quant_b;
rk_npu_rk3562_quant_b* rk_npu_rk3562_quant_b_create(
    rk_npu_iommu_domain* domain, int N, int K, int weight_bits, int k_tile, int tile_n);
int rk_npu_rk3562_quant_b_upload(rk_npu_rk3562_quant_b* packed_b, const int8_t* B);
void rk_npu_rk3562_quant_b_free(rk_npu_rk3562_quant_b* packed_b);

/* Metadata and host round-trip for resident weights.  export writes exactly
 * info.bytes; import restores a handle from those bytes (for example to page
 * expert slots in and out of device memory).  The packed bytes are bound to
 * the handle's N, K, weight_bits and tile geometry. */
typedef struct {
    int N, K, weight_bits;
    size_t tile_n, tile_k;
    size_t segments;
    size_t bytes;
} rk_npu_rk3562_quant_b_info;
int rk_npu_rk3562_quant_b_info_get(const rk_npu_rk3562_quant_b* packed_b,
                                   rk_npu_rk3562_quant_b_info* info);
int rk_npu_rk3562_quant_b_export(const rk_npu_rk3562_quant_b* packed_b, void* host);
int rk_npu_rk3562_quant_b_import(rk_npu_rk3562_quant_b* packed_b, const void* host);
int rk_npu_rk3562_quant_f32_packed(rk_npu_iommu_domain* domain, int M, int N, int K,
                                   int weight_bits, const float* A, const float* A_scale,
                                   const rk_npu_rk3562_quant_b* B, const float* B_scale,
                                   float* C);
/* SwiGLU of a gate_up projection: C gets M rows of N / 2 floats, each
 * silu(gate) * up, with the gates in columns [0, N / 2) of B and the up inputs
 * in [N / 2, N).  The values equal C of rk_npu_rk3562_quant_f32_packed followed
 * by the library's FP32 SwiGLU kernel; the accumulators are read where the
 * core wrote them, so the 2 * N floats of a row are never stored.  N / 2 is a
 * multiple of 16 and K is at most 4096. */
int rk_npu_rk3562_quant_f32_packed_swiglu(rk_npu_iommu_domain* domain, int M, int N, int K,
                                          int weight_bits, const float* A, const float* A_scale,
                                          const rk_npu_rk3562_quant_b* B, const float* B_scale,
                                          float* C);
int rk_npu_rk3562_quant_f16_packed(rk_npu_iommu_domain* domain, int M, int N, int K,
                                   int weight_bits, const uint16_t* A, const float* A_scale,
                                   const rk_npu_rk3562_quant_b* B, const float* B_scale,
                                   uint16_t* C);

/* W4A8 gate/up and down projections use INT8 NPU GEMM. SiLU and multiplication
 * run on CPU. gate_up[K,2H] stores H gate columns then H up columns.
 * Down[H,N] is row-major. Scales are per weight column.
 */
int rk_npu_rk3562_w4a8_swiglu(rk_npu_iommu_domain* domain, int M, int H, int K,
                             const float* A, const int8_t* gate_up,
                             const float* gate_up_scale, float* middle);
int rk_npu_rk3562_w4a8_ffn(rk_npu_iommu_domain* domain, int M, int N, int K, int H,
                          const float* A, const int8_t* gate_up, const float* gate_up_scale,
                          const int8_t* down, const float* down_scale, float* C);

/* Same SwiGLU and complete FFN with resident packed weights. */
int rk_npu_rk3562_w4a8_swiglu_packed(rk_npu_iommu_domain* domain, int M, int H, int K,
                                     const float* A, const rk_npu_rk3562_quant_b* gate_up,
                                     const float* gate_up_scale, float* middle);
int rk_npu_rk3562_w4a8_ffn_packed(rk_npu_iommu_domain* domain, int M, int N, int K, int H,
                                  const float* A, const rk_npu_rk3562_quant_b* gate_up,
                                  const float* gate_up_scale,
                                  const rk_npu_rk3562_quant_b* down,
                                  const float* down_scale, float* C);

/* One batch of compact [head,token,dim] FP16 GQA/MHA/MQA, FP32 output.
 * Both matmuls run on the NPU. Softmax is CPU FP32; probabilities round to
 * FP16 before the value matmul. scale=0 selects 1/sqrt(dim).
 * causal_offset=-1 disables causal masking; otherwise query t sees keys
 * through causal_offset+t. Optional mask[queries,keys] is shared by all heads.
 * Fully masked queries produce zero. This entry point takes the full K/V.
 */
int rk_npu_rk3562_attention_f16(rk_npu_iommu_domain* domain, int query_heads, int kv_heads,
                               int queries, int keys, int dim, const uint16_t* Q,
                               const uint16_t* K, const uint16_t* V, float scale,
                               int causal_offset, const uint8_t* mask, float* output);

/* Broadcast/strided mask and FP16 output for the stateless attention entry.
 * stride values are in bytes; a zero stride means compact.  head_broadcast=1
 * shares one [queries,keys] plane across heads.  The mask element is
 * mask[head*head_stride + query*query_stride + key*key_stride]. */
typedef struct {
    size_t query_stride, key_stride, head_stride;
    int head_broadcast;
} rk_npu_rk3562_attention_mask;

int rk_npu_rk3562_attention_f16_ex(rk_npu_iommu_domain* domain, int query_heads,
                                   int kv_heads, int queries, int keys, int dim,
                                   const uint16_t* Q, const uint16_t* K, const uint16_t* V,
                                   float scale, int causal_offset, const uint8_t* mask,
                                   const rk_npu_rk3562_attention_mask* mask_layout,
                                   float* output);
int rk_npu_rk3562_attention_f16_half(rk_npu_iommu_domain* domain, int query_heads,
                                     int kv_heads, int queries, int keys, int dim,
                                     const uint16_t* Q, const uint16_t* K, const uint16_t* V,
                                     float scale, int causal_offset, const uint8_t* mask,
                                     uint16_t* output);

/* FP16 GEMM plan for repeated calls with a fixed weight.  The plan keeps the
 * CNA command templates and A/C buffers; the packed-B handle owns a
 * CNA-packed copy of B.  B is K x N FP16 row-major; C is M x N FP32.  M
 * passed to run() must not exceed the M given to create().  A packed-B
 * handle may own several GEM segments, each at most segment_bytes (512 KiB
 * by default), and maps (N tile, K tile) to the right segment; run_packed()
 * consumes the handle unchanged.  packed_b_mem() returns the first segment
 * for single-segment device access; use packed_b_segment()/segment_count()
 * for multi-segment introspection.  RK3562 has one NPU core, so the plan is
 * single-core and not thread-safe; serialize run() calls per plan.
 */
typedef struct rk_npu_rk3562_packed_b rk_npu_rk3562_packed_b;
typedef struct {
    int N, K;
    int tile_m;      /* 0 = 256, used for the K cap */
    int tile_n;      /* 0 = 128 */
    int k_tile;      /* 0 = auto */
    size_t segment_bytes; /* 0 = 512 KiB */
} rk_npu_rk3562_packed_b_config;
typedef struct {
    int N, K;
    int tile_n;
    size_t tile_k, n_tiles, k_tiles, segments;
} rk_npu_rk3562_packed_b_info;
rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create(
    rk_npu_iommu_domain* domain, int N, int K);
rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_ex(
    rk_npu_iommu_domain* domain, int N, int K, int k_tile);
rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_seg(
    rk_npu_iommu_domain* domain, int N, int K, int k_tile, size_t segment_bytes);
rk_npu_rk3562_packed_b* rk_npu_rk3562_packed_b_create_config(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_packed_b_config* config);
int rk_npu_rk3562_packed_b_info_get(const rk_npu_rk3562_packed_b* packed_b,
                                    rk_npu_rk3562_packed_b_info* info);
int rk_npu_rk3562_packed_b_upload(rk_npu_rk3562_packed_b* packed_b,
                                  const uint16_t* b);
const rk_npu_mem* rk_npu_rk3562_packed_b_mem(const rk_npu_rk3562_packed_b* packed_b);
size_t rk_npu_rk3562_packed_b_segment_count(const rk_npu_rk3562_packed_b* packed_b);
const rk_npu_mem* rk_npu_rk3562_packed_b_segment(
    const rk_npu_rk3562_packed_b* packed_b, size_t index);
void rk_npu_rk3562_packed_b_free(rk_npu_rk3562_packed_b* packed_b);

/* K policy for FP16 on the 256x128 path.  k_tile=0 selects the largest
 * reduction tile allowed by the 192 KiB A+B budget (256 for FP16; the
 * one-shot entry points apply the full table: INT8 512, FP16/BF16 256,
 * TF32 128).  k_tile>0 is explicit and must be 32-aligned for FP16 and
 * at most the cap.  k_tile=-1 requests full K in one slice, allowed only
 * when align_up(K, 32) fits the cap.  split_k>0 selects an explicit slice
 * count and is mutually exclusive with k_tile.  RK3562 has one NPU core,
 * so core_mask must be 0 or 1; the field exists for API parity.
 *
 * Plain FP16 GEMM with N >= 256, N % 8 == 0 and K % 32 == 0 defaults to the
 * vendor matmul geometry: one resident full-N B is streamed while A is split
 * into at most 384-row chunks (192 KiB CBUF).  This is selected automatically
 * when tile_m, tile_n and k_tile are left at zero.  Set wide=1 to force it
 * with explicit tile values, or wide=-1 to keep the fixed-tile path.
 * RK_NPU_GEMM_NO_WIDE=1 disables the automatic schedule globally. */
typedef struct {
    int M, N, K;
    int k_tile;
    int split_k;
    uint32_t core_mask;
    int dynamic_b;   /* 1 = allocate B staging for run_host; 0 = packed/device only */
    int tile_m;      /* 0 = 256 */
    int tile_n;      /* 0 = 128 */
    int op;          /* 0 = none, 1 = MUL, 2 = ADD (rk_npu_fuse_op) */
    int gelu;        /* 1 = FP32 bias + tanh GELU after accumulation */
    int wide;        /* 0 = auto full-N/K for plain FP16, 1 = force, -1 = disable */
} rk_npu_rk3562_gemm_config;

typedef struct {
    const uint16_t* operand;  /* same layout as C for MUL/ADD */
    const float* gelu_bias;   /* N columns for GELU */
} rk_npu_rk3562_gemm_fusion;

typedef struct {
    int M, N, K;
    int tile_m, tile_n;
    size_t tile_k, k_tiles, m_tiles, n_tiles, slots;
    int dynamic_b;
    int op, gelu;
} rk_npu_rk3562_gemm_info;

typedef struct rk_npu_rk3562_gemm_plan rk_npu_rk3562_gemm_plan;
rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create(
    rk_npu_iommu_domain* domain, int M, int N, int K);
rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_ex(
    rk_npu_iommu_domain* domain, const rk_npu_rk3562_gemm_config* config);
/* Opt-in full-N/full-K plan with native FP16 device output and packed B.
 * N >= 256 and aligned to 8, K aligned to 32. Use the device-output run
 * functions. C is row-major FP16 (M, N); chunks are contiguous and
 * plan_output_rows() covers the padded row count. Existing plan
 * constructors use the FP32 output format. */
rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device(
    rk_npu_iommu_domain* domain, int M, int N, int K);
/* Wide FP16 device plan with an optional DPU epilogue.
 * bias: FP32[N], folded into the staged epilogue operand (may be NULL).
 * fuse_residual: when non-zero, run_device_a_ep() adds a caller-supplied
 * FP16 residual tile in the same DPU pass, i.e. C = A@B + bias + residual.
 *
 * The fused ADD reads its operand in the DPU half-surface layout.  The run
 * function stages a row-major residual into that layout on the CPU; for large
 * N this staging can be slower than running the GEMM and a separate
 * rk_npu_rk3562_add_f16() device pass.  The fused path is fastest when the
 * residual is already in that layout (or for bias-only, whose tile is staged
 * once at plan creation). */
typedef struct {
    const float* bias;
    int fuse_residual;
} rk_npu_rk3562_gemm_epilogue;
rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device_ep(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_rk3562_gemm_epilogue* epilogue);
/* Same as create_f16_device_ep but keeps M exactly (no 16-row rounding).
 * Useful for small-M attention tails; M must fit the wide A chunk. */
rk_npu_rk3562_gemm_plan* rk_npu_rk3562_gemm_plan_create_f16_device_exact(
    rk_npu_iommu_domain* domain, int M, int N, int K,
    const rk_npu_rk3562_gemm_epilogue* epilogue);
int rk_npu_rk3562_gemm_plan_info(const rk_npu_rk3562_gemm_plan* plan,
                                 rk_npu_rk3562_gemm_info* info);
int rk_npu_rk3562_gemm_plan_pack_b(rk_npu_rk3562_gemm_plan* plan,
                                   const uint16_t* b);
int rk_npu_rk3562_gemm_plan_run(rk_npu_rk3562_gemm_plan* plan, int M,
                                const uint16_t* a, float* c);
int rk_npu_rk3562_gemm_plan_run_device(rk_npu_rk3562_gemm_plan* plan, int M,
                                       const uint16_t* a);
/* RK356x: write row-major FP16 C directly from the DPU. */
int rk_npu_rk3562_gemm_plan_run_f16(rk_npu_rk3562_gemm_plan* plan, int M,
                                    const uint16_t* a, uint16_t* c);
void rk_npu_rk3562_gemm_plan_set_relu(rk_npu_rk3562_gemm_plan* plan, int enable);
/* Experimental: build the plan body without submitting, for mixed PC chains. */
int rk_npu_rk3562_gemm_plan_capture_body(
    rk_npu_rk3562_gemm_plan* plan, int M, const uint16_t* a,
    uint64_t* out, size_t capacity, size_t* words);
/* Device-A variant: A is a caller-owned row-major FP16 buffer already in NPU
 * memory, padded to plan_output_rows() rows.  Both A and C stay device-side;
 * this is the pure submit path for chaining GEMMs.  The caller owns cache
 * synchronization of A and of the output buffer. */
int rk_npu_rk3562_gemm_plan_run_device_a(rk_npu_rk3562_gemm_plan* plan, int M,
                                         const rk_npu_mem* a);
/* Epilogue variant of run_device_a().  residual is a caller-owned row-major
 * FP16 M x N device tensor; it is only read when the plan was created with
 * fuse_residual.  The residual is staged in plan-owned memory, so the run
 * function synchronizes it internally. */
int rk_npu_rk3562_gemm_plan_run_device_a_ep(rk_npu_rk3562_gemm_plan* plan,
                                            int M, const rk_npu_mem* a,
                                            const rk_npu_mem* residual);
int rk_npu_rk3562_gemm_plan_run_host_a_ep(rk_npu_rk3562_gemm_plan* plan,
                                          int M, const uint16_t* a,
                                          const uint16_t* residual);
/* Packed-B device buffer of a wide device plan (created by pack_b).  The
 * layout is the CNA surface layout [n/8][k/TileK][8][TileK]; callers that
 * produce B themselves can write this buffer and skip pack_b(). */
const rk_npu_mem* rk_npu_rk3562_gemm_plan_b_mem(
    const rk_npu_rk3562_gemm_plan* plan);

/* Fused temporal self-attention core: batched multi-head QK, softmax, PV.
 * Q/K are [heads*time, qk_dim], V/out are [heads*time, v_dim].  All heads are
 * packed into one QK and one PV GEMM so the per-head task/write-back overhead
 * is amortized.  General shapes are padded to the DPU alignment internally. */
typedef struct rk_npu_tsa_f16_plan rk_npu_tsa_f16_plan;
typedef struct {
    int heads;
    int time;
    int qk_dim;
    int v_dim;
    int use_lut;   /* reserved: 0 = CPU softmax, 1 = DPU LUT softmax */
    int kv_heads;  /* 0 or heads = MHA; < heads = GQA (grouped path) */
    unsigned core_mask; /* RK3588 multi-core; RK3562 uses 1 */
    int kv_tile;   /* QK KV-length tile; 0 = one block */
    float softmax_scale; /* 0 = 1/sqrt(qk_dim) */
} rk_npu_tsa_f16_config;
rk_npu_tsa_f16_plan* rk_npu_tsa_f16_plan_create(
    rk_npu_iommu_domain* domain, const rk_npu_tsa_f16_config* config);
int rk_npu_tsa_f16_plan_run(rk_npu_tsa_f16_plan* plan,
                            const uint16_t* Q, const uint16_t* K,
                            const uint16_t* V, uint16_t* out);
/* Fast path: V is already in the plan's packed-B layout (returned by
 * v_mem()).  A producer can write that buffer directly, avoiding the
 * per-chunk row-major pack. */
const rk_npu_mem* rk_npu_tsa_f16_plan_v_mem(const rk_npu_tsa_f16_plan* plan);
/* Pack a host float32 V ([heads*time][v_dim], row-major) straight into the
 * plan's packed-B device buffer and sync it, so run_prepacked() can be used
 * without the per-call row-major pack. */
int rk_npu_tsa_f16_plan_write_v_f32(rk_npu_tsa_f16_plan* plan, const float* V);
/* Same, from a host FP16 V ([heads*time][v_stride], row stride in elements;
 * pass 0 for v_dim).  Padding v_stride away from a power of two avoids the
 * 16 KB-stride cache-set thrash in the pack transpose. */
/* Tiled V packing: write one 32-row k-block from a hot staging buffer into
 * the plan's packed-B device buffer.  Call sync_v() once after the last block
 * and use run_prepacked().  v_stride is the staging row stride in elements. */
int rk_npu_tsa_f16_plan_write_v_block(rk_npu_tsa_f16_plan* plan,
                                      const uint16_t* rows, int v_stride, int kb);
int rk_npu_tsa_f16_plan_sync_v(rk_npu_tsa_f16_plan* plan);
int rk_npu_tsa_f16_plan_write_v_h(rk_npu_tsa_f16_plan* plan, const uint16_t* V,
                                  int v_stride);
int rk_npu_tsa_f16_plan_run_prepacked(rk_npu_tsa_f16_plan* plan,
                                      const uint16_t* Q, const uint16_t* K,
                                      uint16_t* out);
/* Device-output variant: leaves the PV result in the plan's C buffer.  The
 * next NPU op can consume output_mem() directly, avoiding the 1.4 MB host
 * copy.  Rows 0..heads*time-1 are valid, row stride is aligned v_dim. */
int rk_npu_tsa_f16_plan_run_device(rk_npu_tsa_f16_plan* plan,
                                   const uint16_t* Q, const uint16_t* K);
const rk_npu_mem* rk_npu_tsa_f16_plan_output_mem(
    const rk_npu_tsa_f16_plan* plan);
void rk_npu_tsa_f16_plan_free(rk_npu_tsa_f16_plan* plan);
void rk_npu_rk3562_gemm_plan_free(rk_npu_rk3562_gemm_plan* plan);

/* Three B execution modes for the same plan.  run_host() packs B into the
 * plan workspace each call; run_packed() consumes an independently uploaded
 * packed-B handle that may be shared by several plans; run_device_b() consumes
 * a caller-owned NPU buffer already in the CNA-packed layout.  A packed-B
 * handle matches a plan when N, K and the reduction tile are equal. */
/* Host layout for the GEMM run modes.  All strides are in elements and 0
 * means compact.  transpose_a stores A as K x M; transpose_b stores B as
 * N x K and is only valid for run_host_ex (packed/device B is already in the
 * CNA layout).  b_broadcast shares one B across all batches. */
typedef struct {
    int batches;
    int transpose_a;
    int transpose_b;
    int lda, ldb, ldc;
    size_t a_batch_stride, b_batch_stride, c_batch_stride;
    int b_broadcast;
} rk_npu_rk3562_gemm_layout;

int rk_npu_rk3562_gemm_run_host_ex(rk_npu_rk3562_gemm_plan* plan, int M,
                                   const uint16_t* a, const uint16_t* b, float* c,
                                   const rk_npu_rk3562_gemm_layout* layout,
                                   const rk_npu_rk3562_gemm_fusion* fusion);
int rk_npu_rk3562_gemm_run_packed_ex(rk_npu_rk3562_gemm_plan* plan, int M,
                                     const uint16_t* a,
                                     const rk_npu_rk3562_packed_b* packed_b, float* c,
                                     const rk_npu_rk3562_gemm_layout* layout,
                                     const rk_npu_rk3562_gemm_fusion* fusion);
int rk_npu_rk3562_gemm_run_device_b_ex(rk_npu_rk3562_gemm_plan* plan, int M,
                                       const uint16_t* a, const rk_npu_mem* b, float* c,
                                       const rk_npu_rk3562_gemm_layout* layout,
                                       const rk_npu_rk3562_gemm_fusion* fusion);

int rk_npu_rk3562_gemm_run_host(rk_npu_rk3562_gemm_plan* plan, int M,
                                const uint16_t* a, const uint16_t* b, float* c);
int rk_npu_rk3562_gemm_run_packed(rk_npu_rk3562_gemm_plan* plan, int M,
                                  const uint16_t* a,
                                  const rk_npu_rk3562_packed_b* packed_b,
                                  float* c);
/* Device-output variant for a wide (full-N/full-K) plan.  It runs the same
 * GEMM but leaves C in the plan's internal buffer instead of copying it
 * to host memory.  For default plans, the buffer is FP32 row-major with N columns and
 * plan_output_rows() rows (M padded up to the plan's A chunk); consume it
 * before the next run.  It is left device-resident without a CPU cache
 * sync: call rk_npu_mem_sync(FROM_DEVICE) before reading it, or pass it
 * directly to another NPU task.  Returns RK_NPU_ERR_PARAM for non-wide
 * plans. */
int rk_npu_rk3562_gemm_run_packed_device(rk_npu_rk3562_gemm_plan* plan, int M,
                                         const uint16_t* a,
                                         const rk_npu_rk3562_packed_b* packed_b);
const rk_npu_mem* rk_npu_rk3562_gemm_plan_output_mem(
    const rk_npu_rk3562_gemm_plan* plan);
int rk_npu_rk3562_gemm_plan_output_rows(
    const rk_npu_rk3562_gemm_plan* plan);
int rk_npu_rk3562_gemm_run_device_b(rk_npu_rk3562_gemm_plan* plan, int M,
                                    const uint16_t* a, const rk_npu_mem* b,
                                    float* c);

typedef struct {
    int weight_bits; /* 4 or 8 */
    const int8_t* gate_up; /* [hidden,2*intermediate], gate columns precede up */
    const float* gate_up_scale;
    const int8_t* down; /* [intermediate,hidden] */
    const float* down_scale;
} rk_npu_rk3562_expert;

/* Compact FP32 MoE. Routes are [rows,top_k], duplicates are accumulated and
 * zero-coefficient routes are skipped. An optional shared expert has weight 1.
 * Expert projections use the INT8 NPU; quantization, SwiGLU and routing use CPU.
 */
int rk_npu_rk3562_moe_f32(rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
                          const float* input, int expert_count, const rk_npu_rk3562_expert* experts,
                          const rk_npu_rk3562_expert* shared, int top_k, const int32_t* expert_ids,
                          const float* route_weights, float* output);

/* FlatQuant FP16 or FP32 I/O, optional FP16 left^T @ X @ right transform, INT4 codes
 * multiplied by the INT8 NPU. CPU clips, quantizes and applies the scales.
 */
int rk_npu_rk3562_flatquant_f32(rk_npu_iommu_domain* domain, int M, int N, int K,
                               const float* A, const int8_t* B, const float* weight_scale,
                               const rk_npu_w4a4_transform* transform, float* C);

int rk_npu_rk3562_flatquant_f16(rk_npu_iommu_domain* domain, int M, int N, int K,
                               const uint16_t* A, const int8_t* B, const float* weight_scale,
                               const rk_npu_w4a4_transform* transform, uint16_t* C);

/* FlatQuant with resident packed INT4-range weights. */
int rk_npu_rk3562_flatquant_f32_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, const float* A,
    const rk_npu_rk3562_quant_b* B, const float* weight_scale,
    const rk_npu_w4a4_transform* transform, float* C);
int rk_npu_rk3562_flatquant_f16_packed(
    rk_npu_iommu_domain* domain, int M, int N, int K, const uint16_t* A,
    const rk_npu_rk3562_quant_b* B, const float* weight_scale,
    const rk_npu_w4a4_transform* transform, uint16_t* C);

/* Compact M x D FP16. NPU computes squared sums and adds the residual for
 * larger calls. CPU handles small residual adds and applies normalization
 * and gamma[D]. Buffers must not overlap.
 */
int rk_npu_rk3562_add_rmsnorm_f16(rk_npu_iommu_domain* domain, int M, int D, float eps,
                                 const uint16_t* input, const uint16_t* residual,
                                 const uint16_t* gamma, uint16_t* sum, uint16_t* norm);

/* Expanded Ling3 Tiny MLA without a persistent cache. Q[queries,16,192],
 * latent[keys,512], rope_key[keys,64], kv_b[16,256,512], output[queries,16,128].
 * gate[queries,16] is optional. Causal and boolean masking match Attention.
 */
int rk_npu_rk3562_mla_expanded_f16(rk_npu_iommu_domain* domain, int queries, int keys,
                                  const uint16_t* Q, const uint16_t* latent,
                                  const uint16_t* rope_key, const uint16_t* kv_b,
                                  const float* gate, int causal_offset,
                                  const uint8_t* mask, float* output);

/* Absorbed Ling3 Tiny MLA with the same host tensor layout as the expanded
 * entry point. The caller supplies the full latent and RoPE key tensors.
 */
int rk_npu_rk3562_mla_absorbed_f16(rk_npu_iommu_domain* domain, int queries, int keys,
                                  const uint16_t* Q, const uint16_t* latent,
                                  const uint16_t* rope_key, const uint16_t* kv_b,
                                  const float* gate, int causal_offset,
                                  const uint8_t* mask, float* output);

/* Resident MLA projection weights (kv_b[16,256,512]).  The handle packs the
 * expanded K/V, absorbed Q and absorbed V layouts once, so per-head calls do
 * not rebuild or re-upload them.  It retains its domain. */
typedef struct rk_npu_rk3562_mla_weights rk_npu_rk3562_mla_weights;
rk_npu_rk3562_mla_weights* rk_npu_rk3562_mla_weights_create(
    rk_npu_iommu_domain* domain, const uint16_t* kv_b);
void rk_npu_rk3562_mla_weights_free(rk_npu_rk3562_mla_weights* weights);
int rk_npu_rk3562_mla_expanded_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* weights, const float* gate, int causal_offset,
    const uint8_t* mask, float* output);
int rk_npu_rk3562_mla_absorbed_f16_packed(
    rk_npu_iommu_domain* domain, int queries, int keys, const uint16_t* Q,
    const uint16_t* latent, const uint16_t* rope_key,
    const rk_npu_rk3562_mla_weights* weights, const float* gate, int causal_offset,
    const uint8_t* mask, float* output);

/* Prequantized INT8 activations. row_scales[rows] must be finite and positive.
 * Gate/up consumes the supplied signed codes directly; down still requantizes
 * the intermediate. Routing and shared-expert semantics match moe_f32.
 */
int rk_npu_rk3562_moe_i8(rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
                        const int8_t* input, const float* row_scales, int expert_count,
                        const rk_npu_rk3562_expert* experts, const rk_npu_rk3562_expert* shared,
                        int top_k, const int32_t* expert_ids, const float* route_weights, float* output);

/* MoE with resident packed expert weights.  Both projections of an expert must
 * use the same weight_bits and the handles must match hidden/intermediate.
 * A workspace caches the two GEMM scratch sets across calls and is optional;
 * it must be created for the same hidden/intermediate and domain. */
typedef struct {
    int weight_bits; /* 4 or 8 */
    const rk_npu_rk3562_quant_b* gate_up;
    const float* gate_up_scale;
    const rk_npu_rk3562_quant_b* down;
    const float* down_scale;
} rk_npu_rk3562_expert_packed;

typedef struct rk_npu_rk3562_moe_workspace rk_npu_rk3562_moe_workspace;
rk_npu_rk3562_moe_workspace* rk_npu_rk3562_moe_workspace_create(
    rk_npu_iommu_domain* domain, int hidden, int intermediate);
void rk_npu_rk3562_moe_workspace_free(rk_npu_rk3562_moe_workspace* workspace);

int rk_npu_rk3562_moe_f32_packed(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const float* input, int expert_count, const rk_npu_rk3562_expert_packed* experts,
    const rk_npu_rk3562_expert_packed* shared, int top_k, const int32_t* expert_ids,
    const float* route_weights, float* output, rk_npu_rk3562_moe_workspace* workspace);
int rk_npu_rk3562_moe_i8_packed(
    rk_npu_iommu_domain* domain, int rows, int hidden, int intermediate,
    const int8_t* input, const float* row_scales, int expert_count,
    const rk_npu_rk3562_expert_packed* experts, const rk_npu_rk3562_expert_packed* shared,
    int top_k, const int32_t* expert_ids, const float* route_weights, float* output,
    rk_npu_rk3562_moe_workspace* workspace);

/* FP16 caches grow as needed up to the caller-provided capacity. The NPU reads
 * packed K/V directly. Append writes only new tokens and synchronizes their
 * affected 32-token blocks. Cache operations are serialized.
 * The cache retains its domain; the context must outlive the cache. Do not
 * free a cache while another call is using it. load replaces the prefix;
 * loading zero tokens clears it. truncate only changes the logical length.
 * Invalid inputs leave the cache usable. After a failed cache sync, reload
 * before reuse. Masks use [queries,current_length].
 */
typedef struct rk_npu_rk3562_kv_cache rk_npu_rk3562_kv_cache;
rk_npu_rk3562_kv_cache* rk_npu_rk3562_kv_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int kv_heads, int dim);
void rk_npu_rk3562_kv_cache_free(rk_npu_rk3562_kv_cache* cache);
/* Each input block is compact [kv_heads,tokens,dim]. */
int rk_npu_rk3562_kv_cache_load(rk_npu_rk3562_kv_cache* cache, int tokens,
                               const uint16_t* K, const uint16_t* V);
int rk_npu_rk3562_kv_cache_append(rk_npu_rk3562_kv_cache* cache, int tokens,
                                 const uint16_t* K, const uint16_t* V);
int rk_npu_rk3562_kv_cache_truncate(rk_npu_rk3562_kv_cache* cache, int length);
int rk_npu_rk3562_kv_cache_length(const rk_npu_rk3562_kv_cache* cache);
int rk_npu_rk3562_kv_cache_capacity(const rk_npu_rk3562_kv_cache* cache);
int rk_npu_rk3562_kv_cache_reserve(rk_npu_rk3562_kv_cache* cache, int capacity);
int rk_npu_rk3562_attention_cached_f16(rk_npu_rk3562_kv_cache* cache, int query_heads,
                                      int queries, const uint16_t* Q, float scale,
                                      int causal_offset, const uint8_t* mask, float* output);
int rk_npu_rk3562_kv_cache_append_run(rk_npu_rk3562_kv_cache* cache, int query_heads,
                                      int queries, const uint16_t* Q, int tokens,
                                      const uint16_t* K, const uint16_t* V, float scale,
                                      int causal_offset, const uint8_t* mask, float* output);

typedef struct rk_npu_rk3562_mla_cache rk_npu_rk3562_mla_cache;
/* Copies kv_b. absorbed=0 stores expanded K/V and projects only new tokens;
 * absorbed=1 stores latent and combined keys. Tensor shapes match the stateless MLA API.
 */
rk_npu_rk3562_mla_cache* rk_npu_rk3562_mla_cache_create(
    rk_npu_iommu_domain* domain, int capacity, int absorbed, const uint16_t* kv_b);
void rk_npu_rk3562_mla_cache_free(rk_npu_rk3562_mla_cache* cache);
int rk_npu_rk3562_mla_cache_load(rk_npu_rk3562_mla_cache* cache, int tokens,
                                const uint16_t* latent, const uint16_t* rope_key);
int rk_npu_rk3562_mla_cache_append(rk_npu_rk3562_mla_cache* cache, int tokens,
                                  const uint16_t* latent, const uint16_t* rope_key);
int rk_npu_rk3562_mla_cache_truncate(rk_npu_rk3562_mla_cache* cache, int length);
int rk_npu_rk3562_mla_cache_length(const rk_npu_rk3562_mla_cache* cache);
int rk_npu_rk3562_mla_cache_capacity(const rk_npu_rk3562_mla_cache* cache);
int rk_npu_rk3562_mla_cache_reserve(rk_npu_rk3562_mla_cache* cache, int capacity);
int rk_npu_rk3562_mla_cached_f16(rk_npu_rk3562_mla_cache* cache, int queries,
                                const uint16_t* Q, const float* gate, int causal_offset,
                                const uint8_t* mask, float* output);
int rk_npu_rk3562_mla_cache_append_run(rk_npu_rk3562_mla_cache* cache, int queries,
                                       const uint16_t* Q, int tokens,
                                       const uint16_t* latent, const uint16_t* rope_key,
                                       const float* gate, int causal_offset,
                                       const uint8_t* mask, float* output);

typedef struct {
    int tokens, key_heads, value_heads, key_dim, value_dim;
    rk_npu_gdn_precision precision;
    rk_npu_gdn_head_mapping head_mapping;
} rk_npu_rk3562_gdn_config;

/* One sequence, FP32 compact Q/K[tokens,key_heads,key_dim], V/O[tokens,
 * value_heads,value_dim], and g/beta[tokens,value_heads]. Q/K are normalized
 * and Q is unscaled. g is nonpositive (including -infinity), beta is in [0,1].
 * State is [value_heads,value_dim,key_dim]; NULL initial_state means zero.
 * State products use TF32 NPU. CPU applies decay and rank-1 state updates.
 * final_state may alias initial_state; other buffers must not overlap.
 * final_state is written only on success.
 */
int rk_npu_rk3562_gdn(rk_npu_iommu_domain* domain, const rk_npu_rk3562_gdn_config* config,
                     const float* Q, const float* K, const float* V, const float* g,
                     const float* beta, const float* initial_state, float* output, float* final_state);
/* CPU K4 convolution, SiLU and Q/K normalization feed the same recurrence.
 * Each projected row concatenates Q, K, V. stride counts FP32 elements.
 * weights[channels,4] and history[channels,3] are oldest first.
 * final_history may alias history; it is written only on success.
 */
int rk_npu_rk3562_gdn_projected(rk_npu_iommu_domain* domain,
                                const rk_npu_rk3562_gdn_config* config,
                                const float* projected, size_t stride, const float* weights,
                                const float* history, const float* g, const float* beta,
                                const float* initial_state, float* output, float* final_state,
                                float* final_history);
#ifdef __cplusplus
}
#endif

#endif