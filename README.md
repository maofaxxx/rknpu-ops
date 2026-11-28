# rknpu2_matmul_open

[![Proudly Vibe Coded - Plasma Mix](https://vibecoded.fyi/badges/flat/main/proudly-vibe-coded-plasma-mix.svg)](https://vibecoded.fyi/)
[![Coded with Codex](https://vibecoded.fyi/badges/flat/agents/codex.svg)](https://vibecoded.fyi/)

Fully open source high-performance matrix multiplication library for LLM inference for the RK3588 RKNPU2.

## Features

- fp16/bf16/tf32 batched matmul kernels
- w8a8 int8 per-channel per-token quantized matmul kernel, with hardware weight (de)compression support
- w4a8 per-channel per-token quantized matmul kernel implemented with Mixed-precision Split-activation Decomposition
- w4a4 FlatQuant linear kernel
- Fused W4A8 gate/up projection, SwiGLU and Down with row-scale reuse
- w8a8/w4a8 quantized MoE kernel
- Very fast fused fp16 GQA (MHA, MQA) kernel
- Fast fused fp16 MLA/gated MLA kernel, supporting both expanded and absorbed mode
- Scalar-gated DeltaNet prefill with TF32 products, FP32 state, strided projected inputs and fused CPU Conv/SiLU/QK normalization
- Native FP16 KV cache load, append, reserve and stable-softmax truncation
- Optional Perfetto tracing for operator, submission and CPU-stage profiling
- Optimized performance (at least I tried to do so)
- Some of these kernels support auto-tuning for even better performance
- Load-only tuning cache APIs and immutable W4 weight profiles for predictable inference setup

## Usage

Build on RK3588 using the commands below. See [MM/BMM](docs/MM.md),
[Attention](docs/ATTENTION.md), [MLA](docs/MLA.md), [GDN](docs/GDN.md) and
[typed GEMM](docs/API.md) for API examples and tensor layouts.
The [kernel programming Wiki](https://github.com/happyme531/rknpu2_matmul_open/wiki)
describes register configuration and kernel development.

### Tuning and inference setup

Run tuning explicitly during preparation and retain the resulting strategies for inference. W8 callers can use `rk_npu_matmul_autotune_cache_load`; W4 callers can copy an immutable profile from uploaded weights and use `rk_npu_w4a8_autotune_cache_load_profile_ex`. The W4 profile keeps the certified partitions and cache identity after the original CPU codes/scales are released, so a new M lookup needs no weight reload or scan. A cache miss is reported to the caller; these load-only APIs do not search or write cache files.

Tune using the same CPU affinity, NPU mask and operator configuration as inference, and check cache results before quoting tuned throughput. W4 `verbose=2` displays candidate progress, the current best complete-call time and elapsed time; `verbose=1` retains individual candidate data. See [the cache API](docs/API.md#load-only-w4-cache-with-resident-weight-profiles).

## Limitations

- This is a experimental project; APIs and supported configurations may change.
- The code may be buggy.
- Memory usage may be larger than needed (shouldn't be disastrous)

## TODO

- Optimized internal memory usage
- Add support for mainline `rocket` kernel driver
- More fused kernels
- Finding if more existing CPU processing can be offloaded to NPU
- Write a research paper if possible

## License

Original contributions to this project are licensed under the
[GNU Affero General Public License, version 3 only](LICENSE)
(`AGPL-3.0-only`). The software is provided without warranty.

Third-party material retains its applicable rights and licensing terms.
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and the
outstanding upstream licensing clarification.

## References

**RK3588 and NPU software**

- Rockchip RK3588 Technical Reference Manual V1.0 — [Part 1](https://dl.khadas.com/products/edge2/datasheet/rockchip-rk3588-trm-v1.0-part1.pdf) and [Part 2](https://dl.khadas.com/products/edge2/datasheet/rockchip-rk3588-trm-v1.0-part2.pdf), hosted by Khadas; SoC architecture and register documentation.
- [allbilly/rk3588](https://github.com/allbilly/rk3588) — RK3588 NPU programming examples, including FP16 and INT8 matrix multiplication.
- [allbilly/npu](https://github.com/allbilly/npu) — C userspace driver and operator examples for the RK3588 NPU.
- [allbilly/rknpu_driver](https://github.com/allbilly/rknpu_driver) — RKNPU kernel driver source.
- [mtx512/rk3588-npu](https://github.com/mtx512/rk3588-npu) — RK3588 NPU matrix multiplication examples and LLM integration experiments.
- [Mesa Rocket](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/gallium/drivers/rocket) ([GitHub mirror](https://github.com/chaotic-cx/mesa-mirror/tree/main/src/gallium/drivers/rocket)) — Mesa's Gallium NPU backend for RK3588.
- [Armbian linux-rockchip](https://github.com/armbian/linux-rockchip) — Rockchip Linux kernel tree used by Armbian, including RKNPU, DRM/GEM and DMA buffer interfaces.
- [Ling-3.0-tiny-RKNN / Ling3RKNN](https://huggingface.co/Sariel00/Ling-3.0-tiny-RKNN) — C++ Ling-3.0-tiny inference engine for RK3588, including quantized linear and MoE execution; the public project corresponding to the local MindNano reference snapshot.

**Accelerator architecture and compilers**

- NVDLA — [Documentation](https://github.com/nvdla/doc), [hardware](https://github.com/nvdla/hw), [software](https://github.com/nvdla/sw) and [virtual platform](https://github.com/nvdla/vp) for the NVIDIA Deep Learning Accelerator.
- [soDLA](https://github.com/soDLA-publishment/soDLA) — Chisel implementation of NVDLA with Chipyard integration.
- [ONNC](https://github.com/ONNC/onnc) — ONNX compilation framework for deep learning accelerators, including an NVDLA backend.

---
## Implementation overview

Open userspace matrix multiplication for the **RK3588 RKNPU2**, with direct
register programming through the Linux `rknpu` DRM driver. The library does
not require `librknnrt.so`, an RKNN model, or the RKNN compiler. Its main focus
is matrix multiplication for LLM inference.

The NPU executes matrix products; CPU OpenMP/NEON kernels handle packing,
quantization, split-K reduction and output conversion. Prepared weights and
workspaces can be reused across calls.

Typed W8A8 also has optional NPU split-K reduction and dequantization, both
disabled by default. Set `RK_NPU_I8_NPU_REDUCE=1` before tuning and creating
workspaces to use an INT32 DPU accumulation chain. Add
`RK_NPU_W8A8_NPU_DEQUANT=1` to perform dequantization on the NPU using
**FP16-rounded scales**; enabling dequantization also enables the chain.
The switches apply to uncompressed W8 weights with `M<=128`, `K<=131071`;
raw INT8 output supports the reduction switch. Existing layout recipes remain
available, and each backend has a distinct tuning cache identity. For limits
and precision details, see [the typed API header](include/rk_npu_quant_matmul.h).
The optional chain packs all dynamic FP16/FP32 K slices in one CPU parallel
region. NPU dequantization reuses synchronized channel coefficients while
their contents remain unchanged; switching weights refreshes them. See the
the historical optimization measurements (`w8a8_dpu_simple_opt_2026-09-29.md`).
Runtime settings are described in [ENV.md](ENV.md) and the operator guides.

## Supported interfaces

| Interface | Public header | Notes |
| --- | --- | --- |
| Typed W8A8 GEMM | [rk_npu_quant_matmul.h](include/rk_npu_quant_matmul.h) | INT8 → INT32, or FP16/FP32 input/output with dynamic or supplied per-token activation scales; autotuning and lossless DCOMP weights |
| Integer W4A4 | [rk_npu_matmul_i4.h](include/rk_npu_matmul_i4.h) | Signed INT4 × INT4 → INT32, certified INT16 partial bounds and split-K |
| Floating W4A8 | [rk_npu_w4a8.h](include/rk_npu_w4a8.h) | Packed INT4 weights, dynamic INT8 activations, FP16/FP32 output |
| W4A8 autotuning | [rk_npu_w4a8_tune.h](include/rk_npu_w4a8_tune.h) | Weight-aware tile/layout search and strategy caches |
| FlatQuant W4A4 Linear | [rk_npu_w4a4_linear.h](include/rk_npu_w4a4_linear.h) | NPU FP16 transforms followed by INT4 execution |
| Fused W4A8 gate/up + SwiGLU / FFN | [rk_npu_w4a8.h](include/rk_npu_w4a8.h) | `rk_npu_w4a8_run_swiglu_f32` or `rk_npu_w4a8_run_ffn_f32`: compact FP32 middle, two-wave CPU fusion and optional Down scale reuse |
| Routed W8/W4 MoE | [rk_npu_moe_w8.h](include/rk_npu_moe_w8.h) | SwiGLU experts, joint routed W4/shared W8, and packed routed slots; [MoE guide](docs/MOE.md) |
| Raw FP16 GEMM/BMM | [rk_npu_matmul_f16.h](include/rk_npu_matmul_f16.h) | Optional fused MUL/ADD and explicit split-K |
| Experimental FP16 Attention | [rk_npu_attention_f16.h](include/rk_npu_attention_f16.h) | GQA/MHA/MQA, causal/no-mask/boolean masks, fixed-shift or stable softmax, growing and truncatable native KV; [guide](docs/ATTENTION.md) |
| Experimental FP16 Gated MLA | [rk_npu_mla_f16.h](include/rk_npu_mla_f16.h) | Ling tiny H16/QK192/V128, expanded or absorbed latent512 KV; [guide](docs/MLA.md) |
| Scalar GDN prefill | [rk_npu_gdn.h](include/rk_npu_gdn.h) | C7 Hk16/Hv32, d128; ordinary/compensated TF32, canonical FP32 state, fused CPU Conv/SiLU/L2 producer; [guide](docs/GDN.md) |
| Unified raw MM/BMM (new) | [rk_npu_mm.h](include/rk_npu_mm.h) | FP16/BF16/TF32, transpose/strides, dynamic or typed packed B, multicore and default-enabled automatic split-K; [guide](docs/MM.md) |
| Fused FP16 GEMM + bias + GELU | [rk_npu_mm_gelu.h](include/rk_npu_mm_gelu.h) | Resident weights, per-channel FP32 bias, DPU LUT, mapped carrier for direct FP16/F32 collection; [guide](docs/MM.md#fused-fp16-gemm--bias--gelu) |
| Floating MM autotuning | [rk_npu_mm_tune.h](include/rk_npu_mm_tune.h) | Static FP16/BF16 weights, complete-call layout/tile search, resident weights and load-only profiles; FP16 supports device partial reduction; [guide](docs/MM.md#浮点-mm-显式自动调优) |
| Legacy INT8 BMM | [rk_npu_matmul.h](include/rk_npu_matmul.h) | Distinct weights per batch item |
| Add + RMSNorm | [rk_npu_add_rmsnorm_f16.h](include/rk_npu_add_rmsnorm_f16.h) | Fixed shapes: M=1/128, D=4096, eps=1e-5 |
| ONNX-style LSTM | [rk_npu_lstm_f16.h](include/rk_npu_lstm_f16.h) | RK3562/RK3588; forward/reverse/bidirectional, GEMM-based |
| Fused 1×1 Conv | [rk_npu_conv1x1_f16.h](include/rk_npu_conv1x1_f16.h) | BN folded into weights, bias + ReLU/Sigmoid/PRelu |
| Fused GEMM epilogue | [rk_npu_gemm_epilogue_f16.h](include/rk_npu_gemm_epilogue_f16.h) | bias + ReLU/Sigmoid/PRelu/GELU |
| FP16 multi-GEMM chain | [rk_npu_rk3562.h](include/rk_npu_rk3562.h) | reusable workspace, one submit for several GEMMs |

See [API and implementation notes](docs/API.md) for ownership, layouts, tuning,
compression, execution examples and detailed limits. Experimental private W4
MoE support is described separately in the [MoE guide](docs/MOE.md).

W4A8 latency tuning fixes the NPU core mask and CPU affinity. Small batches
compare one/max CPU threads and serial/pipelined execution. Set
`RK_NPU_W4A8_CHAIN_MAX_M` to control the all-K task-chain candidate ceiling
(integer 0..64, default 8; 0 disables chain candidates). Eligible shapes with
multiple K waves also try `pipeline=2`; every shape selects by complete-call
latency. M2/4/8 are supported for speculative decoding. Use the returned
`config.cpu_threads` and `config.pipeline` instead of assuming either value.
One CPU thread can run within the same four-core affinity mask. W4 tuning
revision 5 invalidates older W4 scores and records the chain ceiling; W8 cache
identity is unchanged. Explicit `RK_NPU_W4A8_CHAIN` workspaces allocate all
packed A and partials and submit once, without consulting the environment.
See [execution and autotuning](docs/API.md) and [environment settings](ENV.md).

## W4A8 fused SwiGLU

`rk_npu_w4a8_run_swiglu_f32` combines the gate/up projection's final reduction,
dequantization and SwiGLU epilogue. Pack weight columns as `[gate(F), up(F)]`,
set `N=2*F`, and receive compact FP32 `[M,F]` output. It avoids materializing a
complete floating gate/up tensor. With exactly two K waves, one CPU consumer
reads both native partials directly and skips the intermediate accumulator
write/read. Other wave counts use the general accumulation path.
The entry point supports CPU reduction with native/panel8 inputs and
serial, pipelined or task-chain execution. AArch64 uses a degree-7 FP32
exponential with branch-free saturation to `[-80,80]` and no range fallback.
Gates below -80 produce signed zero. This replaces the previous FP64 polynomial
epilogue; rounding, the tiny negative tail and nonfinite semantics differ from
scalar `expf`, as described in the public header's NOTE.

`rk_npu_w4a8_run_ffn_f32` additionally executes Down and reuses the full-row
scale collected from SwiGLU result registers. Supply distinct gate/up and Down
workspaces with the same M and domain, `gate_up.N=2*down.K`, and caller-owned
`A`, `middle`, `C` buffers. Both workspaces remain busy for the entire call;
all scratch is preallocated at workspace creation. For example:

```c
rk_npu_w4a8_ffn_timings times;
int rc = rk_npu_w4a8_run_ffn_f32(gate_up_workspace, gate_up_weights,
    down_workspace, down_weights, input, middle, output, &times);
```

`middle` remains available on success. Down uses the same quantization,
rounding and packing as `run_f32`, while `times.down.activation_scan_us` is zero:
Down directly references the locked gate/up workspace's row scales. Nonfinite
middle values fail before Down submits.

## RK3562 / RK3588 LSTM

`rk_npu_lstm_f16` implements the ONNX LSTM equations on both SoCs.  RK3562 uses
the resident packed-B GEMM plans; RK3588 uses the `rk_npu_mm` host-FP32 path
with resident packed weights and optional fused FP32 bias.  Short sequences
(`S <= 8`, `I+H` within one reduction tile) fuse the input and recurrent
projections per step as `[X[t], H[t-1]] @ [W^T; R^T]`; a bidirectional cell
with `S > 1` keeps the all-step input GEMM and runs both directions'
recurrent steps through a resident-B 2-item chain, one submit per step.  Gate
arithmetic and the state update run on the CPU in FP32.  Weights use the ONNX layout
`W[D][4H][I]`, `R[D][4H][H]`, `B[D][8H]` (gate order `i, o, f, c`), and the
caller supplies FP16 bit patterns for `W`/`R`.  Forward, reverse and
bidirectional cells are supported, with optional initial `h0`/`c0`.
`RK_NPU_LSTM_CPU_REC=1` selects an opt-in hybrid: the input projection stays on
the NPU and the tiny recurrent projection runs as a CPU FP32 GEMV.  The default
is all-NPU.  `rk_npu_lstm_f16_reset_stats` / `rk_npu_lstm_f16_get_stats` expose
the input projection, recurrent projection and gate time separately for
profiling.

The gate path uses a 1024-entry tanh table with linear interpolation
(`src/rk_npu_fast_math.h`), keeping `rel_rms` around `3–7e-5` against an FP32
reference; the GEMM path itself is unchanged.  On RK3562, an `S=1, B=6, I=40,
H=40` cell takes about 0.06–0.09 ms; an `S=6, B=1, I=40, H=32` bidirectional
cell takes about 0.40 ms by default and 0.18 ms with `RK_NPU_LSTM_CPU_REC=1`.

## Fused 1×1 convolution

`rk_npu_conv1x1_f16` treats a 1×1 convolution as a GEMM over the H×W pixels
and keeps the epilogue in the operator instead of forcing callers to stitch
Conv + BatchNorm + activation by hand.  At creation it folds an optional
inference BatchNorm into the FP16 weights and FP32 bias; at run time it does
one NCHW→[H*W,C] transpose, one GEMM and one fused bias/activation pass.
Supported activations are ReLU, Sigmoid and per-channel PRelu.  RK3562 uses
the resident packed-B plan, RK3588 uses `rk_npu_mm_run_packed_b_f32` with a
resident packed weight.  Input is FP16 NCHW and output is FP32 NCHW; batch is
supported.  The board test covers batch=2, Cin=8, Cout=10, H=1, W=21 with BN
and PRelu (`max_abs` 1.2e-4, about 0.051 ms/call on RK3562).

## Fused GEMM epilogue

`rk_npu_gemm_epilogue_f16` is the general linear-layer counterpart of the
fused 1×1 convolution: `C[M,N] = act(A[M,K] @ B[K,N] + bias[N])`, with
ReLU, Sigmoid, per-column PRelu or GELU.  A/B are compact FP16, C is FP32;
the operation is model-independent and works for any M/N/K.  RK3562 uses the
resident packed-B GEMM plan, RK3588 uses `rk_npu_mm` with a resident packed
weight.  The board test covers `6×128×40 + GELU`, `64×160×80 + PRelu` and
`1×1536×512 + Sigmoid`; all pass with `rel_rms` around `1e-6`.

## FP16 multi-GEMM chain (experimental)

`rk_npu_rk3562_f16_chain_ws_*` submits several independent FP16 GEMMs in one
driver job.  Each item is a single M/N/K tile (`M <= 256`, `N <= 256`, K within
the reduction tile).  `create` builds and caches each item's plan/register body
plus one shared regcmd/task arena; `run` only packs A/B, submits once and
collects C.  Pointers may change per run, shapes must match create.

The one-shot `rk_npu_rk3562_f16_chain` is a correctness prototype; it rebuilds
the arena on every call and is slower than separate submits for tiny GEMMs.
The workspace is the fast path.  Board result for three different shapes
(`6x128x40`, `64x160x80`, `2x40x20`):

```
workspace 0.163 ms   separate 2.736 ms   16.8x
```

`rk_npu_rk3562_f16_chain_ws_run_dev_c` keeps C in NPU memory instead of copying
it to the host: the caller supplies an FP32 `rk_npu_mem` with the plan's padded
rows (`tile_m * N` floats), patches the cached C address, submits, and syncs C
only when needed.  The same three-shape test measures `0.146 ms` and a maximum
`rel_rms` of `1.5e-7`.  A is still packed from host memory; chaining C directly
into the next GEMM requires a device-A layout transform, which is the next
step.

This is the runtime building block for LLM QKV/MoE-style multi-GEMM dispatch
and for a future cross-op task chain.  `rk_npu_rk3562_f16_chain_ws_run_resident_b`
is the fixed-weight variant: `create` already packed each item's B into its tile
buffer, so `run` only uploads A and leaves B device-resident (`items[i].B` may
be NULL).

The workspace wins only when the GEMMs are truly independent and heterogeneous.
Board results with `K=256`:

| workload | separate | chain | chain + resident B | one wide GEMM |
|---|---|---|---|---|
| QKV: 3 x `64x256x256` | 4.72 ms | 1.16 ms | 0.41 ms | 0.22 ms (N=768) |
| MoE: 4 experts, mixed `M/N` | 5.58 ms | 0.91 ms | 0.38 ms | not mergeable |
| TSE out_proj: 128 x `21x256x256` | 88.9 ms (batched) | 30.6 ms | 12.5 ms | 2.52 ms (M=2688) |

If the GEMMs share one A or their weights can be concatenated on N, merge them
into one wide `rk_npu_matmul_f16_device_plan` instead: QKV and TSE-style
streams are 2-5x faster that way.  Chaining pays off for routed MoE experts or
multi-branch graphs whose A, B and N differ and cannot be merged without
padding waste.

## Attention and KV cache

GQA and MLA offer an explicit fixed-shift experimental softmax path and a
stable row-max path. Stable mode uses the DPU exponential curve. AArch64 causal GQA prefill
with four query heads per KV head and 32 query rows per segment evaluates that
curve on the CPU and streams probabilities to PV. Other LUT segments use the
NPU. The CPU applies the row maximum and mask, corrects the LUT bias and
normalizes the output. PV magnitude and task
limits select the CPU softmax fallback. Set `RK_NPU_ATTN_LUT_EXP=0` before cache
creation to restore CPU softmax. See [Attention](docs/ATTENTION.md),
[MLA](docs/MLA.md) and [environment settings](ENV.md) for numerical scope.

`rk_npu_attention_f16_cache_truncate(cache, length)` removes the active KV
suffix while retaining the prefix and allocated capacity. It requires stable
softmax, permits truncation to zero, and subsequent appends replace the removed
suffix. Active length and allocated capacity are available through the cache query API.

## RK3562

Configure with `-DRK_NPU_SOC=rk3562` and use the single-core, domain-0 entry points
in [rk_npu_rk3562.h](include/rk_npu_rk3562.h). They use the vendor `rknpu` DRM
driver directly. The RK3588 APIs remain available for their original target.

The RK3562 backend covers INT8, FP16, BF16 and TF32 GEMM/BMM, FP16 ADD/MUL and
bias/GELU, W8A8, W4A8, integer W4A4, FlatQuant, SwiGLU/FFN, W8/W4 MoE,
Attention, expanded/absorbed MLA, Add + RMSNorm and Gated DeltaNet. INT4 host
codes use the INT8 NPU path. For K <= 4096, the NPU fuses FP16 ADD/MUL into GEMM
and writes FP16 directly. INT8 GEMM uses K tiles up to 8192. Direct GEMM
submits up to 16 tiles per command chain. Split-K epilogues, GELU, softmax and routing use CPU
stages. W8/W4 MoE accepts FP32 or INT8 activations with per-token scales.

Plain FP16 GEMM uses the vendor matmul task geometry when N >= 256, K is
32-element aligned and N is 8-element aligned: one resident full-N B is
streamed while A is split into at most 384-row chunks that fit the 192 KiB
CBUF budget. This removes N and K tiling from the common projection/FFN
shapes. On the board, 1024x1024x1024 rose from about 40 to about 200 GFLOPS
with bit-identical output to the tiled path. `cfg.wide=1` forces the wide
schedule even when explicit tiles are supplied, `cfg.wide=-1` keeps the
fixed-tile path, and `RK_NPU_GEMM_NO_WIDE=1` disables it globally.

Wide plans also expose a device-output run (`gemm_plan_run_device`) that
leaves FP32 C in the plan's NPU buffer instead of copying it to host memory.
The buffer is row-major with N columns and `gemm_plan_output_rows()` rows
(M padded to the A chunk); it is not CPU-synced, so sync it before reading or
pass it directly to another NPU task. On the board this removes the 4-8 MiB
C copy and the cache sync: 512x4096x1024 drops from about 21 ms to 15.6 ms
against 13.4 ms for `rknn_matmul_run`, and 2688x768x256 from 10.3 ms to
7.7 ms against 5.2 ms.

`gemm_plan_run_device_a` takes A as a caller-owned row-major FP16 buffer
already in NPU memory (padded to `gemm_plan_output_rows()`), so both A and C
stay device-side. This is the pure submit path for chaining GEMMs; on the
board 2688x768x256 is 6.1 ms against 6.4 ms for `rknn_matmul_run`,
512x4096x1024 is 14.3 ms against 13.4 ms, and 1024x1024x1024 is 7.1-8.6 ms
against 7.0 ms. After the first two M chunks the wide chain emits the same
13-register address/geometry patch tasks as the vendor matmul instead of
reloading the full 112-register setup.

`gemm_plan_create_f16_device()` writes row-major FP16 C directly from the
DPU (M rows by N columns, chunks contiguous, padded rows reported by
`gemm_plan_output_rows()`). The buffer can be passed to
`elementwise_f16_device()` or straight to another plan's
`gemm_plan_run_device_a()` as A, with no CPU conversion or layout pass.
On the board 1024x1024x1024 is 5.8-6.2 ms against 6.2 ms for the vendor's
FP16 output, 512x4096x1024 is 12.7 ms against 12.4 ms, and 2688x768x256 is
3.8 ms against 4.6 ms. FP16 output rounds once at the DPU; measured relRMS
is about 2e-4 against the FP32 reference.

Attention and MLA offer stateless calls and FP16 KV caches in NPU-visible DDR
GEM buffers. Caches grow as needed up to the caller-provided capacity. QK/PV tasks read the packed cache directly
and submit up to 16 FP16 GEMM tiles in one NPU command chain. Split-K partial
sums use FP32 CPU accumulation. Append packs new tokens and synchronizes only
their affected 32-token blocks.
Expanded MLA projects only the new tokens. Gated DeltaNet uses TF32 or
compensated TF32 NPU products, with FP32 state carried between calls and
optional CPU Conv/SiLU/QK normalization.

RK3588-style tuning and general-purpose packed-weight interfaces are
outside the current RK3562 backend. The correctness-first fixed-tile backend
does not carry RK3588 performance guarantees.

### Standalone FP16 ADD and MUL

The compact-buffer APIs in [rk_npu_rk3562_ops.h](include/rk_npu_rk3562_ops.h)
use the CPU for up to 512 elements. Larger calls submit one DPU/RDMA task per
complete 512-element block, using a 16-by-32 FP16 surface with device operands.
Partial tails, exceptional FP16 values, and unavailable device execution use
the CPU path.

The register sequence was verified by capturing standalone ADD and MUL graphs
run by the vendor runtime on an RK3562. The official MatMul API capture was a
separate GEMM reference. The direct implementation binds its own DMA buffers
and submits through the rknpu DRM driver.

Board validation with `test_rk3562_ops` covered 511, 512, 513, 1057 and 4097
elements. ADD and MUL matched the CPU reference bit for bit, and the submit
trace confirmed 24 DPU tasks across those cases. Matmul and stateful
regressions passed on the same board.


With the board's NPU render node (adjust it for the target image):

```sh
cmake --build build --target test_rk3562_i8 test_rk3562_matmul test_rk3562_stateful
./build/test_rk3562_i8 /dev/dri/renderD129
./build/test_rk3562_matmul /dev/dri/renderD129
./build/test_rk3562_stateful /dev/dri/renderD129
```


### RK3562 DPU and DMA register notes

#### Official MatMul register capture

The direct GEMM backend was developed by comparing RK3562 command packets
from the vendor MatMul API with the results of replay on the board. The
backend constructs its own register packets and substitutes the DMA addresses
of its own buffers. The offsets below are command-packet register offsets.

| Block and offset | Role in RK3562 MatMul |
| --- | --- |
| CNA 0x1088 | Input A DMA address |
| CNA 0x1110 | Packed weight B DMA address |
| DPU 0x4018 | Output C DMA address |
| CNA 0x1078 / 0x107c | Input tile geometry, including physical M and K |
| CORE 0x301c / 0x3020 | Accumulator output geometry for physical M and N |
| DPU 0x4024 / 0x4028 / 0x402c | Output row count, channel grouping and channel count |
| DPU 0x4030 / 0x4034 | DPU output geometry, including physical N and M |

In the captured FP16-input, FP32-output packet, DPU offsets 0x4010,
0x4050, 0x40b8 and 0x40c0 were 0xa0000002, 0x00000126, 0x00000002 and
0x04440102. The direct row-major FP16 GEMM path uses 0x40000002,
0x00000002, 0x00000001 and 0x04440102 at those offsets. The geometry,
stride and output precision settings must agree. See the full packet and
wide-chain patch assembly in [rk_npu_rk3562.cpp](src/rk_npu_rk3562.cpp).

Standalone ADD/MUL has its own vendor graph capture. It uses RDMA 0x5018
and 0x5038 for its two FP16 inputs and the same DPU destination offset
0x4018. See [rk_npu_rk3562_ops.cpp](src/rk_npu_rk3562_ops.cpp).

#### Experimental Attention LUT

See the [RK3562 DPU LUT programming guide](docs/RK3562_DPU_LUT.md) for the complete setup and compute packets, DMA layout, submission, and verification.

An on-board prototype verified that the standalone DPU exponent LUT can write
FP16 directly to DMA memory for the PV GEMM to consume. The initial command
template came from a standalone SiLU graph. The tested command generator
constructs the packets and exponent tables locally, so the prototype can run
without the captured model file. This is an experimental path outside the
current RK3562 Attention API.

The values below are register offsets and settings for the tested **512-element
FP16 tile**. They are a subset of the full command packet and must be used with
the matching DPU/RDMA geometry and task chain.

| Register offset | Tested value or address | Use in the prototype |
| --- | --- | --- |
| DPU 0x4018 | FP16 PV input DMA address + tile byte offset | LUT destination |
| RDMA 0x5018 | Centered FP16 score DMA address + tile byte offset | LUT source |
| DPU 0x4010 / 0x4050 | 0x40000002 / 0x00000002 | FP16 writeback configuration. With the other settings in place, changing 0x4050 from 0x126 to 0x2 resolved the submit timeout. |
| DPU 0x4084 / 0x4088 | 0x00010001 / 0x8000f000 | Companion writeback settings |
| DPU 0x40b8 / 0x40cc | 0x00000010 / 0x00000000 | Companion writeback settings for this tile |
| DPU 0x4100 / 0x4104 | 0x00020000 or 0x00030000 / table entry | Select and populate the two LUT banks in the setup task |
| DPU 0x4068 / 0x4108 / 0x410c | 0x67f80000 / 0x00000160 / 0x00050500 | LUT index gain (FP16 2040) and lookup configuration |
| DPU 0x4110 / 0x4114 / 0x4118 / 0x411c | -32640 / -16320 / -16320 / 64 | LUT range boundaries, written as 32-bit values |
| DPU 0x4120 / 0x4124 / 0x4128 / 0x412c | 0 | Tail settings for this curve |

The two tables cover [-16, -8] and [-8, 0] and store
round(32640 * exp(x)) + 16. The CPU centers the QK scores and applies the mask.
The LUT writes the unnormalized FP16 weights directly into PV's input buffer.
PV computes the weighted sum and the denominator in FP32 using V with an
appended column of ones. The CPU removes the carrier from the numerator and
denominator before dividing. Fully masked rows produce zero. The positive
carrier also means that sufficiently small weights, such as exp(-12), can
round to the carrier alone and disappear after correction.

On RK3562 with 64 queries and 4096 KV tokens, the same-plan comparison against
CPU NEON Softmax reduced full Attention latency by 4–7% without a mask and
4–6% with a Boolean mask. This prototype was 10–15% slower with the tested
causal mask because its LUT processed positions the CPU could skip. The timing
used prepacked KV. Repacking the augmented V took 6.4–7.5 ms at 4096 tokens,
so these measurements do not establish a gain when the KV cache is updated.
Incremental packing of the denominator column remains a prerequisite for
integrating this path into the cache.


## Build on RK3588

Requirements: Linux with a compatible Rockchip `rknpu` DRM driver, CMake 3.16+,
a C compiler, a C++17 compiler, and OpenMP. NPU execution requires access to
the NPU DRM device. `rk_npu_open(NULL)` discovers a render node by its `rknpu`
DRM driver name, without relying on a fixed device number. Pass a path to select
a particular node; RKNPU primary/card nodes are also accepted explicitly. Open
fails if device identity or driver version/IOMMU queries fail, with the reason
in `errno`. Nonzero IOMMU domains require IOMMU support and driver version 0.9.8+.

Run these commands from the library root. In the parent research workspace
this directory remains `rk_npu_matmul/`; a standalone GitHub checkout may be
named `rknpu2_matmul_open/`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/demo
./build/test_quant_matmul
```

The library artifacts remain **`librk_npu_matmul.so`** and
**`librk_npu_matmul.a`**. The existing `rk_npu_matmul` and
`rk_npu_matmul_static` CMake targets are retained for callers.

To embed the library in another CMake project:

```cmake
add_subdirectory(path/to/rknpu2_matmul_open rknpu2_matmul_open-build EXCLUDE_FROM_ALL)
target_link_libraries(your_app PRIVATE rk_npu_matmul_static)
```

The existing install rule installs the shared library and public headers:

```bash
cmake --install build --prefix /your/install/prefix
```

### Optional Perfetto tracing

The default build has tracing disabled. To enable in-process recording:

```bash
python3 tools/bootstrap_perfetto.py
cmake -S . -B build-trace -DCMAKE_BUILD_TYPE=Release -DRK_NPU_ENABLE_TRACE=ON
cmake --build build-trace -j4
```

The bootstrap tool requires `gh` and downloads the pinned Perfetto v58.2 C++
SDK and its license. A trace-enabled build provides `librk_npu_trace.so`;
include `rk_npu_trace.h`, call `rk_npu_trace::start("run.pftrace")` before the
measured work, then `rk_npu_trace::stop()` afterward. Open the file in
[Perfetto UI](https://ui.perfetto.dev/). Categories cover complete operator
calls, submissions, layout stages and worker handoffs. Trace-enabled and
default builds should be measured separately because recording adds overhead.

### Cross-compilation

```bash
cmake -S . -B build-aarch64 \
  -DCMAKE_TOOLCHAIN_FILE=aarch64-toolchain.cmake
cmake --build build-aarch64 -j4
```

The supplied toolchain uses `aarch64-linux-gnu-gcc/g++`. Use a sysroot matching
the board's glibc and OpenMP runtime when deploying cross-built binaries.
Compilation alone does not validate NPU execution.

### CPU-only tests on a Linux host

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-host --target rknpu2_matmul_open_cpu_tests -j4
OMP_NUM_THREADS=4 ctest --test-dir build-host --output-on-failure
```

This target builds all registered CPU tests and the public C header checks.
It does not require an NPU. Use this target on x86: several hardware-only FP16
programs in the default full build use the AArch64 `__fp16` type.
NPU tests are explicit executables, not part of CTest; see the
[test guide](tests/README.md). CPU test success is not a board acceptance test.

## Quick INT8 LLM benchmark

```bash
./build/bench_llm_i8 --loops 20 --warmup 3 --npu-mask 7
```

`bench_llm_i8` measures hidden, FFN-up and FFN-down matrices at sequence lengths
1, 4 and 128. M=1/4 report logical INT8 weight bandwidth; M=128 reports GOPS.
Timing includes A packing, NPU execution, split-K reduction and C unpacking,
and excludes one-time B packing. Each row checks sampled outputs against an
exact INT32 CPU reference. The fixed strategy uses Ktile≤2048 and Ntile≤3072;
use the autotuner for deployment-specific strategies.

For OpenMP workers to sleep while idle, set the waiting policy before starting
the process, for example:

```bash
OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 ./build/bench_llm_i8
```

Keep the same policy during tuning and inference; the library does not change
it automatically. Set the API's CPU thread count separately.
