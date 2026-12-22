# rknpu-ops

A C/C++ operator library for Rockchip RK2118, RK3562, RK3566, RK3568, RK3576 and RK3588
NPUs. The RK35xx backends submit work through the Rockchip `rknpu` DRM driver.
RK2118 uses the Rockchip SDK CNA/DPU path from HiFi4 DSP0. Applications provide
weights, tensor buffers and operator parameters. The regular operator build
does not require the RKNN compiler, an RKNN model or `librknnrt.so`.

This project is an independent continuation of
[happyme531/rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open).
It retains the upstream commit history and adds RK2118, RK3562, RK356x and RK3576 backends and
operator work for speech and sequence inference. The C ABI, CMake targets and
library filenames retain the `rk_npu_matmul` name.

## Operators by chip

| Operator family | [RK2118 (HiFi4 DSP0)](#rk2118-on-hifi4-dsp0) | RK3562 | RK3566 / RK3568 backend | RK3576 | RK3588 |
| --- | --- | --- | --- | --- | --- |
| GEMM and batched GEMM | FP16 linear / constant-weight GEMM via CNA convolution tiles, with DSP-side accumulation for split inputs | INT8, FP16, BF16 and TF32, with resident-weight plans and device I/O for supported FP16 layouts | FP16 GEMM/BMM, native FP16 output for supported tiles, direct device A for aligned shapes. The common device plan stages some outputs on the CPU | FP16 GEMM and INT8-to-INT32 GEMM, resident packed weights, direct FP16 output in generated graphs | INT8, FP16, BF16 and TF32, with packed weights and tuning for supported paths |
| Quantized linear and MoE | — | W8A8, W4A8, W4A4 and MoE, with shape-dependent CPU stages | — | W8 routed/shared MoE with CPU SwiGLU and requantization | W8A8, W4A8, W4A4 and MoE, with packed-weight and tuning APIs for supported paths |
| FP16 1×1 convolution | Direct FP16 CNA tiles | GEMM-backed, with optional folded BatchNorm and activation | GEMM-backed, with an FP16 output path and DPU ReLU for supported shapes | GEMM-backed, generated graph has FP16 NPU epilogue | GEMM-backed, with optional folded BatchNorm and activation |
| FP16 depthwise + pointwise convolution | Separate grouped and depthwise Conv2D via CNA with DSP-side staging | Single-submit width-wise kernel-3 + 1×1 fusion for fixed shapes | Compatibility API reports unsupported. Applications use their fallback | GEMM-backed compatibility API; generated graph uses NPU operations | — |
| LSTM | FP32 sequence API on DSP, plus a board-validated DPU recurrent path for the fixed-shape streaming example | ONNX-style sequence operator and an experimental device-side cell with reusable command chains | ONNX-style sequence operator. CPU recurrent projection is the default, and the reusable DPU cell is pending | NPU projections with CPU gates in the generic API; all-NPU FP16 LSTM in the fixed-shape graph | ONNX-style sequence operator with NPU projections and FP32 CPU gates |
| Attention and stateful operators | FP16 QK and PV on CNA, with DSP softmax | Attention, MLA, FP16 KV cache and Gated DeltaNet | Experimental RK3566 exp LUT, FP16 TSA with NPU QK/PV and CPU softmax, and primitives for a device-side LUT → PV handoff | FP16 Attention, MLA, TSA, and GDN with DPU LUT support | FP16 attention and MLA, packed KV cache, native attention plans and Gated DeltaNet |

RK3566 has board validation for the FP16 backend, SCNet and TSE. RK3568
selects the same RK356x source set. Its build is verified, with hardware
validation pending. The [RK356x LUT header](include/rk_npu_rk356x_lut.h)
describes the experimental RK3566 entry points.

RK3562 also exposes standalone FP16 ADD, MUL and scale, plus experimental DPU
LUT, sigmoid and GEMM-to-sigmoid paths. See the
[RK3562 operator header](include/rk_npu_rk3562_ops.h) for device-buffer ownership,
shape restrictions and host fallbacks. Check `rk_npu_dw_sep_f16_supported()`
before using the [fused depthwise API](include/rk_npu_dw_sep_f16.h). The
[RK3562 LUT notes](docs/RK3562_DPU_LUT.md) describe the supported geometry and
experimental status.

## RK2118 on HiFi4 DSP0

RK2118 uses a separate C backend and the Rockchip SDK CNA/DPU submission path.
The host build validates model and operator code through a software CNA simulator.
On the board, the fixed-shape streaming example keeps four LSTM state tensors
across frames and passes C4 tensors through shared DDR buffers. Inference
submits hardware tasks directly from DSP0. The example uses offline
RKNN-derived Encoder commands, with DPU Enhance and Decoder schedules built
by the example. The public C operator API is a separate path with DSP fallbacks.

The RK2118 EVB1 V10 streaming validation measured 25–26 ms per frame over
16 frames, including about 12.8 ms for Enhance and 5.9 ms for Decoder. See the
[RK2118 guide](docs/RK2118.md) for build instructions, benchmark scope,
memory accounting and model bundle requirements.

## Build and run

### RK2118

The RK2118 host build produces the standalone C static library
`librk_npu_rk2118.a`. With Python and NumPy installed, the host checks
exercise the Conv2D and Attention paths through a software CNA simulator.

```bash
cmake -S . -B build-rk2118 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk2118
cmake --build build-rk2118 -j4 --target rk_npu_rk2118
python3 tools/check_rk2118_conv2d.py
python3 tools/check_rk2118_attention.py
```

For actual NPU execution, build HiFi4 DSP0 firmware using the Rockchip RK2118
SDK and the Xtensa toolchain.

```bash
bash tools/build_rk2118_stream.sh "$SDK" "$XTENSA_INSTALL_PATH" build-rk2118-dsp
```

See the [RK2118 guide](docs/RK2118.md) for SDK prerequisites and the board
validation bundle.

### RK35xx

For RK35xx, use an AArch64 board with a compatible Rockchip `rknpu` DRM driver, CMake
3.16 or newer, a C++17 compiler and OpenMP. NPU tests need permission to open the
driver's DRM device. `rk_npu_open(NULL)` discovers a render node by its driver
name. Pass a device path explicitly if the board has multiple nodes.

Choose the target when configuring. Use a separate build directory for each target.

```bash
# RK3562
cmake -S . -B build-rk3562 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk3562
cmake --build build-rk3562 -j4 --target rk_npu_matmul test_rk3562_matmul test_dw_sep_f16 test_lstm_cell
./build-rk3562/test_rk3562_matmul
./build-rk3562/test_lstm_cell

# RK3566
cmake -S . -B build-rk3566 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk3566
cmake --build build-rk3566 -j4 --target rk_npu_matmul test_rk356x_matmul test_rk356x_f16out test_rk356x_lut_api
./build-rk3566/test_rk356x_matmul
./build-rk3566/test_rk356x_f16out
./build-rk3566/test_rk356x_lut_api /dev/dri/renderD129

# RK3568
cmake -S . -B build-rk3568 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk3568
cmake --build build-rk3568 -j4 --target rk_npu_matmul

# RK3576
cmake -S . -B build-rk3576 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk3576
cmake --build build-rk3576 -j4
./build-rk3576/test_rk3576_f16_gemm_fast /dev/dri/renderD129
./build-rk3576/test_rk3576_lut /dev/dri/renderD129

# RK3588
cmake -S . -B build-rk3588 -DCMAKE_BUILD_TYPE=Release -DRK_NPU_SOC=rk3588
cmake --build build-rk3588 -j4 --target rk_npu_matmul test_quant_matmul
./build-rk3588/test_quant_matmul
```

The fused depthwise test additionally takes a shape-specific fixture and a
device path: `test_dw_sep_f16 weights.bin /dev/dri/renderD129`. The node
number is board-specific.

For GNU/Linux cross-compilation, use
`-DCMAKE_TOOLCHAIN_FILE=aarch64-toolchain.cmake`. For Android, use the NDK
CMake toolchain and `-DANDROID_ABI=arm64-v8a`, with an API level and OpenMP
runtime compatible with the target device. Run hardware tests on the board.
The [test guide](tests/README.md) also covers CPU-only tests on a Linux host.

### Experimental RK3576

The RK3576 target uses the vendor Linux RKNPU DRM driver. The original single-core
FP16 x FP16 -> FP32 GEMM uses 4 x 16 x 32 tiles with CPU split-K accumulation
(`rk_npu_rk3576_f16f16f32`). The newer fast matmul-form path below is used by the
1x1 Conv/MatMul/LSTM graph port; both live in
[the RK3576 header](include/rk_npu_rk3576.h).

- **Fast FP16 matmul-form GEMM** (`include/rk_npu_rk3576.h`):
  `rk_npu_rk3576_f16_pack_b`, `rk_npu_rk3576_f16_gemm_ws_*`,
  `rk_npu_rk3576_f16_gemm_run`, prepared `*_plan_*`, and raw workspace
  `ws_input`/`plan_submit`/`ws_output` entry points. One whole-output-stage
  task contracts the full K, writes row-major FP32 C, and does not trigger the
  wide-output hazard; weights are resident packed FP16 cubes. K is a multiple
  of 32 and N a multiple of 16 (N=16/32/48 validated with FP32 accumulation).
  Verified by `test_rk3576_f16_gemm_fast`: integer shapes bit-exact, float
  shapes max error ~1e-6, plan API, repeated calls.
- **DPU LUT exp** on 128x128 FP16 blocks (`include/rk_npu_rk3576_lut.h`):
  table-load + consuming conv in one job, with the wide-output power-domain
  hazard cleared per call. Integrated into the attention, MLA and TSA softmax
  exp path; verified by `test_rk3576_lut` (exp max error ~3.9e-4,
  back-to-back repeat bit-exact, two-block batch).
- **Exact INT8 x INT8 -> INT32 GEMM** (`include/rk_npu_rk3576_i8.h`):
  1x1 convolution on the whole output stage, dense int32 writer, optional
  resident packed weight cube. Verified bit-exact at 6 shapes by
  `test_rk3576_i8_gemm`.
- **W8 routed/shared MoE** (`rk_npu_moe_w8.h`) on the RK3576 INT8 GEMM backend:
  CPU SwiGLU/requant middle, quantized and f32 inputs, routed + optional shared
  experts. Verified bit-exact against a CPU oracle at rows 1/5/16 by
  `test_rk3576_moe_w8`.
- **Conv1x1, LSTM and sequence operators**: Conv1x1 applies folded bias and
  activation on the CPU and returns FP32. LSTM input and fused projections run
  on the NPU; on RK3576 small non-fused recurrent projections default to the
  NEON CPU GEMV (override with `RK_NPU_LSTM_ALL_NPU` or
  `RK_NPU_LSTM_CPU_REC`), and gate math uses vector sigmoid/tanh.

The merged RK3576 build passed all fourteen board test executables (including
the ONNX graph runner). The tiled FP16 GEMM path retries once after
ETIMEDOUT before accumulating its partial output. Attention also passed
with a real driver timeout and NPU reset injected on the first submission.

#### multi_target ONNX graph runner

`tests/test_rk3576_multi_target.cpp` runs
`onnx/multi_target_0807_complex_ep100_ema_lstm_only.onnx` (457 runtime nodes)
on RK3576. Encoder, Enhance (including four LSTMs), and Decoder execute on
the NPU with a single device-resident arena. The CPU packs the graph inputs,
submits prebuilt PC-chain jobs and unpacks the five outputs.

- Arena size: 33,022,848 bytes. Generated packed constants: 19,995,840 bytes.
- Graph execution: 3,478 NPU tasks across 15 synchronous submissions with
  module boundaries at Encoder and Enhance completion.
- All 304 GEMMs write FP16 directly. The LSTM internal tensors use compact
  FP16 rows and graph boundaries use the expanded layout.
  For each four logical output channels in an expanded output, the packed weights include four
  zero rows so native dense FP16 writeback produces the required eight-lane
  atom. Recurrent LSTM weights are packed once and reused across time steps.
- This removes 290 separate FP32-to-FP16 conversion tasks and intermediate
  FP32 buffers, including the previously unstable GEMM-to-converter
  handoff. The additional zero weight rows increase packed weight storage
  and nominal GEMM operations.
- Depthwise convolutions, fused transposed convolutions, normalization,
  activations, LSTM gates and recurrent state updates use NPU commands.
- Decoder PReLU uses the DPU EW multiplier with EW_MUL_PRELU (0x407c
  bit 5), one task per activation. The three branch outputs write directly
  into each Concat allocation, removing nine copies. Together these changes
  reduce Decoder tasks from 147 to 129 and the graph arena by 610,560 bytes.
- Graph generation uses `tools/plan_rk3576_graph.py`,
  `tools/emit_rk3576_graph_c.py` and
  `tools/build_rk3576_multi_target.py` (host numpy/onnx/onnxruntime).
  Regenerate graph C++ and its constants blob together. The test verifies
  the constants size before initializing the graph.
  Supply the ONNX model locally before running the generation command.

```sh
python3 tools/build_rk3576_multi_target.py onnx/multi_target_0807_complex_ep100_ema_lstm_only.onnx --out-dir build/multi_target_rk3576 --graph-out tests/rk3576_multi_target_graph.cpp
# rebuild the test and push the three matching data files to the board
./build-rk3576/test_rk3576_multi_target multi_target_constants.bin \
    multi_target_inputs.bin multi_target_refs.bin /dev/dri/renderD129
```

TaishanPi 3M (RK3576, RKNPU 0.9.8), default input bundle, 50 timed inferences
per process (inputs and outputs included):

| path | typical mean | output max_abs / rel_l2 vs ONNX Runtime FP32 |
| --- | --- | --- |
| direct FP16 NPU graph | 16.8–19.7 ms | 0.0172 / 0.00624 |
| RKNN FP16 `rknn_run` + outputs (same board and input) | 25.0 ms | 0.0215 / 0.0122 |

The graph runner also reports per-module submit wall time, hardware time,
task and submission counts. An alternating eight-process comparison per
variant at NPU performance governor and CPU affinity 4 measured the
following mean module submit times:

| module | before Decoder optimization | after | NPU tasks after |
| --- | ---: | ---: | ---: |
| Encoder | 4.45 ms | 4.40 ms | 687 |
| Enhance | 7.74 ms | 7.69 ms | 2648 |
| Decoder | 3.16 ms | 2.97 ms | 129 |

All eight optimized runs passed with zero submission timeouts. The
optimized and previous graphs produced bitwise identical five-output
buffers on the default input and seed 2026. The generated constant blobs
also match byte for byte. Decoder intermediates stay in the NPU's FP16
layout and there are no GEMM-to-FP16 conversion tasks.

All four Enhance LSTMs use compact FP16 internal activations and weights.
The two bidirectional intra LSTMs pre-gather their shared input into
contiguous FP16 rows. Recurrent H=80 states use independently padded
96-half rows; recurrent GEMMs use K=96 and N=320, compared with the old
expanded K=160 and N=640. A single identity projection expands both
directions' output at the module boundary. The two inter LSTMs gather
X, h0 and c0 once, execute all four gates in compact FP16, and expand
hn and cn for their consumers. Gather and expand identity weights are
reused. Every layout projection executes on the NPU with FP16 output.

Six alternating board runs per variant (NPU performance governor, CPU
affinity 4; median of per-process averages) measured:

| metric | Decoder-optimized baseline | compact FP16 LSTMs |
| --- | ---: | ---: |
| Enhance submit time | 7.86 ms | 5.72 ms |
| Enhance GEMM MACs | 131,072,000 | 75,366,400 |
| Whole graph mean | 18.91 ms | 16.01 ms |
| Packed constants | 24,009,920 B | 19,995,840 B |
| Arena | 38,071,168 B | 33,022,848 B |

All six optimized processes passed with zero submission timeouts.
The default input's main output and three state outputs were bit-exact
against the baseline. Two cn_2 elements changed with maximum absolute
difference 0.0001221 (relative L2 0.00000413). All five outputs for
seed 2026 were bit-exact against the baseline, including its existing
cn_1 tolerance exceedance.
The final generated graph passed another 12 fresh-process regressions
(660 total inferences, 9900 submissions, zero natural timeouts). A forced
timeout and NPU reset within Enhance also recovered on the first replay
with bit-exact outputs.

Before the Decoder optimization, a 20-process regression checked all five outputs on every warmup and timed
run: 19 passed, one reported an NPU submission timeout; no successful run
had a mismatched output. A second input bundle (seed 2026) also produced
repeatable outputs, with output rel_l2 0.00542. Its cn_1 maximum absolute
error of 0.05371 exceeds the test's 0.05 threshold (RKNN: 0.05336).
For the occasional submission timeout, the previous command stream mixed
DPU/RDMA register-group settings (S_POINTER at 0x4004/0x5004 used 0x0e for
elementwise/scale and 0x30 for LUT). Driver logs showed stalls mid-chain
near the Scale/LUT and LUT/elementwise handoffs, with raw IRQ status
0x30000000 and no DPU completion. The graph now consistently programs
0x30 for the DPU/RDMA registers. The CNA and CORE pointers keep their
captured GEMM settings. In an alternating cold-start comparison after the
NPU powered off, the previous configuration timed out in 2 of 15
processes; the unified configuration passed all 15. Both configurations
passed 10 additional processes with 200 timed runs each.
Before the Decoder optimization, the timeout-fixed runtime passed 15 fresh processes with 200 timed runs each
(3075 total graph executions including reference and warmup runs, 46125
submissions, zero natural timeouts, and bit-exact outputs). Its median
latency across process medians was about 17.3 ms at the same task count.

The per-submission timeout is 250 ms. If the driver still returns ETIMEDOUT,
the runtime restores the entire arena from the original constant blob and
scalar initialization, then replays the graph once from its inputs. The
profile reports the timeout and recovery count. No intermediate result
from a partially executed chain is reused. A second failure is returned
to the caller. Fault injection using the real driver returned ETIMEDOUT
at Encoder, Enhance, and Decoder submissions; replay succeeded with
bit-exact outputs, including tests with a forced NPU reset. Register-group
semantics and the RK3576 task counter are described in the
[RK3576 register notes](https://github.com/gregordinary/rockchip-npu-notes/blob/main/chips/rk3576-regcmd.md)
and [NVDLA register group notes](https://github.com/gregordinary/rockchip-npu-notes/blob/main/nvdla-lineage.md).

`tools/rk3576_ioctl_count.cpp` is an optional ioctl-counting LD_PRELOAD shim.
`tools/rknn_bench_multi_target.cpp` is the vendor RKNN comparison harness.
The RKNN comparison model is non-quantized FP16.

#### OVC Enrollment and Separator model runner

The [RK3576 OVC tools](tools/ovc_rk3576/README.md) provide a model-specific
FP16 ONNX lowering and direct-register runtime. All activation arithmetic
executes on the NPU. The runner includes dense and NC1W8 device layouts,
direct GEMM writeback into convolution history buffers, DPU LUT normalization,
parallel MinGRU scans, and device-resident recurrent blocks.

On TaishanPi 3M at fixed CPU/NPU clocks, the measured warm medians were
54.3 ms for Enrollment and 64.6 ms per Separator chunk, versus 81.0 ms
and 99.2 ms for the corrected RKNN FP16 comparison. The 22-chunk audio
stream includes its shorter final chunk; its waveform relative L2 error
against ONNX Runtime was 0.3823%. Model files and audio are supplied locally.

The original tile command was verified on TaishanPi 3M with RKNPU 0.9.8. The
[RK3576 register notes](https://github.com/gregordinary/rockchip-npu-notes/blob/main/chips/rk3576-regcmd.md)
describe the geometry and document the separate mainline rocket ABI.

## Integrate

CMake selects the SoC backend at build time. Shared operator APIs retain the
same layout and buffer contracts, with feature coverage listed above.

```cmake
set(RK_NPU_SOC rk3562 CACHE STRING "Rockchip NPU target")
add_subdirectory(path/to/rknpu-ops rknpu-ops-build EXCLUDE_FROM_ALL)
target_link_libraries(your_app PRIVATE rk_npu_matmul)
```

Use `rk_npu_matmul_static` for the static library. The outputs are
`librk_npu_matmul.so` and `librk_npu_matmul.a`. The install rule installs the
shared library and public headers for the selected backend.

- [Typed GEMM and tuning](docs/API.md), [MM/BMM](docs/MM.md) and [MoE](docs/MOE.md)
- [Attention and KV cache](docs/ATTENTION.md), [MLA](docs/MLA.md) and [Gated DeltaNet](docs/GDN.md)
- [Sequence LSTM API](include/rk_npu_lstm_f16.h), [1×1 convolution API](include/rk_npu_conv1x1_f16.h) and [RK3562 GEMM plans](include/rk_npu_rk3562.h)
- [Environment settings](ENV.md) and [upstream register programming notes](https://github.com/happyme531/rknpu2_matmul_open/wiki)

Optional Perfetto tracing is enabled with `-DRK_NPU_ENABLE_TRACE=ON` after
running `python3 tools/bootstrap_perfetto.py`.

## Validation scope

This repository provides operators and board tests. The SCNet and TSE
applications, model files and model-specific scheduling prototypes are tracked
separately from the library. The experimental RK3562 device LSTM cell is a
separate API from the sequence LSTM, which still runs gates and state updates on
the CPU. Fused depthwise support is limited to the packet shapes in the source.
Latency depends on shape, driver, frequency, buffer placement and whether the
measurement includes transfers and output retrieval.

## License and attribution

Original project contributions are licensed under
[AGPL-3.0-only](LICENSE). See [Third-party notices](THIRD_PARTY_NOTICES.md)
for upstream attribution, third-party licenses and the unresolved
redistribution status of two GEMM adaptations.

## References

- [Upstream operator project](https://github.com/happyme531/rknpu2_matmul_open)
- [Rockchip rknpu driver](https://github.com/rockchip-linux/rknpu) and [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)
- [Prior implementation and benchmark notes](https://github.com/maofaxxx/rknpu-ops/blob/8599c60d13320c698c17a2ab7b93120df503970e/README.md)
