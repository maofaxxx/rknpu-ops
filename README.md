# rknpu-ops

A C/C++ operator library for Rockchip RK2118, RK3562, RK3566, RK3568 and RK3588
NPUs. The RK35xx backends submit work through the Rockchip `rknpu` DRM driver.
RK2118 uses the Rockchip SDK CNA/DPU path from HiFi4 DSP0. Applications provide
weights, tensor buffers and operator parameters. The regular operator build
does not require the RKNN compiler, an RKNN model or `librknnrt.so`.

This project is an independent continuation of
[happyme531/rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open).
It retains the upstream commit history and adds RK3562 and RK356x device-buffer paths and
operator work for speech and sequence inference. The C ABI, CMake targets and
library filenames retain the `rk_npu_matmul` name.

## Operators by chip

| Operator family | [RK2118 (HiFi4 DSP0)](#rk2118-on-hifi4-dsp0) | RK3562 | RK3566 / RK3568 backend | RK3588 |
| --- | --- | --- | --- | --- |
| GEMM and batched GEMM | FP16 linear / constant-weight GEMM via CNA convolution tiles, with DSP-side accumulation for split inputs | INT8, FP16, BF16 and TF32, with resident-weight plans and device I/O for supported FP16 layouts | FP16 GEMM/BMM, native FP16 output for supported tiles, direct device A for aligned shapes. The common device plan stages some outputs on the CPU | INT8, FP16, BF16 and TF32, with packed weights and tuning for supported paths |
| Quantized linear and MoE | — | W8A8, W4A8, W4A4 and MoE, with shape-dependent CPU stages | — | W8A8, W4A8, W4A4 and MoE, with packed-weight and tuning APIs for supported paths |
| FP16 1×1 convolution | Direct FP16 CNA tiles | GEMM-backed, with optional folded BatchNorm and activation | GEMM-backed, with an FP16 output path and DPU ReLU for supported shapes | GEMM-backed, with optional folded BatchNorm and activation |
| FP16 depthwise + pointwise convolution | Separate grouped and depthwise Conv2D via CNA with DSP-side staging | Single-submit width-wise kernel-3 + 1×1 fusion for fixed shapes | Compatibility API reports unsupported. Applications use their fallback | — |
| LSTM | FP32 sequence API on DSP, plus a board-validated DPU recurrent path for the fixed-shape streaming example | ONNX-style sequence operator and an experimental device-side cell with reusable command chains | ONNX-style sequence operator. CPU recurrent projection is the default, and the reusable DPU cell is pending | ONNX-style sequence operator with NPU projections and FP32 CPU gates |
| Attention and stateful operators | FP16 QK and PV on CNA, with DSP softmax | Attention, MLA, FP16 KV cache and Gated DeltaNet | Experimental RK3566 exp LUT, FP16 TSA with NPU QK/PV and CPU softmax, and primitives for a device-side LUT → PV handoff | FP16 attention and MLA, packed KV cache, native attention plans and Gated DeltaNet |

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
