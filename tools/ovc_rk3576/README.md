# RK3576 OVC model validation

This model-specific benchmark runs the Enrollment and Separator ONNX models in `ovc_qkv_frame4_hop2_epoch028`. It preserves all 30 recurrent state tensors over the audio stream and accepts the final short chunk without padding it to 320 ms. Model files and audio samples are supplied locally.

The current `ort-npu-fp16` mode lowers all live floating-point activation arithmetic to the RK3576 direct-register backend. The five Enrollment blocks use two resident plans each, and the fifteen Separator blocks use one resident plan each. ONNX Runtime handles graph dispatch and remaining tensor layout/metadata operations. The earlier `ort-npu-scan` and `native` modes remain available for comparison and operator debugging.

## Reproduction

Prepare reference data on a PC with numpy and ONNX Runtime:

```sh
python ort_baseline.py /path/to/ovc_qkv_frame4_hop2_epoch028 /path/to/work
```

On RK3576, build `rknpu-ops` for RK3576 and install numpy, onnx and ONNX Runtime 1.20.1 for ARM64. Supply the matching ONNX Runtime C/C++ headers from its 1.20.1 source release. Build the two experimental adapters on the board:

```sh
g++ -std=c++17 -O3 -march=armv8.2-a+fp16 -ffp-contract=off -shared -fPIC \
    native_gemm.cpp -I/path/to/rknpu-ops/include -L/path/to/rknpu-ops/build \
    -lrk_npu_matmul -o libovc_gemm.so
g++ -std=c++17 -O3 -march=armv8.2-a+fp16 -ffp-contract=off -shared -fPIC \
    ort_native.cpp native_gemm.cpp -I/path/to/ort/headers \
    -I/path/to/rknpu-ops/include -L/path/to/rknpu-ops/build \
    -lrk_npu_matmul -o libovc_ort.so
```

Put the supplied ONNX models, `initial_state.npz`, generated `audio.npz`, `enrollment-ref.npz`, `ort_final_state.npz`, and the adapter libraries in the work directory. Set `LD_LIBRARY_PATH` to the RK3576 build directory, then run:

```sh
# From the OVC source/work directory on the board:
sh build_dpu_board.sh /path/to/work /path/to/rknpu-ops /path/to/rknpu-ops/build /path/to/ort/headers
python native_ovc.py /path/to/work ort-npu-fp16 --dpu-profile
```

Earlier comparison modes are also available:

```sh
python native_ovc.py /path/to/work ort
python native_ovc.py /path/to/work ort-npu
python native_ovc.py /path/to/work ort-npu-scan
python native_ovc.py /path/to/work ort-npu-audio
python native_ovc.py /path/to/work ort-npu-bidir
```

Each run prints Enrollment timing and key/value error, per-chunk latency and waveform error, and the final recurrent state errors. It saves the full output waveform as a NumPy array.

## RKNN comparison

The original models contain ten and thirty dynamic ONNX Loop nodes, respectively. RKNN Toolkit2 2.5.0 rejects those graphs. `unroll_vendor.py` specializes the inputs to the supplied sample and expands the associative scans into ordinary ONNX operators. The original and expanded graphs are compared with ONNX Runtime before export.

```sh
python unroll_vendor.py /path/to/ovc_qkv_frame4_hop2_epoch028 /path/to/work
python vendor_probe.py /path/to/work /path/to/work --static
python vendor_probe.py /path/to/work /path/to/work --tail
python rewrite_decoder.py /path/to/work
python vendor_probe.py /path/to/work /path/to/work --gemm-decoder
```

Build `vendor_runtime.cpp` as a shared library against the board's `rknn_api.h` and `librknnrt.so`, named `libovc_vendor.so`. `vendor_ovc.py` supplies the model's ONNX tensors and recurrent states to RKNN, including NHWC conversion for the separator's key/value input tensors.

The GEMM decoder rewrite replaces the bias-free 1-D transposed convolution (256 input channels, 64 taps, stride 32) with a MatMul and overlap-add. In ONNX Runtime the two decoder forms were bit-exact for the tested 320 ms and 280 ms chunks.

`ort-npu-audio` additionally lowers the two audio encoders and separator decoder to direct FP16 GEMM while leaving depthwise convolution, normalization, elementwise operations and MinGRU scan on the CPU.

## Board measurements

RK3576, 16 kHz, 15,360 enrollment samples, 112,000 mixture samples (22 chunks including the 4,480-sample tail):

| Path | Enrollment warm median | Separator chunk median | Waveform relative L2 |
|---|---:|---:|---:|
| ONNX Runtime CPU | 340.83 ms | 287.78 ms | 0.0000553% |
| Native GEMM + optimized CPU scan | 112.03 ms | 122.34 ms | 0.013802% |
| Native GEMM + audio encoder/decoder GEMM + CPU scan | 113.87–114.91 ms | 112.46–124.24 ms | 0.062604% |

The waveform errors are measured against the model's supplied ONNX audio. The optimized scan path matched its previous runs bit-for-bit. The audio GEMM variant was bit-exact across two fresh processes, with worst final state absolute error 0.00464.

RKNN Toolkit2 2.5.0 compiled the original static graph after Loop expansion, but the separator waveform was incorrect (relative L2 107.15%). An independent random-input decoder probe measured relative L2 122.898% for ConvTranspose and 0.04114% for the equivalent GEMM plus overlap-add. This isolates a failure in the vendor transposed-convolution path on the tested board and runtime.

The vendor compiler logs for the original ConvTranspose report two register-field overflows: `0x1014` shift 8 limit `0x7` value `0x1f`, and `0x1024` shift 24 limit `0x1f` value `0x3f`. These correspond to the original stride and kernel values minus one. The RKNN compiler still exports the invalid graph.

The corrected 320 ms RKNN graph was tested over the first 21 chunks (107,520 samples), with warmed Enrollment median 96.39 ms, separator median 154.41 ms including input/output transfer, and waveform relative L2 0.36684%. The native GEMM + CPU scan path on the same audio prefix has relative L2 0.013802%. The 280 ms static RKNN variant requires a separate compile; the native paths already support the short chunk dynamically.

For a controlled comparison, all four processes were pinned to CPU cores 4–7. ONNX Runtime CPU measured 337.97/288.84 ms (Enrollment/Separator), the corrected RKNN graph 97.11/123.90 ms, and the native GEMM + CPU scan 112.52/123.10 ms before plan caching. After caching compatible per-shape GEMM plans and reusing host scratch buffers, the native scan path measured 107.37/115.46 ms and the native audio GEMM variant 110.47/115.36 ms. Waveform errors remained bit-exact across the plan change.

The attention K/V matrices are now cached per head in packed NPU buffers. Comparing the underlying weight contents and dimensions before reuse also handles new enrollment data and dynamic shapes. `test_kv_cache.py` validates repeated access, mutation of a single head, and restoration of the original weights on RK3576.

`ort-npu-bidir` fuses the two MinGRU recurrences, their exclusive forward/backward shifts, summation, and state writeback into a single CPU kernel. It also uses a NEON 7-tap depthwise CPU kernel. These two changes reduce the intermediate tensor traffic while retaining the RK3576 direct GEMM and persistent K/V paths.

### Final 22-chunk comparison

Both the 320 ms and the 280 ms corrected RKNN graphs were compiled and verified. The following are the two fresh-process measurements with CPU affinity 4–7 and CPU/NPU performance governors temporarily enabled by `benchmark_fixed_clock.sh`. The script restores the original governors at exit.

| Path | Enrollment (ms) | Separator median (ms) | Waveform relative L2 | Worst waveform absolute error |
|---|---:|---:|---:|---:|
| ONNX Runtime CPU | 336.14 / 341.91 | 290.21 / 289.84 | 0.0000553% | 0.00000146 |
| Corrected RKNN FP16 graph | 81.03 / 80.67 | 99.33 / 111.02 | 0.366836% | 0.00782043 |
| Direct GEMM, fused CPU bidirectional MinGRU and depthwise | 86.25 / 86.78 | 80.78 / 85.74 | 0.0127722% | 0.000329882 |

The fused native result has a worst final recurrent state absolute error of 0.004295, versus 0.115776 for corrected RKNN. Its complete waveform was bit-identical across fresh processes. All 112,000 audio samples were processed without last-chunk padding. The optimized Separator latency is approximately 21% lower than the corrected RKNN graph by the mean of the two process medians, and its throughput is approximately 3.48× that of the ONNX CPU graph. The Enrollment path is approximately 7% slower than the corrected RKNN graph.

The directly submitted RK3576 operations are FP16 GEMMs (including the QK and PV matrix multiplications). MinGRU, depthwise convolution, normalization, sigmoid, softmax, the remaining encoder/decoder operations and tensor layout transformations still use CPU in the fastest validated mode. Further all-DPU lowering is pending.

## Experimental DPU migration

`ovc_dpu_plan.cpp` constructs expanded-FP16 arena programs for seven-tap depthwise convolution, bidirectional MinGRU, and sigmoid. `ovc_dpu_executor.cpp` submits these through the existing RK3576 static PC-chain backend. The scan uses affine-pair doubling, ping-pong buffers, exclusive forward/backward output and incoming/final hidden state; intermediate arithmetic stays in the arena. Sigmoid uses the captured, pre-scaled (`x * 2000`) LUT path.

The standalone hardware test compares against an FP16 operation-by-operation replay; for T=1,2,141,161,481 and C=384 the bidirectional states and outputs were bit-identical to replay. At C=768, the seven-tap depthwise test was also bit-identical for T=141,161,481. The sigmoid LUT error relative to a float reference was about 0.0166% on random inputs in [-8,8]. The 65,536-half task limit is the baseline; larger `OVC_DPU_TILE_HALFS` values require separate hardware validation.

Build the standalone test and optional ORT adapter on RK3576 with `build_dpu_board.sh WORK REPO BUILD ORT_HEADERS`. The adapter uses baseline ARMv8-A compilation, since the RK3576 CPU does not advertise LSE atomics or FP16 arithmetic beyond the baseline conversion instructions. An ARMv8.2 build of the new C++ shared ownership code caused SIGILL during integration.

The staged modes `ort-npu-dpu-dw`, `ort-npu-dpu-scan`, `ort-npu-dpu-sigmoid`, `ort-npu-dpu-softmax`, `ort-npu-dpu-norm`, and `ort-npu-dpu-ew` independently enable the corresponding DPU operator. The full `ort-npu-dpu-full` mode covers every live floating-point activation arithmetic operator, including audio GEMM lowering, leaving shape and tensor layout operators in ORT. All stages use the same direct register task backend. The 1,048,576-half tile size was verified alongside 65,536, 131,072 and 262,144.

Softmax performs max reduction, exp LUT, sum reduction and Newton reciprocal on DPU. LayerNorm and RMSNorm use pairwise mean/variance reductions, a dual-range variance calculation to avoid FP16 square underflow, and Newton reciprocal square root. The optimized variant obtains the seed from five scaled LUT evaluations, then performs eight Newton iterations. A two-Q15-LSB subtraction removes the nominal-zero LUT residue before amplification. Both normalization variants passed standalone hardware testing over random rows spanning magnitudes 1e-6 to 100.

The initial complete floating-point activation DPU path (`ort-npu-dpu-full`) processed all 22 chunks with audio relative L2 0.41129%, but still used FP32 ORT tensor interfaces and incurred around 1,008 ms per separator chunk. The `ort-npu-fp16` path converts activation tensors, weights, constants, graph inputs, outputs and state tensors to FP16 and uses the verified dense direct FP16 GEMM writeback. The standalone GEMM tests covered large M/K/N and dynamic attention K/N with relative L2 below 0.0032% against half-rounded FP32 accumulation. Its first complete 22-chunk run was 408.9 ms Enrollment and 368.0 ms Separator, with identical waveform values to the previous complete DPU arithmetic path (0.41129% relative L2).

The fully FP16 path still has host tensor layout/metadata and per-operator synchronization boundaries. It is not yet a single device-resident command stream and remains slower than the corrected RKNN graph. The fused gate/scan, diagonal recurrence, depthwise/SiLU and SiLU operators are intended to remove some of those boundaries. `--no-fuse` selects the unfused FP16 path for comparison.

The FP16 Pad implementation copies raw half bits for the original zero-padding nodes. This removes the 6 Enrollment and 16 Separator FP32 conversion pairs automatically inserted by ORT for the standard Pad kernel. The optimized graphs were audited: all graph inputs/outputs have FLOAT16 type, there are zero FLOAT32 initializers/value infos and zero Cast nodes.

### Native 7-tap depthwise program

The captured RK3576 CNA group-768 convolution packet is used directly for T=141,161,481, followed by SiLU on DPU. The template is stored in `ovc_native_dw_templates.h`, generated from the three independent vendor traces by `emit_dw_templates.py`. Addresses are patched at runtime. The input is NC1W8 with logical width stride (`CNA 0x1090 = Iw*4`); the output is NC1W8 with width rounded to four (`DPU 0x401c`). The first 512 captured weight halfwords confirm [channel block 32][tap 7][lane 32] order. `CNA 0x1088` and `0x1110` are input and packed weight addresses; `DPU 0x4018` is output; `RDMA 0x5020` and `0x5024` point to bias and scale. The hardware bias parameter format is FP32, initialized once from model FP16 bias values. The 481-frame packet uses channel partitions 320,320,128. A submit boundary precedes the fused DPU sigmoid/multiply to preserve the CNA handoff. The source templates have no captured physical addresses.

Standalone native depthwise + SiLU relative L2 error was 0.0234%–0.0236% for all three frame lengths. At T=161 it took about 2.35 ms including host layout and sync. `OVC_EW_DEPTHWISE=1` retains the earlier seven-tap elementwise implementation for comparison.

### Latest full FP16 measurements

The fused `ort-npu-fp16` path includes native depthwise+SiLU, gated bidirectional recurrence+diagonal, and RMSNorm+SiLU+multiply. The latter uses two independently loaded LUTs within the same task chain. Standalone tests passed, including the previous LSTM graph regression (50 runs, median 14.249 ms, no timeout).

| Path | Enrollment median (ms) | Separator median (ms) | Audio relative L2 |
|---|---:|---:|---:|
| Full NPU arithmetic with FP32 ORT interfaces | 1128.6 | 1008.4 | 0.41129% |
| Global FP16, unfused | 408.9 | 368.0 | 0.41129% |
| Global FP16, fused gate/DW/diagonal, native CNA depthwise | 225.6 | 221.4 | 0.45689% |
| Global FP16, latest fused recurrent / gated-normalization block | 268.7 | 207.0 | 0.45689% |

These measurements use the default board governor and are not a fixed-clock comparison. Every row processed all 22 chunks, including the native 280 ms tail. The latest block fusion gave identical reported waveform and state errors to the native CNA depthwise variant. The previously validated corrected RKNN FP16 graph remains faster and has lower waveform relative L2 (0.36684%). Further optimization requires merging layout and submission boundaries into a device-resident arena and improving normalization precision/performance.

### Dense FP16 and work-efficient bidirectional scan (2026-12-21)

The current `ort-npu-fp16` mode uses compact FP16 elementwise tensors, direct FP16 GEMM with bias and residual epilogues, cached immutable GEMM weights, and a bit-reversed affine scan tree. The scan stores each level's left and right children contiguously, reduces both directions together, then propagates exclusive states down the tree. The final hidden state is taken at the last logical frame, including for non-power-of-two lengths. The host only permutes raw FP16 rows when packing/unpacking these tensors. The all-one Enrollment mask is eliminated from the graph.

Softmax uses a reciprocal LUT and two Newton iterations after max/exp/sum reduction. Normalization uses six overlapping reciprocal-square-root seed ranges and four Newton iterations. The default retains the dual-range variance calculation; `--fast-rms` selects the shorter RMS variance path measured on this reference stream. `--reference-plan` selects the previous fused plan for comparison.

Fixed-clock RK3576 tests used CPU cores 4–7, performance CPU/NPU governors, 3 Enrollment warmups followed by 9 measured runs, and all 22 separator chunks (including the 280 ms tail). The reported Enrollment times are warm medians; plan initialization is separate. The RKNN comparison uses the corrected GEMM decoder graph.

| Path | Enrollment median (ms) | Separator median (ms) | Audio relative L2 | Final-state max absolute error |
|---|---:|---:|---:|---:|
| RKNN FP16, trial 1 | 81.11 | 100.96 | 0.36684% | 0.11578 |
| RKNN FP16, trial 2 | 80.87 | 100.20 | 0.36684% | 0.11578 |
| Direct FP16, fast RMS trial 1 | 74.19 | 94.71 | 0.41898% | 0.02161 |
| Direct FP16, fast RMS trial 2 | 74.36 | 90.78 | 0.41898% | 0.02161 |
| Direct FP16, dual-range variance | 76.76 | 92.48 | 0.41897% | 0.02161 |

Both optimized graphs were audited with all external floating-point tensors FP16, zero FP32 initializers/value infos and zero Cast nodes. Standalone RK3576 hardware tests passed with the dense bit-reversed scan and optimized reciprocal LUTs. The scan matched the FP16 replay for T=1,2,141,161,481. The complete model still uses per-operator arena submissions and host tensor layout operations.

Run `benchmark_fp16_direct.sh WORK` on the board after building the libraries and preparing the ONNX/RKNN reference inputs. It compares the default direct FP16 and vendor paths twice under the same clocks, then tests the optional fast RMS path. The script restores the previous governors when it exits.

### Separator device-resident Block subplans (2026-12-21)

The 15 recurrent blocks now each use three device plans:

- LayerNorm followed by the input projection and bias (`OvcDpuNormProjection`).
- Native depthwise convolution followed by SiLU (`OvcDpuDepthwiseSilu`), chained inside one submission for the 141- and 161-frame Separator dimensions.
- Gated bidirectional scan, diagonal term, gated RMSNorm, output projection, bias and residual (`OvcDpuRecurrentOutput`). The hidden-state output is retained separately.

The new normalization subplans use direct FP16 GEMM with 32 identical output lanes to reduce each row, the DPU reciprocal-square-root LUT and Newton iterations, then a GEMM broadcast to restore dense rows. The row-major/bit-reversed time intermediate stays inside the same arena as the projection. Mean/variance reduction coefficients are balanced between adjacent FP16 values; power-of-two square scaling preserves input precision. The DPU scalar add, max and min reuse the existing EW configurations (`0x0002c0c0`, `0x0000c0c0`, `0x0001c0c0`) and scalar RDMA mode (`0x5034 = 0x48`), as already used for scalar multiply. The full normalization variance recovery branch remains enabled.

The default Separator path enables both subplan fusions. Use `--reference-blocks` to reproduce the previous dense FP16 path and `--keep-dw-barrier` to keep the separate CNA-to-SiLU submission boundary. The 481-frame Enrollment depthwise boundary is preserved. The remaining layout transformations between the three plans still take place on the host.

With matching clocks and all 22 chunks, the previous Separator plan issued 2,860 submits and 126,214 tasks (130 submits per chunk). The new plan issued 1,540 submits and 99,484 tasks (70 submits per chunk), with no submission timeouts. The final two full runs measured 83.87 and 84.10 ms median versus about 91.4–92.7 ms for the previous path. The waveform relative L2 changed from 0.41897% to 0.46802%; the worst final-state absolute error improved from 0.02161 to 0.02036. The standalone resident LayerNorm/projection test on rows covering magnitudes 1e-5–10 passed with relative L2 0.0682% and the complete RK3576 hardware-plan test also passed.

The remaining boundary requiring hardware investigation is the NC1W8 depthwise layout versus the dense bit-reversed scan layout. A copy-packet probe with the GEMM WDMA notch/surface geometry did not reproduce the expected layout, so this conversion is still performed by host layout packing.

### Resident Separator full block (2026-12-22)

The input projection can now write FP16 directly into the native NC1W8 convolution buffer, with a physical width of `T+6`. The first three frames contain the incoming convolution history and the last three frames remain zero. The projected frames begin at byte offset `3*16` within each eight-channel surface; bias is applied only to the projected frames. The direct GEMM WDMA configuration uses `0x401c = physical_width`, `0x4028 = 0` and `0x40b8 = 2*physical_width-M`. Identity-projection probes at both T=141 and T=161 matched every output FP16 halfword.

The native8-to-dense conversion uses a DPU copy task per eight-channel surface. Source addresses advance by `physical_width*16` bytes per group and destination addresses advance by 16 bytes per group. For each task, set W=1, H=T, C=8, `0x4028 = dense_channels/8-1`, `0x4030 = 0x00070f00`, `0x401c = 1`, and `0x40b8 = 0`; the input RDMA cube has the same W/H/C and a contiguous source surface. This produces dense row-major FP16 directly in the arena. The initial multi-surface copy-packet probe did not reproduce the expected layout. The per-surface implementation passed full-size identity probes.

`OvcDpuFullBlock` combines the input LayerNorm/projection, native depthwise/SiLU, gated recurrence, diagonal term, gated normalization, output projection and residual in one resident arena. It uses the chronological affine scan so the converted dense rows can feed the recurrence without bit reversal. The gate and history stay on device inside the block. A 512-task PC-chain limit accommodates the current full-block plans, and each of the 15 blocks completes with one submit. The only block IO is the activation, incoming hidden/convolution states and the corresponding outputs.

Measured on the same RK3576 with fixed CPU/NPU clocks over all 22 chunks, including the 280 ms tail:

| Separator configuration | Submits/chunk | Tasks/chunk | Median (ms) | Audio relative L2 | Final-state max absolute error |
|---|---:|---:|---:|---:|---:|
| Three plans per block | 70 | 4522 | 84.07 | 0.46802% | 0.02036 |
| Two plans, native GEMM writeback to DW | 55 | 4522 | 69.58–69.66 | 0.46802% | 0.02036 |
| Resident full block | 40 | 6697 | 64.59–65.23 | 0.44392% | 0.03229 |

The full block is the default FP16 Separator mode. `--fuse-projection-depthwise` selects the two-plan variant; `--reference-layout` selects the previous three-plan implementation. Three independent full-block runs reported identical waveform and final-state errors and no submission timeouts. The optimized graph has 15 full-block operators, all 64 external tensors are FP16, and no FP32 initializer, FP32 value info or Cast node remains. All floating-point arithmetic remains on the NPU and graph-level layout operations stay on the host where required, including the attention boundary.

### Enrollment 481-frame layout fusion (2026-12-22)

The same native projection writeback is supported for Enrollment's five auxiliary blocks at T=481. The zero convolution history is a static FP16 initializer, removing a dependency on the otherwise eliminated projection output's shape. The native depthwise partition boundary (320/320/128 channels) is preserved. The two-plan variant retains the parallel tree scan, which measured faster for the longer enrollment sequence than the fully resident chronological scan.

| Enrollment variant | Submits per run | Median warm latency (ms) | Key / value relative L2 |
|---|---:|---:|---:|
| Previous three-plan layout | 27 | 66.60 | 0.860% / 1.215% |
| Fully resident chronological block | 17 | 60.50 | 0.859% / 1.216% |
| Two-plan native projection/depthwise + tree scan | 22 | 54.23–54.46 | 0.860% / 1.215% |
| RKNN FP16 | — | 81.03 | 0.355% / 0.468% |

All rows use three Enrollment warmups and nine measured runs under the same fixed-clock setup. The two-plan Enrollment output errors match the previous direct FP16 layout. The default selects two plans for Enrollment and a single resident plan per Separator block; `--fuse-full-block` explicitly selects full blocks for both models for comparison. Two fresh runs of this mixed default measured 54.23–54.46 ms Enrollment and 64.62–64.64 ms Separator, with identical waveform relative L2 of 0.38234% and worst final-state absolute error 0.02954.
