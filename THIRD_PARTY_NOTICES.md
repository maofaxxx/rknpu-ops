# Third-party notices

Original project contributions are licensed under GNU AGPL version 3 only
(`AGPL-3.0-only`); see [LICENSE](LICENSE). This grant covers rights held by
the project contributors and does not replace third-party permissions.

## Project origin and modifications

`rknpu-ops` continues [happyme531/rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open).
The inherited Git history, contributor attribution and existing notices are
preserved. Changes include the RK3562 backend and device-buffer support, fused
convolution and LSTM work, and the multi-chip project documentation updated
on 2026-11-30. Individual change dates and authors are recorded in Git.

## allbilly/rk3588

The source comments in `src/rk_npu_matmul_f16.cpp` and
`src/rk_npu_matmul_i8.cpp` identify their plain matrix multiplication paths
as ports of allbilly's `examples/gemm.py` and `experimental/gemm_int8.py`,
respectively. Those attributions are retained.

Source: <https://github.com/allbilly/rk3588>

At the publication check on 2026-09-28, no explicit repository license was
found in the upstream root or the referenced local Python files. Upstream
permission for adapted portions has not been confirmed. This notice records
their origin; it does not assert permission to relicense those portions under
AGPL or resolve their licensing status.

## ggml

The NEON exponential implementation used by
`src/rk_npu_cpu_kernels.cpp` and `src/rk_npu_gdn_cpu.h` includes adaptations from ggml.
The upstream revision, copyright notice and MIT license are preserved in
[LICENSES/ggml-MIT.txt](LICENSES/ggml-MIT.txt).

## rocket-userspace

The RK3576 INT8 dense-int32 and FP16 matmul-form register generators in
`src/rk3576_i8_conv_base.h` and `src/rk3576_fp16_gemm_prog.h` are extracted from
rocket-userspace (`src/npu_regcmd_rk3576.c`), Copyright (C) 2026 The
rocket-userspace authors, under the MIT license. The license text is preserved
in [LICENSES/rocket-userspace-MIT.txt](LICENSES/rocket-userspace-MIT.txt).

Source: <https://github.com/gregordinary/rocket-userspace>

## Perfetto

Optional tracing uses the Perfetto v58.2 C++ SDK. The bootstrap tool downloads
the SDK and preserves its upstream LICENSE alongside the source files.
Trace-enabled installations include that license as `Perfetto-LICENSE`.

Source: <https://github.com/google/perfetto>

## Reference material

The [README references](README.md#references) identify additional technical
documentation and related projects. Listing a project as a reference does
not relicense it or include its complete source in this distribution.

The standalone distribution excludes the parent research workspace's
reference checkouts, TRM PDFs, model weights and vendor runtime binaries.
Their respective owners retain their rights. Existing third-party copyright,
license and attribution notices must be preserved where applicable.
