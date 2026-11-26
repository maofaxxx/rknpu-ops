# RK3562 DPU LUT / device softmax programming notes

Everything below was measured on an RK3562 board (4×A53, 1 NPU core,
`ff300000.npu`), not on RK3588. Register values are the ones that actually
ran; anything unverified is marked as such.

## 1. Task submission frame

A DPU-only task is a `rknpu_task` descriptor plus a register-command body:

| Field | Value used on RK3562 |
| --- | --- |
| `op_idx` | `1` for LUT table/tile tasks (also seen: `2` ADD/MUL, `4`/`7`/`8` in graph dumps) |
| `enable_mask` | `0x18` (RDMA + DPU) |
| `int_mask` | `0x300` |
| `int_clear` | `0x1ffff` |
| `regcfg_amount` | body word count, **excluding** the 4 chain words |
| `regcfg_addr` | `commands.dma_addr + slot * stride` |

Two rules that are easy to get wrong and cost a board reboot each time:

1. `rknpu_submit.task_obj_addr` must be the **descriptor array's kernel object
   address** (`tasks.obj_addr`), not its DMA address.
2. The descriptor array is allocated with `RK_NPU_MEM_KERNEL_MAPPING` and must
   **not** be passed to `rk_npu_mem_sync`; only the command buffer is synced.

Chain tail (4 words, PC chaining):

```
E(0x0101, 0x0010, next_cmd_dma_addr)   // next task body
E(0x0101, 0x0014, (body_words + 1) / 2 + 1)
E(0x0041, 0x0000, 0)
E(0x0081, 0x0008, 0x18)                // operation enable
```

For the last task the first word is `E(0x0000, 0x0000, 0)` and the second is 0.
Submit with `flags = RKNPU_JOB_PC` (no `RKNPU_JOB_PINGPONG`), `timeout = 500`,
`subcore_task[0] = {0, task_count}`, `core_mask` left 0.

## 2. DPU exponent LUT — verified

`rk_npu_rk3562_lut_exp_f16_device(domain, count, a, c)` in
`src/rk_npu_rk3562_ops.cpp` implements this. `count` is a multiple of 512,
`a`/`c` are domain-0 FP16 device buffers, `c[i] = 32640*exp(a[i]) + 16`
(written as an FP16 **value**, not a fraction).

### Packet structure

Two different tasks, not one:

* **setup task** — 1110 words: 82 config words, then
  `E(0x1001,0x4100,(2|bank)<<16)` / 513 × `E(0x1001,0x4104,code)` for bank 2
  and bank 3. Its chain word points at the first tile body.
* **tile task** — 82 words per 512-element (16×32) tile, + 4 chain words.
  Tiles are laid out at a fixed stride so the chain can address them.

The verified source for the exact byte pattern is the on-board prototype
`rk3562_lut_native_commands.cpp` (line ~319 builds the commands, `lut()` at
~344 chains QK → LUT → PV). The table packet in this repository
(`src/rk_npu_rk3562_lut_packet.inc`) was captured from the vendor graph with the
ioctl tracer.

### Register values that matter

| Register | Value | Note |
| --- | --- | --- |
| DPU `0x4010` | `0x40000002` | FP16 writeback. **Not** `0x48000002` (that is the RK3588 LUT port select and faults on 3562) |
| DPU `0x4004` / RDMA `0x5004` | `0x30` | tile task; the ADD/MUL path uses `0xe` |
| DPU `0x400c` | `0x1e5` | |
| DPU `0x4018` | destination DMA | patched per tile |
| DPU `0x401c` | `0x10` | rows per tile |
| DPU `0x4024` / `0x402c` | `0xf` / `0x1f` | tile geometry (32 columns) |
| DPU `0x4030` / `0x4034` | `0x001f0001` / `0x000f0000` | |
| DPU `0x4068` | `0x67f80000` | LUT index gain (`half(2040) << 16`). `0x6c000000` yields `exp(2x)` |
| DPU `0x407c` | `0x01004140` | LUT interpolate |
| DPU `0x4084` / `0x4088` | `0x00010001` / `0x8000f000` | companion writeback settings |
| DPU `0x4108` / `0x410c` | `0x160` / `0x50500` | lookup configuration |
| DPU `0x4110..0x411c` | `-32640`, `-16320`, `-16320`, `64` | table range boundaries |
| DPU `0x4128` | `0x40000000` | |
| RDMA `0x5010` / `0x5014` | `0xf` / `0x1f` | rows / columns |
| RDMA `0x5018` | source DMA | patched per tile; +1024 bytes per tile |
| RDMA `0x5034` / `0x5038` | `0x1` / `0` | single operand |
| RDMA `0x5044` | `0x17849` | |

### Table content and gain pairing

Two valid pairings exist; mixing them silently changes the function:

| Curve | Banks | Gain `0x4068` | Output at x=0 | Output at x=-1 |
| --- | --- | --- | --- | --- |
| carrier `round(32640*exp(x))+16`, x∈[-16,0] | 2 × 513 (`0x20000`, `0x30000`) | `0x67f80000` | 32656 | **12024** (measured) |
| Q15 `round(32767*exp(x))`, x∈[-10,0] | 2 × 513 | `0x6a660000` | 32767 | — (graph capture) |

With the Q15 curve the graph's task 45 uses `0x402c = cols-1` and
`0x4060 = 0x20000`, `0x4064 = 0x40a00000`, `0x4068 = 0x6a660000`.

Measured accuracy (carrier curve, 512-element tile, ramp input): element-wise
1:1 mapping, relative error ≤ 7e-4 versus `exp(x)`.

## 3. Vendor `exSoftmax13` decomposition (captured)

`tsa_256_opt3.rknn`, shape `(1,4,21,21)` + constant `(8,32,1,1)` → 0.08 ms,
144 KB traffic. The op is seven DPU tasks:

| task | words | role | distinguishing registers |
| --- | --- | --- | --- |
| 42 | 22 | init / broadcast fill | `0x4014=0xfbff`, `0x4020=0x53` (rows-1), `0x500c=0x53` |
| 43 | 28 | row max + subtract | `0x407c=0x4c0c0`, `0x4020=7`, `0x4024=0xa`, `0x402c=0x14`, `0x4030=0x140001`, `0x4034=0xa0007`, `0x5034=0x80000008`, `0x506c=-11` |
| 44 | 1110 | LUT table (Q15, banks `0x20000`/`0x30000`) | `0x4100`, `0x4104` |
| 45 | 82 | LUT exponent, 84 rows × 21 cols | `0x4004=0x30`, `0x401c=0x54`, `0x402c=0x14`, `0x407c=0x01004140`, `0x4108=0x160`, `0x4068=0x6a660000` |
| 46 | 112 | elementwise pass | `0x400c=0x1e4`, `0x407c=0x010041c1`, `0x40c0=0x40102` |
| 47 | 82 | row sum reduction | `0x4010=0x80000004`, `0x5034=3`, `0x5044=0x27889` |
| 48 | 34 | normalise (multiply by reciprocal) | `0x4010=0x20000001`, `0x402c=0x3f`, `0x407c=0x810421c8`, `0x5034=0x80000008`, `0x5044=0xf821` |

Observations:

* The geometry is fully explicit: `0x4020` row offset, `0x401c` rows,
  `0x402c = cols-1`, `0x4030 = (cols-1)<<16 | 1`, `0x4034` a packed
  `(rows<<16)|cols` pair, RDMA `0x5010` rows / `0x5014` columns.
* Because task 48 divides on the device, the value matmul consumes real
  probabilities in `[0,1]`. That matters for FP16 headroom: an *unnormalised*
  LUT output is `~32640*exp(x)` as an FP16 value, so `P@V` overflows FP16 once
  `|V| > 2`. Do not feed unnormalised LUT output into a plain PV GEMM.
* Task 43/47/48 (max, sum, reciprocal, normalise) are **not yet parameterised**
  in this repository; only the LUT exponent (tasks 44+45) is available through
  `rk_npu_rk3562_lut_exp_f16_device()`.

## 4. Device-resident A for the value matmul

`rk_npu_rk3562_f16f16f16_tb_tiled_device_a(domain, M, N, K, batches, A,
a_batch_stride, B, C)` runs B as `[N][K]`, exact tiles, FP16 output, and reads A
from device memory honouring the per-batch stride. Use it to feed a device
probability block straight into PV, e.g. for 28 heads of 128×128:

```
M=128, N=72 (64 values + ones column, padded to a multiple of 8), K=128,
batches=28, a_batch_stride=128*128
```

`run_gemm()` previously ignored the per-batch offset for `device_a`; that is
fixed (`(batch * a_bstride + m * K) * sizeof(Input)`).

## 5. Tooling

The ioctl tracer (`rk_npu_linux` capture helper used on this board) has three
useful modes; all of them append to `/data/local/tmp/eow_gemm_cmp/ioctl.log`:

| env | effect |
| --- | --- |
| `TRACE_SUM=1` | one signature line per task: `mask/op/amount`, `0x4004`, `0x400c`, `0x4010`, `0x402c`, `0x407c`, `0x4108`, `0x5014`, plus `lut`/`table` flags |
| `TRACE_RANGE=first:last` | full body dump of a task range |
| `TRACE_LUT=1` | full body dump of the first task that selects the LUT port |

Run a model with `LD_PRELOAD=libioctl_trace.so` and `TRACE_*` set; `TRACE_SUM`
is the fastest way to locate a fused op inside a long task stream.

Captured reference data kept in this repository:

* `src/rk_npu_rk3562_lut_packet.inc` — LUT config + table captured from
  `attn_core_84.rknn` (the 84-head attention core, 10.5 ms/frame on 3562).
* `docs/` history: the `exSoftmax13` task map above.

## 6. Reproduction

```
# library (RK3562 build)
cd <build-dir> && cmake -DRK_NPU_SOC=rk3562 .. && make -j8 rk_npu_matmul

# LUT exponent, 512 elements, constant input -1.0
 # Rebuild the probe against the current five-argument API (rows=16, cols=32).
adb push librk_npu_matmul.so probe_lut_dev2 /data/local/tmp/eow_wide/
adb shell 'cd /data/local/tmp/eow_wide && LD_LIBRARY_PATH=. ./probe_lut_dev2 512 -1.0'
# expected: lut_rc=0, out min=out max=12024
```

## 7. Tile geometry: what is verified and what is not

Two different geometry encodings appear in RK3562 captures, and they are not
interchangeable:

| source | rows | cols | `0x401c` | `0x4020` | `0x4024` | `0x4030` | `0x4034` | `0x40b8` | RDMA `500c`/`5010`/`5014` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| verified 16x32 tile (prototype + this repo) | 16 | 32 | 16 | 0 | 15 | `0x001f0001` | `0x000f0000` | 16 | 0 / 15 / 31 |
| vendor graph, 21 columns | 84 | 21 | 84 | 20 | 3 | `0x00140001` | `0x00030014` | 84 | 20 / 3 / 20 |
| vendor graph, 128 columns | 3584 | 128 | 3584 | 127 | 27 | `0x007f0001` | `0x001b007f` | 3584 | 127 / 27 / 127 |

For the 128-column case the whole 28-head block (458,752 elements) is **one
tile task**, so the vendor does not split by 512 elements. The middle column
(`0x4024` / RDMA `0x5010`) is `rows-1` in the verified 16x32 encoding and
`rows/cols - 1` (equivalently `rows/128 - 1`) in the vendor captures.

The current API accepts the two board-tested shapes, 16x32 and 3584x128.
The carrier LUT uses 0x4060=0x00020000, 0x4064=0x80000000,
0x4068=0x67f80000 and 0x4128=0. The final tile uses a zero link word.
On board 153ca110cdab9ba4, both shapes returned 12024 in every lane for
constant input -1. For the 3584x128 ramp over [-10, 0], relative RMS
error against 32640*exp(x)+16 was 2.488e-4.
RK3588 reference for the same problem (`rk_npu_attention_f16_lut.h`,
`rk_npu_attention_f16_internal.h`): the LUT uses a two-dimensional tile, at most
65,536 FP16 elements per task when the physical GEMM rows `M = 128`, and 4,096
elements otherwise. The full tile encodes width-1 = 127 and height-1 = 63:
WDMA `0x405c = 0x003f007f`, RDMA `0x500c`/`0x5010` = 127/63, channels stay 8.
That reduces the same 458,752-element block to 7 tasks instead of 112 (1-D
512x1x8) or 896 (16x32). RK3562 does not use that encoding as-is: its captures
put a block repetition count in `0x4024` and keep `0x4020` at `cols-1`.
