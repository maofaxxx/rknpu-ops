/* RK3576 int8 conv/dense-int32 register generator.
 * Extracted from rocket-userspace src/npu_regcmd_rk3576.c (MIT,
 * Copyright (C) 2026 The rocket-userspace authors) for the RK3576 INT8 GEMM
 * backend. Only the direct full-plane int8 emitter path is used. */
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define REGCMD(target, reg, value) \
    ((((uint64_t)(target) & 0xFFFFu) << 48) | (((uint64_t)(value) & 0xFFFFFFFFu) << 16) | ((uint64_t)(reg) & 0xFFFFu))
#define TARGET_NONE       0x0000
#define TARGET_PRE_ENABLE 0x0041
#define TARGET_ENABLE     0x0081
#define TARGET_PC         0x0101
#define TARGET_CNA        0x0201
#define TARGET_CORE       0x0801
#define TARGET_DPU        0x1001
#define TARGET_DPU_RDMA   0x2001
#define REG_PC_REGISTER_AMOUNTS 0x0014
#define REG_PC_OPERATION_ENABLE 0x0008
#define NPU_ENABLE_CONV   0x1Du
#define RK3576_CONV_TASK_OPS 256

enum { PREC_INT8 = 0, PREC_INT16 = 1, PREC_FP16 = 2, PREC_BF16 = 3, PREC_INT32 = 4, PREC_FP32 = 5, PREC_INT4 = 6, PREC_TF32 = 7 };
struct lut_rk3576_t { int32_t le_start, lo_end; uint8_t sel; int16_t clamp_lo, clamp_hi; };
#define ROCKET_LOGE(...) ((void)0)
#define ROCKET_LOGW(...) ((void)0)
#define ROCKET_LOGI(...) ((void)0)
#define ROCKET_LOGD(...) ((void)0)
static inline uint32_t npu_out_cvt_round_bit(unsigned) { return 0; }
#define R76_CBUF_BASE_GRANULES 4096u
#define R76_CBUF_MAX_GRANULES  6144u
#define R76_CBUF_POOL_GRANULES 7168u
#define R76_CBUF_F_SHIFT       16
#define R76_CBUF_F_MASK        0xFFFu
#define R76_CBUF_CON0_BASE     0x10000000u
/* ============================================================================
 * SECTION — RK3576 register offsets
 *
 * Named by the function the captures pin them to. Where an RK3588 register plays
 * the same role the comment names it, so the two encodings can be read side by
 * side; the offsets and the packing are NOT the RK3588's.
 * ==========================================================================*/

#define R76_CNA_S_POINTER      0x1004  /* == RK3588 CNA_S_POINTER              */
#define R76_CNA_CONV_MODE      0x100C  /* bit0 = depthwise                     */
#define R76_CNA_CONV_CON2      0x1010  /* 0xFFF const across every capture     */
#define R76_CNA_STRIDE         0x1014  /* (sy<<3)|sx — coincides with RK3588   */
#define R76_CNA_FORMAT         0x1018  /* format/window word; see cna_format() */
#define R76_CNA_WEIGHT_BYTES   0x101C  /* total weight bytes  (RK3588 0x1030)  */
#define R76_CNA_WEIGHT_ELEMS   0x1020  /* (dw?oc:ic)*kh*kw                     */
#define R76_CNA_KERNEL_OC      0x1024  /* kernel word | oc-1                   */
#define R76_CNA_SURF_CHANNEL   0x1028  /* (surf*ih)<<16 | ic-1                 */
#define R76_CNA_DATAIN_SIZE    0x102C  /* (iw-1)<<16 | (ih_task-1)             */
#define R76_CNA_WBPK_OW        0x1030  /* weight bytes per kernel | ow-1       */
#define R76_CNA_DATAOUT_ATOMS  0x1034  /* ow*oh_task - 1  (RK3588 0x102C)      */
#define R76_CNA_WEIGHT_SIZE2   0x1038  /* 0x07 const for a single task         */
#define R76_CNA_CBUF_ENTRIES   0x103C  /* data_entries<<16 (RK3588 0x1044 lo)  */
#define R76_CNA_CBUF_CON0      0x1040  /* CBUF banking (RK3588 0x1040)         */
#define R76_CNA_IW_ENTRIES     0x1044  /* iw<<16 | data_entries                */
#define R76_CNA_CVT_CON0       0x1048  /* == RK3588 CNA_CVT_CON0 word, 0x104C  */
#define R76_CNA_CVT_SCALE01    0x104C  /* scale1<<16 | scale0                  */
#define R76_CNA_CVT_SCALE23    0x1050  /* scale3<<16 | scale2                  */
#define R76_CNA_CVT_OFFSET0    0x1054
#define R76_CNA_CVT_OFFSET1    0x1058
#define R76_CNA_CVT_OFFSET2    0x105C
#define R76_CNA_ZERO_1060      0x1060
#define R76_CNA_ZERO_1064      0x1064
#define R76_CNA_ZERO_1068      0x1068
#define R76_CNA_ZERO_106C      0x106C
#define R76_CNA_ZERO_1070      0x1070  /* NOT the feature address — see header  */
#define R76_CNA_ZERO_1074      0x1074
#define R76_CNA_DMA_SIZE       0x1078  /* (iw-1)<<16 | (ih_task-1)             */
#define R76_CNA_DMA_CHANNEL    0x107C  /* ic-1  (RK3588 CNA_FC_DATA_SIZE1)     */
#define R76_CNA_PAD_CON0       0x1080  /* right<<24|bottom<<16|left<<8|top     */
#define R76_CNA_PAD_CON1       0x1084  /* pad constant (RK3588 0x1184)         */
#define R76_CNA_FEATURE_ADDR   0x1088  /* feature data base (RK3588 0x1070)    */
#define R76_CNA_DMA_CON0       0x108C  /* burst lens (RK3588 CNA_DMA_CON0)     */
#define R76_CNA_LINE_STRIDE    0x1090  /* iw*4 (RK3588 CNA_DMA_CON1)           */
#define R76_CNA_SURF_FULL      0x1094  /* iw*ih_full                           */
#define R76_CNA_SURF_TASK      0x1098  /* round4(iw*ih_task)                   */
#define R76_CNA_ZERO_109C      0x109C
#define R76_CNA_DCOMP_CTRL     0x1100  /* == RK3588                            */
#define R76_CNA_DCOMP_REGNUM   0x1104  /* == RK3588                            */
#define R76_CNA_DCOMP_ADDR0    0x1110  /* weight base — coincides with RK3588  */
#define R76_CNA_DCOMP_AMOUNT   0x1140  /* == RK3588                            */
#define R76_CNA_DCOMP_AMOUNT1  0x1144  /* == RK3588                            */
#define R76_CNA_DATAIN_FULL    0x118C  /* (iw-1) in BOTH halves                */

#define R76_CORE_S_POINTER     0x3004  /* == RK3588 CORE_S_POINTER             */
#define R76_CORE_MISC_CFG      0x3018  /* RK3588 CORE_MISC_CFG is 0x3010       */
#define R76_CORE_DATAOUT_SIZE0 0x301C  /* (oh_task-1)<<16 | (ow-1)             */
#define R76_CORE_DATAOUT_SIZE1 0x3020  /* oc-1                                 */
#define R76_CORE_CLIP_TRUNCATE 0x3024

#define R76_DPU_S_POINTER      0x4004  /* == RK3588 DPU_S_POINTER              */
#define R76_DPU_FEATURE_MODE   0x400C  /* == RK3588 offset, different value    */
#define R76_DPU_DATA_FORMAT    0x4010  /* 0 for the all-int8 program           */
#define R76_DPU_OFFSET_PEND    0x4014
#define R76_DPU_DST_BASE_ADDR  0x4018  /* RK3588 DPU_DST_BASE_ADD is 0x4020    */
#define R76_DPU_DST_SURF       0x401C  /* ow*oh_full                           */
#define R76_DPU_CUBE_WIDTH     0x4020  /* ow-1                                 */
#define R76_DPU_CUBE_HEIGHT    0x4024  /* oh_task-1                            */
#define R76_DPU_CUBE_NOTCH     0x4028
#define R76_DPU_CUBE_CHANNEL   0x402C  /* oc-1                                 */
#define R76_DPU_WDMA_SIZE0     0x4030  /* (oc-1)<<16 | mode const              */
#define R76_DPU_WDMA_SIZE1     0x4034  /* (oh_task-1)<<16 | (ow-1)             */
#define R76_DPU_NOTCH_CFG      0x4038
#define R76_DPU_ZERO_403C      0x403C
#define R76_DPU_BS_ALU_CFG     0x4044
#define R76_DPU_BS_MIN         0x4048
#define R76_DPU_BS_MAX         0x404C
#define R76_DPU_BS_CFG         0x4050
#define R76_DPU_BN_MIN         0x4058
#define R76_DPU_BN_MAX         0x405C
#define R76_DPU_BN_CFG         0x4060
#define R76_DPU_EW_MIN         0x406C
#define R76_DPU_EW_MAX         0x4070
#define R76_DPU_EW_MIN2        0x4074
#define R76_DPU_EW_MAX2        0x4078
#define R76_DPU_EW_CFG         0x407C
/* EW_CFG with the stage's own bypass (bit 0) and EW_LUT_BYPASS (bit 7) cleared — the
 * RK3588's field layout at a moved offset. This is what turns the LUT on. */
#define R76_DPU_EW_CFG_LUT     0x01004140u
#define R76_DPU_EW_CVT_OFFSET  0x4080
#define R76_DPU_EW_CVT_SCALE   0x4084
#define R76_DPU_EW_CLAMP_MIN   0x4088
#define R76_DPU_EW_CLAMP_MAX   0x408C
#define R76_DPU_EW_OP_VALUE0   0x4090
#define R76_DPU_EW_OP_VALUE1   0x4094
#define R76_DPU_ZERO_409C      0x409C
#define R76_DPU_OUT_CLAMP_MIN  0x40A4
#define R76_DPU_OUT_CLAMP_MAX  0x40A8
#define R76_DPU_OUT_CVT_OFFSET 0x40AC  /* RK3588 DPU_OUT_CVT_OFFSET is 0x4080  */
#define R76_DPU_OUT_CVT_SCALE  0x40B0  /* RK3588 0x4084                        */
#define R76_DPU_OUT_CVT_SHIFT  0x40B4  /* RK3588 0x4088                        */
/* ---- the DPU LUT bank ----
 * `0x4100` selects a table and a start offset and every write to `0x4104` stores one
 * entry and advances — the load program's window. The rest carry the input map a
 * consuming convolution reads: the index step, the two tables' domains (four lanes
 * each) and the two overflow clamps. */
#define R76_LUT_ACCESS_CFG     0x4100
#define R76_LUT_ACCESS_DATA    0x4104
#define R76_LUT_CFG            0x4108
#define R76_LUT_INFO           0x410C  /* two index selects: the step is 2^sel  */
#define R76_LUT_LE_START       0x4110  /* four lanes, 0x4110-0x411C             */
#define R76_LUT_LO_END         0x4140  /* four lanes, 0x4140-0x414C             */
#define R76_LUT_UNDERFLOW      0x4188  /* the value below LE_START, and 0x418C  */
#define R76_LUT_OVERFLOW       0x4190  /* the value at or above LO_END, + 0x4194*/
#define R76_LUT_SELECT_LO      0x00020000u
#define R76_LUT_SELECT_HI      0x00030000u
/* The load program's own LUT_CFG: the table is open for writing, not for reading. */
#define R76_LUT_CFG_LOAD       0x00ff0000u
/* A consuming convolution's LUT_CFG. [Manufactured capture, every activation] */
#define R76_LUT_CFG_USE        0x02000006u

#define R76_DPU_SURFACE_ADD    0x40B8  /* RK3588 DPU_SURFACE_ADD is 0x40C0     */
#define R76_DPU_ZERO_40BC      0x40BC
#define R76_DPU_CONST_40C0     0x40C0
#define R76_DPU_ZERO_40C8      0x40C8
#define R76_DPU_ZERO_40CC      0x40CC
#define R76_DPU_CONST_40D0     0x40D0

/* The coefficient buffer at BS_BASE_ADDR: 64-byte groups of 8 output channels, A
 * (int32 bias) at (oc%8)*4, B (weight zero point) at +32, C (multiplier) at +48.
 *
 * THE DEPTHWISE PATH READS A DIFFERENT GROUP. It is 48 bytes for the same 8 channels
 * and carries no B at all: A (int32) at (oc%8)*4 and C (int16) at 32 + (oc%8)*2.
 * Handing it the 64-byte group makes every channel past the first eight read its A
 * and its C out of the wrong group — the two indices drift apart at different rates,
 * because A strides 4 bytes and C strides 2 — so most channels multiply a bias by a
 * zero and vanish, a few square their own bias, and the C multipliers of one group
 * are read as the biases of the next. [HW sweep, H96 MAX M9] */
#define R76_COEFF_GROUP_OC       8   /* output channels per group, both layouts */
#define R76_COEFF_GROUP_BYTES    64
#define R76_COEFF_B_OFFSET       32
#define R76_COEFF_C_OFFSET       48
#define R76_COEFF_GROUP_BYTES_DW 48
#define R76_COEFF_C_OFFSET_DW    32

/* Byte offset, inside that same buffer, of the zeroed group BS_BASE_ADDR1 reads. */
static size_t r76_shift_offset_p(unsigned oc, int dw)
{
    unsigned g = (oc + R76_COEFF_GROUP_OC - 1) / R76_COEFF_GROUP_OC;
    return (size_t)g * (dw ? R76_COEFF_GROUP_BYTES_DW : R76_COEFF_GROUP_BYTES);
}

static size_t r76_shift_offset(unsigned oc) { return r76_shift_offset_p(oc, 0); }

#define R76_RDMA_S_POINTER     0x5004  /* == RK3588 DPU_RDMA_S_POINTER         */
#define R76_RDMA_CUBE_WIDTH    0x500C  /* == RK3588 offset                     */
#define R76_RDMA_CUBE_HEIGHT   0x5010  /* == RK3588 offset                     */
#define R76_RDMA_CUBE_CHANNEL  0x5014  /* == RK3588 offset                     */
#define R76_RDMA_SRC_BASE_ADDR 0x5018  /* == RK3588 offset                     */
#define R76_RDMA_BRDMA_CFG     0x501C  /* == RK3588 offset, different value    */
#define R76_RDMA_BS_BASE_ADDR  0x5020  /* per-OC int32 bias cube               */
#define R76_RDMA_BS_BASE_ADDR1 0x5024
#define R76_RDMA_NRDMA_CFG     0x5028
#define R76_RDMA_BN_BASE_ADDR  0x502C
#define R76_RDMA_ZERO_5030     0x5030
#define R76_RDMA_ERDMA_CFG     0x5034
#define R76_RDMA_EW_BASE_ADDR  0x5038
#define R76_RDMA_EW_SURF       0x5040
#define R76_RDMA_FEATURE_MODE  0x5044
#define R76_RDMA_SRC_DMA_CFG   0x5048
#define R76_RDMA_SURF_NOTCH    0x504C
#define R76_RDMA_PAD_CFG       0x5064
#define R76_RDMA_EW_SURF_NOTCH 0x506C
#define R76_RDMA_ZERO_5078     0x5078
#define R76_RDMA_ZERO_507C     0x507C

/* ============================================================================
 * SECTION — mode constants
 *
 * Words that the captures show varying only between direct and depthwise, with no
 * further geometry dependence. Emitted verbatim rather than decomposed into
 * fields: the sub-bit meanings are not pinned by the captures, and inventing a
 * field decomposition would claim more than the evidence supports.
 *
 * ONE OF THEM IS NOT A CONSTANT. The depthwise BS config carries a 2-bit channel
 * field, which the original captures could not separate from the stride because
 * every C=32 program in them is stride 1 and every C=64 one is stride 2. Manufactured
 * captures across 22 channel counts at both strides separate the two: the field
 * tracks the CHANNEL COUNT and is flat in the stride. See r76_dw_bs_cfg().
 * ==========================================================================*/

#define R76_CORE_MISC_DIRECT   0x10000001u
#define R76_CORE_MISC_DW       0x1000000Au
#define R76_CORE_MISC_ARGB     0x10000081u  /* one extra bit below PROC_PRECISION */
#define R76_DPU_FMODE_DIRECT   0x40000004u
#define R76_DPU_FMODE_DW       0x4000000Cu
#define R76_DPU_WDMA0_DIRECT   0x00000710u
#define R76_DPU_WDMA0_DW       0x00000310u
#define R76_DPU_NOTCH_DIRECT   0x00120080u
#define R76_DPU_NOTCH_DW       0x00100092u
#define R76_DPU_BS_CFG_DIRECT  0x80011111u
/* The depthwise base word, at ONE 16-channel group. Bits[9:8] carry the group count
 * minus one, modulo 4 — see r76_dw_bs_cfg(), which is what the emitter calls. */
#define R76_DPU_BS_CFG_DW      0x00013033u

/* The float datapath's own two words, transcribed from a vendor float capture and
 * constant across every geometry it emits (ic 8-64, oc 32/64, k 1/3, planes 16 and
 * 32). Each is a ONE-BIT-CLASS change from the direct integer word beside it, and
 * each is load-bearing on its own: with the integer word in either slot the
 * contraction reads every feature surface TWICE and skips the odd ones.
 *
 *   0x4038  low half 0x0092 rather than 0x0080. The high half is free (0x0012 also
 *           computes) but must be non-zero, or the DPU writes nothing at all.
 *   0x4050  bit 31 CLEAR. That bit alone is the defect: leaving it set with every
 *           other float field right returns +inf, the accumulator having summed the
 *           doubled reads. The low nibbles are the write-extent field and do not
 *           enter here.
 * [source-confirmed, RKNN-Toolkit2 rk3576 float build; HW sweep, H96 MAX M9] */
#define R76_DPU_NOTCH_FLOAT    0x00100092u
#define R76_DPU_BS_CFG_FLOAT   0x00021111u
#define R76_RDMA_BRDMA_DIRECT  0x00000710u
#define R76_RDMA_BRDMA_DW      0x00000510u
#define R76_RDMA_FMODE_DIRECT  0x40000010u
#define R76_RDMA_FMODE_DW      0x40000012u
/* Two DPU_RDMA words the vendor's FLOAT programs carry a different constant in, on the
 * direct and the first-conv path alike and at every geometry. Both are reproduced and
 * both are bit-exact on hardware.
 *
 * The THIRD one is not, and it is the case that shows register fidelity is not the
 * goal — computing is. BRDMA_CFG (0x501C) reads 0x100 in every vendor float program
 * against the integer path's 0x710, and emitting the vendor's value makes the DPU
 * write NOTHING AT ALL: the surface comes back untouched, with no fault and nothing in
 * dmesg. It is the BS operand reader, and it does not stand alone — paired with the BS
 * ALU config the same programs carry (0x4044 = 2, where the integer path uses 1) the
 * writer runs again, but the arithmetic is then wrong on about a tenth of the surface
 * (1866/2048, worst relative error 0.016). So the vendor's float epilogue is a
 * different BS ARRANGEMENT, not a different constant, and this library's A/B/C
 * coefficient group is packed for the integer one — which is bit-exact at 0x710 with
 * either ALU mode. Keep 0x710 until the whole arrangement is decoded together.
 * [HW sweep, H96 MAX M9; leave-one-out over the six float-path registers] */
#define R76_RDMA_ERDMA_FLOAT   0x00000001u
#define R76_RDMA_FMODE_FLOAT   0x40010050u

/* ============================================================================
 * SECTION — precision
 *
 * EVERY CAPTURE IS int8. The precision fields are therefore all zero in them and
 * none of this is transcribed: it is the RK3588's own field packing carried over to
 * the RK3576 words that play the same role, which is the same reasoning that turned
 * out right for CNA_CVT_CON0 and wrong for nothing yet — but it is an inference, and
 * a wrong one here writes a full, correctly sized, WRONG surface rather than
 * faulting.
 *
 * Three of the four words decode consistently under the RK3588 packing at int8,
 * which is what makes it the leading candidate rather than a guess:
 *
 *   CNA 0x100C   RK3588 CNA_CONV_CON1 = proc<<7 | in<<4 | conv_mode.  The captures
 *                carry exactly conv_mode (0 direct, 1 depthwise) with both precision
 *                fields zero, as int8 requires.
 *   CORE 0x3018  RK3588 CORE_MISC_CFG = proc<<8 | qd_en.  Captured bits [10:8] are
 *                zero.  Bit 0 is SET in the RK3576 int8 word where the RK3588 clears
 *                qd_en for int8 — so either the bit means something else here or the
 *                low nibble is not qd_en at all.  Sweep it.
 *   DPU 0x4010   RK3588 DPU_DATA_FORMAT = out<<29 | in<<26 | proc.  Zero in every
 *                capture, which is all-int8 under that packing.
 *   DPU 0x400C   feature mode; carries conv_mode, not precision.
 *
 * Everything here is one register value, so the sweep harness moves any of it with
 * ROCKET_RK3576_SET rather than a rebuild. See tests/rk3576_fp16_sweep.c.
 * ==========================================================================*/

/* The value PROC_PRECISION carries for a given operand precision. It is the OPERAND
 * width, not the datapath width: a float conv programs float16 here and multiplies
 * fp16 operands, and programming the fp32 value instead reads each feature surface
 * twice. Transcribed from a vendor float capture; integer precisions keep their own
 * value, which is what every int8 capture holds.
 * [source-confirmed, RKNN-Toolkit2 rk3576 float build; HW sweep, H96 MAX M9] */
static inline unsigned r76_proc_precision(unsigned prec)
{
    return prec;
}

/* Bytes per feature/weight element. The int8 column is measured; the 2-byte column
 * is what the RK3588 uses for the same precisions. */
static inline unsigned r76_elem_bytes(unsigned prec)
{
    switch (prec) {
        case PREC_FP16:
        case PREC_BF16:
        case PREC_INT16:   return 2;
        default:                return 1;   /* int8, int4 (packed by the caller) */
    }
}

/* Whether a precision runs the float datapath — which decides the cube groups, the
 * coefficient C unit and the DPU narrowing, none of which the integer path shares. */
static inline int r76_is_float(unsigned prec)
{
    return prec == PREC_FP16 || prec == PREC_BF16;
}

/* The FLOAT weight cube's channel groups, and the float feature cube's lane count.
 * None of the three is the int8 value: the int8 cube groups both channel axes by 32
 * and packs 16 lanes into a 16-byte atom. See the float weight cube section below.
 *
 * The OUTPUT group is observable only at k > 1 and at a full input-channel group.
 * The kernel index sits between it and the (oc2, ic2) pair, so at k = 1 it cancels —
 * (oc/G)*G + oc%G = oc for any G — and a sweep there reports whatever it started
 * with while testing nothing. It is 16, read off the part at ic = 16 with k = 3 and
 * k = 5. [HW sweep, H96 MAX M9] */
#define R76_FP16_W_OC_GROUP 16u
#define R76_FP16_W_IC_GROUP 16u
#define R76_FP16_FEAT_C2    8u

/* The depthwise weight cube's channel group — 32, decoded from captures with a
 * unique value per (channel, tap). See rocket_rk3576_weight_dw(). */
#define R76_DW_W_GROUP      32u
/* The INT8 cube's channel group is SIXTY-FOUR, which the float one's 32 is not. Two
 * shapes hide the difference and both were the ones already passing: at one group the
 * two layouts coincide, and at k=1 there is a single tap so the group base and the tap
 * stride cannot be told apart. C=64 k=3 separates them, and there `rk3576_conv_gate
 * dwmap` predicts 576 of 576 (channel, tap) positions at 64 and 64 of 576 at 32.
 * [HW sweep, H96 MAX M9] */
#define R76_DW_W_GROUP_INT8 64u

/* ============================================================================
 * SECTION — derived geometry
 * ==========================================================================*/

/* CBUF data entries: the feature row's 64-byte granule count. Same quantity the
 * RK3588 emitter puts in CNA_CBUF_CON1; the RK3576 writes it twice (0x103c hi and
 * 0x1044 lo). Rounded UP — every capture has iw*ic a multiple of 64, so the gate
 * cannot tell ceil from floor, and rounding up is the side that cannot under-size
 * a DMA.
 *
 * The element size enters here and nowhere else on the feature side: the line
 * stride (0x1090, iw*4 in 4-byte units) and both surface strides (0x1094/0x1098, in
 * 16-byte units) count ATOMS, and an atom stays 16 bytes when C2 halves from 16
 * int8 lanes to 8 fp16 ones — so those three words are element-size independent.
 * The RK3588 makes the same change in the same one place, dividing by 32 instead of
 * 64 for fp16 against the same iw*ic. */
static inline unsigned r76_data_entries_p(unsigned iw, unsigned ic, unsigned elem)
{
    return (iw * ic * elem + 63u) / 64u;
}

static inline unsigned r76_data_entries(unsigned iw, unsigned ic)
{
    return r76_data_entries_p(iw, ic, 1u);
}

/* ============================================================================
 * SECTION — the depthwise channel granules
 *
 * The depthwise path rounds its channel count in TWO different places, and the two
 * roundings are not the same number. Both are transcribed from manufactured vendor
 * captures at 22 channel counts from 8 to 256 (tests/data/rk3576-vendor-capture/dw/,
 * rebuilt by mkdw.py). [source-confirmed, RKNN-Toolkit2 rk3576 depthwise builds]
 *
 *   r76_dw_cw  — the WEIGHT granule, C rounded up to 16. Sizes the weight cube
 *                (0x101C, 0x1020) and the per-kernel byte term (0x1030 hi).
 *
 *   r76_dw_cf  — the FEATURE granule. C rounded up to 16, and then, if that lands on
 *                a count whose 16-channel group index is 3 mod 4, up one group more.
 *                Sizes the CBUF entry count (0x1028, 0x103C, 0x1044). Read as
 *                hardware: channels are fetched in blocks of 64, and the trailing
 *                partial block holds 1, 2 or 4 sixteens — never 3 — so 48 rounds to
 *                64 and 112 to 128 while 80 and 144 stay put.
 *
 * The 2-bit field in the depthwise BS config (0x4050 bits[9:8]) is the group count
 * MINUS ONE, taken modulo 4, and computed on the UNROUNDED group count: C=48 carries
 * 2 there while its feature allocation is 64's. The emitter carried the C=32 word
 * unconditionally, which programmed the BS stage with a word the vendor never uses
 * above C=32 — and a misconfigured BS stage on this part writes a full but entirely
 * empty surface.
 * ==========================================================================*/

static inline unsigned r76_dw_cw(unsigned c) { return (c + 15u) & ~15u; }

static inline unsigned r76_dw_cf(unsigned c)
{
    unsigned g = r76_dw_cw(c) / 16u;
    return 16u * (g + ((g & 3u) == 3u ? 1u : 0u));
}

static inline uint32_t r76_dw_bs_cfg(unsigned c)
{
    unsigned g = r76_dw_cw(c) / 16u;
    return R76_DPU_BS_CFG_DW | (((g - 1u) & 3u) << 8);
}

/* Weight bytes per kernel (0x1030 hi). Direct is ic*kh*kw*2 across both non-dw
 * captures (k=3 and k=5). Depthwise is kh*kw*round16(ic)/8, transcribed at k=1, 3, 5
 * and 7 and at every channel count from 8 to 256. */
static inline unsigned r76_wbpk(unsigned ic, unsigned oc, unsigned kh, unsigned kw, int dw)
{
    (void)oc;
    return dw ? (kh * kw * r76_dw_cw(ic)) / 8u : (ic * kh * kw * 2u);
}

/* Trailing pad ACTUALLY CONSUMED by this task's last window, which is what the
 * RK3576 pad word carries — not the configured padding. The last window starts at
 * (out-1)*stride in padded coordinates and runs k wide; anything past
 * pad_lead + in_extent is pad. Reproduces all four captures, including the
 * depthwise one whose row window stops short of the image bottom (bottom pad 0
 * while right pad is 1). */
static inline unsigned r76_trail_pad(unsigned out, unsigned stride, unsigned k,
                                     unsigned pad_lead, unsigned in_extent)
{
    unsigned reach = (out - 1u) * stride + k;
    unsigned have  = pad_lead + in_extent;
    return reach > have ? reach - have : 0u;
}

/* 0x1018. Two values across the captures: 0x40000404 when the task covers the whole
 * feature plane, 0x40000505 when it reads a row window of a taller one, and the
 * vendor's sliced ARGB streams add 0x040b / 0x0606 / 0x060c. Reproduced here so the
 * emitted program stays byte-identical to the captures — but on the direct int8 path
 * only BIT 30 is live. Clearing it corrupts the whole surface; the low 16 bits are
 * don't-care, with 0x0404, 0x0505, 0x040b and 0x0000 all bit-exact on windowed and
 * un-windowed tasks alike. [HW sweep, H96 MAX M9] */
static inline uint32_t r76_cna_format(int windowed)
{
    return windowed ? 0x40000505u : 0x40000404u;
}

/* ============================================================================
 * SECTION — the first-conv ARGB sub-encoding
 *
 * A convolution whose input is a PACKED IMAGE — 3 or 4 interleaved bytes per pixel,
 * not the NC1HWC2 cube every other layer reads — runs on its own CNA datapath. The
 * RK3588 has the same one (Mesa drives it as CNA_CONV_CON1 NONALIGN_DMA |
 * GROUP_LINE_OFF | ARGB_IN for a 1-channel input); the RK3576 captures show its
 * 3-channel form. Twelve captured programs pin it, at two image sizes (224x224 and
 * 64x64) and two row splits.
 *
 * It matters because it is the only way a vision model's stem runs on this part at
 * all: the normal path needs ic to be a multiple of 32, and an RGB image is 3.
 *
 * WHAT THE DATAPATH DOES. The CNA reads the packed row straight out of DDR, and the
 * CVT — bypassed on every other layer — expands each pixel to FOUR int8 lanes and
 * applies a per-channel scale and offset while doing it. The kernel's horizontal
 * extent is then folded into the channel axis: the conv the MAC sees is kh x 1 over
 * 4*kw channels, which is why the programmed channel count (0x1028) and the DMA's
 * channel count (0x107C) disagree in these programs — 12 against 3 at kw=3.
 *
 * That fold is the one inference here that the captures cannot separate. Every ARGB
 * capture is kw=3, so `4*kw` and the constant 12 fit equally, as do several readings
 * of the 48-element weight kernel. The hardware separates them: programmed as 4*kw,
 * the int8 first conv is bit-exact against a CPU model at kw 3, 5 and 7.
 * [HW sweep, H96 MAX M9]
 *
 * THE WEIGHT CUBE. The found programs pin only its SIZE and stride —
 * oc * kh * round16(4*kw) bytes, one 16-byte row per kernel row per output channel —
 * because the weights live in a separate BO no capture carries. The FLOAT cube's own
 * layout is decoded, from manufactured captures whose weights are unique per position
 * (tests/data/rk3576-vendor-capture/argb/mkargb.py):
 *
 *     slot(oc, c, kh, kw) = (oc/16) * (KH*KW*64)
 *                         + kh * (KW*64)
 *                         + kw * 64
 *                         + (oc%16) * 4
 *                         + c
 *
 * a weight in a SIXTEEN-BIT slot, four lanes per (output channel, tap) with lane c
 * carrying image channel c and any lane past ic left don't-care, output channels
 * INTERLEAVED in groups of sixteen inside one tap, and the tap axis kh-outer. The 64
 * is 16 output channels x 4 lanes. Note that `4*kw` is NOT rounded up to 16 here, so
 * this layout's element count is not the byte size the register program declares.
 * Reproduced at ic 3 and 4, k 1/3/5 and oc 16/32. [source-confirmed, RKNN-Toolkit2
 * rk3576 float build]
 *
 * THE INT8 CUBE is not this one — the depthwise path already showed that this part's
 * int8 and float cubes are different objects — and a quantized ARGB capture does take
 * the ARGB path (0x100C reads 0x2000a006, exactly the found value) but its weights do
 * not survive as a findable value set. It was read off the part instead, with an
 * impulse image and a one-byte cube: see rocket_rk3576_weight_argb_int8().
 *
 * ONE CORRECTION from these captures: the low field of 0x100C is not precision-
 * independent. The found int8 ARGB programs carry 0x2000a006 and the float ones
 * 0x2020a122, so it is 6 at int8 and 2 at fp16 — bit 2 clears on the float path while
 * GROUP_LINE_OFF and ARGB_IN stay where they are.
 * ==========================================================================*/

/* The CVT expands every pixel to this many int8 lanes, whatever the image carries. */
#define R76_ARGB_LANES 4u

/* CVT truncate: the scale is Q14, so the shift that returns (x + offset) unchanged
 * at unit gain is 14. Captured as 14 in all three live channel fields. */
#define R76_ARGB_CVT_TRUNCATE 14u
#define R76_ARGB_CVT_SCALE    (1u << R76_ARGB_CVT_TRUNCATE)   /* Q14 unity */

/* CNA_CONV_CON1 (0x100C) fields, which the RK3576 keeps at the RK3588's positions —
 * one of the few geometry-block registers that does. GROUP_LINE_OFF is bit 29 and
 * ARGB_IN is bits[15:12] on both parts, and the captured ARGB_IN of 0xA sits exactly
 * where Mesa's 1-channel 0x8 does, one per extra image channel. */
#define R76_CNA_CON1_GROUP_LINE_OFF (1u << 29)
#define R76_CNA_CON1_ARGB_IN_SHIFT  12
/* The mode nibble, beside direct (0) and depthwise (1). It is not precision-
 * independent: bit 2 is set on the int8 first conv and clear on the float one, which
 * reads as the fold — the int8 path folds the kernel width into the channel axis and
 * the float path does not. Both values are transcribed, neither is swept. */
#define R76_ARGB_CONV_MODE          6u
#define R76_ARGB_CONV_MODE_FLOAT    2u

/* Bit 21 of the same word, set in every vendor FLOAT program and in no integer one.
 * It is not optional and it is not implied by the two precision fields: with the
 * precisions right and this bit clear the contraction still reads each surface
 * twice, exactly as it does with the bit set and a precision wrong.
 * [source-confirmed, RKNN-Toolkit2 rk3576 float build; HW sweep, H96 MAX M9] */
#define R76_CNA_CON1_FLOAT_EN       (1u << 21)

/* The channel count PROGRAMMED at 0x1028.
 *
 * The two precisions do NOT agree here, and the difference is the whole shape of the
 * datapath. At INT8 the kernel's width is folded into the channel axis — 4 lanes per
 * pixel column, kw columns, so 12 at kw=3, which is what every int8 capture carries
 * against a feature DMA of 3. At FP16 there is no fold: the programmed count is the
 * image's own channel count and the taps stay on the kernel axis, which is also what
 * the decoded float weight cube says (it carries explicit kh and kw axes with four
 * lanes inside a tap, where a folded cube would carry the columns inside the lanes).
 * Separated by manufactured captures at kw 1/3/5/7, all of which program ic.
 * [source-confirmed, RKNN-Toolkit2 rk3576 float build] */
static inline unsigned r76_argb_ic_prog(unsigned kw, unsigned ic_img, int is_float)
{
    return is_float ? ic_img : R76_ARGB_LANES * kw;
}

/* Weight ELEMENTS per output channel. At int8 the fold pads each kernel row out to a
 * 16-byte row; at fp16 it is a dense 4 lanes per tap, which is why the float cube's
 * `4*kw` is not rounded up to 16. */
/* The int8 kernel ROW: 4 lanes per tap column padded up to a 16-byte row. It is the
 * stride of the int8 weight cube's output-channel axis as well as the emitter's own
 * declared row, which is why it has a name. Separated from a constant 16 by k=5 and
 * k=7, where it is 32. [HW sweep, H96 MAX M9] */
static inline unsigned r76_argb_weight_row(unsigned kw)
{
    return (R76_ARGB_LANES * kw + 15u) & ~15u;
}

static inline unsigned r76_argb_weight_elems(unsigned kh, unsigned kw, int is_float)
{
    return is_float ? R76_ARGB_LANES * kh * kw
                    : kh * r76_argb_weight_row(kw);
}

/* CBUF granules per feature row: the image row expanded to 4 lanes per pixel, in
 * 64-byte granules.
 *
 * The +1 is the INT8 fold's lookahead — the last output column of the row reads kw
 * pixels, which reach past the granule its own pixel sits in — so it goes with the
 * fold and the float path has none. Measured at three widths on the float path
 * (iw 16/32/64 give 2/4/8 with no k term at k 1/3/5/7), and both captured int8
 * widths carry exactly +1. */
static inline unsigned r76_argb_entries(unsigned iw, unsigned elem, int is_float)
{
    return iw * R76_ARGB_LANES * elem / 64u + (is_float ? 0u : 1u);
}

/* DDR row stride of the PACKED image, in 16-byte units. Not the normal path's
 * iw*4: that counts one NC1HWC2 channel-group row (iw*16 bytes) in 4-byte words,
 * and there is only one surface here. The element size enters because a float
 * packed image is 3 or 4 interleaved fp16 per pixel, not bytes. */
static inline unsigned r76_argb_line_stride(unsigned iw, unsigned ic_img, unsigned elem)
{
    return iw * ic_img * elem / 16u;
}

/* CNA_CVT_CON0 (0x1048), which packs exactly as the RK3588's: four 6-bit truncate
 * fields above the four mode bits. The live image channels take truncate 14 against
 * the Q14 scale; the unused lanes stay at 0, and CVT_BYPASS is CLEAR — this is the
 * only captured program in which the converter runs at all. */
static inline uint32_t r76_argb_cvt_con0(unsigned ic_img)
{
    uint32_t v = 0;
    unsigned c;
    for (c = 0; c < ic_img && c < 4u; c++)
        v |= (R76_ARGB_CVT_TRUNCATE & 0x3Fu) << (4 + 6 * c);
    return v;
}

/* ============================================================================
 * SECTION — address-placement RE knobs
 *
 * Every address register in the captures reads zero — the vendor patches them at
 * load time — so which offset carries which address is an inference, not a
 * measurement. One of them IS measured: a row-sliced capture puts that slice's
 * exact byte offset in 0x1088, which pins the feature address. The weight address
 * at 0x1110 is assumed by analogy with the RK3588, and the same kind of assumption
 * about the feature address (0x1070) turned out to be wrong.
 *
 * So the placement is sweepable on hardware:
 *   ROCKET_RK3576_WADDR_REG=0x____   put the weight address at this offset instead
 *   ROCKET_RK3576_FADDR_REG=0x____   likewise for the feature address
 *   ROCKET_RK3576_ADDR_SHOTGUN=1     write the weight address into EVERY register
 *                                    the captures leave at zero, at once — one run
 *                                    that says whether the address is the problem
 *                                    at all, before bisecting which offset it is.
 * ==========================================================================*/

/* Registers the vendor stream writes as zero: the candidate slots for an address
 * the captures cannot show us. */
static const uint16_t r76_zero_regs[] = {
    0x1060, 0x1064, 0x1068, 0x106C, 0x1070, 0x1074,
    0x109C, 0x1100, 0x1104, 0x1140, 0x1144,
};

static uint16_t r76_env_reg(const char *name, uint16_t dflt)
{
    const char *e = getenv(name);
    return e ? (uint16_t)strtoul(e, NULL, 0) : dflt;
}

/* Value for one of the normally-zero registers, after the knobs above have had
 * their say. Keeps the emit sequence a straight-line list. */
static uint32_t r76_zero_value(uint16_t reg, const uint32_t *zval)
{
    size_t i;
    for (i = 0; i < sizeof r76_zero_regs / sizeof r76_zero_regs[0]; i++)
        if (r76_zero_regs[i] == reg) return zval[i];
    return 0;
}


static unsigned r76_cbuf_bias(void) { return 0u; }
/* ============================================================================
 * SECTION — the emitter
 * ==========================================================================*/

/*
 * Emit one RK3576 conv task. Register order follows the vendor stream exactly
 * (interleaved S_POINTER preamble, then CNA, CORE, DPU, DPU_RDMA), so a dump of
 * this program lines up entry-for-entry with a vendor dump. Nothing fires until
 * the PC trailer, so the order is a diffability choice, not a correctness one —
 * except for the S_POINTER writes, which select the register group and must come
 * before their block's registers.
 */
/* What the fill below passes the emitter, by block. Each member is a quantity of the task,
 * not a register image: the emitter packs the RK3576's own register layout from them. The
 * widths are the ones the emission was validated with, so a value past one wraps the same
 * way. */
struct r76_cna {
    uint8_t  conv_mode, in_precision, proc_precision;
    uint8_t  conv_x_stride, conv_y_stride;
    uint16_t datain_width, datain_height, datain_channel;
    uint16_t dataout_width, dataout_height;
    uint8_t  weight_width, weight_height;
    uint16_t weight_kernels;
    uint8_t  data_sign, cvt_type, cvt_bypass;
    uint16_t cvt_scale0, cvt_scale1, cvt_scale2, cvt_scale3;
    uint16_t data_offset;
    uint8_t  pad_left, pad_top;
    uint32_t pad_con1;                 /* the value a border reads */
    uint32_t feature_base_addr, decompress_addr0;
    uint8_t  weight_burst_len, data_burst_len;
    uint32_t line_stride;
};

struct r76_core {
    uint8_t  proc_precision, dw_en;
    uint16_t dataout_width, dataout_height, dataout_channel;   /* each minus one */
};

struct r76_dpu {
    uint8_t  conv_mode, in_precision, proc_precision, out_precision;
    uint32_t dst_base_addr, dst_surf_stride;
    uint8_t  fp32tofp16_en;
    uint32_t out_cvt_offset;
    uint16_t out_cvt_scale;
    uint8_t  out_cvt_shift, out_cvt_round;
    uint8_t  bias_en;
    uint32_t bias_base_addr;
};

/* CBUF row reuse, as the vendor's continuation tasks program it. All zero — which is
 * what the plain entry points pass — is "refetch the whole window at base 0", the
 * form validated on hardware. See gen_conv2d_int8_rk3576_reuse() in the header. */
struct r76_reuse {
    unsigned continuation;   /* this task is not the first of its plane        */
    unsigned retained_rows;  /* leading window rows already in the CBUF        */
    unsigned resident;       /* CBUF granules the sequence has filled so far   */
};

static int gen_conv2d_task_rk3576(uint64_t *ops, const struct r76_cna *cna,
                                  const struct r76_core *core, const struct r76_dpu *dpu,
                                  int dw, int argb, unsigned ih_full, unsigned oh_full,
                                  unsigned pad_right, unsigned pad_bottom,
                                  unsigned cbuf_f, const struct r76_reuse *reuse,
                                  const lut_rk3576_t *lut, unsigned in_surf_elems,
                                  unsigned in_pitch_w)
{
    int i = 0;
    unsigned iw  = cna->datain_width,  ih  = cna->datain_height;
    unsigned ic  = cna->datain_channel;   /* on the ARGB path: the IMAGE's channels */
    unsigned ow  = cna->dataout_width, oh  = cna->dataout_height;
    unsigned oc  = (unsigned)core->dataout_channel + 1u;
    unsigned kh  = cna->weight_height, kw = cna->weight_width;
    unsigned elem = r76_elem_bytes(cna->in_precision);
    /* The float datapath is a mode, not a width: three words below take a different
     * value for it and each one alone decides whether the contraction reads every
     * feature surface once or twice. */
    int is_float = r76_is_float(cna->in_precision);
    /* The ARGB path programs a channel count that is not the image's (the kernel
     * width folded into 4 lanes per pixel column), a CBUF row that is the image row
     * expanded to those lanes, and a weight kernel padded to a 16-byte row per kernel
     * row. Everything downstream of the CNA is the direct path's. */
    unsigned ic_prog = argb ? r76_argb_ic_prog(kw, ic, is_float) : ic;
    /* The depthwise CBUF entry count is taken against the FEATURE granule, which
     * rounds the channel count past 16 in the one residue the hardware will not fetch
     * a partial block of. The weight cube rounds to 16 instead. */
    unsigned entries = argb ? r76_argb_entries(iw, elem, is_float)
                            : (dw ? r76_data_entries_p(iw, r76_dw_cf(ic), elem)
                                  : r76_data_entries_p(iw, ic, elem));
    /* THE FETCH LENGTH AND THE DDR ROW STRIDE ARE TWO REGISTERS, not one quantity in
     * two units. `entries` above is the row's granule count and sizes the CBUF at
     * 0x103C and 0x1028; the granule count at 0x1044's LOW half is what the feature
     * DMA ADVANCES BY between rows. They are equal in every capture because every
     * capture has a tight plane, which is why the pair reads as one number.
     * [HW sweep, H96 MAX M9, tests/rk3576_conv_pitch.c map mode: a 16-wide plane in
     * 20-wide rows reads at stride 16 with everything derived, at stride 20 with this
     * one half moved, and 0x1090 — the register a source read named as the line
     * stride — advances by its own value once every FOUR rows and cannot express a
     * pitch at all.] */
    unsigned entries_ddr = (!argb && !dw && in_pitch_w)
                             ? r76_data_entries_p(in_pitch_w, ic, elem) : entries;
    /* Weight ELEMENTS per output channel, and the two registers built from them.
     * 0x1020 carries the count scaled by the element size — the BYTES one output
     * channel occupies — and 0x1030's high half carries twice the raw count. The two
     * coincide at fp16, which is why one register can look like the other; at int8
     * they differ by the factor of two and at fp16 by nothing. Depthwise is its own
     * pair: a depthwise weight occupies a 16-bit slot whatever the precision, so its
     * element count is already the float one and must NOT be scaled again. */
    unsigned welem_count = argb ? r76_argb_weight_elems(kh, kw, is_float)
                                : (dw ? r76_dw_cw(oc) : ic) * kh * kw;
    unsigned welems = dw ? welem_count : welem_count * elem;
    unsigned wbpk = argb ? welem_count * 2u : r76_wbpk(ic, oc, kh, kw, dw);
    unsigned line_stride = argb ? r76_argb_line_stride(iw, ic, elem) : cna->line_stride;
    /* The rows this task actually FETCHES, and where in the CBUF they land. Without
     * reuse these reduce to the whole window at base 0. */
    unsigned fetch_rows = ih - (reuse->retained_rows < ih ? reuse->retained_rows : 0u);
    /* THE FEATURE DMA'S BUDGET IS A ROW COUNT, AND IT IS SPENT AT THE ROW ADVANCE.
     * The DMA stops after `fetch_rows * entries` granules of ADDRESS, not of data, so a
     * pitched walk — which advances `entries_ddr` per row while still staging `entries`
     * — runs out part way down the plane and every row past that reads whatever the
     * DMA had left. The map departs at exactly the atom where that total is spent, at
     * two geometries, and inflating this ONE field in proportion makes it affine to the
     * last row. The window grid does not follow it: the output extent and both derived
     * pads come from the real geometry, so a pitched task still synthesizes the
     * trailing pad an inflated PLANE would have read real bytes for.
     * [HW sweep, H96 MAX M9, tests/rk3576_conv_pitch.c] */
    unsigned dma_rows;
    /* A constant granule offset added to both, which moves WHERE in the CBUF this
     * task stages without changing anything about what it computes — see the
     * CBUF-base RE knob below. Zero unless a bring-up sweep sets it. */
    unsigned cbuf_bias        = r76_cbuf_bias();
    unsigned cbuf_fetch_base  = reuse->resident + cbuf_bias;
    unsigned cbuf_window_base = reuse->resident - entries * reuse->retained_rows
                                + cbuf_bias;
    int windowed = (ih < ih_full);
    /* THE TWO KERNEL AXES IN ONE WORD, AND THE LOW HALF IS THE HEIGHT.
     *
     * `0x1024`'s high half carries the kernel: bits [31:24] are the WIDTH and [23:16] the
     * HEIGHT. A SQUARE kernel cannot tell that map from its transpose, and every vendor
     * capture this was transcribed from is square, as is every cell of every conv gate
     * here and every kernel in the first four networks — so the transposed assignment
     * computed a full, correctly sized, entirely plausible surface and nothing could see
     * it. The same shape of trap as the PPU's pad nibbles, on the other block.
     *
     * Measured on Inception V3, which is the first graph here with a non-square kernel:
     * its 34 layers at 1x7, 7x1, 1x3 and 3x1 over planes 17 and 8 are wrong in every
     * element region with the halves the other way round and BIT-EXACT with this one,
     * while all 61 square-kernel convolutions are unmoved.
     * [HW sweep, H96 MAX M9, tests/rk3576_net_gate.c --net iv3]
     *
     * ROCKET_RK3576_KSWAP=1 puts the old assignment back; it is the control that made
     * this a measurement rather than a guess, and it is kept for the same reason. */
    const char *kswap_env = getenv("ROCKET_RK3576_KSWAP");
    int kswap = kswap_env && *kswap_env && *kswap_env != '0';
    uint32_t kword = kswap
                       ? (uint32_t)(((kh - 1u) & 0xFFu) << 8 | ((kw - 1u) & 0xFFu))
                       : (uint32_t)(((kw - 1u) & 0xFFu) << 8 | ((kh - 1u) & 0xFFu));
    /* Address placement — the default is the transcribed one; see the RE knobs. */
    uint16_t faddr_reg = r76_env_reg("ROCKET_RK3576_FADDR_REG", R76_CNA_FEATURE_ADDR);
    uint16_t waddr_reg = r76_env_reg("ROCKET_RK3576_WADDR_REG", R76_CNA_DCOMP_ADDR0);
    int shotgun = getenv("ROCKET_RK3576_ADDR_SHOTGUN") != NULL;
    uint32_t zval[sizeof r76_zero_regs / sizeof r76_zero_regs[0]];
    size_t zi;

    dma_rows = entries_ddr > entries
                 ? (fetch_rows * entries_ddr + entries - 1u) / entries : fetch_rows;
    if (dma_rows > 0xFFFFu) {
        ROCKET_LOGE("rk3576 conv: a pitched feature row needs a DMA budget of %u rows, "
                    "past the 16-bit field — the task needs a smaller row window\n",
                    dma_rows);
        return -1;
    }

    for (zi = 0; zi < sizeof zval / sizeof zval[0]; zi++) {
        uint32_t v = 0;
        if (shotgun) v = cna->decompress_addr0;
        if (r76_zero_regs[zi] == faddr_reg) v = cna->feature_base_addr;
        if (r76_zero_regs[zi] == waddr_reg) v = cna->decompress_addr0;
        zval[zi] = v;
    }
#define R76_ZERO(reg) r76_zero_value(reg, zval)

    /* Interleaved S_POINTER preamble, verbatim from the vendor stream. The early
     * 0x1038 write is the vendor's; it is rewritten in place inside the CNA block.
     *
     * A LUT-consuming task carries 0x30 in all four instead of 0xE — the one thing
     * outside the DPU's own LUT bank that separates a vendor activation from its
     * bare-conv control, and it is in every one of them. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_S_POINTER, lut ? 0x30u : 0xEu);
    ops[i++] = REGCMD(TARGET_CORE, R76_CORE_S_POINTER, lut ? 0x30u : 0xEu);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_WEIGHT_SIZE2, 0x07);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_S_POINTER, lut ? 0x30u : 0xEu);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_S_POINTER, lut ? 0x30u : 0xEu);

    /* ---- CNA ----
     * Precision joins conv_mode in this word at the RK3588's CNA_CONV_CON1 offsets;
     * both fields are zero at int8, so the int8 program is byte-unchanged. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CONV_MODE,
                      (is_float ? R76_CNA_CON1_FLOAT_EN : 0u) |
                      ((uint32_t)(cna->proc_precision & 0x7) << 7) |
                      ((uint32_t)(cna->in_precision   & 0x7) << 4) |
                      (argb ? (R76_CNA_CON1_GROUP_LINE_OFF |
                               ((8u | ((ic - 1u) & 0x7u)) << R76_CNA_CON1_ARGB_IN_SHIFT) |
                               (is_float ? R76_ARGB_CONV_MODE_FLOAT
                                         : R76_ARGB_CONV_MODE))
                            : (dw ? 1u : 0u)));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CONV_CON2, 0xFFFu);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_STRIDE,
                      ((uint32_t)(cna->conv_y_stride & 0x7) << 3) |
                       (uint32_t)(cna->conv_x_stride & 0x7));
    /* Bit 31 marks a task that RETAINS rows from the previous one; the low bits are
     * the vendor allocator's, and a hardware sweep found only bit 30 live on the
     * direct int8 path. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_FORMAT,
                      r76_cna_format(windowed) |
                      (reuse->retained_rows ? 0x80000000u : 0u));
    /* Total weight bytes. The element size scales it — the depthwise form already
     * carries a 2 that is NOT the element size: a depthwise weight occupies a 16-bit
     * slot whatever its precision, which is why the float and int8 cubes for one
     * geometry are the same size. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_WEIGHT_BYTES,
                      argb ? (oc * welems)
                           : (dw ? (r76_dw_cw(oc) * kh * kw * 2u)
                                 : (ic * oc * kh * kw) * elem));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_WEIGHT_ELEMS, welems);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_KERNEL_OC, (kword << 16) | (dw ? 1u : (oc - 1u)));
    /* The CBUF granules this task FILLS — its fetched rows, not its window. The two
     * differ only when the previous task left the leading rows resident. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_SURF_CHANNEL,
                      ((entries * fetch_rows) << 16) | (ic_prog - 1u));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DATAIN_SIZE, ((iw - 1u) << 16) | (ih - 1u));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_WBPK_OW, (wbpk << 16) | (ow - 1u));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DATAOUT_ATOMS, ow * oh - 1u);
    /* 0x07 in every single-task capture; the sliced ARGB program varies its low bits.
     * Only bit 31 is live on the direct int8 path — 0x07, 0x010e and 0x10 are all
     * bit-exact, and setting bit 31 (0x80000010) corrupts the surface.
     * [HW sweep, H96 MAX M9] */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_WEIGHT_SIZE2,
                      0x07u | (reuse->continuation ? 0x80000000u : 0u));
    /* Granules per feature row, and — in the low half — the CBUF granule where this
     * task's WINDOW begins, which is where its retained rows already sit. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CBUF_ENTRIES,
                      (entries << 16) | (cbuf_window_base & 0xFFFFu));
    /* The granule allowance, not a constant — see the CBUF planning section. The
     * captures' two values are F=0 and F=1024, so a planned F reproduces them. The
     * low half is where FETCHING resumes: the window base plus the retained rows. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CBUF_CON0,
                      R76_CBUF_CON0_BASE |
                      ((cbuf_f & R76_CBUF_F_MASK) << R76_CBUF_F_SHIFT) |
                      (cbuf_fetch_base & 0xFFFFu));
    /* The low half is the entry count on the direct path and on the int8 first conv.
     * On the FLOAT first conv it is iw instead, measured at three widths — which is
     * also `entries * 8` and `iw*LANES*elem/8`, three readings that coincide at every
     * value the path can take, so the number is settled and the mechanism is not. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_IW_ENTRIES,
                      (iw << 16) | ((argb && is_float) ? iw : entries_ddr));
    /* Same field packing as RK3588 CNA_CVT_CON0, at a different offset: four 6-bit
     * truncate fields above the four mode bits. Every non-ARGB capture bypasses the
     * converter and leaves all four truncates at zero; the ARGB one runs it, which is
     * where the field layout is confirmed rather than assumed. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_CON0,
                      (argb ? r76_argb_cvt_con0(ic) : 0u) |
                      ((uint32_t)(cna->data_sign & 0x1) << 3) |
                      ((uint32_t)(cna->cvt_type  & 0x1) << 1) |
                       (uint32_t)(cna->cvt_bypass & 0x1));
    /* The RK3576 packs two CVT scales per register where the RK3588 pairs each scale
     * with its offset; the offsets get three registers of their own below. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_SCALE01,
                      ((uint32_t)cna->cvt_scale1 << 16) | cna->cvt_scale0);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_SCALE23,
                      ((uint32_t)cna->cvt_scale3 << 16) | cna->cvt_scale2);
    /* CVT_OFFSET0..2, one register per image channel, sign-extended. Zero on every
     * bypassed path; on the ARGB one they carry the negated zero point the captures
     * do, and are INERT there: the CNA reads each packed byte as a signed int8 with
     * nothing subtracted. [HW sweep, H96 MAX M9] A fourth
     * offset almost certainly lives at 0x1060 — the three here are consecutive and
     * there are four scales — but every capture leaves it zero, so it stays in the
     * address-shotgun list below rather than being claimed. */
    {
        int32_t off = (int32_t)(int16_t)cna->data_offset;
        ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_OFFSET0, (uint32_t)(ic > 0u ? off : 0));
        ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_OFFSET1, (uint32_t)(ic > 1u ? off : 0));
        ops[i++] = REGCMD(TARGET_CNA, R76_CNA_CVT_OFFSET2, (uint32_t)(ic > 2u ? off : 0));
    }
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_1060, R76_ZERO(R76_CNA_ZERO_1060));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_1064, R76_ZERO(R76_CNA_ZERO_1064));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_1068, R76_ZERO(R76_CNA_ZERO_1068));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_106C, R76_ZERO(R76_CNA_ZERO_106C));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_1070, R76_ZERO(R76_CNA_ZERO_1070));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_1074, R76_ZERO(R76_CNA_ZERO_1074));
    /* The feature DMA's own view of the fetch. On the normal path it repeats the
     * cube's width and height; on the ARGB path the width becomes the PACKED row's
     * granule count, because the DMA is walking interleaved image bytes and not a
     * channel-group plane. The row count is the BUDGET (see dma_rows above), which is
     * the fetched rows themselves everywhere but a pitched feature buffer. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DMA_SIZE,
                      ((argb ? line_stride - 1u : iw - 1u) << 16) | (dma_rows - 1u));
    /* The DMA's channel count is the IMAGE's on the ARGB path — 3 for RGB — while
     * 0x1028 above carries the folded count the MAC sees. The two disagreeing is the
     * clearest signature of this sub-encoding in a capture. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DMA_CHANNEL, ic - 1u);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_PAD_CON0,
                      ((pad_right  & 0xFFu) << 24) | ((pad_bottom & 0xFFu) << 16) |
                      (((uint32_t)cna->pad_left & 0xFFu) << 8) | ((uint32_t)cna->pad_top & 0xFFu));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_PAD_CON1, cna->pad_con1);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_FEATURE_ADDR,
                      faddr_reg == R76_CNA_FEATURE_ADDR ? cna->feature_base_addr : 0u);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DMA_CON0,
                      ((uint32_t)(cna->weight_burst_len & 0xF) << 16) |
                       (uint32_t)(cna->data_burst_len & 0xF));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_LINE_STRIDE, line_stride);
    /* The two surface strides. On the normal path they are the DDR channel-group jump
     * over the FULL plane and over this task's window, in 16-byte atoms. The ARGB
     * image has ONE surface — there is no second channel group to jump to — so both
     * carry the same quantity, the task's own packed rows: all twelve ARGB captures
     * hold line_stride*ih in both, at three window heights of the same image.
     *
     * The DDR one is a caller-supplied quantity when the feature cube is somebody
     * else's surface with a padded stride; `in_surf_elems` is zero everywhere else and
     * the derived plane stands. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_SURF_FULL,
                      argb ? line_stride * ih
                           : (in_surf_elems ? in_surf_elems : iw * ih_full));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_SURF_TASK,
                      argb ? line_stride * fetch_rows
                           : ((iw * fetch_rows + 3u) & ~3u));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_ZERO_109C, R76_ZERO(R76_CNA_ZERO_109C));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DCOMP_CTRL, R76_ZERO(R76_CNA_DCOMP_CTRL));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DCOMP_REGNUM, R76_ZERO(R76_CNA_DCOMP_REGNUM));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DCOMP_ADDR0,
                      (waddr_reg == R76_CNA_DCOMP_ADDR0 || shotgun) ? cna->decompress_addr0 : 0u);
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DCOMP_AMOUNT, R76_ZERO(R76_CNA_DCOMP_AMOUNT));
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DCOMP_AMOUNT1, R76_ZERO(R76_CNA_DCOMP_AMOUNT1));
    /* The full plane's extent — and on the ARGB path, NOT that at all. There it is
     * the CBUF row's granule count and that count minus one, which is why a
     * normal-path decode of an ARGB capture reads a nonsense full-plane height. The
     * ARGB program carries no full-plane height anywhere: it does not need one,
     * because its single surface makes every stride the task's own. */
    /* BOTH halves carry iw-1 on the normal path. The low half read as the full plane
     * height for as long as every capture was a SQUARE plane, where the two cannot be
     * told apart; rectangular ones separate them, and 142 non-ARGB programs carry
     * iw-1 twice with no exception. The ARGB path's own two halves are granule
     * counts. */
    ops[i++] = REGCMD(TARGET_CNA, R76_CNA_DATAIN_FULL,
                      argb ? (is_float ? (((entries - 1u) << 16) | (entries - 1u))
                                       : (((entries - 1u) << 16) | (entries - 2u)))
                           : (((iw - 1u) << 16) | (iw - 1u)));

    /* ---- CORE ----
     * The mode word carries the processing precision at the RK3588's CORE_MISC_CFG
     * bits [10:8]; the rest of the word is transcribed and is zero there at int8.
     * The ARGB path sets one more bit (7) below that field, transcribed as its own
     * mode constant — everything past the CNA is otherwise the direct path's. */
    /* Bit 0 is an INT8 marker, not part of the mode: every float capture clears it on
     * both the direct and the first-conv path, where every integer one sets it.
     * [source-confirmed, RKNN-Toolkit2 rk3576 float build] */
    ops[i++] = REGCMD(TARGET_CORE, R76_CORE_MISC_CFG,
                      ((argb ? R76_CORE_MISC_ARGB
                             : (dw ? R76_CORE_MISC_DW : R76_CORE_MISC_DIRECT))
                       & (is_float ? ~1u : ~0u)) |
                      ((uint32_t)(core->proc_precision & 0x7) << 8));
    ops[i++] = REGCMD(TARGET_CORE, R76_CORE_DATAOUT_SIZE0, ((oh - 1u) << 16) | (ow - 1u));
    ops[i++] = REGCMD(TARGET_CORE, R76_CORE_DATAOUT_SIZE1, oc - 1u);
    ops[i++] = REGCMD(TARGET_CORE, R76_CORE_CLIP_TRUNCATE, 0x0);

    /* ---- DPU ---- */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_FEATURE_MODE,
                      dw ? R76_DPU_FMODE_DW : R76_DPU_FMODE_DIRECT);
    /* Zero in every capture, which is all-int8 under the RK3588's DPU_DATA_FORMAT
     * packing — so the int8 program is byte-unchanged and the three fields are
     * placed where that packing puts them. */
    /* The middle field is the DPU's INPUT width, and the vendor leaves it at zero on
     * the float path — only the output width and the processing precision move there.
     * Ours used to carry fp16 in all three; that computes, so the field is inert at
     * these shapes, but the capture is what this emitter reproduces. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_DATA_FORMAT,
                      ((uint32_t)(dpu->out_precision  & 0x7) << 29) |
                      (is_float ? 0u : ((uint32_t)(dpu->in_precision & 0x7) << 26)) |
                       (uint32_t)(dpu->proc_precision & 0x7));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OFFSET_PEND, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_DST_BASE_ADDR, dpu->dst_base_addr);
    /* The destination surface, in output elements. On the DEPTHWISE path it is
     * ROUNDED UP TO FOUR: the rounding is invisible at every power-of-two plane, and
     * the vendor programs 272, 324 and 364 for ow*oh_full of 270, 323 and 361.
     *
     * The DIRECT path does NOT round, and that is a hardware result rather than a
     * transcription — every direct capture happens to have a plane that is already a
     * multiple of four, so the captures cannot say, but a VALID-padded oc=128 conv at
     * ow*oh_full = 105 is bit-exact with 105 here and wrong with 108. Both paths feed
     * the same value into the surface add below, so a wrong one there mis-places
     * every output channel group past the first. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_DST_SURF,
                      dw ? ((ow * oh_full + 3u) & ~3u) : (ow * oh_full));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CUBE_WIDTH, ow - 1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CUBE_HEIGHT, oh - 1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CUBE_NOTCH, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CUBE_CHANNEL, oc - 1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_WDMA_SIZE0,
                      ((oc - 1u) << 16) |
          (dw ? R76_DPU_WDMA0_DW : R76_DPU_WDMA0_DIRECT));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_WDMA_SIZE1, ((oh - 1u) << 16) | (ow - 1u));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_NOTCH_CFG,
                      is_float ? R76_DPU_NOTCH_FLOAT
                               : (dw ? R76_DPU_NOTCH_DW : R76_DPU_NOTCH_DIRECT));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_ZERO_403C, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BS_ALU_CFG, dw ? 0x0u : 0x1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BS_MIN, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BS_MAX, 0x7FFFFFFFu);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BS_CFG,
                      is_float ? R76_DPU_BS_CFG_FLOAT
                               : (dw ? r76_dw_bs_cfg(oc) : R76_DPU_BS_CFG_DIRECT));
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BN_MIN, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BN_MAX, 0x7FFFFFFFu);
    /* BN STAYS BYPASSED even with the LUT on. Every vendor activation carries 0x20
     * here — the stage active — and copying that pins the LUT at the table join for
     * every input, because BN then multiplies by an operand register no vendor program
     * writes and this register file is not cleared between jobs. The readout still
     * tracks the table, so it reads as a working LUT with no input map anywhere. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_BN_CFG, 0x903u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_MIN, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_MAX, 0x7FFFFFFFu);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_MIN2, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_MAX2, 0x7FFFFFFFu);
    /* The LUT is the EW stage: EW_LUT_BYPASS is bit 7 here — the RK3588's field layout
     * at a moved offset — and clearing it, with bit 0 (the stage's own bypass), is what
     * turns the table on. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_CFG, lut ? R76_DPU_EW_CFG_LUT : 0x010041C1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_CVT_OFFSET, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_CVT_SCALE, 0x1u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_CLAMP_MIN, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_CLAMP_MAX, 0x7FFFFFFFu);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_OP_VALUE0, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_EW_OP_VALUE1, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_ZERO_409C, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OUT_CLAMP_MIN, 0x80000000u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OUT_CLAMP_MAX, 0x7FFFFFFFu);
    /* OUT_CVT triple: offset / scale / shift in three consecutive registers, the
     * same requant the RK3588 puts at 0x4080-0x4088. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OUT_CVT_OFFSET, dpu->out_cvt_offset);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OUT_CVT_SCALE,
                      ((uint32_t)(dpu->fp32tofp16_en & 0x1) << 16) | dpu->out_cvt_scale);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_OUT_CVT_SHIFT,
                      npu_out_cvt_round_bit(dpu->out_cvt_round) | dpu->out_cvt_shift);
    /* The channel-group jump: a full destination surface PLUS the rows of it this
     * task does not write. The writer walks the task's rows and then adds this to
     * reach the same rows of the next group, so a windowed task has to be told about
     * the rows it skipped or every group past the first lands short.
     *
     * The plane term is a whole DESTINATION SURFACE — 0x401C above, which the
     * depthwise path rounds up to four and the direct path does not — taken twice on
     * the direct path and four times on the depthwise one.
     *
     * Pinned on hardware by driving an oc=64 conv (two output-channel groups, so
     * group 1 is exposed) through 32-, 16- and 8-row windows of the same 64-row
     * plane: only 2*surface - ow*oh_task is bit-exact at all three, and the whole
     * surface is wrong at any other value. [HW sweep, H96 MAX M9]
     *
     * DEPTHWISE DOUBLES THE PLANE TERM. Every one of 112 captured depthwise tasks
     * carries the 4 — channel counts 8 to 256, strides 1 and 2, kernels 1 to 7 and
     * seven window heights — and the direct form holds over the same window heights
     * at three channel counts. The kernel sweep is what separates the 4 from kh+1,
     * which the original all-k=3 captures could not.
     *
     * Read as an advance rather than a stride the pattern is one quantity: the
     * writer covers the task's own rows and then adds this, so it advances two
     * surfaces per direct pass and four per depthwise pass. At 8 bytes per unit that
     * is exactly one 16-channel output surface per direct pass and two of them — 32
     * channels — per depthwise pass, which is the width the depthwise datapath has no
     * input-channel reduction to spend. The unit is inferred; the values are
     * transcribed. */
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_SURFACE_ADD,
                      dw ? 4u * ((ow * oh_full + 3u) & ~3u) - ow * oh
                         : 2u * (ow * oh_full) - ow * oh);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_ZERO_40BC, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CONST_40C0, 0x04440100u);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_ZERO_40C8, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_ZERO_40CC, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, R76_DPU_CONST_40D0, 0x0040FFFFu);
    /* The LUT bank. Zero throughout in every convolution capture, which is the LUT
     * bypassed; a task that carries a window writes it here, and the WHOLE bank is
     * written either way so a stale value from the previous job cannot survive into
     * this one. LE_START and LO_END each occupy four consecutive lanes. */
    for (unsigned r = 0x4100; r <= 0x4120; r += 4) {
        uint32_t v = 0;
        if (lut) {
            if (r == R76_LUT_CFG)                    v = R76_LUT_CFG_USE;
            else if (r == R76_LUT_INFO)              v = ((uint32_t)lut->sel << 16) |
                                                         ((uint32_t)lut->sel << 8);
            else if (r >= R76_LUT_LE_START && r <= R76_LUT_LE_START + 0xC)
                                                     v = (uint32_t)lut->le_start;
        }
        ops[i++] = REGCMD(TARGET_DPU, r, v);
    }
    ops[i++] = REGCMD(TARGET_DPU, 0x4130, 0x0);
    for (unsigned r = 0x4140; r <= 0x4154; r += 4)
        ops[i++] = REGCMD(TARGET_DPU, r,
                          (lut && r <= R76_LUT_LO_END + 0xC) ? (uint32_t)lut->lo_end : 0u);
    ops[i++] = REGCMD(TARGET_DPU, 0x4160, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, 0x4170, 0x0);
    ops[i++] = REGCMD(TARGET_DPU, 0x4174, 0x0);
    /* The two overflow clamps, in the vendor's own packing: the value alone in the
     * high half of the first register and doubled across the second. */
    for (unsigned r = 0x4184; r <= 0x4194; r += 4) {
        uint32_t v = 0;
        if (lut) {
            uint32_t c = (uint32_t)(uint16_t)(r <= R76_LUT_UNDERFLOW + 4
                                              ? lut->clamp_lo : lut->clamp_hi);
            if (r == R76_LUT_UNDERFLOW || r == R76_LUT_OVERFLOW)     v = c << 16;
            else if (r == R76_LUT_UNDERFLOW + 4 || r == R76_LUT_OVERFLOW + 4)
                                                                     v = (c << 16) | c;
        }
        ops[i++] = REGCMD(TARGET_DPU, r, v);
    }

    /* ---- DPU_RDMA ---- */
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_CUBE_WIDTH, ow - 1u);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_CUBE_HEIGHT, oh - 1u);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_CUBE_CHANNEL, oc - 1u);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_SRC_BASE_ADDR, 0x0);
    /* The integer value on every path, deliberately — see R76_RDMA_ERDMA_FLOAT. */
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_BRDMA_CFG,
                      dw ? R76_RDMA_BRDMA_DW : R76_RDMA_BRDMA_DIRECT);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_BS_BASE_ADDR, dpu->bias_base_addr);
    /* BS_BASE_ADDR1 is a live operand base, not a spare word. The DPU reads one
     * 32-bit shift word through it per task and applies it to the accumulator:
     * bits[5:0] right-shift the non-negative results, bits[13:8] the negative ones.
     * The captures hold 0 here because it is an address the vendor runtime patches,
     * exactly like the feature/weight/output/bias bases — and 0 is a REAL buffer on
     * this stack, since the per-fd IOVA space bump-starts at 0. Leaving it at zero
     * therefore makes the DPU take two shift amounts out of whatever BO was
     * allocated first, which is normally the feature cube: its byte 0 and byte 1
     * silently attenuate the result by up to 2^-63 per sign. Point it at the zeroed
     * group past the A/B/C coefficients, which is what "no shift" means. */
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_BS_BASE_ADDR1,
                      dpu->bias_base_addr + (uint32_t)r76_shift_offset_p(oc, dw));
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_NRDMA_CFG, lut ? 0x1Au : 0x0u);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_BN_BASE_ADDR, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_ZERO_5030, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_ERDMA_CFG, is_float ? R76_RDMA_ERDMA_FLOAT : 0x41u);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_EW_BASE_ADDR, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_EW_SURF, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_FEATURE_MODE,
                      is_float ? R76_RDMA_FMODE_FLOAT
                               : (dw ? R76_RDMA_FMODE_DW : R76_RDMA_FMODE_DIRECT));
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_SRC_DMA_CFG, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_SURF_NOTCH, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_PAD_CFG, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_EW_SURF_NOTCH, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_ZERO_5078, 0x0);
    ops[i++] = REGCMD(TARGET_DPU_RDMA, R76_RDMA_ZERO_507C, 0x0);

    /* Registers the vendor stream never writes, added on request. The vendor program
     * leaves several per-stage DPU operand slots untouched (0x4040, 0x4054, 0x4064,
     * 0x4068) and this register file is not cleared between jobs, so those hold a
     * reset default or the previous job's value. ROCKET_RK3576_ADD="0x4054=0,..."
     * writes them, which is the only way to tell "the vendor relies on the reset
     * value" apart from "the vendor's own runtime wrote it earlier". The block is
     * taken from the offset — including the PC block below 0x1000, which is how the
     * cold-start wall was shown to be out of a regcmd's reach: PC_TASK_CON is the
     * cause, but the PC latches it before it starts fetching, so writing it from
     * inside the stream changes nothing — and the writes land before the trailer so
     * they take effect in the same task. */
    {
        const char *spec = getenv("ROCKET_RK3576_ADD");
        const char *p;
        for (p = spec ? spec : ""; *p && i < RK3576_CONV_TASK_OPS - 4; ) {
            char *end;
            unsigned long reg, val;
            uint16_t target;
            reg = strtoul(p, &end, 0);
            if (end == p || *end != '=') break;
            p = end + 1;
            val = strtoul(p, &end, 0);
            if (end == p) break;
            p = end;
            while (*p == ',' || *p == ' ') p++;
            switch (reg >> 12) {
            case 0x0: target = TARGET_PC;       break;
            case 0x1: target = TARGET_CNA;      break;
            case 0x3: target = TARGET_CORE;     break;
            case 0x4: target = TARGET_DPU;      break;
            case 0x5: target = TARGET_DPU_RDMA; break;
            default:  ROCKET_LOGE("rk3576 add: no block owns register 0x%04lx\n", reg);
                      continue;
            }
            ops[i++] = REGCMD(target, (uint16_t)reg, (uint32_t)val);
            ROCKET_LOGI("rk3576 add: reg 0x%04lx = 0x%08lx\n", reg, val);
        }
    }

    /* The PC trailer the vendor stream does not carry. Without it `rocket` submits a
     * fully-configured pipeline that never starts. */
    ops[i++] = REGCMD(TARGET_NONE, 0x0, 0x0);
    ops[i++] = REGCMD(TARGET_PC, REG_PC_REGISTER_AMOUNTS, 0x0);
    ops[i++] = REGCMD(TARGET_PRE_ENABLE, 0x0, 0x0);
    ops[i++] = REGCMD(TARGET_ENABLE, REG_PC_OPERATION_ENABLE, NPU_ENABLE_CONV);

#undef R76_ZERO
    return i;
}
