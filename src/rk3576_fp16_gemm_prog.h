/* RK3576 FP16 matmul-form GEMM register program and weight packing.
 * Extracted from rocket-userspace src/npu_regcmd_rk3576.c (MIT,
 * Copyright (C) 2026 The rocket-userspace authors) for the RK3576 FP16 GEMM
 * backend. The program is Rockchip's compiled FP16 matmul form: one task
 * contracts the whole K, writes row-major FP32 through the whole output stage
 * and does not trigger the wide-output hazard. */
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>

#define REGCMD(target, reg, value) \
    ((((uint64_t)(target) & 0xFFFFu) << 48) | (((uint64_t)(value) & 0xFFFFFFFFu) << 16) | ((uint64_t)(reg) & 0xFFFFu))
#define TARGET_NONE       0x0000
#define TARGET_PRE_ENABLE 0x0041
#define TARGET_ENABLE     0x0081
#define TARGET_PC         0x0101
#define TARGET_CNA        0x0201
#define TARGET_CORE       0x0801
#define TARGET_DPU        0x1001
#define REG_PC_REGISTER_AMOUNTS 0x0014
#define REG_PC_OPERATION_ENABLE 0x0008
#define RK3576_MM_FP16_OPS 122
#define ROCKET_LOGE(...) ((void)0)
/* The trailer's enable word: the blocks the program runs. NPU_ENABLE_CONV also enables the
 * DPU RDMA, which this program does not program. */
#define R76_MMF16_ENABLE 0x0Du /* CNA + CORE + DPU */

static const struct { uint16_t op, reg; uint32_t val; } r76_mmf16_tab[RK3576_MM_FP16_OPS] = {
    { TARGET_CNA, 0x1004, 0x0000000e },
    { TARGET_CORE, 0x3004, 0x0000000e },
    { TARGET_CNA, 0x1038, 0x00000007 },
    { TARGET_DPU, 0x4004, 0x0000000e },
    { TARGET_CNA, 0x100C, 0x20200120 },
    { TARGET_CNA, 0x1010, 0x00000fff },
    { TARGET_CNA, 0x1014, 0x00000009 },
    { TARGET_CNA, 0x1018, 0x40000404 },
    { TARGET_CNA, 0x101C, 0x00001000 }, /* shape */
    { TARGET_CNA, 0x1020, 0x00000080 }, /* shape */
    { TARGET_CNA, 0x1024, 0x0000001f }, /* shape */
    { TARGET_CNA, 0x1028, 0x0008003f }, /* shape */
    { TARGET_CNA, 0x102C, 0x00000003 }, /* shape */
    { TARGET_CNA, 0x1030, 0x00800000 }, /* shape */
    { TARGET_CNA, 0x1034, 0x00000003 }, /* shape */
    { TARGET_CNA, 0x1038, 0x00000007 },
    { TARGET_CNA, 0x103C, 0x00020000 }, /* shape */
    { TARGET_CNA, 0x1040, 0x10000000 },
    { TARGET_CNA, 0x1044, 0x00010002 }, /* shape */
    { TARGET_CNA, 0x1048, 0x0000000b },
    { TARGET_CNA, 0x104C, 0x00010001 },
    { TARGET_CNA, 0x1050, 0x00010001 },
    { TARGET_CNA, 0x1054, 0x00000000 },
    { TARGET_CNA, 0x1058, 0x00000000 },
    { TARGET_CNA, 0x105C, 0x00000000 },
    { TARGET_CNA, 0x1060, 0x00000000 },
    { TARGET_CNA, 0x1064, 0x00000000 },
    { TARGET_CNA, 0x1068, 0x00000000 },
    { TARGET_CNA, 0x106C, 0x00000000 },
    { TARGET_CNA, 0x1070, 0x00000000 },
    { TARGET_CNA, 0x1074, 0x00000000 },
    { TARGET_CNA, 0x1078, 0x00000003 }, /* shape */
    { TARGET_CNA, 0x107C, 0x0000003f }, /* shape */
    { TARGET_CNA, 0x1080, 0x00000000 },
    { TARGET_CNA, 0x1084, 0x00000000 },
    { TARGET_CNA, 0x1088, 0x00000000 }, /* address */
    { TARGET_CNA, 0x108C, 0x000f000f },
    { TARGET_CNA, 0x1090, 0x00000008 }, /* shape */
    { TARGET_CNA, 0x1094, 0x00000001 },
    { TARGET_CNA, 0x1098, 0x00000004 }, /* shape */
    { TARGET_CNA, 0x109C, 0x00000000 },
    { TARGET_CNA, 0x1100, 0x00000000 },
    { TARGET_CNA, 0x1104, 0x00000000 },
    { TARGET_CNA, 0x1110, 0x00000000 }, /* address */
    { TARGET_CNA, 0x1140, 0x00000000 },
    { TARGET_CNA, 0x1144, 0x00000000 },
    { TARGET_CNA, 0x118C, 0x00000000 },
    { TARGET_CORE, 0x3018, 0x10000200 },
    { TARGET_CORE, 0x301C, 0x00030000 }, /* shape */
    { TARGET_CORE, 0x3020, 0x0000001f }, /* shape */
    { TARGET_CORE, 0x3024, 0x00000000 },
    { TARGET_DPU, 0x400C, 0x40000004 },
    { TARGET_DPU, 0x4010, 0xa0000002 },
    { TARGET_DPU, 0x4014, 0x00000000 },
    { TARGET_DPU, 0x4018, 0x00000000 }, /* address */
    { TARGET_DPU, 0x401C, 0x00000001 },
    { TARGET_DPU, 0x4020, 0x00000000 },
    { TARGET_DPU, 0x4024, 0x00000003 }, /* shape */
    { TARGET_DPU, 0x4028, 0x00000007 }, /* shape */
    { TARGET_DPU, 0x402C, 0x0000001f }, /* shape */
    { TARGET_DPU, 0x4030, 0x001f0310 }, /* shape */
    { TARGET_DPU, 0x4034, 0x00030000 }, /* shape */
    { TARGET_DPU, 0x4038, 0x00000053 },
    { TARGET_DPU, 0x403C, 0x00000000 },
    { TARGET_DPU, 0x4044, 0x00000002 },
    { TARGET_DPU, 0x4048, 0x80000000 },
    { TARGET_DPU, 0x404C, 0x7fffffff },
    { TARGET_DPU, 0x4050, 0x00023333 },
    { TARGET_DPU, 0x4058, 0x80000000 },
    { TARGET_DPU, 0x405C, 0x7fffffff },
    { TARGET_DPU, 0x4060, 0x00000903 },
    { TARGET_DPU, 0x406C, 0x80000000 },
    { TARGET_DPU, 0x4070, 0x7fffffff },
    { TARGET_DPU, 0x4074, 0x80000000 },
    { TARGET_DPU, 0x4078, 0x7fffffff },
    { TARGET_DPU, 0x407C, 0x010041c1 },
    { TARGET_DPU, 0x4080, 0x00000000 },
    { TARGET_DPU, 0x4084, 0x00000001 },
    { TARGET_DPU, 0x4088, 0x80000000 },
    { TARGET_DPU, 0x408C, 0x7fffffff },
    { TARGET_DPU, 0x4090, 0x00000000 },
    { TARGET_DPU, 0x4094, 0x00000000 },
    { TARGET_DPU, 0x409C, 0x00000000 },
    { TARGET_DPU, 0x40A4, 0x80000000 },
    { TARGET_DPU, 0x40A8, 0x7fffffff },
    { TARGET_DPU, 0x40AC, 0x00000000 },
    { TARGET_DPU, 0x40B0, 0x00000001 },
    { TARGET_DPU, 0x40B4, 0x00000000 },
    { TARGET_DPU, 0x40B8, 0xffffffeb }, /* shape */
    { TARGET_DPU, 0x40BC, 0x00000000 },
    { TARGET_DPU, 0x40C0, 0x04440100 },
    { TARGET_DPU, 0x40C8, 0x00000000 },
    { TARGET_DPU, 0x40CC, 0x00000000 },
    { TARGET_DPU, 0x40D0, 0x0040ffff },
    { TARGET_DPU, 0x4100, 0x00000000 },
    { TARGET_DPU, 0x4104, 0x00000000 },
    { TARGET_DPU, 0x4108, 0x00000000 },
    { TARGET_DPU, 0x410C, 0x00000000 },
    { TARGET_DPU, 0x4110, 0x00000000 },
    { TARGET_DPU, 0x4114, 0x00000000 },
    { TARGET_DPU, 0x4118, 0x00000000 },
    { TARGET_DPU, 0x411C, 0x00000000 },
    { TARGET_DPU, 0x4120, 0x00000000 },
    { TARGET_DPU, 0x4130, 0x00000000 },
    { TARGET_DPU, 0x4140, 0x00000000 },
    { TARGET_DPU, 0x4144, 0x00000000 },
    { TARGET_DPU, 0x4148, 0x00000000 },
    { TARGET_DPU, 0x414C, 0x00000000 },
    { TARGET_DPU, 0x4150, 0x00000000 },
    { TARGET_DPU, 0x4154, 0x00000000 },
    { TARGET_DPU, 0x4160, 0x00000000 },
    { TARGET_DPU, 0x4170, 0x00000000 },
    { TARGET_DPU, 0x4174, 0x00000000 },
    { TARGET_DPU, 0x4184, 0x00000000 },
    { TARGET_DPU, 0x4188, 0x00000000 },
    { TARGET_DPU, 0x418C, 0x00000000 },
    { TARGET_DPU, 0x4190, 0x00000000 },
    { TARGET_DPU, 0x4194, 0x00000000 },
    /* The PC trailer. The compiler writes the next task's address and register amount
     * into the first two words of a chained task; the driver chains the tasks itself, so
     * every task here carries the last task's trailer. */
    { TARGET_NONE, 0x0000, 0x00000000 },
    { TARGET_PC, REG_PC_REGISTER_AMOUNTS, 0x00000000 },
    { TARGET_PRE_ENABLE, 0x0000, 0x00000000 },
    { TARGET_ENABLE, REG_PC_OPERATION_ENABLE, R76_MMF16_ENABLE },
};

/* ONE TASK'S ENVELOPE, and every bound in it was found on the part rather than read off
 * the stream: tests/rk3576_mm_fp16_envelope.c ran the program as one task past its old
 * gate at 49 shapes [HW sweep, H96 MAX M9, rocket 1.6.0, 2026-09-25].
 *
 *   - The input surface, K/32 CBUF entries a row, must fit the 4096-entry data window
 *     that 0x1040 sets: (K/32)*M <= 4096 exactly, with M not rounded. 85x1536 (4080),
 *     1365x96 (4095), 21x6144 and 512x256 are exact; 86x1536, 1366x96, 22x6144 and
 *     1024x256 come back WRONG on every row, not short by the rows past the window, and
 *     the same way twice. Nothing in the stream moves at the boundary.
 *   - K <= 6144: 6144 is exact and 6176 never reports completion, the int8 program's
 *     boundary too.
 *   - N <= 8192: 8192 is exact, and at 8960 the job wrote exactly the first 768 columns
 *     and hung, which is 8959 mod 8192 + 1 [inferred: 0x1024's kernel count is 13 bits].
 *   - Nothing else bounds it that the sweep reached: a 96 MiB weight at K 6144 N 8192,
 *     M*N to 4096*2048, exact.
 *
 * THE ENTRY'S ENVELOPE tiles M over tasks of at most the window's rows, so M is bounded
 * by what the entry's gate runs, not by the window. */
#define R76_MMF16_WINDOW 4096u
#define R76_MMF16_MAX_K  6144u
#define R76_MMF16_MIN_N  64u
#define R76_MMF16_MAX_N  8192u
#define R76_MMF16_MAX_M  2048u

unsigned rocket_rk3576_mm_fp16_task_rows(unsigned k)
{
    if (k < 32 || k % 32 || k > R76_MMF16_MAX_K) return 0;
    return R76_MMF16_WINDOW / (k / 32);
}

int rocket_rk3576_mm_fp16_task_ok(unsigned m, unsigned k, unsigned n)
{
    return m >= 1 && m <= rocket_rk3576_mm_fp16_task_rows(k) &&
           n >= R76_MMF16_MIN_N && n <= R76_MMF16_MAX_N && n % 16 == 0;
}

int rocket_rk3576_mm_fp16_shape_ok(unsigned m, unsigned k, unsigned n)
{
    return m >= 1 && m <= R76_MMF16_MAX_M && rocket_rk3576_mm_fp16_task_ok(1, k, n);
}

size_t rocket_rk3576_mm_fp16_in_bytes(unsigned m, unsigned k)
{
    return (size_t)m * k * 2 + 4096;
}

size_t rocket_rk3576_mm_fp16_weight_bytes(unsigned k, unsigned n)
{
    return (size_t)k * n * 2;
}

size_t rocket_rk3576_mm_fp16_out_bytes(unsigned m, unsigned n)
{
    return (size_t)m * n * 4 + 4096;
}

static uint32_t r76_mmf16_word(uint16_t reg, uint32_t val, unsigned m, unsigned k,
                               unsigned n, uint32_t in_iova, uint32_t w_iova,
                               uint32_t out_iova)
{
    unsigned kd = k / 32;    /* CBUF entries a row: k/8 atoms, four to an entry */
    switch (reg) {
    case 0x101C: return (uint32_t)(k * n * 2);                 /* weight bytes        */
    case 0x1020: return k * 2;                                 /* bytes per kernel    */
    case 0x1024: return n - 1;
    case 0x1028: return ((kd * m) << 16) | (k - 1);            /* input surface | k-1 */
    case 0x102C: return m - 1;                                 /* rows on the height  */
    case 0x1030: return (k * 2) << 16;
    case 0x1034: return m - 1;
    case 0x103C: return kd << 16;
    case 0x1044: return 0x10000u | kd;
    case 0x1078: return m - 1;
    case 0x107C: return k - 1;
    case 0x1088: return in_iova;
    case 0x1090: return k / 8;                                 /* the row-major line  */
    case 0x1098: return (m + 3) & ~3u;
    case 0x1110: return w_iova;
    case 0x301C: return (m - 1) << 16;
    case 0x3020: return n - 1;
    case 0x4018: return out_iova;
    case 0x4024: return m - 1;
    case 0x4028: return n / 4 - 1;
    case 0x402C: return n - 1;
    case 0x4030: return ((n - 1) << 16) | 0x310u;
    case 0x4034: return (m - 1) << 16;
    case 0x40B8: return (n / 4 + 3) - (m * n) / 4;             /* negative past m 1   */
    default:     return val;
    }
}

static int r76_mmf16_emit(uint64_t *ops, unsigned m, unsigned k, unsigned n,
                          uint32_t in_iova, uint32_t weight_iova, uint32_t out_iova)
{
    unsigned i;

    for (i = 0; i < RK3576_MM_FP16_OPS; i++) {
        uint32_t v = r76_mmf16_tab[i].val;
        /* Only the CNA, CORE and DPU words have closed forms; the trailer's registers
         * share offsets with none of them, but they are skipped by block, not by luck. */
        if (r76_mmf16_tab[i].op == TARGET_CNA || r76_mmf16_tab[i].op == TARGET_CORE ||
            r76_mmf16_tab[i].op == TARGET_DPU)
            v = r76_mmf16_word(r76_mmf16_tab[i].reg, v, m, k, n, in_iova, weight_iova,
                               out_iova);
        ops[i] = REGCMD(r76_mmf16_tab[i].op, r76_mmf16_tab[i].reg, v);
    }
    return RK3576_MM_FP16_OPS;
}

int gen_gemm_fp16_rk3576(uint64_t *ops, unsigned m, unsigned k, unsigned n,
                           uint32_t in_iova, uint32_t weight_iova, uint32_t out_iova)
{
    if (!ops) return -1;
    if (!rocket_rk3576_mm_fp16_task_ok(m, k, n)) {
        ROCKET_LOGE("rk3576 fp16 matmul: m=%u k=%u n=%u is outside one task's envelope "
                    "(k 32-%u in steps of 32, n %u-%u in steps of 16, m*(k/32) <= %u)\n",
                    m, k, n, R76_MMF16_MAX_K, R76_MMF16_MIN_N, R76_MMF16_MAX_N,
                    R76_MMF16_WINDOW);
        return -1;
    }
    return r76_mmf16_emit(ops, m, k, n, in_iova, weight_iova, out_iova);
}

int gen_gemm_fp16_rk3576_unchecked(uint64_t *ops, unsigned m, unsigned k, unsigned n,
                                     uint32_t in_iova, uint32_t weight_iova,
                                     uint32_t out_iova)
{
    if (!ops || !m || k < 32 || k % 32 || n < 16 || n % 16) return -1;
    return r76_mmf16_emit(ops, m, k, n, in_iova, weight_iova, out_iova);
}

/* [n/16][k/32][n%16][k%32]: the fp16 native B layout of Rockchip's matmul API,
 * (N/16, K/32, 16, 32), and the int8 weight tiling with two-byte elements. A row-major
 * control computes wrong on 64 of 64 outputs with this program. With k%32 and
 * n%16 there are no edge tiles, so a row of 32 is contiguous at both ends. */
int rocket_rk3576_mm_fp16_pack_weights(void *dst, size_t dst_bytes, const uint16_t *B,
                                       unsigned k, unsigned n)
{
    uint16_t *d = (uint16_t *)dst;
    unsigned nn, kk;

    if (!dst || !B || k % 32 || n % 16 || !k || !n) return -1;
    if (dst_bytes < rocket_rk3576_mm_fp16_weight_bytes(k, n)) return -1;
    for (nn = 0; nn < n; nn++)
        for (kk = 0; kk < k; kk += 32)
            memcpy(d + (size_t)(nn / 16) * 16 * k + (size_t)(kk / 32) * 32 * 16 +
                       (size_t)(nn % 16) * 32,
                   B + (size_t)nn * k + kk, 32 * sizeof(uint16_t));
    return 0;
}
