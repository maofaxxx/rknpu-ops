#include <math.h>
#include <stdint.h>
#include <string.h>
#include "drv_rknpu.h"
#include "rk_utility.h"
#include "rk_system_call.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_fp16.h"
#include "rk2118_tanh_registers.h"
#include "rk2118_full_luts.h"
#include "rk2118_decoder_conv_fixture.h"

#ifdef INTER_WIDE
enum { IC=160, OC=320, TAPS=3 };
#elif defined(INTRA_WIDE_OUTPUT)
enum { IC=32, OC=320, TAPS=1 };
#else
enum { IC=32, OC=64, TAPS=1 };
#endif
#ifdef INTRA_COMPACT
#ifdef INTRA_SHORT_TILE
#ifdef INTRA_RECURRENT80
enum { HIDDEN=80, STATE_CHANNELS=80, ROWS=8, CNA_HEIGHT=4 };
#else
enum { HIDDEN=80, STATE_CHANNELS=96, ROWS=8, CNA_HEIGHT=4 };
#endif
#else
enum { HIDDEN=80, STATE_CHANNELS=96, ROWS=16, CNA_HEIGHT=4 };
#endif
#else
enum { HIDDEN=160, STATE_CHANNELS=160, ROWS=64, CNA_HEIGHT=16 };
#endif
#ifdef INTRA_SINGLE_ROW
enum { GATE_ROWS=1 };
#else
enum { GATE_ROWS=ROWS };
#endif
#ifdef ENHANCE_TRIM_OUTPUT
enum { EDGE_OUTPUTS=160 };
#else
enum { EDGE_OUTPUTS=320 };
#endif
#ifdef ENHANCE_INTER_40
#ifdef ENHANCE_COMPACT_AFFINE
enum { INTER_ROWS=40, COMPACT_TASKS=0 };
#else
enum { INTER_ROWS=40, COMPACT_TASKS=1 };
#endif
#else
enum { INTER_ROWS=64, COMPACT_TASKS=0 };
#endif
#ifdef ENHANCE_INTER_NARROW
enum { INTER_PROJ_EXTRA=32, INTER_FC_EXTRA=8 };
#else
enum { INTER_PROJ_EXTRA=0, INTER_FC_EXTRA=0 };
#endif
#ifdef INTRA_RECURRENT80
enum { REC_TILES=1 };
#elif defined(INTRA_RECURRENT64)
enum { REC_TILES=2 };
#else
enum { REC_TILES=STATE_CHANNELS/IC };
#endif
enum { INPUT_CHANNELS=160, CHANNELS=4*HIDDEN, TILES=INPUT_CHANNELS/IC+REC_TILES,
       GROUPS=CHANNELS/OC, WORDS=69, LUT_WORDS=1028, STEPS=40,
#ifdef INTRA_SHORT_TILE
       INPUT_ROWS=16,
#else
       INPUT_ROWS=ROWS,
#endif
       BATCHES=(STEPS+INPUT_ROWS-1)/INPUT_ROWS,
#ifdef INTRA_PREPROJECT40
#ifdef INTRA_TILED_PREPROJECTION
       PRE_TASKS=9,
#elif defined(INTRA_NARROW_PREPROJECTION)
       PRE_TASKS=4,
#else
       PRE_TASKS=1,
#endif
       ENTRY_LAYOUT_TASKS=1, INTER_BRIDGE_TASKS=0, PRE_PITCH=40,
#else
       PRE_TASKS=BATCHES*GROUPS*(2*(INPUT_CHANNELS/IC)-1),
       ENTRY_LAYOUT_TASKS=BATCHES, INTER_BRIDGE_TASKS=BATCHES, PRE_PITCH=INPUT_ROWS,
#endif
#ifdef ENHANCE_SHARED_LUT
#ifdef ENHANCE_FUSE_GATE_AFFINE
       ACT_EXTRA=-2, LUT_INIT_TASKS=1,
#elif defined(ENHANCE_MERGE_GATE_LUT)
       ACT_EXTRA=-1, LUT_INIT_TASKS=1,
#else
#ifdef ENHANCE_FOLD_GATE_SCALE
       ACT_EXTRA=0, LUT_INIT_TASKS=1,
#else
       ACT_EXTRA=1, LUT_INIT_TASKS=1,
#endif
#endif
#else
       ACT_EXTRA=0, LUT_INIT_TASKS=0,
#endif
#ifdef INTRA_CHAINED
#ifdef INTRA_FOLD_GATHER
       GATHER_TASKS=0,
#else
       GATHER_TASKS=1,
#endif
#ifdef INTRA_REUSE_STATE
       INITIAL_TASKS_SAVED=3,
#else
       INITIAL_TASKS_SAVED=0,
#endif
       SEQUENCE_TASKS=PRE_TASKS
           +STEPS*(2*GROUPS*REC_TILES+9+GATHER_TASKS+ACT_EXTRA)+LUT_INIT_TASKS-INITIAL_TASKS_SAVED,
#ifdef INTRA_WITH_ENTRY
       ENTRY_TASKS=1+ENTRY_LAYOUT_TASKS,
#else
       ENTRY_TASKS=0,
#endif
#ifdef INTRA_WITH_FC
#ifdef ENHANCE_FOLD_INTRA_FC
       EXPORT_TASKS=STEPS, FC_TASKS=2,
#else
       EXPORT_TASKS=STEPS, FC_TASKS=3,
#endif
#else
       EXPORT_TASKS=0, FC_TASKS=0,
#endif
#ifdef ENHANCE_FULL
#ifdef ENHANCE_SHARED_LUT
       LUT_SLOTS=1, INTER_TASKS=16+INTER_BRIDGE_TASKS+ACT_EXTRA+COMPACT_TASKS,
#else
       LUT_SLOTS=STEPS+1, INTER_TASKS=16+INTER_BRIDGE_TASKS+COMPACT_TASKS,
#endif
#else
       LUT_SLOTS=STEPS, INTER_TASKS=0,
#endif
       MAX_TASKS=SEQUENCE_TASKS+ENTRY_TASKS+EXPORT_TASKS+FC_TASKS+INTER_TASKS+INTER_PROJ_EXTRA+INTER_FC_EXTRA,
#else
       LUT_SLOTS=1, MAX_TASKS=GROUPS*(2*TILES-1)+9,
#endif
       STAGING_BYTES=5951232, WAITING=0x4d545754, READY=0x4d545244 };
#define ALIGN __attribute__((aligned(64)))
static uint8_t staging[0x6c0000] __attribute__((section(".sbss.decoder_staging"))) ALIGN;
struct command_pool {
    uint64_t commands[MAX_TASKS][112];
    uint64_t lut[LUT_SLOTS][2][1104];
};
#ifdef ENHANCE_FULL
enum { POOLS=4 };
#else
enum { POOLS=1 };
#endif
static struct command_pool pools[POOLS] ALIGN;
static struct HAL_RKNPU_TASK descriptors[POOLS][MAX_TASKS];
static struct command_pool *pool=pools;
static struct HAL_RKNPU_TASK *tasks=descriptors[0];
#ifdef ENHANCE_PROFILE
static unsigned prefix_counts[POOLS][4];
#endif
static struct {
    uint16_t partial[INPUT_ROWS*OC], sums[2][INPUT_ROWS*OC];
    uint16_t projected[ROWS*CHANNELS], gates[ROWS*CHANNELS];
    uint16_t forget[ROWS*HIDDEN], write[ROWS*HIDDEN], c[ROWS*STATE_CHANNELS];
    uint16_t activated[ROWS*HIDDEN], h[ROWS*STATE_CHANNELS];
#ifdef INTRA_PRECOMPUTE
    uint16_t x_projected[BATCHES][INPUT_ROWS*CHANNELS], x_row[ROWS*CHANNELS];
#endif
#ifdef INTRA_CHAINED
#ifdef INTRA_REUSE_STATE
    uint16_t h_history[2][ROWS*STATE_CHANNELS], c_history[2][ROWS*STATE_CHANNELS];
#else
    uint16_t h_history[STEPS][ROWS*STATE_CHANNELS], c_history[STEPS][ROWS*STATE_CHANNELS];
#endif
#endif
#ifdef INTRA_WITH_ENTRY
    uint16_t entry_cna[64*320], entry_batches[BATCHES][INPUT_ROWS*INPUT_CHANNELS];
#endif
#ifdef INTRA_PREPROJECT40
    uint16_t entry40[40*160], projected40[40*320];
#endif
#ifdef INTRA_WITH_FC
    uint16_t sequence[64*160], fc_temp[64*160], fc_output[64*160];
#endif
#ifdef ENHANCE_FULL
    uint16_t frame_input[64*160];
#ifdef ENHANCE_INTER_40
    uint16_t inter_input[40*160];
#endif
#if defined(RK2118_FULL_STREAM) && defined(ENHANCE_FOLD_INTRA_FC) && !defined(ENHANCE_INTER_NARROW)
    /* The bias add consumes the projection before activation writes the gates. */
    union {
        uint16_t inter_projected[INTER_ROWS*640];
        uint16_t inter_gate[INTER_ROWS*640];
    };
    /* Left/right projections, biased result, and cell intermediates run in order. */
    union {
        struct {
            uint16_t inter_left[INTER_ROWS*320];
            uint16_t inter_right[INTER_ROWS*320];
        };
        uint16_t inter_shifted[INTER_ROWS*640];
        struct {
            union {
                uint16_t inter_f[INTER_ROWS*160];
                uint16_t inter_tanh[INTER_ROWS*160];
            };
            uint16_t inter_i[INTER_ROWS*160];
        };
    };
#else
    uint16_t inter_projected[64*640], inter_gate[64*640];
#ifdef ENHANCE_FOLD_INTRA_FC
    uint16_t inter_shifted[64*640];
#endif
    uint16_t inter_left[64*320], inter_right[64*320];
    uint16_t inter_f[64*160], inter_i[64*160], inter_tanh[64*160];
#endif
    uint16_t inter_h[2][64*160], inter_c[2][64*160], enhanced[64*320];
#endif
#ifdef ENHANCE_SHARED_LUT
    uint16_t half[64*480], sigmoid_tmp[64*480];
#ifdef ENHANCE_FUSE_GATE_AFFINE
    float gate_bias[480] ALIGN;
#endif
#endif
} arena ALIGN;
static unsigned count;

static uint32_t bus(const void *p)
{
    return rk_local_addr_to_pub_addr((uintptr_t)p,rk_core_id());
}

static uint32_t relative(const void *p)
{
    return bus(p)-bus(pool->commands);
}

static void append(uint64_t *command,unsigned mask,unsigned words)
{
    tasks[count++]=(struct HAL_RKNPU_TASK){
        .opIdx=mask==0x19?1:2,.enableMask=mask,.intMask=0x300,
        .intClear=0x1ffff,.regcfgAmount=words,.regcmdAddr=bus(command)
    };
}

static void binary_strided(const uint16_t *a,const uint16_t *b,uint16_t *out,
                           unsigned channels,unsigned rows,unsigned a_pitch,unsigned b_pitch,
                           unsigned out_pitch,int multiply)
{
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(out);break;
        case 0x4014: case 0x5040: r.value=rows;break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010: r.value=(rows-1)<<16;break;
        case 0x401c: r.value=((channels-1)<<16)|(channels-1);break;
#ifdef INTRA_SINGLE_ROW
        case 0x4028: r.value=out_pitch-rows;break;
        case 0x504c: r.value=a_pitch-rows;break;
        case 0x506c: r.value=b_pitch-rows;break;
#endif
        case 0x404c: r.value=multiply?0x492a:0x2481c;break;
        case 0x4108: r.value=0;break;
        case 0x5014: r.value=channels-1;break;
        case 0x5018: r.value=relative(a);break;
        case 0x5034: r.value=0x40000008;break;
        case 0x5038: r.value=relative(b);break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}

static void binary_pitched(const uint16_t *a,const uint16_t *b,uint16_t *out,
                           unsigned channels,unsigned rows,unsigned a_pitch,int multiply)
{
    unsigned pitch=rows==1?ROWS:rows;
    binary_strided(a,b,out,channels,rows,a_pitch,pitch,pitch,multiply);
}

static void binary_rows(const uint16_t *a,const uint16_t *b,uint16_t *out,
                        unsigned channels,unsigned rows,int multiply)
{
    binary_pitched(a,b,out,channels,rows,rows==1?ROWS:rows,multiply);
}

static void binary(const uint16_t *a,const uint16_t *b,uint16_t *out,
                   unsigned channels,int multiply)
{
    binary_rows(a,b,out,channels,ROWS,multiply);
}

static void gate_binary(const uint16_t *a,const uint16_t *b,uint16_t *out,
                        unsigned channels,int multiply)
{
    binary_rows(a,b,out,channels,GATE_ROWS,multiply);
}

static void load_lut(unsigned slot,unsigned tanh)
{
    uint64_t *command=pool->lut[slot][tanh];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    unsigned pos=WORDS;
    for(unsigned bank=0;bank<2;++bank) {
        command[pos++]=rk2118_cna_reg(0x1001,0x4100,(2+bank)<<16);
        for(unsigned i=0;i<513;++i) {
            unsigned index=bank*512+i;
#ifdef ENHANCE_WIDE_TANH
            uint32_t value=tanh?(uint32_t)(int32_t)enhance_tanh_lut[index]:sigmoid_table[index];
#else
            uint32_t value=tanh?(uint32_t)(int32_t)(int16_t)tanh_lut[index]:sigmoid_table[index];
#endif
            command[pos++]=rk2118_cna_reg(0x1001,0x4104,value);
        }
    }
    append(command,0x18,WORDS+LUT_WORDS);
}

static void activation_rows(const uint16_t *in,uint16_t *out,unsigned channels,unsigned rows,int tanh)
{
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_apply[i];
        if(!tanh) switch(r.reg) {
        case 0x4038: r.value=0x46912;break;
        case 0x4114: r.value=0xffffb900;break;
        case 0x4118: r.value=0xffffaedc;break;
        case 0x411c: r.value=0xffff9a93;break;
        case 0x4144: r.value=0x4700;break;
        case 0x4148: r.value=0x5124;break;
        case 0x414c: r.value=0x656d;break;
        case 0x4150: r.value=0x770943b3;break;
        case 0x4154: r.value=0x77e8;break;
        case 0x4160: case 0x4184: r.value=0x181614;break;
        case 0x4170: r.value=0x770a43b3;break;
        case 0x4174: r.value=0x77e4;break;
        case 0x4188: r.value=0x1e0000;break;
        case 0x418c: r.value=0x1000b;break;
        case 0x4190: r.value=0x7fe10000;break;
        case 0x4194: r.value=0x7ffe7ff4;break;
        }
#ifdef ENHANCE_WIDE_TANH
        if(tanh) switch(r.reg) {
        /* The low half is FP16: 0x6d4c is 5424, 0x694c is 2712. */
        case 0x4038: r.value=0x4694c;break;
        case 0x4188: r.value=0x80010000;break;
        case 0x418c: r.value=0x80018001;break;
        case 0x4190: r.value=0x7fff0000;break;
        case 0x4194: r.value=0x7fff7fff;break;
        }
#endif
        switch(r.reg) {
        case 0x4010: r.value=relative(out);break;
        case 0x4014: r.value=rows;break;
        case 0x4018: case 0x407c: case 0x500c: r.value=(rows-1)<<16;break;
        case 0x401c: r.value=((channels-1)<<16)|(channels-1);break;
        case 0x5014: r.value=channels-1;break;
        case 0x5018: r.value=relative(in);break;
#ifdef INTRA_SINGLE_ROW
        case 0x4028: case 0x504c: r.value=rows==1?ROWS-1:0;break;
#endif
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}

static void activation(const uint16_t *in,uint16_t *out,unsigned channels,int tanh)
{
    activation_rows(in,out,channels,GATE_ROWS,tanh);
}

#ifdef ENHANCE_FUSE_GATE_AFFINE
static void sigmoid_affine(const uint16_t *input,unsigned channels,unsigned rows)
{
    uint64_t *command=pool->commands[count];
    unsigned pad=rows==1?ROWS-1:0;
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(arena.sigmoid_tmp);break;
        case 0x4014: r.value=rows;break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010: r.value=(rows-1)<<16;break;
        case 0x401c: r.value=((channels-1)<<16)|(channels-1);break;
        case 0x4028: case 0x504c: r.value=pad;break;
        case 0x4030: r.value=0x92;break;
        case 0x404c: r.value=0x2489c;break;
        case 0x5014: r.value=channels-1;break;
        case 0x5018: r.value=relative(input);break;
        case 0x501c: r.value=2;break;
        case 0x5020: r.value=relative(arena.half);break;
        case 0x5034: r.value=0xe;break;
        case 0x5038: r.value=relative(arena.gate_bias);break;
        case 0x5040: r.value=channels/2;break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}
#endif

static const uint16_t *activate_gates(const uint16_t *input,uint16_t *output,unsigned hidden,
                                     unsigned rows,unsigned pitch,unsigned lut_slot)
{
#ifdef ENHANCE_MERGE_GATE_LUT
    (void)pitch;
#else
    unsigned stride=hidden*pitch;
#endif
#ifdef ENHANCE_SHARED_LUT
    (void)lut_slot;
#ifdef ENHANCE_FOLD_GATE_SCALE
#ifdef ENHANCE_MERGE_GATE_LUT
    activation_rows(input,output,4*hidden,rows,1);
#else
    activation_rows(input,output,3*hidden,rows,1);
#endif
#else
    binary_rows(input,arena.half,arena.sigmoid_tmp,3*hidden,rows,1);
    activation_rows(arena.sigmoid_tmp,output,3*hidden,rows,1);
#endif
#ifdef ENHANCE_FUSE_GATE_AFFINE
    sigmoid_affine(output,3*hidden,rows);
#else
    binary_rows(output,arena.half,arena.sigmoid_tmp,3*hidden,rows,1);
    binary_rows(arena.sigmoid_tmp,arena.half,output,3*hidden,rows,0);
#endif
#else
    load_lut(lut_slot,0);
    activation_rows(input,output,3*hidden,rows,0);
    load_lut(lut_slot,1);
#endif
#ifndef ENHANCE_MERGE_GATE_LUT
    activation_rows(input+3*stride,output+3*stride,hidden,rows,1);
#endif
#ifdef ENHANCE_FUSE_GATE_AFFINE
    return arena.sigmoid_tmp;
#else
    return output;
#endif
}

#ifdef INTRA_REC_DMA_SWEEP
static uint32_t rec_burst=0x0c000000, wide_burst=0x10000000;
#endif

#if defined(INTER_WIDE) || defined(INTRA_WITH_ENTRY)
static int project_wide_kernel(uint64_t *cmd,const uint16_t *input,const uint8_t *weights,uint16_t *out,
                               unsigned oc,unsigned rows,unsigned taps)
{
    enum { IC=160 };
    int rc=rk2118_cna_build_conv1x1(cmd,112,16,4,32,64,bus(pool->commands),
                    bus(input),bus(weights),bus(out));
    if(rc)return rc;
    for(unsigned i=0;i<RK2118_CNA_CONV1X1_REGS;++i) {
        uint64_t word=cmd[i];
        uint16_t reg=word;
        uint32_t v=word>>16;
        switch(reg) {
        case 0x1010: v=IC*oc*taps*2;break;
        case 0x1014: v=IC*taps*2;break;
        case 0x1018: v=((taps-1)<<16)|(oc-1);break;
        case 0x101c: case 0x107c: v=rows-1;break;
        case 0x1020: v=((oc-1)<<16)|(IC-1);break;
        case 0x1024: v=(IC*taps*2)<<16;break;
        case 0x1028: v=(taps==1?0x80400000:0x81400000)|(rows-1);break;
        case 0x102c: v=(IC/8)<<16;break;
#ifdef INTRA_REC_DMA_SWEEP
        case 0x1030: if(rows==40)v=wide_burst;break;
#elif defined(ENHANCE_WIDE_DDR_BURST12)
        case 0x1030: if(rows==40)v=0x0c000000;break;
#endif
        case 0x1040: v=0x10b40;break;
        case 0x104c: v=0x10000|(IC/8);break;
        case 0x1080: v=IC-1;break;
        case 0x1084: v=taps==1?0:0x10000;break;
        case 0x103c: v=0x20000000|(rows-1);break;
        case 0x108c: v=((rows/4-1)<<16)|(rows/4-1);break;
        case 0x1090: v=1;break;
        case 0x1094: case 0x4014: case 0x4028: v=rows;break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010: v=(rows-1)<<16;break;
        case 0x401c: v=((oc-1)<<16)|(oc-1);break;
        case 0x406c: case 0x4070: v=16;break;
        case 0x5014: v=oc-1;break;
        case 0x5038: v=relative(weights+IC*oc*taps*2);break;
        case 0x5040: v=oc/2;break;
        }
        cmd[i]=rk2118_cna_reg(word>>48,reg,v);
    }
    return rc;
}

static int project_wide(uint64_t *cmd,const uint16_t *input,const uint8_t *weights,uint16_t *out,
                        unsigned oc,unsigned rows)
{
    return project_wide_kernel(cmd,input,weights,out,oc,rows,3);
}

static int project_wide_linear(uint64_t *cmd,const uint16_t *input,const uint8_t *weights,uint16_t *out,
                               unsigned oc,unsigned rows)
{
#ifdef RK2118_WIDE_1X1
    return project_wide_kernel(cmd,input,weights,out,oc,rows,1);
#else
    return project_wide(cmd,input,weights,out,oc,rows);
#endif
}

#ifdef INTRA_NARROW_PREPROJECTION
static int project_input_gate(const uint16_t *input,const uint8_t *weights,uint16_t *output)
{
    enum { INPUT=160, OUTPUT=80, PITCH=40, WEIGHT_BYTES=INPUT*OUTPUT*2 };
    uint64_t *command=pool->commands[count];
    int rc=project_wide(command,input,weights,output,OUTPUT,PITCH);
    if(rc)return rc;
    for(unsigned i=0;i<RK2118_CNA_CONV1X1_REGS;++i) {
        uint64_t word=command[i];
        uint16_t reg=word;
        uint32_t value=word>>16;
        switch(reg) {
        case 0x1010: value=WEIGHT_BYTES;break;
        case 0x1014: value=INPUT*2;break;
        case 0x1018: value=OUTPUT-1;break;
        case 0x1024: value=(INPUT*2)<<16;break;
        case 0x1028: value=0x80400000|(PITCH-1);break;
        case 0x1030: value=0x0c000000;break;
        case 0x1040: value=0x0aa0;break;
        case 0x1044: value=0x02000606;break;
        case 0x1084: value=0;break;
        case 0x108c: value=0x000f000f;break;
        case 0x1090: value=PITCH;break;
        case 0x1094: value=1;break;
        case 0x5038: value=relative(weights+WEIGHT_BYTES);break;
        }
        command[i]=rk2118_cna_reg(word>>48,reg,value);
    }
    append(command,0x19,RK2118_CNA_CONV1X1_REGS);
    return 0;
}
#endif
#endif

static int project(uint64_t *cmd,const uint16_t *input,const uint8_t *weights,uint16_t *out,
                   unsigned rows,unsigned ic)
{
#ifdef INTER_WIDE
    (void)rows;
    (void)ic;
    return project_wide(cmd,input,weights,out,320,64);
#else
    const uint32_t base=bus(pool->commands);
    int rc=rk2118_cna_build_conv1x1(cmd,112,CNA_HEIGHT,4,32,64,base,bus(input),bus(weights),bus(out));
#ifdef INTRA_WIDE_OUTPUT
    if(rc)return rc;
    for(unsigned k=0;k<RK2118_CNA_CONV1X1_REGS;++k) {
        uint64_t word=cmd[k];
        uint16_t reg=word;
        uint32_t v=word>>16;
        switch(reg) {
        #ifdef INTRA_SHORT_TILE
        case 0x101c: case 0x107c: case 0x4018: case 0x407c: case 0x500c: case 0x5010:
            if(rows==ROWS)v=0x30001;break;
        case 0x1028: if(rows==ROWS)v=0x80400000|(ROWS-1);break;
        case 0x102c: if(rows==ROWS)v=(ic==80?ic/8:ROWS)<<16;break;
        case 0x103c: if(rows==ROWS)v=0x20000000|(ROWS-1);break;
        case 0x104c: if(rows==ROWS)v=(1<<16)|(ic==80?ic/8:ROWS);break;
        case 0x108c: if(rows==ROWS)v=((ROWS-1)<<16)|(ROWS-1);break;
        case 0x1090:
            if(rows==ROWS)v=ROWS;
            break;
        case 0x1094: case 0x4014: case 0x4028: case 0x406c: case 0x4070:
            if(rows==ROWS)v=ROWS;break;
        #endif
        case 0x1010: v=ic*OC*2;break;
        case 0x1014: v=ic*2;break;
        case 0x1018: case 0x5014: v=OC-1;break;
        case 0x1020: v=((OC-1)<<16)|(ic-1);break;
        case 0x1024: v=(ic*2<<16)|(CNA_HEIGHT-1);break;
#ifdef INTRA_REC_DMA_SWEEP
        case 0x1030: if(ic==80)v=rec_burst;break;
#elif defined(INTRA_REC_DDR_BURST12)
        case 0x1030: if(ic==80)v=0x0c000000;break;
#endif
        case 0x1080: v=ic-1;break;
        case 0x401c: v=((OC-1)<<16)|(OC-1);break;
        case 0x5038: v=bus(weights)+ic*OC*2-base;break;
        case 0x5040: v=OC/2;break;
        }
        cmd[k]=rk2118_cna_reg(word>>48,reg,v);
    }
#endif
    return rc;
#endif
}

#ifdef ENHANCE_COMPACT_PACKETS
static unsigned compact_packets(void)
{
    /* Inactive LUT parameters are immaterial when the LUT stage is bypassed. */
    const uint32_t base=bus(pool->commands);
    unsigned bytes=0, total_words=0;
    for(unsigned i=0;i<count;++i) {
        unsigned words=tasks[i].regcfgAmount;
        if(words==WORDS+LUT_WORDS) {
            total_words+=words;
            continue;
        }
        unsigned offset=tasks[i].regcmdAddr-base;
        uint64_t *src=(void *)((uint8_t *)pool+offset);
        uint64_t *dst=(void *)((uint8_t *)pool+bytes);
        int bypass=0;
        for(unsigned j=0;j<words;++j)
            if((uint16_t)src[j]==0x4108)
                bypass=(uint32_t)(src[j]>>16)==0;
        unsigned kept=0;
        for(unsigned j=0;j<words;++j) {
            uint64_t word=src[j];
            unsigned reg=(uint16_t)word;
            if(bypass && reg>=0x4100 && reg<0x4200 && reg!=0x4108)
                continue;
            dst[kept++]=word;
        }
        total_words+=kept;
        tasks[i].regcmdAddr=base+bytes;
        tasks[i].regcfgAmount=kept;
        bytes=(bytes+(kept+4)*sizeof(uint64_t)+63)&~63u;
    }
    return total_words;
}
#endif

static void finish_chain(void)
{
    const uint32_t base=bus(pool->commands);
#ifdef ENHANCE_COMPACT_PACKETS
    unsigned words=compact_packets();
    HAL_DBG("ENH_PACKETS tasks=%u words=%u\n",count,words);
#endif
    for(unsigned i=0;i<count;++i) {
        unsigned offset=tasks[i].regcmdAddr-base;
        uint64_t *footer=(uint64_t *)((uint8_t *)pool+offset)+tasks[i].regcfgAmount;
        uint32_t next=i+1<count?tasks[i+1].regcmdAddr-base:0;
        footer[0]=rk2118_cna_reg(0x101,0x10,next);
        footer[1]=rk2118_cna_reg(0x101,0x14,next?tasks[i+1].regcfgAmount+3:0);
        footer[2]=rk2118_cna_reg(0x41,0,0);
        footer[3]=rk2118_cna_reg(0x81,8,tasks[i].enableMask);
    }
}

#ifdef INTRA_WITH_FC
static void export_hidden(const uint16_t *source,unsigned time,unsigned reverse)
{
    uint16_t *target=arena.sequence+(reverse?HIDDEN*64:0)+time*4;
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(target);break;
        case 0x4014: r.value=64;break;
        case 0x401c: r.value=((HIDDEN-1)<<16)|(HIDDEN-1);break;
        case 0x4028: r.value=63;break;
        case 0x4108: r.value=0;break;
        case 0x5014: r.value=HIDDEN-1;break;
        case 0x5018: r.value=relative(source);break;
        case 0x504c: r.value=ROWS-1;break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}

#ifndef ENHANCE_FOLD_INTRA_FC
static const unsigned fc_offsets[][4]={
    {INTRA0_FC_WEIGHTS,INTRA0_FC_SCALE,INTRA0_FC_SHIFT,INTRA0_FC_REFERENCE},
    {INTRA2_FC_WEIGHTS,INTRA2_FC_SCALE,INTRA2_FC_SHIFT,INTRA2_FC_REFERENCE}
};

static int append_fc(const uint8_t *bundle,unsigned layer)
{
    const unsigned *p=fc_offsets[layer];
    uint64_t *command=pool->commands[count];
    if(project_wide(command,arena.sequence,bundle+p[0],arena.entry_cna,320,64))return 1;
    append(command,0x19,RK2118_CNA_CONV1X1_REGS);
    binary_rows(arena.entry_cna,(const void *)(bundle+p[1]),arena.fc_temp,160,64,1);
    binary_rows(arena.fc_temp,(const void *)(bundle+p[2]),arena.fc_output,160,64,0);
    return 0;
}

static void check_fc(const uint8_t *bundle,unsigned layer)
{
    const uint16_t *ref=(const void *)(bundle+fc_offsets[layer][3]);
    rknpu_device_invalidate_cache(arena.fc_output,sizeof(arena.fc_output));
    unsigned bad=0;
    float max=0;
    for(unsigned row=0;row<STEPS;++row)
        for(unsigned c=0;c<160;++c) {
            unsigned index=(c/4*64+row)*4+c%4;
            float e=fabsf(rk2118_half_to_float(arena.fc_output[index])-
                          rk2118_half_to_float(ref[row*160+c]));
            if(!isfinite(e))e=INFINITY;
            if(e>max)max=e;
            bad+=e>0.02f;
        }
    HAL_DBG("INTRA_FC layer=%u max=%f above_002=%u\n",layer,(double)max,bad);
}
#else
static int append_fc(const uint8_t *bundle,unsigned layer)
{
    const unsigned offsets[]={INTRA0_FC_SCALE,INTRA2_FC_SCALE};
#ifdef ENHANCE_COMPACT_AFFINE
    binary_strided(arena.sequence,(const void *)(bundle+offsets[layer]),arena.inter_input,
                   160,INTER_ROWS,64,64,INTER_ROWS,1);
#else
    binary_rows(arena.sequence,(const void *)(bundle+offsets[layer]),arena.fc_output,160,64,1);
#endif
    return 0;
}
#endif
#endif

#ifdef INTRA_WITH_ENTRY
static void append_batches(const uint16_t *source,unsigned slope,unsigned source_pitch)
{
#ifdef INTRA_PREPROJECT40
    const unsigned layout_rows=40;
#else
    const unsigned layout_rows=INPUT_ROWS;
#endif
    for(unsigned batch=0;batch<ENTRY_LAYOUT_TASKS;++batch) {
        const unsigned remaining=STEPS-batch*layout_rows;
        const unsigned rows=remaining<layout_rows?remaining:layout_rows;
        const unsigned channels=INPUT_CHANNELS;
        uint64_t *command=pool->commands[count];
        for(unsigned i=0;i<WORDS;++i) {
            struct tanh_register r=tanh_setup[i];
            switch(r.reg) {
            case 0x4010:
#ifdef INTRA_PREPROJECT40
                r.value=relative(arena.entry40);break;
#else
                r.value=relative(arena.entry_batches[batch]);break;
#endif
            case 0x4014: r.value=rows;break;
            case 0x4018: case 0x407c: case 0x500c: r.value=(rows-1)<<16;break;
            case 0x401c: r.value=((channels-1)<<16)|(channels-1);break;
            case 0x4028: r.value=layout_rows-rows;break;
            case 0x4030: r.value=slope?0x112:0x33;break;
            case 0x4038: r.value=0x40000|slope;break;
            case 0x406c: r.value=slope?16:8;break;
            case 0x4108: r.value=0;break;
            case 0x5014: r.value=channels-1;break;
            case 0x5018: r.value=relative(source+batch*layout_rows*4);break;
            case 0x504c: r.value=source_pitch-rows;break;
            }
            command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
        }
        append(command,0x18,WORDS);
    }
}

static int append_entry(const uint8_t *bundle,const uint16_t *input)
{
    uint64_t *command=pool->commands[count];
#ifdef RK2118_FULL_STREAM
    const unsigned rows=40;
#else
    const unsigned rows=64;
#endif
    if(project_wide(command,input,bundle+ENTRY_WEIGHTS,arena.entry_cna,EDGE_OUTPUTS,rows))
        return 1;
    append(command,0x19,RK2118_CNA_CONV1X1_REGS);
    append_batches(arena.entry_cna,ENTRY_SLOPE,rows);
    return 0;
}

static void check_entry(const uint8_t *bundle)
{
    const uint16_t *ref=(const void *)(bundle+ENTRY_REFERENCE);
    float max=0;
    unsigned bad=0;
    rknpu_device_invalidate_cache(arena.entry_batches,sizeof(arena.entry_batches));
    for(unsigned time=0;time<STEPS;++time) {
        const uint16_t *row=arena.entry_batches[time/INPUT_ROWS]+(time%INPUT_ROWS)*4;
        for(unsigned c=0;c<INPUT_CHANNELS;++c) {
            float e=fabsf(rk2118_half_to_float(row[c/4*INPUT_ROWS*4+c%4])-
                          rk2118_half_to_float(ref[time*INPUT_CHANNELS+c]));
            if(!isfinite(e))e=INFINITY;
            if(e>max)max=e;
            bad+=e>0.02f;
        }
    }
    HAL_DBG("ENH_ENTRY_LINK max=%f above_002=%u\n",(double)max,bad);
}
#endif

static int projections(const uint8_t *weights,const uint16_t *input,const uint16_t *h0,
                       const uint16_t *precomputed,uint16_t *destination)
{
    const unsigned input_tiles=INPUT_CHANNELS/IC;
    const unsigned begin=precomputed?input_tiles:0;
    const unsigned end=h0?TILES:input_tiles;
    const unsigned tile_bytes=(IC*TAPS*2+4)*OC;
    const unsigned group_bytes=((INPUT_CHANNELS+STATE_CHANNELS)*TAPS*2+TILES*4)*OC;
    for(unsigned group=0;group<GROUPS;++group) {
        const uint16_t *previous=precomputed?precomputed+group*OC*ROWS:NULL;
#ifdef INTRA_PREPROJECT40
        const uint8_t *filter=weights;
#else
        const uint8_t *filter=weights+group*group_bytes+begin*tile_bytes;
#endif
        for(unsigned i=begin;i<end;++i) {
            uint16_t *partial=previous?arena.partial:arena.sums[0];
            uint64_t *command=pool->commands[count];
            unsigned ic=IC;
            unsigned recurrent_offset=i<input_tiles?0:(i-input_tiles)*IC;
#ifdef INTRA_RECURRENT80
            if(i==input_tiles)ic=80;
#elif defined(INTRA_RECURRENT64)
            if(i==input_tiles)ic=64;
            if(i>input_tiles)recurrent_offset=64;
#endif
            const uint16_t *source=i<input_tiles?input+i*IC*INPUT_ROWS:h0+recurrent_offset*ROWS;
            int rc=project(command,source,filter,partial,i<input_tiles?INPUT_ROWS:ROWS,ic);
            if(rc)return rc;
            filter+=(ic*TAPS*2+4)*OC;
            append(command,0x19,RK2118_CNA_CONV1X1_REGS);
            if(previous) {
                unsigned pitch=precomputed?ROWS:INPUT_ROWS;
                uint16_t *sum=i+1==end?destination+group*OC*pitch:arena.sums[i&1];
#ifdef INTRA_FOLD_GATHER
                if(precomputed&&i==begin)
                    binary_pitched(previous,partial,sum,OC,1,PRE_PITCH,0);
                else
#endif
                    binary_rows(previous,partial,sum,OC,precomputed?GATE_ROWS:INPUT_ROWS,0);
                previous=sum;
            } else {
                previous=partial;
            }
        }
    }
    return 0;
}

#ifdef INTRA_PRECOMPUTE
static void gather_row(const uint16_t *source)
{
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(arena.x_row);break;
        case 0x4014: r.value=ROWS;break;
        case 0x401c: r.value=((CHANNELS-1)<<16)|(CHANNELS-1);break;
        case 0x4028: r.value=ROWS-1;break;
        case 0x504c: r.value=INPUT_ROWS-1;break;
        case 0x4108: r.value=0;break;
        case 0x5014: r.value=CHANNELS-1;break;
        case 0x5018: r.value=relative(source);break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}
#endif

#ifdef INTRA_REUSE_STATE
static void copy_initial_projection(const uint16_t *input)
{
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(arena.projected);break;
        case 0x4014: r.value=ROWS;break;
        case 0x401c: r.value=((CHANNELS-1)<<16)|(CHANNELS-1);break;
        case 0x4028: r.value=ROWS-1;break;
        case 0x4108: r.value=0;break;
        case 0x5014: r.value=CHANNELS-1;break;
        case 0x5018: r.value=relative(input);break;
        case 0x504c: r.value=PRE_PITCH-1;break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}
#endif

static int append_step(const uint8_t *weights,const uint16_t *input,const uint16_t *h0,
                       const uint16_t *c0,uint16_t *h,uint16_t *c,unsigned lut_slot)
{
#ifdef INTRA_PRECOMPUTE
#ifdef INTRA_FOLD_GATHER
    const uint16_t *precomputed=input;
#else
#ifdef ENHANCE_FIRST_STEP
    if(input)gather_row(input);
#else
    gather_row(input);
#endif
    const uint16_t *precomputed=arena.x_row;
#endif
#else
    const uint16_t *precomputed=NULL;
#endif
    int initial=0;
#ifdef INTRA_REUSE_STATE
    initial=lut_slot==0;
    if(initial)copy_initial_projection(precomputed);
    else
#endif
    if(projections(weights,input,h0,precomputed,arena.projected))return 1;
    const unsigned stride=HIDDEN*ROWS;
    const uint16_t *sigmoid=activate_gates(arena.projected,arena.gates,HIDDEN,GATE_ROWS,ROWS,lut_slot);
    if(initial) {
        gate_binary(sigmoid,arena.gates+3*stride,c,HIDDEN,1);
    } else {
        gate_binary(sigmoid+2*stride,c0,arena.forget,HIDDEN,1);
        gate_binary(sigmoid,arena.gates+3*stride,arena.write,HIDDEN,1);
        gate_binary(arena.forget,arena.write,c,HIDDEN,0);
    }
    activation(c,arena.activated,HIDDEN,1);
    gate_binary(sigmoid+stride,arena.activated,h,HIDDEN,1);
    return 0;
}

#ifndef INTRA_CHAINED
static int build(const uint8_t *weights,const uint16_t *input,const uint16_t *h0,const uint16_t *c0)
{
    count=0;
    int rc=append_step(weights,input,h0,c0,arena.h,arena.c,0);
    if(!rc)finish_chain();
    return rc;
}
#endif

#ifndef INTRA_SEQUENCE
static void check(const char *tag,const uint16_t *out,const uint16_t *ref,unsigned channels)
{
    float max=0, squared=0;
    unsigned large=0;
    for(unsigned i=0;i<channels*ROWS;++i) {
        if(i/4%ROWS>=INTER_VALID_ROWS)continue;
        float e=fabsf(rk2118_half_to_float(out[i])-rk2118_half_to_float(ref[i]));
        if(!isfinite(e))e=INFINITY;
        if(e>max)max=e;
        squared+=e*e;
        large+=e>0.02f;
    }
    HAL_DBG("INTER_STEP %s max=%f rmse=%f above_002=%u first=%04x expected=%04x\n",
            tag,(double)max,(double)sqrtf(squared/(channels*INTER_VALID_ROWS)),large,out[0],ref[0]);
}
#endif

#ifdef ENHANCE_FULL
#if defined(ENHANCE_INTER_NARROW) || defined(INTRA_TILED_PREPROJECTION)
static int append_inter_tile(const uint16_t *input,const uint8_t *weights,uint16_t *output,
                             unsigned oc)
{
    uint64_t *cmd=pool->commands[count];
    const uint32_t base=bus(pool->commands);
    int rc=rk2118_cna_build_conv1x1(cmd,112,16,4,32,64,base,bus(input),bus(weights),bus(output));
    if(rc)return rc;
    for(unsigned k=0;k<RK2118_CNA_CONV1X1_REGS;++k) {
        uint64_t word=cmd[k];
        uint16_t reg=word;
        uint32_t v=word>>16;
        switch(reg) {
        case 0x1010: v=32*oc*2;break;
        case 0x1018: case 0x5014: v=oc-1;break;
        case 0x101c: case 0x107c: case 0x4018: case 0x407c: case 0x500c: case 0x5010:
            v=0x90003;break;
        case 0x1020: v=((oc-1)<<16)|31;break;
        case 0x1024: v=(64<<16)|9;break;
        case 0x1028: v=0x80400027;break;
        case 0x102c: v=40<<16;break;
        case 0x103c: v=0x20000027;break;
        case 0x104c: v=(10<<16)|40;break;
        case 0x108c: v=0x270027;break;
        case 0x1090: v=10;break;
        case 0x1094: case 0x4014: case 0x4028: case 0x406c: case 0x4070: v=40;break;
        case 0x401c: v=((oc-1)<<16)|(oc-1);break;
        case 0x5038: v=relative(weights+32*oc*2);break;
        case 0x5040: v=oc/2;break;
        }
        cmd[k]=rk2118_cna_reg(word>>48,reg,v);
    }
    append(cmd,0x19,RK2118_CNA_CONV1X1_REGS);
    return 0;
}

static int append_inter_sum(const uint16_t *x,const uint16_t *h,const uint8_t *weights,
                            uint16_t *output,unsigned oc)
{
    unsigned tiles=h?10:5;
    for(unsigned i=0;i<tiles;++i) {
        const uint16_t *source=(i<5?x+i*32*INTER_ROWS:h+(i-5)*32*INTER_ROWS);
        uint16_t *partial=i?arena.inter_shifted:arena.inter_left;
        if(append_inter_tile(source,weights,partial,oc))return 1;
        weights+=(32*2+4)*oc;
        if(i) {
            const uint16_t *previous=(i&1)?arena.inter_left:arena.inter_right;
            uint16_t *sum=i+1==tiles?output:(i&1)?arena.inter_right:arena.inter_left;
            binary_rows(previous,partial,sum,oc,INTER_ROWS,0);
        }
    }
    return 0;
}
#endif

#if defined(ENHANCE_INTER_40) && !defined(ENHANCE_COMPACT_AFFINE)
static void compact_inter_input(void)
{
    uint64_t *command=pool->commands[count];
    for(unsigned i=0;i<WORDS;++i) {
        struct tanh_register r=tanh_setup[i];
        switch(r.reg) {
        case 0x4010: r.value=relative(arena.inter_input);break;
        case 0x4014: r.value=INTER_ROWS;break;
        case 0x4018: case 0x407c: case 0x500c: r.value=(INTER_ROWS-1)<<16;break;
        case 0x401c: r.value=0x9f009f;break;
        case 0x4108: r.value=0;break;
        case 0x5014: r.value=159;break;
        case 0x5018: r.value=relative(arena.fc_output);break;
        case 0x504c: r.value=64-INTER_ROWS;break;
        }
        command[i]=rk2118_cna_reg(r.tag,r.reg,r.value);
    }
    append(command,0x18,WORDS);
}
#endif

static int append_inter(const uint8_t *bundle,unsigned layer)
{
    const unsigned weight_offset[]={INTER1_WEIGHTS,INTER3_WEIGHTS};
#ifndef ENHANCE_FOLD_INTER_FC
    const unsigned fc_offset[]={INTER1_FC,INTER3_FC};
#endif
    const unsigned stride=INTER_ROWS*160;
    const unsigned tile_bytes=320*(160*3*2+4);
    const uint8_t *w=bundle+weight_offset[layer];
#ifdef ENHANCE_INTER_40
#ifndef ENHANCE_COMPACT_AFFINE
    compact_inter_input();
#endif
    const uint16_t *input=arena.inter_input;
#else
    const uint16_t *input=arena.fc_output;
#endif
    for(unsigned group=0;group<2;++group) {
#ifdef ENHANCE_INTER_NARROW
        if(append_inter_sum(input,arena.inter_h[layer],w,arena.inter_projected+group*2*stride,320))
            return 1;
        w+=10*320*(32*2+4);
#else
        if(project_wide_linear(pool->commands[count],input,w,arena.inter_left,320,INTER_ROWS))return 1;
        append(pool->commands[count],0x19,RK2118_CNA_CONV1X1_REGS);
        w+=tile_bytes;
        if(project_wide_linear(pool->commands[count],arena.inter_h[layer],w,arena.inter_right,320,INTER_ROWS))return 1;
        append(pool->commands[count],0x19,RK2118_CNA_CONV1X1_REGS);
        w+=tile_bytes;
        binary_rows(arena.inter_left,arena.inter_right,arena.inter_projected+group*2*stride,320,INTER_ROWS,0);
#endif
    }
#ifdef ENHANCE_FOLD_INTRA_FC
    const unsigned biases[]={INTER1_ROW_BIAS,INTER3_ROW_BIAS};
    binary_rows(arena.inter_projected,(const void *)(bundle+biases[layer]),arena.inter_shifted,640,INTER_ROWS,0);
    const uint16_t *preactivation=arena.inter_shifted;
#else
    const uint16_t *preactivation=arena.inter_projected;
#endif
    const uint16_t *sigmoid=activate_gates(preactivation,arena.inter_gate,160,INTER_ROWS,INTER_ROWS,STEPS);
    binary_rows(sigmoid+2*stride,arena.inter_c[layer],arena.inter_f,160,INTER_ROWS,1);
    binary_rows(sigmoid,arena.inter_gate+3*stride,arena.inter_i,160,INTER_ROWS,1);
    binary_rows(arena.inter_f,arena.inter_i,arena.inter_c[layer],160,INTER_ROWS,0);
    activation_rows(arena.inter_c[layer],arena.inter_tanh,160,INTER_ROWS,1);
    binary_rows(sigmoid+stride,arena.inter_tanh,arena.inter_h[layer],160,INTER_ROWS,1);
#ifdef ENHANCE_FOLD_INTER_FC
    if(!layer) {
#ifndef INTRA_PREPROJECT40
        append_batches(arena.inter_h[0],0,INTER_ROWS);
#endif
        return 0;
    }
    const unsigned projection_offset=INTER3_FC;
#else
    const unsigned projection_offset=fc_offset[layer];
#endif
#ifdef ENHANCE_INTER_NARROW
    if(append_inter_sum(arena.inter_h[layer],NULL,bundle+projection_offset,arena.enhanced,EDGE_OUTPUTS))
        return 1;
#else
    if(project_wide_linear(pool->commands[count],arena.inter_h[layer],bundle+projection_offset,arena.enhanced,EDGE_OUTPUTS,INTER_ROWS))
        return 1;
    append(pool->commands[count],0x19,RK2118_CNA_CONV1X1_REGS);
#endif
    if(layer==0)append_batches(arena.enhanced,0,INTER_ROWS);
    return 0;
}

#ifdef ENHANCE_INTER_DIAGNOSTICS
static uint16_t previous_cell[2][INTER_ROWS*160] ALIGN;

static void capture_previous_cells(void)
{
    for(unsigned layer=0;layer<2;++layer) {
        rknpu_device_invalidate_cache(arena.inter_c[layer],sizeof(previous_cell[layer]));
        memcpy(previous_cell[layer],arena.inter_c[layer],sizeof(previous_cell[layer]));
    }
}

static void check_inter_stages(unsigned frame,unsigned layer)
{
    enum { ELEMENTS=INTER_ROWS*160, STAGES=8 };
    float max[STAGES]={0}, sum[STAGES]={0};
    const char *names[STAGES]={"i","o","f","g","f*c","i*g","cell_add","tanh_c"};
    rknpu_device_invalidate_cache(arena.inter_shifted,4*ELEMENTS*2);
    rknpu_device_invalidate_cache(arena.inter_gate,4*ELEMENTS*2);
    rknpu_device_invalidate_cache(arena.inter_f,ELEMENTS*2);
    rknpu_device_invalidate_cache(arena.inter_i,ELEMENTS*2);
    rknpu_device_invalidate_cache(arena.inter_c[layer],ELEMENTS*2);
    rknpu_device_invalidate_cache(arena.inter_tanh,ELEMENTS*2);
    for(unsigned i=0;i<ELEMENTS;++i) {
        float errors[STAGES], gate[4];
        for(unsigned j=0;j<4;++j) {
            unsigned index=j*ELEMENTS+i;
            float x=rk2118_half_to_float(arena.inter_shifted[index]);
            float expected=tanhf(x);
            if(j<3)expected=(expected+1.0f)*0.5f;
            gate[j]=rk2118_half_to_float(arena.inter_gate[index]);
            errors[j]=gate[j]-expected;
        }
        float old_c=rk2118_half_to_float(previous_cell[layer][i]);
        float forget=rk2118_half_to_float(arena.inter_f[i]);
        float write=rk2118_half_to_float(arena.inter_i[i]);
        float cell=rk2118_half_to_float(arena.inter_c[layer][i]);
        errors[4]=forget-gate[2]*old_c;
        errors[5]=write-gate[0]*gate[3];
        errors[6]=cell-(forget+write);
        errors[7]=rk2118_half_to_float(arena.inter_tanh[i])-tanhf(cell);
        for(unsigned j=0;j<STAGES;++j) {
            float error=fabsf(errors[j]);
            if(!isfinite(error))error=INFINITY;
            if(error>max[j])max[j]=error;
            sum[j]+=error*error;
        }
    }
    for(unsigned j=0;j<STAGES;++j)
        HAL_DBG("ENH_INTER_STAGE frame=%u layer=%u stage=%s max=%f rmse=%f\n",
                frame,layer,names[j],(double)max[j],(double)sqrtf(sum[j]/ELEMENTS));
}
#endif

static void check_full(const uint8_t *bundle,unsigned frame,unsigned mode)
{
    const uint16_t *out[]={arena.enhanced,arena.inter_h[0],arena.inter_c[0],arena.inter_h[1],arena.inter_c[1]};
    const uint16_t *reference=(const void *)(bundle+ENH_REFERENCE_BASE);
    for(unsigned p=0;p<5;++p) {
        const uint16_t *ref=reference+(frame*5+p)*STEPS*160;
        rknpu_device_invalidate_cache((void *)out[p],64*160*2);
        float max=0,sum=0;
        unsigned bad=0;
        for(unsigned row=0;row<STEPS;++row)
            for(unsigned c=0;c<160;++c) {
                unsigned index=(c/4*INTER_ROWS+row)*4+c%4;
                float e=fabsf(rk2118_half_to_float(out[p][index])-rk2118_half_to_float(ref[row*160+c]));
                if(!isfinite(e))e=INFINITY;
                if(e>max)max=e;
                sum+=e*e;
                bad+=e>0.02f;
            }
        if(mode)
            HAL_DBG("ENH_STATE_PROBE mode=%u frame=%u slot=%u max=%f rmse=%f above_002=%u\n",
                    mode,frame,p,(double)max,(double)sqrtf(sum/(STEPS*160)),bad);
        else
            HAL_DBG("ENH_FULL_CHECK frame=%u slot=%u max=%f rmse=%f above_002=%u\n",
                    frame,p,(double)max,(double)sqrtf(sum/(STEPS*160)),bad);
    }
}

#ifdef ENHANCE_STATE_PROBE
static void stage_reference_state(const uint8_t *bundle,unsigned frame,unsigned mode)
{
    const uint16_t *ref=(const void *)(bundle+ENH_STATE_INPUTS);
    for(unsigned layer=0;layer<2;++layer)
        for(unsigned slot=0;slot<2;++slot) {
            if(mode==1 && !slot)continue;
            uint16_t *dst=slot?arena.inter_c[layer]:arena.inter_h[layer];
            const uint16_t *src=ref+(frame*4+2*layer+slot)*STEPS*160;
            for(unsigned row=0;row<STEPS;++row)
                for(unsigned group=0;group<40;++group)
                    memcpy(dst+(group*INTER_ROWS+row)*4,src+row*160+group*4,8);
            rknpu_device_flush_cache(dst,INTER_ROWS*160*2);
        }
}
#endif

#ifdef INTRA_DTCM_RECURRENT_WEIGHTS
enum { RECURRENT_WEIGHT_BYTES=OC*(STATE_CHANNELS*sizeof(uint16_t)+sizeof(float)) };
static uint8_t recurrent_dtcm[4][RECURRENT_WEIGHT_BYTES]
    __attribute__((section(".dram0.bss"))) ALIGN;
#endif

#ifdef RK2118_FULL_STREAM
static const uint16_t *enhance_stream_input;
#endif

static int prepare_full(const uint8_t *bundle,unsigned lengths[4],unsigned reference_projection)
{
    static const unsigned recurrent[][2]={{INTRA0_D0_WEIGHTS,INTRA0_D1_WEIGHTS},
                                         {INTRA2_D0_WEIGHTS,INTRA2_D1_WEIGHTS}};
#ifdef INTRA_PREPROJECT40
    static const unsigned input_weights[][2]={{INTRA0_D0_PRE_WEIGHTS,INTRA0_D1_PRE_WEIGHTS},
                                               {INTRA2_D0_PRE_WEIGHTS,INTRA2_D1_PRE_WEIGHTS}};
#endif
    for(unsigned layer=0;layer<2;++layer) {
            for(unsigned dir=0;dir<2;++dir) {
                unsigned id=layer*2+dir;
                pool=&pools[id];
                tasks=descriptors[id];
                const uint8_t *weights=bundle+recurrent[layer][dir];
#ifdef INTRA_DTCM_RECURRENT_WEIGHTS
                memcpy(recurrent_dtcm[id],weights,RECURRENT_WEIGHT_BYTES);
                rknpu_device_flush_cache(recurrent_dtcm[id],RECURRENT_WEIGHT_BYTES);
                weights=recurrent_dtcm[id];
#endif
                count=0;
#ifdef RK2118_FULL_STREAM
                if(!layer && !dir && append_entry(bundle,enhance_stream_input))return 4;
#else
                if(!layer && !dir && append_entry(bundle,arena.frame_input))return 4;
#endif
#ifdef ENHANCE_PROFILE
                prefix_counts[id][0]=count;
#endif
#ifdef INTRA_PREPROJECT40
                const uint16_t *in=layer?arena.inter_h[0]:arena.entry40;
#ifdef INTRA_TILED_PREPROJECTION
                if(append_inter_sum(in,NULL,bundle+input_weights[layer][dir],arena.projected40,320))
                    return 4;
#elif defined(INTRA_NARROW_PREPROJECTION)
                const uint8_t *packed=bundle+input_weights[layer][dir];
                for(unsigned gate=0;gate<4;++gate) {
                    if(project_input_gate(in,packed,arena.projected40+gate*80*PRE_PITCH))
                        return 4;
                    packed+=80*(160*sizeof(uint16_t)+sizeof(float));
                }
#else
                uint64_t *pre=pool->commands[count];
                if(project_wide_linear(pre,in,bundle+input_weights[layer][dir],arena.projected40,320,40))
                    return 4;
                append(pre,0x19,RK2118_CNA_CONV1X1_REGS);
#endif
#else
                for(unsigned batch=0;batch<BATCHES;++batch)
                    if(projections(weights,arena.entry_batches[batch],NULL,NULL,
                                   arena.x_projected[batch]))return 4;
#endif
#ifdef ENHANCE_SHARED_LUT
                load_lut(0,1);
#endif
#ifdef ENHANCE_PROFILE
                prefix_counts[id][1]=count;
#endif
#ifdef ENHANCE_FIRST_STEP
                const unsigned steps=1;
#else
                const unsigned steps=STEPS;
#endif
                for(unsigned step=0;step<steps;++step) {
                    unsigned time=dir?STEPS-1-step:step;
#ifdef INTRA_PREPROJECT40
                    const uint16_t *x=arena.projected40+time*4;
#else
                    const uint16_t *x=arena.x_projected[time/INPUT_ROWS]+(time%INPUT_ROWS)*4;
#endif
#ifdef ENHANCE_FIRST_STEP
                    if(reference_projection)x=NULL;
#else
                    (void)reference_projection;
#endif
#ifdef INTRA_REUSE_STATE
                    unsigned current=step&1, previous=current^1;
#else
                    unsigned current=step, previous=step?step-1:0;
#endif
                    const uint16_t *c0=step?arena.c_history[previous]:arena.c;
                    const uint16_t *h0=step?arena.h_history[previous]:arena.h;
                    if(append_step(weights,x,h0,c0,arena.h_history[current],arena.c_history[current],step))
                        return 4;
                    export_hidden(arena.h_history[current],time,dir);
                }
#ifdef ENHANCE_FIRST_STEP
                finish_chain();
                rknpu_device_flush_cache(pool,sizeof(*pool));
                lengths[id]=count;
                return 0;
#endif
#ifdef ENHANCE_PROFILE
                prefix_counts[id][2]=count;
#endif
                if(dir && append_fc(bundle,layer))return 4;
#ifdef ENHANCE_PROFILE
                prefix_counts[id][3]=count;
#endif
                if(dir && append_inter(bundle,layer))return 4;
                unsigned expected=SEQUENCE_TASKS+EXPORT_TASKS;
                if(dir)expected+=FC_TASKS+INTER_TASKS-(layer?INTER_BRIDGE_TASKS:0);
#ifdef ENHANCE_INTER_NARROW
                if(dir)expected+=INTER_PROJ_EXTRA+(layer?INTER_FC_EXTRA:0);
#endif
#ifdef ENHANCE_FOLD_INTER_FC
                if(dir && !layer)--expected;
#endif
                if(!dir && !layer)expected+=ENTRY_TASKS;
                if(count!=expected)return 6;
                finish_chain();
                rknpu_device_flush_cache(pool,sizeof(*pool));
                lengths[id]=count;
            }
    }
    return 0;
}

#ifdef INTRA_NARROW_PREPROJECTION_PROBE
static int probe_input_gate(const uint8_t *bundle)
{
    const uint16_t *ref=(const void *)(bundle+INTRA_NARROW_PROBE_REF);
    const uint16_t *input=(const void *)(bundle+INTRA_NARROW_PROBE_INPUT);
    const uint8_t *weights=bundle+INTRA0_D0_PRE_WEIGHTS;
    uint16_t *out=arena.inter_projected;
    static const unsigned channels_tiles[]={20,40};
    static const unsigned cbuf[]={0x108c0,0xaa0,0x10b40};
    static const unsigned shape[][2]={{10,4},{5,8},{20,2}};
    pool=&pools[0];
    tasks=descriptors[0];
    for(unsigned mode=0;mode<sizeof(shape)/sizeof(*shape);++mode)
        for(unsigned config=0;config<sizeof(cbuf)/sizeof(*cbuf);++config)
            for(unsigned tiles=0;tiles<sizeof(channels_tiles)/sizeof(*channels_tiles);++tiles) {
                const unsigned height=shape[mode][0], width=shape[mode][1];
                const unsigned tile=((height-1)<<16)|(width-1);
                memset(out,0xa5,sizeof(arena.inter_projected));
                rknpu_device_flush_cache(out,sizeof(arena.inter_projected));
                count=0;
                if(project_input_gate(input,weights,out))return 4;
                uint64_t *packet=pool->commands[0];
                for(unsigned j=0;j<RK2118_CNA_CONV1X1_REGS;++j) {
                    uint64_t word=packet[j];
                    unsigned reg=(uint16_t)word;
                    unsigned value=word>>16;
                    switch(reg) {
                    case 0x101c: case 0x107c: case 0x4018: case 0x407c:
                    case 0x500c: case 0x5010: value=tile;break;
                    case 0x1024: value=(160*2<<16)|(height-1);break;
                    case 0x102c: value=channels_tiles[tiles]<<16;break;
                    case 0x1040: value=cbuf[config];break;
                    case 0x1044: value=0x02000808;break;
                    case 0x104c: value=(height<<16)|channels_tiles[tiles];break;
                    case 0x108c: value=0x270027;break;
                    case 0x1090: value=height;break;
                    case 0x1094: case 0x4028: case 0x406c: case 0x4070: value=40;break;
                    }
                    packet[j]=rk2118_cna_reg(word>>48,reg,value);
                }
                finish_chain();
                rknpu_device_flush_cache(pool,sizeof(*pool));
                int rc=rknpu_direct_submit_task_array(tasks,count);
                rknpu_device_invalidate_cache(out,sizeof(arena.inter_projected));
                unsigned best=40*80+1, best_pitch=0;
                float best_max=INFINITY;
                for(unsigned pitch=40;pitch<=160;pitch+=4) {
                    unsigned bad=0;
                    float max=0;
                    for(unsigned row=0;row<40;++row)
                        for(unsigned c=0;c<80;++c) {
                            unsigned offset=(c/4*pitch+row)*4+c%4;
                            float e=fabsf(rk2118_half_to_float(out[offset])-
                                         rk2118_half_to_float(ref[row*80+c]));
                            if(!isfinite(e))e=INFINITY;
                            if(e>max)max=e;
                            bad+=e>0.015f;
                        }
                    if(bad<best || (bad==best && max<best_max)) {
                        best=bad;
                        best_max=max;
                        best_pitch=pitch;
                    }
                }
                HAL_DBG("NARROW_TILE h=%u w=%u cbuf=%05x tiles=%u rc=%d pitch=%u bad=%u max=%f first=%04x ref=%04x\n",
                        height,width,cbuf[config],channels_tiles[tiles],rc,best_pitch,best,(double)best_max,out[0],ref[0]);
            }
    return 0;
}
#endif

#ifdef ENHANCE_PROFILE
static int profile_full(const uint8_t *bundle,const unsigned lengths[4])
{
    memset(&arena,0,sizeof(arena));
    memcpy(arena.frame_input,bundle+ENTRY_INPUT,sizeof(arena.frame_input));
    rknpu_device_flush_cache(&arena,sizeof(arena));
    for(unsigned id=0;id<POOLS;++id) {
        unsigned previous=0;
        for(unsigned phase=0;phase<5;++phase) {
            unsigned end=phase==4?lengths[id]:prefix_counts[id][phase];
            if(end==previous)continue;
            previous=end;
            struct HAL_RKNPU_TASK *chain=descriptors[id];
            const struct HAL_RKNPU_TASK *last=&chain[end-1];
            unsigned offset=last->regcmdAddr-chain[0].regcmdAddr;
            uint64_t *footer=(uint64_t *)((uint8_t *)&pools[id]+offset)+last->regcfgAmount;
            const uint64_t address=footer[0], size=footer[1];
            footer[0]=rk2118_cna_reg(0x101,0x10,0);
            footer[1]=rk2118_cna_reg(0x101,0x14,0);
            rknpu_device_flush_cache(footer,2*sizeof(*footer));
            uint32_t a,b;
            __asm__ volatile("rsr.ccount %0" : "=a"(a) :: "memory");
            int rc=rknpu_direct_submit_task_array(chain,end);
            __asm__ volatile("rsr.ccount %0" : "=a"(b) :: "memory");
            footer[0]=address;
            footer[1]=size;
            rknpu_device_flush_cache(footer,2*sizeof(*footer));
            HAL_DBG("ENH_PREFIX chain=%u phase=%u tasks=%u rc=%d cycles=%u\n",id,phase,end,rc,b-a);
            if(rc)return rc;
        }
    }
    return 0;
}
#endif

static int run_full(const uint8_t *bundle)
{
#ifdef INTRA_NARROW_PREPROJECTION_PROBE
    return probe_input_gate(bundle);
#endif
    unsigned lengths[4], setup=HAL_GetTick();
    int rc=prepare_full(bundle,lengths,0);
    if(rc)return rc;
    memset(&arena,0,sizeof(arena));
#ifdef ENHANCE_SHARED_LUT
    for(unsigned i=0;i<sizeof(arena.half)/sizeof(arena.half[0]);++i)arena.half[i]=0x3800;
#ifdef ENHANCE_FUSE_GATE_AFFINE
    for(unsigned i=0;i<sizeof(arena.gate_bias)/sizeof(arena.gate_bias[0]);++i)arena.gate_bias[i]=0.5f;
#endif
#endif
    rknpu_device_flush_cache(&arena,sizeof(arena));
#ifdef ENHANCE_FIRST_STEP
    const struct {
        const char *name;
        uint16_t *buffer;
        unsigned row,channels,offset;
    } taps[]={
        {"xw0",arena.x_projected[0],0,320,FIRST_PROJECTED},
        {"xw1",arena.x_projected[0],1,320,FIRST_PROJECTED+640},
        {"x_row",arena.x_row,0,320,FIRST_PROJECTED},
        {"preact",arena.projected,0,320,FIRST_PROJECTED},
        {"gates",arena.gates,0,320,FIRST_GATES},
        {"h",arena.h_history[0],0,80,FIRST_H},
        {"c",arena.c_history[0],0,80,FIRST_C}
    };
    memcpy(arena.frame_input,bundle+ENTRY_INPUT,sizeof(arena.frame_input));
    rknpu_device_flush_cache(arena.frame_input,sizeof(arena.frame_input));
    for(unsigned mode=0;mode<2;++mode) {
        if(mode) {
            rc=prepare_full(bundle,lengths,1);
            if(rc)return rc;
            const uint16_t *reference=(const void *)(bundle+FIRST_PROJECTED);
            memset(arena.x_row,0,sizeof(arena.x_row));
            for(unsigned c=0;c<CHANNELS;c+=4)
                memcpy(arena.x_row+c*ROWS,reference+c,4*sizeof(uint16_t));
            rknpu_device_flush_cache(arena.x_row,sizeof(arena.x_row));
        }
        rc=rknpu_direct_submit_task_array(descriptors[0],lengths[0]);
        HAL_DBG("INTRA_FIRST mode=%u rc=%d tasks=%u\n",mode,rc,lengths[0]);
        if(rc)return rc;
        if(!mode)check_entry(bundle);
        for(unsigned id=0;id<sizeof(taps)/sizeof(taps[0]);++id) {
        const typeof(taps[0]) *tap=&taps[id];
        const uint16_t *ref=(const void *)(bundle+tap->offset);
        rknpu_device_invalidate_cache(tap->buffer,ROWS*tap->channels*2);
        float max=0;
        unsigned bad=0;
        for(unsigned c=0;c<tap->channels;++c) {
            unsigned index=(c/4*ROWS+tap->row)*4+c%4;
            float e=fabsf(rk2118_half_to_float(tap->buffer[index])-rk2118_half_to_float(ref[c]));
            if(!isfinite(e))e=INFINITY;
            if(e>max)max=e;
            bad+=e>0.02f;
        }
            HAL_DBG("INTRA_FIRST mode=%u %s max=%f bad=%u first=%04x ref=%04x\n",
                    mode,tap->name,(double)max,bad,tap->buffer[tap->row*4],ref[0]);
        }
    }
    return 0;
#endif
    HAL_DBG("ENH_FULL setup_ms=%u command_bytes=%u\n",
            HAL_GetTick()-setup,(unsigned)sizeof(pools));
#ifdef ENHANCE_STATE_PROBE
    const unsigned modes=3;
#else
    const unsigned modes=1;
#endif
    for(unsigned mode=0;mode<modes;++mode) {
#ifdef ENHANCE_STATE_PROBE
        if(mode) {
            memset(arena.inter_h,0,sizeof(arena.inter_h));
            memset(arena.inter_c,0,sizeof(arena.inter_c));
            rknpu_device_flush_cache(arena.inter_h,sizeof(arena.inter_h));
            rknpu_device_flush_cache(arena.inter_c,sizeof(arena.inter_c));
        }
#endif
    for(unsigned frame=0;frame<ENH_TEST_FRAMES;++frame) {
#ifdef ENHANCE_INTER_DIAGNOSTICS
        const int inspect=frame==0 || frame==ENH_TEST_FRAMES-1;
        if(inspect)capture_previous_cells();
#endif
#ifdef ENHANCE_STATE_PROBE
        if(mode)stage_reference_state(bundle,frame,mode);
#endif
        uint32_t cycles[4], submit_cycles=0;
        unsigned task_count=0,start_ms=HAL_GetTick();
        uint32_t frame_start, frame_end;
        __asm__ volatile("rsr.ccount %0" : "=a"(frame_start) :: "memory");
        memcpy(arena.frame_input,bundle+(frame&1?ENTRY_INPUT1:ENTRY_INPUT),sizeof(arena.frame_input));
        rknpu_device_flush_cache(arena.frame_input,sizeof(arena.frame_input));
        for(unsigned id=0;id<4;++id) {
            uint32_t a,b;
            __asm__ volatile("rsr.ccount %0" : "=a"(a) :: "memory");
            rc=rknpu_direct_submit_task_array(descriptors[id],lengths[id]);
            __asm__ volatile("rsr.ccount %0" : "=a"(b) :: "memory");
            if(rc) {
                HAL_DBG("ENH_FULL frame=%u chain=%u rc=%d\n",frame,id,rc);
                return 5;
            }
            cycles[id]=b-a;
            submit_cycles+=cycles[id];
            task_count+=lengths[id];
#ifdef ENHANCE_INTER_DIAGNOSTICS
            if(inspect && (id&1))check_inter_stages(frame,id/2);
#endif
#ifdef ENHANCE_TAPS
            if(frame==0) {
                static const unsigned offsets[][2]={
                    {INTRA0_D0_H,INTRA0_D0_C},{INTRA0_D1_H,INTRA0_D1_C},
                    {INTRA2_D0_H,INTRA2_D0_C},{INTRA2_D1_H,INTRA2_D1_C}
                };
                if(id==0)check_entry(bundle);
                for(unsigned p=0;p<2;++p) {
                    const uint16_t *ref=(const void *)(bundle+offsets[id][p]);
                    uint16_t (*out)[ROWS*STATE_CHANNELS]=p?arena.c_history:arena.h_history;
                    rknpu_device_invalidate_cache(out,sizeof(arena.h_history));
                    float first=0,max=0;
                    unsigned bad=0;
                    for(unsigned step=0;step<STEPS;++step) {
                        unsigned time=(id&1)?STEPS-1-step:step;
                        for(unsigned c=0;c<HIDDEN;++c) {
                            unsigned index=c/4*ROWS*4+c%4;
                            float e=fabsf(rk2118_half_to_float(out[step][index])-
                                         rk2118_half_to_float(ref[time*HIDDEN+c]));
                            if(!isfinite(e))e=INFINITY;
                            if(!step && e>first)first=e;
                            if(e>max)max=e;
                            bad+=e>0.02f;
                        }
                    }
                    HAL_DBG("ENH_TAP id=%u state=%u first_max=%f max=%f bad=%u\n",
                            id,p,(double)first,(double)max,bad);
                }
                if(id&1)check_fc(bundle,id/2);
            }
#endif
        }
        rknpu_device_invalidate_cache(arena.enhanced,64*160*2);
        __asm__ volatile("rsr.ccount %0" : "=a"(frame_end) :: "memory");
        if(!mode)HAL_DBG("ENH_FULL frame=%u rc=0 tasks=%u submit_cycles=%u total_ms=%u chain_cycles=%u,%u,%u,%u frame_cycles=%u\n",
                frame,task_count,submit_cycles,HAL_GetTick()-start_ms,cycles[0],cycles[1],cycles[2],cycles[3],
                (unsigned)(frame_end-frame_start));
        check_full(bundle,frame,mode);
    }
    }
#ifdef ENHANCE_PROFILE
    return profile_full(bundle,lengths);
#else
    return 0;
#endif
}
#endif

#if defined(INTRA_SEQUENCE) && !defined(ENHANCE_FULL)
static int run_sequence(const uint8_t *bundle)
{
    static const unsigned cases[][4]={
        {INTRA0_INPUT,INTRA0_D0_WEIGHTS,INTRA0_D0_H,INTRA0_D0_C},
        {INTRA0_INPUT,INTRA0_D1_WEIGHTS,INTRA0_D1_H,INTRA0_D1_C},
        {INTRA2_INPUT,INTRA2_D0_WEIGHTS,INTRA2_D0_H,INTRA2_D0_C},
        {INTRA2_INPUT,INTRA2_D1_WEIGHTS,INTRA2_D1_H,INTRA2_D1_C}
    };
    for(unsigned i=0;i<4;++i) {
        const unsigned *p=cases[i];
        const uint16_t *input=(const void *)(bundle+p[0]);
        const uint16_t *ref_h=(const void *)(bundle+p[2]);
        const uint16_t *ref_c=(const void *)(bundle+p[3]);
        memset(arena.h,0,sizeof(arena.h));
        memset(arena.c,0,sizeof(arena.c));
        rknpu_device_flush_cache(arena.h,sizeof(arena.h));
        rknpu_device_flush_cache(arena.c,sizeof(arena.c));
        uint32_t cycles=0;
#if defined(INTRA_PRECOMPUTE) && !defined(INTRA_CHAINED)
        memset(arena.x_row,0,sizeof(arena.x_row));
        rknpu_device_flush_cache(arena.x_row,sizeof(arena.x_row));
        for(unsigned batch=0;batch<3;++batch) {
            count=0;
            if(projections(bundle+p[1],input+batch*INPUT_CHANNELS*ROWS,NULL,NULL,
                           arena.x_projected[batch]))return 4;
            finish_chain();
            rknpu_device_flush_cache(pool->commands,sizeof(pool->commands));
            uint32_t a,b;
            __asm__ volatile("rsr.ccount %0" : "=a"(a) :: "memory");
            int rc=rknpu_direct_submit_task_array(tasks,count);
            __asm__ volatile("rsr.ccount %0" : "=a"(b) :: "memory");
            HAL_DBG("INTRA_INPUT case=%u batch=%u tasks=%u rc=%d cycles=%u\n",i,batch,count,rc,b-a);
            if(rc)return 5;
            cycles+=b-a;
        }
#endif
        float max_h=0,max_c=0;
        unsigned bad_h=0,bad_c=0;
#ifdef INTRA_CHAINED
        memset(arena.x_row,0,sizeof(arena.x_row));
        rknpu_device_flush_cache(arena.x_row,sizeof(arena.x_row));
        count=0;
#ifdef INTRA_WITH_ENTRY
        if(i==0 && append_entry(bundle,(const void *)(bundle+ENTRY_INPUT)))return 4;
#endif
#ifdef INTRA_WITH_FC
        if(!(i&1)) {
            memset(arena.sequence,0,sizeof(arena.sequence));
            rknpu_device_flush_cache(arena.sequence,sizeof(arena.sequence));
        }
#endif
        for(unsigned batch=0;batch<3;++batch) {
            const uint16_t *batch_input=input+batch*INPUT_CHANNELS*ROWS;
#ifdef INTRA_WITH_ENTRY
            if(i<2)batch_input=arena.entry_batches[batch];
#endif
            if(projections(bundle+p[1],batch_input,NULL,NULL,
                           arena.x_projected[batch]))return 4;
        }
        for(unsigned step=0;step<STEPS;++step) {
            unsigned time=(i&1)?STEPS-1-step:step;
            const uint16_t *x=arena.x_projected[time/ROWS]+(time%ROWS)*4;
            const uint16_t *h0=step?arena.h_history[step-1]:arena.h;
            const uint16_t *c0=step?arena.c_history[step-1]:arena.c;
            if(append_step(bundle+p[1],x,h0,c0,arena.h_history[step],arena.c_history[step],step))
                return 4;
#ifdef INTRA_WITH_FC
            export_hidden(arena.h_history[step],time,i&1);
#endif
        }
#ifdef INTRA_WITH_FC
        if((i&1) && append_fc(bundle,i/2))return 4;
#endif
        if(count!=SEQUENCE_TASKS+(i==0?ENTRY_TASKS:0)+EXPORT_TASKS+((i&1)?FC_TASKS:0))return 6;
        finish_chain();
        rknpu_device_flush_cache(pool,sizeof(*pool));
        uint32_t start,end;
        __asm__ volatile("rsr.ccount %0" : "=a"(start) :: "memory");
        int rc=rknpu_direct_submit_task_array(tasks,count);
        __asm__ volatile("rsr.ccount %0" : "=a"(end) :: "memory");
        HAL_DBG("INTRA_CHAIN case=%u tasks=%u rc=%d cycles=%u\n",i,count,rc,end-start);
        if(rc)return 5;
        cycles=end-start;
        rknpu_device_invalidate_cache(arena.h_history,sizeof(arena.h_history));
        rknpu_device_invalidate_cache(arena.c_history,sizeof(arena.c_history));
#ifdef INTRA_WITH_ENTRY
        if(i==0)check_entry(bundle);
#endif
#ifdef INTRA_WITH_FC
        if(i&1)check_fc(bundle,i/2);
#endif
#endif
        for(unsigned step=0;step<40;++step) {
            unsigned time=(i&1)?39-step:step;
#ifdef INTRA_CHAINED
            const uint16_t *out_h=arena.h_history[step], *out_c=arena.c_history[step];
#else
#ifdef INTRA_PRECOMPUTE
            const uint16_t *step_input=arena.x_projected[time/ROWS]+(time%ROWS)*4;
#else
            const uint16_t *step_input=input+time*INPUT_CHANNELS*ROWS;
#endif
            if(build(bundle+p[1],step_input,arena.h,arena.c))return 4;
            rknpu_device_flush_cache(pool,sizeof(*pool));
            uint32_t a,b;
            __asm__ volatile("rsr.ccount %0" : "=a"(a) :: "memory");
            int rc=rknpu_direct_submit_task_array(tasks,count);
            __asm__ volatile("rsr.ccount %0" : "=a"(b) :: "memory");
            if(rc) {
                HAL_DBG("INTRA_SEQUENCE case=%u step=%u rc=%d\n",i,step,rc);
                return 5;
            }
            cycles+=b-a;
            rknpu_device_invalidate_cache(arena.h,sizeof(arena.h));
            rknpu_device_invalidate_cache(arena.c,sizeof(arena.c));
            const uint16_t *out_h=arena.h, *out_c=arena.c;
#endif
            for(unsigned c=0;c<80;++c) {
                unsigned index=(c/4*ROWS)*4+c%4;
                float eh=fabsf(rk2118_half_to_float(out_h[index])-rk2118_half_to_float(ref_h[time*80+c]));
                float ec=fabsf(rk2118_half_to_float(out_c[index])-rk2118_half_to_float(ref_c[time*80+c]));
                if(!isfinite(eh))eh=INFINITY;
                if(!isfinite(ec))ec=INFINITY;
                if(eh>max_h)max_h=eh;
                if(ec>max_c)max_c=ec;
                bad_h+=eh>0.02f;
                bad_c+=ec>0.02f;
            }
        }
        HAL_DBG("INTRA_SEQUENCE case=%u steps=40 last_submit_tasks=%u submit_cycles=%u max_h=%f max_c=%f bad_h=%u bad_c=%u\n",
                i,count,cycles,(double)max_h,(double)max_c,bad_h,bad_c);
    }
    return 0;
}
#endif

#ifdef RK2118_FULL_STREAM
static unsigned enhance_stream_lengths[4];
static int enhance_stream_init(const uint8_t *weights,const uint16_t *input)
{
    enhance_stream_input=input;
    HAL_DBG("ENH_DDR workspace=%u\n",(unsigned)sizeof(arena));
    memset(&arena,0,sizeof(arena));
    for(unsigned i=0;i<sizeof(arena.half)/sizeof(*arena.half);++i)arena.half[i]=0x3800;
    for(unsigned i=0;i<sizeof(arena.gate_bias)/sizeof(*arena.gate_bias);++i)arena.gate_bias[i]=0.5f;
    rknpu_device_flush_cache(&arena,sizeof(arena));
    return prepare_full(weights,enhance_stream_lengths,0);
}

static int enhance_stream_step(void)
{
    for(unsigned chain=0;chain<4;++chain) {
        int rc=rknpu_direct_submit_task_array(descriptors[chain],enhance_stream_lengths[chain]);
        if(rc)return rc;
    }
    return 0;
}

static const uint16_t *enhance_stream_output(void)
{
    return arena.enhanced;
}
#else
int main(void)
{
    if(rk_system_call_init())return 1;
    volatile uint32_t *state=(void *)rk_pub_addr_to_local_addr(0xa1eca5c0U,rk_core_id());
    uint8_t *bundle=(void *)rk_pub_addr_to_local_addr(0xa1833ec0U,rk_core_id());
    if((uintptr_t)bundle<(uintptr_t)staging || bundle+STAGING_BYTES>staging+sizeof(staging))return 2;
    *state=WAITING;
    rknpu_device_flush_cache((void *)state,sizeof(*state));
    HAL_DBG("INTER_STEP waiting for staging\n");
    unsigned start=HAL_GetTick();
    while(HAL_GetTick()-start<300000U) {
        rk_system_call_process();
        rknpu_device_invalidate_cache((void *)state,sizeof(*state));
        if(*state==READY)break;
        HAL_DelayMs(10);
    }
    if(*state!=READY || rknpu_device_init())return 3;
    rknpu_device_invalidate_cache(bundle,INTER_BUNDLE_USED);
#if defined(ENHANCE_FULL)
#ifdef INTRA_REC_DMA_SWEEP
    static const uint32_t variants[][2]={
        {0x0c000000,0x10000000}, {0x0c000000,0x0c000000}, {0x0c000000,0x08000000},
        {0x08000000,0x08000000}, {0x08000000,0x0c000000}, {0x08000000,0x10000000},
        {0x0c000000,0x04000000}, {0x04000000,0x10000000}, {0x04000000,0x0c000000},
        {0x04000000,0x08000000}, {0x04000000,0x04000000}, {0x08000000,0x04000000},
        {0x0c000000,0x10000000}, {0x04000000,0x10000000},
    };
    for(unsigned i=0;i<sizeof(variants)/sizeof(*variants);++i) {
        rec_burst=variants[i][0];
        wide_burst=variants[i][1];
        HAL_DBG("REC_DMA_BEGIN id=%u burst=%08x wide=%08x\n",i,(unsigned)rec_burst,(unsigned)wide_burst);
        int rc=run_full(bundle);
        HAL_DBG("REC_DMA_END id=%u rc=%d\n",i,rc);
        if(rc)return rc;
    }
    return 0;
#else
    return run_full(bundle);
#endif
#elif defined(INTRA_SEQUENCE)
    return run_sequence(bundle);
#else
    static const unsigned cases[][6]={
        {INTER1_F0_WEIGHTS,INTER1_F0_INPUT,INTER1_F0_CELL,INTER1_F0_GATES,INTER1_F0_H,INTER1_F0_C},
        {INTER1_F1_WEIGHTS,INTER1_F1_INPUT,INTER1_F1_CELL,INTER1_F1_GATES,INTER1_F1_H,INTER1_F1_C},
        {INTER2_F0_WEIGHTS,INTER2_F0_INPUT,INTER2_F0_CELL,INTER2_F0_GATES,INTER2_F0_H,INTER2_F0_C},
        {INTER2_F1_WEIGHTS,INTER2_F1_INPUT,INTER2_F1_CELL,INTER2_F1_GATES,INTER2_F1_H,INTER2_F1_C}
    };
    for(unsigned i=0;i<4;++i) {
        const unsigned *p=cases[i];
        const uint16_t *input=(const void *)(bundle+p[1]);
        if(build(bundle+p[0],input,input+HIDDEN*ROWS,(const void *)(bundle+p[2])))return 4;
        rknpu_device_flush_cache(pool,sizeof(*pool));
        uint32_t a,b;
        __asm__ volatile("rsr.ccount %0" : "=a"(a) :: "memory");
        int rc=rknpu_direct_submit_task_array(tasks,count);
        __asm__ volatile("rsr.ccount %0" : "=a"(b) :: "memory");
        HAL_DBG("INTER_STEP case=%u rc=%d tasks=%u cycles=%u\n",i,rc,count,b-a);
        if(rc)return 5;
        rknpu_device_invalidate_cache(arena.gates,sizeof(arena.gates));
        rknpu_device_invalidate_cache(arena.c,sizeof(arena.c));
        rknpu_device_invalidate_cache(arena.h,sizeof(arena.h));
        check("gates",arena.gates,(const void *)(bundle+p[3]),CHANNELS);
        check("h",arena.h,(const void *)(bundle+p[4]),HIDDEN);
        check("c",arena.c,(const void *)(bundle+p[5]),HIDDEN);
    }
    return 0;
#endif
}
#endif
