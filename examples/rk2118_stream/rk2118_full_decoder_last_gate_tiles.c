#include <math.h>
#include <stdint.h>
#include <string.h>
#include "drv_rknpu.h"
#include "rk_utility.h"
#include "rk_system_call.h"
#include "rk2118_cna_conv1x1.h"
#include "rk2118_fp16.h"
#include "rk2118_decoder_conv_fixture.h"
#include "rk2118_full_luts.h"
#include "rk2118_tanh_registers.h"


enum { DPU_CONFIG_WORDS=69, LUT_WORDS=1028, LANES=4, ROWS=64,
       MAX_GATE_PLANE=448*48, MAX_PROJECTION_PLANE=448*96,
       OUTPUT_PLANE=1536*16, GATE_TILE_ROWS=228, TAIL_ROWS=772 };
#define DTCM __attribute__((section(".dram0.data"), aligned(64)))
#define ALIGNED __attribute__((aligned(64)))
enum { COPY_CHAIN=32, COPY_STRIDE=80 };
static uint64_t copy_program[COPY_CHAIN][COPY_STRIDE] DTCM;
static unsigned copy_count, copy_submits, copy_packets;
static unsigned copy_words[COPY_CHAIN], compact_packets;
static unsigned compact_mode=1;
static uint64_t scatter_template[DPU_CONFIG_WORDS] DTCM;
static uint64_t compact_template[DPU_CONFIG_WORDS] DTCM;
static unsigned compact_words, compact_from, compact_to, scatter_source_word, scatter_dest_word;
static void link(uint64_t *at, uint32_t next);
static uint64_t program[RK2118_CNA_CONV1X1_COMMAND_CAPACITY/8] DTCM;
static uint64_t upsample_commands[2][RK2118_CNA_CONV1X1_COMMAND_CAPACITY/8] DTCM;

struct workspace {
    uint16_t conv_in[ROWS*160] ALIGNED;
    uint16_t conv_out[ROWS*128] ALIGNED;
    uint16_t zero[ROWS*160] ALIGNED;
    /* The projection consumes residual before the gate writes gated. */
    union {
        uint16_t residual[MAX_GATE_PLANE];
        uint16_t gated[MAX_GATE_PLANE];
    } ALIGNED;
    /* The gate consumes projection before the upsampling branches write concat. */
    union {
        uint16_t projection[MAX_PROJECTION_PLANE];
        uint16_t concat[OUTPUT_PLANE];
    } ALIGNED;
    uint16_t skip[MAX_GATE_PLANE] ALIGNED;
    uint16_t tail[GATE_TILE_ROWS*96] ALIGNED;
    uint16_t final[OUTPUT_PLANE] ALIGNED;
    /* Branch projections are finished before the final two-tile pass. */
    union {
        uint16_t tail_tile[2][16*TAIL_ROWS];
        struct {
            uint16_t a[ROWS*160] ALIGNED;
            union {
                uint16_t activation[ROWS*128];
                uint16_t b[ROWS*160];
            } ALIGNED;
        };
    } ALIGNED;
};
static struct workspace *ws;
static const uint8_t *bundle;

static uint32_t bus(const void *p)
{
    return rk_local_addr_to_pub_addr((uintptr_t)p,rk_core_id());
}

enum { GRAPH_CHUNK=96 };
#ifdef RK2118_FULL_STREAM
/* The fixed Decoder plan uses 193 tasks and 155840 command bytes. */
enum { MAX_GRAPH_TASKS=3*GRAPH_CHUNK, COMMAND_BYTES=192*1024 };
#else
enum { MAX_GRAPH_TASKS=1536, COMMAND_BYTES=2*1024*1024 };
#endif
static struct HAL_RKNPU_TASK graph_tasks[MAX_GRAPH_TASKS];
static unsigned graph_count, graph_bytes;
static uint8_t *graph_commands;
static int record_graph;
static unsigned recorded_activation;

static int submit_tasks_from(struct HAL_RKNPU_TASK *tasks,unsigned count,uint32_t old_base)
{
    if(!record_graph) return rknpu_direct_submit_task_array(tasks,count);

    for(unsigned i=0;i<count;++i){
        unsigned n=tasks[i].regcfgAmount;
        unsigned end=(graph_bytes+(n+4)*sizeof(uint64_t)+63U)&~63U;
        if(graph_count==MAX_GRAPH_TASKS || end>COMMAND_BYTES) return -7;
        uint64_t *packet=(uint64_t *)(graph_commands+graph_bytes);
        const uint64_t *source=(const uint64_t *)rk_pub_addr_to_local_addr(tasks[i].regcmdAddr,rk_core_id());
        uint32_t here=bus(packet);
        unsigned leader=graph_count-(graph_count%GRAPH_CHUNK);
        uint32_t base=leader==graph_count ? here : graph_tasks[leader].regcmdAddr;
        for(unsigned k=0;k<n;++k){
            uint64_t w=source[k];
            uint16_t r=(uint16_t)w;
            uint32_t v=w>>16;
            switch(r){
            case 0x1034: case 0x1038: case 0x4010:
            case 0x5018: case 0x5020: case 0x5038:
                if(v) w=(w&UINT64_C(0xffff00000000ffff))|((uint64_t)(v+old_base-base)<<16);
                break;
            }
            packet[k]=w;
        }
        packet[n]=rk2118_cna_reg(0x0101,0x0010,0);
        packet[n+1]=rk2118_cna_reg(0x0101,0x0014,0);
        packet[n+2]=rk2118_cna_reg(0x0041,0,0);
        packet[n+3]=rk2118_cna_reg(0x0081,8,tasks[i].enableMask);
        if(leader!=graph_count){
            struct HAL_RKNPU_TASK *previous=&graph_tasks[graph_count-1];
            uint64_t *link=(uint64_t *)rk_pub_addr_to_local_addr(previous->regcmdAddr,rk_core_id())+previous->regcfgAmount;
            link[0]=rk2118_cna_reg(0x0101,0x0010,here-base);
            link[1]=rk2118_cna_reg(0x0101,0x0014,n+3);
        }
        graph_tasks[graph_count]=tasks[i];
        graph_tasks[graph_count++].regcmdAddr=here;
        graph_bytes=end;
    }
    return 0;
}

static int submit_tasks(struct HAL_RKNPU_TASK *tasks,unsigned count)
{
    return submit_tasks_from(tasks,count,tasks[0].regcmdAddr);
}

static int build_projection(const struct decoder_conv_plan *p,const struct decoder_conv_tile *tile,
                            uint64_t *packet, uint32_t base, const uint16_t *input)
{
    unsigned ic=p->input_channels,channels=tile->count,kernel=p->kernel;
    uint32_t weights_addr=bus(bundle+tile->weight), bias_addr=bus(bundle+tile->bias);
    uint32_t profile;
    if (kernel==3) {
        profile=ic==16 ? 0x10840 : ic==48 ? 0x10900 : ic==96 ? 0x109c0 : 0x10b40;
    } else {
        profile=ic==48 ? 0x10a20 : ic==96 ? 0x10b40 : 0x10dc0;
    }

    int rc=rk2118_cna_build_conv1x1(packet,RK2118_CNA_CONV1X1_COMMAND_CAPACITY/8,16,4,32,64,base,
                                   bus(input),weights_addr,bus(ws->conv_out));
    if (rc) return rc;
    for (unsigned k=0;k<RK2118_CNA_CONV1X1_REGS;++k) {
        uint64_t word=packet[k];
        uint32_t v=word>>16;
        switch ((uint16_t)word) {
        case 0x1010: v=ic*channels*kernel*2; break;
        case 0x1014: v=ic*kernel*2; break;
        case 0x1018: v=((kernel-1)<<16)|(channels-1); break;
        case 0x5014: v=channels-1; break;
        case 0x101c: case 0x107c: v=kernel==3 ? 0x3f : 0x3000f; break;
        case 0x1020: v=((channels-1)<<16)|(ic-1); break;
        case 0x1024: v=(ic*kernel*2<<16)|(kernel==3 ? 0 : 3);
            break;
        case 0x1028: if (kernel==3) v=0x8140003f; break;
        case 0x102c: v=(kernel==3 ? ic/8 : ic/2)<<16; break;
        case 0x1040: v=profile; break;
        case 0x104c: v=kernel==3 ? (0x10000|ic/8) : (0x40000|ic/2); break;
        case 0x1080: v=ic-1; break;
        case 0x108c: v=0xf000f; break;
        case 0x1090: v=kernel==3 ? 1 : 4; break;
        case 0x1084: if (kernel==3) v=0x10000; break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010:
            if (kernel==3) v=0x3f0000; break;
        case 0x401c: v=((channels-1)<<16)|(channels-1); break;
        case 0x406c: case 0x4070: v=16; break;
        case 0x5038: v=bias_addr-base; break;
        case 0x5040: v=channels/2; break;
        }
        packet[k]=(word&UINT64_C(0xffff00000000ffff))|((uint64_t)v<<16);
    }
    return 0;
}

static int project(const struct decoder_conv_plan *p,const struct decoder_conv_tile *tile)
{
    uint32_t base=bus(program);
    int rc=build_projection(p,tile,program,base,ws->conv_in);
    if (rc) return rc;
    rknpu_device_flush_cache(program,sizeof(program));
    struct HAL_RKNPU_TASK task={.opIdx=1,.enableMask=0x19,.intMask=0x300,.intClear=0x1ffff,
                                .regcfgAmount=RK2118_CNA_CONV1X1_REGS,.regcmdAddr=base};
    return submit_tasks(&task,1);
}

static uint64_t command(uint16_t tag, uint16_t reg, uint32_t value)
{
    return rk2118_cna_reg(tag,reg,value);
}
static void append_copy(const uint16_t *source, uint16_t *destination, unsigned rows,
                     unsigned source_pitch, unsigned channels, uint16_t slope)
{
    const uint32_t base=bus(copy_program);
    copy_words[copy_count]=DPU_CONFIG_WORDS;
    uint64_t *packet=copy_program[copy_count++];
    for (unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        struct tanh_register r=tanh_apply[i];
        switch (r.reg) {
        case 0x4004: case 0x5004: r.value=0xe; break;
        case 0x400c: r.value=0x1031; break;
        case 0x4010: r.value=bus(destination)-base; break;
        case 0x4014: r.value=rows; break;
        case 0x4018: case 0x407c: case 0x500c: r.value=(rows-1)<<16; break;
        case 0x401c: r.value=((channels-1)<<16)|(channels-1); break;
        case 0x4020: r.value=0x37000000; break;
        case 0x4030: r.value=slope ? 0x112 : 0x33; break;
        case 0x4034: case 0x4050: r.value=0; break;
        case 0x4038: r.value=0x40000|slope; break;
        case 0x404c: r.value=0x480f; break;
        case 0x406c: r.value=slope ? 16 : 8; break;
        case 0x4108: case 0x410c: case 0x4110: case 0x4114:
        case 0x4118: case 0x411c: case 0x4140: case 0x4144:
        case 0x4148: case 0x414c: case 0x4188: case 0x418c:
        case 0x4190: case 0x4194: r.value=0; break;
        case 0x5014: r.value=channels-1; break;
        case 0x504c: r.value=source_pitch-rows; break;
        case 0x5018: r.value=bus(source)-base; break;
        }
        packet[i]=command(r.tag,r.reg,r.value);
    }
}

static int submit_copies(void)
{
    if (!copy_count) return 0;
    struct HAL_RKNPU_TASK tasks[COPY_CHAIN];
    const uint32_t base=bus(copy_program);
    for (unsigned i=0;i<copy_count;++i) {
        uint32_t next=i+1<copy_count ? bus(copy_program[i+1])-base : 0;
        link(copy_program[i]+copy_words[i],next);
        if (next) copy_program[i][copy_words[i]+1]=command(0x0101,0x0014,copy_words[i+1]+3);
        tasks[i]=(struct HAL_RKNPU_TASK){
            .opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
            .regcfgAmount=copy_words[i],.regcmdAddr=bus(copy_program[i])};
    }
    rknpu_device_flush_cache(copy_program,copy_count*sizeof(copy_program[0]));
    unsigned count=copy_count;
    copy_count=0;
    ++copy_submits;
    copy_packets+=count;
    return submit_tasks(tasks,count);
}

static int copy_tile(const uint16_t *src,uint16_t *dst,unsigned rows,
                     unsigned pitch,unsigned channels,uint16_t slope)
{
    append_copy(src,dst,rows,pitch,channels,slope);
    return submit_copies();
}

static void init_scatter(void)
{
    append_copy(NULL,NULL,1,ROWS,LANES,0);
    memcpy(scatter_template,copy_program[0],sizeof(scatter_template));
    copy_count=0;
    for (unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        if ((uint16_t)scatter_template[i]==0x5018) scatter_source_word=i;
        if ((uint16_t)scatter_template[i]==0x4010) scatter_dest_word=i;
    }
}

static int queue_copy(const uint16_t *src,uint16_t *dst,unsigned rows,unsigned pitch)
{
    append_copy(src,dst,rows,pitch,LANES,0);
    return copy_count==COPY_CHAIN ? submit_copies() : 0;
}

static int scatter_copy(const uint16_t *src,uint16_t *dst)
{
    uint32_t base=bus(copy_program);
    uint64_t *packet=copy_program[copy_count];
    int trim=compact_mode && copy_count;
    unsigned words=trim ? compact_words : DPU_CONFIG_WORDS;
    memcpy(packet,trim ? compact_template : scatter_template,words*sizeof(*packet));
    packet[trim ? compact_from : scatter_source_word]=command(0x2001,0x5018,bus(src)-base);
    packet[trim ? compact_to : scatter_dest_word]=command(0x1001,0x4010,bus(dst)-base);
    copy_words[copy_count]=words;
    compact_packets+=trim;
    ++copy_count;
    return copy_count==COPY_CHAIN ? submit_copies() : 0;
}

static void prepare_compact(unsigned mode)
{
    compact_mode=mode;
    compact_words=0;
    for (unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        uint16_t reg=(uint16_t)scatter_template[i];
        if (reg>=0x4100 && reg<0x5000 && reg!=0x4108) continue;
        if (mode==2 && ((reg>=0x403c && reg<=0x4048) ||
                       (reg>=0x405c && reg<=0x4068))) continue;
        if (reg==0x5018) compact_from=compact_words;
        if (reg==0x4010) compact_to=compact_words;
        compact_template[compact_words++]=scatter_template[i];
    }
}

static void verify_scatter(void)
{
    for (unsigned i=0;i<4*COPY_CHAIN;++i) ws->a[i]=(uint16_t)(0x3400+i);
    memset(ws->b,0xa5,4*COPY_CHAIN*sizeof(uint16_t));
    rknpu_device_flush_cache(ws->a,4*COPY_CHAIN*sizeof(uint16_t));
    rknpu_device_flush_cache(ws->b,4*COPY_CHAIN*sizeof(uint16_t));
    int rc=0;
    for (unsigned i=0;!rc && i<COPY_CHAIN;++i)
        rc=scatter_copy(ws->a+i*4,ws->b+(COPY_CHAIN-i-1)*4);
    rknpu_device_invalidate_cache(ws->b,4*COPY_CHAIN*sizeof(uint16_t));
    unsigned bad=0;
    for (unsigned i=0;i<COPY_CHAIN;++i)
        bad+=memcmp(ws->a+i*4,ws->b+(COPY_CHAIN-i-1)*4,4*sizeof(uint16_t))!=0;
    unsigned tested=compact_mode;
    if (rc || bad) compact_mode=0;
    HAL_DBG("DEC_SHORT_PROBE mode=%u rc=%d bad=%u enabled=%u\n",tested,rc,bad,compact_mode!=0);
}

static struct {
    uint64_t setup[DPU_CONFIG_WORDS+LUT_WORDS+4] __attribute__((aligned(64)));
    uint64_t sigmoid[DPU_CONFIG_WORDS+4] __attribute__((aligned(64)));
    uint64_t binary[DPU_CONFIG_WORDS+4] __attribute__((aligned(64)));
} gate_dma DTCM;
static void link(uint64_t *at, uint32_t next)
{
    at[0]=command(0x0101,0x0010,next);
    at[1]=command(0x0101,0x0014,next ? DPU_CONFIG_WORDS+3 : 0);
    at[2]=command(0x0041,0,0);
    at[3]=command(0x0081,8,0x18);
}

static void build_sigmoid(uint32_t base,const uint16_t *in,unsigned channels,int tanh,unsigned rows,uint16_t *out)
{
    for (unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        struct tanh_register reg=tanh_setup[i];
        gate_dma.setup[i]=command(reg.tag,reg.reg,reg.value);
        reg=tanh_apply[i];
        if (!tanh) switch (reg.reg) {
        case 0x401c: reg.value=((channels-1)<<16)|(channels-1); break;
        case 0x5014: reg.value=channels-1; break;
        case 0x4038: reg.value=0x46912; break;
        case 0x4114: reg.value=0xffffb900; break;
        case 0x4118: reg.value=0xffffaedc; break;
        case 0x411c: reg.value=0xffff9a93; break;
        case 0x4144: reg.value=0x4700; break;
        case 0x4148: reg.value=0x5124; break;
        case 0x414c: reg.value=0x656d; break;
        case 0x4150: reg.value=0x770943b3; break;
        case 0x4154: reg.value=0x77e8; break;
        case 0x4160: case 0x4184: reg.value=0x181614; break;
        case 0x4170: reg.value=0x770a43b3; break;
        case 0x4174: reg.value=0x77e4; break;
        case 0x4188: reg.value=0x1e0000; break;
        case 0x418c: reg.value=0x1000b; break;
        case 0x4190: reg.value=0x7fe10000; break;
        case 0x4194: reg.value=0x7ffe7ff4; break;
        case 0x5018: reg.value=bus(in)-base; break;
        }
        if (reg.reg==0x4010) reg.value=bus(out)-base;
        if (reg.reg==0x4014) reg.value=rows;
        if (reg.reg==0x4018 || reg.reg==0x407c || reg.reg==0x500c) reg.value=(rows-1)<<16;
        if (reg.reg==0x5018) reg.value=bus(in)-base;
        if (reg.reg==0x401c) reg.value=((channels-1)<<16)|(channels-1);
        if (reg.reg==0x5014) reg.value=channels-1;
        gate_dma.sigmoid[i]=command(reg.tag,reg.reg,reg.value);
    }
    unsigned pos=DPU_CONFIG_WORDS;
    for (unsigned bank=0;bank<2;++bank) {
        gate_dma.setup[pos++]=command(0x1001,0x4100,(2+bank)<<16);
        for (unsigned i=0;i<513;++i)
            gate_dma.setup[pos++]=command(0x1001,0x4104,tanh ? (uint32_t)(int32_t)(int16_t)tanh_lut[bank*512+i] : sigmoid_table[bank*512+i]);
    }
    link(gate_dma.setup+pos,bus(gate_dma.sigmoid)-base);
    link(gate_dma.sigmoid+DPU_CONFIG_WORDS,tanh ? 0 : bus(gate_dma.binary)-base);
}

static void build_binary(uint32_t base, int multiply,const uint16_t *a,const uint16_t *b,unsigned channels,unsigned rows,uint16_t *dest)
{
    for (unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        struct tanh_register reg=tanh_setup[i];
        switch (reg.reg) {
        case 0x4010: reg.value=bus(dest)-base; break;
        case 0x4014: case 0x5040: reg.value=rows; break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010: reg.value=(rows-1)<<16; break;
        case 0x401c: reg.value=((channels-1)<<16)|(channels-1); break;
        case 0x404c: reg.value=multiply ? 0x492a : 0x2481c; break;
        case 0x4108: reg.value=0; break;
        case 0x5014: reg.value=channels-1; break;
        case 0x5018: reg.value=bus(a)-base; break;
        case 0x5034: reg.value=0x40000008; break;
        case 0x5038: reg.value=bus(multiply ? ws->tail : b)-base; break;
        }
        gate_dma.binary[i]=command(reg.tag,reg.reg,reg.value);
    }
    link(gate_dma.binary+DPU_CONFIG_WORDS,0);
}


static int gate_op(int multiply,const uint16_t *a,const uint16_t *b,unsigned channels,unsigned rows,uint16_t *dest)
{
    uint32_t base=bus(multiply ? gate_dma.setup : gate_dma.binary);
    build_binary(base,multiply,a,b,channels,rows,dest);
    if (multiply) build_sigmoid(base,b,channels,0,rows,ws->tail);
    struct HAL_RKNPU_TASK tasks[]={
        {.opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=DPU_CONFIG_WORDS+LUT_WORDS,.regcmdAddr=bus(gate_dma.setup)},
        {.opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=DPU_CONFIG_WORDS,.regcmdAddr=bus(gate_dma.sigmoid)},
        {.opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=DPU_CONFIG_WORDS,.regcmdAddr=bus(gate_dma.binary)}
    };
    rknpu_device_flush_cache(&gate_dma,sizeof(gate_dma));
    if (record_graph && multiply) {
        unsigned first=recorded_activation==1;
        recorded_activation=1;
        return submit_tasks_from(tasks+first,3-first,base);
    }
    return submit_tasks(tasks+(multiply ? 0 : 2),multiply ? 3 : 1);
}


static int tanh_op(const uint16_t *input,uint16_t *out,unsigned rows)
{
    uint32_t base=bus(gate_dma.setup);
    build_sigmoid(base,input,16,1,rows,out);
    struct HAL_RKNPU_TASK tasks[]={
        {.opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=DPU_CONFIG_WORDS+LUT_WORDS,.regcmdAddr=base},
        {.opIdx=2,.enableMask=0x18,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=DPU_CONFIG_WORDS,.regcmdAddr=bus(gate_dma.sigmoid)}
    };
    rknpu_device_flush_cache(&gate_dma,sizeof(gate_dma));
    if(record_graph) {
        unsigned skip=recorded_activation==2;
        recorded_activation=2;
        return submit_tasks_from(tasks+skip,2-skip,base);
    }
    return submit_tasks(tasks,2);
}

static int tiled_write_enabled;
static int copy_write(const uint16_t *,uint16_t *,unsigned,unsigned,unsigned,unsigned,uint16_t);
static int gather(const uint16_t *src,unsigned pitch,unsigned rows,
                  unsigned channels,uint16_t *dest)
{
    if (rows==ROWS)
        return copy_tile(src,dest,ROWS,pitch,channels,0);
    int rc=copy_tile(ws->zero,dest,ROWS,ROWS,channels,0);
    if(!rc && tiled_write_enabled) return copy_write(src,dest,rows,pitch,ROWS,channels,0);
    for (unsigned c=0;!rc && c<channels/LANES;++c)
        rc=queue_copy(src+c*pitch*LANES,dest+c*ROWS*LANES,rows,pitch);
    return rc ? rc : submit_copies();
}

static int copy_write(const uint16_t *from,uint16_t *to,unsigned rows,unsigned source_pitch,unsigned pitch,unsigned channels,uint16_t slope)
{
    append_copy(from,to,rows,source_pitch,channels,slope);
    uint64_t *packet=copy_program[copy_count-1];
    for(unsigned i=0;i<DPU_CONFIG_WORDS;++i) {
        uint16_t reg=(uint16_t)packet[i];
        if(reg==0x4014) packet[i]=command(0x1001,reg,pitch);
        if(reg==0x4028) packet[i]=command(0x1001,reg,pitch-rows);
    }
    return submit_copies();
}

static void probe_tiled_write(void)
{
    const unsigned channels=16,pitch=128,offset=24,rows=57;
    for(unsigned i=0;i<64*channels;++i) ws->a[i]=(uint16_t)(0x3000+i);
    memset(ws->b,0xa5,pitch*channels*sizeof(uint16_t));
    rknpu_device_flush_cache(ws->a,64*channels*sizeof(uint16_t));
    rknpu_device_flush_cache(ws->b,pitch*channels*sizeof(uint16_t));
    int rc=copy_write(ws->a,ws->b+offset*LANES,rows,ROWS,pitch,channels,0);
    rknpu_device_invalidate_cache(ws->b,pitch*channels*sizeof(uint16_t));
    unsigned bad=0;
    for(unsigned g=0;g<channels/LANES;++g)
        for(unsigned x=0;x<pitch;++x)
            for(unsigned l=0;l<LANES;++l) {
                uint16_t want=x>=offset && x<offset+rows ?
                    ws->a[(g*ROWS+x-offset)*LANES+l] : 0xa5a5;
                bad+=(ws->b[(g*pitch+x)*LANES+l]!=want);
            }
    tiled_write_enabled=!rc && !bad;
    HAL_DBG("DEC_WRITE_PROBE rc=%d bad=%u enabled=%d\n",rc,bad,tiled_write_enabled);
}

static int write_rows(const uint16_t *src,uint16_t *dst,unsigned pitch,
                      unsigned rows,unsigned channels)
{
    if(tiled_write_enabled) return copy_write(src,dst,rows,ROWS,pitch,channels,0);
    for (unsigned g=0;g<channels/LANES;++g) {
        int rc=queue_copy(src+g*ROWS*LANES,dst+g*pitch*LANES,rows,ROWS);
        if (rc) return rc;
    }
    return submit_copies();
}

static int run_conv(unsigned index,const uint16_t *input,unsigned input_pitch,
                    uint16_t *dest,unsigned output_pitch)
{
    const struct decoder_conv_plan *p=&decoder_convs[index];
    for (unsigned begin=0;begin<p->input_rows;) {
        unsigned lo=begin;
        if (p->kernel==3 && lo) --lo;
        if (p->kernel==3 && p->input_rows>=ROWS && lo+ROWS>p->input_rows)
            lo=p->input_rows-ROWS;
        unsigned count=p->input_rows-lo;
        if (count>ROWS) count=ROWS;
        unsigned end=lo+count;
        if (p->kernel==3 && end<p->input_rows) --end;
        if (end<=begin || !count) return -1;
        int rc=gather(input+lo*LANES,input_pitch,count,p->input_channels,ws->conv_in);
        for (unsigned j=0;!rc && j<p->tile_count;++j) {
            const struct decoder_conv_tile *tile=&decoder_tiles[p->first_tile+j];
            rc=project(p,tile);
            const uint16_t *out=ws->conv_out;
            if (!rc && p->slope) {
                rc=copy_tile(out,ws->activation,ROWS,ROWS,tile->count,p->slope);
                out=ws->activation;
            }
            if (rc) break;
            if (p->phases==1) {
                unsigned dst=(tile->first/LANES)*output_pitch+begin;
                rc=write_rows(out+(begin-lo)*LANES,dest+dst*LANES,output_pitch,
                              end-begin,tile->count);
            } else {
                for (unsigned row=0;!rc && row<p->output_rows;++row) {
                    unsigned input_row=(row+p->crop)/p->phases;
                    if (input_row<begin || input_row>=end) continue;
                    unsigned phase=(row+p->crop)%p->phases;
                    unsigned unit=LANES*p->phases;
                    for (unsigned g=0;!rc && g<tile->count/unit;++g) {
                        unsigned from=(g*p->phases+phase)*ROWS+input_row-lo;
                        unsigned to=(tile->first/unit+g)*output_pitch+row;
                        rc=scatter_copy(out+from*LANES,dest+to*LANES);
                    }
                }
                if (!rc) rc=submit_copies();
            }
        }
        if (rc) {
            HAL_DBG("DEC_CONV_ERR layer=%u row=%u rc=%d\n",index,begin,rc);
            return rc;
        }
        begin=end;
    }
    return 0;
}

static int binary_tensor(const uint16_t *a,const uint16_t *b,uint16_t *dest,
                         unsigned channels,unsigned rows,int multiply)
{
    return gate_op(multiply,a,b,channels,rows,dest);
}

static int deconv_and_project(unsigned which)
{
    enum { WORDS=99 };
    const struct deconv_plan *p=&deconvs[which];
    uint64_t *deconv=upsample_commands[0],*point=upsample_commands[1];
    uint32_t base=bus(deconv);
    const struct decoder_conv_plan *projection=&decoder_convs[p->projection];
    int rc=build_projection(projection,&decoder_tiles[projection->first_tile],point,base,ws->a);
    if (rc) return rc;
    for(unsigned i=0;i<WORDS;++i){
        const struct deconv_reg *r=&profiles[which][i];
        unsigned v=r->value;
        switch(r->reg){
        case 0x1034:v=bus(ws->conv_in)-base;break;
        case 0x1038:v=bus(bundle+p->weight)-base;break;
        case 0x4010:v=bus(ws->a)-base;break;
        case 0x5020:v=bus(bundle+p->bias)-base;break;
        }
        deconv[i]=command(r->tag,r->reg,v);
    }
    deconv[WORDS]=command(0x0101,0x0010,bus(point)-base);
    deconv[WORDS+1]=command(0x0101,0x0014,WORDS+3);
    deconv[WORDS+2]=command(0x0041,0,0);
    deconv[WORDS+3]=command(0x0081,8,0x19);
    point[WORDS]=command(0x0101,0x0010,0);
    point[WORDS+1]=command(0x0101,0x0014,0);
    rknpu_device_flush_cache(upsample_commands,sizeof(upsample_commands));
    struct HAL_RKNPU_TASK tasks[]={
        {.opIdx=1,.enableMask=0x19,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=WORDS,.regcmdAddr=base},
        {.opIdx=1,.enableMask=0x19,.intMask=0x300,.intClear=0x1ffff,
         .regcfgAmount=WORDS,.regcmdAddr=bus(point)}
    };
    return submit_tasks(tasks,2);
}

static int native_deconv(unsigned which,const uint16_t *input,unsigned input_pitch,
                         uint16_t *dest,unsigned output_pitch)
{
    const struct deconv_plan *p=&deconvs[which];
    unsigned tile=64/p->stride;
    const struct decoder_conv_plan *projection=&decoder_convs[p->projection];
    for(unsigned row=0;row<p->input_rows;row+=tile){
        unsigned valid=p->input_rows-row;
        int rc=0;
        if(valid>=tile) {
            rc=copy_tile(input+row*LANES,ws->conv_in,tile,input_pitch,p->channels,0);
        } else {
            rc=copy_tile(ws->zero,ws->conv_in,tile,tile,p->channels,0);
            if(!rc && tiled_write_enabled) {
                rc=copy_write(input+row*LANES,ws->conv_in,valid,input_pitch,tile,p->channels,0);
            } else {
                for(unsigned g=0;!rc && g<p->channels/LANES;++g)
                    rc=queue_copy(input+(g*input_pitch+row)*LANES,
                                  ws->conv_in+g*tile*LANES,valid,input_pitch);
                if(!rc)rc=submit_copies();
            }
        }
        if(!rc)rc=deconv_and_project(which);
        const uint16_t *out=ws->conv_out;
        if(!rc && projection->slope && !tiled_write_enabled) {
            rc=copy_tile(out,ws->activation,ROWS,ROWS,projection->output_channels,projection->slope);
            out=ws->activation;
        }
        unsigned raw=row*p->stride;
        unsigned lo=raw>p->crop ? raw : p->crop;
        unsigned hi=raw+64;
        if(hi>p->crop+p->rows)hi=p->crop+p->rows;
        if(!rc && lo<hi) {
            const uint16_t *from=out+(lo-raw)*LANES;
            uint16_t *to=dest+(lo-p->crop)*LANES;
            if(tiled_write_enabled)
                rc=copy_write(from,to,hi-lo,ROWS,output_pitch,projection->output_channels,projection->slope);
            else
                rc=write_rows(from,to,output_pitch,hi-lo,projection->output_channels);
        }
        if(rc){
            HAL_DBG("DEC_NATIVE_ERR branch=%u row=%u rc=%d\n",which,row,rc);
            return rc;
        }
    }
    return 0;
}

static int spatial_command(unsigned layer,unsigned tile,unsigned rows,const uint16_t *input,uint16_t *out)
{
    const struct decoder_conv_plan *p=&decoder_convs[layer];
    uint32_t base=bus(program);
    int rc=build_projection(p,&decoder_tiles[p->first_tile+tile],program,base,input);
    if(rc) return rc;
    for(unsigned i=0;i<RK2118_CNA_CONV1X1_REGS;++i) {
        uint64_t w=program[i];
        uint32_t v=w>>16;
        switch((uint16_t)w) {
        case 0x101c: case 0x107c: v=rows-1; break;
        case 0x1028: v=0x81400000U|(rows-1); break;
        case 0x103c: v=0x20000000U|(rows-1); break;
        case 0x1094: case 0x4014: case 0x4028: v=rows; break;
        case 0x4018: case 0x407c: case 0x500c: case 0x5010: v=(rows-1)<<16; break;
        case 0x4010: v=bus(out)-base; break;
        }
        program[i]=(w&UINT64_C(0xffff00000000ffff))|((uint64_t)v<<16);
    }
    struct HAL_RKNPU_TASK task={.opIdx=1,.enableMask=0x19,.intMask=0x300,.intClear=0x1ffff,
                                .regcfgAmount=RK2118_CNA_CONV1X1_REGS,.regcmdAddr=base};
    return submit_tasks(&task,1);
}

static int wide_spatial(unsigned layer,const uint16_t *input,uint16_t *dest)
{
    const struct decoder_conv_plan *p=&decoder_convs[layer];
    unsigned rows=p->input_rows;
    uint16_t *raw=p->slope ? ws->tail : dest;
    for(unsigned tile=0;tile<p->tile_count;++tile) {
        unsigned first=decoder_tiles[p->first_tile+tile].first;
        int rc=spatial_command(layer,tile,rows,input,raw+first*rows);
        if(rc) return rc;
    }
    if(p->slope)
        return copy_write(raw,dest,rows,rows,rows,p->output_channels,p->slope);
    return 0;
}

static int last_gate_spatial(const uint16_t *input,uint16_t *dest)
{
    enum { INPUT_ROWS=448, OUTPUT_ROWS=224, TILE_ROWS=GATE_TILE_ROWS, INPUT_C=48, OUTPUT_C=96 };
    uint16_t *tile_input=ws->tail_tile[0];
    uint16_t *tile_output=ws->tail;
    _Static_assert(sizeof(ws->tail_tile[0])/sizeof(uint16_t)>=TILE_ROWS*INPUT_C,"gate input tile size");
    _Static_assert(sizeof(ws->tail)/sizeof(uint16_t)>=TILE_ROWS*OUTPUT_C,"gate output tile size");
    for(unsigned tile=0;tile<2;++tile){
        unsigned begin=tile*OUTPUT_ROWS;
        unsigned start=tile ? INPUT_ROWS-TILE_ROWS : 0;
        int rc=copy_tile(input+start*LANES,tile_input,TILE_ROWS,INPUT_ROWS,INPUT_C,0);
        if(!rc) rc=spatial_command(10,0,TILE_ROWS,tile_input,tile_output);
        if(!rc) rc=copy_write(tile_output+(begin-start)*LANES,dest+begin*LANES,
                              OUTPUT_ROWS,TILE_ROWS,INPUT_ROWS,OUTPUT_C,0);
        if(rc) return rc;
    }
    return 0;
}

static int run_tail(void)
{
    enum { FULL_ROWS=1536, OUT_ROWS=768 };
    uint16_t *x=ws->tail_tile[0], *y=ws->tail_tile[1];
    /* Each step consumes its source before the following step reuses it. */
    for(unsigned tile=0;tile<2;++tile) {
        unsigned start=tile ? FULL_ROWS-TAIL_ROWS : 0;
        unsigned crop=tile*OUT_ROWS-start;
        int rc=copy_tile(ws->concat+start*LANES,x,TAIL_ROWS,FULL_ROWS,16,0);
        if(!rc) rc=spatial_command(14,0,TAIL_ROWS,x,y);
        if(!rc) rc=copy_write(y,x,TAIL_ROWS,TAIL_ROWS,TAIL_ROWS,16,decoder_convs[14].slope);
        if(!rc) rc=spatial_command(15,0,TAIL_ROWS,x,y);
        if(!rc) rc=tanh_op(y,x,TAIL_ROWS);
        if(!rc) rc=copy_write(x+crop*LANES,ws->final+tile*OUT_ROWS*LANES,
                              OUT_ROWS,TAIL_ROWS,FULL_ROWS,16,0);
        if(rc) return rc;
    }
    return 0;
}

static int prepare_graph(const uint16_t *const external[4],unsigned frame)
{
    const uint16_t *previous=external[3];
    copy_count=copy_submits=copy_packets=compact_packets=0;
    graph_commands=(uint8_t *)ws+sizeof(*ws);
    graph_bytes=graph_count=recorded_activation=0;
    record_graph=1;
    for (unsigned stage=0;stage<3;++stage) {
        unsigned layer=stage*5;
        const struct decoder_conv_plan *gate=&decoder_convs[layer];
        unsigned rows=gate->input_rows,channels=gate->input_channels;
        if(rows*channels>MAX_GATE_PLANE || rows*gate->output_channels>MAX_PROJECTION_PLANE)
            return -8;
        int rc=binary_tensor(previous,external[2-stage],ws->residual,channels,rows,0);
        if (!rc) rc=stage<2 ? wide_spatial(layer,ws->residual,ws->projection)
                            : last_gate_spatial(ws->residual,ws->projection);
        if (!rc) rc=binary_tensor(ws->projection,ws->projection+rows*channels,
                                  ws->gated,channels,rows,1);
        if (rc) {HAL_DBG("DEC_STAGE_ERR frame=%u stage=%u gate rc=%d\n",frame,stage,rc); return rc;}
        unsigned input_offset=0, output_offset=0;
        static const unsigned concat_rows[]={132,448,1536};
        unsigned wide=concat_rows[stage];
        if(wide*decoder_convs[layer+1].output_channels>OUTPUT_PLANE)return -8;
        for (unsigned branch=0;branch<3;++branch) {
            unsigned index=layer+1+branch;
            const struct decoder_conv_plan *conv=&decoder_convs[index];
            if (branch>0)
                rc=native_deconv(stage*2+branch-1,ws->gated+input_offset*LANES,rows,
                                 ws->concat+output_offset*LANES,wide);
            else
                rc=run_conv(index,ws->gated+input_offset*LANES,rows,ws->concat+output_offset*LANES,wide);
            if (rc) return rc;
            input_offset+=conv->input_rows;
            output_offset+=conv->output_rows;
        }
        if (input_offset!=rows || output_offset!=wide) return -2;
        if (stage<2) {
            const struct decoder_conv_plan *skip=&decoder_convs[layer+4];
            if(wide*skip->output_channels>MAX_GATE_PLANE ||
               (skip->slope && wide*skip->output_channels>sizeof(ws->tail)/sizeof(uint16_t)))
                return -8;
            rc=wide_spatial(layer+4,ws->concat,ws->skip);
            if (rc) return rc;
            previous=ws->skip;
        }

    }
    int rc=run_tail();
    if(rc) return rc;
    record_graph=0;
    rknpu_device_flush_cache(graph_commands,graph_bytes);
    HAL_DBG("DEC_GRAPH frame=%u tasks=%u bytes=%u chains=%u\n",
            frame,graph_count,graph_bytes,(graph_count+GRAPH_CHUNK-1)/GRAPH_CHUNK);
    return 0;
}

static int execute_frame(unsigned *elapsed)
{
    unsigned start=HAL_GetTick();
    for(unsigned i=0;i<graph_count;i+=GRAPH_CHUNK){
        unsigned count=graph_count-i;
        if(count>GRAPH_CHUNK)count=GRAPH_CHUNK;
        int run=rknpu_direct_submit_task_array(graph_tasks+i,count);
        if(run){
            HAL_DBG("DEC_GRAPH_ERR start=%u count=%u rc=%d\n",i,count,run);
            return run;
        }
    }
    *elapsed=HAL_GetTick()-start;
    return 0;
}

#ifndef RK2118_FULL_STREAM
static int check_frame(uint32_t offset,unsigned frame,unsigned elapsed)
{
    rknpu_device_invalidate_cache(ws->final,1536*16*sizeof(uint16_t));
    const uint16_t *ref=(const uint16_t *)(bundle+offset);
    float max=0,sum=0;
    unsigned bad=0;
    for (unsigned i=0;i<1536*16;++i) {
        float e=fabsf(rk2118_half_to_float(ref[i])-rk2118_half_to_float(ws->final[i]));
        if (!isfinite(e)) e=INFINITY;
        if (e>max) max=e;
        sum+=e*e;
        bad+=e>0.01f;
    }
    HAL_DBG("DEC_FULL frame=%u count=%u ms=%u max_abs=%f rmse=%f bad=%u\n",frame,1536*16,
            elapsed,(double)max,(double)sqrtf(sum/(1536*16)),bad);
    HAL_DBG("DEC_CHAINS frame=%u copies=%u submits=%u short=%u\n",frame,copy_packets,copy_submits,compact_packets);
    return bad!=0;
}

static int run_frame(const uint32_t *offsets,unsigned frame)
{
    enum { REPLAYS=5 };
    unsigned start=HAL_GetTick();
    const uint16_t *external[4];
    for (unsigned i=0;i<4;++i)
        external[i]=(const uint16_t *)(bundle+offsets[i]);
    int rc=prepare_graph(external,frame);
    record_graph=0;
    if(rc) return rc;
    HAL_DBG("DEC_PREPARE frame=%u ms=%u\n",frame,HAL_GetTick()-start);
    unsigned elapsed=0;
    int failed=0;
    for(unsigned i=0;i<REPLAYS;++i) {
        rc=execute_frame(&elapsed);
        if(rc) return rc;
        HAL_DBG("DEC_REPLAY frame=%u repeat=%u ms=%u\n",frame,i,elapsed);
        failed|=check_frame(offsets[4],frame,elapsed);
    }
    return failed;
}

#endif

static uint32_t crc32(const uint8_t *buf,unsigned len)
{
    uint32_t crc=0xffffffff;
    for (unsigned i=0;i<len;++i) {
        crc^=buf[i];
        for (unsigned b=0;b<8;++b)
            crc=(crc>>1)^((0U-(crc&1U))&0xedb88320U);
    }
    return ~crc;
}

#ifdef RK2118_FULL_STREAM
static int decoder_stream_init(const uint8_t *weights,const uint16_t *const external[4],
                               void *scratch,unsigned scratch_bytes)
{
    if(((uintptr_t)scratch & 63U) || scratch_bytes<sizeof(*ws)+COMMAND_BYTES)
        return -1;
    bundle=weights;
    ws=scratch;
    HAL_DBG("DEC_DDR workspace=%u command_capacity=%u scratch=%p\n",
            (unsigned)sizeof(*ws),COMMAND_BYTES,scratch);
    const uint32_t *meta=(const uint32_t *)bundle;
    if(memcmp(bundle,"RK21DEC",8) || meta[2]!=1 || meta[3]!=DECODER_BUNDLE_USED ||
       meta[4]!=DECODER_BUNDLE_CRC || crc32(bundle+64,DECODER_BUNDLE_USED-64)!=DECODER_BUNDLE_CRC)
        return -1;
    init_scatter();
    prepare_compact(1);
    verify_scatter();
    if(compact_mode) {
        prepare_compact(2);
        verify_scatter();
        if(!compact_mode)prepare_compact(1);
    }
    probe_tiled_write();
    memset(ws->zero,0,sizeof(ws->zero));
    rknpu_device_flush_cache(ws->zero,sizeof(ws->zero));
    int rc=prepare_graph(external,0);
    record_graph=0;
    return rc;
}

static const uint16_t *decoder_stream_output(void)
{
    rknpu_device_invalidate_cache(ws->final,1536*16*sizeof(uint16_t));
    return ws->final;
}
#else
int main(void)
{
    enum { WAITING=0x4d545754, READY=0x4d545244 };
    rk_system_call_init();
    bundle=(const uint8_t *)rk_pub_addr_to_local_addr(0xa1833ec0U,rk_core_id());
    volatile uint32_t *state=(volatile uint32_t *)rk_pub_addr_to_local_addr(0xa1eca5c0U,rk_core_id());
    ws=(struct workspace *)rk_pub_addr_to_local_addr(0xa1ed0000U,rk_core_id());
    HAL_DBG("DEC_FULL staging bundle=%08x state=%08x scratch=%08x bytes=%u\n",
            bus(bundle),bus((const void *)state),bus(ws),(unsigned)sizeof(*ws));
    HAL_DelayMs(1000);
    if (rknpu_device_init()) return 4;
    init_scatter();
    prepare_compact(1);
    verify_scatter();
    if (compact_mode) {
        prepare_compact(2);
        verify_scatter();
        if (!compact_mode) prepare_compact(1);
    }
    HAL_DBG("DEC_SHORT_SELECTED mode=%u words=%u\n",compact_mode,compact_words);
    probe_tiled_write();
    *state=WAITING;
    rknpu_device_flush_cache((void *)state,sizeof(*state));
    for (unsigned i=0;i<1800;++i) {
        rknpu_device_invalidate_cache((void *)state,sizeof(*state));
        if (*state==READY) break;
        HAL_DelayMs(500);
    }
    if (*state!=READY) return 2;
    rknpu_device_invalidate_cache((void *)bundle,DECODER_BUNDLE_USED);
    const uint32_t *meta=(const uint32_t *)bundle;
    uint32_t crc=crc32(bundle+64,DECODER_BUNDLE_USED-64);
    if (memcmp(bundle,"RK21DEC",8) || meta[2]!=1 || meta[3]!=DECODER_BUNDLE_USED ||
            meta[4]!=DECODER_BUNDLE_CRC || crc!=DECODER_BUNDLE_CRC) {
        HAL_DBG("DEC_FULL bundle invalid crc=%08x need=%08x\n",crc,DECODER_BUNDLE_CRC);
        return 3;
    }
    memset(ws->zero,0,sizeof(ws->zero));
    rknpu_device_flush_cache(ws->zero,sizeof(ws->zero));

    int a=run_frame(decoder_frames[0],0);
    record_graph=0;
    int b=run_frame(decoder_frames[1],1);
    HAL_DBG("DEC_FULL_DONE first=%d second=%d\n",a,b);
    return a || b;
}
#endif
