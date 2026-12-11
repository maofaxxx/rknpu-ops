#include <math.h>
#include <stdint.h>
#include <string.h>
#include "drv_rknpu.h"
#include "rk_utility.h"
#include "rk_system_call.h"
#include "rk2118_fp16.h"

struct descriptor { unsigned op,enable,mask,clear,words,offset; };
#include "rk2118_decoder_conv_fixture.h"

static struct HAL_RKNPU_TASK tasks[TASK_COUNT];
enum { STAGING_BYTES=5951232, WAITING=0x4d545754, READY=0x4d545244 };

#if defined(ENCODER_DDR_AB) || defined(RK2118_FULL_STREAM)
#ifdef RK2118_FULL_STREAM
#define candidates stream_profiles
#else
static const unsigned candidates[]={109,192,198,204};
#endif
enum { AB_COUNT=sizeof(candidates)/sizeof(*candidates), AB_OUTPUTS=48*448+96*132+160*40 };

static int set_encoder_profile(uint8_t *dma,unsigned mask)
{
    for(unsigned k=0;k<AB_COUNT;++k) {
        const struct descriptor *d=&descriptors[candidates[k]];
        uint64_t *packet=(void *)(dma+d->offset);
        unsigned found=0;
        if(!(d->enable&1))return -1;
        for(unsigned j=0;j<d->words;++j) {
            uint64_t word=packet[j];
            if((uint16_t)word!=0x1030 || (word>>48)!=0x0201)continue;
            uint32_t old=word>>16;
            if(old!=0x10000000 && old!=0x0c000000)return -1;
            uint32_t value=mask&(1u<<k)?0x0c000000:0x10000000;
            packet[j]=(word&UINT64_C(0xffff00000000ffff))|((uint64_t)value<<16);
            rknpu_device_flush_cache(&packet[j],sizeof(packet[j]));
            ++found;
        }
        if(found!=1)return -1;
    }
    return 0;
}
#endif

#ifdef RK2118_FULL_STREAM
static int encoder_stream_init(uint8_t *dma)
{
    uint32_t base=rk_local_addr_to_pub_addr((uintptr_t)dma,rk_core_id());
    for(unsigned i=0;i<TASK_COUNT;++i) {
        const struct descriptor *d=&descriptors[i];
        tasks[i]=(struct HAL_RKNPU_TASK){
            .opIdx=d->op,.enableMask=d->enable,.intMask=d->mask,.intClear=d->clear,
            .regcfgAmount=d->words,.regcmdAddr=base+d->offset
        };
    }
    const struct descriptor *last=&descriptors[TASK_COUNT-1];
    uint64_t *tail=(void *)(dma+last->offset+last->words*8);
    tail[0]=UINT64_C(0x0101000000000010);
    tail[1]=UINT64_C(0x0101000000000014);
    memset(dma+INIT_BYTES,0,ARENA_BYTES-INIT_BYTES);
    if(set_encoder_profile(dma,(1u<<AB_COUNT)-1))return 1;
    rknpu_device_flush_cache(dma,ARENA_BYTES);
    return 0;
}

static int encoder_stream_step(uint8_t *dma,unsigned frame)
{
    memcpy(dma+0x18d7c0,dma+sources[frame&1],0x6000);
    rknpu_device_flush_cache(dma+0x18d7c0,0x6000);
    return rknpu_direct_submit_task_array(tasks,TASK_COUNT);
}

static const uint16_t *encoder_stream_output(uint8_t *dma,unsigned stage)
{
    return (const void *)(dma+result_offset[stage]);
}
#else
int main(void)
{
    if(rk_system_call_init()) return 1;
    uint8_t *dma=(uint8_t *)UINT32_C(0x22233ec0);
    volatile uint32_t *state=(volatile uint32_t *)UINT32_C(0x228ca5c0);
    *state=WAITING;
    rknpu_device_flush_cache((void *)state,sizeof(*state));
    HAL_DBG("ENC_FULL waiting for MCU staging\n");
    unsigned start=HAL_GetTick();
    do {
        rk_system_call_process();
        rknpu_device_invalidate_cache((void *)state,sizeof(*state));
        if(*state==READY) break;
        HAL_DelayMs(10);
    } while(HAL_GetTick()-start<300000U);
    if(*state!=READY) return 2;
    rknpu_device_invalidate_cache(dma,STAGING_BYTES);
    rknpu_device_flush_cache(dma,STAGING_BYTES);
    if(rknpu_device_init()) return 3;
    uint32_t base=rk_local_addr_to_pub_addr((uintptr_t)dma,rk_core_id());
    for(unsigned i=0;i<TASK_COUNT;++i) {
        const struct descriptor *d=&descriptors[i];
        tasks[i]=(struct HAL_RKNPU_TASK){
            .opIdx=d->op,.enableMask=d->enable,.intMask=d->mask,.intClear=d->clear,
            .regcfgAmount=d->words,.regcmdAddr=base+d->offset
        };
    }
    const struct descriptor *last=&descriptors[TASK_COUNT-1];
    uint64_t *tail=(uint64_t *)(dma+last->offset)+last->words;
    tail[0]=UINT64_C(0x0101000000000010);
    tail[1]=UINT64_C(0x0101000000000014);
    const unsigned result_size[]={48*448,96*132,160*40};
    memset(dma+INIT_BYTES,0xa5,ARENA_BYTES-INIT_BYTES);
    rknpu_device_flush_cache(dma,ARENA_BYTES);
#ifdef ENCODER_DDR_AB
    uint16_t *ab_reference=(void *)(dma+STAGING_BYTES-2*AB_OUTPUTS*sizeof(uint16_t));
    if((uint8_t *)ab_reference<dma+references[1][2]+160*40*sizeof(uint16_t))return 5;
    const unsigned runs=2*((1u<<AB_COUNT)+1);
#else
    const unsigned runs=32;
#endif
    for(unsigned run=0;run<runs;++run) {
        unsigned frame=run%2;
#ifdef ENCODER_DDR_AB
        unsigned mask=run/2;
        if(mask==(1u<<AB_COUNT))mask=0;
        if(!frame && set_encoder_profile(dma,mask))return 6;
#endif
        memcpy(dma+0x18d7c0,dma+sources[frame],0x6000);
        uint32_t c0,c1;
        unsigned tick=HAL_GetTick();
        __asm__ volatile("rsr.ccount %0" : "=a"(c0) :: "memory");
        rknpu_device_flush_cache(dma+0x18d7c0,0x6000);
        int rc=rknpu_direct_submit_task_array(tasks,TASK_COUNT);
        for(unsigned stage=0;stage<3;++stage)
            rknpu_device_invalidate_cache(dma+result_offset[stage],result_size[stage]*sizeof(uint16_t));
        __asm__ volatile("rsr.ccount %0" : "=a"(c1) :: "memory");
        unsigned elapsed=HAL_GetTick()-tick;
#ifdef ENCODER_DDR_AB
        if(rc) {
            HAL_DBG("ENC_DDR_ERROR mask=%u frame=%u rc=%d\n",mask,frame,rc);
            return 4;
        }
        unsigned differences=0, sizes=0;
        for(unsigned stage=0;stage<3;++stage) {
            const uint16_t *out=(const void *)(dma+result_offset[stage]);
            uint16_t *saved=ab_reference+frame*AB_OUTPUTS+sizes;
            if(run<2)memcpy(saved,out,result_size[stage]*sizeof(*saved));
            for(unsigned j=0;j<result_size[stage];++j)differences+=saved[j]!=out[j];
            sizes+=result_size[stage];
        }
        HAL_DBG("ENC_DDR run=%u mask=%u frame=%u cycles=%u ms=%u diff=%u\n",
                run,mask,frame,c1-c0,elapsed,differences);
        if(run>=2)continue;
#else
        HAL_DBG("ENC_FULL run=%u frame=%u rc=%d cycles=%u ms=%u tasks=%u\n",run,frame,rc,c1-c0,elapsed,TASK_COUNT);

        if(rc) return 4;
        if(run>=2 && run<30) continue;
#endif
        for(unsigned stage=0;stage<3;++stage) {
            const uint16_t *out=(const uint16_t *)(dma+result_offset[stage]);
            const uint16_t *ref=(const uint16_t *)(dma+references[frame][stage]);
            float max_error=0,squares=0;
            unsigned bad=0;
            for(unsigned j=0;j<result_size[stage];++j) {
                float error=fabsf(rk2118_half_to_float(out[j])-rk2118_half_to_float(ref[j]));
                if(!isfinite(error)) error=INFINITY;
                if(error>max_error) max_error=error;
                squares+=error*error;
                if(error>0.02f) {
                    if(bad<12) HAL_DBG("ENC_MISMATCH run=%u stage=%u pos=%u out=%04x ref=%04x abs=%f\n",
                                      run,stage,j,out[j],ref[j],(double)error);
                    ++bad;
                }
            }
            HAL_DBG("ENC_FULL_CHECK run=%u frame=%u stage=%u max_abs=%f rmse=%f bad=%u first=%04x ref=%04x\n",
                    run,frame,stage,(double)max_error,(double)sqrtf(squares/result_size[stage]),bad,out[0],ref[0]);
        }
        if(rc) return 4;
    }
#ifdef ENCODER_DDR_AB
    HAL_DBG("ENC_DDR_DONE rc=0\n");
#endif
    rk_system_call_process();
    return 0;
}
#endif
