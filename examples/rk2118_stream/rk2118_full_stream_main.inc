#include "rk2118_full_stream_pack.h"

static uint8_t stream_data[STREAM_UNPACKED_BYTES] __attribute__((aligned(64)));

static uint32_t stream_cycles(void)
{
    uint32_t value;
    __asm__ volatile("rsr.ccount %0" : "=a"(value) :: "memory");
    return value;
}

int main(void)
{
    if(rk_system_call_init())return 1;
    volatile uint32_t *state=(void *)rk_pub_addr_to_local_addr(0xa1eca5c0U,rk_core_id());
    uint8_t *upload=(void *)rk_pub_addr_to_local_addr(0xa1833ec0U,rk_core_id());
    if(upload<staging || upload+5951232U>staging+sizeof(staging)) {
        HAL_DBG("FULL_STREAM range error upload=%p staging=%p\n",upload,staging);
        return 2;
    }
    *state=0x4d545754;
    rknpu_device_flush_cache((void *)state,sizeof(*state));
    HAL_DBG("FULL_STREAM waiting for staging\n");
    unsigned start=HAL_GetTick();
    while(HAL_GetTick()-start<300000U) {
        rk_system_call_process();
        rknpu_device_invalidate_cache((void *)state,sizeof(*state));
        if(*state==0x4d545244)break;
        HAL_DelayMs(10);
    }
    if(*state!=0x4d545244 || rknpu_device_init())return 3;
    rknpu_device_invalidate_cache(upload,STREAM_PACKED_BYTES);
    if(stream_decompress(upload,STREAM_PACKED_BYTES))return 4;
    rknpu_device_flush_cache(stream_data,sizeof(stream_data));

    uint8_t *encoder=stream_data+STREAM_ENCODER_OFFSET;
    if(encoder_stream_init(encoder) ||
       enhance_stream_init(stream_data+STREAM_ENHANCE_OFFSET,encoder_stream_output(encoder,2)))return 5;
    const uint16_t *edges[]={encoder_stream_output(encoder,0),encoder_stream_output(encoder,1),
                            encoder_stream_output(encoder,2),enhance_stream_output()};
    /* Decompression is complete. The upload buffer is now Decoder scratch. */
    if(decoder_stream_init(stream_data+STREAM_DECODER_OFFSET,edges,upload,5951232U))return 5;
    HAL_DBG("FULL_STREAM shared=%p,%p,%p,%p\n",edges[0],edges[1],edges[2],edges[3]);
    const uint16_t *reference=(const void *)(stream_data+STREAM_REFERENCE_OFFSET);
    const uint16_t *edge_reference=(const void *)(stream_data+STREAM_EDGES_OFFSET);
    uint32_t enhance_min=UINT32_MAX,enhance_max=0,enhance_sum=0;
    unsigned enhance_tick_max=0,total_bad=0;
    float output_max=0;
    for(unsigned frame=0;frame<16;++frame) {
        unsigned tick=HAL_GetTick();
        uint32_t a=stream_cycles();
        int rc=encoder_stream_step(encoder,frame);
        uint32_t b=stream_cycles();
        unsigned enhance_tick=HAL_GetTick();
        if(!rc)rc=enhance_stream_step();
        uint32_t c=stream_cycles();
        unsigned enhance_ms=HAL_GetTick()-enhance_tick;
        unsigned decoder_elapsed;
        if(!rc)rc=execute_frame(&decoder_elapsed);
        if(rc) {
            HAL_DBG("FULL_STREAM_ERROR frame=%u rc=%d\n",frame,rc);
            return 6;
        }
        const uint16_t *output=decoder_stream_output();
        uint32_t d=stream_cycles();
        unsigned elapsed=HAL_GetTick()-tick;
        if(frame<2) {
            for(unsigned edge=0;edge<4;++edge) {
                unsigned count=stream_edge_sizes[edge];
                rknpu_device_invalidate_cache((void *)edges[edge],count*sizeof(uint16_t));
                float edge_max=0,edge_sum=0;
                for(unsigned i=0;i<count;++i) {
                    float error=fabsf(rk2118_half_to_float(edges[edge][i])-
                                      rk2118_half_to_float(edge_reference[i]));
                    edge_max=fmaxf(edge_max,error);
                    edge_sum+=error*error;
                }
                edge_reference+=count;
                HAL_DBG("FULL_EDGE frame=%u edge=%u max=%f rmse=%f\n",
                        frame,edge,(double)edge_max,(double)sqrtf(edge_sum/count));
            }
        }
        float max=0,sum=0;
        unsigned bad=0;
        for(unsigned i=0;i<1536*16;++i) {
            float error=fabsf(rk2118_half_to_float(output[i])-rk2118_half_to_float(reference[i]));
            if(!isfinite(error))error=INFINITY;
            if(error>max)max=error;
            sum+=error*error;
            bad+=error>0.02f;
        }
        reference+=1536*16;
        uint32_t enhance_cycles=c-b;
        if(enhance_cycles<enhance_min)enhance_min=enhance_cycles;
        if(enhance_cycles>enhance_max)enhance_max=enhance_cycles;
        if(enhance_ms>enhance_tick_max)enhance_tick_max=enhance_ms;
        if(max>output_max)output_max=max;
        enhance_sum+=enhance_cycles;
        total_bad+=bad;
        HAL_DBG("FULL_STREAM frame=%u ms=%u cycles=%u enc=%u enh=%u dec=%u max=%f rmse=%f bad=%u\n",
                frame,elapsed,d-a,b-a,c-b,d-c,(double)max,(double)sqrtf(sum/(1536*16)),bad);
    }
    HAL_DBG("FULL_STREAM_SUMMARY frames=16 enh_min=%u enh_max=%u enh_mean=%u enh_tick_max=%u out_max=%f bad=%u\n",
            enhance_min,enhance_max,enhance_sum/16,enhance_tick_max,(double)output_max,total_bad);
    HAL_DBG("FULL_STREAM_DONE frames=16\n");
    return 0;
}
