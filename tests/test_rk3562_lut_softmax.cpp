// RK3562 hardware LUT acceptance probe. Centering and normalization here are
// deliberately CPU operations: this verifies the exponent stage, not a fused graph.
#include "rk_npu_rk3562_ops.h"
#include "../src/rk_npu_half_bits.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
using namespace rknpu2_matmul_open::bits;
using Clock=std::chrono::steady_clock;
int main(){
 auto* ctx=rk_npu_open(nullptr);
 auto* domain=ctx?rk_npu_iommu_domain_create(ctx,0):nullptr;
 if(!domain)return 2;
 rk_npu_mem input{},output{};
 int rc=rk_npu_mem_alloc(domain,4096,RK_NPU_MEM_DATA_DEFAULT,&input);
 if(!rc)rc=rk_npu_mem_alloc(domain,4096,RK_NPU_MEM_DATA_DEFAULT,&output);
 int failures=0;
 if(!rc && (rk_npu_rk3562_lut_exp_f16_chain(domain,0,&input,&output)!=RK_NPU_ERR_PARAM ||
            rk_npu_rk3562_lut_exp_f16_chain(domain,513,&input,&output)!=RK_NPU_ERR_PARAM ||
            rk_npu_rk3562_lut_exp_f16_chain(domain,512,&input,&input)!=RK_NPU_ERR_PARAM ||
            rk_npu_rk3562_lut_exp_f16_chain(domain,2560,&input,&output)!=RK_NPU_ERR_PARAM))
  ++failures;
 if(!rc)for(int keys: {1,17,128,257,512,1024,1912,2048})for(int mode=0;mode<4;++mode){
  const auto start=Clock::now();
  std::vector<float> scores(keys),prob(keys),ref(keys);
  std::vector<uint16_t> sequential(keys);
  std::vector<unsigned char> visible(keys);
  float maximum=-std::numeric_limits<float>::infinity();
  for(int i=0;i<keys;++i){
   scores[i]=mode==3?1000.f:float(int((i*29)%127)-63)*0.25f;
   visible[i]=mode==0?1:mode==1?(i<=keys/2 && i%5!=1):mode==2?0:1;
   if(visible[i])maximum=std::max(maximum,scores[i]);
  }
  double denominator=0,reference_denominator=0;
  for(int first=0;first<keys;first+=512){
   auto* x=static_cast<uint16_t*>(input.vaddr);
   std::fill_n(x,512,float_to_half(-16.f));
   const int count=std::min(512,keys-first);
   for(int j=0;j<count;++j)if(visible[first+j])
    x[j]=float_to_half(std::max(-16.f,scores[first+j]-maximum));
   rc=rk_npu_mem_sync(ctx,&input,RK_NPU_SYNC_TO_DEVICE);
   if(!rc)rc=rk_npu_rk3562_lut_exp_f16_device(domain,16,32,&input,&output);
   if(!rc)rc=rk_npu_mem_sync(ctx,&output,RK_NPU_SYNC_FROM_DEVICE);
   if(rc)break;
   const auto* y=static_cast<const uint16_t*>(output.vaddr);
   for(int j=0;j<count;++j){
    const int i=first+j;
    sequential[i]=y[j];
    if(!visible[i])continue;
    const float shifted=scores[i]-maximum;
    ref[i]=std::exp(shifted);
    // Remove the carrier's +16 floor. Values below its domain use exp so
    // clipped tails cannot accumulate probability mass on long contexts.
    prob[i]=shifted < -16.f?ref[i]:std::max(0.f,(half_to_float(y[j])-16.f)/32640.f);
    denominator+=prob[i];reference_denominator+=ref[i];
   }
  }
  const auto chain_start=Clock::now();
  const int padded=(keys+511)/512*512;
  auto* chain_input=static_cast<uint16_t*>(input.vaddr);
  std::fill_n(chain_input,padded,float_to_half(-16.f));
  for(int i=0;i<keys;++i)if(visible[i])
   chain_input[i]=float_to_half(std::max(-16.f,scores[i]-maximum));
  if(!rc)rc=rk_npu_mem_sync(ctx,&input,RK_NPU_SYNC_TO_DEVICE);
  if(!rc)rc=rk_npu_rk3562_lut_exp_f16_chain(domain,padded,&input,&output);
  if(!rc)rc=rk_npu_mem_sync(ctx,&output,RK_NPU_SYNC_FROM_DEVICE);
  const auto* chained=static_cast<const uint16_t*>(output.vaddr);
  bool chain_equal=!rc;
  for(int i=0;i<keys;++i)chain_equal=chain_equal && chained[i]==sequential[i];
  const double chain_us=std::chrono::duration<double,std::micro>(Clock::now()-chain_start).count();
  double l1=0;bool finite=true;
  for(int i=0;i<keys;++i){
   if(denominator)prob[i]/=denominator;
   if(reference_denominator)ref[i]/=reference_denominator;
   l1+=std::abs(prob[i]-ref[i]);
   finite=finite && std::isfinite(prob[i]) && (visible[i] || prob[i]==0);
  }
  const bool pass=!rc && chain_equal && finite && l1<0.003;
  failures+=!pass;
  const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
  std::printf("%s keys=%d mask_mode=%d rc=%d probability_l1=%.6g full_probe_us=%.1f chain_us=%.1f chain_equal=%d\n",pass?"PASS":"FAIL",keys,mode,rc,l1,us,chain_us,int(chain_equal));
  if(rc)break;
 }
 if(output.handle)rk_npu_mem_free(ctx,&output);
 if(input.handle)rk_npu_mem_free(ctx,&input);
 rk_npu_iommu_domain_free(domain);rk_npu_close(ctx);
 return rc?3:failures?1:0;
}
