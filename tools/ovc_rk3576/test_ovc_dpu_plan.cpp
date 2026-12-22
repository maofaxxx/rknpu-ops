#include "ovc_dpu_plan.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef OVC_TEST_DEVICE
#include "ovc_dpu_executor.h"
#include "rk_npu_half_bits.h"
#endif

static double rel_l2(const std::vector<float>& actual, const std::vector<float>& reference) {
    double err = 0, norm = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        err += double(actual[i]-reference[i]) * (actual[i]-reference[i]);
        norm += double(reference[i]) * reference[i];
    }
    return std::sqrt(err / std::max(norm, 1e-20));
}

static void fill(std::vector<float>& v, std::mt19937& rng, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    for (auto& x : v) x = distribution(rng);
}

int main() {
#ifdef OVC_TEST_DEVICE
    struct Device {
        rk_npu_ctx* ctx = rk_npu_open(nullptr);
        rk_npu_iommu_domain* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
        ~Device() { if (domain) rk_npu_iommu_domain_free(domain); if (ctx) rk_npu_close(ctx); }
    } device;
    if (!device.domain) return 2;
#endif
    std::mt19937 rng(3576);
    for (int time : {1, 2, 141, 161, 481}) {
        int channels = 384;
        std::vector<float> a(time*channels), b(a.size()), h(channels), y(a.size()), next(channels), ref(a.size()), ref_h(channels), rev(channels, 0);
        fill(a,rng,.01f,.99f); fill(b,rng,-.5f,.5f); fill(h,rng,-.5f,.5f);
        ref_h = h;
        for (int t=0;t<time;++t) for (int c=0;c<channels;++c) {
            int i=t*channels+c;
            ref[i]=ref_h[c]; ref_h[c]=a[i]*ref_h[c]+b[i];
        }
        for (int t=time;t-->0;) for (int c=0;c<channels;++c) {
            int i=t*channels+c;
            ref[i]+=rev[c]; rev[c]=a[i]*rev[c]+b[i];
        }
        auto p=ovc_bidir_program(time,channels);
        const float* inputs[]={a.data(),b.data(),h.data()}; float* outputs[]={y.data(),next.data()};
        ovc_replay_program(p,inputs,outputs);
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        std::vector<float> hw_y(y.size()), hw_next(next.size());
        float* hw_out[]={hw_y.data(),hw_next.data()};
        auto start=std::chrono::steady_clock::now();
        for (int repeat=0;repeat<3;++repeat) {
            int rc=executor.run(inputs,hw_out);
            if (rc || rel_l2(hw_y,y)>.002 || rel_l2(hw_next,next)>.002) {
                std::fprintf(stderr,"scan hardware mismatch rc=%d y=%g state=%g\n",rc,rel_l2(hw_y,y),rel_l2(hw_next,next));
                return 3;
            }
        }
        std::printf("scan device T=%d ms=%.3f rel_l2=%.6g state=%.6g\n",time,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/3,
            rel_l2(hw_y,y),rel_l2(hw_next,next));
#endif
        double error=rel_l2(y,ref), state=rel_l2(next,ref_h);
        std::printf("scan T=%d tasks=%zu arena=%u rel_l2=%.6g state=%.6g\n", time,p.tasks.size(),p.bytes,error,state);
        if (error>.004 || state>.004) return 1;
    }
    for (int time : {141,161,481}) {
        int channels=768;
        std::vector<float> x((time+6)*channels), w(channels*7), b(channels), y(time*channels), ref(y.size());
        fill(x,rng,-1,1); fill(w,rng,-.5f,.5f); fill(b,rng,-.1f,.1f);
        for (int c=0;c<channels;++c) for (int t=0;t<time;++t) {
            float sum=b[c];
            for (int k=0;k<7;++k) sum+=x[c*(time+6)+t+k]*w[c*7+k];
            ref[c*time+t]=sum;
        }
        auto p=ovc_depthwise_program(time,channels,w.data(),b.data());
        const float* inputs[]={x.data()}; float* outputs[]={y.data()};
        ovc_replay_program(p,inputs,outputs);
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        std::vector<float> hw_y(y.size()); float* hw_out[]={hw_y.data()};
        auto start=std::chrono::steady_clock::now();
        for (int repeat=0;repeat<3;++repeat) {
            int rc=executor.run(inputs,hw_out);
            if (rc || rel_l2(hw_y,y)>.002) {
                std::fprintf(stderr,"depthwise hardware mismatch rc=%d rel_l2=%g\n",rc,rel_l2(hw_y,y));
                return 4;
            }
        }
        std::printf("depthwise device T=%d ms=%.3f rel_l2=%.6g\n",time,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/3,rel_l2(hw_y,y));
#endif
        double error=rel_l2(y,ref);
        std::printf("depthwise T=%d tasks=%zu arena=%u rel_l2=%.6g\n",time,p.tasks.size(),p.bytes,error);
        if (error>.004) return 1;
    }
    for (int kind=0;kind<4;++kind) {
        int time=161,channels=384;
        std::vector<float> a(time*channels), b(a.size()), y(a.size()), ref(a.size());
        fill(a,rng,-2,2); fill(b,rng,-2,2);
        for (size_t i=0;i<a.size();++i) ref[i]=kind==0?a[i]+b[i]:kind==1?a[i]*b[i]:kind==2?a[i]-b[i]:std::max(0.f,a[i]);
        auto p=ovc_elementwise_program(time,channels,kind);
        const float* inputs[]={a.data(),b.data()}; float* outputs[]={y.data()};
        ovc_replay_program(p,inputs,outputs);
        if (rel_l2(y,ref)>.002) return 11;
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        int rc=executor.run(inputs,outputs);
        std::printf("elementwise kind=%d device rel_l2=%.6g\n",kind,rel_l2(y,ref));
        if (rc || rel_l2(y,ref)>.002) return 12;
#endif
    }
    for (int rows : {1, 564, 644}) {
        const int cols=481;
        std::vector<float> x(rows*cols), y(x.size()), ref(x.size());
        fill(x,rng,-4,4);
        for (int r=0;r<rows;++r) {
            float max=*std::max_element(x.begin()+r*cols,x.begin()+(r+1)*cols);
            float sum=0;
            for (int c=0;c<cols;++c) {int i=r*cols+c; ref[i]=std::exp(x[i]-max); sum+=ref[i];}
            for (int c=0;c<cols;++c) ref[r*cols+c]/=sum;
        }
        auto p=ovc_softmax_program(rows,cols);
        const float* inputs[]={x.data()}; float* outputs[]={y.data()};
        ovc_replay_program(p,inputs,outputs);
        double error=rel_l2(y,ref);
        std::printf("softmax rows=%d cols=%d tasks=%zu rel_l2=%.6g\n",rows,cols,p.tasks.size(),error);
        if (error>.005) return 7;
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        int rc=executor.run(inputs,outputs);
        error=rel_l2(y,ref);
        std::printf("softmax device rows=%d rel_l2=%.6g\n",rows,error);
        if (rc || error>.007) return 8;
#endif
    }
    for (int rows : {141,161,481}) for (bool layer : {false,true}) {
        int channels=layer ? 192 : 384;
        std::vector<float> x(rows*channels), y(x.size()), ref(x.size()), w(channels), b(channels);
        fill(x,rng,-1,1); fill(w,rng,.5f,1.5f); fill(b,rng,-.1f,.1f);
        for (int r=0;r<rows;++r) {
            float magnitude=std::pow(10.f,-6.f+8.f*r/float(rows-1));
            double mean=0,variance=0;
            for (int c=0;c<channels;++c) { x[r*channels+c]*=magnitude; mean+=x[r*channels+c]; }
            mean=layer ? mean/channels : 0;
            for (int c=0;c<channels;++c) { double v=x[r*channels+c]-mean; variance+=v*v; }
            double inv=1/std::sqrt(variance/channels+1e-5);
            for (int c=0;c<channels;++c) ref[r*channels+c]=float((x[r*channels+c]-mean)*inv*w[c]+(layer?b[c]:0));
        }
        auto p=ovc_norm_program(rows,channels,w.data(),layer?b.data():nullptr,1e-5f);
        const float* inputs[]={x.data()}; float* outputs[]={y.data()};
        ovc_replay_program(p,inputs,outputs);
        double error=rel_l2(y,ref);
        std::printf("%s rows=%d C=%d tasks=%zu rel_l2=%.6g\n",layer?"layernorm":"rmsnorm",rows,channels,p.tasks.size(),error);
        if (!std::isfinite(error) || error>.007) return 9;
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        int rc=executor.run(inputs,outputs);
        error=rel_l2(y,ref);
        std::printf("%s device rows=%d rel_l2=%.6g\n",layer?"layernorm":"rmsnorm",rows,error);
        if (rc || !std::isfinite(error) || error>.01) return 10;
#endif
    }
    for (int time : {141,161,481}) {
        const int channels=384;
        std::vector<float> x(time*channels), y(x.size()), ref(x.size());
        fill(x,rng,-8,8);
        for (size_t i=0;i<x.size();++i) ref[i]=1.0f/(1.0f+std::exp(-x[i]));
        auto p=ovc_sigmoid_program(time,channels);
        const float* inputs[]={x.data()}; float* outputs[]={y.data()};
        ovc_replay_program(p,inputs,outputs);
        if (rel_l2(y,ref)>.002) return 5;
#ifdef OVC_TEST_DEVICE
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        int rc=executor.run(inputs,outputs);
        double error=rel_l2(y,ref);
        std::printf("sigmoid hardware T=%d rel_l2=%.6g\n",time,error);
        if (rc || error>.005) return 6;
#endif
    }
#ifdef OVC_TEST_DEVICE
    using rknpu2_matmul_open::bits::float_to_half;
    using rknpu2_matmul_open::bits::half_to_float;
    for (const auto dims : {std::vector<int>{1,48,481},{161,192,1152},{481,384,192},{161,481,48}}) {
        int m=dims[0],k=dims[1],n=dims[2];
        std::vector<float> af(m*k),bf(k*n),ref(m*n),actual(m*n);
        fill(af,rng,-.2f,.2f); fill(bf,rng,-.2f,.2f);
        std::vector<uint16_t> a(af.size()),b(bf.size()),out(actual.size());
        for(size_t i=0;i<a.size();++i) a[i]=float_to_half(af[i]);
        for(size_t i=0;i<b.size();++i) b[i]=float_to_half(bf[i]);
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
            float sum=0;
            for(int t=0;t<k;++t) sum+=half_to_float(a[size_t(i)*k+t])*half_to_float(b[size_t(t)*n+j]);
            ref[size_t(i)*n+j]=half_to_float(float_to_half(sum));
        }
        auto p=ovc_gemm_half_program(m,k,n,b.data());
        OvcDpuExecutor executor(device.ctx,device.domain,p);
        const uint16_t* inputs[]={a.data()}; uint16_t* outputs[]={out.data()};
        int rc=executor.run_half(inputs,outputs);
        for(size_t i=0;i<out.size();++i) actual[i]=half_to_float(out[i]);
        double error=rel_l2(actual,ref);
        std::printf("FP16 writeback GEMM %dx%dx%d rc=%d rel_l2=%g\n",m,k,n,rc,error);
        if(rc || !std::isfinite(error) || error>.002) return 13;
    }
    {
        int time=161,channels=384;
        std::vector<float> logits(time*channels),candidate(logits.size()),h(channels),ref(logits.size()),state(channels),y(ref.size()),next(channels);
        fill(logits,rng,-4,4);fill(candidate,rng,-1,1);fill(h,rng,-1,1);
        auto p=ovc_gated_bidir_program(time,channels);
        const float* in[]={logits.data(),candidate.data(),h.data()};float* out[]={ref.data(),state.data()};
        ovc_replay_program(p,in,out);
        OvcDpuExecutor exec(device.ctx,device.domain,p);
        float* hw[]={y.data(),next.data()};int rc=exec.run(in,hw);
        std::printf("gated bidir fused device rel_l2=%g state=%g\n",rel_l2(y,ref),rel_l2(next,state));
        if(rc || rel_l2(y,ref)>.005 || rel_l2(next,state)>.005) return 14;
    }
    {
        int time=161,channels=768;
        std::vector<float> x((time+6)*channels),w(channels*7),b(channels),ref(time*channels),y(ref.size());
        fill(x,rng,-1,1);fill(w,rng,-.5f,.5f);fill(b,rng,-.1f,.1f);
        auto p=ovc_depthwise_silu_program(time,channels,w.data(),b.data());
        const float* in[]={x.data()};float* out[]={ref.data()};ovc_replay_program(p,in,out);
        OvcDpuExecutor exec(device.ctx,device.domain,p);
        float* hw[]={y.data()};int rc=exec.run(in,hw);
        std::printf("depthwise SiLU fused device rel_l2=%g\n",rel_l2(y,ref));
        if(rc || rel_l2(y,ref)>.005) return 15;
    }
    for(int time:{141,161,481}) {
        int channels=768;
        std::vector<float> xf((time+6)*channels),w(channels*7),b(channels),ref(time*channels),actual(ref.size());
        fill(xf,rng,-1,1);fill(w,rng,-.5f,.5f);fill(b,rng,-.1f,.1f);
        std::vector<uint16_t> x(xf.size()),out(ref.size());
        for(size_t i=0;i<x.size();++i)x[i]=float_to_half(xf[i]);
        for(int t=0;t<time;++t)for(int c=0;c<channels;++c) {
            float sum=b[c];
            for(int tap=0;tap<7;++tap)sum+=half_to_float(x[size_t(c)*(time+6)+t+tap])*half_to_float(float_to_half(w[c*7+tap]));
            float v=half_to_float(float_to_half(sum));
            ref[size_t(t)*channels+c]=half_to_float(float_to_half(v*half_to_float(float_to_half(1/(1+std::exp(-v))))));
        }
        auto p=ovc_native_depthwise_silu_program(time,channels,w.data(),b.data());
        OvcDpuExecutor exec(device.ctx,device.domain,p);
        const uint16_t* in[]={x.data()};uint16_t* outputs[]={out.data()};
        auto begin=std::chrono::steady_clock::now();int rc=exec.run_half(in,outputs);
        for(size_t i=0;i<out.size();++i)actual[i]=half_to_float(out[i]);
        double error=rel_l2(actual,ref);
        std::printf("native depthwise SiLU T=%d rc=%d rel_l2=%g ms=%.3f\n",time,rc,error,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
        if(rc || !std::isfinite(error) || error>.005) return 16;
    }
    {
        const int time=161,channels=384;
        std::vector<float>x(time*channels),gate(x.size()),w(channels),ref(x.size()),y(x.size());
        fill(x,rng,-4,4);fill(gate,rng,-4,4);fill(w,rng,.5f,1.5f);
        for(int t=0;t<time;++t){double v=0;for(int c=0;c<channels;++c)v+=double(x[t*channels+c])*x[t*channels+c];
            float r=float(1/std::sqrt(v/channels+1e-5));for(int c=0;c<channels;++c){int i=t*channels+c;ref[i]=x[i]*r*w[c]*gate[i]/(1+std::exp(-gate[i]));}}
        auto p=ovc_gated_norm_program(time,channels,w.data(),1e-5f);
        OvcDpuExecutor exec(device.ctx,device.domain,p);const float* in[]={x.data(),gate.data()};float* out[]={y.data()};
        int rc=exec.run(in,out);double error=rel_l2(y,ref);
        std::printf("fused RMSNorm SiLU device rc=%d rel_l2=%g\n",rc,error);
        if(rc || !std::isfinite(error) || error>.005) return 17;
    }
    if (OvcDpuProgram::dense_rows()) {
        for(int time:{141,161,481}) {
            constexpr int k=192,n=1152,history=3;
            int physical=time+6;
            std::vector<uint16_t> weight(size_t(k)*n,0),x(size_t(time)*k),y(size_t(time)*n);
            for(int c=0;c<n;++c)weight[size_t(c%k)*n+c]=float_to_half(1.f);
            for(size_t i=0;i<x.size();++i)x[i]=float_to_half(float(i%997)*.01f);
            auto p=ovc_gemm_half_program(time,k,n,weight.data());
            uint32_t dst=p.allocate(physical*n+2048);
            if(p.tasks.size()!=1)return 19;
            auto& task=p.tasks[0];task.op=OvcDpuProgram::GemmHalfNative8;task.dst=dst+history*16;task.extra0=physical;
            p.outputs={{dst+history*16,time,n,physical,false,2}};
            OvcDpuExecutor exec(device.ctx,device.domain,p);
            const uint16_t* in[]={x.data()};uint16_t* out[]={y.data()};
            int rc=exec.run_half(in,out),errors=0;
            for(int t=0;t<time;++t)for(int c=0;c<n;++c)if(y[size_t(t)*n+c]!=x[size_t(t)*k+c%k])++errors;
            std::printf("GEMM native8 T=%d rc=%d errors=%d/%zu\n",time,rc,errors,y.size());
            if(rc || errors)return 19;
        }
        for(int time:{141,161,481}) {
            constexpr int channels=384;
            int physical=(time+3)&~3;
            OvcDpuProgram p;
            uint32_t x=p.allocate(physical*channels),y=p.allocate(time*channels);
            p.inputs={{x,time,channels,physical,false,2}};
            p.outputs={{y,time,channels,channels,false,1}};
            p.tasks.push_back({OvcDpuProgram::Native8ToDense,0,x,0,y,time,channels,physical});
            OvcDpuExecutor exec(device.ctx,device.domain,p);
            std::vector<uint16_t> input(size_t(time)*channels),output(input.size());
            for(size_t i=0;i<input.size();++i)input[i]=float_to_half(float(i%997)*.01f);
            const uint16_t* in[]={input.data()};uint16_t* out[]={output.data()};
            int rc=exec.run_half(in,out);
            std::printf("native8 layout T=%d rc=%d exact=%s\n",time,rc,input==output?"yes":"no");
            if(rc || input!=output)return 20;
        }
        const int time=161,channels=192,output_channels=1152;
        std::vector<float> source(time*channels),gamma(channels),beta(channels),weights(channels*output_channels),bias(output_channels);
        fill(source,rng,-1,1);fill(gamma,rng,.5f,1.5f);fill(beta,rng,-.1f,.1f);
        fill(weights,rng,-.1f,.1f);fill(bias,rng,-.1f,.1f);
        std::vector<uint16_t> x(source.size()),w(weights.size()),b(bias.size()),y(size_t(time)*output_channels);
        std::vector<float> normalized(source.size()),expected(y.size()),actual(y.size());
        for(int t=0;t<time;++t) for(int c=0;c<channels;++c) {
            float scale=std::pow(10.f,float(t%7)-5.f);
            x[size_t(t)*channels+c]=float_to_half(source[size_t(t)*channels+c]*scale);
        }
        for(size_t i=0;i<w.size();++i)w[i]=float_to_half(weights[i]);
        for(size_t i=0;i<b.size();++i)b[i]=float_to_half(bias[i]);
        for(float& v:gamma)v=half_to_float(float_to_half(v));
        for(float& v:beta)v=half_to_float(float_to_half(v));
        for(int t=0;t<time;++t) {
            double mean=0,variance=0;
            for(int c=0;c<channels;++c)mean+=half_to_float(x[size_t(t)*channels+c]);
            mean/=channels;
            for(int c=0;c<channels;++c) { double v=half_to_float(x[size_t(t)*channels+c])-mean;variance+=v*v; }
            double r=1/std::sqrt(variance/channels+1e-5);
            for(int c=0;c<channels;++c)
                normalized[size_t(t)*channels+c]=half_to_float(float_to_half(float((half_to_float(x[size_t(t)*channels+c])-mean)*r*gamma[c]+beta[c])));
            for(int n=0;n<output_channels;++n) {
                float sum=0;
                for(int c=0;c<channels;++c)sum+=normalized[size_t(t)*channels+c]*half_to_float(w[size_t(c)*output_channels+n]);
                expected[size_t(t)*output_channels+n]=half_to_float(float_to_half(half_to_float(float_to_half(sum))+half_to_float(b[n])));
            }
        }
        auto p=ovc_norm_projection_program(time,channels,output_channels,gamma.data(),beta.data(),w.data(),b.data(),1e-5f);
        OvcDpuExecutor exec(device.ctx,device.domain,p);
        const uint16_t* in[]={x.data()};uint16_t* out[]={y.data()};
        int rc=exec.run_half(in,out);
        for(size_t i=0;i<y.size();++i)actual[i]=half_to_float(y[i]);
        double error=rel_l2(actual,expected);
        std::printf("resident LayerNorm projection rc=%d rel_l2=%g\n",rc,error);
        if(rc || !std::isfinite(error) || error>.008) return 18;
    }
    std::puts("PASS: RK3576 hardware plan execution");
#else
    std::puts("PASS: offline FP16 plan replay (hardware not tested)");
#endif
}
