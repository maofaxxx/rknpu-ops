#pragma once

#include "ovc_dpu_executor.h"
#include "rk_npu_half_bits.h"
#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

// The ORT custom-op path is a staging integration. The task chain itself is
// device resident; ORT still materializes inputs and outputs at op boundaries.
namespace ovc_dpu_ort {
#ifdef OVC_GLOBAL_FP16
using TensorValue=uint16_t;
constexpr auto tensor_type=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
inline const TensorValue* data(const Ort::ConstValue& v) { return reinterpret_cast<const uint16_t*>(v.GetTensorData<Ort::Float16_t>()); }
inline TensorValue* mutable_data(Ort::UnownedValue& v) { return reinterpret_cast<uint16_t*>(v.GetTensorMutableData<Ort::Float16_t>()); }
inline std::vector<float> float_weights(const Ort::ConstValue& v) {
    const auto* p=data(v); std::vector<float> result(v.GetTensorTypeAndShapeInfo().GetElementCount());
    for (size_t i=0;i<result.size();++i) result[i]=rknpu2_matmul_open::bits::half_to_float(p[i]);
    return result;
}
inline int run(OvcDpuExecutor& r,const TensorValue* const* in,TensorValue* const* out) { return r.run_half(in,out); }
#else
using TensorValue=float;
constexpr auto tensor_type=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
inline const TensorValue* data(const Ort::ConstValue& v) { return v.GetTensorData<float>(); }
inline TensorValue* mutable_data(Ort::UnownedValue& v) { return v.GetTensorMutableData<float>(); }
inline std::vector<float> float_weights(const Ort::ConstValue& v) {
    const auto* p=data(v); return {p,p+v.GetTensorTypeAndShapeInfo().GetElementCount()};
}
inline int run(OvcDpuExecutor& r,const TensorValue* const* in,TensorValue* const* out) { return r.run(in,out); }
#endif
struct Context {
    rk_npu_ctx* ctx = rk_npu_open(nullptr);
    rk_npu_iommu_domain* domain = ctx ? rk_npu_iommu_domain_create(ctx, 0) : nullptr;
    ~Context() {
        if (domain) rk_npu_iommu_domain_free(domain);
        if (ctx) rk_npu_close(ctx);
    }
};
inline std::shared_ptr<Context> context() {
    static std::weak_ptr<Context> previous;
    if (auto p = previous.lock()) return p;
    auto p = std::make_shared<Context>();
    if (!p->domain) throw std::runtime_error("cannot open RK3576 DPU context");
    previous = p;
    return p;
}
struct Plan {
    std::shared_ptr<Context> ctx;
    OvcDpuExecutor runner;
    Plan(OvcDpuProgram program) : ctx(context()), runner(ctx->ctx, ctx->domain, std::move(program)) {}
};

inline std::shared_ptr<Plan> shared_plan(int time, int channels, bool sigmoid) {
    static std::unordered_map<uint64_t, std::weak_ptr<Plan>> cache;
    uint64_t key = (uint64_t(sigmoid) << 32) | (uint64_t(time) << 16) | uint64_t(channels);
    auto& slot = cache[key];
    if (auto p = slot.lock()) return p;
    auto p = std::make_shared<Plan>(sigmoid ? ovc_sigmoid_program(time, channels) : ovc_bidir_program(time, channels));
    slot = p;
    return p;
}

inline std::shared_ptr<Plan> shared_ew_plan(int time,int channels,int kind) {
    static std::unordered_map<uint64_t,std::weak_ptr<Plan>> cache;
    uint64_t key=(uint64_t(kind)<<32)|(uint64_t(time)<<16)|uint64_t(channels);
    auto& slot=cache[key];
    if (auto p=slot.lock()) return p;
    auto p=std::make_shared<Plan>(ovc_elementwise_program(time,channels,kind));
    slot=p;
    return p;
}

template<int kind> struct EwKernel {
    explicit EwKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0);
            auto xs=x.GetTensorTypeAndShapeInfo().GetShape();
            std::vector<int64_t> bs;
            const TensorValue* b_data=nullptr;
            if constexpr(kind!=3) {
                auto b=ctx.GetInput(1); bs=b.GetTensorTypeAndShapeInfo().GetShape();
                b_data=data(b);
            }
            size_t rank=std::max(xs.size(),bs.size());
            if(rank>8) throw std::runtime_error("DPU elementwise rank exceeds supported range");
            std::vector<int64_t> shape(rank,1), a_shape(rank,1), b_shape(rank,1);
            for (size_t i=0;i<xs.size();++i) a_shape[rank-xs.size()+i]=xs[i];
            for (size_t i=0;i<bs.size();++i) b_shape[rank-bs.size()+i]=bs[i];
            size_t total=1;
            for (size_t i=0;i<rank;++i) {
                if (a_shape[i]<=0 || b_shape[i]<=0) throw std::runtime_error("invalid DPU elementwise dimensions");
                if (a_shape[i]!=b_shape[i] && a_shape[i]!=1 && b_shape[i]!=1)
                    throw std::runtime_error("invalid DPU elementwise broadcast");
                shape[i]=std::max(a_shape[i],b_shape[i]);
                total*=size_t(shape[i]);
            }
            if (!total || total>size_t(1024)*1024) throw std::runtime_error("DPU elementwise size out of range");
            size_t last=rank?size_t(shape.back()):1;
            int channels=int(last<=1536 && total/last<=1024 ? last : std::min<size_t>(1024,total));
            int time=int((total+channels-1)/channels);
            size_t padded=size_t(time)*channels;
            auto prepare=[&](const TensorValue* src,const std::vector<int64_t>& dims,std::vector<TensorValue>& scratch) {
                if (dims==shape && padded==total) return src;
                scratch.resize(padded);
                if (dims==shape) {
                    std::copy_n(src,total,scratch.data());
                    std::fill(scratch.begin()+total,scratch.end(),0.f);
                    return static_cast<const TensorValue*>(scratch.data());
                }
                size_t source_count=1;
                for (auto dim:dims) source_count*=size_t(dim);
                if (source_count==1) {
                    std::fill_n(scratch.data(),total,*src);
                    std::fill(scratch.begin()+total,scratch.end(),0.f);
                    return static_cast<const TensorValue*>(scratch.data());
                }
                if (rank && source_count==size_t(dims.back()) && dims.back()==shape.back()) {
                    for (size_t i=0;i<total;i+=source_count) std::copy_n(src,source_count,scratch.data()+i);
                    std::fill(scratch.begin()+total,scratch.end(),0.f);
                    return static_cast<const TensorValue*>(scratch.data());
                }
                std::vector<size_t> strides(rank,1);
                for (size_t i=rank;i>1;--i) strides[i-2]=strides[i-1]*size_t(dims[i-1]);
                for (size_t i=0;i<total;++i) {
                    size_t rest=i,index=0;
                    for (size_t d=rank;d-->0;) {
                        size_t pos=rest%size_t(shape[d]); rest/=size_t(shape[d]);
                        if (dims[d]!=1) index+=pos*strides[d];
                    }
                    scratch[i]=src[index];
                }
                std::fill(scratch.begin()+total,scratch.end(),0.f);
                return static_cast<const TensorValue*>(scratch.data());
            };
            const TensorValue* in[2]={prepare(data(x),a_shape,a_scratch),nullptr};
            if constexpr(kind!=3) in[1]=prepare(b_data,b_shape,b_scratch);
            auto out=ctx.GetOutput(0,shape);
            TensorValue* dst=mutable_data(out);
            if (padded!=total) out_scratch.resize(padded);
            TensorValue* outputs[]={padded==total?dst:out_scratch.data()};
            uint64_t key=(uint64_t(time)<<16)|uint64_t(channels);
            auto& plan=plans[key];
            if (!plan) plan=shared_ew_plan(time,channels,kind);
            int rc=run(plan->runner,in,outputs);
            if (rc) throw std::runtime_error("DPU elementwise run: "+std::to_string(rc));
            if (padded!=total) std::copy_n(out_scratch.data(),total,dst);
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    std::unordered_map<uint64_t,std::shared_ptr<Plan>> plans;
    std::vector<TensorValue> a_scratch,b_scratch,out_scratch;
};

template<int kind> struct EwOp : Ort::CustomOpBase<EwOp<kind>,EwKernel<kind>,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new EwKernel<kind>(api,info); return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const { return kind==0?"OvcDpuAdd":kind==1?"OvcDpuMul":kind==2?"OvcDpuSub":"OvcDpuRelu"; }
    size_t GetInputTypeCount() const { return kind==3?1:2; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return tensor_type; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return tensor_type; }
};

enum Kind { Depthwise, Bidir, Sigmoid, Softmax, LayerNorm, RmsNorm, Silu, GatedBidir, Diagonal, DepthwiseSilu, GatedDiagonal, GatedNorm };
template<Kind kind> struct Kernel {
    explicit Kernel(const OrtApi&, const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            // Serialize shared plan execution with the direct GEMM workspace.
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto a = ctx.GetInput(0);
            auto shape = a.GetTensorTypeAndShapeInfo().GetShape();
            int time = 0, channels = 0;
            const TensorValue* in[3] = {data(a), nullptr, nullptr};
            TensorValue* out[2] = {};
            if constexpr (kind == Depthwise || kind==DepthwiseSilu) {
                auto w = ctx.GetInput(1), b = ctx.GetInput(2);
                if (shape.size() != 3 || shape[0] != 1 || shape[2] <= 6 ||
                    w.GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{shape[1],1,7} ||
                    b.GetTensorTypeAndShapeInfo().GetElementCount() != size_t(shape[1]))
                    throw std::runtime_error("unsupported DPU depthwise shape");
                channels = int(shape[1]); time = int(shape[2])-6;
                uint64_t key = (uint64_t(time)<<16) | uint64_t(channels);
                auto& plan = plans[key];
                if (!plan) {
                    auto weights=float_weights(w),bias=float_weights(b);
                    if constexpr(kind==Depthwise) plan=std::make_shared<Plan>(ovc_depthwise_program(time,channels,weights.data(),bias.data()));
                    else {
#ifdef OVC_GLOBAL_FP16
                        if ((time==141 || time==161 || time==481) && channels==768 && !std::getenv("OVC_EW_DEPTHWISE"))
                            plan=std::make_shared<Plan>(ovc_native_depthwise_silu_program(time,channels,weights.data(),bias.data()));
                        else
#endif
                            plan=std::make_shared<Plan>(ovc_depthwise_silu_program(time,channels,weights.data(),bias.data()));
                    }
                }
                auto y = ctx.GetOutput(0, kind==Depthwise ? std::vector<int64_t>{1,channels,time} : std::vector<int64_t>{1,time,channels});
                out[0] = mutable_data(y);
                int rc = run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU depthwise run: " + std::to_string(rc));
            } else if constexpr (kind == Bidir || kind==GatedBidir || kind==GatedDiagonal) {
                auto b = ctx.GetInput(1), h = ctx.GetInput(2);
                if (shape.size()!=3 || shape[0]!=1 || shape[2]!=384 ||
                    b.GetTensorTypeAndShapeInfo().GetShape()!=shape ||
                    h.GetTensorTypeAndShapeInfo().GetElementCount()!=384)
                    throw std::runtime_error("unsupported DPU bidirectional scan shape");
                time=int(shape[1]); channels=int(shape[2]);
                uint64_t key=(uint64_t(time)<<16)|uint64_t(channels);
                auto& plan=plans[key];
                if (!plan) {
                    if constexpr(kind==Bidir) plan=shared_plan(time,channels,false);
                    else if constexpr(kind==GatedDiagonal) {
                        auto weight=ctx.GetInput(3),bias=ctx.GetInput(4);
                        if(weight.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(channels) ||
                           bias.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(channels)) throw std::runtime_error("invalid gated diagonal weights");
                        auto w=float_weights(weight),b=float_weights(bias);
                        plan=std::make_shared<Plan>(ovc_gated_diagonal_program(time,channels,w.data(),b.data()));
                    } else {
                        static std::unordered_map<uint64_t,std::weak_ptr<Plan>> cache;
                        plan=cache[key].lock();
                        if (!plan) {plan=std::make_shared<Plan>(ovc_gated_bidir_program(time,channels));cache[key]=plan;}
                    }
                }
                auto y=ctx.GetOutput(0,shape), state=ctx.GetOutput(1,std::vector<int64_t>{1,384});
                in[1]=data(b); in[2]=data(h);
                out[0]=mutable_data(y); out[1]=mutable_data(state);
                int rc=run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU scan run: " + std::to_string(rc));
            } else if constexpr (kind == Sigmoid || kind==Silu) {
                if (shape.empty() || shape.back()<=0) throw std::runtime_error("unsupported DPU sigmoid shape");
                channels=int(shape.back());
                time=int(a.GetTensorTypeAndShapeInfo().GetElementCount()/size_t(channels));
                uint64_t key=(uint64_t(time)<<16)|uint64_t(channels);
                auto& plan=plans[key];
                if (!plan) {
                    if constexpr(kind==Sigmoid) plan=shared_plan(time,channels,true);
                    else {
                        static std::unordered_map<uint64_t,std::weak_ptr<Plan>> cache;
                        plan=cache[key].lock();
                        if (!plan) {plan=std::make_shared<Plan>(ovc_silu_program(time,channels));cache[key]=plan;}
                    }
                }
                auto y=ctx.GetOutput(0,shape);
                out[0]=mutable_data(y);
                int rc=run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU sigmoid run: " + std::to_string(rc));
            } else if constexpr (kind == Softmax) {
                if (shape.empty() || shape.back()<=0) throw std::runtime_error("unsupported DPU softmax shape");
                int columns=int(shape.back());
                int rows=int(a.GetTensorTypeAndShapeInfo().GetElementCount()/size_t(columns));
                uint64_t key=(uint64_t(rows)<<16)|uint64_t(columns);
                auto& plan=plans[key];
                if (!plan) plan=std::make_shared<Plan>(ovc_softmax_program(rows,columns));
                auto y=ctx.GetOutput(0,shape);
                out[0]=mutable_data(y);
                int rc=run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU softmax run: " + std::to_string(rc));
            } else if constexpr(kind==Diagonal) {
                auto scan=ctx.GetInput(1),weight=ctx.GetInput(2),bias=ctx.GetInput(3);
                if (shape.size()!=3 || shape[0]!=1 || scan.GetTensorTypeAndShapeInfo().GetShape()!=shape ||
                    weight.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(shape[2]) ||
                    bias.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(shape[2]))
                    throw std::runtime_error("unsupported DPU diagonal shape");
                time=int(shape[1]);channels=int(shape[2]);
                uint64_t key=(uint64_t(time)<<16)|uint64_t(channels);
                auto& plan=plans[key];
                if (!plan) {
                    auto w=float_weights(weight),b=float_weights(bias);
                    plan=std::make_shared<Plan>(ovc_diagonal_program(time,channels,w.data(),b.data()));
                }
                auto y=ctx.GetOutput(0,shape);in[1]=data(scan);out[0]=mutable_data(y);
                int rc=run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU diagonal run: "+std::to_string(rc));
            } else if constexpr(kind==GatedNorm) {
                auto gate=ctx.GetInput(1),weight=ctx.GetInput(2);
                if(shape.size()!=3 || shape[0]!=1 || gate.GetTensorTypeAndShapeInfo().GetShape()!=shape ||
                    weight.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(shape[2]))
                    throw std::runtime_error("unsupported DPU gated norm shape");
                time=int(shape[1]);channels=int(shape[2]);
                uint64_t key=(uint64_t(time)<<16)|uint64_t(channels);
                auto& plan=plans[key];
                if(!plan){auto w=float_weights(weight);plan=std::make_shared<Plan>(ovc_gated_norm_program(time,channels,w.data(),1e-5f));}
                auto y=ctx.GetOutput(0,shape);in[1]=data(gate);out[0]=mutable_data(y);
                int rc=run(plan->runner,in,out);
                if(rc)throw std::runtime_error("DPU gated norm run: "+std::to_string(rc));
            } else {
                if (shape.empty() || shape.back()<=0) throw std::runtime_error("unsupported DPU normalization shape");
                int norm_channels=int(shape.back());
                int rows=int(a.GetTensorTypeAndShapeInfo().GetElementCount()/size_t(norm_channels));
                auto weight=ctx.GetInput(1);
                if (weight.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(norm_channels))
                    throw std::runtime_error("invalid DPU normalization weight");
                std::vector<float> bias;
                if constexpr (kind==LayerNorm) {
                    auto bias_tensor=ctx.GetInput(2);
                    if (bias_tensor.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(norm_channels))
                        throw std::runtime_error("invalid DPU normalization bias");
                    bias=float_weights(bias_tensor);
                }
                uint64_t key=(uint64_t(rows)<<16)|uint64_t(norm_channels);
                auto& plan=plans[key];
                if (!plan) {
                    auto weights=float_weights(weight);
                    plan=std::make_shared<Plan>(ovc_norm_program(rows,norm_channels,
                        weights.data(),bias.empty()?nullptr:bias.data(),1e-5f));
                }
                auto y=ctx.GetOutput(0,shape); out[0]=mutable_data(y);
                int rc=run(plan->runner,in,out);
                if (rc) throw std::runtime_error("DPU normalization run: " + std::to_string(rc));
            }
            return nullptr;
        } catch (const std::exception& error) {
            return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,error.what());
        }
    }
    std::unordered_map<uint64_t,std::shared_ptr<Plan>> plans;
};

template<Kind kind> struct Op : Ort::CustomOpBase<Op<kind>, Kernel<kind>, true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new Kernel<kind>(api,info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {
        return kind==Depthwise ? "OvcDpuDepthwise" : kind==Bidir ? "OvcDpuBidirScan" :
            kind==Sigmoid ? "OvcDpuSigmoid" : kind==Softmax ? "OvcDpuSoftmax" :
            kind==LayerNorm ? "OvcDpuLayerNorm" : kind==RmsNorm ? "OvcDpuRmsNorm" :
            kind==Silu ? "OvcDpuSilu" : kind==GatedBidir ? "OvcDpuGatedBidir" :
            kind==Diagonal ? "OvcDpuDiagonal" : kind==DepthwiseSilu ? "OvcDpuDepthwiseSilu" :
            kind==GatedDiagonal ? "OvcDpuGatedDiagonal" : "OvcDpuGatedNorm";
    }
    size_t GetInputTypeCount() const { return kind==Sigmoid || kind==Softmax || kind==Silu ? 1 :
        kind==RmsNorm ? 2 : kind==Diagonal ? 4 : kind==GatedDiagonal ? 5 : 3; }
    size_t GetOutputTypeCount() const { return kind==Bidir || kind==GatedBidir || kind==GatedDiagonal ? 2 : 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return tensor_type; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return tensor_type; }
};
#ifdef OVC_GLOBAL_FP16
struct FullBlockKernel {
    explicit FullBlockKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0),nw=ctx.GetInput(1),nb=ctx.GetInput(2),iw=ctx.GetInput(3),ib=ctx.GetInput(4);
            auto history=ctx.GetInput(5),dw=ctx.GetInput(6),db=ctx.GetInput(7),hidden=ctx.GetInput(8);
            auto diagw=ctx.GetInput(9),diagb=ctx.GetInput(10),gn=ctx.GetInput(11),ow=ctx.GetInput(12),ob=ctx.GetInput(13);
            auto shape=x.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3 || shape[0]!=1 || shape[2]!=192 ||
                history.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{1,768,3} ||
                hidden.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                iw.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{192,1152} ||
                ib.GetTensorTypeAndShapeInfo().GetElementCount()!=1152 ||
                nw.GetTensorTypeAndShapeInfo().GetElementCount()!=192 || nb.GetTensorTypeAndShapeInfo().GetElementCount()!=192 ||
                dw.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{768,1,7} || db.GetTensorTypeAndShapeInfo().GetElementCount()!=768 ||
                diagw.GetTensorTypeAndShapeInfo().GetElementCount()!=384 || diagb.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                gn.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                ow.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{384,192} || ob.GetTensorTypeAndShapeInfo().GetElementCount()!=192)
                throw std::runtime_error("invalid resident full block shape");
            int time=int(shape[1]);
            auto& plan=plans[time];
            if(!plan) {
                auto gamma=float_weights(nw),beta=float_weights(nb),convw=float_weights(dw),convb=float_weights(db);
                auto diagonal=float_weights(diagw),diagonal_bias=float_weights(diagb),gated_norm=float_weights(gn);
                plan=std::make_shared<Plan>(ovc_full_block_program(time,gamma.data(),beta.data(),data(iw),data(ib),convw.data(),convb.data(),diagonal.data(),diagonal_bias.data(),gated_norm.data(),data(ow),data(ob),1e-5f));
            }
            auto y=ctx.GetOutput(0,shape),next_hidden=ctx.GetOutput(1,std::vector<int64_t>{1,384});
            auto next_conv=ctx.GetOutput(2,std::vector<int64_t>{1,768,3});
            const uint16_t* in[]={data(x),data(history),data(hidden)};
            uint16_t* out[]={mutable_data(y),mutable_data(next_hidden),mutable_data(next_conv)};
            int rc=plan->runner.run_half(in,out);
            if(rc)throw std::runtime_error("resident full block: "+std::to_string(rc));
            return nullptr;
        } catch(const std::exception& e) {return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
    std::unordered_map<int,std::shared_ptr<Plan>> plans;
};
struct FullBlockOp : Ort::CustomOpBase<FullBlockOp,FullBlockKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new FullBlockKernel(api,info);return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {return "OvcDpuFullBlock";}
    size_t GetInputTypeCount() const {return 14;}
    size_t GetOutputTypeCount() const {return 3;}
    ONNXTensorElementDataType GetInputType(size_t) const {return tensor_type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return tensor_type;}
};
struct NormProjectionDepthwiseKernel {
    explicit NormProjectionDepthwiseKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0),nw=ctx.GetInput(1),nb=ctx.GetInput(2),pw=ctx.GetInput(3),pb=ctx.GetInput(4);
            auto history=ctx.GetInput(5),dw=ctx.GetInput(6),db=ctx.GetInput(7);
            auto shape=x.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3 || shape[0]!=1 || shape[2]!=192 ||
                history.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{1,768,3} ||
                pw.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{192,1152} ||
                pb.GetTensorTypeAndShapeInfo().GetElementCount()!=1152 ||
                nw.GetTensorTypeAndShapeInfo().GetElementCount()!=192 || nb.GetTensorTypeAndShapeInfo().GetElementCount()!=192 ||
                dw.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{768,1,7} ||
                db.GetTensorTypeAndShapeInfo().GetElementCount()!=768)
                throw std::runtime_error("invalid resident projection/depthwise shape");
            int time=int(shape[1]);
            auto& plan=plans[time];
            if(!plan) {
                auto gamma=float_weights(nw),beta=float_weights(nb),weight=float_weights(dw),bias=float_weights(db);
                plan=std::make_shared<Plan>(ovc_norm_projection_depthwise_program(time,gamma.data(),beta.data(),data(pw),data(pb),weight.data(),bias.data(),1e-5f));
            }
            auto y=ctx.GetOutput(0,std::vector<int64_t>{1,time,768});
            auto gate=ctx.GetOutput(1,std::vector<int64_t>{1,time,384});
            auto next=ctx.GetOutput(2,std::vector<int64_t>{1,768,3});
            const uint16_t* in[]={data(x),data(history)};
            uint16_t* out[]={mutable_data(y),mutable_data(gate),mutable_data(next)};
            int rc=plan->runner.run_half(in,out);
            if(rc)throw std::runtime_error("resident projection/depthwise: "+std::to_string(rc));
            return nullptr;
        } catch(const std::exception& e) {return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
    std::unordered_map<int,std::shared_ptr<Plan>> plans;
};
struct NormProjectionDepthwiseOp : Ort::CustomOpBase<NormProjectionDepthwiseOp,NormProjectionDepthwiseKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new NormProjectionDepthwiseKernel(api,info);return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {return "OvcDpuNormProjectionDepthwise";}
    size_t GetInputTypeCount() const {return 8;}
    size_t GetOutputTypeCount() const {return 3;}
    ONNXTensorElementDataType GetInputType(size_t) const {return tensor_type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return tensor_type;}
};
struct NormProjectionKernel {
    explicit NormProjectionKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0),nw=ctx.GetInput(1),nb=ctx.GetInput(2),pw=ctx.GetInput(3),pb=ctx.GetInput(4);
            auto shape=x.GetTensorTypeAndShapeInfo().GetShape(),wshape=pw.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3 || shape[0]!=1 || wshape.size()!=2 || wshape[0]!=shape[2] ||
                nw.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(shape[2]) ||
                nb.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(shape[2]) ||
                pb.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(wshape[1]))
                throw std::runtime_error("invalid normalization projection shape");
            int time=int(shape[1]),channels=int(shape[2]),output_channels=int(wshape[1]);
            uint64_t key=(uint64_t(time)<<32)|(uint64_t(channels)<<16)|uint64_t(output_channels);
            auto& plan=plans[key];
            if(!plan) {
                auto weight=float_weights(nw),bias=float_weights(nb);
                plan=std::make_shared<Plan>(ovc_norm_projection_program(time,channels,output_channels,weight.data(),bias.data(),data(pw),data(pb),1e-5f));
            }
            shape[2]=output_channels;
            auto y=ctx.GetOutput(0,shape);
            const uint16_t* in[]={data(x)};
            uint16_t* out[]={mutable_data(y)};
            int rc=plan->runner.run_half(in,out);
            if(rc) throw std::runtime_error("normalization projection: "+std::to_string(rc));
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    std::unordered_map<uint64_t,std::shared_ptr<Plan>> plans;
};
struct NormProjectionOp : Ort::CustomOpBase<NormProjectionOp,NormProjectionKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new NormProjectionKernel(api,info);return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {return "OvcDpuNormProjection";}
    size_t GetInputTypeCount() const {return 5;}
    size_t GetOutputTypeCount() const {return 1;}
    ONNXTensorElementDataType GetInputType(size_t) const {return tensor_type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return tensor_type;}
};
struct RecurrentOutputKernel {
    explicit RecurrentOutputKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto logits=ctx.GetInput(0),candidate=ctx.GetInput(1),hidden=ctx.GetInput(2);
            auto dw=ctx.GetInput(3),db=ctx.GetInput(4),gate=ctx.GetInput(5),nw=ctx.GetInput(6);
            auto pw=ctx.GetInput(7),pb=ctx.GetInput(8),residual=ctx.GetInput(9);
            auto shape=logits.GetTensorTypeAndShapeInfo().GetShape();
            auto output_shape=residual.GetTensorTypeAndShapeInfo().GetShape();
            if(shape.size()!=3 || shape[0]!=1 || shape[2]!=384 || output_shape.size()!=3 ||
                output_shape[0]!=1 || output_shape[1]!=shape[1] || output_shape[2]!=192 ||
                candidate.GetTensorTypeAndShapeInfo().GetShape()!=shape || gate.GetTensorTypeAndShapeInfo().GetShape()!=shape ||
                hidden.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                dw.GetTensorTypeAndShapeInfo().GetElementCount()!=384 || db.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                nw.GetTensorTypeAndShapeInfo().GetElementCount()!=384 ||
                pw.GetTensorTypeAndShapeInfo().GetShape()!=std::vector<int64_t>{384,192} ||
                pb.GetTensorTypeAndShapeInfo().GetElementCount()!=192)
                throw std::runtime_error("invalid recurrent output block shape");
            int time=int(shape[1]);
            auto& plan=plans[time];
            if(!plan) {
                auto w=float_weights(dw),b=float_weights(db),norm=float_weights(nw);
                plan=std::make_shared<Plan>(ovc_recurrent_output_program(time,384,192,w.data(),b.data(),norm.data(),data(pw),data(pb),1e-5f));
            }
            auto y=ctx.GetOutput(0,output_shape),state=ctx.GetOutput(1,std::vector<int64_t>{1,384});
            const uint16_t* in[]={data(logits),data(candidate),data(hidden),data(gate),data(residual)};
            uint16_t* out[]={mutable_data(y),mutable_data(state)};
            int rc=plan->runner.run_half(in,out);
            if(rc) throw std::runtime_error("recurrent output block: "+std::to_string(rc));
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    std::unordered_map<int,std::shared_ptr<Plan>> plans;
};
struct RecurrentOutputOp : Ort::CustomOpBase<RecurrentOutputOp,RecurrentOutputKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new RecurrentOutputKernel(api,info);return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {return "OvcDpuRecurrentOutput";}
    size_t GetInputTypeCount() const {return 10;}
    size_t GetOutputTypeCount() const {return 2;}
    ONNXTensorElementDataType GetInputType(size_t) const {return tensor_type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return tensor_type;}
};
struct HalfMatMulKernel {
    explicit HalfMatMulKernel(const OrtApi&,const OrtKernelInfo* info,bool fused=false,bool residual=false)
        : fused_bias(fused), fused_residual(residual), constant_weight(fused) {
        if (!fused) {
            try { constant_weight=Ort::ConstKernelInfo(info).GetAttribute<int64_t>("constant_b")!=0; }
            catch(const Ort::Exception&) { constant_weight=false; }
        }
    }
    bool fused_bias;
    bool fused_residual;
    bool constant_weight;
    struct Cached {
        std::vector<uint16_t> weights,bias;
        std::shared_ptr<Plan> plan;
    };
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            std::lock_guard<std::mutex> lock(npu_mutex);
            Ort::KernelContext ctx(raw);
            auto a=ctx.GetInput(0),b=ctx.GetInput(1);
            auto as=a.GetTensorTypeAndShapeInfo().GetShape(),bs=b.GetTensorTypeAndShapeInfo().GetShape();
            if (as.size()<2 || bs.size()<2) throw std::runtime_error("invalid FP16 GEMM rank");
            int m=int(as[as.size()-2]),k=int(as.back()),n=int(bs.back());
            if (m<=0 || k<=0 || n<=0 || bs[bs.size()-2]!=k) throw std::runtime_error("invalid FP16 GEMM shape");
            size_t batches=1;
            for (size_t i=0;i+2<as.size();++i) batches*=size_t(as[i]);
            if (bs.size()!=2 && (as.size()!=bs.size() || !std::equal(as.begin(),as.end()-2,bs.begin())))
                throw std::runtime_error("unsupported FP16 GEMM batch broadcast");
            auto shape=as; shape.back()=n;
            auto y=ctx.GetOutput(0,shape);
            const uint16_t* aa=data(a); const uint16_t* bb=data(b); uint16_t* yy=mutable_data(y);
            const uint16_t* bias=nullptr;
            if (fused_bias) {
                auto tensor=ctx.GetInput(2);
                if (tensor.GetTensorTypeAndShapeInfo().GetElementCount()!=size_t(n))
                    throw std::runtime_error("invalid fused GEMM bias");
                bias=data(tensor);
            }
            const uint16_t* residual=nullptr;
            if (fused_residual) {
                auto tensor=ctx.GetInput(3);
                if(tensor.GetTensorTypeAndShapeInfo().GetShape()!=shape)
                    throw std::runtime_error("invalid fused GEMM residual shape");
                residual=data(tensor);
            }
            uint64_t key=(uint64_t(m)<<32)|(uint64_t(k)<<16)|uint64_t(n);
            auto& entries=cache[key];
            size_t weight_batches=bs.size()==2?1:batches;
            if (entries.size()<weight_batches) entries.resize(weight_batches);
            for (size_t batch=0;batch<batches;++batch) {
                size_t j=bs.size()==2?0:batch;
                const uint16_t* weight=bb+j*size_t(k)*n;
                auto& cached=entries[j];
                if (!cached.plan || (!constant_weight &&
                    (!std::equal(cached.weights.begin(),cached.weights.end(),weight) ||
                    (bias && !std::equal(cached.bias.begin(),cached.bias.end(),bias))))) {
                    cached.plan.reset();
                    if (!constant_weight) {
                        cached.weights.assign(weight,weight+size_t(k)*n);
                        if (bias) cached.bias.assign(bias,bias+n);
                    }
                    cached.plan=std::make_shared<Plan>(ovc_gemm_half_program(m,k,n,weight,bias,fused_residual));
                }
                const uint16_t* in[]={aa+batch*size_t(m)*k,residual?residual+batch*size_t(m)*n:nullptr};
                uint16_t* out[]={yy+batch*size_t(m)*n};
                int rc=cached.plan->runner.run_half(in,out);
                if (rc) throw std::runtime_error("FP16 writeback GEMM: "+std::to_string(rc));
            }
            return nullptr;
        } catch(const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    std::unordered_map<uint64_t,std::vector<Cached>> cache;
};
template<bool bias=false,bool residual=false>
struct HalfMatMulOp : Ort::CustomOpBase<HalfMatMulOp<bias,residual>,HalfMatMulKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try { *kernel=new HalfMatMulKernel(api,info,bias,residual);return nullptr; }
        catch(const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what()); }
    }
    const char* GetName() const {return residual?"OvcHalfMatMulBiasResidual":bias?"OvcHalfMatMulBias":"OvcHalfMatMul";}
    size_t GetInputTypeCount() const {return residual?4:bias?3:2;}
    size_t GetOutputTypeCount() const {return 1;}
    ONNXTensorElementDataType GetInputType(size_t) const {return tensor_type;}
    ONNXTensorElementDataType GetOutputType(size_t) const {return tensor_type;}
};
struct HalfPadKernel {
    explicit HalfPadKernel(const OrtApi&,const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x=ctx.GetInput(0),pads_tensor=ctx.GetInput(1);
            auto shape=x.GetTensorTypeAndShapeInfo().GetShape();
            const size_t rank=shape.size();
            if (!rank || pads_tensor.GetTensorTypeAndShapeInfo().GetElementCount()!=2*rank)
                throw std::runtime_error("invalid FP16 pad shape");
            const int64_t* pads=pads_tensor.GetTensorData<int64_t>();
            std::vector<int64_t> out_shape(rank);
            size_t out_count=1,in_count=1;
            bool last_only=true;
            for (size_t i=0;i<rank;++i) {
                out_shape[i]=shape[i]+pads[i]+pads[i+rank];
                if(out_shape[i]<0) throw std::runtime_error("invalid FP16 padding extent");
                out_count*=size_t(out_shape[i]);in_count*=size_t(shape[i]);
                if(i+1<rank && (pads[i]||pads[i+rank])) last_only=false;
            }
            auto out=ctx.GetOutput(0,out_shape);
            const uint16_t* src=data(x);uint16_t* dst=mutable_data(out);
            std::fill_n(dst,out_count,uint16_t(0));
            if (!out_count || !in_count) return nullptr;
            if (last_only) {
                int64_t src_begin=std::max<int64_t>(0,-pads[rank-1]);
                int64_t dst_begin=std::max<int64_t>(0,pads[rank-1]);
                int64_t count=std::min(shape.back()-src_begin,out_shape.back()-dst_begin);
                if(count>0) for(size_t r=0;r<in_count/size_t(shape.back());++r)
                    std::copy_n(src+r*size_t(shape.back())+src_begin,size_t(count),dst+r*size_t(out_shape.back())+dst_begin);
            } else {
                std::vector<size_t> stride(rank,1);
                for(size_t i=rank;i>1;--i)stride[i-2]=stride[i-1]*size_t(out_shape[i-1]);
                for(size_t i=0;i<in_count;++i) {
                    size_t rest=i,off=0;bool inside=true;
                    for(size_t d=rank;d-->0;) {
                        int64_t pos=int64_t(rest%size_t(shape[d]))+pads[d];rest/=size_t(shape[d]);
                        if(pos<0||pos>=out_shape[d]){inside=false;break;}
                        off+=size_t(pos)*stride[d];
                    }
                    if(inside)dst[off]=src[i];
                }
            }
            return nullptr;
        } catch(const std::exception& e) {return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
};
struct HalfPadOp : Ort::CustomOpBase<HalfPadOp,HalfPadKernel,true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api,const OrtKernelInfo* info,void** kernel) const noexcept {
        try{*kernel=new HalfPadKernel(api,info);return nullptr;}
        catch(const std::exception& e){return api.CreateStatus(ORT_RUNTIME_EXCEPTION,e.what());}
    }
    const char* GetName() const{return "OvcHalfPad";}
    size_t GetInputTypeCount()const{return 2;}
    size_t GetOutputTypeCount()const{return 1;}
    ONNXTensorElementDataType GetInputType(size_t i)const{return i==0?tensor_type:ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;}
    ONNXTensorElementDataType GetOutputType(size_t)const{return tensor_type;}
};
#endif
inline void register_ops(Ort::CustomOpDomain& domain) {
    static Op<Depthwise> depthwise;
    static Op<Bidir> bidir;
    static Op<Sigmoid> sigmoid;
    static Op<Softmax> softmax;
    static Op<LayerNorm> layernorm;
    static Op<RmsNorm> rmsnorm;
    static Op<Silu> silu;
    static Op<GatedBidir> gated;
    static Op<Diagonal> diagonal;
    static Op<DepthwiseSilu> depthwise_silu;
    static Op<GatedDiagonal> gated_diagonal;
    static Op<GatedNorm> gated_norm;
    static EwOp<0> add;
    static EwOp<1> mul;
    static EwOp<2> sub;
    static EwOp<3> relu;
    domain.Add(&depthwise); domain.Add(&bidir); domain.Add(&sigmoid); domain.Add(&softmax);
    domain.Add(&layernorm); domain.Add(&rmsnorm);
    domain.Add(&silu);domain.Add(&gated);domain.Add(&diagonal);
    domain.Add(&depthwise_silu);
    domain.Add(&gated_diagonal);domain.Add(&gated_norm);
    domain.Add(&add); domain.Add(&mul); domain.Add(&sub); domain.Add(&relu);
#ifdef OVC_GLOBAL_FP16
    static HalfMatMulOp<> half_matmul;
    static HalfMatMulOp<true> half_matmul_bias;
    static HalfMatMulOp<true,true> half_matmul_residual;
    static RecurrentOutputOp recurrent_output;
    static NormProjectionOp norm_projection;
    static NormProjectionDepthwiseOp norm_projection_depthwise;
    static FullBlockOp full_block;
    static HalfPadOp half_pad;
    domain.Add(&half_matmul);
    domain.Add(&half_matmul_bias);
    domain.Add(&half_matmul_residual);
    domain.Add(&recurrent_output);
    domain.Add(&norm_projection);
    domain.Add(&norm_projection_depthwise);
    domain.Add(&full_block);
    domain.Add(&half_pad);
#endif
}
}
