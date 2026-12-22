#include "ovc_dpu_executor.h"
#include "ovc_native_dw_templates.h"

#include <stdexcept>
#include <cstdlib>
#include <string>
#include <utility>

namespace {
void checked(int rc, const char* operation) {
    if (rc) throw std::runtime_error(std::string(operation) + ": " + std::to_string(rc));
}
}

OvcDpuExecutor::OvcDpuExecutor(rk_npu_ctx* ctx, rk_npu_iommu_domain* domain, OvcDpuProgram program)
    : program_(std::move(program)) {
    checked(runtime_.init(ctx, domain), "OVC DPU init");
    checked(runtime_.alloc_arena(program_.bytes), "OVC DPU arena");
    checked(mt_builder_begin(&runtime_, program_.constants.data(), 0, 4096,
                             program_.sigmoid_table, program_.sigmoid_table), "OVC DPU builder");
    for (const auto& c : program_.copies) mt_const_copy(&runtime_, c.offset, c.blob, c.bytes);
    for (const auto& d : program_.inputs)
        checked(d.dense==2 ? mt_add_input_native8(&runtime_,d.offset,d.time,d.channels,d.padded,d.transpose) :
            d.dense ? mt_add_input_dense(&runtime_,d.offset,d.time,d.channels,d.padded,d.transpose,d.dense) :
            mt_add_input(&runtime_, d.offset, d.time, d.channels, d.padded, d.transpose), "OVC DPU input");
    for (const auto& d : program_.outputs)
        checked(d.dense==2 ? mt_add_output_native8(&runtime_,d.offset,d.time,d.channels,d.padded,d.transpose) :
            d.dense ? mt_add_output_dense(&runtime_,d.offset,d.time,d.channels,d.padded,d.transpose,d.dense) :
            mt_add_output(&runtime_, d.offset, d.time, d.channels, d.padded, d.transpose), "OVC DPU output");
    for (const auto& task : program_.tasks) {
        int rc = -1;
        if(task.op==OvcDpuProgram::Sigmoid || task.op==OvcDpuProgram::Exp || task.op==OvcDpuProgram::RsqrtSeed || task.op==OvcDpuProgram::ReciprocalSeed) {
            uint32_t table=task.extra0?task.extra0:program_.sigmoid_table;
            if(runtime_.sig_table_blob!=table) {runtime_.sig_table_blob=table;runtime_.cur_table=0;}
        }
        switch (task.op) {
        case OvcDpuProgram::Copy: rc = mt_emit_copy(&runtime_, task.halfs, task.a, task.dst); break;
        case OvcDpuProgram::Add: rc = mt_emit_ew(&runtime_, 0, task.halfs, task.a, task.b, task.dst); break;
        case OvcDpuProgram::Mul: rc = mt_emit_ew(&runtime_, 1, task.halfs, task.a, task.b, task.dst); break;
        case OvcDpuProgram::Max: rc = mt_emit_ew(&runtime_, 2, task.halfs, task.a, task.b, task.dst); break;
        case OvcDpuProgram::Min: rc = mt_emit_ew(&runtime_, 3, task.halfs, task.a, task.b, task.dst); break;
        case OvcDpuProgram::Scale: rc = mt_emit_scale(&runtime_, task.halfs, task.a, task.b, task.dst); break;
        case OvcDpuProgram::AddScalar: rc=mt_emit_scalar_ew(&runtime_,0,task.halfs,task.a,task.b,task.dst); break;
        case OvcDpuProgram::MaxScalar: rc=mt_emit_scalar_ew(&runtime_,2,task.halfs,task.a,task.b,task.dst); break;
        case OvcDpuProgram::MinScalar: rc=mt_emit_scalar_ew(&runtime_,3,task.halfs,task.a,task.b,task.dst); break;
        case OvcDpuProgram::Sigmoid: rc = mt_emit_lut(&runtime_, 0, task.halfs, task.a, task.dst); break;
        case OvcDpuProgram::Exp: rc = mt_emit_lut(&runtime_, 0, task.halfs, task.a, task.dst); break;
        case OvcDpuProgram::RsqrtSeed: rc = mt_emit_lut(&runtime_, 0, task.halfs, task.a, task.dst); break;
        case OvcDpuProgram::ReciprocalSeed: rc = mt_emit_lut(&runtime_, 0, task.halfs, task.a, task.dst); break;
        case OvcDpuProgram::GemmHalf: rc = mt_emit_gemm_half(&runtime_,task.m,task.k,task.n,task.a,task.b,task.dst); break;
        case OvcDpuProgram::GemmHalfNative8: rc=mt_emit_gemm_half_native8(&runtime_,task.m,task.k,task.n,int(task.extra0),task.a,task.b,task.dst);break;
        case OvcDpuProgram::Native8ToDense: rc=mt_emit_native8_to_dense(&runtime_,task.m,task.k,task.n,task.a,task.dst);break;
        case OvcDpuProgram::NativeDepthwise: {
            MtGraphRuntime::TaskProg native;
            const auto* body=task.m==141?kOvcDw141:task.m==161?kOvcDw161:task.k==128?kOvcDw481Tail:kOvcDw481;
            native.words.assign(body,body+139);
            for (auto& word:native.words) {
                uint32_t reg=uint32_t(word&0xffff),off=0;
                switch(reg) {
                case 0x1088:off=task.a;break;
                case 0x1110:off=task.b;break;
                case 0x4018:off=task.dst;break;
                case 0x5020:off=task.extra0;break;
                case 0x5024:off=task.extra1;break;
                default:continue;
                }
                word=(word&~(uint64_t(0xffffffffu)<<16))|(uint64_t(uint32_t(runtime_.arena_iova+off))<<16);
            }
            native.words.resize(143,0);
            native.enable_mask=0x1d;native.op_idx=1;native.kind=1;
            runtime_.tasks.push_back(std::move(native));
            if(task.n && !(task.m!=481 && std::getenv("OVC_DW_CHAIN")))
                runtime_.stage_ends.push_back(runtime_.tasks.size());
            rc=0;break;
        }
        }
        checked(rc, "OVC DPU task");
    }
    checked(mt_builder_finish(&runtime_), "OVC DPU finalize");
}

int OvcDpuExecutor::run(const float* const* inputs, float* const* outputs) {
    auto run=std::getenv("OVC_SLOW_TRANSFER")?mt_graph_run:mt_graph_run_fast;
    return run(&runtime_, runtime_.arena_ptr(), program_.constants.data(), inputs, outputs);
}
int OvcDpuExecutor::run_half(const uint16_t* const* inputs,uint16_t* const* outputs) {
    return mt_graph_run_half(&runtime_,runtime_.arena_ptr(),program_.constants.data(),inputs,outputs);
}
