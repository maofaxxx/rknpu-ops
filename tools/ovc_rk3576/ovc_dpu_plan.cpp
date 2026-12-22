#include "ovc_dpu_plan.h"
#include "rk_npu_half_bits.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

using rknpu2_matmul_open::bits::float_to_half;
using rknpu2_matmul_open::bits::half_to_float;

namespace {
int padded(int channels) { int a=OvcDpuProgram::dense_rows()?32:16; return (channels+a-1)/a*a; }
int row_halfs(int channels) { return padded(channels)*(OvcDpuProgram::dense_rows()?1:2); }
int tree_size(int time) { int size=1; while(size<time) size*=2; return size; }
int tree_row(int time,int size) { int result=0; for (;size>1;size/=2,time/=2) result=2*result+(time%2); return result; }
int lane(int c) { return 8 * (c / 4) + c % 4; }
uint32_t align64(uint32_t x) { return (x + 63) & ~uint32_t(63); }
void check_shape(int time, int channels) {
    if (time < 1 || time > 1024 || channels < 1 || channels > 1536)
        throw std::invalid_argument("OVC DPU shape out of range");
}
}

bool OvcDpuProgram::dense_rows() { return std::getenv("OVC_DENSE_EW")!=nullptr; }
uint32_t OvcDpuProgram::allocate(int halfs) {
    if (halfs <= 0 || uint64_t(bytes) + uint64_t(halfs) * 2 + 63 > UINT32_MAX)
        throw std::invalid_argument("OVC DPU arena exceeds address range");
    uint32_t offset = align64(bytes);
    bytes = align64(offset + uint32_t(halfs) * 2);
    return offset;
}

uint32_t OvcDpuProgram::tensor(int time, int channels) {
    check_shape(time, channels);
    return allocate(time * row_halfs(channels));
}

uint32_t OvcDpuProgram::constant_repeated(int time, int channels, const float* values) {
    const int row = row_halfs(channels);
    uint32_t offset = tensor(time, channels);
    std::vector<uint16_t> data(size_t(time) * row, 0);
    for (int t = 0; t < time; ++t)
        for (int c = 0; c < channels; ++c)
            data[size_t(t) * row + (dense_rows()?c:lane(c))] = float_to_half(values[c]);
    uint32_t blob = align64(uint32_t(constants.size()));
    constants.resize(size_t(blob) + data.size() * 2);
    std::memcpy(constants.data() + blob, data.data(), data.size() * 2);
    copies.push_back({offset, blob, uint32_t(data.size() * 2)});
    return offset;
}

uint32_t OvcDpuProgram::constant_per_time(int time, int channels, const float* values) {
    const int row = row_halfs(channels);
    uint32_t offset = tensor(time, channels);
    std::vector<uint16_t> data(size_t(time) * row, 0);
    for (int t=0;t<time;++t)
        for (int c=0;c<channels;++c) data[size_t(t)*row+(dense_rows()?c:lane(c))] = float_to_half(values[t]);
    uint32_t blob=align64(uint32_t(constants.size()));
    constants.resize(size_t(blob)+data.size()*2);
    std::memcpy(constants.data()+blob,data.data(),data.size()*2);
    copies.push_back({offset,blob,uint32_t(data.size()*2)});
    return offset;
}

void OvcDpuProgram::emit(Op op, int halfs, uint32_t a, uint32_t b, uint32_t dst) {
    if (halfs < 0 || halfs % 16) throw std::invalid_argument("invalid OVC DPU span");
    // Validated up to 1,048,576 half-elements for the OVC scan/depthwise/LUT shapes.
    int limit = 1048576;
    // Retain an override for size/geometry regression testing.
    if (const char* option = std::getenv("OVC_DPU_TILE_HALFS")) {
        long requested = std::strtol(option, nullptr, 10);
        if (requested >= 16 && requested <= 1048576 && requested % 16 == 0)
            limit = int(requested);
    }
    for (int done = 0; done < halfs;) {
        int count = std::min(limit, halfs - done);
        uint32_t shift = uint32_t(done * 2);
        if (uint64_t(a) + shift + count * 2 > bytes ||
            uint64_t(dst) + shift + count * 2 > bytes ||
            ((op == Add || op == Mul || op == Max || op == Min) && uint64_t(b) + shift + count * 2 > bytes))
            throw std::invalid_argument("OVC DPU task outside arena");
        bool scalar=op==Scale || op==AddScalar || op==MaxScalar || op==MinScalar;
        tasks.push_back({op, count, a + shift, scalar ? b : b + shift, dst + shift});
        done += count;
    }
}

void OvcDpuProgram::copy(int halfs, uint32_t a, uint32_t dst) {
    emit(Copy, halfs, a, 0, dst);
}

void OvcDpuProgram::scale(int halfs, uint32_t a, float value, uint32_t dst) {
    emit(Scale,halfs,a,float_to_half(value),dst);
}

OvcDpuProgram ovc_depthwise_program(int time, int channels, const float* weights, const float* bias) {
    check_shape(time, channels);
    if (time > 1018 || !weights || !bias) throw std::invalid_argument("invalid depthwise input");
    OvcDpuProgram p;
    const int pad = padded(channels), row = row_halfs(channels), halfs = time * row;
    const uint32_t x = p.tensor(time + 6, channels), y = p.tensor(time, channels);
    const uint32_t accum[2] = {p.tensor(time, channels), p.tensor(time, channels)};
    const uint32_t product = p.tensor(time, channels);
    p.inputs.push_back({x, time + 6, channels, pad, true});
    p.outputs.push_back({y, time, channels, pad, true});
    std::vector<float> tap_weight(channels);
    for (int tap = 0; tap < 7; ++tap) {
        for (int c = 0; c < channels; ++c) tap_weight[c] = weights[c * 7 + tap];
        const uint32_t w = p.constant_repeated(time, channels, tap_weight.data());
        const uint32_t source = x + uint32_t(tap * row * 2);
        if (tap == 0) {
            p.emit(OvcDpuProgram::Mul, halfs, source, w, accum[0]);
        } else {
            p.emit(OvcDpuProgram::Mul, halfs, source, w, product);
            p.emit(OvcDpuProgram::Add, halfs, accum[(tap - 1) % 2], product, accum[tap % 2]);
        }
    }
    const uint32_t b = p.constant_repeated(time, channels, bias);
    p.emit(OvcDpuProgram::Add, halfs, accum[0], b, y);
    return p;
}

static OvcDpuProgram ovc_tree_bidir_program(int time,int channels) {
    OvcDpuProgram p;
    const int count=tree_size(time),pad=padded(channels),row=row_halfs(channels);
    const uint32_t stride=uint32_t(row*2);
    const uint32_t a=p.tensor(count,channels),b=p.tensor(count,channels),h=p.tensor(1,channels);
    struct Level { int count; uint32_t a,f,r; };
    std::vector<Level> levels{{count,a,b,b}};
    uint32_t tmp=p.tensor(count,channels);
    // Bit-reversed order makes all left and right children contiguous.
    for (int n=count;n>1;n/=2) {
        auto prev=levels.back();
        int half=n/2,span=half*row;
        uint32_t step=uint32_t(half)*stride;
        Level next{half,p.tensor(half,channels),p.tensor(half,channels),p.tensor(half,channels)};
        p.emit(OvcDpuProgram::Mul,span,prev.a,prev.a+step,next.a);
        p.emit(OvcDpuProgram::Mul,span,prev.a+step,prev.f,tmp);
        p.emit(OvcDpuProgram::Add,span,tmp,prev.f+step,next.f);
        p.emit(OvcDpuProgram::Mul,span,prev.a,prev.r+step,tmp);
        p.emit(OvcDpuProgram::Add,span,tmp,prev.r,next.r);
        levels.push_back(next);
    }
    uint32_t f=h,r=p.tensor(1,channels);
    for (int i=int(levels.size())-2;i>=0;--i) {
        const auto level=levels[i];
        int half=level.count/2,span=half*row;
        uint32_t step=uint32_t(half)*stride;
        uint32_t nf=p.tensor(level.count,channels),nr=p.tensor(level.count,channels);
        p.copy(span,f,nf);
        p.emit(OvcDpuProgram::Mul,span,level.a,f,tmp);
        p.emit(OvcDpuProgram::Add,span,tmp,level.f,nf+step);
        p.copy(span,r,nr+step);
        p.emit(OvcDpuProgram::Mul,span,level.a+step,r,tmp);
        p.emit(OvcDpuProgram::Add,span,tmp,level.r+step,nr);
        f=nf;r=nr;
    }
    uint32_t y=p.tensor(count,channels),state=p.tensor(1,channels);
    p.emit(OvcDpuProgram::Add,count*row,f,r,y);
    uint32_t last=uint32_t(tree_row(time-1,count))*stride;
    p.emit(OvcDpuProgram::Mul,row,a+last,f+last,tmp);
    p.emit(OvcDpuProgram::Add,row,tmp,b+last,state);
    p.inputs={{a,time,channels,pad,false,3},{b,time,channels,pad,false,3},{h,1,channels,pad,false,1}};
    p.outputs={{y,time,channels,pad,false,3},{state,1,channels,pad,false,1}};
    return p;
}

OvcDpuProgram ovc_bidir_program(int time, int channels,bool chronological) {
    check_shape(time, channels);
    if (!chronological && OvcDpuProgram::dense_rows() && std::getenv("OVC_TREE_SCAN")) return ovc_tree_bidir_program(time,channels);
    OvcDpuProgram p;
    const int pad = padded(channels), row = row_halfs(channels), halfs = time * row;
    const uint32_t step_bytes = uint32_t(row * 2);
    const uint32_t a = p.tensor(time, channels), b = p.tensor(time, channels);
    const uint32_t h = p.tensor(1, channels), y = p.tensor(time, channels);
    const uint32_t aa[2] = {p.tensor(time, channels), p.tensor(time, channels)};
    const uint32_t bb[2] = {p.tensor(time, channels), p.tensor(time, channels)};
    const uint32_t tmp = p.tensor(time, channels);
    const uint32_t forward = p.tensor(time, channels), backward = p.tensor(time, channels);
    const uint32_t initial_product = p.tensor(1, channels);
    p.inputs = {{a,time,channels,pad,false}, {b,time,channels,pad,false}, {h,1,channels,pad,false}};

    // Incorporate the incoming state in the first forward affine pair. The
    // associative doubling then computes every inclusive recurrent state.
    const bool direct=std::getenv("OVC_SCAN_DIRECT")!=nullptr;
    if (!direct) p.copy(halfs, a, aa[0]);
    p.emit(OvcDpuProgram::Mul, row, a, h, initial_product);
    p.emit(OvcDpuProgram::Add, row, b, initial_product, bb[0]);
    p.copy((time - 1) * row, b + step_bytes, bb[0] + step_bytes);
    auto scan = [&](bool reverse) {
        int current = 0;
        uint32_t source_a=direct?a:aa[0];
        uint32_t source_b=direct&&reverse?b:bb[0];
        for (int step = 1; step < time; step *= 2) {
            int next = 1 - current;
            const int active = (time - step) * row, edge = step * row;
            const uint32_t shift = uint32_t(step) * step_bytes;
            uint32_t cur = reverse ? 0 : shift, prev = reverse ? shift : 0;
            uint32_t end = reverse ? uint32_t(time-step) * step_bytes : 0;
            p.copy(edge, source_a + end, aa[next] + end);
            p.copy(edge, source_b + end, bb[next] + end);
            p.emit(OvcDpuProgram::Mul, active, source_a + cur, source_a + prev, aa[next] + cur);
            p.emit(OvcDpuProgram::Mul, active, source_a + cur, source_b + prev, tmp);
            p.emit(OvcDpuProgram::Add, active, source_b + cur, tmp, bb[next] + cur);
            current = next;
            source_a=aa[current]; source_b=bb[current];
        }
        return source_b;
    };
    p.copy(halfs, scan(false), forward);
    if (!direct) {
        p.copy(halfs, a, aa[0]);
        p.copy(halfs, b, bb[0]);
    }
    p.copy(halfs, scan(true), backward);

    // Exclusive states: previous forward state plus next backward state.
    if (time == 1) {
        p.copy(row, h, y);
    } else {
        p.emit(OvcDpuProgram::Add, row, h, backward + step_bytes, y);
        p.emit(OvcDpuProgram::Add, (time - 2) * row, forward, backward + 2 * step_bytes, y + step_bytes);
        p.copy(row, forward + uint32_t(time-2) * step_bytes, y + uint32_t(time-1) * step_bytes);
    }
    p.outputs = {{y,time,channels,pad,false}, {forward+uint32_t(time-1)*step_bytes,1,channels,pad,false}};
    return p;
}

OvcDpuProgram ovc_sigmoid_program(int time, int channels) {
    check_shape(time, channels);
    OvcDpuProgram p;
    const int pad = padded(channels);
    uint32_t x = p.tensor(time, channels), y = p.tensor(time, channels);
    uint32_t scaled = p.tensor(time, channels);
    p.inputs = {{x,time,channels,pad,false}};
    p.outputs = {{y,time,channels,pad,false}};
    p.sigmoid_table = align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table + 1026 * sizeof(uint16_t));
    for (int i = 0; i < 1026; ++i) {
        double g = i < 513 ? -16384.0 + 32.0*i : 32.0*(i-513);
        auto q = uint16_t(std::clamp(std::lround(32768.0/(1.0+std::exp(-g/2000.0))), 0l, 32767l));
        std::memcpy(p.constants.data() + p.sigmoid_table + i*2, &q, 2);
    }
    p.scale(time*row_halfs(channels),x,2000.f,scaled);
    p.emit(OvcDpuProgram::Sigmoid, time*row_halfs(channels), scaled, 0, y);
    return p;
}

OvcDpuProgram ovc_softmax_program(int rows, int columns) {
    // Store the reduction dimension as contiguous time slices, so all attention
    // queries are independent lanes and every reduction uses linear DPU spans.
    check_shape(columns, rows);
    OvcDpuProgram p;
    const int pad=padded(rows), row=row_halfs(rows), halfs=columns*row;
    const uint32_t stride=uint32_t(row*2);
    const uint32_t x=p.tensor(columns,rows), y=p.tensor(columns,rows);
    const uint32_t reduce_buffer[2]={p.tensor(columns,rows),p.tensor(columns,rows)};
    const uint32_t broadcast=p.tensor(columns,rows), negative=p.tensor(columns,rows);
    const uint32_t shifted=p.tensor(columns,rows), scaled=p.tensor(columns,rows), exponent=p.tensor(columns,rows);
    p.inputs={{x,columns,rows,pad,true}};
    p.outputs={{y,columns,rows,pad,true}};
    auto reduce=[&](OvcDpuProgram::Op op,uint32_t source) {
        int count=columns, next=0;
        while (count>1) {
            int pairs=count/2;
            uint32_t dest=reduce_buffer[next];
            p.emit(op,pairs*row,source,source+uint32_t(pairs)*stride,dest);
            if (count%2) p.copy(row,source+uint32_t(count-1)*stride,dest+uint32_t(pairs)*stride);
            source=dest; count=pairs+count%2; next=1-next;
        }
        return source;
    };
    auto broadcast_row=[&](uint32_t source) {
        p.copy(row,source,broadcast);
        for (int count=1;count<columns;) {
            int chunk=std::min(count,columns-count);
            p.copy(chunk*row,broadcast,broadcast+uint32_t(count)*stride);
            count+=chunk;
        }
    };
    std::vector<float> values(rows,-1.f);
    broadcast_row(reduce(OvcDpuProgram::Max,x));
    p.scale(halfs,broadcast,-1.f,negative);
    p.emit(OvcDpuProgram::Add,halfs,x,negative,shifted);
    p.scale(halfs,shifted,1024.f,scaled);
    p.sigmoid_table=align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table+1026*2);
    for (int i=0;i<1026;++i) {
        double g=i<513 ? -16384.0+32*i : 32.0*(i-513);
        uint16_t q=uint16_t(std::clamp(std::lround(32768.0*std::exp(std::min(0.0,g/1024.0))),0l,32767l));
        std::memcpy(p.constants.data()+p.sigmoid_table+i*2,&q,2);
    }
    p.emit(OvcDpuProgram::Exp,halfs,scaled,0,exponent);
    uint32_t sum=reduce(OvcDpuProgram::Add,exponent);
    // Newton reciprocal: r <- r*(2-s*r). For max-shifted scores 1 <= s <= columns.
    // Starting at 1/columns ensures convergence without CPU normalization.
    uint32_t recip[2]={p.tensor(1,rows),p.tensor(1,rows)};
    uint32_t sr=p.tensor(1,rows), minus_sr=p.tensor(1,rows), factor=p.tensor(1,rows);
    std::fill(values.begin(),values.end(),1.0f/columns);
    uint32_t initial=p.constant_repeated(1,rows,values.data());
    std::fill(values.begin(),values.end(),2.f);
    uint32_t two=p.constant_repeated(1,rows,values.data());
    int iterations=14;
    if (std::getenv("OVC_FAST_SOFTMAX")) {
        uint32_t table=align64(uint32_t(p.constants.size()));
        p.constants.resize(table+1026*2);
        for (int i=0;i<1026;++i) {
            double g=i<513?-16384.0+32*i:32.0*(i-513);
            uint16_t q=uint16_t(std::clamp(std::lround(32768.0/std::max(1.0,g/32.0)),0l,32767l));
            std::memcpy(p.constants.data()+table+i*2,&q,2);
        }
        p.scale(row,sum,32.f,sr);
        size_t first=p.tasks.size();
        p.emit(OvcDpuProgram::ReciprocalSeed,row,sr,0,recip[0]);
        for(size_t i=first;i<p.tasks.size();++i) p.tasks[i].extra0=table;
        iterations=2;
    } else p.copy(row,initial,recip[0]);
    for (int iteration=0;iteration<iterations;++iteration) {
        int current=iteration%2,next=1-current;
        p.emit(OvcDpuProgram::Mul,row,sum,recip[current],sr);
        p.scale(row,sr,-1.f,minus_sr);
        p.emit(OvcDpuProgram::Add,row,two,minus_sr,factor);
        p.emit(OvcDpuProgram::Mul,row,recip[current],factor,recip[next]);
    }
    broadcast_row(recip[0]);
    p.emit(OvcDpuProgram::Mul,halfs,exponent,broadcast,y);
    return p;
}

OvcDpuProgram ovc_norm_program(int rows, int channels, const float* weight, const float* bias, float epsilon) {
    check_shape(channels,rows);
    if (!weight || !std::isfinite(epsilon) || epsilon<=0 || !float_to_half(epsilon))
        throw std::invalid_argument("unsupported OVC normalization parameters");
    OvcDpuProgram p;
    const int pad=padded(rows), row=row_halfs(rows), halfs=channels*row;
    const uint32_t stride=uint32_t(row*2);
    const uint32_t x=p.tensor(channels,rows), y=p.tensor(channels,rows);
    const uint32_t reduce_buffer[2]={p.tensor(channels,rows),p.tensor(channels,rows)};
    const uint32_t broadcast=p.tensor(channels,rows);
    const uint32_t scaled=p.tensor(channels,rows), squared=p.tensor(channels,rows);
    const uint32_t centered=bias ? p.tensor(channels,rows) : x;
    p.inputs={{x,channels,rows,pad,true}};
    p.outputs={{y,channels,rows,pad,true}};
    auto reduce_sum=[&](uint32_t source) {
        int count=channels,next=0;
        while (count>1) {
            int pairs=count/2;
            uint32_t dest=reduce_buffer[next];
            p.emit(OvcDpuProgram::Add,pairs*row,source,source+uint32_t(pairs)*stride,dest);
            if (count%2) p.copy(row,source+uint32_t(count-1)*stride,dest+uint32_t(pairs)*stride);
            source=dest; count=pairs+count%2; next=1-next;
        }
        return source;
    };
    auto broadcast_row=[&](uint32_t source) {
        p.copy(row,source,broadcast);
        for (int count=1;count<channels;) {
            int chunk=std::min(count,channels-count);
            p.copy(chunk*row,broadcast,broadcast+uint32_t(count)*stride);
            count+=chunk;
        }
    };
    if (bias) {
        p.scale(halfs,x,1.0f/channels,scaled);
        uint32_t mean=reduce_sum(scaled);
        // Negate the mean in a separate row before broadcasting it.
        uint32_t negative_mean=p.tensor(1,rows);
        p.scale(row,mean,-1.f,negative_mean);
        broadcast_row(negative_mean);
        p.emit(OvcDpuProgram::Add,halfs,x,broadcast,centered);
    }
    // Square x/sqrt(C) rather than x, avoiding intermediate FP16 overflow.
    p.scale(halfs,centered,1.0f/std::sqrt(float(channels)),scaled);
    p.emit(OvcDpuProgram::Mul,halfs,scaled,scaled,squared);
    uint32_t variance_low=p.tensor(1,rows),variance_high=p.tensor(1,rows),variance=p.tensor(1,rows);
    p.copy(row,reduce_sum(squared),variance_low);
    // Recover very small variances lost when individual FP16 squares underflow.
    // The clipped, 16x-scaled branch is exact for small rows and a lower bound
    // for large rows. The ordinary unscaled branch covers the large rows.
    std::vector<float> values(rows,-4.f);
    if (!bias && std::getenv("OVC_FAST_RMS")) {
        // The OVC gated RMS inputs measured on the reference stream do not
        // require the additional small-variance recovery branch.
        variance=variance_low;
    } else {
        uint32_t low=p.constant_repeated(channels,rows,values.data());
        std::fill(values.begin(),values.end(),4.f);
        uint32_t high=p.constant_repeated(channels,rows,values.data());
        uint32_t clipped=p.tensor(channels,rows);
        p.scale(halfs,centered,16.f/std::sqrt(float(channels)),scaled);
        p.emit(OvcDpuProgram::Max,halfs,scaled,low,clipped);
        p.emit(OvcDpuProgram::Min,halfs,clipped,high,scaled);
        p.emit(OvcDpuProgram::Mul,halfs,scaled,scaled,squared);
        p.scale(row,reduce_sum(squared),1.f/256.f,variance_high);
        p.emit(OvcDpuProgram::Max,row,variance_low,variance_high,variance);
    }
    uint32_t v=p.tensor(1,rows), vr=p.tensor(1,rows), vr2=p.tensor(1,rows), correction=p.tensor(1,rows), factor=p.tensor(1,rows);
    uint32_t reciprocal[2]={p.tensor(1,rows),p.tensor(1,rows)};
    std::fill(values.begin(),values.end(),epsilon);
    uint32_t eps=p.constant_repeated(1,rows,values.data());
    p.emit(OvcDpuProgram::Add,row,variance,eps,v);
    std::fill(values.begin(),values.end(),1.f/256.f);
    uint32_t initial=p.constant_repeated(1,rows,values.data());
    std::fill(values.begin(),values.end(),1.5f);
    uint32_t one_and_half=p.constant_repeated(1,rows,values.data());
    p.copy(row,initial,reciprocal[0]);
    // A single LUT supplies conservative initial guesses over scaled
    // ranges. This avoids dozens of Newton steps for epsilon-dominated rows.
    p.sigmoid_table=align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table+1026*2);
    const bool fast_seed=std::getenv("OVC_FAST_RSQRT")!=nullptr;
    const auto seed_function=[fast_seed](double u) {
        u=std::clamp(u,0.0,1.0);
        if (fast_seed) return (1.0-u*u*u*u)/(32.0*std::sqrt(u+1.0/512.0));
        return (1.0/std::sqrt(u+1.0/512.0)-1.0/std::sqrt(1.0+1.0/512.0))/32.0;
    };
    for (int i=0;i<1026;++i) {
        double g=i<513?-16384.0+32*i:32.0*(i-513);
        uint16_t q=uint16_t(std::clamp(std::lround(32768.0*seed_function(g/16384.0)),0l,32767l));
        std::memcpy(p.constants.data()+p.sigmoid_table+i*2,&q,2);
    }
    uint32_t bounded=p.tensor(1,rows), unit=p.tensor(1,rows), lut_input=p.tensor(1,rows);
    uint32_t estimate=p.tensor(1,rows), candidate=p.tensor(1,rows);
    uint32_t adjusted=p.tensor(1,rows), zero=p.tensor(1,rows);
    // The captured LUT returns one Q15 LSB at a nominal zero clamp. Remove
    // two LSBs before amplifying a seed, otherwise the saturated small-range
    // table could yield an unsafe initial estimate for a large variance.
    std::fill(values.begin(),values.end(),-2.f/32768.f);
    uint32_t lut_floor=p.constant_repeated(1,rows,values.data());
    int seed_index=0;
    const std::vector<float> ranges=fast_seed?
        std::vector<float>{1.f/16384.f,1.f/256.f,.25f,16.f,1024.f,16384.f}:
        std::vector<float>{1.f/4096.f,1.f/64.f,1.f,64.f,4096.f};
    for (float range_scale : ranges) {
        std::fill(values.begin(),values.end(),1.f/range_scale);
        uint32_t bound=p.constant_repeated(1,rows,values.data());
        p.emit(OvcDpuProgram::Min,row,v,bound,bounded);
        p.scale(row,bounded,range_scale,unit);
        p.scale(row,unit,16384.f,lut_input);
        p.emit(OvcDpuProgram::RsqrtSeed,row,lut_input,0,estimate);
        p.emit(OvcDpuProgram::Add,row,estimate,lut_floor,adjusted);
        p.emit(OvcDpuProgram::Max,row,adjusted,zero,estimate);
        p.scale(row,estimate,32.f*std::sqrt(range_scale),candidate);
        p.emit(OvcDpuProgram::Max,row,reciprocal[seed_index],candidate,reciprocal[1-seed_index]);
        seed_index=1-seed_index;
    }
    // Newton rsqrt: r*(1.5 - 0.5*v*r*r). The ordered products avoid r*r
    // overflow for the model's epsilon-dominated rows (r can exceed 256).
    int iterations=8;
    if (const char* value=std::getenv("OVC_NORM_NEWTON_STEPS"))
        iterations=std::clamp(std::atoi(value),2,8);
    for (int iteration=0;iteration<iterations;++iteration) {
        int current=(seed_index+iteration)%2,next=1-current;
        p.emit(OvcDpuProgram::Mul,row,v,reciprocal[current],vr);
        p.emit(OvcDpuProgram::Mul,row,vr,reciprocal[current],vr2);
        p.scale(row,vr2,-.5f,correction);
        p.emit(OvcDpuProgram::Add,row,one_and_half,correction,factor);
        p.emit(OvcDpuProgram::Mul,row,reciprocal[current],factor,reciprocal[next]);
    }
    broadcast_row(reciprocal[(seed_index+iterations)%2]);
    uint32_t normalized=p.tensor(channels,rows);
    p.emit(OvcDpuProgram::Mul,halfs,centered,broadcast,normalized);
    uint32_t gamma=p.constant_per_time(channels,rows,weight);
    if (bias) {
        uint32_t weighted=p.tensor(channels,rows);
        p.emit(OvcDpuProgram::Mul,halfs,normalized,gamma,weighted);
        uint32_t beta=p.constant_per_time(channels,rows,bias);
        p.emit(OvcDpuProgram::Add,halfs,weighted,beta,y);
    } else {
        p.emit(OvcDpuProgram::Mul,halfs,normalized,gamma,y);
    }
    return p;
}

OvcDpuProgram ovc_elementwise_program(int time, int channels, int kind) {
    check_shape(time,channels);
    if (kind<0 || kind>3) throw std::invalid_argument("invalid OVC elementwise kind");
    OvcDpuProgram p;
    const int pad=padded(channels), halfs=time*row_halfs(channels);
    uint32_t a=p.tensor(time,channels), b=p.tensor(time,channels), y=p.tensor(time,channels);
    p.inputs={{a,time,channels,pad,false}};
    if (kind!=3) p.inputs.push_back({b,time,channels,pad,false});
    p.outputs={{y,time,channels,pad,false}};
    if (kind==0) p.emit(OvcDpuProgram::Add,halfs,a,b,y);
    else if (kind==1) p.emit(OvcDpuProgram::Mul,halfs,a,b,y);
    else if (kind==2) {
        uint32_t neg=p.tensor(time,channels);
        p.scale(halfs,b,-1.f,neg);
        p.emit(OvcDpuProgram::Add,halfs,a,neg,y);
    } else p.emit(OvcDpuProgram::Max,halfs,a,b,y);
    return p;
}

static uint32_t pack_gemm_weight(OvcDpuProgram& p,int k,int n,const uint16_t* weight) {
    int kp=(k+31)/32*32,np=(n+15)/16*16;
    uint32_t w=p.allocate(kp*np);
    std::vector<uint16_t> packed(size_t(kp)*np,0);
    for (int c=0;c<n;++c) for (int r=0;r<k;++r) {
        size_t off=size_t(c/16)*16*kp+size_t(r/32)*32*16+size_t(c%16)*32+r%32;
        packed[off]=weight[size_t(r)*n+c];
    }
    uint32_t blob=align64(uint32_t(p.constants.size()));
    p.constants.resize(size_t(blob)+packed.size()*2);
    std::memcpy(p.constants.data()+blob,packed.data(),packed.size()*2);
    p.copies.push_back({w,blob,uint32_t(packed.size()*2)});
    return w;
}

static void emit_gemm(OvcDpuProgram& p,int m,int kp,int np,uint32_t a,uint32_t w,uint32_t y) {
    int max_m=4096/(kp/32);
    for (int start=0;start<m;start+=max_m) {
        int count=std::min(max_m,m-start);
        p.tasks.push_back({OvcDpuProgram::GemmHalf,0,a+uint32_t(start*kp*2),w,y+uint32_t(start*np*2),count,kp,np});
    }
}

OvcDpuProgram ovc_gemm_half_program(int m,int k,int n,const uint16_t* weight,const uint16_t* bias,bool residual) {
    if (m<=0 || m>1024 || k<=0 || k>1536 || n<=0 || n>1536 || !weight)
        throw std::invalid_argument("unsupported OVC FP16 GEMM shape");
    OvcDpuProgram p;
    int kp=(k+31)/32*32,np=(n+15)/16*16;
    uint32_t a=p.allocate(m*kp+2048),y=p.allocate(m*np+2048);
    uint32_t w=pack_gemm_weight(p,k,n,weight);
    p.inputs={{a,m,k,kp,false,true}};
    p.outputs={{y,m,n,np,false,true}};
    emit_gemm(p,m,kp,np,a,w,y);
    if (bias) {
        uint32_t offset=p.allocate(m*np), result=p.allocate(m*np);
        std::vector<uint16_t> repeated(size_t(m)*np,0);
        for (int row=0;row<m;++row)
            std::copy_n(bias,n,repeated.data()+size_t(row)*np);
        uint32_t blob=align64(uint32_t(p.constants.size()));
        p.constants.resize(size_t(blob)+repeated.size()*2);
        std::memcpy(p.constants.data()+blob,repeated.data(),repeated.size()*2);
        p.copies.push_back({offset,blob,uint32_t(repeated.size()*2)});
        p.emit(OvcDpuProgram::Add,m*np,y,offset,result);
        p.outputs[0].offset=result;
    }
    if (residual) {
        uint32_t r=p.allocate(m*np),result=p.allocate(m*np);
        p.inputs.push_back({r,m,n,np,false,1});
        p.emit(OvcDpuProgram::Add,m*np,p.outputs[0].offset,r,result);
        p.outputs[0].offset=result;
    }
    return p;
}

OvcDpuProgram ovc_silu_program(int time,int channels) {
    OvcDpuProgram p=ovc_sigmoid_program(time,channels);
    uint32_t x=p.inputs[0].offset,gate=p.outputs[0].offset,y=p.tensor(time,channels);
    p.emit(OvcDpuProgram::Mul,time*row_halfs(channels),x,gate,y);
    p.outputs[0].offset=y;
    return p;
}

OvcDpuProgram ovc_gated_bidir_program(int time,int channels,bool chronological) {
    OvcDpuProgram p=ovc_bidir_program(time,channels,chronological);
    auto scan=std::move(p.tasks);
    p.tasks.clear();
    const int physical=p.inputs[0].dense==3?tree_size(time):time;
    int pad=padded(channels),halfs=physical*row_halfs(channels);
    uint32_t a=p.inputs[0].offset,b=p.inputs[1].offset;
    uint32_t logits=p.tensor(physical,channels),candidate=p.tensor(physical,channels),scaled=p.tensor(physical,channels);
    uint32_t gate=p.tensor(physical,channels),negative=p.tensor(physical,channels);
    p.inputs[0].offset=logits;
    p.inputs[1].offset=candidate;
    auto table=ovc_sigmoid_program(1,1);
    p.sigmoid_table=align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table+1026*2);
    std::memcpy(p.constants.data()+p.sigmoid_table,table.constants.data()+table.sigmoid_table,1026*2);
    std::vector<float> ones(channels,1.f);
    uint32_t one=p.constant_repeated(physical,channels,ones.data());
    p.scale(halfs,logits,2000.f,scaled);
    p.emit(OvcDpuProgram::Sigmoid,halfs,scaled,0,gate);
    p.scale(halfs,gate,-1.f,negative);
    p.emit(OvcDpuProgram::Add,halfs,one,negative,a);
    p.emit(OvcDpuProgram::Mul,halfs,gate,candidate,b);
    p.tasks.insert(p.tasks.end(),scan.begin(),scan.end());
    return p;
}

OvcDpuProgram ovc_diagonal_program(int time,int channels,const float* weight,const float* bias) {
    check_shape(time,channels);
    OvcDpuProgram p;
    int pad=padded(channels),halfs=time*row_halfs(channels);
    uint32_t x=p.tensor(time,channels),scan=p.tensor(time,channels),y=p.tensor(time,channels);
    uint32_t w=p.constant_repeated(time,channels,weight),b=p.constant_repeated(time,channels,bias);
    uint32_t t0=p.tensor(time,channels),t1=p.tensor(time,channels),t2=p.tensor(time,channels);
    p.inputs={{x,time,channels,pad,false},{scan,time,channels,pad,false}};
    p.outputs={{y,time,channels,pad,false}};
    p.emit(OvcDpuProgram::Mul,halfs,x,w,t0);
    p.emit(OvcDpuProgram::Add,halfs,t0,b,t1);
    p.emit(OvcDpuProgram::Mul,halfs,t1,x,t2);
    p.emit(OvcDpuProgram::Add,halfs,scan,t2,y);
    return p;
}

OvcDpuProgram ovc_depthwise_silu_program(int time,int channels,const float* weight,const float* bias) {
    auto p=ovc_depthwise_program(time,channels,weight,bias);
    const int halfs=time*row_halfs(channels);
    uint32_t x=p.outputs[0].offset,scaled=p.tensor(time,channels),gate=p.tensor(time,channels),y=p.tensor(time,channels);
    auto table=ovc_sigmoid_program(1,1);
    p.sigmoid_table=align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table+1026*2);
    std::memcpy(p.constants.data()+p.sigmoid_table,table.constants.data()+table.sigmoid_table,1026*2);
    p.scale(halfs,x,2000.f,scaled);
    p.emit(OvcDpuProgram::Sigmoid,halfs,scaled,0,gate);
    p.emit(OvcDpuProgram::Mul,halfs,x,gate,y);
    p.outputs[0].offset=y;
    p.outputs[0].transpose=false;
    return p;
}

static uint32_t append_native_depthwise_silu(OvcDpuProgram& p,int time,int channels,uint32_t x,
                                             const float* weight,const float* bias) {
    if ((time!=141 && time!=161 && time!=481) || channels!=768 || !weight || !bias)
        throw std::invalid_argument("unvalidated native OVC depthwise shape");
    int iw=time+6,ow=(time+3)&~3,halfs=ow*channels;
    // CNA input surface stride is logical width (reg 0x1090 = Iw*4);
    // the vendor allocation has an aligned-width guard region after it.
    uint32_t conv=p.allocate(halfs),scaled=p.allocate(halfs),gate=p.allocate(halfs),y=p.allocate(halfs);
    auto constant=[&](const void* source,int count_bytes) {
        uint32_t off=p.allocate((count_bytes+1)/2);
        uint32_t blob=align64(uint32_t(p.constants.size()));
        p.constants.resize(size_t(blob)+count_bytes);
        std::memcpy(p.constants.data()+blob,source,count_bytes);
        p.copies.push_back({off,blob,uint32_t(count_bytes)});
        return off;
    };
    std::vector<uint16_t> packed(size_t(channels)*7);
    for(int c=0;c<channels;++c)for(int t=0;t<7;++t)
        packed[size_t(c/32)*32*7+t*32+c%32]=float_to_half(weight[c*7+t]);
    uint32_t w=constant(packed.data(),int(packed.size()*2));
    uint32_t b=constant(bias,channels*4);
    uint32_t zero=p.allocate(channels*2);
    const int partition=time==481?320:channels;
    for (int start=0;start<channels;start+=partition) {
        int count=std::min(partition,channels-start);
        p.tasks.push_back({OvcDpuProgram::NativeDepthwise,0,x+uint32_t(start*iw*2),w+uint32_t(start*7*2),
                           conv+uint32_t(start*ow*2),time,count,start+count==channels?1:0,b+uint32_t(start*4),zero});
    }
    auto table=ovc_sigmoid_program(1,1);
    p.sigmoid_table=align64(uint32_t(p.constants.size()));
    p.constants.resize(p.sigmoid_table+1026*2);
    std::memcpy(p.constants.data()+p.sigmoid_table,table.constants.data()+table.sigmoid_table,1026*2);
    p.scale(halfs,conv,2000.f,scaled);
    p.emit(OvcDpuProgram::Sigmoid,halfs,scaled,0,gate);
    p.emit(OvcDpuProgram::Mul,halfs,conv,gate,y);
    return y;
}

OvcDpuProgram ovc_native_depthwise_silu_program(int time,int channels,const float* weight,const float* bias) {
    OvcDpuProgram p;
    int iw=time+6,ow=(time+3)&~3;
    uint32_t x=p.allocate(((iw+3)&~3)*channels);
    uint32_t y=append_native_depthwise_silu(p,time,channels,x,weight,bias);
    p.inputs={{x,time+6,channels,iw,true,2}};
    p.outputs={{y,time,channels,ow,false,2}};
    return p;
}

OvcDpuProgram ovc_gated_diagonal_program(int time,int channels,const float* weight,const float* bias,bool chronological) {
    auto p=ovc_gated_bidir_program(time,channels,chronological);
    const int physical=p.inputs[0].dense==3?tree_size(time):time;
    int halfs=physical*row_halfs(channels);
    uint32_t x=p.inputs[1].offset,scan=p.outputs[0].offset,y=p.tensor(physical,channels);
    uint32_t w=p.constant_repeated(physical,channels,weight),b=p.constant_repeated(physical,channels,bias);
    uint32_t t0=p.tensor(physical,channels),t1=p.tensor(physical,channels),t2=p.tensor(physical,channels);
    p.emit(OvcDpuProgram::Mul,halfs,x,w,t0);
    p.emit(OvcDpuProgram::Add,halfs,t0,b,t1);
    p.emit(OvcDpuProgram::Mul,halfs,t1,x,t2);
    p.emit(OvcDpuProgram::Add,halfs,scan,t2,y);
    p.outputs[0].offset=y;
    return p;
}

OvcDpuProgram ovc_gated_norm_program(int time,int channels,const float* weight,float epsilon) {
    auto p=ovc_norm_program(time,channels,weight,nullptr,epsilon);
    const int pad=padded(time),halfs=channels*row_halfs(time);
    uint32_t normalized=p.outputs[0].offset,g=p.tensor(channels,time),scaled=p.tensor(channels,time);
    uint32_t sigmoid=p.tensor(channels,time),silu=p.tensor(channels,time),y=p.tensor(channels,time);
    p.inputs.push_back({g,channels,time,pad,true});
    auto table=ovc_sigmoid_program(1,1);
    uint32_t table_offset=align64(uint32_t(p.constants.size()));
    p.constants.resize(table_offset+1026*2);
    std::memcpy(p.constants.data()+table_offset,table.constants.data()+table.sigmoid_table,1026*2);
    p.scale(halfs,g,2000.f,scaled);
    size_t begin=p.tasks.size();
    p.emit(OvcDpuProgram::Sigmoid,halfs,scaled,0,sigmoid);
    for(size_t i=begin;i<p.tasks.size();++i)p.tasks[i].extra0=table_offset;
    p.emit(OvcDpuProgram::Mul,halfs,g,sigmoid,silu);
    p.emit(OvcDpuProgram::Mul,halfs,normalized,silu,y);
    p.outputs[0].offset=y;
    return p;
}

static uint32_t dense_constant(OvcDpuProgram& p,int count,float value) {
    uint32_t offset=p.allocate(count),blob=align64(uint32_t(p.constants.size()));
    std::vector<uint16_t> data(count,float_to_half(value));
    p.constants.resize(size_t(blob)+data.size()*2);
    std::memcpy(p.constants.data()+blob,data.data(),data.size()*2);
    p.copies.push_back({offset,blob,uint32_t(data.size()*2)});
    return offset;
}

static void dense_scalar(OvcDpuProgram& p,OvcDpuProgram::Op op,int count,uint32_t a,float value,uint32_t dest) {
    if(std::getenv("OVC_SCALAR_NORM")) {
        auto scalar=op==OvcDpuProgram::Add?OvcDpuProgram::AddScalar:
                    op==OvcDpuProgram::Min?OvcDpuProgram::MinScalar:OvcDpuProgram::MaxScalar;
        p.emit(scalar,count,a,float_to_half(value),dest);
    } else {
        p.emit(op,count,a,dense_constant(p,count,value),dest);
    }
}

// The dense reduction GEMM writes a repeated variance in 32 lanes per row.
// Keep the reciprocal in the same layout until the broadcast GEMM consumes it.
static uint32_t dense_rsqrt(OvcDpuProgram& p,int count,uint32_t variance,float epsilon) {
    uint32_t v=p.allocate(count),vr=p.allocate(count),vr2=p.allocate(count);
    uint32_t correction=p.allocate(count),factor=p.allocate(count);
    uint32_t reciprocal[2]={p.allocate(count+2048),p.allocate(count+2048)};
    dense_scalar(p,OvcDpuProgram::Add,count,variance,epsilon,v);
    p.copy(count,dense_constant(p,count,1.f/256.f),reciprocal[0]);
    uint32_t table=align64(uint32_t(p.constants.size()));
    p.constants.resize(table+1026*2);
    for (int i=0;i<1026;++i) {
        double g=i<513?-16384.0+32*i:32.0*(i-513);
        double u=std::clamp(g/16384.0,0.0,1.0);
        uint16_t q=uint16_t(std::clamp(std::lround(1024.0*(1-u*u*u*u)/std::sqrt(u+1.0/512.0)),0l,32767l));
        std::memcpy(p.constants.data()+table+i*2,&q,2);
    }
    uint32_t bounded=p.allocate(count),unit=p.allocate(count),lut_input=p.allocate(count);
    uint32_t estimate=p.allocate(count),candidate=p.allocate(count),adjusted=p.allocate(count);
    int index=0;
    for(float scale : {1.f/16384.f,1.f/256.f,.25f,16.f,1024.f,16384.f}) {
        dense_scalar(p,OvcDpuProgram::Min,count,v,1.f/scale,bounded);
        uint32_t lut_source=lut_input;
        if(scale==1.f/16384.f) lut_source=bounded;
        else if(scale<=.25f) p.scale(count,bounded,scale*16384.f,lut_input);
        else {
            p.scale(count,bounded,scale,unit);
            p.scale(count,unit,16384.f,lut_input);
        }
        size_t first=p.tasks.size();
        p.emit(OvcDpuProgram::RsqrtSeed,count,lut_source,0,estimate);
        for(size_t i=first;i<p.tasks.size();++i) p.tasks[i].extra0=table;
        dense_scalar(p,OvcDpuProgram::Add,count,estimate,-2.f/32768.f,adjusted);
        dense_scalar(p,OvcDpuProgram::Max,count,adjusted,0.f,estimate);
        p.scale(count,estimate,32.f*std::sqrt(scale),candidate);
        p.emit(OvcDpuProgram::Max,count,reciprocal[index],candidate,reciprocal[1-index]);
        index=1-index;
    }
    int iterations=4;
    if(const char* value=std::getenv("OVC_DENSE_NORM_NEWTON"))
        iterations=std::clamp(std::atoi(value),2,8);
    for(int i=0;i<iterations;++i) {
        p.emit(OvcDpuProgram::Mul,count,v,reciprocal[index],vr);
        p.emit(OvcDpuProgram::Mul,count,vr,reciprocal[index],vr2);
        p.scale(count,vr2,-.5f,correction);
        dense_scalar(p,OvcDpuProgram::Add,count,correction,1.5f,factor);
        p.emit(OvcDpuProgram::Mul,count,reciprocal[index],factor,reciprocal[1-index]);
        index=1-index;
    }
    return reciprocal[index];
}

static uint32_t dense_broadcast(OvcDpuProgram& p,int rows,int channels,uint32_t source,float scale=1.f) {
    std::vector<uint16_t> weight(size_t(32)*channels,0);
    std::fill_n(weight.data(),channels,float_to_half(scale));
    uint32_t result=p.allocate(rows*channels+2048);
    emit_gemm(p,rows,32,channels,source,pack_gemm_weight(p,32,channels,weight.data()),result);
    return result;
}

static std::vector<uint16_t> reduction_weights(int channels,float total) {
    float coefficient=total/channels;
    uint16_t nearest=float_to_half(coefficient);
    std::vector<uint16_t> values(size_t(channels)*32,nearest);
    if (!std::getenv("OVC_NORM_BALANCED") || half_to_float(nearest)==coefficient) return values;
    uint16_t low=half_to_float(nearest)<coefficient?nearest:uint16_t(nearest-1);
    uint16_t high=low+1;
    double fraction=(double(total)/channels-half_to_float(low))/(half_to_float(high)-half_to_float(low));
    for(int c=0;c<channels;++c) {
        bool use_high=std::lround((c+1)*fraction)!=std::lround(c*fraction);
        std::fill_n(values.data()+size_t(c)*32,32,use_high?high:low);
    }
    return values;
}

static uint32_t dense_normalize(OvcDpuProgram& p,int rows,int channels,uint32_t x,
                                const float* norm_weight,const float* norm_bias,float epsilon) {
    const int halfs=rows*channels, reduced=rows*32;
    uint32_t scaled=p.allocate(halfs+2048),squared=p.allocate(halfs+2048);
    if (norm_bias) {
        auto mean_weights=reduction_weights(channels,1.f);
        uint32_t mean=p.allocate(reduced+2048);
        emit_gemm(p,rows,channels,32,x,pack_gemm_weight(p,channels,32,mean_weights.data()),mean);
        uint32_t centered=p.allocate(halfs+2048);
        p.emit(OvcDpuProgram::Add,halfs,x,dense_broadcast(p,rows,channels,mean,-1.f),centered);
        x=centered;
    }
    const bool power2=std::getenv("OVC_POWER2_VARIANCE")!=nullptr;
    auto ones=reduction_weights(channels,power2?256.f:float(channels));
    uint32_t reduction_weight=pack_gemm_weight(p,channels,32,ones.data());
    uint32_t variance_low=p.allocate(reduced+2048),variance_high=p.allocate(reduced+2048),variance=p.allocate(reduced+2048);
    p.scale(halfs,x,power2?1.f/16.f:1.f/std::sqrt(float(channels)),scaled);
    p.emit(OvcDpuProgram::Mul,halfs,scaled,scaled,squared);
    emit_gemm(p,rows,channels,32,squared,reduction_weight,variance_low);
    uint32_t clipped=p.allocate(halfs);
    if(!power2) p.scale(halfs,x,16.f/std::sqrt(float(channels)),scaled);
    dense_scalar(p,OvcDpuProgram::Max,halfs,power2?x:scaled,-4.f,clipped);
    dense_scalar(p,OvcDpuProgram::Min,halfs,clipped,4.f,scaled);
    p.emit(OvcDpuProgram::Mul,halfs,scaled,scaled,squared);
    emit_gemm(p,rows,channels,32,squared,reduction_weight,variance_high);
    uint32_t variance_scaled=p.allocate(reduced);
    p.scale(reduced,variance_high,1.f/256.f,variance_scaled);
    p.emit(OvcDpuProgram::Max,reduced,variance_low,variance_scaled,variance);
    uint32_t reciprocal=dense_rsqrt(p,reduced,variance,epsilon);
    uint32_t broadcast=dense_broadcast(p,rows,channels,reciprocal);
    uint32_t normalized=p.allocate(halfs),weighted=p.allocate(halfs+2048);
    p.emit(OvcDpuProgram::Mul,halfs,x,broadcast,normalized);
    p.emit(OvcDpuProgram::Mul,halfs,normalized,p.constant_repeated(rows,channels,norm_weight),weighted);
    if (norm_bias) {
        uint32_t result=p.allocate(halfs+2048);
        p.emit(OvcDpuProgram::Add,halfs,weighted,p.constant_repeated(rows,channels,norm_bias),result);
        return result;
    }
    return weighted;
}

static uint32_t dense_project(OvcDpuProgram& p,int rows,int channels,int output_channels,uint32_t x,
                              const uint16_t* weight,const uint16_t* bias) {
    const int count=rows*output_channels;
    uint32_t projected=p.allocate(count+2048),result=p.allocate(count);
    emit_gemm(p,rows,channels,output_channels,x,pack_gemm_weight(p,channels,output_channels,weight),projected);
    std::vector<float> values(output_channels);
    for(int i=0;i<output_channels;++i) values[i]=half_to_float(bias[i]);
    p.emit(OvcDpuProgram::Add,count,projected,p.constant_repeated(rows,output_channels,values.data()),result);
    return result;
}

OvcDpuProgram ovc_recurrent_output_program(int time,int channels,int output_channels,
    const float* diagonal_weight,const float* diagonal_bias,const float* norm_weight,
    const uint16_t* projection_weight,const uint16_t* projection_bias,float epsilon,bool chronological) {
    if (!OvcDpuProgram::dense_rows() || channels%32 || output_channels%32)
        throw std::invalid_argument("recurrent output requires aligned dense channels");
    OvcDpuProgram p=ovc_gated_diagonal_program(time,channels,diagonal_weight,diagonal_bias,chronological);
    int layout=p.outputs[0].dense;
    int rows=layout==3?tree_size(time):time;
    const int halfs=rows*channels;
    uint32_t gate=p.allocate(halfs),scaled=p.allocate(halfs);
    p.inputs.push_back({gate,time,channels,channels,false,layout});
    uint32_t weighted=dense_normalize(p,rows,channels,p.outputs[0].offset,norm_weight,nullptr,epsilon);
    uint32_t sigmoid=p.allocate(halfs),silu=p.allocate(halfs),gated=p.allocate(halfs+2048);
    p.scale(halfs,gate,2000.f,scaled);
    p.emit(OvcDpuProgram::Sigmoid,halfs,scaled,0,sigmoid);
    p.emit(OvcDpuProgram::Mul,halfs,gate,sigmoid,silu);
    p.emit(OvcDpuProgram::Mul,halfs,weighted,silu,gated);
    const int output_halfs=rows*output_channels;
    uint32_t biased=dense_project(p,rows,channels,output_channels,gated,projection_weight,projection_bias);
    uint32_t residual=p.allocate(output_halfs),result=p.allocate(output_halfs);
    p.emit(OvcDpuProgram::Add,output_halfs,biased,residual,result);
    p.inputs.push_back({residual,time,output_channels,output_channels,false,layout});
    p.outputs[0]={result,time,output_channels,output_channels,false,layout};
    return p;
}

OvcDpuProgram ovc_norm_projection_program(int time,int channels,int output_channels,
    const float* norm_weight,const float* norm_bias,const uint16_t* projection_weight,
    const uint16_t* projection_bias,float epsilon) {
    if (!OvcDpuProgram::dense_rows() || channels%32 || output_channels%32)
        throw std::invalid_argument("norm projection requires aligned dense channels");
    OvcDpuProgram p;
    uint32_t x=p.allocate(time*channels+2048);
    p.inputs={{x,time,channels,channels,false,1}};
    uint32_t normalized=dense_normalize(p,time,channels,x,norm_weight,norm_bias,epsilon);
    uint32_t y=dense_project(p,time,channels,output_channels,normalized,projection_weight,projection_bias);
    p.outputs={{y,time,output_channels,output_channels,false,1}};
    return p;
}

OvcDpuProgram ovc_norm_projection_depthwise_program(int time,const float* norm_weight,
    const float* norm_bias,const uint16_t* projection_weight,const uint16_t* projection_bias,
    const float* depthwise_weight,const float* depthwise_bias,float epsilon) {
    if(!OvcDpuProgram::dense_rows() || (time!=141 && time!=161 && time!=481))
        throw std::invalid_argument("unvalidated resident projection/depthwise shape");
    constexpr int channels=192,conv_channels=768,gate_channels=384,projected_channels=1152,history=3;
    const int iw=time+6,ow=(time+3)&~3,halfs=iw*projected_channels;
    OvcDpuProgram p;
    uint32_t x=p.allocate(time*channels+2048);
    uint32_t raw=p.allocate(((iw+3)&~3)*projected_channels+2048);
    p.inputs={{x,time,channels,channels,false,1},{raw,history,conv_channels,iw,true,2}};
    uint32_t normalized=dense_normalize(p,time,channels,x,norm_weight,norm_bias,epsilon);
    uint32_t w=pack_gemm_weight(p,channels,projected_channels,projection_weight);
    p.tasks.push_back({OvcDpuProgram::GemmHalfNative8,0,normalized,w,raw+history*16,time,channels,projected_channels,uint32_t(iw)});
    // Bias is zero over the incoming history; every projected channel uses
    // the same NC1W8 surface stride as the convolution input.
    std::vector<uint16_t> bias(halfs,0);
    for(int c=0;c<projected_channels;++c)
        for(int t=history;t<history+time;++t) bias[(size_t(c/8)*iw+t)*8+c%8]=projection_bias[c];
    uint32_t bias_offset=p.allocate(halfs),blob=align64(uint32_t(p.constants.size()));
    p.constants.resize(size_t(blob)+bias.size()*2);
    std::memcpy(p.constants.data()+blob,bias.data(),bias.size()*2);
    p.copies.push_back({bias_offset,blob,uint32_t(bias.size()*2)});
    uint32_t conv_input=p.allocate(((iw+3)&~3)*projected_channels+2048);
    p.emit(OvcDpuProgram::Add,halfs,raw,bias_offset,conv_input);
    uint32_t y=append_native_depthwise_silu(p,time,conv_channels,conv_input,depthwise_weight,depthwise_bias);
    p.outputs={{y,time,conv_channels,ow,false,2},
        {conv_input+uint32_t(conv_channels*iw*2+history*16),time,gate_channels,iw,false,2},
        {conv_input+uint32_t(time*16),history,conv_channels,iw,true,2}};
    return p;
}

OvcDpuProgram ovc_full_block_program(int time,const float* norm_weight,const float* norm_bias,
    const uint16_t* input_weight,const uint16_t* input_bias,const float* depthwise_weight,
    const float* depthwise_bias,const float* diagonal_weight,const float* diagonal_bias,
    const float* gated_norm_weight,const uint16_t* output_weight,const uint16_t* output_bias,float epsilon) {
    auto p=ovc_norm_projection_depthwise_program(time,norm_weight,norm_bias,input_weight,input_bias,depthwise_weight,depthwise_bias,epsilon);
    // Chronological scan consumes the DPU's strided surface conversion directly.
    // This avoids a separate device-side bit-reversal for every channel.
    auto r=ovc_recurrent_output_program(time,384,192,diagonal_weight,diagonal_bias,gated_norm_weight,output_weight,output_bias,epsilon,true);
    uint32_t base=align64(p.bytes),blob=align64(uint32_t(p.constants.size()));
    p.bytes=base+r.bytes;
    p.constants.resize(size_t(blob)+r.constants.size());
    std::memcpy(p.constants.data()+blob,r.constants.data(),r.constants.size());
    for(auto c:r.copies)p.copies.push_back({c.offset+base,c.blob+blob,c.bytes});
    for(auto& d:r.inputs)d.offset+=base;
    for(auto& d:r.outputs)d.offset+=base;
    const auto dw=p.outputs[0],gate=p.outputs[1],history=p.outputs[2];
    auto convert=[&](uint32_t src,uint32_t dst,int width) {
        p.tasks.push_back({OvcDpuProgram::Native8ToDense,0,src,0,dst,time,384,width});
    };
    convert(dw.offset,r.inputs[0].offset,dw.padded);
    convert(dw.offset+uint32_t(384*dw.padded*2),r.inputs[1].offset,dw.padded);
    convert(gate.offset,r.inputs[3].offset,gate.padded);
    p.copy(time*192,p.inputs[0].offset,r.inputs[4].offset);
    p.inputs.push_back(r.inputs[2]);
    p.outputs={r.outputs[0],r.outputs[1],history};
    for(auto task:r.tasks) {
        task.a+=base;task.dst+=base;
        switch(task.op) {
        case OvcDpuProgram::Add:case OvcDpuProgram::Mul:case OvcDpuProgram::Min:case OvcDpuProgram::Max:
        case OvcDpuProgram::GemmHalf:case OvcDpuProgram::GemmHalfNative8:
            task.b+=base;break;
        case OvcDpuProgram::Sigmoid:case OvcDpuProgram::RsqrtSeed:case OvcDpuProgram::Exp:case OvcDpuProgram::ReciprocalSeed:
            task.extra0=blob+(task.extra0?task.extra0:r.sigmoid_table);break;
        default:break;
        }
        p.tasks.push_back(task);
    }
    return p;
}

void ovc_replay_program(const OvcDpuProgram& p, const float* const* inputs, float* const* outputs) {
    std::vector<uint16_t> arena(p.bytes / 2, 0);
    for (const auto& c : p.copies)
        std::memcpy(reinterpret_cast<uint8_t*>(arena.data()) + c.offset, p.constants.data() + c.blob, c.bytes);
    for (size_t i = 0; i < p.inputs.size(); ++i) {
        auto d = p.inputs[i];
        for (int t = 0; t < d.time; ++t)
            for (int c = 0; c < d.channels; ++c)
                arena[d.offset/2 + size_t(d.dense==3?tree_row(t,tree_size(d.time)):t)*(d.dense?1:2)*d.padded + (d.dense?c:lane(c))] = float_to_half(inputs[i][d.transpose ? c*d.time+t : t*d.channels+c]);
    }
    for (const auto& task : p.tasks) {
        auto* a = arena.data() + task.a/2;
        bool scalar=task.op==OvcDpuProgram::Scale || task.op==OvcDpuProgram::AddScalar ||
                    task.op==OvcDpuProgram::MaxScalar || task.op==OvcDpuProgram::MinScalar;
        auto* b = scalar ? nullptr : arena.data() + task.b/2;
        auto* d = arena.data() + task.dst/2;
        for (int i = 0; i < task.halfs; ++i) {
            if (task.op == OvcDpuProgram::Copy) d[i] = a[i];
            else {
                float x = half_to_float(a[i]);
                float u=std::clamp(x/16384.f,0.f,1.f);
                float value = task.op == OvcDpuProgram::Add ? x + half_to_float(b[i]) :
                    task.op == OvcDpuProgram::Mul ? x * half_to_float(b[i]) :
                    task.op == OvcDpuProgram::Scale ? x * half_to_float(uint16_t(task.b)) :
                    task.op == OvcDpuProgram::AddScalar ? x+half_to_float(uint16_t(task.b)) :
                    task.op == OvcDpuProgram::MaxScalar ? std::max(x,half_to_float(uint16_t(task.b))) :
                    task.op == OvcDpuProgram::MinScalar ? std::min(x,half_to_float(uint16_t(task.b))) :
                    task.op == OvcDpuProgram::Max ? std::max(x,half_to_float(b[i])) :
                    task.op == OvcDpuProgram::Min ? std::min(x,half_to_float(b[i])) :
                    task.op == OvcDpuProgram::Exp ? std::exp(std::clamp(x/1024.0f,-16.0f,0.0f)) :
                    task.op == OvcDpuProgram::RsqrtSeed ?
                    (std::getenv("OVC_FAST_RSQRT") ? (1.f-u*u*u*u)/(32.f*std::sqrt(u+1.f/512.f)) :
                     (1.f/std::sqrt(u+1.f/512.f)-1.f/std::sqrt(1.f+1.f/512.f))/32.f) :
                    task.op == OvcDpuProgram::ReciprocalSeed ? 1.f/std::max(1.f,x/32.f) :
                    1.0f / (1.0f + std::exp(-x/2000.0f));
                d[i] = float_to_half(value);
            }
        }
    }
    for (size_t i = 0; i < p.outputs.size(); ++i) {
        auto d = p.outputs[i];
        for (int t = 0; t < d.time; ++t)
            for (int c = 0; c < d.channels; ++c)
                outputs[i][d.transpose ? c*d.time+t : t*d.channels+c] = half_to_float(arena[d.offset/2 + size_t(d.dense==3?tree_row(t,tree_size(d.time)):t)*(d.dense?1:2)*d.padded + (d.dense?c:lane(c))]);
    }
}
