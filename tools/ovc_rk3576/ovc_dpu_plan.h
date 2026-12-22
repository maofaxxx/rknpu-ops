#pragma once

#include <cstdint>
#include <vector>

// Offsets address the FP16 arena used by MtGraphRuntime. The IO layout is
// expanded (0), dense (1), native NC1W8 (2), or bit-reversed time rows (3).
struct OvcDpuProgram {
    enum Op { Copy, Add, Mul, Max, Min, Scale, Sigmoid, Exp, RsqrtSeed, GemmHalf, NativeDepthwise, ReciprocalSeed, AddScalar, MaxScalar, MinScalar, GemmHalfNative8, Native8ToDense };
    struct Task { Op op; int halfs; uint32_t a, b, dst; int m=0,k=0,n=0; uint32_t extra0=0,extra1=0; };
    static bool dense_rows();
    struct Io { uint32_t offset; int time, channels, padded; bool transpose; int dense=dense_rows()?1:0; };
    struct Constant { uint32_t offset, blob, bytes; };
    uint32_t bytes = 8192;
    std::vector<uint8_t> constants{0};
    std::vector<Constant> copies;
    std::vector<Task> tasks;
    std::vector<Io> inputs, outputs;
    uint32_t sigmoid_table = 0;

    uint32_t allocate(int halfs);
    uint32_t tensor(int time, int channels);
    uint32_t constant_repeated(int time, int channels, const float* values);
    uint32_t constant_per_time(int time, int channels, const float* values);
    void emit(Op op, int halfs, uint32_t a, uint32_t b, uint32_t dst);
    void copy(int halfs, uint32_t a, uint32_t dst);
    void scale(int halfs, uint32_t a, float value, uint32_t dst);
};

OvcDpuProgram ovc_depthwise_program(int time, int channels, const float* weights, const float* bias);
OvcDpuProgram ovc_bidir_program(int time, int channels,bool chronological=false);
OvcDpuProgram ovc_sigmoid_program(int time, int channels);
OvcDpuProgram ovc_softmax_program(int rows, int columns);
OvcDpuProgram ovc_norm_program(int rows, int channels, const float* weight, const float* bias, float epsilon);
// kind: 0 Add, 1 Mul, 2 Sub, 3 ReLU. Binary inputs have already been broadcast
// (layout-only) by the caller to the same logical shape.
OvcDpuProgram ovc_elementwise_program(int time, int channels, int kind);
// Direct FP16 writeback GEMM, with dense logical tensors and packed B[K,N].
OvcDpuProgram ovc_gemm_half_program(int m,int k,int n,const uint16_t* weight,const uint16_t* bias=nullptr,bool residual=false);
OvcDpuProgram ovc_silu_program(int time,int channels);
OvcDpuProgram ovc_gated_bidir_program(int time,int channels,bool chronological=false);
OvcDpuProgram ovc_diagonal_program(int time,int channels,const float* weight,const float* bias);
OvcDpuProgram ovc_depthwise_silu_program(int time,int channels,const float* weight,const float* bias);
OvcDpuProgram ovc_native_depthwise_silu_program(int time,int channels,const float* weight,const float* bias);
OvcDpuProgram ovc_gated_diagonal_program(int time,int channels,const float* weight,const float* bias,bool chronological=false);
OvcDpuProgram ovc_gated_norm_program(int time,int channels,const float* weight,float epsilon);
OvcDpuProgram ovc_recurrent_output_program(int time,int channels,int output_channels,
    const float* diagonal_weight,const float* diagonal_bias,const float* norm_weight,
    const uint16_t* projection_weight,const uint16_t* projection_bias,float epsilon,bool chronological=false);
OvcDpuProgram ovc_norm_projection_program(int time,int channels,int output_channels,
    const float* norm_weight,const float* norm_bias,const uint16_t* projection_weight,
    const uint16_t* projection_bias,float epsilon);
OvcDpuProgram ovc_norm_projection_depthwise_program(int time,const float* norm_weight,
    const float* norm_bias,const uint16_t* projection_weight,const uint16_t* projection_bias,
    const float* depthwise_weight,const float* depthwise_bias,float epsilon);
OvcDpuProgram ovc_full_block_program(int time,const float* norm_weight,const float* norm_bias,
    const uint16_t* input_weight,const uint16_t* input_bias,const float* depthwise_weight,
    const float* depthwise_bias,const float* diagonal_weight,const float* diagonal_bias,
    const float* gated_norm_weight,const uint16_t* output_weight,const uint16_t* output_bias,float epsilon);

// Offline FP16 arithmetic replay of the same task plan. It does not validate
// hardware register behavior, coherency, or timing.
void ovc_replay_program(const OvcDpuProgram&, const float* const* inputs, float* const* outputs);
