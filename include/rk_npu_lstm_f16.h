/*
 * rk_npu_lstm_f16 - ONNX-style LSTM on the RK3562 open GEMM datapath
 * ==================================================================
 * The recurrent cell is decomposed into two matrix products per step:
 *
 *     gates_x[t] = X[t] @ W^T                    (one GEMM for all steps)
 *     gates_h[t] = H[t-1] @ R^T                  (one GEMM per step)
 *     gates      = gates_x + gates_h + bias
 *     i, o, f, g = sigmoid(i), sigmoid(o), sigmoid(f), tanh(c)
 *     C[t]       = f * C[t-1] + i * g
 *     H[t]       = o * tanh(C[t])
 *
 * Both projections run through rk_npu_rk3562_gemm_plan_* with resident packed
 * weights.  Gate arithmetic and the state update run on the CPU in FP32.
 *
 * Weights and inputs use the ONNX layout and gate order (i, o, f, c):
 *     W[D][4H][I] fp16, R[D][4H][H] fp16, B[D][8H] fp32 (Wb then Rb)
 * D is 1 for forward/reverse and 2 for bidirectional (direction 0 forward,
 * direction 1 reverse).  X is [S][B][I] fp16; outputs are FP32:
 *     Y[S][D][B][H], Yh[D][B][H], Yc[D][B][H]
 *
 * The workspace is not thread-safe.
 */
#ifndef RK_NPU_LSTM_F16_H
#define RK_NPU_LSTM_F16_H

#include "rk_npu_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RK_NPU_LSTM_FORWARD = 0,
    RK_NPU_LSTM_REVERSE = 1,
    RK_NPU_LSTM_BIDIRECTIONAL = 2,
} rk_npu_lstm_direction;

typedef struct {
    int seq_len;
    int batch;
    int input_size;
    int hidden_size;
    rk_npu_lstm_direction direction;
} rk_npu_lstm_f16_config;

typedef struct rk_npu_lstm_f16 rk_npu_lstm_f16;

typedef struct {
    double input_gemm_ms;
    double recurrent_gemm_ms;
    double gate_ms;
    int input_gemm_calls;
    int recurrent_gemm_calls;
} rk_npu_lstm_f16_stats;

void rk_npu_lstm_f16_reset_stats(rk_npu_lstm_f16* lstm);
void rk_npu_lstm_f16_get_stats(const rk_npu_lstm_f16* lstm, rk_npu_lstm_f16_stats* stats);

/* Build a workspace and upload/transpose the weights.  W and R are the ONNX
 * fp16 matrices; B may be NULL.  Returns NULL on invalid parameters or an NPU
 * setup failure. */
rk_npu_lstm_f16* rk_npu_lstm_f16_create(
    rk_npu_iommu_domain* domain,
    const rk_npu_lstm_f16_config* config,
    const uint16_t* W,
    const uint16_t* R,
    const float* B);

/* Run one sequence.  h0/c0 may be NULL for zero state.  Y/Yh/Yc may be NULL
 * when the caller does not need that output.  X must be non-NULL. */
int rk_npu_lstm_f16_run(
    rk_npu_lstm_f16* lstm,
    const uint16_t* X,
    const float* h0,
    const float* c0,
    float* Y,
    float* Yh,
    float* Yc);

void rk_npu_lstm_f16_free(rk_npu_lstm_f16* lstm);

#ifdef __cplusplus
}
#endif

#endif
