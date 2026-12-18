/* Quick RKNN graph benchmark/correctness harness for
 * multi_target_0807_complex_ep100_ema_lstm_only.onnx (FP16 non-quantized).
 * Not part of the CMake build: compile on the board with the vendor header and
 * runtime, e.g.
 *   g++ -O2 -x c++ tools/rknn_bench_multi_target.cpp -o rknn_bench_mt \
 *       -I<rknn_api.h dir> -L/usr/lib64 -lrknnrt -lm
 * Usage: rknn_bench_mt model.rknn multi_target_inputs.bin multi_target_refs.bin [iters] */
#include "rknn_api.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static unsigned char* load_file(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char* buf = (unsigned char*)malloc(sz ? (size_t)sz : 1);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int cmp(const char* name, const float* got, const float* ref, int n) {
    double se = 0.0, sr = 0.0;
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        double d = (double)got[i] - ref[i];
        if (d < 0) d = -d;
        if (d > max_abs) max_abs = (float)d;
        se += d * d;
        sr += (double)ref[i] * ref[i];
    }
    printf("  %-7s max_abs=%.6g rms=%.6g rel_l2=%.6g\n", name, max_abs,
           sqrt(se / n), sr > 0 ? sqrt(se / sr) : sqrt(se));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.rknn inputs.bin refs.bin [iters]\n", argv[0]);
        return 2;
    }
    const int iters = argc > 4 ? atoi(argv[4]) : 20;
    const int in_elems[] = {9216, 6400, 6400, 6400, 6400};
    const int out_elems[] = {24576, 6400, 6400, 6400, 6400};
    const char* out_names[] = {"output", "hn_1", "cn_1", "hn_2", "cn_2"};

    size_t model_size = 0, in_size = 0, ref_size = 0;
    unsigned char* model = load_file(argv[1], &model_size);
    unsigned char* inputs_raw = load_file(argv[2], &in_size);
    unsigned char* refs_raw = load_file(argv[3], &ref_size);
    if (!model || !inputs_raw || !refs_raw) return 2;
    if (in_size != 139264 || ref_size != 200704) {
        fprintf(stderr, "unexpected bundle sizes\n");
        return 2;
    }

    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, model, (uint32_t)model_size, 0, NULL);
    printf("rknn_init ret=%d\n", ret);
    if (ret != RKNN_SUCC) return 3;
    rknn_input_output_num io{};
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
    printf("io query=%d in=%u out=%u\n", ret, io.n_input, io.n_output);
    if (ret || io.n_input != 5 || io.n_output != 5) return 3;

    rknn_tensor_attr in_attrs[5]{}, out_attrs[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        in_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(in_attrs[i]));
        out_attrs[i].index = i;
        rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(out_attrs[i]));
        printf("in[%u] %s type=%d fmt=%d n_elems=%u size=%u | out[%u] %s type=%d fmt=%d n_elems=%u\n",
               i, in_attrs[i].name, in_attrs[i].type, in_attrs[i].fmt,
               in_attrs[i].n_elems, in_attrs[i].size, i, out_attrs[i].name,
               out_attrs[i].type, out_attrs[i].fmt, out_attrs[i].n_elems);
    }

    /* input0 is NCHW in ONNX; RKNN's model input is NHWC [1,1536,1,6]. */
    float* nhwc = (float*)malloc(9216 * sizeof(float));
    const float* in_base = (const float*)inputs_raw;
    for (int t = 0; t < 1536; ++t)
        for (int c = 0; c < 6; ++c) nhwc[t * 6 + c] = in_base[c * 1536 + t];

    rknn_input inputs[5]{};
    size_t off = 0;
    for (int i = 0; i < 5; ++i) {
        inputs[i].index = i;
        inputs[i].type = RKNN_TENSOR_FLOAT32;
        inputs[i].size = (uint32_t)(in_elems[i] * 4);
        inputs[i].pass_through = 0;
        if (i == 0) {
            inputs[i].fmt = RKNN_TENSOR_NHWC;
            inputs[i].buf = nhwc;
        } else {
            inputs[i].fmt = RKNN_TENSOR_NCHW;
            inputs[i].buf = (void*)(in_base + off);
        }
        off += (size_t)in_elems[i];
    }
    ret = rknn_inputs_set(ctx, 5, inputs);
    printf("rknn_inputs_set ret=%d\n", ret);
    if (ret != RKNN_SUCC) return 4;

    for (int i = 0; i < 3; ++i) ret |= rknn_run(ctx, NULL);
    if (ret != RKNN_SUCC) { printf("warmup run failed %d\n", ret); return 5; }

    rknn_output outputs[5]{};
    for (int i = 0; i < 5; ++i) {
        outputs[i].index = i;
        outputs[i].want_float = 1;
    }
    ret = rknn_outputs_get(ctx, 5, outputs, NULL);
    printf("outputs_get ret=%d\n", ret);
    if (ret == RKNN_SUCC) {
        const float* ref = (const float*)refs_raw;
        size_t roff = 0;
        for (int i = 0; i < 5; ++i) {
            if (outputs[i].size != (uint32_t)(out_elems[i] * 4)) {
                printf("WARN out[%d] size %u expect %d\n", i, outputs[i].size, out_elems[i] * 4);
                break;
            }
            cmp(out_names[i], (const float*)outputs[i].buf, ref + roff, out_elems[i]);
            roff += (size_t)out_elems[i];
        }
        rknn_outputs_release(ctx, 5, outputs);
    }

    double times[64];
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        ret = rknn_run(ctx, NULL);
        times[i] = now_ms() - t0;
        if (ret != RKNN_SUCC) { printf("run %d failed %d\n", i, ret); return 6; }
    }
    double e2e[64];
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        ret = rknn_run(ctx, NULL);
        int gr = rknn_outputs_get(ctx, 5, outputs, NULL);
        if (!gr) rknn_outputs_release(ctx, 5, outputs);
        e2e[i] = now_ms() - t0;
        if (ret != RKNN_SUCC || gr != RKNN_SUCC) { printf("e2e %d failed\n", i); return 7; }
    }
    for (int pass = 0; pass < 2; ++pass) {
        double* arr = pass ? e2e : times;
        for (int i = 0; i < iters; ++i)
            for (int j = i + 1; j < iters; ++j)
                if (arr[j] < arr[i]) { double t = arr[i]; arr[i] = arr[j]; arr[j] = t; }
        double sum = 0;
        for (int i = 0; i < iters; ++i) sum += arr[i];
        printf("rknn %s: mean=%.3f ms median=%.3f ms min=%.3f ms max=%.3f ms\n",
               pass ? "run+outputs" : "run", sum / iters, arr[iters / 2], arr[0], arr[iters - 1]);
    }
    rknn_destroy(ctx);
    return 0;
}
