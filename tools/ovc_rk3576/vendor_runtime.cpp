#include "rknn_api.h"
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>

struct Model {
    rknn_context ctx{};
    std::vector<rknn_tensor_attr> inputs, outputs;
    ~Model() { if (ctx) rknn_destroy(ctx); }
};

extern "C" void* vendor_open(const char* path) {
    auto model = std::make_unique<Model>();
    if (rknn_init(&model->ctx, const_cast<char*>(path), 0, 0, nullptr)) return nullptr;
    rknn_input_output_num io{};
    if (rknn_query(model->ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io))) return nullptr;
    model->inputs.resize(io.n_input);
    model->outputs.resize(io.n_output);
    for (int kind = 0; kind < 2; ++kind) {
        auto& v = kind ? model->outputs : model->inputs;
        for (size_t i = 0; i < v.size(); ++i) {
            v[i].index = i;
            if (rknn_query(model->ctx, kind ? RKNN_QUERY_OUTPUT_ATTR : RKNN_QUERY_INPUT_ATTR,
                           &v[i], sizeof(v[i]))) return nullptr;
        }
    }
    return model.release();
}

extern "C" int vendor_count(Model* model, int output) {
    return (output ? model->outputs : model->inputs).size();
}

extern "C" const char* vendor_name(Model* model, int output, int index) {
    return (output ? model->outputs : model->inputs).at(index).name;
}

extern "C" int vendor_shape(Model* model, int output, int index, int* dims, int* fmt) {
    const auto& a = (output ? model->outputs : model->inputs).at(index);
    for (uint32_t i = 0; i < a.n_dims; ++i) dims[i] = a.dims[i];
    *fmt = a.fmt;
    return a.n_dims;
}

extern "C" int vendor_run(Model* model, const float** inputs, float** outputs, double* run_ms) {
    std::vector<rknn_input> in(model->inputs.size());
    for (size_t i = 0; i < in.size(); ++i) {
        in[i].index = i;
        in[i].buf = const_cast<float*>(inputs[i]);
        in[i].size = model->inputs[i].n_elems * sizeof(float);
        in[i].type = RKNN_TENSOR_FLOAT32;
        in[i].fmt = model->inputs[i].fmt;
    }
    int rc = rknn_inputs_set(model->ctx, in.size(), in.data());
    if (rc) return rc;
    auto start = std::chrono::steady_clock::now();
    rc = rknn_run(model->ctx, nullptr);
    if (rc) return rc;
    std::vector<rknn_output> out(model->outputs.size());
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].index = i;
        out[i].want_float = 1;
        out[i].is_prealloc = 1;
        out[i].buf = outputs[i];
        out[i].size = model->outputs[i].n_elems * sizeof(float);
    }
    rc = rknn_outputs_get(model->ctx, out.size(), out.data(), nullptr);
    *run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (rc) return rc;
    return rknn_outputs_release(model->ctx, out.size(), out.data());
}

extern "C" void vendor_close(Model* model) { delete model; }
