#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <algorithm>
#include <arm_neon.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

extern "C" int ovc_init();
extern "C" int ovc_pack(int, int, const uint16_t*);
extern "C" int ovc_run(int, int, const uint16_t*, float*);
extern "C" int ovc_dynamic(int, int, int, const uint16_t*, const uint16_t*, float*);
extern "C" void ovc_release(int);
extern "C" void ovc_close();
extern "C" void ovc_to_half(int, int, int, const float*, uint16_t*);
extern "C" void ovc_scan(int, int, const float*, const float*, float*, float*);

static std::mutex npu_mutex;
static bool initialized = false;
static std::vector<uint16_t> activation_half, weight_half;
static std::vector<float> weight_transposed, output_padded;

struct NativeMatMulKernel {
    struct DynamicWeight {
        int k = 0, n = 0, packed = -1;
        std::vector<float> source;
    };
    explicit NativeMatMulKernel(const OrtApi&, const OrtKernelInfo* info)
        : constant(Ort::ConstKernelInfo(info).GetAttribute<int64_t>("constant_b") != 0) {}

    ~NativeMatMulKernel() {
        std::lock_guard<std::mutex> lock(npu_mutex);
        if (initialized && packed >= 0) ovc_release(packed);
        if (initialized)
            for (auto& entry : dynamic_weights) if (entry.packed >= 0) ovc_release(entry.packed);
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try { Compute(raw); return nullptr; }
        catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }

    void Compute(OrtKernelContext* raw) {
        Ort::KernelContext ctx(raw);
        auto a = ctx.GetInput(0);
        auto b = ctx.GetInput(1);
        auto as = a.GetTensorTypeAndShapeInfo().GetShape();
        auto bs = b.GetTensorTypeAndShapeInfo().GetShape();
        const int m = int(as.at(as.size() - 2));
        const int k = int(as.back());
        const int n = int(bs.back());
        const int kp = (k + 31) / 32 * 32;
        const int np = (n + 15) / 16 * 16;
        if (k != bs.at(bs.size() - 2)) throw std::runtime_error("invalid MatMul contraction");
        size_t batches = 1;
        for (size_t i = 0; i + 2 < as.size(); ++i) batches *= as[i];
        if (bs.size() != 2 && (as.size() != bs.size() || !std::equal(as.begin(), as.end()-2, bs.begin())))
            throw std::runtime_error("unsupported batched MatMul broadcast");
        auto result_shape = as;
        result_shape.back() = n;
        auto output = ctx.GetOutput(0, result_shape);
        float* dst = output.GetTensorMutableData<float>();
        const float* aa = a.GetTensorData<float>();
        const float* bb = b.GetTensorData<float>();
        std::lock_guard<std::mutex> lock(npu_mutex);
        if (!initialized) {
            if (ovc_init()) throw std::runtime_error("RK3576 NPU init failed");
            std::atexit([] { ovc_close(); initialized = false; });
            initialized = true;
        }
        if (activation_half.size() < size_t(m) * kp) activation_half.resize(size_t(m) * kp);
        if (n != np && output_padded.size() < size_t(m) * np) output_padded.resize(size_t(m) * np);
        if (!constant && dynamic_weights.size() < batches) dynamic_weights.resize(batches);
        for (size_t i = 0; i < batches; ++i) {
            ovc_to_half(m, k, kp, aa + i * m * k, activation_half.data());
            const float* weight = bb + (bs.size() == 2 ? 0 : i * k * n);
            DynamicWeight* cached = constant ? nullptr : &dynamic_weights[bs.size() == 2 ? 0 : i];
            const bool changed = cached && (cached->packed < 0 || cached->k != k || cached->n != n ||
                std::memcmp(cached->source.data(), weight, size_t(k) * n * sizeof(float)) != 0);
            if ((constant && packed < 0) || changed) {
                if (weight_half.size() < size_t(np) * kp) weight_half.resize(size_t(np) * kp);
                if (weight_transposed.size() < size_t(n) * k) weight_transposed.resize(size_t(n) * k);
                for (int col = 0; col < n; ++col)
                    for (int row = 0; row < k; ++row)
                        weight_transposed[size_t(col) * k + row] = weight[size_t(row) * n + col];
                ovc_to_half(n, k, kp, weight_transposed.data(), weight_half.data());
                if (constant) {
                    packed = ovc_pack(kp, np, weight_half.data());
                    if (packed < 0) throw std::runtime_error("RK3576 MatMul pack error " + std::to_string(packed));
                } else {
                    if (cached->packed >= 0) ovc_release(cached->packed);
                    cached->packed = -1;
                    cached->source.assign(weight, weight + size_t(k) * n);
                    cached->k = k;
                    cached->n = n;
                    cached->packed = ovc_pack(kp, np, weight_half.data());
                    if (cached->packed < 0) throw std::runtime_error("RK3576 attention weight pack error " + std::to_string(cached->packed));
                }
            }
            float* c = n == np ? dst + i * m * n : output_padded.data();
            int rc = ovc_run(constant ? packed : cached->packed, m, activation_half.data(), c);
            if (rc) throw std::runtime_error("RK3576 MatMul run error " + std::to_string(rc));
            if (n != np)
                for (int row = 0; row < m; ++row)
                    std::copy_n(c + size_t(row) * np, n, dst + (i * m + row) * n);
        }
    }

    bool constant;
    int packed = -1;
    std::vector<DynamicWeight> dynamic_weights;
};

struct NativeMatMulOp : Ort::CustomOpBase<NativeMatMulOp, NativeMatMulKernel, true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new NativeMatMulKernel(api, info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
    const char* GetName() const { return "NativeMatMul"; }
    size_t GetInputTypeCount() const { return 2; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

struct MinGruScanKernel {
    explicit MinGruScanKernel(const OrtApi&, const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try { Compute(raw); return nullptr; }
        catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
    void Compute(OrtKernelContext* raw) {
        Ort::KernelContext ctx(raw);
        auto a = ctx.GetInput(2), b = ctx.GetInput(3);
        auto shape = a.GetTensorTypeAndShapeInfo().GetShape();
        auto oa = ctx.GetOutput(0, shape), ob = ctx.GetOutput(1, shape);
        auto oo = ctx.GetOutput(2, std::vector<int64_t>{});
        const int64_t trip = *ctx.GetInput(0).GetTensorData<int64_t>();
        const bool condition = *ctx.GetInput(1).GetTensorData<bool>();
        const int64_t offset = *ctx.GetInput(4).GetTensorData<int64_t>();
        if (shape.size() != 3 || shape[0] != 1 || shape[1] < 1 || offset != 1)
            throw std::runtime_error("unexpected OVC MinGRU scan shape");
        int64_t step = 1, iterations = 0;
        while (step < shape[1]) { step *= 2; ++iterations; }
        if (condition && iterations > trip) throw std::runtime_error("OVC scan trip limit");
        if (condition) {
            ovc_scan(int(shape[1]), int(shape[2]), a.GetTensorData<float>(), b.GetTensorData<float>(),
                     oa.GetTensorMutableData<float>(), ob.GetTensorMutableData<float>());
        } else {
            std::copy_n(a.GetTensorData<float>(), shape[1]*shape[2], oa.GetTensorMutableData<float>());
            std::copy_n(b.GetTensorData<float>(), shape[1]*shape[2], ob.GetTensorMutableData<float>());
            step = offset;
        }
        *oo.GetTensorMutableData<int64_t>() = step;
    }
};

struct MinGruScanOp : Ort::CustomOpBase<MinGruScanOp, MinGruScanKernel, true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new MinGruScanKernel(api, info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
    const char* GetName() const { return "MinGruScan"; }
    size_t GetInputTypeCount() const { return 5; }
    size_t GetOutputTypeCount() const { return 3; }
    ONNXTensorElementDataType GetInputType(size_t i) const {
        return i == 1 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL :
            (i == 0 || i == 4) ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
    ONNXTensorElementDataType GetOutputType(size_t i) const {
        return i == 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    }
};

struct OvcDepthwiseKernel {
    explicit OvcDepthwiseKernel(const OrtApi&, const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto x = ctx.GetInput(0), w = ctx.GetInput(1), b = ctx.GetInput(2);
            auto shape = x.GetTensorTypeAndShapeInfo().GetShape();
            auto weight = w.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[2] < 7 ||
                weight != std::vector<int64_t>{shape[1], 1, 7})
                throw std::runtime_error("unsupported OVC depthwise shape");
            const int width = int(shape[2]), out_width = width - 6;
            auto y = ctx.GetOutput(0, std::vector<int64_t>{1, shape[1], out_width});
            const float* input = x.GetTensorData<float>();
            const float* weights = w.GetTensorData<float>();
            const float* bias = b.GetTensorData<float>();
            float* output = y.GetTensorMutableData<float>();
            for (int channel = 0; channel < shape[1]; ++channel) {
                const float* src = input + size_t(channel) * width;
                const float* filt = weights + size_t(channel) * 7;
                float* dst = output + size_t(channel) * out_width;
                int t = 0;
                for (; t + 4 <= out_width; t += 4) {
                    float32x4_t sum = vmulq_n_f32(vld1q_f32(src+t), filt[0]);
                    for (int tap = 1; tap < 7; ++tap)
                        sum = vaddq_f32(sum, vmulq_n_f32(vld1q_f32(src+t+tap), filt[tap]));
                    vst1q_f32(dst+t, vaddq_f32(sum, vdupq_n_f32(bias[channel])));
                }
                for (; t < out_width; ++t) {
                    float sum = src[t] * filt[0];
                    for (int tap = 1; tap < 7; ++tap) sum += src[t+tap] * filt[tap];
                    dst[t] = sum + bias[channel];
                }
            }
            return nullptr;
        } catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
};

struct OvcDepthwiseOp : Ort::CustomOpBase<OvcDepthwiseOp, OvcDepthwiseKernel, true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new OvcDepthwiseKernel(api, info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
    const char* GetName() const { return "OvcDepthwise"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

struct OvcBidirScanKernel {
    explicit OvcBidirScanKernel(const OrtApi&, const OrtKernelInfo*) {}
    OrtStatusPtr ComputeV2(OrtKernelContext* raw) noexcept {
        try {
            Ort::KernelContext ctx(raw);
            auto a = ctx.GetInput(0), b = ctx.GetInput(1), h = ctx.GetInput(2);
            auto shape = a.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[2] != 384 ||
                b.GetTensorTypeAndShapeInfo().GetShape() != shape ||
                h.GetTensorTypeAndShapeInfo().GetElementCount() != 384)
                throw std::runtime_error("unsupported OVC bidirectional scan shape");
            auto y = ctx.GetOutput(0, shape);
            auto next = ctx.GetOutput(1, std::vector<int64_t>{1, 384});
            const float* aa = a.GetTensorData<float>();
            const float* bb = b.GetTensorData<float>();
            float* yy = y.GetTensorMutableData<float>();
            float* state = next.GetTensorMutableData<float>();
            std::copy_n(h.GetTensorData<float>(), 384, state);
            for (int64_t t = 0; t < shape[1]; ++t) {
                for (int c = 0; c < 384; c += 4) {
                    const int64_t i = t * 384 + c;
                    auto previous = vld1q_f32(state+c);
                    vst1q_f32(yy+i, previous);
                    vst1q_f32(state+c, vaddq_f32(vmulq_f32(vld1q_f32(aa+i), previous), vld1q_f32(bb+i)));
                }
            }
            alignas(16) float backward[384]{};
            for (int64_t t = shape[1]; t-- > 0;) {
                for (int c = 0; c < 384; c += 4) {
                    const int64_t i = t * 384 + c;
                    auto previous = vld1q_f32(backward+c);
                    vst1q_f32(yy+i, vaddq_f32(vld1q_f32(yy+i), previous));
                    vst1q_f32(backward+c, vaddq_f32(vmulq_f32(vld1q_f32(aa+i), previous), vld1q_f32(bb+i)));
                }
            }
            return nullptr;
        } catch (const std::exception& e) { return Ort::GetApi().CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
};

struct OvcBidirScanOp : Ort::CustomOpBase<OvcBidirScanOp, OvcBidirScanKernel, true> {
    OrtStatusPtr CreateKernelV2(const OrtApi& api, const OrtKernelInfo* info, void** kernel) const noexcept {
        try { *kernel = new OvcBidirScanKernel(api, info); return nullptr; }
        catch (const std::exception& e) { return api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what()); }
    }
    const char* GetName() const { return "OvcBidirScan"; }
    size_t GetInputTypeCount() const { return 3; }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
};

#ifdef OVC_ENABLE_DPU
#include "ovc_ort_dpu.h"
#endif

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* api_base) {
    Ort::InitApi(api_base->GetApi(ORT_API_VERSION));
    static NativeMatMulOp op;
    static MinGruScanOp scan;
    static OvcDepthwiseOp depthwise;
    static OvcBidirScanOp bidir;
    static Ort::CustomOpDomain domain("rknpu");
    static bool added = false;
    if (!added) {
        domain.Add(&op); domain.Add(&scan); domain.Add(&depthwise); domain.Add(&bidir);
#ifdef OVC_ENABLE_DPU
        ovc_dpu_ort::register_ops(domain);
#endif
        added = true;
    }
    Ort::UnownedSessionOptions(options).Add(domain);
    return nullptr;
}
