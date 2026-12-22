#!/bin/sh
set -eu
cd "${1:?OVC directory required}"
repo=${2:?rknpu-ops source directory required}
build=${3:?RK3576 build directory required}
headers=${4:-/tmp/ovc_headers}
runtime=${OVC_RUNTIME_SOURCE:-"$repo/tests/rk3576_multi_target_runtime.cpp"}
export LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
g++ -std=c++17 -O3 -DOVC_TEST_DEVICE -I"$repo/include" -I"$repo/src" -I"$repo/tests" \
    ovc_dpu_plan.cpp ovc_dpu_executor.cpp test_ovc_dpu_plan.cpp \
    "$runtime" -L"$build" -lrk_npu_matmul -o test_ovc_dpu_plan
./test_ovc_dpu_plan
OVC_DENSE_EW=1 OVC_TREE_SCAN=1 OVC_FAST_RSQRT=1 OVC_NORM_NEWTON_STEPS=4 \
    OVC_FAST_SOFTMAX=1 OVC_SCALAR_NORM=1 OVC_POWER2_VARIANCE=1 OVC_NORM_BALANCED=1 \
    OVC_DW_CHAIN=1 ./test_ovc_dpu_plan
g++ -std=c++17 -O3 -march=armv8-a -ffp-contract=off -DOVC_ENABLE_DPU -shared -fPIC \
    ort_native.cpp native_gemm.cpp ovc_dpu_plan.cpp ovc_dpu_executor.cpp \
    "$runtime" -I"$headers" -I"$repo/include" -I"$repo/src" -I"$repo/tests" \
    -L"$build" -lrk_npu_matmul -o libovc_ort_dpu.so
g++ -std=c++17 -O3 -march=armv8-a -ffp-contract=off -DOVC_ENABLE_DPU -DOVC_GLOBAL_FP16 -shared -fPIC \
    ort_native.cpp native_gemm.cpp ovc_dpu_plan.cpp ovc_dpu_executor.cpp \
    "$runtime" -I"$headers" -I"$repo/include" -I"$repo/src" -I"$repo/tests" \
    -L"$build" -lrk_npu_matmul -o libovc_ort_fp16.so
