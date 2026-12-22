#!/bin/sh
set -eu
cd "${1:?OVC work directory required}"
cpu0=/sys/devices/system/cpu/cpufreq/policy0/scaling_governor
cpu4=/sys/devices/system/cpu/cpufreq/policy4/scaling_governor
npu=/sys/class/devfreq/27700000.npu/governor
old0=$(cat "$cpu0")
old4=$(cat "$cpu4")
oldn=$(cat "$npu")
restore() {
    printf '%s\n' "$old0" > "$cpu0"
    printf '%s\n' "$old4" > "$cpu4"
    printf '%s\n' "$oldn" > "$npu"
}
trap restore EXIT
trap 'exit 1' HUP INT TERM
printf '%s\n' performance > "$cpu0"
printf '%s\n' performance > "$cpu4"
printf '%s\n' performance > "$npu"
export OPENBLAS_NUM_THREADS=4 OVC_BENCH_ENROLLMENT_WARMUP=3 OVC_BENCH_ENROLLMENT_RUNS=9
for trial in 1 2; do
    taskset -c 4-7 python3 native_ovc.py . ort-npu-fp16 --dpu-profile --dump-graph > "direct_fp16_${trial}.log" 2>&1
    taskset -c 4-7 python3 vendor_ovc.py . --gemm-decoder > "vendor_compare_${trial}.log" 2>&1
done
taskset -c 4-7 python3 native_ovc.py . ort-npu-fp16 --fast-rms --dpu-profile > direct_fast_rms.log 2>&1
taskset -c 4-7 python3 native_ovc.py . ort-npu-fp16 --reference-blocks --dpu-profile > direct_reference_blocks.log 2>&1
taskset -c 4-7 python3 native_ovc.py . ort-npu-fp16 --reference-layout --dpu-profile > direct_reference_layout.log 2>&1
taskset -c 4-7 python3 native_ovc.py . ort-npu-fp16 --fuse-projection-depthwise --dpu-profile > direct_two_plans.log 2>&1
