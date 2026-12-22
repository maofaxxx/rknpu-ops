#!/bin/sh
set -eu
cd "${1:?work directory required}"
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
for trial in 1 2; do
    taskset -c 4-7 python3 native_ovc.py . ort > "cpu_fixed_${trial}.log" 2>&1
    taskset -c 4-7 python3 vendor_ovc.py . --gemm-decoder > "vendor_fixed_${trial}.log" 2>&1
    taskset -c 4-7 python3 native_ovc.py . ort-npu-scan > "scan_fixed_${trial}.log" 2>&1
    taskset -c 4-7 python3 native_ovc.py . ort-npu-audio > "audio_fixed_${trial}.log" 2>&1
    taskset -c 4-7 python3 native_ovc.py . ort-npu-bidir > "bidir_fixed_${trial}.log" 2>&1
done
