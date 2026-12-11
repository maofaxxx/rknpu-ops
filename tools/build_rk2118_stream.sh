#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo 'usage: build_rk2118_stream.sh SDK XTENSA_INSTALL OUTPUT_DIR' >&2
    exit 2
fi
sdk=$(realpath "$1")
xt=$(realpath "$2")
mkdir -p "$3"
output=$(realpath "$3")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
example=$repo/examples/rk2118_stream
project=$sdk/components/hifi4/samples/rk2118/npu_demo/npu_demo_dsp0
demo=$project/src/rknn_api_test.c
driver=$sdk/components/hifi4/dsp/drivers/npu/drv_rknpu/drv_rknpu.c
hal=$sdk/bsp/rockchip/common/hal/lib/hal/src/hal_rknpu.c
cna=$project/inc/rk2118_cna_conv1x1.h
fixture=$project/inc/rk2118_decoder_conv_fixture.h
dsp=$sdk/components/hifi4/rtt/dsp_fw/npu_demo
scratch=$(mktemp -d /tmp/rk2118-decoder.XXXXXX)
regs=$project/inc/rk2118_tanh_registers.h
test ! -e "$fixture"
test ! -e "$project/inc/rk2118_full_luts.h"
test ! -e "$regs"
python3 "$repo/tools/compose_rk2118_stream.py" "$scratch"
printf "/* Fixtures are embedded by the source composer. */\n" > "$scratch/rk2118_decoder_conv_fixture.h"
cp -p "$demo" "$scratch/original.c"
cp -p "$hal" "$scratch/hal.c"
cp -p "$driver" "$scratch/driver.c"
cp -p "$cna" "$scratch/cna.h"
cp -p "$dsp/dsp0.bin" "$dsp/npu_demo_dsp0" "$dsp/npu_demo_dsp0.map" "$scratch/"
trap 'if test -f "$project/inc/rk2118_full_luts.h"; then mv "$project/inc/rk2118_full_luts.h" "$scratch/staged_luts.h"; fi; cp -p "$scratch/original.c" "$demo"; cp -p "$scratch/hal.c" "$hal"; cp -p "$scratch/driver.c" "$driver"; touch "$driver"; cp -p "$scratch/cna.h" "$cna"; cp -p "$scratch/dsp0.bin" "$scratch/npu_demo_dsp0" "$scratch/npu_demo_dsp0.map" "$dsp/"; mv "$fixture" "$scratch/staged_fixture.h"; if test -f "$regs"; then mv "$regs" "$scratch/staged_tanh.h"; fi' EXIT
cp "$scratch/rk2118_decoder_conv_fixture.h" "$fixture"
cp "$example/rk2118_full_luts.h" "$project/inc/rk2118_full_luts.h"
cp "$example/rk2118_tanh_registers.h" "$regs"
cp "$repo/src/rk2118_cna_conv1x1.h" "$cna"
cp "$scratch/rk2118_full_stream.c" "$demo"
python3 - "$driver" <<'DRIVER'
from pathlib import Path
from sys import argv
p=Path(argv[1]); source=p.read_text()
i=source.index("int rknpu_direct_submit_task_array(")
a,b=source[:i],source[i:]
flags = "HAL_RKNPU_JOB_PC"
b=b.replace("submit.flags = 0x5;", f"submit.flags = num_tasks > 1 || tasks[0].opIdx == 2 ? ({flags}) : 0x5;", 1)
b=b.replace("num_tasks > RKNPU_DIRECT_MAX_TASKS", "num_tasks > 4096U", 1)
p.write_text(a+b)
DRIVER
python3 - "$hal" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
read = "(*(volatile uint32_t *)((uintptr_t)pReg + rknpu->config.pcTaskStatusOffset))"
key = "    irqStatus = READ_REG(pReg->INT_STATUS);"
assert s.count(key)==1
s=s.replace(key, key + f"""
    HAL_DBG("IRQCNT irq status=%08x raw=%08x tasks=%08x\\n",
            (unsigned)irqStatus, (unsigned)READ_REG(pReg->INT_RAW_STATUS),
            (unsigned){read});""")
key="    // 超时时强制复位NPU"
assert s.count(key)==1
s=s.replace(key,f"""    if (ret != HAL_OK) HAL_DBG("IRQCNT submit ret=%d raw=%08x tasks=%08x\\n", ret,
            (unsigned)READ_REG(pReg->INT_RAW_STATUS), (unsigned){read});
""" + key)
key = "    // 6. 启动任务"
assert s.count(key) == 2
s = s.replace(key, """#ifdef HAL_INTMUX_MODULE_ENABLED
    HAL_INTMUX_DisableIRQ(rknpu->irqNum);
#endif
    WRITE_REG(pReg->INT_MASK, 0);
""" + key, 1)
key = "    while (!rknpu->currentTask.completed) {"
assert s.count(key)==2
s = s.replace(key, """    while (HAL_RKNPU_FuzzStatus(READ_REG(pReg->INT_RAW_STATUS) & lastTask->intMask)
           != lastTask->intMask) {""", 1)
key = "    // 超时时强制复位NPU"
s = s.replace(key, """    WRITE_REG(pReg->INT_CLEAR, HAL_RKNPU_INT_CLEAR);
#ifdef HAL_INTMUX_MODULE_ENABLED
    HAL_INTMUX_EnableIRQ(rknpu->irqNum);
#endif
""" + key)
if '#include "hal_intmux.h"' not in s:
    s = s.replace('#include "hal_base.h"', '#include "hal_base.h"\n#include "hal_intmux.h"', 1)
s = s.replace("HAL_GetTick() - startTime >= timeout)", "HAL_GetTick() - startTime >= 100U)", 1)
p.write_text(s)
PY
ln -s /usr/bin/python3 "$scratch/python"
export PATH="$scratch:$PATH"
export XTENSA_CORE=HIFI4_64_64_256_512_2ram
export XTENSA_SYSTEM=$xt/builds/RI-2022.10-linux/$XTENSA_CORE/config
bash "$sdk/components/hifi4/tools/xplorer-builder/build.sh" build --project "$project" --xtensa-install "$xt"   --core "$XTENSA_CORE" --target Release --jobs 4 >"$output/build.log" 2>&1
stat -c "%s bytes %n" "$dsp/dsp0.bin"
cp "$dsp/dsp0.bin" "$output/dsp0.bin"
cp "$dsp/npu_demo_dsp0.map" "$output/dsp0.map"
