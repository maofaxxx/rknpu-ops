#!/usr/bin/env bash
# Build an RK2118 DSP C example and replace dsp0_a in a matching SDK update package.
set -euo pipefail

if (( $# < 5 || $# > 7 )); then
    echo "Usage: bash $0 SDK XTENSA_INSTALL BASE_UPDATE EXAMPLE OUTPUT [FIXTURE_HEADER [GENERATED_GRAPH_C]]" >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
sdk=$(realpath "$1")
xtensa=$(realpath "$2")
base=$(realpath "$3")
example=$(realpath "$4")
output=$(realpath -m "$5")
fixture=
if (( $# >= 6 )); then fixture=$(realpath "$6"); fi
[[ -f "$base" && -f "$example" && ! -e "$output" ]]
project=$sdk/components/hifi4/samples/rk2118/npu_demo/npu_demo_dsp0
main=$project/src/rknn_api_test.c
target=$project/.settings/targets/xtensa/Release.bts
dsp=$sdk/components/hifi4/rtt/dsp_fw/npu_demo
tools=$sdk/bsp/rockchip/tools
core=HIFI4_64_64_256_512_2ram
work=$(mktemp -d "${TMPDIR:-/tmp}/rk2118-model-build.XXXXXX")
echo "Build workspace $work"
exec 9>"$project/.rk2118-model-build.lock"
flock -n 9

headers=("$repo/include/rk_npu_rk2118.h" "$repo/src/rk2118_cna_conv1x1.h"
         "$repo/src/rk2118_cna_weight_pack.h" "$repo/src/rk2118_fp16.h")
if [[ -n "$fixture" ]]; then headers+=("$fixture"); fi
sources=("$repo/src/rk_npu_rk2118_dsp.c" "$repo/src/rk_npu_rk2118_linear.c"
         "$repo/src/rk_npu_rk2118_model.c" "$repo/src/rk_npu_rk2118_conv.c"
         "$repo/src/rk_npu_rk2118_attention.c")
if (( $# == 7 )); then
    headers+=("$repo/src/rk2118_graph_tensor.h" "$repo/src/rk2118_graph_compute.h")
    sources+=("$repo/src/rk_npu_rk2118_graph_tensor.c" "$repo/src/rk_npu_rk2118_graph_compute.c"
              "$repo/src/rk_npu_rk2118_lstm.c" "$repo/src/rk_npu_rk2118_conv_transpose.c"
              "$(realpath "$7")")
fi
for f in "${headers[@]}"; do [[ -f "$f" && ! -e "$project/inc/${f##*/}" ]]; done
for f in "${sources[@]}"; do [[ -f "$f" && ! -e "$project/src/${f##*/}" ]]; done
mkdir "$work/backup" "$work/staged" "$work/payload"
cp "$main" "$work/backup/main.c"
cp "$target" "$work/backup/target.bts"
# Keep SDK build products as evidence and restore the sample sources/configuration.
restore() {
    cp "$work/backup/main.c" "$main"
    cp "$work/backup/target.bts" "$target"
    for f in "${headers[@]}"; do
        if [[ -e "$project/inc/${f##*/}" ]]; then
            mv "$project/inc/${f##*/}" "$work/staged/"
        fi
    done
    for f in "${sources[@]}"; do
        if [[ -e "$project/src/${f##*/}" ]]; then
            mv "$project/src/${f##*/}" "$work/staged/"
        fi
    done
}
trap restore EXIT
cp "${headers[@]}" "$project/inc/"
cp "${sources[@]}" "$project/src/"
cp "$example" "$main"
sed -i '/<ListEntry>rknpu_dsp_runtime<\/ListEntry>/d' "$target"

if ! bash "$sdk/components/hifi4/tools/xplorer-builder/build.sh" build         --project "$project" --xtensa-install "$xtensa" --core "$core"         --target Release --jobs 4 >"$work/build.log" 2>&1; then
    tail -60 "$work/build.log" >&2
    exit 1
fi
link=$project/bin/$core/Release/CMakeFiles/npu_demo_dsp0.dir/link.txt
test -s "$link"
if grep -q rknpu_dsp_runtime "$link"; then
    echo "DSP link unexpectedly references rknpu_dsp_runtime" >&2
    exit 1
fi
"$xtensa/tools/RI-2022.10-linux/XtensaTools/bin/xt-nm" --defined-only     "$dsp/npu_demo_dsp0" >"$work/symbols"
grep -E ' T rk2118_(model_run|graph_run|dsp_submit)$' "$work/symbols"
if grep -Eq ' [Tt] rknn_(init|run|wait|destroy)( |$)' "$work/symbols"; then
    echo "DSP ELF unexpectedly defines RKNN execution functions" >&2
    exit 1
fi

"$tools/upgrade/upgrade_tool" EXF "$base" "$work/payload" >"$work/extract.log"
python3 - "$work/payload/parameter.txt" "$work/payload/package-file" "$dsp/dsp0.bin" "$work/payload" <<'PY'
import re
from pathlib import Path
import shutil
import sys

parameter, manifest, binary, payload = map(Path, sys.argv[1:])
match = re.search(r"(0x[0-9a-fA-F]+)@0x[0-9a-fA-F]+\(dsp0_a\)", parameter.read_text())
if not match or binary.stat().st_size > int(match[1], 16) * 512:
    sys.exit("DSP image does not fit the base image's dsp0_a partition")
rows = []
destinations = []
for line in manifest.read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    partition, source = line.split()
    basename = Path(source).name
    if not (payload / basename).is_file():
        sys.exit(f"Missing extracted file for {partition}: {basename}")
    if partition == "dsp0_a":
        destinations.append(basename)
    rows.append(f"{partition} {basename}")
if len(destinations) != 1:
    sys.exit("Expected one dsp0_a package-file entry")
manifest.write_text("\n".join(rows) + "\n")
shutil.copyfile(binary, payload / destinations[0])
PY
"$tools/sign_tool/bin/afptool" -pack "$work/payload/" "$work/inner.img"     "$work/payload/package-file" >"$work/pack.log"
"$tools/sign_tool/bin/rkImageMaker" -RK2118 "$work/payload/bootloader.bin"     "$work/inner.img" "$work/update.img" -os_type:rt-thread
"$tools/upgrade/upgrade_tool" SFI "$work/update.img" >"$work/image-info"
grep -E 'Chip Tag:2118|partition=dsp0_a;' "$work/image-info"
cp -n "$work/update.img" "$output"
sha256sum "$output"
