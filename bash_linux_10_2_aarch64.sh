#!/usr/bin/env bash
set -e

export LINUX_TOOLCHAIN="${LINUX_TOOLCHAIN:-${HOME}/tool_chain/gcc-arm-10.2-2020.11-x86_64-aarch64-none-linux-gnu}"
CC="$LINUX_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc"
CXX="$LINUX_TOOLCHAIN/bin/aarch64-none-linux-gnu-g++"

if [[ $# -lt 1 ]]; then
    printf 'Usage: %s <soc> [extra cmake args...]\n' "$0" >&2
    printf 'Example: %s rk3562\n' "$0" >&2
    exit 2
fi

soc="${1,,}"
shift
case "$soc" in
    rk3588|rk3562|rk356x|rk3566|rk3568|rk3576) ;;
    *)
        printf 'Unsupported SoC: %s\n' "$soc" >&2
        exit 2
        ;;
esac

root=$(cd "$(dirname "$0")" && pwd)
rm -rf "$root/build_linux_10_2"
mkdir -p "$root/build_linux_10_2"
cd "$root/build_linux_10_2"

cmake -DCMAKE_SYSTEM_NAME=Linux \
      -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
      -DCMAKE_C_COMPILER="$CC" \
      -DCMAKE_CXX_COMPILER="$CXX" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="-O2" \
      -DCMAKE_CXX_FLAGS="-O2" \
      -DRK_NPU_SOC="$soc" \
      -DRK_NPU_INSTALL_BUNDLE=ON \
      -DRK_NPU_INSTALL_LIBDIR=. \
      "$@" \
      "$root"

make -j6 rk_npu_matmul
cmake --install .
printf 'Built %s: %s/librk_npu_matmul.so\n' "$soc" \
    "$(sed -n 's/^CMAKE_INSTALL_PREFIX:PATH=//p' CMakeCache.txt | head -1)"
