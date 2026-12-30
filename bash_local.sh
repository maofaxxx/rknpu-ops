#!/usr/bin/env bash
set -euo pipefail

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
rm -rf "$root/build_local"
mkdir -p "$root/build_local"
cd "$root/build_local"

cmake -DCMAKE_C_FLAGS="-g -O0 -fsanitize=address -fPIC -msse4.2" \
      -DCMAKE_CXX_FLAGS="-g -O0 -fsanitize=address -fPIC -msse4.2" \
      -DCMAKE_BUILD_TYPE=Debug \
      -DCMAKE_C_COMPILER=gcc \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_SYSTEM_NAME=Linux \
      -DRK_NPU_SOC="$soc" \
      -DRK_NPU_INSTALL_BUNDLE=ON \
      -DRK_NPU_INSTALL_LIBDIR=. \
      "$@" \
      "$root"

make -j"${JOBS:-12}" rk_npu_matmul
cmake --install .
printf 'Built %s: %s/librk_npu_matmul.so\n' "$soc" \
    "$(sed -n 's/^CMAKE_INSTALL_PREFIX:PATH=//p' CMakeCache.txt | head -1)"
