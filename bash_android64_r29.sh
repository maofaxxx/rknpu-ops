#!/bin/bash
set -e

export ANDROID_NDK="${ANDROID_NDK:-${HOME}/tool_chain/android-ndk-r29/}"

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
rm -rf "$root/build_android64"
mkdir -p "$root/build_android64"
cd "$root/build_android64"

cmake -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_SYSTEM_NAME=Android \
      -DANDROID_ABI="arm64-v8a" \
      -DANDROID_NDK="$ANDROID_NDK" \
      -DANDROID_PLATFORM=android-25 \
      -DANDROID_ARM_MODE=arm \
      -DANDROID_ARM_NEON=TRUE \
      -DCMAKE_C_FLAGS="-O2" \
      -DCMAKE_CXX_FLAGS="-O2" \
      -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
      -DRK_NPU_SOC="$soc" \
      -DRK_NPU_INSTALL_BUNDLE=ON \
      -DRK_NPU_INSTALL_LIBDIR=. \
      "$@" \
      "$root"

make -j6 rk_npu_matmul
cmake --install .
printf 'Built %s: %s/librk_npu_matmul.so\n' "$soc" \
    "$(sed -n 's/^CMAKE_INSTALL_PREFIX:PATH=//p' CMakeCache.txt | head -1)"
