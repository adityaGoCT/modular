#!/usr/bin/env bash
# Builds the OpenCL driver plugin, its gtest suite and the Mojo kernel launcher
# for an Android device with the NDK alone (no Bazel Android config exists).
#
#   NDK=<ndk root> OPENCL_HEADERS=<dir holding CL/> GTEST_DIR=<googletest/googletest> \
#     plugins/opencl/android/build.sh <out dir>
#
# OPENCL_HEADERS: the Khronos headers Bazel fetched, for example
#   "$(./bazelw info output_base)/external/+http_archive+opencl_headers".
# GTEST_DIR is optional; without it the gtest suite is not built.
set -euo pipefail

OUT=${1:?usage: build.sh <out dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
DRV=$ROOT/plugins/opencl/Target/lib/OpenCLDriver
: "${NDK:?set NDK to the Android NDK root}"
: "${OPENCL_HEADERS:?set OPENCL_HEADERS to a directory holding CL/cl.h}"
API=${ANDROID_API:-33}
CXX=$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android$API-clang++)
ARCH=${DEVICE_ARCH:-adreno850}
mkdir -p "$OUT"

# The driver opens the runtime's libOpenCL.so at run time; nothing links it.
COMMON=(-std=c++20 -DCL_TARGET_OPENCL_VERSION=300 -I"$ROOT/SDK/include"
        -isystem "$OPENCL_HEADERS" -static-libstdc++ -ldl)

"$CXX" "${COMMON[@]}" -O2 -fPIC -shared \
  -DMODULAR_OPENCL_DEVICE_FILTER=1 "-DMODULAR_OPENCL_DEVICE_ARCH=\"$ARCH\"" \
  -I"$HERE/shim" -I"$ROOT/Target/lib/Support" -I"$ROOT" \
  "$DRV"/*.cpp "$ROOT/Target/lib/Support/StandardStatus.cpp" \
  "$HERE/shim/utils_shim.cpp" -o "$OUT/libOpenCLDriverPlugin.so"

"$CXX" "${COMMON[@]}" -O2 "$HERE/mojo_kernels.cpp" -o "$OUT/mojo_kernels"

if [[ -n "${GTEST_DIR:-}" ]]; then
  # The test includes the driver's headers by their repository paths.
  "$CXX" "${COMMON[@]}" -O1 -I"$GTEST_DIR/include" -I"$GTEST_DIR" -I"$ROOT" \
    -I"$ROOT/plugins/opencl/Target/test" \
    "$GTEST_DIR/src/gtest-all.cc" "$GTEST_DIR/src/gtest_main.cc" \
    "$ROOT/plugins/opencl/Target/test/OpenCLDriverPluginTest.cpp" \
    -o "$OUT/OpenCLDriverPluginTest"
fi
ls -l "$OUT"
