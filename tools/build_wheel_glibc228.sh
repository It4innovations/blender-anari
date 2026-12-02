#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# build_wheel_glibc228.sh [sdk] [pynari] [wheel] - libanari, helide and pynari for the Linux wheel
# of the Blender extension, compiled with zig for x86_64-linux-gnu.2.28 (the oldest glibc Blender 5.2/5.3
# runs on). zig links libc++ statically, so glibc is the only dependency of the libraries.
# Runs in the Linux workspace (blenderphi/doc/anari/LINUX.md: scripts/env.sh, tools/, build/), with
# zig 0.17.1 unpacked in tools/. The wheel of a release is built with it, not with the system GCC.
#   build/glibc228/toolchain   zcc, zcxx, zar, zranlib: zig with the target
#   build/glibc228/anari-sdk   ANARI SDK 0.17 build  -> install-glibc228/
#   build/glibc228/pynari      pynari module
#   build/release-wheels/linux the wheel (tools/build_wheel.py of blender-anari)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
export HOME="$ANARI_CACHE/home"
export ZIG_GLOBAL_CACHE_DIR="$ANARI_CACHE/zig/global" ZIG_LOCAL_CACHE_DIR="$ANARI_CACHE/zig/local"
mkdir -p "$HOME" "$ZIG_GLOBAL_CACHE_DIR" "$ZIG_LOCAL_CACHE_DIR"
ZIG="$ANARI_TOOLS/zig-x86_64-linux-0.17.1/zig"
TARGET=x86_64-linux-gnu.2.28
G="$ANARI_BUILD/glibc228"
T="$G/toolchain"
PREFIX="$ANARI_WS/install-glibc228"
VENV="$ANARI_BUILD/pynari-venv"   # only read: its Python 3.13 and pybind11
JOBS=${GLIBC228_JOBS:-12}
steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(sdk pynari wheel)

# The compiler wrappers: CMake takes a single program as the compiler.
mkdir -p "$T"
for pair in zcc:cc zcxx:c++; do
  printf '#!/bin/sh\nexec "%s" %s -target %s "$@"\n' "$ZIG" "${pair#*:}" "$TARGET" >"$T/${pair%%:*}"
done
for tool in ar ranlib; do
  printf '#!/bin/sh\nexec "%s" %s "$@"\n' "$ZIG" "$tool" >"$T/z$tool"
done
chmod +x "$T"/z*
ZIG_CMAKE=(-G Ninja -C "$ANARI_WS/scripts/common.cmake"
  -DCMAKE_C_COMPILER="$T/zcc" -DCMAKE_CXX_COMPILER="$T/zcxx"
  -DCMAKE_AR="$T/zar" -DCMAKE_RANLIB="$T/zranlib"
  # zig compiles with debug information and its libc++ has it too (64 MB of helide): the linker
  # leaves it out (zig drops .symtab with it; the exported symbols stay).
  -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--strip-debug -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--strip-debug)

for step in "${steps[@]}"; do
  case $step in
  sdk)
    # The options of scripts/build_anari_sdk.sh; x86-64-v2 has the name x86_64_v2 in zig. Only
    # libanari and helide are needed: no examples, debug and sink devices.
    log_run glibc228-sdk-configure cmake -S "$ANARI_WS/ANARI-SDK" -B "$G/anari-sdk" "${ZIG_CMAKE[@]}" \
      -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_C_FLAGS=-march=x86_64_v2 -DCMAKE_CXX_FLAGS=-march=x86_64_v2 \
      -DEMBREE_IGNORE_CMAKE_CXX_FLAGS=OFF \
      -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF \
      -DBUILD_HELIDE_DEVICE=ON -DBUILD_HELIDE_GPU_DEVICE=OFF \
      -DBUILD_DEBUG_DEVICE=OFF -DBUILD_SINK_DEVICE=OFF \
      -DBUILD_VIEWER=OFF -DBUILD_CTS=OFF
    log_run glibc228-sdk-build cmake --build "$G/anari-sdk" --parallel "$JOBS"
    log_run glibc228-sdk-install cmake --install "$G/anari-sdk"
    ;;
  pynari)
    # The options of docs/INSTALL.md of blender-anari.
    log_run glibc228-pynari-configure cmake -S "$ANARI_WS/pynari" -B "$G/pynari" "${ZIG_CMAKE[@]}" \
      -Danari_DIR="$PREFIX/lib/cmake/anari-0.17.0" \
      -DPYNARI_USE_INSTALLED_PYBIND=ON \
      -Dpybind11_DIR="$("$VENV/bin/python" -m pybind11 --cmakedir)" \
      -DPython_EXECUTABLE="$VENV/bin/python" -DPYBIND11_FINDPYTHON=ON \
      -DPYNARI_ENABLE_CUDA=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    log_run glibc228-pynari-build cmake --build "$G/pynari" --parallel "$JOBS"
    ;;
  wheel)
    cd "$ANARI_WS/blender-anari"
    "$VENV/bin/python" tools/build_wheel.py --pynari "$G/pynari" --source "$ANARI_WS/pynari" \
      --anari "$PREFIX/lib" --sdk "$ANARI_WS/ANARI-SDK" --platform linux-x64 \
      --out "$ANARI_BUILD/release-wheels/linux"
    ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
  esac
done
