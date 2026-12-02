#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Smoke tests with one library: run_smoke.sh <blender version> <configuration> [tests ...]
# The extension has to be installed with tools/install_dev.sh.
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; name=$2; shift 2
configuration $name
args=(--library "$library" --outdir "$B/out/$version/$name")
for path in "${paths[@]}"; do args+=(--library-path "$path"); done
[ -n "$params" ] && args+=(--device-parameters "$params")
export BLENDER_USER_RESOURCES=$B/user-${INSTALL:-$version}
limited ${TIMEOUT:-900} "$(blender_binary $version)" -b --factory-startup -noaudio   --python tests/anari_smoke_tests.py -- "${args[@]}" "$@" 2>&1   | grep -vE "^Fra:|^Saved|^ Time:|^Time:|^$|^Read |could not open library lib vsr"
