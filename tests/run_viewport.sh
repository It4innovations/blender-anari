#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Viewport test: run_viewport.sh <blender version> <configuration> [options of viewport_test.py]
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; name=$2; shift 2
configuration $name
args=(--library "$library")
for path in "${paths[@]}"; do args+=(--library-path "$path"); done
[ -n "$params" ] && args+=(--device-parameters "$params")
scratch_temp
windowed
export BLENDER_USER_RESOURCES=$B/user-${INSTALL:-$version}
limited ${TIMEOUT:-240} "$(blender_binary $version)" --factory-startup --no-window-focus   --window-geometry 60 60 900 700 --python tests/viewport_test.py -- "${args[@]}"   --outdir $B/viewport/$version-$name "$@" 2>&1
echo "exit $?"
