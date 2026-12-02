#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Time of loading a scene and of changing the device:
# run_bench.sh <blender version> <scene> <configuration> [...] [-- options of bench_export.py]
# The extension has to be installed with tools/install_dev.sh.
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; scene=$2; shift 2
case $scene in
  barcelona) blend=$D/barcelona/3d/pavillon_barcelone_v1.2.blend ;;
  classroom) blend=$D/classroom/classroom/classroom.blend ;;
  monk) blend=$D/monk/lone-monk_cycles_and_exposure-node_demo.blend ;;
  monster) blend=$D/monster/monster_under_the_bed_sss_demo_by_metin_seven.blend ;;
  italian_flat) blend=$D/italian_flat/flat-archiviz.blend ;;
  cosmos) blend=$D/cosmos/benchmark/benchmark.blend ;;
  barbershop) blend=$D/barbershop/barbershop_interior.blend ;;
  splash52) blend=$D/splash52/blender-5.2-splash.blend ;;
  *) blend=$scene ;;
esac
args=(--blend "$blend")
names=""
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  configuration $1
  args+=(--library "$library" --device-parameters "$params"); names="$names-$1"
  for path in "${paths[@]}"; do args+=(--library-path "$path"); done
  shift
done
[ "$1" == "--" ] && shift
scratch_temp
export BLENDER_USER_RESOURCES=$B/user-${INSTALL:-$version}
log=$B/bench-$version-$(basename "$scene" .blend)$names.txt
limited ${TIMEOUT:-1800} "$(blender_binary $version)" -b --factory-startup   --disable-autoexec -noaudio --python tests/bench_export.py -- "${args[@]}" "$@" > $log 2>&1
echo "exit $? $log"
grep -E "^BENCH|^RESULT|Error|Traceback" $log
