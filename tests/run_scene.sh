#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Compare a demo scene with Cycles: run_scene.sh <blender version> <scene> <configuration> [options]
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; scene=$2; name=$3; shift 3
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
configuration $name
[ $name = visrtx ] && params="renderer=quality"
args=(--blend "$blend" --name $scene --library $library --outdir $B/scenes --modes ${MODES:-auto})
for path in "${paths[@]}"; do args+=(--library-path "$path"); done
[ -n "$params" ] && args+=(--device-parameters "$params")
export BLENDER_USER_RESOURCES=$B/user-${INSTALL:-$version}
limited ${TIMEOUT:-1800} "$(blender_binary $version)" -b --factory-startup   --disable-autoexec -noaudio --python tests/anari_scene_compare.py -- "${args[@]}" "$@"   > $B/scene-$version-$scene-$name.txt 2>&1
echo "$version $scene $name exit $? $(grep RESULT $B/scene-$version-$scene-$name.txt)"
