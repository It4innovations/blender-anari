#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Smoke tests with all configurations of the system which are installed (tests/platform):
# run_smoke_all.sh <blender version> [configuration ...]
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; shift
mkdir -p $B
for name in ${@:-$SMOKE_CONFIGURATIONS}; do
  if ! installed $name; then
    # Only said when it was asked for by name.
    [ $# = 0 ] || echo "$version $name: $(library_file $library) is not in ${paths[0]}"
    continue
  fi
  log=$B/smoke-$version-$name.txt
  start=$(date +%s)
  TIMEOUT=3600 bash tests/run_smoke.sh $version $name > $log
  echo "$version $name $(( $(date +%s) - start ))s $(grep -E '^(OK|FAILED)' $log)"
done
echo all done
