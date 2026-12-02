#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Everything on the Windows workspace, one after the other: run_matrix.sh. The results are in
# matrix-*.txt.
cd "$(dirname "$0")/.."
. tests/env.sh
export ANARI_RENDER_TRACE=
{
  for scene in barcelona monk monster classroom italian_flat splash52 barbershop; do
    TIMEOUT=1500 bash tests/run_scene.sh 5.3.0 $scene cycles_optix
  done
  for scene in barcelona monk monster classroom italian_flat cosmos; do
    for name in barney visrtx; do TIMEOUT=1200 bash tests/run_scene.sh 5.3.0 $scene $name; done
  done
  TIMEOUT=1500 bash tests/run_scene.sh 5.3.0 cosmos cycles_optix
  for name in ospray moonray; do TIMEOUT=1200 bash tests/run_scene.sh 5.3.0 barcelona $name; done
} > $B/matrix-scenes.txt 2>&1
bash tests/run_smoke_all.sh 5.3.0 > $B/matrix-smoke-5.3.0.txt 2>&1
bash tests/run_smoke_all.sh 5.2.1 > $B/matrix-smoke-5.2.1.txt 2>&1
echo finished > $B/matrix-done.txt
