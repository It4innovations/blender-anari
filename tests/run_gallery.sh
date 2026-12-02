#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Render scenes with all devices, one after the other: run_gallery.sh <blender version> <scene> ...
# The images are in scenes/<scene>, the results in gallery-<scene>.txt.
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1; shift
for scene in "$@"; do
  : > $B/gallery-$scene.txt
  for name in $GALLERY_CONFIGURATIONS; do
    installed $name || continue
    # The large scene does not fit on the GPU with the OptiX build of cyclesphi.
    [ $scene = cosmos ] && [ $name = cycles_optix ] && name=cycles
    TIMEOUT=${TIMEOUT:-900} bash tests/run_scene.sh $version $scene $name >> $B/gallery-$scene.txt 2>&1
  done
  echo finished >> $B/gallery-$scene.txt
done
