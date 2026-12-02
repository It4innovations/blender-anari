#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Build the extension and install it for tests, in resource directories apart from the ones of
# the user (BLENDER_USER_RESOURCES): install_dev.sh [blender version ...]
# The wheel of the platform has to be there, and in the manifest: tools/build_wheel.py.
set -e
cd "$(dirname "$0")/.."
. tests/env.sh
mkdir -p dist
extension=$(sed -n 's/^version = "\(.*\)"/\1/p' anari_render/blender_manifest.toml)
for version in ${@:-5.2.1 5.3.0}; do
  BLENDER=$(blender_binary $version)
  export BLENDER_USER_RESOURCES=$B/user-$version
  # Start over: Blender does not replace a wheel of the same version.
  rm -rf "$BLENDER_USER_RESOURCES/extensions"
  mkdir -p "$BLENDER_USER_RESOURCES"
  limited 120 "$BLENDER" --factory-startup --command extension build --source-dir anari_render --output-dir dist | grep -E "created|rror"
  limited 120 "$BLENDER" --factory-startup --command extension install-file -r user_default -e dist/anari_render-$extension.zip | tail -2
done
