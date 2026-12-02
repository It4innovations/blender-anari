#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Test of the user interface, in a window: run_ui.sh <blender version>
cd "$(dirname "$0")/.."
. tests/env.sh
version=$1
mkdir -p $B/ui-$version
scratch_temp
windowed
export BLENDER_USER_RESOURCES=$B/user-${INSTALL:-$version}
limited ${TIMEOUT:-120} "$(blender_binary $version)" --factory-startup --no-window-focus   --window-geometry 60 60 1400 900 --python tests/ui_test.py -- $B/ui-$version 2>&1
echo "exit $?"
