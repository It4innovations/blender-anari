# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# macOS: the workspace this repository is in, ~/scratch/anari (blenderphi/doc/anari/MACOS.md),
# Blender in mnt/blender/<version>/Blender.app. The devices are in <install>/lib and
# <install>/<device>/lib. There is no CUDA and no OptiX: cyclesphi and Mitsuba have Metal, Radeon
# ProRender does not render right on it.
# Sourced by tests/env.sh.

# A physical path: ~/scratch is a symbolic link.
WS=${ANARI_WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)}
L=lib
MITSUBA_VARIANT=${MITSUBA_VARIANT:-llvm_ad_rgb}
SMOKE_CONFIGURATIONS="cycles cycles_metal barney mitsuba mitsuba_metal moonray helide visionaray ospray rpr_cpu photon_cpu"
GALLERY_CONFIGURATIONS="cycles_metal barney visionaray ospray helide photon_cpu moonray rpr_cpu mitsuba_metal"

blender_binary() {
  echo "${ANARI_BLENDER:-$WS/mnt/blender/$1/Blender.app/Contents/MacOS/Blender}"
}
library_file() { echo "libanari_library_$1.dylib"; }
windowed() { :; }

# Nothing is written to the home directory of the Mac: Blender and the devices get one in the
# workspace, as with scripts/blender.sh there.
mkdir -p "$WS/cache/home"
export HOME=$WS/cache/home CFFIXED_USER_HOME=$WS/cache/home
export XDG_CACHE_HOME=$WS/cache/xdg/cache DRJIT_CACHE_DIR=$WS/cache/drjit
