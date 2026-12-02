# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Windows: the workspace F:/work/anari, Blender in C:/apps/blender-<version>-windows-x64. The
# devices are in <install>/bin and <install>/<device>/bin, with CUDA and OptiX.
# Sourced by tests/env.sh.
WS=${ANARI_WS:-F:/work/anari}
L=bin
MITSUBA_VARIANT=${MITSUBA_VARIANT:-cuda_ad_rgb}
SMOKE_CONFIGURATIONS="cycles cycles_optix barney visrtx visrtx_quality mitsuba moonray helide visionaray visionaray_cuda ospray rpr photon photon_cpu"
# cyclesphi first: its image is the reference of the sheet.
GALLERY_CONFIGURATIONS="cycles_optix visrtx barney visionaray_cuda ospray helide photon moonray rpr mitsuba"

blender_binary() { echo "${ANARI_BLENDER:-/c/apps/blender-$1-windows-x64/blender.exe}"; }
library_file() { echo "anari_library_$1.dll"; }
windowed() { :; }
