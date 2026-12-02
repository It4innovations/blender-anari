# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Linux: the workspace this repository is in (blenderphi/doc/anari/LINUX.md), Blender in
# external/blender/blender-<version>-linux-x64. The devices are in <install>/lib and
# <install>/<device>/lib. Which of them exist depends on the computer: the ones which are not
# installed are skipped. Runs with a window were not tried: the test computer has no desktop
# session.
# Sourced by tests/env.sh.
WS=${ANARI_WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)}
L=lib
MITSUBA_VARIANT=${MITSUBA_VARIANT:-llvm_ad_rgb}
SMOKE_CONFIGURATIONS="cycles barney mitsuba moonray helide visionaray ospray rpr_cpu photon_cpu"
GALLERY_CONFIGURATIONS="cycles barney visionaray ospray helide photon_cpu moonray rpr_cpu mitsuba"
# The configurations of a GPU of NVIDIA only with one: a device which does not find it may render
# on the CPU without saying so.
if command -v nvidia-smi >/dev/null 2>&1; then
  SMOKE_CONFIGURATIONS="$SMOKE_CONFIGURATIONS cycles_optix visrtx visrtx_quality mitsuba_cuda visionaray_cuda rpr photon"
  GALLERY_CONFIGURATIONS="cycles_optix visrtx $GALLERY_CONFIGURATIONS"
fi

blender_binary() { echo "${ANARI_BLENDER:-$WS/external/blender/blender-$1-linux-x64/blender}"; }
library_file() { echo "libanari_library_$1.so"; }

# Nothing is written to the home directory: Blender and the devices get one in the workspace, with
# their caches, as with scripts/blender.sh there.
_session_runtime=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
mkdir -p "$WS/cache/home" "$WS/cache/xdg/runtime"
chmod 700 "$WS/cache/xdg/runtime"
export HOME=$WS/cache/home
export XDG_CACHE_HOME=$WS/cache/xdg/cache XDG_CONFIG_HOME=$WS/cache/xdg/config
export XDG_DATA_HOME=$WS/cache/xdg/data XDG_STATE_HOME=$WS/cache/xdg/state
export DRJIT_CACHE_DIR=$WS/cache/drjit
# No session services: a program which opens an audio device would start them for the user. A
# runtime directory of its own, no session bus and no audio driver keep the run apart.
export XDG_RUNTIME_DIR=$WS/cache/xdg/runtime ALSOFT_DRIVERS=null SDL_AUDIODRIVER=dummy
unset DBUS_SESSION_BUS_ADDRESS PIPEWIRE_RUNTIME_DIR PULSE_SERVER PULSE_RUNTIME_PATH
# No core files outside of the workspace.
ulimit -c 0 2>/dev/null || true

# A window needs the display of the session which is logged in: its Wayland socket is in the
# runtime directory of the session. ANARI_DISPLAY names another X display.
windowed() {
  if [ -n "${ANARI_DISPLAY:-}" ]; then
    export DISPLAY=$ANARI_DISPLAY
  elif [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    local socket
    socket=$(ls "$_session_runtime"/wayland-[0-9] 2>/dev/null | head -n 1)
    if [ -n "$socket" ]; then
      export XDG_RUNTIME_DIR=$_session_runtime WAYLAND_DISPLAY=$(basename "$socket")
    else
      export DISPLAY=:0
    fi
  fi
}
