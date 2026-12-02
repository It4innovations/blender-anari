# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# What the test runs need to know about the computer they run on. Source it.
#
# The part which differs between the systems is in tests/platform/<system>.sh: the workspace, the
# Blender of a version, where the devices are installed and which of them exist there. After it:
#   WS     the workspace, ANARI_WS in the environment names another one
#   I, L   install prefix of the devices and the name of its library directories (bin or lib)
#   B      build/blender-anari: the installed extension (user-<version>), logs and images
#   D      the demo scenes
#   SMOKE_CONFIGURATIONS, GALLERY_CONFIGURATIONS    the configurations of the system
#   blender_binary <version>        the Blender of a version (ANARI_BLENDER names another one)
#   library_file <library>          file name of an ANARI library
#   configuration <name>            sets library, params and paths of a configuration
#   installed <name>                whether the library of a configuration is there
#   limited <seconds> <command>     timeout(1), which macOS does not have
#   scratch_temp                    temporary files of the run in the workspace
#   windowed                        the environment a run with a window needs

case "$(uname -s)" in
  Darwin) . "$(dirname "${BASH_SOURCE[0]}")/platform/macos.sh" ;;
  Linux) . "$(dirname "${BASH_SOURCE[0]}")/platform/linux.sh" ;;
  *) . "$(dirname "${BASH_SOURCE[0]}")/platform/windows.sh" ;;
esac
I=$WS/install; B=$WS/build/blender-anari; D=$WS/external/demo

# A configuration is a library with device parameters: <library>, or <library>_<variant> for
# cycles_<compute device>, mitsuba_<variant>, visrtx_quality, rpr_cpu and photon_cpu (a build of
# its own).
configuration() {
  library=$1; params=""; paths=("$I/$L")
  case $1 in
    cycles) params="computeDevice=cpu" ;;
    cycles_*) library=cycles; params="computeDevice=${1#cycles_}" ;;
    visrtx_quality) library=visrtx; params="renderer=quality" ;;
    mitsuba) params="mitsuba.variant=$MITSUBA_VARIANT"; paths=("$I/mitsuba/$L" "$I/$L") ;;
    mitsuba_*) library=mitsuba; params="mitsuba.variant=${1#mitsuba_}_ad_rgb"
      paths=("$I/mitsuba/$L" "$I/$L") ;;
    moonray|ospray|rpr|photon) paths=("$I/$1/$L" "$I/$L") ;;
    rpr_cpu) library=rpr; params="computeDevice=cpu"; paths=("$I/rpr/$L" "$I/$L") ;;
    photon_cpu) library=photon; paths=("$I/photon_cpu/$L" "$I/$L") ;;
  esac
}

# helide is in the extension.
installed() {
  configuration $1
  [ $library = helide ] || [ -f "${paths[0]}/$(library_file $library)" ]
}

# The scratch directory of a run: a window writes quit.blend to the temporary directory when it
# closes, which must not be the one of the user.
scratch_temp() {
  mkdir -p "$B/temp"
  export TEMP=$B/temp TMP=$B/temp TMPDIR=$B/temp ANARI_RENDER_TEST_TEMP=$B/temp
}

limited() {
  local seconds=$1; shift
  if command -v timeout >/dev/null 2>&1; then
    timeout "$seconds" "$@"
    return
  fi
  # A watchdog stops the process this function started, and nothing else.
  "$@" &
  local pid=$! status
  (sleep "$seconds" && kill -9 "$pid" 2>/dev/null) </dev/null >/dev/null 2>&1 &
  local watchdog=$!
  wait "$pid"; status=$?
  # The sleep first: once the watchdog is gone it is no longer its child.
  pkill -P "$watchdog" 2>/dev/null; kill "$watchdog" 2>/dev/null; wait "$watchdog" 2>/dev/null
  return $status
}
