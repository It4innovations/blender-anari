#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# Mirror the working tree on another computer of the workspace, for tests there (Git Bash on
# Windows):
#   push_remote.sh <target>                       copy the tree
#   push_remote.sh <target> install [version ...]   and build the wheel, install the extension
#   push_remote.sh <target> run '<command>'       run a command in the copy, for example
#                                 push_remote.sh mac run 'bash tests/run_smoke_all.sh 5.3.0'
#
# Targets: mac (ssh name mac, workspace scratch/anari) and linux (ssh name amd, workspace
# /scratch/projects/anari). REMOTE_HOST and REMOTE_ROOT name others.
#
# The tracked and the untracked files are sent, the ignored ones are not, with the line endings of
# the repository. Nothing is written to the repository on Windows. The copy is
# <workspace>/blender-anari; its wheels and dist directories are kept, everything else is replaced.
# The other computer needs pynari built for Blender, see docs/INSTALL.md.
#
# The ssh of Git Bash has no access to the Windows ssh-agent: Windows OpenSSH is used.
set -e
case $1 in
  mac) HOST=mac; ROOT=scratch/anari ;;
  linux) HOST=amd; ROOT=/scratch/projects/anari ;;
  *) echo "usage: push_remote.sh mac|linux [install [version ...] | run '<command>']" >&2; exit 2 ;;
esac
shift
HOST=${REMOTE_HOST:-$HOST}; ROOT=${REMOTE_ROOT:-$ROOT}
SSH=${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}; SCP=${SCP:-/c/Windows/System32/OpenSSH/scp.exe}
OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
cd "$(dirname "$0")/.."

# remote <command>: in the copy, with the tools of the workspace and Homebrew in the path. The
# command travels encoded, so that no quoting is lost in the login shell.
remote() {
  local encoded
  encoded=$(printf '%s' "$*" | base64 -w 0)
  MSYS_NO_PATHCONV=1 "$SSH" "${OPTS[@]}" "$HOST" "cd $ROOT/blender-anari && \
export PATH=\$(cd .. && pwd -P)/tools/bin:/opt/homebrew/bin:\$PATH && echo $encoded | base64 -d | bash" \
    </dev/null 2> >(grep -v -E 'post-quantum|store now, decrypt later|server may need to be upgraded' >&2)
}

if [ "$1" = run ]; then
  shift
  remote "$*"
  exit
fi

# The tree of the working directory, made with a copy of the index and objects of its own.
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cp .git/index "$tmp/index"; mkdir "$tmp/objects"
export GIT_OBJECT_DIRECTORY="$tmp/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$(pwd)/.git/objects"
tree=$(GIT_INDEX_FILE="$tmp/index" sh -c 'git add -A . >/dev/null 2>&1; git write-tree')
git -c core.autocrlf=false archive --format=tar.gz -o "$tmp/tree.tgz" "$tree"
unset GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES

MSYS_NO_PATHCONV=1 "$SSH" "${OPTS[@]}" "$HOST" \
  "mkdir -p $ROOT/sync $ROOT/blender-anari/anari_render" </dev/null 2>/dev/null
MSYS_NO_PATHCONV=1 "$SCP" "${OPTS[@]}" -q "$(cygpath -w "$tmp/tree.tgz")" \
  "$HOST:$ROOT/sync/blender-anari.tgz" 2>/dev/null
remote 'set -e
find . -mindepth 1 -maxdepth 1 ! -name dist ! -name anari_render -exec rm -rf {} +
find anari_render -mindepth 1 -maxdepth 1 ! -name wheels -exec rm -rf {} +
tar xzf ../sync/blender-anari.tgz
# The disk of the Mac workspace is exFAT, which keeps extended attributes in files.
find . -name "._*" -type f -delete
echo "'"$HOST"': tree '"${tree:0:12}"', $(find . -type f | wc -l | tr -d " ") files"'

if [ "$1" = install ]; then
  shift
  # The manifest of the copy names the wheel of its platform.
  remote 'set -e
WS=$(cd .. && pwd -P)
$WS/build/pynari-venv/bin/python tools/build_wheel.py --pynari $WS/build/pynari-blender \
  --source $WS/pynari --anari $WS/install/lib --sdk $WS/ANARI-SDK --update-manifest | tail -1
bash tools/install_dev.sh '"$*"
fi
