#!/bin/bash
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT
#
# The packages of a release, one zip per platform, for the Releases page:
#   build_release.sh <wheel> [<wheel> ...]
# Each wheel is the one of a platform (tools/build_wheel.py on that platform; for Linux the build
# for glibc 2.28, see docs/INSTALL.md). The extension is staged in dist/stage with a
# manifest which names all wheels, the repository is not changed. The zips are written to
# dist by `extension build --split-platforms`: anari_render-<version>-<platform>.zip. Other zips
# in dist (the one of tools/install_dev.sh) are removed, so that only the release is there.
# Files of the extension which git does not know (ignored or untracked and excluded) are left out.
set -e
cd "$(dirname "$0")/.."
. tests/env.sh
[ $# -gt 0 ] || { echo "usage: build_release.sh <wheel> [<wheel> ...]" >&2; exit 2; }
BLENDER=$(blender_binary ${RELEASE_BLENDER:-5.3.0})
out=dist
stage=$out/stage/anari_render
rm -rf "$out/stage" "$out"/*.zip
mkdir -p "$stage/wheels"

# The tracked and the new files of the extension, as they are in the working tree.
git ls-files --cached --others --exclude-standard -z anari_render | while IFS= read -r -d '' file; do
  [ -f "$file" ] || continue
  mkdir -p "$out/stage/$(dirname "$file")"
  cp "$file" "$out/stage/$file"
done
rm -rf "$stage/wheels"/*
for wheel in "$@"; do
  cp "$wheel" "$stage/wheels/"
done

# platforms and wheels of the manifest, from the platform tags of the wheels.
python - "$stage/blender_manifest.toml" "$@" <<'EOF'
import os
import re
import sys

manifest, wheels = sys.argv[1], [os.path.basename(path) for path in sys.argv[2:]]
TAGS = (("win_amd64", "windows-x64"), ("macosx_", "macos-arm64"), ("linux_x86_64", "linux-x64"),
        ("manylinux", "linux-x64"))
platforms = []
for wheel in wheels:
    tag = wheel[:-len(".whl")].rsplit("-", 1)[-1]
    names = [name for prefix, name in TAGS if tag.startswith(prefix) or prefix in tag]
    if not names:
        sys.exit("no platform for the wheel " + wheel)
    if names[0] in platforms:
        sys.exit("two wheels for " + names[0])
    platforms.append(names[0])
text = open(manifest, encoding="utf-8").read()
lines = {
    "platforms": "platforms = [{:s}]".format(", ".join('"{:s}"'.format(p) for p in platforms)),
    "wheels": "wheels = [{:s}]".format(", ".join('"./wheels/{:s}"'.format(w) for w in wheels)),
}
for key, line in lines.items():
    text, count = re.subn(r"(?m)^{:s} = .*$".format(key), lambda _m, line=line: line, text)
    if count != 1:
        sys.exit("no line '{:s} = ' in the manifest".format(key))
open(manifest, "w", encoding="utf-8", newline="\n").write(text)
print(*lines.values(), sep="\n")
EOF

"$BLENDER" --factory-startup --command extension build --source-dir "$stage" --output-dir "$out" \
  --split-platforms
for zip in "$out"/*.zip; do
  "$BLENDER" --factory-startup --command extension validate "$zip" | tail -1
done
rm -rf "$out/stage"
ls -l "$out"
