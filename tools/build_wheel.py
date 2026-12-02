# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Make the wheel of the extension: pynari, the ANARI front-end and the helide device.

    python tools/build_wheel.py --pynari <directory of the module> --anari <directory of libanari> \\
        --source <pynari sources> --sdk <ANARI-SDK sources> --out anari_render/wheels

Run it on the platform the wheel is for (Windows, Linux and macOS were tested). It prints the
two lines of blender_manifest.toml which have to match, and writes them with
--update-manifest. The defaults are the paths of the Windows workspace.
"""

import argparse
import base64
import hashlib
import pathlib
import platform
import re
import sys
import zipfile

NAME = "pynari"
# Has to change with every change of the files: Blender does not replace a wheel of the same version.
VERSION = "1.4.2.post5"

# Platform of Blender, platform tag of the wheel, the module and the libraries: pairs of the name in
# the wheel and patterns to find the file. A wheel has no symbolic links, so the front-end is stored
# under the name which is linked against (its SONAME or install name).
PLATFORMS = {
    "windows-x64": ("win_amd64", "pynari*.pyd", (
        ("anari.dll", ("anari.dll",)),
        ("anari_library_helide.dll", ("anari_library_helide.dll",)))),
    "linux-x64": ("linux_x86_64", "pynari*.so", (
        ("libanari.so.0", ("libanari.so.0", "libanari.so.0.*", "libanari.so")),
        ("libanari_library_helide.so", ("libanari_library_helide.so",)))),
    "macos-arm64": ("macosx_13_3_arm64", "pynari*.so", (
        ("libanari.0.dylib", ("libanari.0.dylib", "libanari.0.*.dylib", "libanari.dylib")),
        ("libanari_library_helide.dylib", ("libanari_library_helide.dylib",)))),
}

METADATA = """Metadata-Version: 2.1
Name: pynari
Version: {version}
Summary: Python interface for the Khronos ANARI API, with the ANARI SDK front-end and helide
License: Apache-2.0
Requires-Python: >=3.13
Requires-Dist: numpy
"""

NOTICE = """pynari, with the ANARI front-end and the helide device, for the ANARI Render Engine.

pynari: Copyright 2024-2026 Ingo Wald and contributors. Apache-2.0. Modified by
IT4Innovations, VSB - Technical University of Ostrava (2026).
ANARI SDK (libanari, helide): Copyright 2021-2026 The Khronos Group. Apache-2.0. helide
contains Embree: Copyright 2009-2026 Intel Corporation. Apache-2.0.
pybind11: Copyright (c) 2016 Wenzel Jakob. BSD-3-Clause, see pybind11-LICENSE.
On Linux the libraries are built with zig and contain LLVM libc++ and libc++abi:
Apache-2.0 WITH LLVM-exception.

The Apache-2.0 license text is in ANARI-SDK-LICENSE.
"""

WHEEL = """Wheel-Version: 1.0
Generator: anari_render
Root-Is-Purelib: false
Tag: {tag}
"""


def this_platform():
    if sys.platform == "win32":
        return "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64"
    return "linux-x64" if platform.machine() in {"x86_64", "amd64"} else ""


def find(directory, patterns):
    for pattern in patterns:
        for path in sorted(pathlib.Path(directory).glob(pattern)):
            if path.is_file():
                return path
    sys.exit("{:s} not found in {:s}".format(" or ".join(patterns), str(directory)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pynari", default="F:/work/anari/build/pynari-blender/Release")
    parser.add_argument("--source", default="F:/work/anari/pynari")
    parser.add_argument("--anari", default="F:/work/anari/install/bin")
    parser.add_argument("--sdk", default="F:/work/anari/ANARI-SDK")
    parser.add_argument("--out", default="anari_render/wheels")
    parser.add_argument("--platform", default=this_platform(), choices=sorted(PLATFORMS))
    parser.add_argument("--manifest", default="anari_render/blender_manifest.toml")
    parser.add_argument("--update-manifest", action="store_true")
    args = parser.parse_args()

    platform_tag, module_pattern, libraries = PLATFORMS[args.platform]
    files = {}
    files["pynari/__init__.py"] = pathlib.Path(
        args.source, "pynari", "becomes.__init__.py").read_bytes().replace(b"\r\n", b"\n")
    module = find(args.pynari, (module_pattern,))
    if "313" not in module.name:
        sys.exit("{:s} is not for Python 3.13, the Python of Blender 5.2 and 5.3".format(
            module.name))
    files["pynari/" + module.name] = module.read_bytes()
    for name, patterns in libraries:
        files["pynari/" + name] = find(args.anari, patterns).read_bytes()
    tag = "cp313-cp313-" + platform_tag

    info = "{:s}-{:s}.dist-info/".format(NAME, VERSION)
    sdk = pathlib.Path(args.sdk)
    licenses = [("ANARI-SDK-LICENSE", sdk / "LICENSE")]
    licenses.extend(("ANARI-SDK-" + path.name, path) for path in (sdk / "LICENCES").glob("*")
                    if path.is_file())
    for name, path in licenses:
        files[info + "licenses/" + name] = path.read_bytes()
    # pybind11 is compiled into the module: its license has to come with it.
    try:
        import importlib.metadata
        pybind11 = importlib.metadata.distribution("pybind11")
        license_file = next(f for f in pybind11.files if f.name.upper().startswith("LICENSE"))
        files[info + "licenses/pybind11-LICENSE"] = pathlib.Path(
            pybind11.locate_file(license_file)).read_bytes()
    except (ImportError, importlib.metadata.PackageNotFoundError, StopIteration):
        sys.exit("pybind11 is not installed in this Python: run the script with the Python the "
                 "module was built with")
    files[info + "licenses/NOTICE"] = NOTICE.encode()
    files[info + "METADATA"] = METADATA.format(version=VERSION).encode()
    files[info + "WHEEL"] = WHEEL.format(tag=tag).encode()

    record = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append("{:s},sha256={:s},{:d}".format(name, digest, len(data)))
    record.append(info + "RECORD,,")
    files[info + "RECORD"] = ("\n".join(record) + "\n").encode()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "{:s}-{:s}-{:s}.whl".format(NAME, VERSION, tag)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            entry = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            # The libraries have to stay executable on Linux and macOS.
            entry.external_attr = 0o755 << 16
            archive.writestr(entry, data)
    print(path, path.stat().st_size)

    lines = ('platforms = ["{:s}"]'.format(args.platform),
             'wheels = ["./wheels/{:s}"]'.format(path.name))
    if args.update_manifest:
        manifest = pathlib.Path(args.manifest)
        text = manifest.read_text(encoding="utf-8")
        for line in lines:
            key = line.split(" ")[0]
            text = re.sub(r"(?m)^{:s} = .*$".format(key), lambda _match, line=line: line, text)
        manifest.write_text(text, encoding="utf-8", newline="\n")
        print("updated", manifest)
    else:
        print("blender_manifest.toml:", *lines, sep="\n  ")


if __name__ == "__main__":
    main()
