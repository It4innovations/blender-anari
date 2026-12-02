# Building and installing from source

To install a release, follow the [README](../README.md#installation): the zips on the Releases
page need no building. This page is for building the extension from source.

| Platform | State |
|---|---|
| Windows 10/11, x64 | Built and tested with Blender 5.2.1 and 5.3.0 |
| Linux, x64 | Built and tested with Blender 5.2.1 and 5.3.0 (Ubuntu 26.04, CPU devices), see [Linux](#linux) |
| macOS, Apple silicon | Built and tested with Blender 5.2.1 and 5.3.0 (macOS 26.3, Apple M4), see [macOS](#macos) |

Requirements on all platforms:

* Blender 5.2 or newer. The official builds have Python 3.13, which the compiled part of the
  extension is made for.
* The *Cycles Render Engine* add-on enabled (it is by default): the engine shares its settings.
* For any device but helide: the ANARI libraries of that device, and the GPU and driver it needs.
  The extension brings helide, a small CPU device which is made for testing and does not render
  like Cycles.

## Windows

### 1. Install

1. Get `anari_render-<version>.zip`. Do not unpack it. (How to build it: [Building on
   Windows](#building-on-windows).)
2. In Blender open *Edit > Preferences > Get Extensions*, click the arrow in the upper right corner
   and choose **Install from Disk...**. Select the zip file. Dragging the file into the Blender
   window does the same.
3. The extension is enabled after the installation. If not, enable **ANARI Render Engine** in
   *Preferences > Add-ons*.

Or from the command line:

```bat
"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --command extension install-file ^
  -r user_default -e anari_render-0.1.0.zip
```

### 2. Add devices

In *Preferences > Add-ons > ANARI Render Engine*, set **Library Search Paths** to the directories
with the `anari_library_<name>.dll` files, separated by `;`, for example:

```
C:\anari\install\bin;C:\anari\install\mitsuba\bin;C:\anari\install\moonray\bin;C:\anari\install\ospray\bin;C:\anari\install\rpr\bin;C:\anari\install\photon\bin
```

The preferences list the devices which were found. `PATH` does not have to be changed. Of two
builds of a device with the same library name only one can be used (Photon for GPU or CPU, VisRTX
with or without MDL): add the directory of one of them, or put it first.

### 3. Render

*Render Properties > Render Engine* > **ANARI (pynari)**, then choose the **Device**. Some devices
take parameters in *Parameters*:

| Device | Parameters |
|---|---|
| cycles | `computeDevice=optix`, `cuda` or `cpu` |
| visrtx | `renderer=quality`, the path tracer; without it the renderer is the interactive one |
| mitsuba | `mitsuba.variant=cuda_ad_rgb`, `llvm_ad_rgb` or `scalar_rgb` |
| rpr | `computeDevice=gpu`, `cpu` or `gpu+cpu` |

### Building on Windows

Needs Visual Studio 2022, CMake 3.28 or newer, Python 3.13 with numpy and pybind11, an installed
ANARI SDK 0.17 with helide, and pynari with the changes this extension needs. The paths in the two
scripts are the ones of the workspace; both take others as parameters.

```bat
powershell -ExecutionPolicy Bypass -File tools\build_pynari.ps1
python tools\build_wheel.py --update-manifest
blender --factory-startup --command extension validate anari_render
blender --factory-startup --command extension build --source-dir anari_render --output-dir dist
```

The result is `dist\anari_render-<version>.zip`.

## Linux

Tested on Ubuntu 26.04 (glibc 2.43, GCC 15.2, an AMD Ryzen 5 3600 without a GPU of NVIDIA) with
the official Blender 5.2.1 and 5.3.0 and with helide, barney (CPU), cyclesphi (CPU), Visionaray
(CPU) and OSPRay, built as `blenderphi/doc/anari/LINUX.md` says. The results are in
[SMOKE_TESTS.md](SMOKE_TESTS.md#linux). The devices which need CUDA or OptiX (VisRTX, the GPU
builds of the others), Mitsuba, Photon, Radeon ProRender and MoonRay were not built there, and
nothing was run in a window.

The extension is Python, only the wheel with pynari, the ANARI front-end and helide is compiled.

### 1. Build the wheel

* pynari has to be the one with the changes of this extension. They are on the branch `mjar/devel`
  of the Windows workspace and not committed yet.
* Python has to be **3.13**, with its headers. The Python inside of Blender has none, and the one
  of the distribution may be another version (3.14 on Ubuntu 26.04, without `venv`).
  [uv](https://docs.astral.sh/uv/) brings a Python 3.13 without installing anything in the system:
  `uv venv --python 3.13 $WS/build/pynari-venv` and
  `uv pip install --python $WS/build/pynari-venv/bin/python numpy pybind11` instead of the first
  two lines below.

```sh
# ANARI SDK 0.17 with helide, installed in $WS/install, see blenderphi/doc/anari/LINUX.md
python3.13 -m venv $WS/build/pynari-venv
$WS/build/pynari-venv/bin/python -m pip install numpy pybind11

cmake -S $WS/pynari -B $WS/build/pynari-blender -DCMAKE_BUILD_TYPE=Release \
  -Danari_DIR=$WS/install/lib/cmake/anari-0.17.0 \
  -DPYNARI_USE_INSTALLED_PYBIND=ON \
  -Dpybind11_DIR=$($WS/build/pynari-venv/bin/python -m pybind11 --cmakedir) \
  -DPython_EXECUTABLE=$WS/build/pynari-venv/bin/python -DPYBIND11_FINDPYTHON=ON \
  -DPYNARI_ENABLE_CUDA=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build $WS/build/pynari-blender --parallel
```

`CMAKE_INSTALL_RPATH` lets the module find `libanari.so.0` next to itself. The module is taken
from the build directory, so `CMAKE_BUILD_WITH_INSTALL_RPATH` has to be on: without it the module
looks for the library in `$WS/install/lib` only (`readelf -d pynari*.so | grep RUNPATH` shows it),
and the wheel works on no other computer.

### 2. Build and install the extension

```sh
cd blender-anari
python3 tools/build_wheel.py --pynari $WS/build/pynari-blender --source $WS/pynari \
  --anari $WS/install/lib --sdk $WS/ANARI-SDK --update-manifest
blender --command extension build --source-dir anari_render --output-dir dist
blender --command extension install-file -r user_default -e dist/anari_render-0.1.0.zip
```

`--update-manifest` writes the platform (`linux-x64`) and the wheel of Linux into
`blender_manifest.toml`, which names the ones of Windows in the repository. Or install the zip in
Blender, as on Windows. A wheel built with the GCC of a new distribution needs the glibc of that
distribution (2.43 on Ubuntu 26.04). The wheel of a release is built with
`tools/build_wheel_glibc228.sh` instead: zig for glibc 2.28 and a static libc++, so it loads on
every Linux the official Blender runs on ([DEVELOPMENT.md](DEVELOPMENT.md#release)).

### 3. Add devices

**Library Search Paths** holds the directories with the `libanari_library_<name>.so` files,
separated by `;` (not `:`):

```
/path/to/install/lib;/path/to/install/ospray/lib;/path/to/install/mitsuba/lib;/path/to/install/rpr/lib;/path/to/install/moonray/lib
```

The devices which were tested were found and loaded with the search paths alone, with an empty
`LD_LIBRARY_PATH`: cyclesphi uses the libraries Blender has loaded, OSPRay finds its run time next
to the device. A device which does not find the libraries it depends on needs `LD_LIBRARY_PATH`,
set before Blender starts:

```sh
LD_LIBRARY_PATH=/path/to/install/lib:/path/to/install/mitsuba/lib blender
```

Parameters of the devices which differ from Windows:

| Device | Parameters |
|---|---|
| cycles | `computeDevice=cpu`, or `optix` and `cuda` with a build for them. The build without them took `computeDevice=optix` without an error and rendered, on a computer which has no such GPU |
| mitsuba | `mitsuba.variant=llvm_ad_rgb` without a GPU of NVIDIA (not tried with the extension) |

## macOS

Tested on an Apple M4 with macOS 26.3 and the official Blender 5.2.1 and 5.3.0, with the devices
of the workspace of `blenderphi/doc/anari/MACOS.md`: helide, barney, cyclesphi (CPU and Metal),
Visionaray, OSPRay, Photon, Radeon ProRender (CPU), Mitsuba (LLVM and Metal) and MoonRay. The
results are in [SMOKE_TESTS.md](SMOKE_TESTS.md#macos). There is no VisRTX and no CUDA or OptiX;
cyclesphi and Mitsuba run on Metal, the other devices on the CPU.

The extension is Python, only the wheel with pynari, the ANARI front-end and helide is compiled.

### 1. Build the wheel

Needs Xcode, CMake and Python 3.13 (for example from Homebrew), an installed ANARI SDK 0.17 with
helide (`blenderphi/doc/anari/MACOS.md`, `pynari/doc/macos`), and pynari with the changes of this
extension. The SDK and the devices are built for macOS 13.3.

```sh
python3.13 -m venv $WS/build/pynari-venv
$WS/build/pynari-venv/bin/python -m pip install numpy pybind11

cmake -S $WS/pynari -B $WS/build/pynari-blender -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=13.3 \
  -Danari_DIR=$WS/install/lib/cmake/anari-0.17.0 \
  -DPYNARI_USE_INSTALLED_PYBIND=ON \
  -Dpybind11_DIR=$($WS/build/pynari-venv/bin/python -m pybind11 --cmakedir) \
  -DPython_EXECUTABLE=$WS/build/pynari-venv/bin/python -DPYBIND11_FINDPYTHON=ON \
  -DPYNARI_ENABLE_CUDA=OFF -DCMAKE_INSTALL_RPATH=@loader_path -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build $WS/build/pynari-blender --parallel
```

`CMAKE_INSTALL_RPATH` lets the module find `libanari.0.dylib` next to itself. The module is taken
from the build directory, so `CMAKE_BUILD_WITH_INSTALL_RPATH` has to be on: without it the module
looks for the library in `$WS/install/lib` only (`otool -l pynari*.so | grep -A2 LC_RPATH` shows
it), and the wheel works on no other computer.

### 2. Build and install the extension

```sh
cd blender-anari
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
python3 tools/build_wheel.py --pynari $WS/build/pynari-blender --source $WS/pynari \
  --anari $WS/install/lib --sdk $WS/ANARI-SDK --update-manifest
$BLENDER --command extension build --source-dir anari_render --output-dir dist
$BLENDER --command extension install-file -r user_default -e dist/anari_render-0.1.0.zip
```

`--update-manifest` writes the platform (`macos-arm64`) and the wheel of the Mac into
`blender_manifest.toml`, which names the ones of Windows in the repository. Or install the zip in
Blender, as on Windows.

A wheel which was downloaded instead of built may be blocked by Gatekeeper, as the libraries are
not signed.

### 3. Add devices

**Library Search Paths** holds the directories with the `libanari_library_<name>.dylib` files,
separated by `;`:

```
/path/to/install/lib;/path/to/install/ospray/lib;/path/to/install/rpr/lib;/path/to/install/photon_cpu/lib;/path/to/install/mitsuba/lib;/path/to/install/moonray/lib
```

The devices of the workspace were found and loaded with the search paths alone, without
`DYLD_LIBRARY_PATH`: they find the libraries they depend on through the paths they were linked
with. A device which does not needs `DYLD_LIBRARY_PATH`. macOS removes the variable when a
program is started through a system binary: start the binary in `Blender.app/Contents/MacOS`
directly, from the shell the variable was set in.

Parameters of the devices which differ from Windows:

| Device | Parameters |
|---|---|
| cycles | `computeDevice=metal` or `cpu` |
| mitsuba | `mitsuba.variant=metal_ad_rgb`, `llvm_ad_rgb` or `scalar_rgb` |
| rpr | `computeDevice=cpu`. On Metal the device renders wrong images (`blenderphi/doc/anari/MACOS.md`), which was not tried with the extension |

## Updating and removing

* **Update:** install the new zip over the old one, then **restart Blender**. Libraries which are
  in use can't be replaced on Windows.
* **Remove:** *Preferences > Add-ons > ANARI Render Engine > Uninstall*, and restart Blender.

## When it does not work

| What happens | What to do |
|---|---|
| *pynari could not be loaded: its files are incomplete* | The extension was updated, or disabled and enabled, while it was in use. Restart Blender, then disable and enable it. |
| *pynari could not be loaded: version without the functions this add-on needs* | Another add-on brings a pynari of its own, which is used instead. Disable that add-on and restart Blender. |
| *pynari could not be loaded*, with an error of the system | The wheel is for another platform or Python version. `python_version` of Blender has to be 3.13. |
| A device is missing in the list | The directory is not in the search paths, or a library it needs is missing. Start Blender from a terminal and look for messages about the library; then *Refresh Devices*. |
| *The device ... was not found* when rendering | The file was saved with a device which this computer does not have. Choose another one. |
| *The Cycles add-on has the sampling settings* | Enable the Cycles add-on with the button below the message. |
| The render is wrong or an error appears | Start Blender from a terminal with `ANARI_RENDER_TRACE=1`: the messages show what was sent to the device. |

On Windows the environment variable is set with `set ANARI_RENDER_TRACE=1` in a command prompt
before `blender.exe` is started there.
