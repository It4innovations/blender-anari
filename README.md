# ANARI Render Engine for Blender

A Blender extension which renders with [ANARI](https://www.khronos.org/anari/) devices (Barney,
VisRTX, OSPRay, Visionaray, cyclesphi-anari, Mitsuba, MoonRay, ...). It comes with **helide**, the
reference CPU device of the ANARI SDK, so it renders right after the installation; other devices
are added by pointing the extension to their libraries.

## Requirements

* **Blender 5.2 or newer**, an official build from [blender.org](https://www.blender.org/download/).
* One of:
  * Windows 10/11, x64
  * macOS 13.3 or newer on Apple silicon (M1 and newer)
  * Linux x64 with glibc 2.28 or newer (any distribution the official Blender runs on)
* Nothing else for helide. Other devices need their own libraries, and their GPU and driver.

## Installation

### 1. Install Blender

* **Windows:** download the Windows installer from [blender.org/download](https://www.blender.org/download/)
  and run it.
* **macOS:** download *macOS Apple Silicon*, open the `.dmg` and drag *Blender* into
  *Applications*. The first start: right-click *Blender* in *Applications* > *Open*.
* **Linux:** download *Linux*, unpack it and start `blender` in the unpacked directory:

  ```sh
  tar xf blender-5.3.0-linux-x64.tar.xz
  ./blender-5.3.0-linux-x64/blender
  ```

### 2. Download the extension

From the [Releases](../../releases/latest) page download the zip of your system:

| System | File |
|---|---|
| Windows | `anari_render-<version>-windows_x64.zip` |
| macOS | `anari_render-<version>-macos_arm64.zip` |
| Linux | `anari_render-<version>-linux_x64.zip` |

**Do not unpack the zip.** Safari on macOS unpacks downloads by itself: if you get a folder instead
of a `.zip`, download it with another browser, or turn off *Safari > Settings > General > Open
"safe" files after downloading*.

### 3. Install it in Blender

1. Start Blender.
2. *Edit > Preferences > Get Extensions* (the menu of the Blender window, on macOS too).
3. Click the **v** arrow in the upper right corner > **Install from Disk...**, select the zip and
   click **Install from Disk**. (Dragging the zip into the Blender window does the same.)
4. In *Preferences > Add-ons* check that **ANARI Render Engine** and **Cycles Render Engine** are
   both enabled (they are after the installation; the engine uses the settings of Cycles).

### 4. Render

1. *Properties editor > Render Properties > Render Engine*: **ANARI (pynari)**.
2. **Device**: **helide**.
3. *Render > Render Image* (F12), or *Viewport Shading > Rendered* in the 3D viewport.

helide is a simple device for testing: it does not render like Cycles. For good images, add
another device (step 5).

### 5. Add other devices (optional)

1. Get the ANARI device, built for your system, with its libraries (`anari_library_<name>.dll`
   on Windows, `libanari_library_<name>.so` on Linux, `libanari_library_<name>.dylib` on macOS).
2. *Preferences > Add-ons > ANARI Render Engine*: in **Library Search Paths** enter the directories
   which contain these files, separated by `;`, for example
   `C:\anari\visrtx\bin;C:\anari\ospray\bin` or `/opt/anari/lib;/opt/anari/ospray/lib`.
3. The devices which were found are listed below. Choose one as **Device** in *Render Properties*.

Some devices take settings in **Parameters**, as `name=value` separated by `;`:
`renderer=quality` (VisRTX path tracer), `computeDevice=optix`, `cuda`, `metal` or `cpu`
(cyclesphi-anari), `mitsuba.variant=cuda_ad_rgb` (Mitsuba).

On Linux, a device which does not find the libraries it depends on needs them in
`LD_LIBRARY_PATH` before Blender starts: `LD_LIBRARY_PATH=/opt/anari/lib ./blender`.

### Update and uninstall

* **Update:** install the new zip in the same way, then **restart Blender**.
* **Uninstall:** *Preferences > Add-ons > ANARI Render Engine >* **v** *> Uninstall*, then
  restart Blender.

## When it does not work

| What happens | What to do |
|---|---|
| *pynari could not be loaded: its files are incomplete* | The extension was updated or re-enabled while in use. Restart Blender, then disable and enable it. |
| *pynari could not be loaded*, another message | The zip is for another system, or another add-on brings its own pynari: disable that add-on and restart Blender. |
| A device is missing in the list | Its directory is not in *Library Search Paths*, or a library it needs is missing. Start Blender from a terminal to see the messages, then click *Refresh Devices*. |
| *The device ... was not found* | The file was saved with a device this computer does not have. Choose another one. |
| *The Cycles add-on has the sampling settings* | Click *Enable Cycles* below the message. |
| The image is wrong | Start Blender from a terminal with the environment variable `ANARI_RENDER_TRACE=1`: the messages show what was sent to the device. |

## More

* [docs/USAGE.md](docs/USAGE.md): the settings, materials, debugging variables and limitations.
* [docs/INSTALL.md](docs/INSTALL.md): building the extension from source on Windows, Linux and
  macOS.
* [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): building a release, and the tests.
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works.
* [docs/SMOKE_TESTS.md](docs/SMOKE_TESTS.md): test results with all devices.

## License

MIT, see [LICENSE.md](LICENSE.md). Copyright (c) 2026 IT4Innovations, VSB - Technical University
of Ostrava.

Some files are not MIT; the SPDX header of each file says which license applies to it:

* Ports of Cycles keep the license of Cycles, Apache-2.0 (Blender Foundation, Blender Authors):
  `graph/` (but its `__init__.py`), most of `svm/`, `sync/blender.py`, `camera.py`, `data.py`,
  `geometry.py` and `shader.py`, `export/displace.py`, `export/material_math.py`,
  `export/rdla/float3.py` and `export/materialx/cycles_textures.py`.
* Third-party code inside some of them: `svm/noise.py` (Open Shading Language, BSD-3-Clause),
  `svm/sky_hosek_data.py` and the Hosek-Wilkie part of `svm/sky.py` (Lukas Hosek and Alexander
  Wilkie, BSD-3-Clause), the multiple scattering sky of `svm/sky.py` (Fernando García Liñán, MIT)
  and the smooth Voronoi of `svm/voronoi.py` (Inigo Quilez, MIT).
* No code of the GPL parts of Blender is used.
* The wheel bundles pynari (Ingo Wald and contributors, modified for this extension, branch
  `mjar/devel` of [github.com/jar091/pynari](https://github.com/jar091/pynari)), the ANARI SDK
  front-end and helide (The Khronos Group, with Embree of Intel), all Apache-2.0, and pybind11
  (Wenzel Jakob, BSD-3-Clause) compiled into pynari. Their license files and a NOTICE are in the
  `licenses` directory of the wheel's `dist-info`.

The license texts are in [anari_render/LICENSES](anari_render/LICENSES), so that they are part of
the built extension too.

## Acknowledgement

This work was also supported by the Ministry of Education, Youth and Sports of the Czech Republic
through the e-INFRA CZ (ID:90254).

## Development

AI agent harnesses were used for selected development, testing, and optimization tasks.
