# Development

## Building

On Windows:

```bat
powershell -File tools/build_pynari.ps1
python tools/build_wheel.py --update-manifest
blender --factory-startup --command extension validate anari_render
blender --factory-startup --command extension build --source-dir anari_render --output-dir dist
```

`tools/install_dev.sh` builds the zip and installs it for tests, in resource directories apart
from the ones of the user. On Linux and macOS the wheel is built with CMake, see
[INSTALL.md](INSTALL.md); the manifest in the repository names the wheel of Windows,
`tools/build_wheel.py --update-manifest` writes the one of the platform it runs on.

The extension needs the functions added to pynari on the branch `mjar/devel` of
[github.com/jar091/pynari](https://github.com/jar091/pynari) (raw arrays and parameters,
properties, unset, asynchronous frames, all frame channels, the message queue, and fatal errors
which do not end the process).

## Release

A release has one zip per platform, each with the wheel of its platform:

1. Build the wheels: on Windows `python tools/build_wheel.py`, on macOS as in
   [INSTALL.md](INSTALL.md#macos), on Linux with `tools/build_wheel_glibc228.sh` (zig, for
   glibc 2.28: a wheel built with the GCC of a new distribution only loads on that one). Raise
   `VERSION` in `tools/build_wheel.py` whenever the files of the wheel change: Blender does not
   replace a wheel of the same version.
2. Put the three wheels on Windows and run
   `bash tools/build_release.sh <windows wheel> <macOS wheel> <Linux wheel>`. It stages the
   extension with a manifest which names all wheels, runs `extension build --split-platforms` and
   validates the zips: `dist/anari_render-<version>-windows_x64.zip`, `-macos_arm64.zip` and
   `-linux_x64.zip`, for the Releases page.

## Tests

| Script | Checks |
|---|---|
| `tests/run_smoke.sh`, `run_smoke_all.sh` | The smoke tests of the internal renderer: small scenes against Cycles |
| `tests/run_scene.sh` | The demo scenes of blender.org against Cycles |
| `tests/run_viewport.sh` | The viewport in a window: orbit, edits, undo, denoising, another device and back |
| `tests/run_ui.sh` | The editors, nodes and panels Blender shows for the engine, in a window |
| `tests/material_types.py` | Materials the smoke tests do not cover, for comparing with the internal renderer: displacement, adaptive subdivision, attributes, glass, subsurface, coat, volumes in meshes |
| `tests/settings_test.py` | What the render settings change, for comparing with the internal renderer |
| `tests/persistent_test.py` | An animation with *Persistent Data* gives the frames of one without: moving and deforming objects, animated material and world |
| `tests/run_bench.sh` | Where the time goes: synchronization, export, first frames, an update without changes, a moved object and a change of the device |
| `tests/blender_test_errors.py` | Errors end a render with a message, never Blender |
| `tests/blender_test_*.py`, `tests/test_*.py` | Units: graphs, evaluator, MaterialX, RDLA, materials |

The tests are the same on Windows, Linux and macOS. What differs is in one file per system,
`tests/platform/windows.sh`, `linux.sh` and `macos.sh`: the workspace, the Blender of a version,
where the devices are installed, which configurations exist there (`cycles_optix` and
`visrtx_quality` on Windows, `cycles_metal` and `mitsuba_metal` on macOS, ...) and the environment
of a run. `tests/env.sh` reads the one of the system it runs on and has what is common;
`ANARI_WS` and `ANARI_BLENDER` name another workspace and another Blender. A configuration whose
library is not installed is skipped.

`tools/push_remote.sh mac|linux` copies the working tree from Windows to the test computer of
that system, installs it there and runs commands in it.

The results with images of all devices, and the results on macOS and Linux, are in
[SMOKE_TESTS.md](SMOKE_TESTS.md).
