# Smoke test results

The smoke tests of the internal renderer (`blenderphi/doc/anari/README.md`, section 4), run with
the extension: 160x120 pixels, 32 samples, RTX 2080 Ti and a 32-thread Xeon E5-2640 v3. How to run
them is in [DEVELOPMENT.md](DEVELOPMENT.md#tests).

The images are from Blender 5.2.1 on 2026-12-01. They were made while the extension was still
being worked on: most of them before instances were exported in one array. They are to be made
again with the final run, together with the tables of the metrics:

```bat
bash tests/run_smoke_all.sh 5.2.1
blender --background --factory-startup -noaudio --python tests/smoke_png.py -- <out>/5.2.1 <png>
python tests/smoke_montage.py <png> docs/images
python tests/smoke_tables.py <logs> 5.2.1
```

`tests/compare_smoke.py` compares a log with the one of the internal renderer.

In each sheet the first column is Cycles of Blender (the reference), the others are the ANARI
devices. Some tests have no reference image. Transparent pixels are shown over a checkerboard.

**Materials, textures and instancing** (`test_basic_render`, `test_instancing`, `test_texture`,
`test_texture_mapping`):

![Basic, instancing and texture tests](images/smoke_basic.png)

**Shader graphs, normal map, world, emission, camera and device denoiser** (`test_shader_graph`,
`test_normal_map`, `test_world_camera_ray`, `test_emissive_room`, `test_light_falloff`,
`test_camera_shift`, `test_camera_clip`, `test_device_denoiser`):

![Material, light and camera tests](images/smoke_materials.png)

**Lights** (`test_lights`: sun, area, point and spot light, each alone):

![Light tests](images/smoke_lights.png)

**Environment and background** (`test_environment_map`, `test_background`):

![Environment and background tests](images/smoke_environment.png)

**Object types** (`test_object_types`):

![Object type tests](images/smoke_objects.png)

What is seen in them and is a property of the device, as with the internal renderer:

* helide has no light sources, environment light, metals or clip planes.
* Mitsuba takes no textured emission (the dark squares of `graph_mix_shader`) and no normal maps.
* MoonRay has another noise pattern with the same statistics (`graph_noise_ramp`).
* Spot lights are point sources with a sharp edge on all devices but cyclesphi, MoonRay and OSPRay.
* Only cyclesphi and MoonRay take the falloff of a light from its node tree (`light_falloff`).
* VisRTX's default renderer and Visionaray do not render the glass (and VisRTX the metal) of the
  basic scene like Cycles.
* OSPRay shows a pale haze on textured surfaces seen at an angle.

## macOS

Run on 2026-12-02 on an Apple M4 (10 cores, 16 GB) with macOS 26.3, with the official Blender
5.3.0 and 5.2.1 and the devices of the workspace of `blenderphi/doc/anari/MACOS.md`. The wheel was
built as [INSTALL.md](INSTALL.md#macos) says. There are no images of these runs in this document.

```sh
bash tools/push_remote.sh mac install     # on Windows: copy the tree, build the wheel, install
bash tools/push_remote.sh mac run 'bash tests/run_smoke_all.sh 5.3.0'
```

**Smoke tests**, 18 tests each, the time is the one of the whole run:

| Configuration | Device parameters | Blender 5.3.0 | Blender 5.2.1 |
|---|---|---|---|
| `helide` | | 15 pass, 9 s | 15 pass, 10 s |
| `barney` (CPU) | | 18 pass, 10 s | 18 pass, 10 s |
| `cycles` | `computeDevice=cpu` | 18 pass, 8 s | 18 pass, 8 s |
| `cycles_metal` | `computeDevice=metal` | 18 pass, 29 s | 18 pass, 29 s |
| `visionaray` | | 18 pass, 9 s | not run |
| `ospray` | | 18 pass, 13 s | 18 pass, 13 s |
| `photon_cpu` | | 18 pass, 6 s | not run |
| `rpr_cpu` | `computeDevice=cpu` | 18 pass, 58 s | not run |
| `mitsuba` | `mitsuba.variant=llvm_ad_rgb` | 18 pass, 21 s | not run |
| `mitsuba_metal` | `mitsuba.variant=metal_ad_rgb` | 18 pass, 13 s | not run |
| `moonray` | | 18 pass, 18 s | 18 pass, 15 s |

* The three tests helide fails, with four failures, are the ones it fails on Windows
  (`test_camera_clip`, `test_environment_map` for both rotations, `test_light_falloff`): what the
  device does not have.
* The metrics of helide, cyclesphi on the CPU and OSPRay are the ones of Windows (36 of 36 within
  0.05, `tests/compare_smoke.py`), and so are the ones of cyclesphi on Metal and on the CPU, and
  the ones of both Blender versions.
* barney differs in `test_device_denoiser` only: its CPU build has no denoiser. MoonRay differs in
  `graph_noise_ramp` only (0.96 against 1.11), its own noise pattern.
* Radeon ProRender on Metal, Mitsuba with `scalar_rgb` and Photon on a GPU were not run.

**Other tests**, with Blender 5.3.0:

| Test | Result |
|---|---|
| `tests/test_graph.py`, `test_material.py`, `test_rdla.py`, `test_svm.py`, `test_bake.py` | pass |
| `tests/blender_test_graph.py` (the node types, no demo files) | 0 failures |
| `tests/blender_test_svm.py` | 724 configurations, 0 failures |
| `tests/blender_test_materialx.py` (its own test) | pass |
| `tests/blender_test_rdla.py` | not run: it needs the text of the internal renderer |
| `tests/blender_test_errors.py` | pass; the installation still loads afterwards, unlike on Windows |
| `tests/persistent_test.py` with helide, cyclesphi, barney | pass; no difference with helide and cyclesphi, noise only with barney |
| `tests/settings_test.py` with helide | the 29 lines of numbers are the ones of Windows |
| `tests/run_scene.sh classroom` | barney: brightness ratio 0.843, relative difference 0.482 (Windows: 0.842, 0.479); cyclesphi on the CPU and on Metal: 1.020, 0.173 (Windows with OptiX: 1.020, 0.173) |
| `tests/run_viewport.sh barney` (in a window) | pass: 12 draws per second, helide renders 0.06 s after it was chosen, barney 0.17 s after the change back, the scene data is kept |
| `tests/run_viewport.sh cycles_metal` with the classroom | pass: barney renders 0.54 s after it was chosen, cyclesphi 0.54 s after the change back |
| `tests/run_ui.sh` (in a window) | pass |

**Time of loading the classroom** (`tests/run_bench.sh 5.3.0 classroom barney helide barney`), next
to the Windows computer of this document (a Xeon E5-2640 v3 from 2014, so the numbers compare the
computers, not the platforms):

| Step | macOS, M4 | Windows |
|---|---|---|
| Synchronization | 0.11 s | 0.62 s |
| First export, barney | 1.9 s | 7.1 s |
| First frame, barney | 0.31 s | 1.1 s |
| Update without changes | 0.02 s | 0.09 s |
| Export of a moved object | 0.05 s | 0.13 s |
| Export for another device (helide) | 0.12 s | 0.52 s |
| Export for the first device again | 0.12 s | not measured |

## Linux

Run on 2026-12-02 on Ubuntu 26.04 (glibc 2.43, GCC 15.2): an AMD Ryzen 5 3600 (6 cores) with
60 GB, a Radeon and an Intel Arc GPU and none of NVIDIA, without a desktop session. The official
Blender 5.3.0 and 5.2.1; the ANARI SDK and the devices were built for this run in a new workspace
with the scripts of `blenderphi/doc/anari/LINUX.md` (barney with its CPU back end, cyclesphi
without OptiX), the wheel as [INSTALL.md](INSTALL.md#linux) says. There are no images of these
runs in this document.

```sh
bash tools/push_remote.sh linux install   # on Windows: copy the tree, build the wheel, install
bash tools/push_remote.sh linux run 'bash tests/run_smoke_all.sh 5.3.0'
```

**Smoke tests**, 18 tests each, the time is the one of the whole run:

| Configuration | Device parameters | Blender 5.3.0 | Blender 5.2.1 |
|---|---|---|---|
| `helide` | | 15 pass, 12 s | 15 pass, 11 s |
| `barney` (CPU) | | 18 pass, 16 s | 18 pass, 16 s |
| `cycles` | `computeDevice=cpu` | 18 pass, 13 s | 18 pass, 13 s |
| `visionaray` | | 18 pass, 18 s | 18 pass, 18 s |
| `ospray` | | 18 pass, 18 s | 18 pass, 18 s |

* helide fails the three tests it fails on Windows and macOS.
* The metrics of helide, cyclesphi and OSPRay are the ones of Windows, the ones of barney and
  Visionaray the ones of macOS (36 of 36 within 0.05), and both Blender versions give the same.
  OSPRay passes `test_object_types`, in whose volume it crashed with the internal renderer on
  the Linux computer of `LINUX.md`.
* Not built on this computer, so not run: VisRTX and everything else which needs CUDA or OptiX,
  Mitsuba, Photon, Radeon ProRender and MoonRay.

**Other tests**, with Blender 5.3.0:

| Test | Result |
|---|---|
| `tests/test_graph.py`, `test_material.py`, `test_rdla.py`, `test_svm.py`, `test_bake.py` | pass |
| `tests/blender_test_graph.py` (the node types, no demo files) | 0 failures |
| `tests/blender_test_svm.py` | 724 configurations, 0 failures |
| `tests/blender_test_materialx.py` (its own test) | pass |
| `tests/blender_test_rdla.py` | not run: it needs the text of the internal renderer |
| `tests/blender_test_errors.py` | pass; the installation still loads afterwards |
| `tests/persistent_test.py` with helide, cyclesphi, barney | pass; no difference with helide and cyclesphi, noise only with barney |
| `tests/settings_test.py` with helide | the 29 lines of numbers are the ones of Windows |
| `tests/run_scene.sh classroom` | barney: brightness ratio 0.843, relative difference 0.480; cyclesphi: 1.020, 0.173, as on Windows and macOS |
| `tests/run_viewport.sh`, `tests/run_ui.sh` (in a window) | not run: nobody is logged in at the computer. A try with a GNOME Shell without a screen (`gnome-shell --headless`) did not get Blender to draw |

**Time of loading the classroom** (`tests/run_bench.sh 5.3.0 classroom barney helide barney`):

| Step | Ubuntu, Ryzen 5 3600 |
|---|---|
| Synchronization | 0.32 s |
| First export, barney | 3.6 s |
| First frame, barney | 0.55 s |
| Update without changes | 0.05 s |
| Export of a moved object | 0.08 s |
| Export for another device (helide) | 0.29 s |
| Export for the first device again | 0.26 s |
