# Using the ANARI Render Engine

How to install it is in the [README](../README.md#installation).

| | |
|---|---|
| Extension | id `anari_render`, engine `ANARI_RENDER`, shown as **ANARI (pynari)** |
| Devices in the extension | helide, the reference device of the ANARI SDK |
| Devices through the search paths | barney, cyclesphi-anari, VisRTX, Visionaray, OSPRay, Photon, Radeon ProRender, MoonRay, Mitsuba and any other ANARI library |

It is an external render engine written in Python on top of
[pynari](https://github.com/jar091/pynari): the port of the ANARI device which was built into
Cycles in the blenderphi branch, with the same export and the same materials, for the official
builds of Blender.

## Settings

* *Preferences > Add-ons > ANARI Render Engine > Library Search Paths*: the directories with the
  `anari_library_<name>` files of other devices (`libanari_library_<name>` on Linux and macOS),
  separated by `;`. *Additional Libraries* names libraries which are not among the known ones.
* *Render Properties > Render Engine*: **ANARI (pynari)**, then the **Device**.
* *Parameters* are `name=value` pairs separated by `;` which are set on the device
  (`computeDevice=optix` or `metal`, `mitsuba.variant=cuda_ad_rgb`, ...). `renderer=<subtype>`
  selects the renderer (`renderer=quality` for VisRTX).
* The sampling, light path, film, object, light and world settings are the ones of Cycles: the
  *Cycles Render Engine* add-on, which comes with Blender, has to be enabled.

| Device | Parameters |
|---|---|
| cycles | `computeDevice=optix`, `cuda`, `metal` or `cpu` |
| visrtx | `renderer=quality`, the path tracer; without it the renderer is the interactive one |
| mitsuba | `mitsuba.variant=cuda_ad_rgb`, `metal_ad_rgb`, `llvm_ad_rgb` or `scalar_rgb` |
| rpr | `computeDevice=gpu`, `cpu` or `gpu+cpu` (`cpu` on macOS) |

Of two builds of a device with the same library name only one can be used (Photon for GPU or
CPU, VisRTX with or without MDL): add the directory of one of them, or put it first.

## Materials

Devices which evaluate shader graphs get the whole node graph as text (Cycles XML, MaterialX or
RDLA); all others get one physically based material, flattened from the nodes. *Materials >
Flattened* forces the latter. MaterialX needs a device which takes it; a VisRTX build without
MDL gets flattened materials.

## Viewport and animations

Another device, or other settings of it, in a viewport which is rendering only exports the scene
again: what was read from Blender and what was baked for the materials is kept. *Render >
Performance > Persistent Data* keeps the device with the scene on it between the frames of an
animation and between renders, and only what changed is sent again.

## Environment variables for debugging

| Variable | Effect |
|---|---|
| `ANARI_RENDER_TRACE=1` | Trace the synchronization and the export |
| `ANARI_RENDER_GRAPH_DUMP=<directory>` | Write the text of every exported shader graph to a file |
| `ANARI_RENDER_GRAPH_FORMAT=cyclesXml\|materialx\|rdla` | Force a graph format; empty for none |
| `ANARI_RENDER_DEVICE_PARAMETERS` | Device parameters in addition to the ones of the scene |
| `ANARI_RENDER_DEVICE_ACCUMULATION=0\|1` | Override whether the device accumulates samples |
| `ANARI_RENDER_NO_EMISSION_SAMPLING=1` | Do not ask devices to sample emitting surfaces |
| `ANARI_RENDER_IMAGE_CACHE_MB=<megabytes>` | Pixels of images kept in memory between updates (1024), so that files are not read again for another device or a changed material |

On Windows a variable is set with `set ANARI_RENDER_TRACE=1` in a command prompt before
`blender.exe` is started there.

## Limitations

The limitations of the internal renderer apply (`doc/anari` in blenderphi): no motion blur, no
light linking, shadow catchers or holdouts, no UDIM textures on flattened materials, four to
eight attributes per material. In addition:

* Values which the internal renderer evaluates with the Cycles kernel (baked colors, world
  shaders) are evaluated with numpy, which is slower.
* Adaptive subdivision divides the triangles of a mesh evenly instead of dicing every patch: the
  result is as fine as the dicing rate asks for where the mesh is largest in the image, at most
  four million triangles. The surface between the vertices is not the limit surface.
* Particle hair of the old particle system is read key by key, which is slow: 70 of the 113 seconds
  of the synchronization of Cosmos Laundromat (measured with the profiler on).
* Object and instancer attributes of the Attribute node are not exported (nor by the internal
  renderer).
* Settings of Cycles which no ANARI device takes are shown and have no effect, as in the internal
  renderer: adaptive sampling, path guiding, the seed and scrambling distance, light and
  transparent minimum bounces, transparent glass, caustics per object, motion blur, volume steps.
* The viewport shows the combined image only (no *Render Pass*), and is denoised on the CPU with
  OpenImageDenoise whatever denoiser is selected.
* A device without albedo and normal channels is denoised by color alone. The internal renderer
  passes black images instead, which blurs textures.
* Only the passes Combined, Depth, Normal, Object and Material Index, the sample count and the
  denoising passes are written.
* Windows does not replace libraries which are in use: after the extension was disabled, enabled
  or updated in a running Blender, restart it. If the preferences say that the files of pynari are
  incomplete, disable and enable the extension after the restart.
