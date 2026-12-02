# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

# Render settings which the engine shares with Cycles: what each of them changes in the image, with
# the internal renderer and with the extension. The numbers of both have to be the same.
# blender -b --factory-startup --python settings_test.py -- internal|external <library> [<parameters>]

import math
import os
import sys

import addon_utils
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
PATHS = os.environ.get("ANARI_RENDER_TEST_LIBRARIES", "F:/work/anari/install/bin")
addon_utils.enable("cycles", default_set=True)
if argv[0] == "internal":
    addon_utils.enable("anari", default_set=True)
    bpy.context.preferences.addons["anari"].preferences.library_search_paths = PATHS
    import _cycles
    ENGINE = 'ANARI'
    DEVICE = [d[0] for d in _cycles.anari_devices() if d[2].startswith(argv[1])][0]
else:
    MODULE = "bl_ext.user_default.anari_render"
    addon_utils.enable(MODULE, default_set=True)
    bpy.context.preferences.addons[MODULE].preferences.library_search_paths = PATHS
    from bl_ext.user_default.anari_render import properties
    ENGINE = 'ANARI_RENDER'
    DEVICE = [d.id for d in properties.available_devices() if d.name == argv[1]][0]

scene = bpy.context.scene


def build():
    for collection in (bpy.data.objects, bpy.data.materials, bpy.data.images):
        for item in list(collection):
            collection.remove(item)
    image = bpy.data.images.new("Checker", 256, 256)
    y, x = np.mgrid[0:256, 0:256]
    pixels = np.ones((256, 256, 4), dtype=np.float32)
    pixels[..., :3] = ((x // 4 + y // 4) % 2)[..., None] * 0.8 + 0.1
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    material = bpy.data.materials.new("M")
    tree = material.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
    bpy.ops.mesh.primitive_plane_add(size=6)
    bpy.context.object.data.materials.append(material)
    for i in range(5):
        bpy.ops.mesh.primitive_cube_add(size=0.8, location=(i * 3.0 - 6.0, i * 4.0 - 4.0, 0.5))
    bpy.ops.object.volume_add()
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.location = (0, -8, 4)
    camera.rotation_euler = (math.radians(65), 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN'))
    sun.data.energy = 3.0
    sun.rotation_euler = (0.7, 0.2, 0.0)
    scene.collection.objects.link(sun)
    for obj in scene.objects:
        obj.cycles.use_camera_cull = obj.cycles.use_distance_cull = True


def render():
    path = os.path.join(bpy.app.tempdir, "settings.exr")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path, check_existing=False)
    pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(image.size[1], image.size[0], 4)
    bpy.data.images.remove(image)
    return pixels


build()
scene.render.engine = ENGINE
settings = scene.anari if ENGINE == 'ANARI' else scene.anari_render
settings.device_id = DEVICE
settings.device_parameters = argv[2] if len(argv) > 2 else ""
scene.render.resolution_x, scene.render.resolution_y = 160, 120
scene.render.image_settings.file_format = 'OPEN_EXR'
cycles = scene.cycles
cycles.samples, cycles.use_denoising, cycles.use_adaptive_sampling = 16, False, False
layer = scene.view_layers[0]


def case(name, *changes):
    """Set attributes, render, set them back."""
    old = []
    for owner, attribute, value in changes:
        old.append((owner, attribute, getattr(owner, attribute)))
        setattr(owner, attribute, value)
    try:
        pixels = render()
        noise = float(np.abs(pixels[1:, 1:, :3] - pixels[:-1, :-1, :3]).mean())
        print("ST {:34s} mean {:.4f} alpha {:.3f} detail {:.4f}".format(
            name, float(pixels[..., :3].mean()), float(pixels[..., 3].mean()), noise), flush=True)
    except Exception as ex:
        print("ST {:34s} failed {:s}".format(name, str(ex)[:60]), flush=True)
    for owner, attribute, value in reversed(old):
        setattr(owner, attribute, value)


case("default")
case("exposure", (cycles, "film_exposure", 2.0))
case("transparent film", (scene.render, "film_transparent", True))
case("pixel filter box", (cycles, "pixel_filter_type", 'BOX'))
case("filter width 5", (cycles, "filter_width", 5.0))
case("max bounces 0", (cycles, "max_bounces", 0))
case("diffuse bounces 0", (cycles, "diffuse_bounces", 0))
case("clamp direct", (cycles, "sample_clamp_direct", 0.2))
case("samples 1", (cycles, "samples", 1))
case("layer samples 1", (layer, "samples", 1))
case("layer samples ignored", (layer, "samples", 1), (cycles, "use_layer_samples", 'IGNORE'))
case("layer samples bounded", (layer, "samples", 64), (cycles, "use_layer_samples", 'BOUNDED'))
case("layer without environment", (layer, "use_sky", False))
case("layer without surfaces", (layer, "use_solid", False))
case("layer without volumes", (layer, "use_volumes", False))
case("fast GI", (cycles, "use_fast_gi", True))
simplify = (scene.render, "use_simplify", True)
case("texture limit 128", simplify, (cycles, "texture_limit_render", '128'))
case("camera culling", simplify, (cycles, "use_camera_cull", True),
     (cycles, "camera_cull_margin", 0.0))
case("distance culling", simplify, (cycles, "use_distance_cull", True),
     (cycles, "distance_cull_margin", 9.0))
case("border", (scene.render, "use_border", True), (scene.render, "border_max_x", 0.5),
     (scene.render, "use_crop_to_border", True))
for passes in ('RGB', 'RGB_ALBEDO', 'RGB_ALBEDO_NORMAL'):
    for prefilter in ('NONE', 'FAST', 'ACCURATE'):
        case("denoise {:s} {:s}".format(passes, prefilter), (cycles, "use_denoising", True),
             (cycles, "denoising_input_passes", passes), (cycles, "denoising_prefilter", prefilter))
