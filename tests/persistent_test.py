# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Persistent Data: the frames of an animation rendered with one session are the ones rendered
with a session each.

blender -b --factory-startup -noaudio --python tests/persistent_test.py -- <library> [<path>]

An object moves, a mesh is deformed, a material and the world change with the frame. Prints
PERSISTENT lines and "PERSISTENT OK" or "PERSISTENT FAILED". With helide, which renders without
noise, the images have to be the same.
"""

import os
import sys

import addon_utils
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
LIBRARY = argv[0] if argv else "helide"
MODULE = "bl_ext.user_default.anari_render"
addon_utils.enable("cycles", default_set=True)
addon_utils.enable(MODULE, default_set=True)
bpy.context.preferences.addons[MODULE].preferences.library_search_paths = ";".join(argv[1:])
from bl_ext.user_default.anari_render import engine, properties  # noqa: E402

scene = bpy.context.scene
FRAMES = (1, 2, 3, 4)


def build():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    material = bpy.data.materials.new("Animated")
    color = material.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    bpy.ops.mesh.primitive_plane_add(size=8)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.0, 0.0, 0.5))
    cube = bpy.context.object
    cube.data.materials.append(material)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(1.5, 0.0, 0.6))
    sphere = bpy.context.object
    sphere.shape_key_add(name="Basis")
    key = sphere.shape_key_add(name="Tall")
    for point in key.data:
        point.co.z *= 2.0
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    background = world.node_tree.nodes["Background"].inputs["Color"]
    for frame in FRAMES:
        t = (frame - FRAMES[0]) / (len(FRAMES) - 1)
        cube.location.x = -2.0 + 2.0 * t
        cube.keyframe_insert("location", frame=frame)
        key.value = t
        key.keyframe_insert("value", frame=frame)
        color.default_value = (1.0 - t, 0.2, t, 1.0)
        color.keyframe_insert("default_value", frame=frame)
        background.default_value = (0.2 + 0.6 * t, 0.3, 0.3, 1.0)
        background.keyframe_insert("default_value", frame=frame)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.location = (0.0, -7.0, 3.0)
    camera.rotation_euler = (1.2, 0.0, 0.0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN'))
    sun.rotation_euler = (0.6, 0.3, 0.0)
    scene.collection.objects.link(sun)


def load(path):
    image = bpy.data.images.load(path, check_existing=False)
    pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels


def render(persistent):
    """The frames of the animation, and the number of sessions they were rendered with."""
    scene.render.use_persistent_data = persistent
    directory = os.path.join(bpy.app.tempdir, "persistent" if persistent else "each")
    scene.render.filepath = os.path.join(directory, "frame_")
    sessions = []
    original = engine.Session.__init__

    def counted(self, *args, **kwargs):
        sessions.append(self)
        original(self, *args, **kwargs)

    engine.Session.__init__ = counted
    try:
        bpy.ops.render.render(animation=True)
    finally:
        engine.Session.__init__ = original
    images = [load("{:s}{:04d}.exr".format(scene.render.filepath, frame)) for frame in FRAMES]
    return images, len(sessions)


build()
scene.render.engine = 'ANARI_RENDER'
scene.anari_render.device_id = next(
    info.id for info in properties.available_devices() if info.name == LIBRARY)
scene.render.resolution_x, scene.render.resolution_y = 160, 120
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.frame_start, scene.frame_end = FRAMES[0], FRAMES[-1]
scene.cycles.samples = 32
scene.cycles.use_denoising = False

each, each_sessions = render(False)
kept, kept_sessions = render(True)
scene.render.use_persistent_data = False
failed = each_sessions != len(FRAMES) or kept_sessions != 1
print("PERSISTENT {:s}: {:d} sessions without, {:d} with persistent data".format(
    LIBRARY, each_sessions, kept_sessions), flush=True)
for frame, a, b in zip(FRAMES, each, kept):
    largest = float(np.abs(a - b).max())
    average = float(np.abs(a - b).mean())
    mean = float(a.mean())
    print("PERSISTENT {:s}: frame {:d}: mean {:.4f}, difference {:.6f} on average, {:.6f} at "
          "most".format(LIBRARY, frame, mean, average, largest), flush=True)
    # Path tracers have noise, of other samples in a session which goes on: the frames only
    # have to be the same picture.
    same = largest <= 1e-5 if LIBRARY == "helide" else average <= 0.1 * mean
    failed = failed or not same or not np.isfinite(b).all()
# The world is animated as well: the top corner of the image shows it.
red = [float(image.reshape(120, 160, 4)[-1, 0, 0]) for image in kept]
print("PERSISTENT {:s}: red of the world {:s}".format(
    LIBRARY, ", ".join("{:.3f}".format(value) for value in red)), flush=True)
failed = failed or not all(b > a + 0.05 for a, b in zip(red, red[1:]))
# The frames differ from each other: the animation is in the images.
moved = float(np.abs(kept[0] - kept[-1]).mean())
print("PERSISTENT {:s}: first and last frame differ by {:.4f}".format(LIBRARY, moved), flush=True)
failed = failed or moved < 1e-3
print("PERSISTENT FAILED" if failed else "PERSISTENT OK", flush=True)
