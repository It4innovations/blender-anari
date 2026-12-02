# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Errors must end a render with a message, never Blender.

blender -b --factory-startup --python-exit-code 1 --python blender_test_errors.py
"""

import os
import sys

import bpy

MODULE = "bl_ext.user_default.anari_render"


def render():
    # Writing the image matters: Blender crashes when the result has no passes.
    scene = bpy.context.scene
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.filepath = os.path.join(bpy.app.tempdir, "result.exr")
    try:
        bpy.ops.render.render(write_still=True)
        return ""
    except RuntimeError as ex:
        return str(ex)


def main():
    import addon_utils
    # Register and unregister, before the libraries are loaded: Windows can't replace them then.
    for _ in range(2):
        addon_utils.enable(MODULE, default_set=True)
        addon_utils.disable(MODULE, default_set=True)
    addon_utils.enable(MODULE, default_set=True)
    assert "pynari" not in sys.modules
    from bl_ext.user_default.anari_render import engine, properties
    scene = bpy.context.scene
    scene.render.engine = 'ANARI_RENDER'
    scene.render.resolution_x, scene.render.resolution_y = 64, 48
    scene.cycles.samples = 2
    ids = [info.id for info in properties.available_devices()]
    assert "ANARI_helide_default" in ids, ids
    scene.anari_render.device_id = "ANARI_helide_default"
    assert render() == ""

    # A device which does not exist.
    scene.anari_render.device_id = "ANARI_missing_default"
    message = render()
    assert "was not found" in message, message
    scene.anari_render.device_id = "ANARI_helide_default"
    assert render() == ""

    # Errors in the middle of an export and of a render.
    for name in ("setup_frame", "accumulate", "pixels"):
        original = getattr(engine.Session, name)

        def fail(*args, **kwargs):
            raise ValueError("injected failure in " + name)

        setattr(engine.Session, name, fail)
        message = render()
        setattr(engine.Session, name, original)
        print("TEST", name, repr(message[:80]), flush=True)
        assert name == "accumulate" or "injected" in message, message
        assert render() == "", name
    original = engine.AnariScene.commit_world
    engine.AnariScene.commit_world = fail
    message = render()
    engine.AnariScene.commit_world = original
    assert "injected" in message, message
    assert render() == ""

    # A border.
    scene.render.use_border = True
    scene.render.border_min_x, scene.render.border_max_x = 0.25, 0.75
    for crop in (False, True):
        scene.render.use_crop_to_border = crop
        assert render() == ""
        scene.anari_render.device_id = "ANARI_missing_default"
        assert "was not found" in render()
        scene.anari_render.device_id = "ANARI_helide_default"
    scene.render.use_border = False

    # No camera, no world, no objects.
    camera = scene.camera
    scene.camera = None
    print("TEST no camera", repr(render()[:80]), flush=True)
    scene.camera = camera
    scene.world = None
    assert render() == ""
    for obj in list(bpy.data.objects):
        if obj.type != 'CAMERA':
            bpy.data.objects.remove(obj)
    assert render() == ""

    print("TEST all passed", flush=True)


main()
sys.stdout.flush()
