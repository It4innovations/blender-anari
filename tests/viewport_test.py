# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Viewport render in a window: renders, orbits, edits, and takes screenshots.

blender --factory-startup --window-geometry 100 100 900 700 --python viewport_test.py -- \
    --library helide --outdir <directory> [--library-path <directory>] [--blend <file>]

Use run_viewport.sh. Quits by itself and prints VIEWPORT lines. Blender must not be run with
--background. TEMP has to be a scratch directory: a window writes quit.blend there when it closes,
over the one of the last session of the user.
"""

import argparse
import math
import os
import sys
import time

import bpy

MODULE = "bl_ext.user_default.anari_render"
parser = argparse.ArgumentParser()
parser.add_argument("--library", default="helide")
parser.add_argument("--library-path", action="append", default=[])
parser.add_argument("--device-parameters", default="")
parser.add_argument("--outdir", required=True)
parser.add_argument("--blend", default="")
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--camera", action="store_true",
                    help="Look through the camera of the scene instead of the default view")
parser.add_argument("--switch-library", default="helide",
                    help="Device which is changed to and back from at the end")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
test_temp = os.environ.get("ANARI_RENDER_TEST_TEMP", "")
if not test_temp or not os.path.samefile(test_temp, os.environ.get("TEMP", "missing")) or         not os.path.samefile(test_temp, os.environ.get("TMP", "missing")):
    print("VIEWPORT failed: start it with run_viewport.sh", flush=True)
    os._exit(1)
bpy.context.preferences.view.show_splash = False


def view():
    window = bpy.context.window_manager.windows[0]
    area = max((a for a in window.screen.areas if a.type == 'VIEW_3D'),
               key=lambda a: a.width * a.height)
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return window, area, region


def screenshot(name):
    window, area, region = view()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=os.path.join(args.outdir, name + ".png"))


counts = {"draw": 0, "update": 0}
# The viewport which was drawn or updated last.
current = {"viewport": None}


def instrument():
    from bl_ext.user_default.anari_render import engine
    for name, key in (("draw", "draw"), ("update", "update")):
        original = getattr(engine.Viewport, name)

        def wrapper(self, *a, _original=original, _key=key):
            counts[_key] += 1
            current["viewport"] = self
            return _original(self, *a)

        setattr(engine.Viewport, name, wrapper)
    return engine.Viewport


def steps():
    import addon_utils
    addon_utils.enable(MODULE, default_set=True)
    bpy.context.preferences.addons[MODULE].preferences.library_search_paths = ";".join(
        args.library_path)
    from bl_ext.user_default.anari_render import properties
    viewport_class = instrument()
    info = next(i for i in properties.available_devices() if i.name == args.library)
    window, area, region = view()
    scene = window.scene
    scene.render.engine = 'ANARI_RENDER'
    scene.cycles.preview_samples = 16
    scene.cycles.use_preview_denoising = False
    scene.anari_render.device_id = info.id
    scene.anari_render.device_parameters = args.device_parameters
    if args.camera and scene.camera is not None:
        area.spaces.active.region_3d.view_perspective = 'CAMERA'
    start = time.time()
    area.spaces.active.shading.type = 'RENDERED'
    while counts["draw"] < 3 and time.time() - start < 600.0:
        yield 0.05
    print("VIEWPORT {:s}: started in {:.2f} s".format(args.library, time.time() - start), flush=True)
    yield args.seconds
    screenshot("start")

    # Samples and draws while nothing changes, without a limit of the samples. The settings of
    # Cycles are read when the scene is updated.
    def touch():
        for obj in scene.objects:
            if obj.type == 'MESH':
                obj.location = obj.location
                break

    scene.cycles.preview_samples = 0
    touch()
    yield 1.0
    frame = current["viewport"].session.frame
    counts["draw"] = 0
    first, begin = len(frame.render_times), time.time()
    yield max(args.seconds, 3.0)
    seconds = time.time() - begin
    times = frame.render_times[first:]
    print("VIEWPORT {:s}: idle: {:.1f} samples/s, {:.1f} draws/s, frame {:.1f} ms".format(
        args.library, len(times) / seconds, counts["draw"] / seconds,
        1000.0 * sum(times) / max(len(times), 1)), flush=True)
    scene.cycles.preview_samples = 16
    touch()
    yield 0.5

    def measure(name, action, seconds=args.seconds):
        counts["draw"] = counts["update"] = 0
        begin = last = time.time()
        longest = 0.0
        i = 0
        while time.time() - begin < seconds:
            action(i)
            i += 1
            yield 0.05
            now = time.time()
            longest = max(longest, now - last)
            last = now
        print("VIEWPORT {:s}: {:s}: {:.1f} draws/s, {:d} updates, longest gap {:.0f} ms".format(
            args.library, name, counts["draw"] / seconds, counts["update"], longest * 1000.0),
            flush=True)

    region_data = area.spaces.active.region_3d

    def orbit(i):
        from mathutils import Quaternion
        region_data.view_rotation = region_data.view_rotation @ Quaternion((0, 1, 0), 0.03)

    if os.path.exists(os.path.join(os.environ.get("TEMP", ""), "quit.blend")) and "blender-anari" not in os.environ["TEMP"]:
        raise SystemExit("set TEMP to a scratch directory")
    obj = next((o for o in scene.objects if o.type == 'MESH' and o.visible_get()), None)

    def move(i):
        obj.location.x += 0.02 * math.cos(i * 0.1)

    def edit(i):
        material = obj.active_material
        if material is not None and material.node_tree is not None:
            node = next((n for n in material.node_tree.nodes
                         if n.type == 'BSDF_PRINCIPLED'), None)
            if node is not None:
                node.inputs["Base Color"].default_value = (
                    0.5 + 0.5 * math.sin(i * 0.2), 0.2, 0.8, 1.0)

    yield from measure("orbit", orbit)
    yield from measure("move an object", move)
    yield from measure("edit a material", edit)
    yield args.seconds
    screenshot("edited")
    scene.cycles.use_preview_denoising = True
    obj.location.x += 0.1
    yield args.seconds
    screenshot("denoised")
    scene.cycles.use_preview_denoising = False

    # What a user does: delete, add, undo, hide, resize, switch the shading and the device.
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.ed.undo_push(message="test")
        bpy.ops.mesh.primitive_monkey_add(location=(2, 0, 0))
        bpy.ops.ed.undo_push(message="add")
        yield 0.5
        bpy.ops.ed.undo()
    yield 0.5
    # Undo replaced the data.
    window, area, region = view()
    scene = window.scene
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            obj.hide_viewport = True
    yield 0.5
    area.spaces.active.shading.type = 'SOLID'
    yield 0.5
    area.spaces.active.shading.type = 'RENDERED'
    yield args.seconds
    screenshot("again")
    scene.anari_render.device_parameters = "renderer=default"
    yield args.seconds

    # Another device and back: the engine and the scene data of its session stay, only the export
    # is done again.
    other = next((i for i in properties.available_devices()
                  if i.name == args.switch_library and i.id != info.id), None)
    for target in ((other, info) if other is not None else ()):
        viewport = current["viewport"]
        sync = viewport.session.sync if viewport.session is not None else None
        begin = time.time()
        scene.anari_render.device = target.id
        session = None
        while time.time() - begin < 120.0:
            yield 0.05
            session = current["viewport"].session
            if session is not None and session.device is not None and                     session.device.name == target.name and session.frame.num_samples >= 1:
                break
        kept = session is not None and session.sync is sync and             current["viewport"] is viewport
        print("VIEWPORT {:s}: device {:s} renders after {:.2f} s, scene data kept: {!s}".format(
            args.library, target.name, time.time() - begin, kept), flush=True)
        if not kept:
            print("VIEWPORT failed: the scene was read again for another device", flush=True)
        yield args.seconds
        screenshot("device_" + target.name)
    errors = [c for c in (viewport_class.last_error,) if c]
    print("VIEWPORT {:s}: done, errors {!r}".format(args.library, errors), flush=True)


def run():
    try:
        delay = next(generator)
        return delay
    except StopIteration:
        pass
    except Exception:
        import traceback
        traceback.print_exc()
        print("VIEWPORT failed", flush=True)
    bpy.ops.wm.quit_blender()
    return None


os.makedirs(args.outdir, exist_ok=True)
if args.blend:
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False, use_scripts=False)
generator = steps()
bpy.app.timers.register(run, first_interval=1.0, persistent=True)
