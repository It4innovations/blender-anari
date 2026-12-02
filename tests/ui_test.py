# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Windowed test of what Blender shows by the engine: editors, nodes, panels, compared with Cycles.

Run by run_ui.sh. The panels and menus are drawn, errors of their draw functions are printed by
Blender.
"""

import os
import sys
import traceback

import bpy

OUT = sys.argv[sys.argv.index('--') + 1]
MODULE = "bl_ext.user_default.anari_render"
ENGINE = 'ANARI_RENDER'

failures = []


def check(name, ok, info=""):
    print("UI", "ok  " if ok else "FAIL", name, info)
    if not ok:
        failures.append(name)


def steps():
    prefs = bpy.context.preferences
    prefs.view.show_splash = False
    bpy.ops.preferences.addon_enable(module="cycles")
    bpy.ops.preferences.addon_enable(module=MODULE)
    scene = bpy.context.scene
    window = bpy.context.window_manager.windows[0]
    areas = sorted(window.screen.areas, key=lambda a: -a.width * a.height)
    area = areas[0]
    properties = next(a for a in areas if a.type == 'PROPERTIES')
    scene.render.engine = 'CYCLES'
    yield

    # Every editor of Cycles.
    for ui_type in ('ShaderNodeTree', 'CompositorNodeTree', 'GeometryNodeTree', 'TextureNodeTree'):
        shown = {}
        for engine in ('CYCLES', ENGINE):
            scene.render.engine = engine
            try:
                area.ui_type = ui_type
                shown[engine] = area.ui_type == ui_type
            except TypeError:
                shown[engine] = False
        check("editor " + ui_type, shown['CYCLES'] == shown[ENGINE], shown)
    check("engine property", ENGINE == scene.render.engine)
    area.ui_type = 'ShaderNodeTree'
    yield
    ob = bpy.context.view_layer.objects.active
    check("object", ob is not None and ob.type == 'MESH')
    ob.modifiers.new("Subdivision", 'SUBSURF')
    area.spaces.active.shader_type = 'OBJECT'
    yield
    check("node tree", area.spaces.active.edit_tree is not None)

    region = next(r for r in area.regions if r.type == 'WINDOW')
    tree = area.spaces.active.edit_tree
    for idname in ("ShaderNodeBsdfToon", "ShaderNodeBsdfSheen", "ShaderNodeBsdfHair",
                   "ShaderNodeBsdfHairPrincipled", "ShaderNodeBsdfRayPortal",
                   "ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeAttribute",
                   "ShaderNodeVectorTransform"):
        with bpy.context.temp_override(window=window, area=area, region=region):
            ok = 'FINISHED' in bpy.ops.node.add_node('EXEC_DEFAULT', type=idname)
        check("add " + idname, ok)
    yield
    for node in list(tree.nodes):
        if node.name.count(".") or node.bl_idname not in {
                "ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled"}:
            tree.nodes.remove(node)

    properties.spaces.active.context = 'MODIFIER'
    yield
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "shader_editor.png"))
    for mode in ('PIXEL', 'OBJECT'):
        ob.modifiers[-1].use_adaptive_subdivision = True
        ob.modifiers[-1].adaptive_space = mode
        yield
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "adaptive.png"))

    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.wm.call_menu(name="NODE_MT_shader_node_add_all")
    yield
    camera = next(o for o in scene.objects if o.type == 'CAMERA')
    bpy.context.view_layer.objects.active = camera
    camera.data.type = 'PANO'
    properties.spaces.active.context = 'DATA'
    for item in camera.data.bl_rna.properties["panorama_type"].enum_items:
        camera.data.panorama_type = item.identifier
        yield
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "camera.png"))
    volume = bpy.data.objects.new("Volume", bpy.data.volumes.new("Volume"))
    scene.collection.objects.link(volume)
    bpy.context.view_layer.objects.active = volume
    properties.spaces.active.context = 'DATA'
    yield
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "volume.png"))
    outliner = next(a for a in areas if a.type == 'OUTLINER')
    region = next(r for r in outliner.regions if r.type == 'WINDOW')
    with bpy.context.temp_override(window=window, area=outliner, region=region):
        bpy.ops.wm.call_menu(name="OUTLINER_MT_collection_view_layer")
    yield
    bpy.ops.screen.screenshot(filepath=os.path.join(OUT, "outliner.png"))
    from bl_operators import image_as_planes
    check("images as planes", ENGINE in image_as_planes.COMPATIBLE_ENGINES)

    # Everything is removed again.
    bpy.ops.preferences.addon_disable(module=MODULE)
    check("images as planes, disabled", ENGINE not in image_as_planes.COMPATIBLE_ENGINES)
    left = [name for name in ("DATA_PT_lens", "DATA_PT_volume_render", "DATA_PT_modifiers",
                              "OUTLINER_MT_collection_view_layer")
            if any(MODULE in getattr(f, "__module__", "")
                   for f in getattr(getattr(bpy.types, name).draw, "_draw_funcs", ()))]
    check("draw functions, disabled", not left, left)
    yield


iterator = None


def run():
    global iterator
    try:
        if iterator is None:
            iterator = steps()
        next(iterator)
        return 0.4
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        failures.append("exception")
    print("UI RESULT", "failed: {}".format(failures) if failures else "all passed", flush=True)
    sys.stdout.flush()
    # Like the other tests: no quit.blend, no confirmation.
    os._exit(1 if failures else 0)


bpy.app.timers.register(run, first_interval=1.5)
