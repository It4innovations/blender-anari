# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import bpy
from bpy.props import IntProperty

from . import device, ui_blender
from .properties import ENGINE_ID, available_devices, restart_render

# Cycles panels which don't apply to ANARI rendering.
_excluded_panels = {
    'CYCLES_RENDER_PT_bake',
    'CYCLES_RENDER_PT_bake_influence',
    'CYCLES_RENDER_PT_bake_selected_to_active',
    'CYCLES_RENDER_PT_bake_output',
    'CYCLES_RENDER_PT_bake_output_margin',
    'CYCLES_RENDER_PT_sampling_path_guiding',
    'CYCLES_RENDER_PT_sampling_path_guiding_debug',
    'CYCLES_RENDER_PT_performance_texture_cache',
    'CYCLES_RENDER_PT_performance_acceleration_structure',
}
# Panels which have a set of compatible engines of their own now, with the set they had.
_original_engines = {}


def _all_subclasses(cls):
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _all_subclasses(subclass)


def _compatible_panels():
    """Panels shown for Cycles: its settings apply to ANARI rendering as well."""
    panels = []
    for panel in _all_subclasses(bpy.types.Panel):
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if isinstance(engines, set) and 'CYCLES' in engines and \
                panel.__name__ not in _excluded_panels:
            panels.append(panel)
    return panels


def draw_device(self, context):
    if context.engine != ENGINE_ID:
        return
    layout = self.layout
    layout.use_property_split = True
    layout.use_property_decorate = False

    if device.module_error():
        layout.label(text="pynari could not be loaded", icon='ERROR')
        return
    settings = context.scene.anari_render
    col = layout.column()
    col.prop(settings, "device")
    ids = {info.id for info in available_devices()}
    if settings.device_id and settings.device_id not in ids:
        col.label(text="{:s} was not found".format(settings.device_id), icon='ERROR')
    col.prop(settings, "device_parameters", text="Parameters")
    col.prop(settings, "material_export")
    col.prop(settings, "use_device_denoiser")
    if not hasattr(context.scene, "cycles"):
        col.label(text="The Cycles add-on has the sampling settings", icon='INFO')
        col.operator("preferences.addon_enable", text="Enable Cycles").module = "cycles"


class ANARI_RENDER_OT_refresh_devices(bpy.types.Operator):
    """Search for ANARI libraries again"""
    bl_idname = "anari_render.refresh_devices"
    bl_label = "Refresh Devices"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        available_devices()
        device.refresh_devices()
        restart_render(context)
        return {'FINISHED'}


class VIEW3D_OT_anari_render_local_device(bpy.types.Operator):
    """Use a specific ANARI device for rendering in this 3D viewport"""
    bl_idname = "view3d.anari_render_local_device"
    bl_label = "Set Local ANARI Render Device"
    bl_options = {'INTERNAL'}

    index: IntProperty(default=-1)

    # Device of a viewport, by the address of its space. Not stored in the file.
    devices = {}

    @classmethod
    def poll(cls, context):
        return context.space_data is not None and context.space_data.type == 'VIEW_3D'

    def execute(self, context):
        key = context.space_data.as_pointer()
        infos = available_devices()
        if 0 <= self.index < len(infos) and self.devices.get(key) != infos[self.index].id:
            self.devices[key] = infos[self.index].id
        else:
            self.devices.pop(key, None)
        restart_render(context)
        return {'FINISHED'}


def local_device(space):
    return VIEW3D_OT_anari_render_local_device.devices.get(space.as_pointer(), "")


class VIEW3D_PT_anari_render_device(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "View"
    bl_label = "ANARI Render Device"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE_ID

    def draw(self, context):
        current = local_device(context.space_data)
        col = self.layout.column(align=True)
        idname = VIEW3D_OT_anari_render_local_device.bl_idname
        col.operator(idname, text="Scene Device", depress=not current).index = -1
        for i, info in enumerate(available_devices()):
            col.operator(idname, text=info.description, depress=current == info.id).index = i


classes = (
    ANARI_RENDER_OT_refresh_devices,
    VIEW3D_OT_anari_render_local_device,
    VIEW3D_PT_anari_render_device,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.RENDER_PT_context.append(draw_device)

    # Many Cycles panels share the same COMPAT_ENGINES set, give the excluded panels their own
    # copy before adding this engine to the shared one.
    for panel in _all_subclasses(bpy.types.Panel):
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if panel.__name__ in _excluded_panels and isinstance(engines, set):
            _original_engines[panel] = panel.__dict__.get("COMPAT_ENGINES")
            panel.COMPAT_ENGINES = set(engines) - {ENGINE_ID}
    for panel in _compatible_panels():
        panel.COMPAT_ENGINES.add(ENGINE_ID)
    ui_blender.register()


def unregister():
    ui_blender.unregister()
    for panel in _compatible_panels():
        panel.COMPAT_ENGINES.discard(ENGINE_ID)
    for panel, engines in _original_engines.items():
        try:
            if engines is None:
                del panel.COMPAT_ENGINES
            else:
                panel.COMPAT_ENGINES = engines
        except (AttributeError, ReferenceError):
            pass
    _original_engines.clear()
    bpy.types.RENDER_PT_context.remove(draw_device)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
