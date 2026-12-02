# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty

from . import device

ENGINE_ID = 'ANARI_RENDER'

# Keep references to the strings of the dynamic enum items, Blender does not copy them.
_device_items_cache = []


def _split_list(value):
    items = []
    for item in value.replace("\n", ";").split(";"):
        item = item.strip()
        if item:
            items.append(os.path.expandvars(os.path.expanduser(bpy.path.abspath(item))))
    return items


def apply_library_search(preferences=None):
    """Pass the library search settings of the preferences to the device module."""
    if preferences is None:
        addon = bpy.context.preferences.addons.get(__package__)
        preferences = addon.preferences if addon is not None else None
    if preferences is not None:
        device.set_library_search(
            _split_list(preferences.library_search_paths),
            [name.strip() for name in preferences.extra_library_names.split(";") if name.strip()])


def available_devices():
    apply_library_search()
    return device.available_devices()


def restart_render(context):
    """Let the viewports use changed settings.

    They compare the settings when they draw and create another device then, see
    `engine.Viewport`. The engines are not made again: they would read the whole scene again.
    """
    for window in context.window_manager.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _library_search_update(self, context):
    apply_library_search(self)
    device.refresh_devices()
    restart_render(context)


class ANARIRenderPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    library_search_paths: StringProperty(
        name="Library Search Paths",
        description=(
            "Directories containing ANARI libraries (anari_library_<name>), separated by ';'. "
            "The libraries of the extension are always found"
        ),
        default="",
        update=_library_search_update,
    )
    extra_library_names: StringProperty(
        name="Additional Libraries",
        description=(
            "Names of additional ANARI libraries to probe, separated by ';', besides the known "
            "back-ends (barney, cycles, mitsuba, moonray, visrtx, helide, ...)"
        ),
        default="",
        update=_library_search_update,
    )

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column()
        col.prop(self, "library_search_paths")
        col.prop(self, "extra_library_names")
        col.operator("anari_render.refresh_devices", icon='FILE_REFRESH')

        box = layout.box()
        if device.module_error():
            box.label(text="pynari could not be loaded: " + device.module_error(), icon='ERROR')
            return
        devices = available_devices()
        if not devices:
            box.label(text="No ANARI devices found", icon='INFO')
        for info in devices:
            box.label(text="{:s}  [{:s}]".format(info.description, info.library),
                      icon='CHECKMARK')


def _device_items(self, context):
    global _device_items_cache
    items = [(info.id, info.description,
              "ANARI library \"{:s}\", device \"{:s}\"".format(info.library, info.subtype), i)
             for i, info in enumerate(available_devices())]
    if not items:
        items = [('NONE', "No ANARI Devices", "No ANARI device was found", 0)]
    _device_items_cache = items
    return items


def _device_get(self):
    for item in _device_items(self, None):
        if item[0] == self.device_id:
            return item[3]
    return 0


def _device_set(self, value):
    for item in _device_items(self, None):
        if item[3] == value and item[0] != 'NONE':
            self.device_id = item[0]
            return


def _settings_update(self, context):
    restart_render(context)


class ANARIRenderSettings(bpy.types.PropertyGroup):
    device_id: StringProperty(
        name="Device ID",
        description="Identifier of the ANARI device used for rendering",
        default="",
    )
    device: EnumProperty(
        name="Device",
        description="ANARI device to render with",
        items=_device_items,
        get=_device_get,
        set=_device_set,
        update=_settings_update,
    )
    device_parameters: StringProperty(
        name="Device Parameters",
        description=(
            "Parameters passed to the ANARI device as name=value pairs separated by ';', "
            "for example \"mitsuba.variant=cuda_ad_rgb\" or \"cudaDevice=0\""
        ),
        default="",
        update=_settings_update,
    )
    material_export: EnumProperty(
        name="Materials",
        description=(
            "How materials are sent to the ANARI device: as the shader node graph, "
            "or flattened to one physically based material"
        ),
        items=(
            ('AUTO', "Shader Graph",
             "Send the shader node graph to devices which can evaluate it. Devices which "
             "can't, and graphs a device rejects, get the flattened material", 0),
            ('PHYSICALLY_BASED', "Flattened",
             "Always convert the shader nodes to one physically based material, also on "
             "devices which could evaluate the graph", 1),
        ),
        default='AUTO',
        update=_settings_update,
    )
    use_device_denoiser: BoolProperty(
        name="Device Denoiser",
        description=(
            "Denoise with the denoiser built into the ANARI device, on devices which have one "
            "(the 'denoise' parameter of their renderer). Independent of the denoising "
            "settings of the render, which are applied to the image the device returns"
        ),
        default=False,
        update=_settings_update,
    )


classes = (
    ANARIRenderPreferences,
    ANARIRenderSettings,
)


def register():
    device.reset()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.anari_render = PointerProperty(
        name="ANARI Render Settings",
        type=ANARIRenderSettings,
    )


def unregister():
    del bpy.types.Scene.anari_render
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
