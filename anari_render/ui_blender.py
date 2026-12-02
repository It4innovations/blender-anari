# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Settings which Blender only shows in its own panels when the engine is named CYCLES.

They can't be enabled with COMPAT_ENGINES of the panels, so the extension appends draw functions
to Blender's panels and menus, which only draw when the render engine is ENGINE_ID:

* Camera properties, Lens panel (DATA_PT_lens): for a camera of type 'PANO', the property
  `panorama_type` and the camera properties which belong to the selected panorama type.
* Volume object data, Render panel (DATA_PT_volume_render): the render settings of the volume
  (`volume.render`) and its velocity settings (`velocity_*` of the volume data).
* Outliner, collection context menu, View Layer submenu (OUTLINER_MT_collection_view_layer): the
  operators which set and clear "Indirect Only".
* Modifier properties (DATA_PT_modifiers): when the last modifier of the object is a Subdivision
  Surface modifier, a sub-panel to enable adaptive subdivision (`use_adaptive_subdivision`) and
  its settings (`adaptive_space` and the edge length or pixel size it uses).

Also: ENGINE_ID is added to the engines for which "Import Images as Planes" makes materials
(`bl_operators.image_as_planes.COMPATIBLE_ENGINES`, a set, when it exists).
Panels and menus which don't exist in a version of Blender are skipped. register()/unregister()
add and remove everything.

What is drawn comes from the RNA definitions of the data: the properties are found by their
identifiers and labeled with their RNA names, in the order RNA has them.
"""

from __future__ import annotations

import bpy

from .properties import ENGINE_ID

# Camera properties which a panorama type uses, by the start of their identifiers. The types
# which are not listed have no settings of their own. Which projection uses which values is the
# one of the camera projections of Cycles.
_PANORAMA_PROPERTIES = {
    'EQUIRECTANGULAR': ("latitude_", "longitude_"),
    'FISHEYE_EQUIDISTANT': ("fisheye_fov",),
    'FISHEYE_EQUISOLID': ("fisheye_lens", "fisheye_fov"),
    'FISHEYE_LENS_POLYNOMIAL': ("fisheye_fov", "fisheye_polynomial_"),
    'CENTRAL_CYLINDRICAL': ("central_cylindrical_",),
}

# Operators of the outliner which set and clear "Indirect Only" of collections.
_INDIRECT_ONLY_OPERATORS = ("collection_indirect_only_set", "collection_indirect_only_clear")

# Unique name of the adaptive subdivision layout panel, the open state is kept by it.
_ADAPTIVE_PANEL = "ANARI_RENDER_PT_adaptive_subdivision"


def _is_engine(context):
    return context.engine == ENGINE_ID


def _matching_properties(data, prefixes, exclude=()):
    """Identifiers of the properties of data which start with one of the prefixes, in RNA order."""
    return [prop.identifier for prop in data.bl_rna.properties
            if prop.identifier.startswith(prefixes) and prop.identifier not in exclude]


def _split_layout(layout):
    layout.use_property_split = True
    layout.use_property_decorate = False
    return layout.column()


def _draw_property(layout, data, identifier, search_data=None, search_collection=""):
    """A property with its RNA name. Read-only values are only shown when they are set."""
    prop = data.bl_rna.properties[identifier]
    if prop.is_readonly:
        if prop.type == 'STRING' and not getattr(data, identifier):
            return
        row = layout.row()
        row.enabled = False
        row.prop(data, identifier)
    elif prop.type == 'STRING' and search_data is not None:
        layout.prop_search(data, identifier, search_data, search_collection)
    else:
        layout.prop(data, identifier)


# Camera


def draw_camera_panorama(self, context):
    camera = getattr(context, "camera", None)
    if not _is_engine(context) or camera is None or camera.type != 'PANO':
        return
    col = _split_layout(self.layout)
    col.prop(camera, "panorama_type")
    prefixes = _PANORAMA_PROPERTIES.get(camera.panorama_type)
    if not prefixes:
        return
    sub = col.column(align=True)
    for identifier in _matching_properties(camera, prefixes):
        _draw_property(sub, camera, identifier)


# Volume


def draw_volume_render(self, context):
    volume = getattr(context, "volume", None)
    if not _is_engine(context) or volume is None:
        return
    col = _split_layout(self.layout)
    render = volume.render
    for prop in render.bl_rna.properties:
        # Blender's panel has the space for every engine.
        if prop.identifier not in {"rna_type", "space"}:
            _draw_property(col, render, prop.identifier)
    velocity = _matching_properties(volume, ("velocity_",))
    if velocity:
        col.separator()
        for identifier in velocity:
            # A grid is picked from the grids of the volume.
            _draw_property(col, volume, identifier, volume, "grids")


# Outliner


def draw_collection_view_layer(self, context):
    if not _is_engine(context):
        return
    available = set(dir(bpy.ops.outliner))
    operators = [name for name in _INDIRECT_ONLY_OPERATORS if name in available]
    if not operators:
        return
    layout = self.layout
    layout.separator()
    for name in operators:
        layout.operator("outliner." + name)


# Modifiers


def draw_adaptive_subdivision(self, context):
    if not _is_engine(context):
        return
    ob = getattr(context, "object", None)
    if ob is None or not ob.modifiers:
        return
    modifier = ob.modifiers[-1]
    rna = modifier.bl_rna.properties
    if (modifier.type != 'SUBSURF' or "use_adaptive_subdivision" not in rna or
            "adaptive_space" not in rna):
        return
    layout = self.layout
    if "panel" in bpy.types.UILayout.bl_rna.functions:
        header, body = layout.panel(_ADAPTIVE_PANEL, default_closed=False)
    else:
        header = body = layout.box()
    header.prop(modifier, "use_adaptive_subdivision")
    if body is None:
        # The sub-panel is closed.
        return
    col = _split_layout(body)
    col.active = modifier.use_adaptive_subdivision
    col.prop(modifier, "adaptive_space")
    # The setting of a space has its name in the identifier: adaptive_pixel_size for 'PIXEL'.
    prefix = "adaptive_{:s}_".format(modifier.adaptive_space.lower())
    for identifier in _matching_properties(modifier, (prefix,)):
        _draw_property(col, modifier, identifier)


# Registration

_DRAW_FUNCTIONS = (
    ("DATA_PT_lens", draw_camera_panorama),
    ("DATA_PT_volume_render", draw_volume_render),
    ("OUTLINER_MT_collection_view_layer", draw_collection_view_layer),
    ("DATA_PT_modifiers", draw_adaptive_subdivision),
)
# The types a function was appended to, and whether the engine was added to images as planes.
_appended = []
_added_to_images_as_planes = False


def _images_as_planes_engines():
    try:
        from bl_operators import image_as_planes
    except ImportError:
        return None
    engines = getattr(image_as_planes, "COMPATIBLE_ENGINES", None)
    return engines if isinstance(engines, set) else None


def register():
    global _added_to_images_as_planes
    for name, function in _DRAW_FUNCTIONS:
        cls = getattr(bpy.types, name, None)
        if cls is None or not hasattr(cls, "append"):
            continue
        cls.append(function)
        _appended.append((cls, function))
    engines = _images_as_planes_engines()
    if engines is not None and ENGINE_ID not in engines:
        engines.add(ENGINE_ID)
        _added_to_images_as_planes = True


def unregister():
    global _added_to_images_as_planes
    for cls, function in reversed(_appended):
        try:
            cls.remove(function)
        except (AttributeError, ValueError, ReferenceError):
            pass
    _appended.clear()
    if _added_to_images_as_planes:
        engines = _images_as_planes_engines()
        if engines is not None:
            engines.discard(ENGINE_ID)
        _added_to_images_as_planes = False
