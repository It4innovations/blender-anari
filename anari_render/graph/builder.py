# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Shader graphs of Blender materials, lights and worlds, port of ``blender/shader.cpp``.

The node trees are inlined by Blender (``bpy.types.InlineShaderNodes``), as the internal renderer
has it done: groups, reroutes, muted nodes and zones are already resolved in the tree which is
converted. A tree which can not be inlined is walked as it is.

The graph is not simplified, see ``simplify.simplify``.

Images
------

The image texture nodes get what ``BuildContext.image_ref`` returns for an ``ImageRequest``. It is
stored in ``node.image`` and has to have:

* ``==`` and ``hash()``, equal for the same pixels: nodes with equal images are merged. Pixels do
  not depend on the interpolation and extension of the request, the renderer may ignore them.
* ``is_data``: the color space is one for data (``ImageRequest.is_data``), the exporters need it.

Without a callback the ``ImageRequest`` itself is stored, it meets these requirements.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import bpy
import numpy as np

from . import ir, node_defs, simplify

log = logging.getLogger(__name__)

RAMP_TABLE_SIZE = 256

# The prefixes include a control character to ensure the user specified name can't accidentally
# include a special prefix.
OBJECT_ATTR_PREFIX = "\x01object:"
INSTANCER_ATTR_PREFIX = "\x01instancer:"
VIEW_LAYER_ATTR_PREFIX = "\x01layer:"


@dataclass(frozen=True)
class ImageUser:
    """Values of a ``bpy.types.ImageUser``, the one of an inlined node tree does not stay alive."""
    frame_current: int = 0
    frame_duration: int = 0
    frame_start: int = 0
    frame_offset: int = 0
    use_cyclic: bool = False
    use_auto_refresh: bool = False
    multilayer_layer: int = 0
    multilayer_pass: int = 0
    multilayer_view: int = 0


@dataclass(frozen=True)
class ImageRequest:
    """What an image texture node needs, the argument of ``BuildContext.image_ref``."""
    # Image data-block as the depsgraph has it (``image.original`` is the one of the file), None
    # for the image file of a studio light.
    image: Any = None
    # Not None together with image.
    image_user: ImageUser | None = None
    # Absolute path of the file. Of an image sequence the one of the frame, of a tiled image with
    # the <UDIM> token in it. Empty for images which are not read from a file.
    filepath: str = ""
    # The pixels have to come from Blender: packed, generated, movie, edited images, and all
    # images but sequences in previews. Otherwise the internal renderer reads the file.
    builtin: bool = False
    # Frame of sequences and movies, 0 for still images.
    frame: int = 0
    # ``Image.source``: "FILE", "SEQUENCE", "MOVIE", "GENERATED", "VIEWER" or "TILED".
    source: str = "FILE"
    # Numbers of the UDIM tiles, empty unless the image is tiled.
    tiles: tuple = ()
    # Name of the color space in the configuration of Blender, empty to guess it from the file.
    colorspace: str = ""
    # The color space is one for data, like "Non-Color".
    is_data: bool = False
    # "auto", "unassociated", "associated", "channel_packed" or "ignore".
    alpha_type: str = "auto"
    # The image changes with every frame.
    animated: bool = False
    # "closest", "linear", "cubic" or "smart".
    interpolation: str = "linear"
    # "periodic", "clamp", "black" or "mirror".
    extension: str = "periodic"
    # The request is for an environment texture.
    is_environment: bool = False


@dataclass
class BuildContext:
    """What the conversion of a node tree needs of the scene."""
    # Evaluated scene and view layer, for the frame and the view layer attributes.
    scene: Any = None
    depsgraph: Any = None
    view_layer: Any = None
    # Frame the scene is rendered at, the current frame of the scene if it is None.
    frame: int | None = None
    is_viewport: bool = False
    # Preview renders of materials read all images through Blender.
    is_preview: bool = False
    # Called with an ImageRequest, returns the ImageRef for ir.ShaderNode.image.
    image_ref: Callable | None = None
    # Viewport shading, for graphs of kind "world".
    use_scene_world: bool = True
    studiolight_path: str = ""
    studiolight_rotate_z: float = 0.0
    studiolight_intensity: float = 1.0
    studiolight_background_alpha: float = 1.0
    # Set by build_graph: a view layer attribute is used, the graph depends on the scene.
    uses_view_layer_attributes: bool = False
    # Set by build_graph: nodes which are not supported and errors, for messages to the user.
    warnings: list = field(default_factory=list)

    def current_frame(self):
        if self.frame is not None:
            return self.frame
        return self.scene.frame_current if self.scene is not None else 0


def build_graph(id, kind, context):
    """Shader graph of an evaluated material ("surface"), light ("light") or world ("world").

    ``id`` may be None for a scene without a world.
    """
    graph = ir.ShaderGraph()
    graph.kind = kind
    _set_color_space(graph)

    if kind == "world" and not context.use_scene_world:
        _add_studio_light(graph, id, context)
    elif id is None:
        pass
    elif id.node_tree is not None:
        _add_nodes(graph, id, kind, context)
    elif kind == "surface":
        diffuse = graph.add("diffuse_bsdf")
        diffuse["color"] = _float3(id.diffuse_color)
        graph.connect(diffuse.outputs["BSDF"], graph.output.inputs["surface"])
    elif kind == "world":
        background = graph.add("background_shader")
        background["color"] = _float3(id.color)
        graph.connect(background.outputs["background"], graph.output.inputs["surface"])
    else:
        emission = graph.add("emission")
        emission["color"] = (1.0, 1.0, 1.0)
        emission["strength"] = 1.0
        graph.connect(emission.outputs["emission"], graph.output.inputs["surface"])

    _resolve_view_layer_attributes(graph, context)
    # As Shader::set_graph does it.
    simplify.remove_proxy_nodes(graph)
    return graph


def _set_color_space(graph):
    """Scene linear color space, as ``ShaderManager::init_xyz_transforms``."""
    from mathutils import Color

    unit = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    graph.rgb_to_y = tuple(Color(c).from_scene_linear_to_xyz_d65()[1] for c in unit)
    columns = [Color(c).from_rec709_linear_to_scene_linear() for c in unit]
    graph.rec709_to_rgb = tuple(tuple(column[i] for column in columns) for i in range(3))


def _add_studio_light(graph, world, context):
    world_color = _float3(world.color) if world is not None else (0.0, 0.0, 0.0)
    intensity = _float32(context.studiolight_intensity)

    background = graph.add("background_shader")
    light_path = graph.add("light_path")

    mix_scene_with_background = graph.add("mix")
    mix_scene_with_background["color2"] = world_color

    environment = graph.add("environment_texture")
    environment["tex_mapping.type"] = "vector"
    rotation = environment["tex_mapping.rotation"]
    environment["tex_mapping.rotation"] = (rotation[0], rotation[1],
                                           _float32(context.studiolight_rotate_z))
    environment["filename"] = context.studiolight_path
    if context.studiolight_path:
        request = ImageRequest(filepath=context.studiolight_path, is_environment=True)
        environment.image = _image_ref(request, context)

    mix_intensity = graph.add("mix")
    mix_intensity["mix_type"] = "multiply"
    mix_intensity["fac"] = 1.0
    mix_intensity["color2"] = (intensity, intensity, intensity)

    texture_coordinate = graph.add("texture_coordinate")

    mix_background_with_environment = graph.add("mix")
    mix_background_with_environment["fac"] = _float32(context.studiolight_background_alpha)
    mix_background_with_environment["color1"] = world_color

    graph.connect(texture_coordinate.outputs["generated"], environment.inputs["vector"])
    graph.connect(environment.outputs["color"], mix_intensity.inputs["color1"])
    graph.connect(light_path.outputs["is_camera_ray"], mix_scene_with_background.inputs["fac"])
    graph.connect(mix_intensity.outputs["color"], mix_scene_with_background.inputs["color1"])
    graph.connect(mix_intensity.outputs["color"],
                  mix_background_with_environment.inputs["color2"])
    graph.connect(mix_background_with_environment.outputs["color"],
                  mix_scene_with_background.inputs["color2"])
    graph.connect(mix_scene_with_background.outputs["color"], background.inputs["color"])
    graph.connect(background.outputs["background"], graph.output.inputs["surface"])


# Values


def _float32(value):
    return float(np.float32(value))


def _float3(values):
    """Three components of a color or vector, vectors can have two to four of them."""
    if isinstance(values, (bool, int, float)):
        return (float(values),) * 3
    values = [float(value) for value in values[:3]]
    return tuple(values + [0.0] * (3 - len(values)))


def _enum_number(struct, name):
    """Number of the item an enum property is set to, None if it is none of its items."""
    prop = struct.bl_rna.properties[name]
    try:
        return prop.enum_items[getattr(struct, name)].value
    except KeyError:
        return None


_ITEMS = {}


def _set_enum(node, socket, struct, name):
    """Set an enum socket from a property of Blender, the numbers of the items are the same."""
    key = (node.type.name, socket)
    items = _ITEMS.get(key)
    if items is None:
        items = _ITEMS[key] = {
            number: item for item, number in node_defs.ENUM_VALUES[key].items()}
    item = items.get(_enum_number(struct, name))
    # A value Cycles does not know, the default of the socket stays.
    if item is not None:
        node[socket] = item


def _set_item(node, socket, items, value):
    item = items.get(value)
    if item is not None:
        node[socket] = item


def _set_tex_mapping(node, mapping):
    node["tex_mapping.translation"] = _float3(mapping.translation)
    node["tex_mapping.rotation"] = _float3(mapping.rotation)
    node["tex_mapping.scale"] = _float3(mapping.scale)
    _set_enum(node, "tex_mapping.type", mapping, "vector_type")
    _set_enum(node, "tex_mapping.x_mapping", mapping, "mapping_x")
    _set_enum(node, "tex_mapping.y_mapping", mapping, "mapping_y")
    _set_enum(node, "tex_mapping.z_mapping", mapping, "mapping_z")


def _transform(matrix):
    return tuple(float(value) for row in matrix[:3] for value in row)


def _absolute_path(path, id):
    if path.startswith("//"):
        return bpy.path.abspath(path, library=id.library if id is not None else None)
    return path


def attribute_name_add_type(name, type):
    """Attributes of objects, instancers and view layers get a prefix in the name."""
    prefix = {"OBJECT": OBJECT_ATTR_PREFIX, "INSTANCER": INSTANCER_ATTR_PREFIX,
              "VIEW_LAYER": VIEW_LAYER_ATTR_PREFIX}.get(type, "")
    return prefix + name


def attribute_name_split_type(name):
    """Type ("GEOMETRY", "OBJECT", "INSTANCER" or "VIEW_LAYER") and name of an attribute."""
    for type, prefix in (("OBJECT", OBJECT_ATTR_PREFIX), ("INSTANCER", INSTANCER_ATTR_PREFIX),
                         ("VIEW_LAYER", VIEW_LAYER_ATTR_PREFIX)):
        if name.startswith(prefix):
            return type, name[len(prefix):]
    return "GEOMETRY", name


# Curves and ramps


def _table(values):
    table = np.array(values, np.float32)
    table.flags.writeable = False
    return table


def _curves_minmax(curves):
    """Range of the points of all curves."""
    return (min(curve.points[0].location[0] for curve in curves),
            max(curve.points[-1].location[0] for curve in curves))


def _curve_positions(curves):
    min_x, max_x = _curves_minmax(curves)
    f32 = np.float32
    t = f32(min_x) + np.arange(RAMP_TABLE_SIZE + 1, dtype=f32) / f32(RAMP_TABLE_SIZE) * f32(
        f32(max_x) - f32(min_x))
    return min_x, max_x, [float(value) for value in t]


def _set_curves(node, mapping, num_curves):
    """Table of vector curves (three curves), RGB curves (four) or a float curve (one)."""
    mapping.initialize()
    curves = list(mapping.curves)[:num_curves]
    evaluate = mapping.evaluate
    min_x, max_x, positions = _curve_positions(curves)
    if num_curves == 1:
        node["curve"] = _table([evaluate(curves[0], t) for t in positions])
    else:
        if num_curves == 4:
            # The combined curve is applied first.
            positions = [evaluate(curves[3], t) for t in positions]
        node["curves"] = _table([[evaluate(curve, t) for curve in curves[:3]]
                                 for t in positions])
    node["min_x"] = min_x
    node["max_x"] = max_x
    node["extrapolate"] = mapping.extend == 'EXTRAPOLATED'


def _set_color_ramp(node, ramp):
    values = [ramp.evaluate(i / RAMP_TABLE_SIZE) for i in range(RAMP_TABLE_SIZE + 1)]
    node["ramp"] = _table([value[:3] for value in values])
    node["ramp_alpha"] = _table([value[3] for value in values])
    # The interpolation of other color modes is hidden in the user interface, but it is used.
    node["interpolate"] = ramp.interpolation != 'CONSTANT'


# Images


def _image_user(user):
    # A view layer or pass of a multilayer image, not all of them are in every version of Blender.
    return ImageUser(**{name: getattr(user, name, ImageUser.__dataclass_fields__[name].default)
                        for name in ImageUser.__dataclass_fields__})


def image_user_frame(user, frame):
    """The frame of an image sequence or movie which an image user shows at a frame of the scene.

    Behaviour, as the Blender manual describes the settings of an image user (Image Texture node,
    sidebar of the Image editor): `frame_duration` is the number of frames used (0: none, the result
    is 0), `frame_start` the frame of the scene at which the sequence starts (its first image),
    `frame_offset` is added to the image number, `use_cyclic` repeats the sequence. Must give the
    same frame number Blender itself uses for the image at that scene frame (compare with Blender,
    e.g. ImageUser.frame_current after a frame change).


    The image number counts from 1 at `frame_start`. Without `use_cyclic` it stays at 0 before
    the start and at `frame_duration` after the end, as Blender has it. The offset is added last,
    the result may be 0 or negative.
    """
    duration = user.frame_duration
    if duration <= 0:
        return 0
    number = frame - user.frame_start + 1
    if user.use_cyclic:
        # Python's modulo is never negative for a positive duration, also before the start.
        number %= duration
        if number == 0:
            number = duration
    else:
        number = min(max(number, 0), duration)
    return number + user.frame_offset


def _sequence_path(path, frame):
    """Path of a frame of an image sequence, the last number in the file name is the frame."""
    directory, name = os.path.split(path)
    stem, extension = os.path.splitext(name)
    match = None
    for match in re.finditer(r"\d+", stem):
        pass
    if match is None:
        return path
    number = "{:0{:d}d}".format(frame, match.end() - match.start())
    return os.path.join(directory, stem[:match.start()] + number + stem[match.end():] + extension)


def _image_is_builtin(image, context):
    # If any tile is marked as generated, then treat the entire image as built-in.
    if image.source == 'TILED':
        if any(getattr(tile, "is_generated_tile", False) for tile in image.tiles):
            return True
    return (bool(image.packed_files) or image.source in {'GENERATED', 'MOVIE', 'VIEWER'} or
            image.is_dirty or (image.original is not None and image.original.is_dirty) or
            (context.is_preview and image.source != 'SEQUENCE'))


def _image_ref(request, context):
    return context.image_ref(request) if context.image_ref is not None else request


def _set_image(node, b_node, context):
    image = b_node.image
    if image is None:
        return
    user = _image_user(b_node.image_user)
    node["colorspace"] = image.colorspace_settings.name
    node["animated"] = image.source in {'MOVIE', 'SEQUENCE'} and user.use_auto_refresh
    _set_enum(node, "alpha_type", image, "alpha_mode")
    is_environment = node.type.name == "environment_texture"

    tiles = ()
    if image.source == 'TILED' and not is_environment:
        tiles = tuple(tile.number for tile in image.tiles)
        node["tiles"] = np.array(tiles, np.int32)

    frame = 0
    if image.source in {'MOVIE', 'SEQUENCE'}:
        frame = image_user_frame(user, context.current_frame())
    filepath = _absolute_path(image.filepath, image)
    if image.source == 'SEQUENCE':
        filepath = _sequence_path(filepath, frame)

    # Builtin images will use callback-based reading because they could only be loaded correct
    # from the Blender side.
    builtin = _image_is_builtin(image, context)
    if not builtin:
        node["filename"] = filepath
    node.image = _image_ref(ImageRequest(
        image=image,
        image_user=user,
        filepath=filepath,
        builtin=builtin,
        frame=frame,
        source=image.source,
        tiles=tiles,
        colorspace=image.colorspace_settings.name,
        is_data=image.colorspace_settings.is_data,
        alpha_type=node["alpha_type"],
        animated=node["animated"],
        interpolation=node["interpolation"],
        extension="periodic" if is_environment else node["extension"],
        is_environment=is_environment), context)


# Nodes. The functions get the node which was added, the Blender node and the tree converter.


def _rgb_curve(node, b_node, tree):
    _set_curves(node, b_node.mapping, 4)


def _vector_curve(node, b_node, tree):
    _set_curves(node, b_node.mapping, 3)


def _float_curve(node, b_node, tree):
    _set_curves(node, b_node.mapping, 1)


def _color_ramp(node, b_node, tree):
    _set_color_ramp(node, b_node.color_ramp)


def _output_value(b_node, name):
    return next(sock for sock in b_node.outputs if sock.identifier == name).default_value


def _rgb(node, b_node, tree):
    node["value"] = _float3(_output_value(b_node, "Color"))


def _input_vector(node, b_node, tree):
    node["value"] = _float3(b_node.vector)


def _value(node, b_node, tree):
    node["value"] = float(_output_value(b_node, "Value"))


def _input_bool(node, b_node, tree):
    node["value"] = float(b_node.boolean)


def _input_int(node, b_node, tree):
    node["value"] = _float32(b_node.integer)


def _mix_rgb(node, b_node, tree):
    _set_enum(node, "mix_type", b_node, "blend_type")
    node["use_clamp"] = b_node.use_clamp


def _mix(node, b_node, tree):
    node["use_clamp"] = b_node.clamp_factor
    if node.type.name == "mix_color":
        _set_enum(node, "blend_type", b_node, "blend_type")
        node["use_clamp_result"] = b_node.clamp_result


def _mix_type(b_node):
    if b_node.data_type == 'VECTOR':
        return "mix_vector" if b_node.factor_mode == 'UNIFORM' else "mix_vector_non_uniform"
    return "mix_color" if b_node.data_type == 'RGBA' else "mix_float"


def _color_mode(node, b_node, tree):
    _set_enum(node, "color_type", b_node, "mode")


def _map_range_type(b_node):
    return "vector_map_range" if b_node.data_type == 'FLOAT_VECTOR' else "map_range"


def _map_range(node, b_node, tree):
    _set_enum(node, "range_type", b_node, "interpolation_type")
    node["use_clamp" if node.type.name == "vector_map_range" else "clamp"] = b_node.clamp


def _clamp(node, b_node, tree):
    _set_enum(node, "clamp_type", b_node, "clamp_type")


def _math(node, b_node, tree):
    _set_enum(node, "math_type", b_node, "operation")
    if "use_clamp" in node.values:
        node["use_clamp"] = b_node.use_clamp


def _vector_rotate(node, b_node, tree):
    _set_enum(node, "rotate_type", b_node, "rotation_type")
    node["invert"] = b_node.invert


def _vector_transform(node, b_node, tree):
    _set_enum(node, "transform_type", b_node, "vector_type")
    _set_enum(node, "convert_from", b_node, "convert_from")
    _set_enum(node, "convert_to", b_node, "convert_to")


def _normal(node, b_node, tree):
    node["direction"] = _float3(_output_value(b_node, "Normal"))


def _mapping(node, b_node, tree):
    _set_enum(node, "mapping_type", b_node, "vector_type")


def _attribute(node, b_node, tree):
    node["attribute"] = attribute_name_add_type(b_node.attribute_name, b_node.attribute_type)


_BSSRDF = {'BURLEY': "burley", 'RANDOM_WALK': "random_walk",
           'RANDOM_WALK_SKIN': "random_walk_skin", 'RANDOM_WALK_LEGACY': "random_walk_legacy"}
_DISTRIBUTION = {'BECKMANN': "beckmann", 'GGX': "ggx", 'MULTI_GGX': "multi_ggx",
                 'ASHIKHMIN_SHIRLEY': "ashikhmin_shirley"}


def _subsurface(node, b_node, tree):
    _set_item(node, "method", _BSSRDF, b_node.falloff)


def _distribution(node, b_node, tree):
    _set_item(node, "distribution", _DISTRIBUTION, b_node.distribution)


def _metallic(node, b_node, tree):
    _distribution(node, b_node, tree)
    _set_item(node, "fresnel_type", {'F82': "f82", 'PHYSICAL_CONDUCTOR': "physical_conductor"},
              b_node.fresnel_type)


def _toon(node, b_node, tree):
    _set_item(node, "component", {'DIFFUSE': "diffuse", 'GLOSSY': "glossy"}, b_node.component)


def _hair(node, b_node, tree):
    _set_item(node, "component", {'Reflection': "reflection", 'Transmission': "transmission"},
              b_node.component)


def _principled_hair(node, b_node, tree):
    _set_enum(node, "model", b_node, "model")
    _set_enum(node, "parametrization", b_node, "parametrization")


def _principled(node, b_node, tree):
    _distribution(node, b_node, tree)
    _set_item(node, "subsurface_method", _BSSRDF, b_node.subsurface_method)


def _sheen(node, b_node, tree):
    _set_item(node, "distribution", {'ASHIKHMIN': "ashikhmin", 'MICROFIBER': "microfiber"},
              b_node.distribution)


def _ambient_occlusion(node, b_node, tree):
    node["samples"] = b_node.samples
    node["inside"] = b_node.inside
    node["only_local"] = b_node.only_local


def _phase(node, b_node, tree):
    _set_item(node, "phase", {
        'HENYEY_GREENSTEIN': "Henyey-Greenstein",
        'FOURNIER_FORAND': "Fournier-Forand",
        'DRAINE': "Draine",
        'RAYLEIGH': "Rayleigh",
        'MIE': "Mie",
    }, b_node.phase)


def _wireframe(node, b_node, tree):
    node["use_pixel_size"] = b_node.use_pixel_size


def _vertex_color(node, b_node, tree):
    node["layer_name"] = b_node.layer_name


def _bump(node, b_node, tree):
    node["invert"] = b_node.invert


def _image(node, b_node, tree):
    _set_enum(node, "interpolation", b_node, "interpolation")
    _set_enum(node, "extension", b_node, "extension")
    _set_enum(node, "projection", b_node, "projection")
    node["projection_blend"] = b_node.projection_blend
    _set_tex_mapping(node, b_node.texture_mapping)
    _set_image(node, b_node, tree.context)


def _environment(node, b_node, tree):
    _set_enum(node, "interpolation", b_node, "interpolation")
    _set_enum(node, "projection", b_node, "projection")
    _set_tex_mapping(node, b_node.texture_mapping)
    _set_image(node, b_node, tree.context)


def _gradient(node, b_node, tree):
    _set_enum(node, "gradient_type", b_node, "gradient_type")
    _set_tex_mapping(node, b_node.texture_mapping)


def _voronoi(node, b_node, tree):
    _set_enum(node, "dimensions", b_node, "voronoi_dimensions")
    _set_enum(node, "feature", b_node, "feature")
    _set_enum(node, "metric", b_node, "distance")
    node["use_normalize"] = b_node.normalize
    _set_tex_mapping(node, b_node.texture_mapping)


def _magic(node, b_node, tree):
    node["depth"] = b_node.turbulence_depth
    _set_tex_mapping(node, b_node.texture_mapping)


def _wave(node, b_node, tree):
    _set_enum(node, "wave_type", b_node, "wave_type")
    _set_enum(node, "bands_direction", b_node, "bands_direction")
    _set_enum(node, "rings_direction", b_node, "rings_direction")
    _set_enum(node, "profile", b_node, "wave_profile")
    _set_tex_mapping(node, b_node.texture_mapping)


def _checker(node, b_node, tree):
    _set_tex_mapping(node, b_node.texture_mapping)


def _brick(node, b_node, tree):
    node["offset"] = b_node.offset
    node["offset_frequency"] = b_node.offset_frequency
    node["squash"] = b_node.squash
    node["squash_frequency"] = b_node.squash_frequency
    _set_tex_mapping(node, b_node.texture_mapping)


def _noise(node, b_node, tree):
    _set_enum(node, "dimensions", b_node, "noise_dimensions")
    _set_enum(node, "type", b_node, "noise_type")
    node["use_normalize"] = b_node.normalize
    _set_tex_mapping(node, b_node.texture_mapping)


def _gabor(node, b_node, tree):
    _set_enum(node, "type", b_node, "gabor_type")
    _set_tex_mapping(node, b_node.texture_mapping)


def _tex_coord(node, b_node, tree):
    node["from_dupli"] = b_node.from_instancer
    if b_node.object is not None:
        node["use_transform"] = True
        node["ob_tfm"] = _transform(b_node.object.matrix_world)


def _sky(node, b_node, tree):
    _set_enum(node, "sky_type", b_node, "sky_type")
    direction = np.array(b_node.sun_direction, np.float32)
    length = np.sqrt(np.dot(direction, direction))
    if length > 0.0:
        direction = direction / length
    node["sun_direction"] = tuple(float(value) for value in direction)
    for name in ("turbidity", "ground_albedo", "sun_disc", "sun_size", "sun_intensity",
                 "sun_elevation", "sun_rotation", "altitude", "air_density", "aerosol_density",
                 "ozone_density"):
        node[name] = getattr(b_node, name)
    _set_tex_mapping(node, b_node.texture_mapping)


def _ies(node, b_node, tree):
    if b_node.mode == 'EXTERNAL':
        node["filename"] = _absolute_path(b_node.filepath, tree.id)
    elif b_node.ies is not None:
        node["ies"] = "".join(line.body + "\n" for line in b_node.ies.lines)


def _white_noise(node, b_node, tree):
    _set_enum(node, "dimensions", b_node, "noise_dimensions")


def _normal_map(node, b_node, tree):
    _set_enum(node, "space", b_node, "space")
    _set_enum(node, "convention", b_node, "convention")
    _set_enum(node, "base", b_node, "base")
    node["attribute"] = b_node.uv_map


def _radial_tiling(node, b_node, tree):
    node["use_normalize"] = b_node.normalize


def _tangent(node, b_node, tree):
    _set_enum(node, "direction_type", b_node, "direction_type")
    _set_enum(node, "axis", b_node, "axis")
    node["attribute"] = b_node.uv_map


def _uv_map(node, b_node, tree):
    node["attribute"] = b_node.uv_map
    node["from_dupli"] = b_node.from_instancer


def _bevel(node, b_node, tree):
    node["samples"] = b_node.samples


def _displacement(node, b_node, tree):
    _set_enum(node, "space", b_node, "space")


def _aov(node, b_node, tree):
    node["name"] = b_node.aov_name


def _raycast(node, b_node, tree):
    node["only_local"] = b_node.only_local
    # Outputs for the attributes at the hit, not part of the node type. The name of the attribute
    # is the value of the input with the same identifier.
    node.attribute_outputs = {}
    names = {sock.identifier: sock.default_value for sock in b_node.inputs
             if sock.type == 'STRING' and sock.identifier.startswith("Value_")}
    for sock in b_node.outputs:
        identifier = sock.identifier
        # Colors have an additional output for the alpha.
        key = re.match(r"(Value_\d+)|", identifier).group(1)
        if key not in names:
            continue
        is_float3 = sock.type in {'VECTOR', 'RGBA'}
        socket = ir.SocketDef(identifier, identifier, "vector" if is_float3 else "float")
        node.outputs[identifier] = ir.ShaderOutput(socket, node)
        node.attribute_outputs[identifier] = names[key]


# Type of the Cycles node (or a function which returns it) and the function with its settings.
NODES = {
    "ShaderNodeRGBCurve": ("rgb_curves", _rgb_curve),
    "ShaderNodeVectorCurve": ("vector_curves", _vector_curve),
    "ShaderNodeFloatCurve": ("float_curve", _float_curve),
    "ShaderNodeValToRGB": ("rgb_ramp", _color_ramp),
    "ShaderNodeRGB": ("color", _rgb),
    "FunctionNodeInputVector": ("color", _input_vector),
    "ShaderNodeValue": ("value", _value),
    "FunctionNodeInputBool": ("value", _input_bool),
    "FunctionNodeInputInt": ("value", _input_int),
    "ShaderNodeCameraData": ("camera_info", None),
    "ShaderNodeInvert": ("invert", None),
    "ShaderNodeGamma": ("gamma", None),
    "ShaderNodeBrightContrast": ("brightness_contrast", None),
    "ShaderNodeMixRGB": ("mix", _mix_rgb),
    "ShaderNodeMix": (_mix_type, _mix),
    "ShaderNodeSeparateColor": ("separate_color", _color_mode),
    "ShaderNodeCombineColor": ("combine_color", _color_mode),
    "ShaderNodeSeparateXYZ": ("separate_xyz", None),
    "FunctionNodeGetVectorComponent": ("get_vector_component", None),
    "ShaderNodeCombineXYZ": ("combine_xyz", None),
    "ShaderNodeHueSaturation": ("hsv", None),
    "ShaderNodeRGBToBW": ("rgb_to_bw", None),
    "ShaderNodeMapRange": (_map_range_type, _map_range),
    "ShaderNodeClamp": ("clamp", _clamp),
    "ShaderNodeMath": ("math", _math),
    "FunctionNodeBooleanMath": ("boolean_math", _math),
    "FunctionNodeIntegerMath": ("integer_math", _math),
    "ShaderNodeVectorMath": ("vector_math", _math),
    "ShaderNodeVectorRotate": ("vector_rotate", _vector_rotate),
    "ShaderNodeVectorTransform": ("vector_transform", _vector_transform),
    "ShaderNodeNormal": ("normal", _normal),
    "ShaderNodeMapping": ("mapping", _mapping),
    "ShaderNodeFresnel": ("fresnel", None),
    "ShaderNodeLayerWeight": ("layer_weight", None),
    "ShaderNodeAddShader": ("add_closure", None),
    "ShaderNodeMixShader": ("mix_closure", None),
    "ShaderNodeAttribute": ("attribute", _attribute),
    "ShaderNodeBackground": ("background_shader", None),
    "ShaderNodeHoldout": ("holdout", None),
    "ShaderNodeBsdfDiffuse": ("diffuse_bsdf", None),
    "ShaderNodeSubsurfaceScattering": ("subsurface_scattering", _subsurface),
    "ShaderNodeBsdfMetallic": ("metallic_bsdf", _metallic),
    "ShaderNodeBsdfAnisotropic": ("glossy_bsdf", _distribution),
    "ShaderNodeBsdfGlass": ("glass_bsdf", _distribution),
    "ShaderNodeBsdfRefraction": ("refraction_bsdf", _distribution),
    "ShaderNodeBsdfToon": ("toon_bsdf", _toon),
    "ShaderNodeBsdfHair": ("hair_bsdf", _hair),
    "ShaderNodeBsdfHairPrincipled": ("principled_hair_bsdf", _principled_hair),
    "ShaderNodeBsdfPrincipled": ("principled_bsdf", _principled),
    "ShaderNodeBsdfTranslucent": ("translucent_bsdf", None),
    "ShaderNodeBsdfTransparent": ("transparent_bsdf", None),
    "ShaderNodeBsdfRayPortal": ("ray_portal_bsdf", None),
    "ShaderNodeBsdfSheen": ("sheen_bsdf", _sheen),
    "ShaderNodeEmission": ("emission", None),
    "ShaderNodeAmbientOcclusion": ("ambient_occlusion", _ambient_occlusion),
    "ShaderNodeVolumeScatter": ("scatter_volume", _phase),
    "ShaderNodeVolumeAbsorption": ("absorption_volume", None),
    "ShaderNodeVolumeCoefficients": ("volume_coefficients", _phase),
    "ShaderNodeVolumePrincipled": ("principled_volume", None),
    "ShaderNodeNewGeometry": ("geometry", None),
    "ShaderNodeWireframe": ("wireframe", _wireframe),
    "ShaderNodeWavelength": ("wavelength", None),
    "ShaderNodeBlackbody": ("blackbody", None),
    "ShaderNodeLightPath": ("light_path", None),
    "ShaderNodeLightFalloff": ("light_falloff", None),
    "ShaderNodeObjectInfo": ("object_info", None),
    "ShaderNodeParticleInfo": ("particle_info", None),
    "ShaderNodeHairInfo": ("hair_info", None),
    "ShaderNodePointInfo": ("point_info", None),
    "ShaderNodeVolumeInfo": ("volume_info", None),
    "ShaderNodeVertexColor": ("vertex_color", _vertex_color),
    "ShaderNodeBump": ("bump", _bump),
    "ShaderNodeTexImage": ("image_texture", _image),
    "ShaderNodeTexEnvironment": ("environment_texture", _environment),
    "ShaderNodeTexGradient": ("gradient_texture", _gradient),
    "ShaderNodeTexVoronoi": ("voronoi_texture", _voronoi),
    "ShaderNodeTexMagic": ("magic_texture", _magic),
    "ShaderNodeTexWave": ("wave_texture", _wave),
    "ShaderNodeTexChecker": ("checker_texture", _checker),
    "ShaderNodeTexBrick": ("brick_texture", _brick),
    "ShaderNodeTexNoise": ("noise_texture", _noise),
    "ShaderNodeTexGabor": ("gabor_texture", _gabor),
    "ShaderNodeTexCoord": ("texture_coordinate", _tex_coord),
    "ShaderNodeTexSky": ("sky_texture", _sky),
    "ShaderNodeTexIES": ("ies_light", _ies),
    "ShaderNodeTexWhiteNoise": ("white_noise_texture", _white_noise),
    "ShaderNodeNormalMap": ("normal_map", _normal_map),
    "ShaderNodeRadialTiling": ("radial_tiling", _radial_tiling),
    "ShaderNodeTangent": ("tangent", _tangent),
    "ShaderNodeUVMap": ("uvmap", _uv_map),
    "ShaderNodeBevel": ("bevel", _bevel),
    "ShaderNodeDisplacement": ("displacement", _displacement),
    "ShaderNodeVectorDisplacement": ("vector_displacement", _displacement),
    "ShaderNodeOutputAOV": ("aov_output", _aov),
    "ShaderNodeRaycast": ("raycast", _raycast),
    "GeometryNodeInputSceneTime": ("scene_time", None),
}

# Nodes without a counterpart in Cycles which are not worth a message.
_IGNORED_NODES = frozenset((
    "NodeFrame", "NodeReroute", "NodeComment", "ShaderNodeOutputMaterial", "ShaderNodeOutputWorld",
    "ShaderNodeOutputLight", "ShaderNodeOutputLineStyle",
))

OUTPUT_NODES = ("ShaderNodeOutputMaterial", "ShaderNodeOutputWorld", "ShaderNodeOutputLight")

_SOCKET_TYPES = {
    'VALUE': "float", 'BOOLEAN': "int", 'INT': "int", 'VECTOR': "vector", 'RGBA': "color",
    'STRING': "string", 'SHADER': "closure",
}


def _find_output_node(tree):
    """The output node of a node tree which Cycles renders, None if there is none.

    Must be the node Blender itself picks for Cycles, which the Python API exposes as
    `ShaderNodeTree.get_output_node('CYCLES')`; also for group trees.


    Any material, world or light output node counts, whatever the tree belongs to. A node made
    for Cycles alone wins over one for all renderers. Among the nodes of the same target the
    active one is used, the first one in the tree if none of them is active.
    """
    outputs = [node for node in tree.nodes if node.bl_idname in OUTPUT_NODES]
    for target in ('CYCLES', 'ALL'):
        candidates = [node for node in outputs if node.target == target]
        if candidates:
            return next((node for node in candidates if node.is_active_output), candidates[0])
    return None


def _can_inline(tree):
    """Whether it is safe to have the tree inlined.

    Blender 5.2 never returns from inlining a tree with a menu linked to a shader socket. Such
    links are invalid, so refuse all links of menus to sockets of another type.
    """
    # Every group is only looked into once, also groups which contain themselves.
    trees = [tree]
    visited = {tree.as_pointer()}
    while trees:
        tree = trees.pop()
        for link in tree.links:
            if (link.from_socket.type == 'MENU' and
                    link.to_socket.type not in {'MENU', 'CUSTOM'}):
                return False
        for node in tree.nodes:
            group = getattr(node, "node_tree", None)
            if group is not None and group.as_pointer() not in visited:
                visited.add(group.as_pointer())
                trees.append(group)
    return True


def _add_nodes(graph, id, kind, context):
    """Add the nodes of the tree of a material, light or world."""
    if kind == "surface":
        inline = bpy.types.InlineShaderNodes.from_material
    elif kind == "world":
        inline = bpy.types.InlineShaderNodes.from_world
    else:
        inline = bpy.types.InlineShaderNodes.from_light

    output = _find_output_node(id.node_tree)
    if ((output is None or output.target == 'ALL') and
            (bpy.app.version >= (5, 3, 0) or _can_inline(id.node_tree))):
        try:
            # Owns the inlined tree, has to stay alive.
            inlined = inline(id)
            converter = _TreeConverter(graph, inlined.node_tree, id, context)
            converter.convert()
            return
        except (RuntimeError, TypeError, AttributeError, ReferenceError) as error:
            context.warnings.append("The nodes of {:s} could not be inlined: {!s}".format(
                id.name, error))
            _clear(graph)
    # The inlined tree has only the outputs for all renderers.
    _TreeConverter(graph, id.node_tree, id, context).convert()


def _clear(graph):
    for node in list(graph.nodes):
        if node is not graph.output:
            graph.remove(node)
    for sock in graph.output.inputs.values():
        sock.disconnect()


class _TreeConverter:
    """Adds the nodes of one Blender node tree to a graph, port of ``add_nodes_inlined``."""

    def __init__(self, graph, tree, id, context, proxy_inputs=None, proxy_outputs=None,
                 parents=(), use_output=True):
        self.graph = graph
        self.tree = tree
        self.id = id
        self.context = context
        # Proxy nodes for the sockets of the group this is the tree of, by identifier.
        self.proxy_inputs = proxy_inputs or {}
        self.proxy_outputs = proxy_outputs or {}
        # Trees this one is nested in, against groups which contain themselves.
        self.parents = parents + (tree.as_pointer(),)
        # The output node can be in a group, when there is none outside of it.
        self.output_node = _find_output_node(tree) if use_output else None
        # Blender sockets to the sockets of the graph. Muted nodes can result in multiple inputs
        # mapping to the same Blender socket.
        self.input_map = {}
        self.output_map = {}

    def convert(self):
        for b_node in self.tree.nodes:
            try:
                self.add_node(b_node)
            except Exception as error:
                # The node is left out, whatever is linked to it uses its own values.
                log.debug("Node %s of %s", b_node.name, self.id.name, exc_info=True)
                self.context.warnings.append("Node {!r} of {!r}: {!s}".format(
                    b_node.name, self.id.name, error))
        self.connect_nodes()

    def map_input(self, b_socket, sock):
        self.input_map.setdefault(b_socket.as_pointer(), []).append(sock)

    def map_output(self, b_socket, sock):
        self.output_map[b_socket.as_pointer()] = sock

    def add_proxy(self, type):
        node = self.graph.add("convert_{:s}_to_{:s}".format(type, type))
        return node, next(iter(node.inputs.values())), next(iter(node.outputs.values()))

    def add_node(self, b_node):
        if b_node.mute or b_node.bl_idname == "NodeReroute":
            self.add_muted(b_node)
        elif b_node.bl_idname == "ShaderNodeGroup":
            self.add_group(b_node)
        elif b_node.bl_idname == "NodeGroupInput":
            # Map each socket to a proxy node.
            for b_output in b_node.outputs:
                proxy = self.proxy_inputs.get(b_output.identifier)
                if proxy is not None:
                    self.map_output(b_output, proxy)
        elif b_node.bl_idname == "NodeGroupOutput":
            # Only the active group output is used.
            if b_node.is_active_output:
                for b_input in b_node.inputs:
                    proxy = self.proxy_outputs.get(b_input.identifier)
                    if proxy is not None:
                        self.map_input(b_input, proxy)
                        self.set_default_value(proxy, b_input)
        else:
            self.add_shader_node(b_node)

    def add_muted(self, b_node):
        """Replace a muted node with internal links."""
        links = [(link.from_socket, link.to_socket) for link in b_node.internal_links]
        if not links and b_node.bl_idname == "NodeReroute":
            links = [(b_node.inputs[0], b_node.outputs[0])]
        for b_from, b_to in links:
            # The direction of internal links is the one of the data in some versions of Blender.
            if b_from.is_output:
                b_from, b_to = b_to, b_from
            type = _SOCKET_TYPES.get(b_to.type)
            if type is None:
                continue
            node, proxy_in, proxy_out = self.add_proxy(type)
            self.map_input(b_from, proxy_in)
            self.map_output(b_to, proxy_out)
            self.set_default_value(proxy_in, b_from)

    def add_group(self, b_node):
        group_inputs = {}
        group_outputs = {}
        # Add a proxy node for each socket. Do this even if the node group has no internal tree,
        # so that links have something to connect to.
        for b_input in b_node.inputs:
            type = _SOCKET_TYPES.get(b_input.type)
            if type is not None:
                node, proxy_in, proxy_out = self.add_proxy(type)
                # Register the proxy node for internal binding.
                group_inputs[b_input.identifier] = proxy_out
                self.map_input(b_input, proxy_in)
                self.set_default_value(proxy_in, b_input)
        for b_output in b_node.outputs:
            type = _SOCKET_TYPES.get(b_output.type)
            if type is not None:
                node, proxy_in, proxy_out = self.add_proxy(type)
                group_outputs[b_output.identifier] = proxy_in
                self.map_output(b_output, proxy_out)
        tree = b_node.node_tree
        if tree is not None and tree.as_pointer() not in self.parents:
            _TreeConverter(self.graph, tree, self.id, self.context, group_inputs, group_outputs,
                           self.parents, self.output_node is None).convert()

    def add_shader_node(self, b_node):
        if b_node == self.output_node:
            node = self.graph.output
        else:
            entry = NODES.get(b_node.bl_idname)
            if entry is None:
                self.unsupported(b_node)
                return
            type, settings = entry
            node = self.graph.add(type if isinstance(type, str) else type(b_node), b_node.name)
            node.label = b_node.name
            if settings is not None:
                settings(node, b_node, self)

        # Map node sockets for linking.
        for b_input in b_node.inputs:
            # Skip unavailable sockets.
            if b_input.is_unavailable:
                continue
            sock = _find_input(b_node, node, b_input)
            if sock is not None:
                self.map_input(b_input, sock)
                self.set_default_value(sock, b_input)
        for b_output in b_node.outputs:
            if b_output.is_unavailable:
                continue
            sock = _find_output(b_node, node, b_output)
            if sock is not None:
                self.map_output(b_output, sock)

    def unsupported(self, b_node):
        if b_node.bl_idname in _IGNORED_NODES:
            return
        # Nodes which are not linked do not matter.
        if any(sock.is_linked for sock in b_node.outputs):
            self.graph.unsupported.append(b_node.bl_idname)
            self.context.warnings.append("Node {!r} of {!r} is not supported ({:s})".format(
                b_node.name, self.id.name, b_node.bl_idname))

    def set_default_value(self, sock, b_socket):
        """Copy values for non linked inputs."""
        value = getattr(b_socket, "default_value", None)
        if value is None:
            return
        type = sock.type
        if type == "float":
            if isinstance(value, (bool, int, float)):
                sock.value = float(value)
        elif type == "int":
            if isinstance(value, (bool, int, float)):
                sock.value = int(value)
        elif type in {"color", "vector", "point", "normal"}:
            if not isinstance(value, str):
                sock.value = _float3(value)
        elif type == "string":
            if isinstance(value, str):
                sock.value = _absolute_path(value, self.id)
        elif type == "boolean":
            if isinstance(value, (bool, int)):
                sock.value = bool(value)

    def connect_nodes(self):
        for b_link in self.tree.links:
            # Ignore invalid links to avoid unwanted cycles created in graph. Also ignore links
            # with unavailable sockets.
            if not b_link.is_valid or b_link.is_muted:
                continue
            b_from, b_to = b_link.from_socket, b_link.to_socket
            if b_from.is_unavailable or b_to.is_unavailable:
                continue
            # Either socket may be missing when the node was not exported, typically because the
            # node type is not supported.
            output = self.output_map.get(b_from.as_pointer())
            if output is not None:
                for sock in self.input_map.get(b_to.as_pointer(), ()):
                    self.graph.connect(output, sock)


def _by_ui_name(sockets, name):
    """Nodes are searched by the name of sockets in the user interface, as in the C++ code."""
    for sock in sockets.values():
        if sock.socket.ui_name == name:
            return sock
    return None


_MIX_INPUTS = (
    ("Factor_Float", "Factor"), ("Factor_Vector", "Factor"), ("A_Float", "A"), ("B_Float", "B"),
    ("A_Color", "A"), ("B_Color", "B"), ("A_Vector", "A"), ("B_Vector", "B"),
)
_MIX_OUTPUTS = {"Result_Float": "Result", "Result_Color": "Result", "Result_Vector": "Result"}


def _find_input(b_node, node, b_socket):
    name = b_socket.identifier
    sock = _by_ui_name(node.inputs, name)
    if sock is not None:
        return sock

    # Different internal name for shader.
    if name.startswith("Shader"):
        name = name.replace("Shader", "Closure")
    # Map mix node internal name for shader.
    if b_node.bl_idname == "ShaderNodeMix":
        for suffix, new in _MIX_INPUTS:
            if name.endswith(suffix):
                name = name.replace(suffix, new)
                break
    sock = _by_ui_name(node.inputs, name)
    if sock is not None:
        return sock

    # Different internal numbering of two sockets with same name. Note that the Blender convention
    # for unique socket names changed from . to _ at some point, so we check both to handle old
    # files.
    for suffix, number in (("_001", "2"), (".001", "2"), ("_002", "3"), (".002", "3")):
        if name.endswith(suffix):
            name = name.replace(suffix, number)
            break
    else:
        name += "1"
    return _by_ui_name(node.inputs, name)


def _find_output(b_node, node, b_socket):
    name = b_socket.identifier
    sock = _by_ui_name(node.outputs, name)
    if sock is None:
        # Different internal name for shader.
        if name == "Shader":
            name = "Closure"
        elif b_node.bl_idname == "ShaderNodeMix":
            name = _MIX_OUTPUTS.get(name, name)
        elif b_node.bl_idname == "FunctionNodeInputVector" and name == "Vector":
            # The node has an output called "Vector", and it uses the Cycles color node that has
            # an output called "Color".
            name = "Color"
        sock = _by_ui_name(node.outputs, name)
    return sock


# View layer attributes


def find_view_layer_attribute(scene, view_layer, name):
    """The value of an Attribute node of type View Layer, as an RGBA tuple of 4 floats.

    Behaviour, as the Blender manual describes the View Layer attribute type: `name` is a custom
    property name or an RNA path; it is looked up on the view layer, then on the scene, then on the
    world of the scene, and the first one found is used. A number gives (v, v, v, 1); a sequence of
    1 to 4 numbers gives its values, with missing color channels 0 and a missing alpha 1; anything
    else counts as not found. Nothing found: (0, 0, 0, 0).


    What Cycles renders decides the details: a custom property hides a built-in property of the
    same name, also when its value can't be used. A boolean counts as a number but an array of
    booleans is not found, an empty array of numbers gives (0, 0, 0, 1), and a path to one item
    of an array ("[1]" at the end) is not found.
    """
    for holder in (view_layer, scene, getattr(scene, "world", None)):
        if holder is None:
            continue
        rgba = _attribute_rgba(_view_layer_value(holder, name))
        if rgba is not None:
            return rgba
    return (0.0, 0.0, 0.0, 0.0)


# A path to one item of an array.
_ITEM_PATH = re.compile(r"\[\s*-?\d+\s*\]\s*$")


def _view_layer_value(holder, name):
    """The custom property of a name, else the value of the name as an RNA path, or None."""
    try:
        value = holder.get(name)
    except (TypeError, KeyError, AttributeError):
        value = None
    if value is not None or not name or _ITEM_PATH.search(name):
        return value
    try:
        return holder.path_resolve(name)
    except (ValueError, TypeError, AttributeError):
        return None


def _attribute_rgba(value):
    """RGBA of the value of a property, None if it is not a number or up to 4 numbers."""
    if isinstance(value, (bool, int, float)):
        value = float(value)
        return (value, value, value, 1.0)
    # Strings, data-blocks, groups of custom properties and collections are not used.
    if isinstance(value, (str, bytes)) or hasattr(value, "keys"):
        return None
    try:
        items = list(value)
    except TypeError:
        return None
    if len(items) > 4 or not all(isinstance(item, (int, float)) and not isinstance(item, bool)
                                 for item in items):
        return None
    rgba = [float(item) for item in items] + [0.0, 0.0, 0.0, 1.0][len(items):]
    return tuple(rgba)


def _resolve_view_layer_attributes(graph, context):
    """Look up and constant fold all references to view layer attributes."""
    for node in graph.nodes:
        if node.type.name != "attribute":
            continue
        type, name = attribute_name_split_type(node["attribute"])
        if type != "VIEW_LAYER":
            continue

        # Look up the value.
        value = find_view_layer_attribute(context.scene, context.view_layer, name)

        # Replace all outgoing links, using appropriate output types.
        average = _float32((value[0] + value[1] + value[2]) / 3.0)
        for output in node.outputs.values():
            if output.type == "float":
                val_float = value[3] if output.ui_name == "Alpha" else average
                val_float3 = (val_float, val_float, val_float)
            else:
                val_float = average
                val_float3 = value[:3]
            for sock in output.links:
                if sock.type == "float":
                    sock.value = val_float
                elif sock.type in simplify.FLOAT3_TYPES:
                    sock.value = val_float3
                sock.constant_folded_in = True
            output.disconnect()

        # Clear the attribute name to avoid further attempts to look up.
        node["attribute"] = ""
        context.uses_view_layer_attributes = True
