# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""The value nodes (kernel/svm/*.h, and what `compile` and `expand` of the nodes do with settings
in scene/shader_nodes.cpp).

A function of EVALUATE gets the context and the node and returns a dictionary of the names of
outputs to values. A function of PREPARE computes what is the same for all points.
"""

import numpy as np

from . import color as color_util
from . import gabor, hashing, ies, image, noise, radial_tiling, sky, textures, vec, voronoi
from .closures import fresnel_dielectric_cos
from .vec import ONE, ZERO, ZERO3, clamp, const, const3, saturate, select

EVALUATE = {}
PREPARE = {}

_F0 = np.float32(0.0)


def node(*names):
    def register(function):
        for name in names:
            EVALUATE[name] = function
        return function
    return register


def prepare(*names):
    def register(function):
        for name in names:
            PREPARE[name] = function
        return function
    return register


def _full(ctx, *arrays):
    """Arrays with the size of the largest one."""
    size = max(a.size for a in arrays)
    return [a if a.size == size else np.broadcast_to(a, (size,)) for a in arrays]


# ------------------------------------------------------------------------------------------------
# Coordinates of textures.

def _compute_texture_mapping(n):
    """Transform of TextureMapping, None when it does nothing."""
    def get(name, default):
        return n.values.get("tex_mapping." + name, default)

    translation = np.array(get("translation", (0.0, 0.0, 0.0)), np.float64)
    rotation = tuple(get("rotation", (0.0, 0.0, 0.0)))
    scale = np.array(get("scale", (1.0, 1.0, 1.0)), np.float64)
    axes = [get(axis + "_mapping", axis) for axis in "xyz"]
    use_minmax = get("use_minmax", False)
    kind = get("type", "texture")
    if (not translation.any() and not any(rotation) and (scale == 1.0).all() and
            axes == ["x", "y", "z"] and not use_minmax):
        return None
    projection = np.zeros((4, 4))
    projection[3, 3] = 1.0
    for row, axis in enumerate(axes):
        if axis != "none":
            projection[row, "xyz".index(axis)] = 1.0
    if kind in {"texture", "normal"}:
        # Keep matrix invertible.
        scale = np.where(np.abs(scale) < 1e-5, np.where(scale < 0.0, -1.0, 1.0) * 1e-5, scale)
    rows = vec.euler_to_transform([np.array([a], np.float64) for a in rotation])
    matrix = np.eye(4)
    matrix[:3, :3] = [[float(c[0]) for c in row[:3]] for row in rows]
    matrix[:3, :3] *= scale
    if kind in {"point", "texture"}:
        matrix[:3, 3] = translation
    if kind == "texture":
        # Inverse transform on texture coordinate gives forward transform on texture.
        matrix = np.linalg.inv(matrix)
    elif kind == "normal":
        # No translation for normals, and inverse transpose.
        matrix = np.linalg.inv(matrix).T
    matrix = matrix @ projection
    bounds = None
    if use_minmax:
        bounds = (const3(get("min", (-vec.FLT_MAX,) * 3)), const3(get("max", (vec.FLT_MAX,) * 3)))
    return vec.transform_from_array(matrix[:3]), bounds, kind == "normal"


class _Texture:
    """Prepared data of a texture node: the mapping, and data of its own."""

    def __init__(self, n, data=None):
        self.mapping = _compute_texture_mapping(n)
        self.data = data


@prepare("gradient_texture", "noise_texture", "gabor_texture", "voronoi_texture", "wave_texture",
         "magic_texture", "checker_texture", "brick_texture")
def _prepare_texture(program, n):
    return _Texture(n)


def _texture_vector(ctx, n):
    v = ctx.input(n, "vector")
    texture = ctx.data(n)
    mapping = texture.mapping if texture is not None else None
    if mapping is None:
        return v
    transform, bounds, normalized = mapping
    v = vec.transform_point(transform, v)
    if bounds is not None:
        v = tuple(np.minimum(np.maximum(low, c), high) for c, low, high in zip(v, *bounds))
    if normalized:
        v = vec.safe_normalize(v)
    return v


def _scaled_coordinates(ctx, n, dims, scale, *others):
    """Floats of the dimensions of a noise texture, all of the size of the points which differ."""
    if dims == 1:
        coordinates = [ctx.input(n, "w") * scale]
    else:
        coordinates = [c * scale for c in _texture_vector(ctx, n)[:min(dims, 3)]]
        if dims == 4:
            coordinates.append(ctx.input(n, "w") * scale)
    size = max(a.size for a in (*coordinates, *others))
    return [c if c.size == size else np.broadcast_to(c, (size,)).copy() for c in coordinates]


_DIMENSIONS = {"1D": 1, "2D": 2, "3D": 3, "4D": 4}


def _dimensions(n):
    value = n["dimensions"]
    return _DIMENSIONS[value] if isinstance(value, str) else int(value)


@node("noise_texture")
def _noise_texture(ctx, n):
    detail = clamp(ctx.input(n, "detail"), 0.0, 15.0)
    detail = np.nan_to_num(detail)
    roughness = np.maximum(ctx.input(n, "roughness"), 0.0)
    lacunarity = ctx.input(n, "lacunarity")
    offset = ctx.input(n, "offset")
    gain = ctx.input(n, "gain")
    distortion = ctx.input(n, "distortion")
    p = _scaled_coordinates(ctx, n, _dimensions(n), ctx.input(n, "scale"), detail, roughness,
                            lacunarity, offset, gain, distortion)
    value, color = noise.noise_texture(p, detail, roughness, lacunarity, offset, gain, distortion,
                                       n["type"], n["use_normalize"], ctx.need(n, "color"))
    return {"fac": value, "color": color}


@node("voronoi_texture")
def _voronoi_texture(ctx, n):
    scale = ctx.input(n, "scale")
    values = {name: ctx.input(n, name) for name in (
        "detail", "roughness", "lacunarity", "smoothness", "exponent", "randomness")}
    values["detail"] = np.nan_to_num(values["detail"])
    dims = _dimensions(n)
    coord = _scaled_coordinates(ctx, n, dims, scale, *values.values())
    need = ctx.program.needed.get(n, ())
    return voronoi.voronoi_texture(
        dims, coord, scale, normalize=n["use_normalize"], feature=n["feature"],
        metric=n["metric"], need=need, **values)


@node("gabor_texture")
def _gabor_texture(ctx, n):
    scale = ctx.input(n, "scale")
    frequency = ctx.input(n, "frequency")
    anisotropy = ctx.input(n, "anisotropy")
    orientation_2d = ctx.input(n, "orientation_2d")
    orientation_3d = ctx.input(n, "orientation_3d")
    coord = _full(ctx, *(c * scale for c in _texture_vector(ctx, n)), frequency, anisotropy,
                  orientation_2d, *orientation_3d)[:3]
    value, phase, intensity = gabor.gabor_texture(coord, frequency, anisotropy, orientation_2d,
                                                  orientation_3d, n["type"])
    return {"value": value, "phase": phase, "intensity": intensity}


@node("wave_texture")
def _wave_texture(ctx, n):
    scale = ctx.input(n, "scale")
    f = textures.wave([c * scale for c in _texture_vector(ctx, n)], n["wave_type"],
                      n["bands_direction"], n["rings_direction"], n["profile"],
                      ctx.input(n, "distortion"), np.nan_to_num(ctx.input(n, "detail")),
                      ctx.input(n, "detail_scale"), ctx.input(n, "detail_roughness"),
                      ctx.input(n, "phase"))
    return {"fac": f, "color": (f, f, f)}


@node("magic_texture")
def _magic_texture(ctx, n):
    color = textures.magic(_texture_vector(ctx, n), ctx.input(n, "scale"), n["depth"],
                           ctx.input(n, "distortion"))
    return {"fac": vec.average(color), "color": color}


@node("checker_texture")
def _checker_texture(ctx, n):
    scale = ctx.input(n, "scale")
    mask = textures.checker([c * scale for c in _texture_vector(ctx, n)])
    color = select(mask, ctx.input(n, "color1"), ctx.input(n, "color2"))
    return {"color": color, "fac": mask.astype(np.float32)}


@node("brick_texture")
def _brick_texture(ctx, n):
    scale = ctx.input(n, "scale")
    tint, f = textures.brick(
        [c * scale for c in _texture_vector(ctx, n)], ctx.input(n, "mortar_size"),
        ctx.input(n, "mortar_smooth"), ctx.input(n, "bias"), ctx.input(n, "brick_width"),
        ctx.input(n, "row_height"), n["offset"], n["offset_frequency"], n["squash"],
        n["squash_frequency"])
    color1 = ctx.input(n, "color1")
    color2 = ctx.input(n, "color2")
    tinted = tuple((1.0 - tint) * a + tint * b for a, b in zip(color1, color2))
    color1 = select(f != 1.0, tinted, color1)
    mortar = ctx.input(n, "mortar")
    return {"color": tuple(a * (1.0 - f) + b * f for a, b in zip(color1, mortar)), "fac": f}


@node("white_noise_texture")
def _white_noise_texture(ctx, n):
    dims = _dimensions(n)
    v = ctx.input(n, "vector")
    w = ctx.input(n, "w")
    result = {}
    if ctx.need(n, "color"):
        result["color"] = textures.white_noise_color(dims, v, w)
    if ctx.need(n, "value"):
        result["value"] = textures.white_noise_value(dims, v, w)
    return result


@node("gradient_texture")
def _gradient_texture(ctx, n):
    f = textures.gradient(_texture_vector(ctx, n), n["gradient_type"])
    return {"fac": f, "color": (f, f, f)}


# ------------------------------------------------------------------------------------------------
# Images.

_DATA_COLORSPACES = {"data", "Non-Color", "Raw", "raw", "Utility - Raw", "Generic Data", "NONE"}


def _load_image(program, n, extension):
    """The texture of the pixels, or of the tiles. The pixels are in the form the kernel has them:
    alpha is associated unless the alpha type is another one."""
    images = program.images
    ref = getattr(n, "image", None)
    tiles = n.values.get("tiles")
    pixels = None
    textures_of_tiles = None
    if images is not None and ref is not None:
        if tiles is not None and len(tiles) and hasattr(images, "get_tile"):
            textures_of_tiles = {}
            for number in (int(t) for t in tiles):
                tile = images.get_tile(ref, number)
                if tile is not None:
                    textures_of_tiles[number] = _texture_of(tile)
                    pixels = pixels or tile
        else:
            pixels = images.get(ref)
    alpha_type = n["alpha_type"]
    unassociate = False
    if "alpha" in n.outputs and n.outputs["alpha"].links and n.type.name == "image_texture":
        is_data = (n.values.get("colorspace") in _DATA_COLORSPACES or
                   getattr(pixels, "is_data", False))
        unassociate = not (is_data or alpha_type in {"channel_packed", "ignore"})
    texture = None
    if pixels is not None and textures_of_tiles is None:
        texture = _texture_of(pixels)
    return image.Image(texture, textures_of_tiles, bool(getattr(pixels, "srgb", False)),
                       n["interpolation"], extension, unassociate, alpha_type == "ignore")


def _texture_of(pixels):
    array = np.asarray(pixels.pixels)
    if array.size == 0:
        return None
    return image.Texture(array)


@prepare("image_texture")
def _prepare_image(program, n):
    return _Texture(n, _load_image(program, n, n["extension"]))


@prepare("environment_texture")
def _prepare_environment(program, n):
    return _Texture(n, _load_image(program, n, "periodic"))


def _missing(ctx, n):
    return (*ctx.input(n, "missing"), ctx.input(n, "missing_alpha"))


def _image_result(rgba):
    return {"color": rgba[:3], "alpha": rgba[3]}


@node("image_texture")
def _image_texture(ctx, n):
    missing = _missing(ctx, n)
    texture = ctx.data(n)
    if texture is None:
        return _image_result(missing)
    co = _texture_vector(ctx, n)
    projection = n["projection"]
    if projection == "box":
        normal = ctx.chunk.normal_to_object(ctx.chunk.N)
        return _image_result(image.sample_box(texture.data, co, normal, n["projection_blend"],
                                              missing))
    if projection in {"sphere", "tube"}:
        co = tuple((c - 0.5) * 2.0 for c in co)
        u, v = vec.map_to_sphere(co) if projection == "sphere" else vec.map_to_tube(co)
    else:
        u, v = co[:2]
    return _image_result(texture.data.sample(u, v, missing))


@node("environment_texture")
def _environment_texture(ctx, n):
    missing = _missing(ctx, n)
    texture = ctx.data(n)
    if texture is None:
        return _image_result(missing)
    co = vec.safe_normalize(_texture_vector(ctx, n))
    if n["projection"] == "mirror_ball":
        u, v = vec.direction_to_mirrorball(co)
    else:
        u, v = vec.direction_to_equirectangular(co)
    return _image_result(texture.data.sample(u, v, missing))


@prepare("sky_texture")
def _prepare_sky(program, n):
    # The settings are simplified with the graph.
    return _Texture(n, sky.Sky(n, program.graph.simplified))


@node("sky_texture")
def _sky_texture(ctx, n):
    texture = ctx.data(n)
    if texture is None:
        return {}
    color = texture.data.evaluate(_texture_vector(ctx, n), ctx.space, ctx.chunk.points.hide_sun)
    return {"color": color}


@prepare("ies_light")
def _prepare_ies(program, n):
    text = n["ies"]
    if not text and n["filename"]:
        with open(n["filename"], encoding="latin-1") as file:
            text = file.read()
    return _Texture(n, ies.load(text))


@node("ies_light")
def _ies_light(ctx, n):
    strength = ctx.input(n, "strength")
    texture = ctx.data(n)
    if texture is None or texture.data is None:
        # As the kernel without data.
        return {"fac": strength * 100.0}
    v = vec.normalize(_texture_vector(ctx, n))
    v_angle = vec.safe_acos(-v[2])
    h_angle = np.arctan2(v[0], v[1]) + vec.PI
    return {"fac": strength * texture.data.lookup(*_full(ctx, h_angle, v_angle))}


# ------------------------------------------------------------------------------------------------
# Geometry and the scene.

def texture_generated(chunk):
    """Texture coordinate "Generated": the position without the attribute."""
    if not chunk.points.has_object:
        return chunk.P
    generated = chunk.vector("generated")
    if generated is not None:
        return generated
    attribute = chunk.attribute("generated")
    if attribute is not None and len(attribute) >= 3:
        return attribute[:3]
    return chunk.position_to_object(chunk.P)


def _has_generated(chunk):
    return chunk.vector("generated") is not None or chunk.attribute("generated") is not None


def _tangent_from(chunk, direction):
    tangent = chunk.normal_to_world(direction)
    normal = chunk.N
    return vec.cross(normal, vec.safe_normalize(vec.cross(tangent, normal)))


def primitive_tangent(chunk):
    """Spherical tangent from generated coordinates."""
    tangent = chunk.vector("T")
    if tangent is not None:
        return tangent
    if not _has_generated(chunk):
        return ZERO3
    g = texture_generated(chunk)
    return _tangent_from(chunk, (-(g[1] - 0.5), (g[0] - 0.5), ZERO))


def _fac_of_attribute(components):
    """Value of an attribute as a float (NODE_ATTR_OUTPUT_FLOAT)."""
    if len(components) < 3:
        return components[0]
    return vec.average(components[:3])


def _float_attribute(chunk, name):
    components = chunk.attribute(name)
    return None if components is None else _fac_of_attribute(components)


@node("geometry")
def _geometry(ctx, n):
    chunk = ctx.chunk
    result = {
        "position": chunk.P,
        "normal": chunk.N,
        "true_normal": chunk.Ng,
        "incoming": chunk.I,
        "parametric": chunk.vector("parametric") or ZERO3,
        "backfacing": chunk.float("backfacing"),
    }
    if ctx.need(n, "tangent"):
        result["tangent"] = primitive_tangent(chunk)
    for name in ("pointiness", "random_per_island"):
        # Both are expensive to make for the points.
        if ctx.need(n, name):
            value = _float_attribute(chunk, name)
            result[name] = chunk.float(name) if value is None else value
    return result


@prepare("texture_coordinate")
def _prepare_texture_coordinate(program, n):
    return vec.transform_from_array(n["ob_tfm"]) if n["use_transform"] else None


@node("texture_coordinate")
def _texture_coordinate(ctx, n):
    chunk = ctx.chunk
    result = {}
    if ctx.need(n, "generated"):
        if n["from_dupli"] and chunk.points.has_object:
            result["generated"] = chunk.vector("dupli_generated") or ZERO3
        else:
            result["generated"] = texture_generated(chunk)
    if ctx.need(n, "normal"):
        result["normal"] = chunk.normal_to_object(chunk.N)
    if ctx.need(n, "UV"):
        result["UV"] = chunk.vector("dupli_uv" if n["from_dupli"] else "uv") or ZERO3
    if ctx.need(n, "object"):
        if n["use_transform"]:
            result["object"] = vec.transform_point(
                ctx.data(n) or vec.transform_from_array(n["ob_tfm"]), chunk.P)
        else:
            result["object"] = chunk.position_to_object(chunk.P)
    if ctx.need(n, "camera"):
        p = chunk.P
        if not chunk.points.has_object:
            p = vec.add(p, chunk.vector("camera_position") or ZERO3)
        result["camera"] = _world_to_camera(chunk, p)
    if ctx.need(n, "window"):
        window = chunk.vector("window") or ZERO3
        result["window"] = (window[0], window[1], ZERO)
    if ctx.need(n, "reflection"):
        incoming = chunk.I
        if chunk.points.has_object:
            incoming = vec.neg(vec.reflect(incoming, chunk.N))
        result["reflection"] = incoming
    return result


def _world_to_camera(chunk, p):
    t = chunk.transform("world_to_camera")
    return p if t is None else vec.transform_point(t, p)


@node("uvmap")
def _uv_map(ctx, n):
    chunk = ctx.chunk
    if n["from_dupli"]:
        return {"UV": chunk.vector("dupli_uv") or ZERO3}
    if not chunk.points.has_object:
        return {"UV": ZERO3}
    if not n["attribute"]:
        return {"UV": chunk.vector("uv") or ZERO3}
    return {"UV": _color_of_attribute(chunk.attribute(n["attribute"])) or ZERO3}


def _color_of_attribute(components):
    """Value of an attribute as a vector (NODE_ATTR_OUTPUT_FLOAT3)."""
    if components is None:
        return None
    if len(components) == 1:
        return components * 3
    if len(components) == 2:
        return (*components, ZERO)
    return components[:3]


@node("attribute")
def _attribute(ctx, n):
    chunk = ctx.chunk
    name = n["attribute"]
    components = chunk.attribute(name) if chunk.points.has_object else None
    if components is None and chunk.points.has_object:
        # Standard attributes which are given as data of the points.
        if name in {"pointiness", "random_per_island"}:
            if chunk.points.get(name) is not None:
                components = (chunk.float(name),)
        elif name == "generated":
            components = texture_generated(chunk)
        elif name == "uv":
            components = chunk.vector("uv")
    if components is None:
        missing = ctx.input(n, "missing")
        return {"color": missing, "vector": missing, "fac": vec.average(missing),
                "alpha": ctx.input(n, "missing_alpha")}
    color = _color_of_attribute(components)
    return {"color": color, "vector": color, "fac": _fac_of_attribute(components),
            "alpha": components[3] if len(components) == 4 else ONE}


@node("vertex_color")
def _vertex_color(ctx, n):
    name = n["layer_name"] or "vertex_color"
    components = ctx.chunk.attribute(name) if ctx.chunk.points.has_object else None
    if components is None:
        return {"color": ZERO3, "alpha": ZERO}
    return {"color": _color_of_attribute(components),
            "alpha": components[3] if len(components) == 4 else ONE}


@node("volume_info")
def _volume_info(ctx, n):
    chunk = ctx.chunk
    result = {"color": _color_of_attribute(chunk.attribute("color")) or ZERO3}
    for name in ("density", "flame", "temperature"):
        value = _float_attribute(chunk, name)
        result[name] = ZERO if value is None else value
    return result


@node("object_info")
def _object_info(ctx, n):
    chunk = ctx.chunk
    location = chunk.vector("object_location")
    if location is None:
        location = ZERO3
        t = chunk.transform("object_to_world")
        if t is not None and chunk.points.has_object:
            location = tuple(row[3] for row in t)
    return {
        "location": location,
        "color": chunk.vector("object_color") or ZERO3,
        "alpha": chunk.float("object_alpha"),
        "object_index": chunk.float("object_index"),
        "material_index": chunk.float("material_index"),
        "random": chunk.float("object_random"),
    }


@node("particle_info")
def _particle_info(ctx, n):
    chunk = ctx.chunk
    index = chunk.item("particle", "index", 1)
    random = hashing.uint_to_float(hashing.hash_uint2(index.astype(np.int64).astype(np.uint32),
                                                      np.zeros(1, np.uint32)))
    result = {"index": index, "random": random}
    for name in ("age", "lifetime", "size"):
        result[name] = chunk.item("particle", name, 1)
    for name in ("location", "velocity", "angular_velocity"):
        result[name] = chunk.item("particle", name, 3)
    return result


@node("hair_info")
def _hair_info(ctx, n):
    chunk = ctx.chunk

    def attribute(name, standard):
        value = _float_attribute(chunk, standard)
        return chunk.item("hair", name, 1) if value is None else value

    return {
        "is_strand": chunk.item("hair", "is_strand", 1),
        "intercept": attribute("intercept", "curve_intercept"),
        "size": attribute("length", "curve_length"),
        "thickness": chunk.item("hair", "thickness", 1),
        "tangent_normal": chunk.item("hair", "tangent_normal", 3),
        "index": attribute("random", "curve_random"),
    }


@node("point_info")
def _point_info(ctx, n):
    chunk = ctx.chunk
    random = _float_attribute(chunk, "point_random")
    return {
        "position": chunk.item("point", "position", 3),
        "radius": chunk.item("point", "radius", 1),
        "random": chunk.item("point", "random", 1) if random is None else random,
    }


@node("scene_time")
def _scene_time(ctx, n):
    return {"seconds": ctx.chunk.float("seconds"), "frame": ctx.chunk.float("frame")}


@node("light_path")
def _light_path(ctx, n):
    f = ctx.chunk.float
    result = {name + "_ray": f(name) for name in (
        "is_camera", "is_shadow", "is_diffuse", "is_glossy", "is_singular", "is_reflection",
        "is_transmission", "is_volume_scatter")}
    for name in ("ray_length", "ray_depth", "diffuse_depth", "glossy_depth", "transparent_depth",
                 "transmission_depth", "portal_depth"):
        result[name] = f(name)
    return result


@node("light_falloff")
def _light_falloff(ctx, n):
    strength = ctx.input(n, "strength")
    size = ctx.chunk.float("ray_length")
    smooth = ctx.input(n, "smooth")
    squared = size * size
    # Distant lights overflow when using most outputs of the light falloff node. So just ignore
    # the node in that case.
    distant = size >= np.float32(vec.FLT_MAX)

    def falloff(value):
        softened = np.where(smooth > 0.0, value * (squared / (smooth + squared)), value)
        return np.where(distant, strength, softened)

    return {"quadratic": falloff(strength), "linear": falloff(strength * size),
            "constant": falloff(strength * squared)}


@node("camera_info")
def _camera_info(ctx, n):
    v = _world_to_camera(ctx.chunk, ctx.chunk.P)
    return {"view_vector": vec.normalize(v), "view_z_depth": v[2], "view_distance": vec.length(v)}


@node("fresnel")
def _fresnel(ctx, n):
    chunk = ctx.chunk
    # Only a linked normal is used, the flag of the input is the one of OSL.
    normal = ctx.input(n, "normal") if n.inputs["normal"].link else chunk.N
    eta = np.maximum(ctx.input(n, "IOR"), 1e-5)
    eta = np.where(chunk.float("backfacing") != 0.0, 1.0 / eta, eta)
    return {"fac": fresnel_dielectric_cos(vec.dot(chunk.I, normal), eta)}


@node("layer_weight")
def _layer_weight(ctx, n):
    chunk = ctx.chunk
    normal = ctx.input(n, "normal") if n.inputs["normal"].link else chunk.N
    blend = ctx.input(n, "blend")
    cos = vec.dot(chunk.I, normal)
    result = {}
    if ctx.need(n, "fresnel"):
        eta = np.maximum(1.0 - blend, 1e-5)
        eta = np.where(chunk.float("backfacing") != 0.0, eta, 1.0 / eta)
        result["fresnel"] = fresnel_dielectric_cos(cos, eta)
    if ctx.need(n, "facing"):
        f = np.abs(cos)
        b = clamp(blend, 0.0, 1.0 - 1e-5)
        b = np.where(b < 0.5, 2.0 * b, 0.5 / (1.0 - b))
        result["facing"] = 1.0 - np.where(blend != 0.5, np.power(f, b), f)
    return result


@node("ambient_occlusion")
def _ambient_occlusion(ctx, n):
    # Nothing is hit without a scene.
    return {"color": ctx.input(n, "color"), "ao": ONE}


@node("bevel")
def _bevel(ctx, n):
    return {"bevel": ctx.input(n, "normal")}


@node("raycast")
def _raycast(ctx, n):
    return {"is_hit": ZERO, "is_self_hit": ZERO, "hit_distance": ctx.input(n, "length"),
            "hit_position": ZERO3, "hit_normal": ZERO3}


@node("wireframe")
def _wireframe(ctx, n):
    return {"fac": ctx.chunk.float("wireframe")}


@node("wavelength")
def _wavelength(ctx, n):
    color = ctx.space.from_xyz(color_util.wavelength_xyz(ctx.input(n, "wavelength")))
    # Empirical scale from lg to make all comps <= 1.
    return {"color": vec.each(lambda c: np.maximum(c * np.float32(1.0 / 2.52), 0.0), color)}


@node("blackbody")
def _blackbody(ctx, n):
    color = ctx.space.from_rec709(color_util.blackbody_rec709(ctx.input(n, "temperature")))
    return {"color": vec.each(lambda c: np.maximum(c, 0.0), color)}


# ------------------------------------------------------------------------------------------------
# Normals, bump and displacement.

@node("normal")
def _normal(ctx, n):
    direction = vec.normalize(const3(n["direction"]))
    normal = vec.normalize(ctx.input(n, "normal"))
    return {"normal": direction, "dot": vec.dot(direction, normal)}


@node("set_normal")
def _set_normal(ctx, n):
    return {"normal": ctx.input(n, "direction")}


@node("bump")
def _bump(ctx, n):
    """Without derivatives: the normal. With them the heights at the shifted positions would be
    needed, nothing which is baked depends on it."""
    return {"normal": ctx.input(n, "normal")}


@node("normal_map")
def _normal_map(ctx, n):
    chunk = ctx.chunk
    color = [2.0 * (c - 0.5) for c in ctx.input(n, "color")]
    if n["convention"] == "directx":
        color[1] = -color[1]
    back = chunk.float("backfacing") != 0.0
    strength = ctx.input(n, "strength")
    space = n["space"]
    interpolate = False
    if space == "tangent":
        if not chunk.points.has_object:
            return {"normal": chunk.N}
        prefix = n["attribute"] + "." if n["attribute"] else ""
        kind = "tangent" if n["base"] == "displaced" else "undisplaced_tangent"
        tangent = sign = None
        for name in (kind, "tangent"):
            tangent = tangent or chunk.attribute(prefix + name)
            sign = sign or chunk.attribute(prefix + name + "_sign")
        if tangent is None or sign is None or len(tangent) < 3:
            # Fall back to unperturbed normal.
            return {"normal": chunk.N}
        normal = chunk.N
        # The normal is already inverted, which is too soon for the math here.
        normal = select(back, vec.neg(normal), normal)
        normal = chunk.normal_to_object(normal)
        color[0] = color[0] * strength
        color[1] = color[1] * strength
        color[2] = vec.mix(1.0, color[2], saturate(strength))
        bitangent = vec.scale(vec.cross(normal, tangent[:3]), sign[0])
        result = vec.safe_normalize(tuple(
            t * color[0] + b * color[1] + z * color[2]
            for t, b, z in zip(tangent, bitangent, normal)))
        result = chunk.normal_to_world(result)
    else:
        interpolate = True
        if space in {"blender_object", "blender_world"}:
            # Strange blender convention.
            color[1] = -color[1]
            color[2] = -color[2]
        if space in {"object", "blender_object"}:
            result = chunk.normal_to_world(tuple(color))
        else:
            result = vec.safe_normalize(tuple(color))
    result = select(back, vec.neg(result), result)
    if interpolate:
        s = np.maximum(strength, 0.0)
        mixed = vec.safe_normalize(tuple(a + (b - a) * s for a, b in zip(chunk.N, result)))
        result = select(strength != 1.0, mixed, result)
    valid = np.isfinite(result[0] + result[1] + result[2]) & (
        (result[0] != 0.0) | (result[1] != 0.0) | (result[2] != 0.0))
    return {"normal": select(valid, result, chunk.N)}


@node("tangent")
def _tangent(ctx, n):
    chunk = ctx.chunk
    if n["direction_type"] == "uv_map":
        name = n["attribute"] + ".tangent" if n["attribute"] else "tangent"
        components = chunk.attribute(name)
        if components is None:
            return {"tangent": ZERO3}
        direction = _color_of_attribute(components)
    else:
        g = texture_generated(chunk) if _has_generated(chunk) else chunk.P
        axis = n["axis"]
        if axis == "x":
            direction = (ZERO, -(g[2] - 0.5), (g[1] - 0.5))
        elif axis == "y":
            direction = (-(g[2] - 0.5), ZERO, (g[0] - 0.5))
        else:
            direction = (-(g[1] - 0.5), (g[0] - 0.5), ZERO)
    return {"tangent": _tangent_from(chunk, direction)}


@node("displacement")
def _displacement(ctx, n):
    chunk = ctx.chunk
    amount = (ctx.input(n, "height") - ctx.input(n, "midlevel")) * ctx.input(n, "scale")
    d = ctx.input(n, "normal")
    if n["space"] == "object":
        return {"displacement": chunk.direction_to_world(
            vec.scale(chunk.normal_to_object(d), amount))}
    return {"displacement": vec.scale(d, amount)}


@node("vector_displacement")
def _vector_displacement(ctx, n):
    chunk = ctx.chunk
    midlevel = ctx.input(n, "midlevel")
    scale = ctx.input(n, "scale")
    d = tuple((c - midlevel) * scale for c in ctx.input(n, "vector"))
    space = n["space"]
    if space == "tangent":
        normal = chunk.normal_to_object(chunk.N)
        prefix = n["attribute"] + "." if n["attribute"] else ""
        tangent = chunk.attribute(prefix + "tangent")
        tangent = tangent[:3] if tangent is not None and len(tangent) >= 3 else ZERO3
        bitangent = vec.safe_normalize(vec.cross(normal, tangent))
        sign = chunk.attribute(prefix + "tangent_sign")
        if sign is not None:
            bitangent = vec.scale(bitangent, sign[0])
        d = tuple(t * d[0] + z * d[1] + b * d[2] for t, z, b in zip(tangent, normal, bitangent))
    if space != "world":
        d = chunk.direction_to_world(d)
    return {"displacement": d}


# ------------------------------------------------------------------------------------------------
# Constants, conversion.

@node("value")
def _value(ctx, n):
    return {"value": const(n["value"])}


@node("color")
def _color(ctx, n):
    return {"color": const3(n["value"])}


@node("rgb_to_bw")
def _rgb_to_bw(ctx, n):
    return {"val": ctx.space.to_gray(ctx.input(n, "color"))}


def _register_convert():
    """The nodes convert_A_to_B."""
    vectors = ("color", "vector", "point", "normal")
    floats = ("float",)
    ints = ("int",)

    def make(a, b):
        source = "value_" + a
        target = "value_" + b

        def convert(ctx, n):
            value = ctx.input(n, source)
            if a in vectors:
                if b in vectors:
                    return {target: value}
                value = ctx.space.to_gray(value) if a == "color" else vec.average(value)
            elif b in vectors:
                value = value.astype(np.float32, copy=False)
                return {target: (value, value, value)}
            return {target: value.astype(np.int32 if b in ints else np.float32, copy=False)}

        EVALUATE["convert_{:s}_to_{:s}".format(a, b)] = convert

    for a in vectors + floats + ints:
        for b in vectors + floats + ints:
            make(a, b)


_register_convert()


# ------------------------------------------------------------------------------------------------
# Math.

_MATH = {
    "add": lambda a, b, c: a + b,
    "subtract": lambda a, b, c: a - b,
    "multiply": lambda a, b, c: a * b,
    "divide": lambda a, b, c: vec.safe_divide(a, b),
    "multiply_add": lambda a, b, c: a * b + c,
    "power": lambda a, b, c: vec.safe_pow(a, b),
    "logarithm": lambda a, b, c: vec.safe_log(a, b),
    "sqrt": lambda a, b, c: vec.safe_sqrt(a),
    "inversesqrt": lambda a, b, c: vec.inverse_sqrt(a),
    "absolute": lambda a, b, c: np.abs(a),
    "radians": lambda a, b, c: a * (vec.PI / 180.0),
    "degrees": lambda a, b, c: a * (180.0 / vec.PI),
    "minimum": lambda a, b, c: np.fmin(a, b),
    "maximum": lambda a, b, c: np.fmax(a, b),
    "less_than": lambda a, b, c: (a < b).astype(np.float32),
    "greater_than": lambda a, b, c: (a > b).astype(np.float32),
    "round": lambda a, b, c: np.floor(a + 0.5),
    "floor": lambda a, b, c: np.floor(a),
    "ceil": lambda a, b, c: np.ceil(a),
    "fraction": lambda a, b, c: a - np.floor(a),
    "modulo": lambda a, b, c: vec.safe_modulo(a, b),
    "floored_modulo": lambda a, b, c: vec.safe_floored_modulo(a, b),
    "trunc": lambda a, b, c: np.trunc(a),
    "snap": lambda a, b, c: np.floor(vec.safe_divide(a, b)) * b,
    "wrap": lambda a, b, c: vec.wrap(a, b, c),
    "pingpong": lambda a, b, c: vec.pingpong(a, b),
    "sine": lambda a, b, c: np.sin(a),
    "cosine": lambda a, b, c: np.cos(a),
    "tangent": lambda a, b, c: np.tan(a),
    "sinh": lambda a, b, c: np.sinh(a),
    "cosh": lambda a, b, c: np.cosh(a),
    "tanh": lambda a, b, c: np.tanh(a),
    "arcsine": lambda a, b, c: vec.safe_asin(a),
    "arccosine": lambda a, b, c: vec.safe_acos(a),
    "arctangent": lambda a, b, c: np.arctan(a),
    "arctan2": lambda a, b, c: np.where((a == 0.0) & (b == 0.0), _F0, np.arctan2(a, b)),
    "sign": lambda a, b, c: vec.compatible_sign(a),
    "exponent": lambda a, b, c: np.exp(a),
    "compare": lambda a, b, c: (
        (a == b) | (np.abs(a - b) <= np.maximum(c, vec.FLT_EPSILON))).astype(np.float32),
    "smoothmin": lambda a, b, c: vec.smoothmin(a, b, c),
    "smoothmax": lambda a, b, c: -vec.smoothmin(-a, -b, c),
}


@node("math")
def _math(ctx, n):
    function = _MATH.get(n["math_type"])
    if function is None:
        return {}
    value = function(ctx.input(n, "value1"), ctx.input(n, "value2"), ctx.input(n, "value3"))
    if n["use_clamp"]:
        value = saturate(value)
    return {"value": value}


def _floored_modulo_vector(a, b):
    return np.where(b == 0.0, _F0, a - np.floor(a / b) * b)


def _vector_wrap(value, high, low):
    return _floored_modulo_vector(value - low, high - low) + low


_VECTOR_MATH = {
    "add": lambda a, b, c, s: vec.add(a, b),
    "subtract": lambda a, b, c, s: vec.sub(a, b),
    "multiply": lambda a, b, c, s: vec.mul(a, b),
    "divide": lambda a, b, c, s: vec.each(vec.safe_divide, a, b),
    "cross_product": lambda a, b, c, s: vec.cross(a, b),
    "project": lambda a, b, c, s: vec.project(a, b),
    "reflect": lambda a, b, c, s: vec.reflect(a, vec.safe_normalize(b)),
    "refract": lambda a, b, c, s: vec.refract(a, vec.safe_normalize(b), s),
    "faceforward": lambda a, b, c, s: select(vec.dot(c, b) < 0.0, a, vec.neg(a)),
    "multiply_add": lambda a, b, c, s: vec.add(vec.mul(a, b), c),
    "scale": lambda a, b, c, s: vec.scale(a, s),
    "normalize": lambda a, b, c, s: vec.safe_normalize(a),
    "snap": lambda a, b, c, s: vec.each(lambda x, y: np.floor(vec.safe_divide(x, y)) * y, a, b),
    "round": lambda a, b, c, s: vec.each(lambda x: np.floor(x + 0.5), a),
    "floor": lambda a, b, c, s: vec.each(np.floor, a),
    "ceil": lambda a, b, c, s: vec.each(np.ceil, a),
    "modulo": lambda a, b, c, s: vec.each(vec.safe_modulo, a, b),
    "wrap": lambda a, b, c, s: vec.each(_vector_wrap, a, b, c),
    "fraction": lambda a, b, c, s: vec.each(vec.fract, a),
    "absolute": lambda a, b, c, s: vec.each(np.abs, a),
    "power": lambda a, b, c, s: vec.each(vec.safe_pow, a, b),
    "sign": lambda a, b, c, s: vec.each(vec.compatible_sign, a),
    "minimum": lambda a, b, c, s: vec.each(np.minimum, a, b),
    "maximum": lambda a, b, c, s: vec.each(np.maximum, a, b),
    "sine": lambda a, b, c, s: vec.each(np.sin, a),
    "cosine": lambda a, b, c, s: vec.each(np.cos, a),
    "tangent": lambda a, b, c, s: vec.each(np.tan, a),
}


@node("vector_math")
def _vector_math(ctx, n):
    kind = n["math_type"]
    a = ctx.input(n, "vector1")
    b = ctx.input(n, "vector2")
    if kind == "dot_product":
        return {"value": vec.dot(a, b)}
    if kind == "distance":
        return {"value": vec.length(vec.sub(a, b))}
    if kind == "length":
        return {"value": vec.length(a)}
    function = _VECTOR_MATH.get(kind)
    if function is None:
        return {}
    return {"vector": function(a, b, ctx.input(n, "vector3"), ctx.input(n, "scale"))}


_BOOLEAN_MATH = {
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "not": lambda a, b: ~a,
    "nand": lambda a, b: ~(a & b),
    "nor": lambda a, b: ~(a | b),
    "xnor": lambda a, b: a == b,
    "xor": lambda a, b: a != b,
    "imply": lambda a, b: ~a | b,
    "nimply": lambda a, b: a & ~b,
}


@node("boolean_math")
def _boolean_math(ctx, n):
    a = ctx.input(n, "boolean1") > 0
    b = ctx.input(n, "boolean2") > 0
    return {"boolean": _BOOLEAN_MATH[n["math_type"]](a, b).astype(np.int32)}


def _int_divide(a, b):
    """The C operator /, zero for a division by zero."""
    safe = np.where(b == 0, 1, b)
    q = np.abs(a.astype(np.int64)) // np.abs(safe.astype(np.int64))
    q = np.where((a < 0) != (safe < 0), -q, q)
    return np.where(b == 0, 0, q).astype(np.int32)


def _int_divide_floor(a, b):
    safe = np.where(b == 0, 1, b).astype(np.int64)
    return np.where(b == 0, 0, a.astype(np.int64) // safe).astype(np.int32)


def _int_modulo(a, b):
    """The C operator %, zero for a division by zero."""
    return np.where(b == 0, 0, np.fmod(a, np.where(b == 0, 1, b))).astype(np.int32)


def _int_power(base, exponent):
    base, exponent = np.broadcast_arrays(base, exponent)
    base = base.copy()
    left = np.maximum(exponent, 0)
    result = np.ones_like(base)
    negative = np.where(np.abs(base) == 1, np.where((base < 0) & (exponent & 1 != 0), -1, 1), 0)
    while left.any():
        result = np.where(left & 1 != 0, result * base, result)
        left = left >> 1
        base = base * base
    return np.where(exponent < 0, negative, result).astype(np.int32)


def _int_divide_round(a, b):
    size = np.abs(b)
    q = _int_divide(2 * np.abs(a) + size, 2 * size)
    return np.where(a >= 0, q, -q) * np.sign(b)


_INTEGER_MATH = {
    "add": lambda a, b, c: a + b,
    "subtract": lambda a, b, c: a - b,
    "multiply": lambda a, b, c: a * b,
    "divide": lambda a, b, c: _int_divide(a, b),
    "multiply_add": lambda a, b, c: a * b + c,
    "power": lambda a, b, c: _int_power(a, b),
    "floored_modulo": lambda a, b, c: _int_modulo(_int_modulo(a, b) + b, b),
    "absolute": lambda a, b, c: np.abs(a),
    "minimum": lambda a, b, c: np.minimum(a, b),
    "maximum": lambda a, b, c: np.maximum(a, b),
    "gcd": lambda a, b, c: np.gcd(a, b),
    "lcm": lambda a, b, c: np.abs(_int_divide(a, np.gcd(a, b)) * b),
    "negate": lambda a, b, c: -a,
    "sign": lambda a, b, c: np.sign(a),
    "divide_floor": lambda a, b, c: _int_divide_floor(a, b),
    "divide_ceil": lambda a, b, c: -_int_divide_floor(a, -b),
    "divide_round": lambda a, b, c: _int_divide_round(a, b),
    "modulo": lambda a, b, c: _int_modulo(a, b),
}


@node("integer_math")
def _integer_math(ctx, n):
    value = _INTEGER_MATH[n["math_type"]](ctx.input(n, "value1"), ctx.input(n, "value2"),
                                          ctx.input(n, "value3"))
    return {"value": value.astype(np.int32)}


@node("mix_closure_weight")
def _mix_closure_weight(ctx, n):
    fac = saturate(ctx.input(n, "fac"))
    weight = ctx.input(n, "weight")
    return {"weight1": weight * (1.0 - fac), "weight2": weight * fac}


@node("clamp")
def _clamp(ctx, n):
    value = ctx.input(n, "value")
    low = ctx.input(n, "min")
    high = ctx.input(n, "max")
    result = clamp(value, low, high)
    if n["clamp_type"] == "range":
        result = np.where(low > high, clamp(value, high, low), result)
    return {"result": result}


def _smootherstep(edge0, edge1, x):
    x = saturate(vec.safe_divide(x - edge0, edge1 - edge0))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


@node("map_range")
def _map_range(ctx, n):
    value = ctx.input(n, "value")
    from_min = ctx.input(n, "from_min")
    from_max = ctx.input(n, "from_max")
    to_min = ctx.input(n, "to_min")
    to_max = ctx.input(n, "to_max")
    kind = n["range_type"]
    if kind in {"smoothstep", "smootherstep"}:
        step = vec.smoothstep if kind == "smoothstep" else _smootherstep
        factor = np.where(from_min > from_max, 1.0 - step(from_max, from_min, value),
                          step(from_min, from_max, value))
    else:
        factor = (value - from_min) / (from_max - from_min)
        if kind == "stepped":
            steps = ctx.input(n, "steps")
            factor = np.where(steps > 0.0, np.floor(factor * (steps + 1.0)) / steps, _F0)
    result = np.where(from_max != from_min, to_min + factor * (to_max - to_min), _F0)
    # The clamp node which MapRangeNode::expand adds, for the linear and stepped types only.
    if kind not in {"smoothstep", "smootherstep"}:
        sock = n.inputs.get("clamp")
        use_clamp = ctx.socket(sock) if sock is not None else np.array([int(n["clamp"])])
        if use_clamp.any():
            limited = np.where(to_min > to_max, clamp(result, to_max, to_min),
                               clamp(result, to_min, to_max))
            result = np.where(use_clamp != 0, limited, result)
    return {"result": result}


@node("vector_map_range")
def _vector_map_range(ctx, n):
    value = ctx.input(n, "vector")
    kind = n["range_type"]
    use_clamp = n["use_clamp"] and kind not in {"smoothstep", "smootherstep"}
    result = []
    for v, from_min, from_max, to_min, to_max, steps in zip(
            value, *(ctx.input(n, name) for name in
                     ("from_min", "from_max", "to_min", "to_max", "steps"))):
        factor = vec.safe_divide(v - from_min, from_max - from_min)
        if kind == "stepped":
            factor = np.where(steps > 0.0, np.floor(factor * (steps + 1.0)) / steps, _F0)
        elif kind == "smoothstep":
            factor = saturate(factor)
            factor = (3.0 - 2.0 * factor) * (factor * factor)
        elif kind == "smootherstep":
            factor = saturate(factor)
            factor = factor * factor * factor * (factor * (factor * 6.0 - 15.0) + 10.0)
        r = to_min + factor * (to_max - to_min)
        if use_clamp:
            r = np.where(to_min > to_max, clamp(r, to_max, to_min), clamp(r, to_min, to_max))
        result.append(r)
    return {"vector": tuple(result)}


@node("mapping")
def _mapping(ctx, n):
    v = ctx.input(n, "vector")
    scale = ctx.input(n, "scale")
    kind = n["mapping_type"]
    t = vec.euler_to_transform(ctx.input(n, "rotation"))
    if kind == "point":
        r = vec.add(vec.transform_direction(t, vec.mul(v, scale)), ctx.input(n, "location"))
    elif kind == "texture":
        r = vec.transform_direction_transposed(t, vec.sub(v, ctx.input(n, "location")))
        r = vec.each(vec.safe_divide, r, scale)
    elif kind == "vector":
        r = vec.transform_direction(t, vec.mul(v, scale))
    else:
        r = vec.safe_normalize(vec.transform_direction(t, vec.each(vec.safe_divide, v, scale)))
    return {"vector": r}


@node("vector_rotate")
def _vector_rotate(ctx, n):
    v = ctx.input(n, "vector")
    center = ctx.input(n, "center")
    kind = n["rotate_type"]
    moved = vec.sub(v, center)
    if kind == "euler_xyz":
        t = vec.euler_to_transform(ctx.input(n, "rotation"))
        rotate = (vec.transform_direction_transposed if n["invert"] else vec.transform_direction)
        return {"vector": vec.add(rotate(t, moved), center)}
    axes = {"x_axis": (1.0, 0.0, 0.0), "y_axis": (0.0, 1.0, 0.0), "z_axis": (0.0, 0.0, 1.0)}
    axis = const3(axes[kind]) if kind in axes else ctx.input(n, "axis")
    size = vec.length(axis)
    angle = ctx.input(n, "angle")
    if n["invert"]:
        angle = -angle
    r = vec.rotate_around_axis(moved, vec.scale(axis, 1.0 / size), angle)
    return {"vector": select(size != 0.0, vec.add(r, center), v)}


@node("vector_transform")
def _vector_transform(ctx, n):
    chunk = ctx.chunk
    v = ctx.input(n, "vector")
    kind = n["transform_type"]
    source = n["convert_from"]
    target = n["convert_to"]
    if source == target:
        return {"vector": v}
    world_to_camera = chunk.transform("world_to_camera")
    camera_to_world = chunk.transform("camera_to_world")

    def camera(v, matrix, inverse):
        if kind == "normal":
            return vec.normalize(v if inverse is None else
                                 vec.transform_direction_transposed(inverse, v))
        if matrix is None:
            return v
        transform = vec.transform_direction if kind == "vector" else vec.transform_point
        return transform(matrix, v)

    # By way of the world. Without an object its space is the one of the world.
    if source == "camera":
        v = camera(v, camera_to_world, world_to_camera)
    elif source == "object" and chunk.points.has_object:
        function = {"normal": chunk.normal_to_world, "vector": chunk.direction_to_world,
                    "point": chunk.position_to_world}[kind]
        v = function(v)
    if target == "camera":
        v = camera(v, world_to_camera, camera_to_world)
    elif target == "object" and chunk.points.has_object:
        function = {"normal": chunk.normal_to_object, "vector": chunk.direction_to_object,
                    "point": chunk.position_to_object}[kind]
        v = function(v)
    return {"vector": v}


@node("separate_xyz")
def _separate_xyz(ctx, n):
    x, y, z = ctx.input(n, "vector")
    return {"x": x, "y": y, "z": z}


@node("combine_xyz")
def _combine_xyz(ctx, n):
    return {"vector": (ctx.input(n, "x"), ctx.input(n, "y"), ctx.input(n, "z"))}


@node("get_vector_component")
def _get_vector_component(ctx, n):
    v = ctx.input(n, "vector")
    index = ctx.input(n, "index")
    value = ZERO
    for i in range(3):
        value = np.where(index == i, v[i], value)
    return {"value": value}


@node("radial_tiling")
def _radial_tiling(ctx, n):
    x, y, _ = ctx.input(n, "vector")
    coordinates, identifier, width, rotation = radial_tiling.radial_tiling(
        x, y, ctx.input(n, "r_gon_sides"), ctx.input(n, "r_gon_roundness"), n["use_normalize"])
    return {"segment_coordinates": coordinates, "segment_id": identifier,
            "max_unit_parameter": width, "x_axis_A_angle_bisector": rotation}


# ------------------------------------------------------------------------------------------------
# Colors.

@node("mix")
def _mix(ctx, n):
    color = color_util.mix_color(n["mix_type"], saturate(ctx.input(n, "fac")),
                                 ctx.input(n, "color1"), ctx.input(n, "color2"))
    if n["use_clamp"]:
        color = vec.each(saturate, color)
    return {"color": color}


@node("mix_color")
def _mix_color(ctx, n):
    t = ctx.input(n, "fac")
    if n["use_clamp"]:
        t = saturate(t)
    color = color_util.mix_color(n["blend_type"], t, ctx.input(n, "a"), ctx.input(n, "b"))
    if n["use_clamp_result"]:
        color = vec.each(saturate, color)
    return {"result": color}


@node("mix_float")
def _mix_float(ctx, n):
    t = ctx.input(n, "fac")
    if n["use_clamp"]:
        t = saturate(t)
    return {"result": vec.endvalue_preserving_mix(ctx.input(n, "a"), ctx.input(n, "b"), t)}


@node("mix_vector")
def _mix_vector(ctx, n):
    t = ctx.input(n, "fac")
    if n["use_clamp"]:
        t = saturate(t)
    return {"result": tuple(vec.endvalue_preserving_mix(a, b, t)
                            for a, b in zip(ctx.input(n, "a"), ctx.input(n, "b")))}


@node("mix_vector_non_uniform")
def _mix_vector_non_uniform(ctx, n):
    t = ctx.input(n, "fac")
    if n["use_clamp"]:
        t = vec.each(saturate, t)
    return {"result": vec.each(vec.endvalue_preserving_mix, ctx.input(n, "a"), ctx.input(n, "b"),
                               t)}


@node("invert")
def _invert(ctx, n):
    fac = ctx.input(n, "fac")
    return {"color": vec.each(lambda c: fac * (1.0 - c) + (1.0 - fac) * c,
                              ctx.input(n, "color"))}


@node("gamma")
def _gamma(ctx, n):
    return {"color": color_util.gamma(ctx.input(n, "color"), ctx.input(n, "gamma"))}


@node("brightness_contrast")
def _brightness_contrast(ctx, n):
    return {"color": color_util.brightness_contrast(
        ctx.input(n, "color"), ctx.input(n, "bright"), ctx.input(n, "contrast"))}


@node("combine_color")
def _combine_color(ctx, n):
    return {"color": color_util.combine(n["color_type"], (
        ctx.input(n, "r"), ctx.input(n, "g"), ctx.input(n, "b")))}


@node("separate_color")
def _separate_color(ctx, n):
    r, g, b = color_util.separate(n["color_type"], ctx.input(n, "color"))
    return {"r": r, "g": g, "b": b}


@node("hsv")
def _hsv(ctx, n):
    color = ctx.input(n, "color")
    fac = ctx.input(n, "fac")
    h, s, v = color_util.rgb_to_hsv(color)
    h = vec.fract(h + ctx.input(n, "hue") + 0.5)
    s = saturate(s * ctx.input(n, "saturation"))
    v = v * ctx.input(n, "value")
    rgb = color_util.hsv_to_rgb((h, s, v))
    # Clamp color to prevent negative values caused by over saturation.
    return {"color": tuple(np.maximum(fac * a + (1.0 - fac) * b, 0.0)
                           for a, b in zip(rgb, color))}


@prepare("rgb_ramp")
def _prepare_ramp(program, n):
    ramp = np.asarray(n["ramp"], np.float32).reshape(-1, 3)
    alpha = np.asarray(n["ramp_alpha"], np.float32).reshape(-1)
    if ramp.shape[0] == 0 or ramp.shape[0] != alpha.size:
        return None
    return [ramp[:, i].copy() for i in range(3)] + [alpha]


@node("rgb_ramp")
def _rgb_ramp(ctx, n):
    tables = ctx.data(n)
    if tables is None:
        return {}
    fac = ctx.input(n, "fac")
    interpolate = n["interpolate"]
    result = {}
    if ctx.need(n, "color"):
        result["color"] = tuple(color_util.ramp_lookup(t, fac, interpolate, False)
                                for t in tables[:3])
    if ctx.need(n, "alpha"):
        result["alpha"] = color_util.ramp_lookup(tables[3], fac, interpolate, False)
    return result


@prepare("rgb_curves", "vector_curves")
def _prepare_curves(program, n):
    curves = np.asarray(n["curves"], np.float32).reshape(-1, 3)
    return [curves[:, i].copy() for i in range(3)] if curves.shape[0] else None


@node("rgb_curves", "vector_curves")
def _curves(ctx, n):
    tables = ctx.data(n)
    if tables is None:
        return {}
    fac = ctx.input(n, "fac")
    low = np.float32(n["min_x"])
    size = np.float32(n["max_x"]) - low
    result = []
    for c, table in zip(ctx.input(n, "value"), tables):
        r = color_util.ramp_lookup(table, (c - low) / size, True, n["extrapolate"])
        result.append((1.0 - fac) * c + fac * r)
    return {"value": tuple(result)}


@prepare("float_curve")
def _prepare_float_curve(program, n):
    curve = np.asarray(n["curve"], np.float32).reshape(-1)
    return curve if curve.size else None


@node("float_curve")
def _float_curve(ctx, n):
    table = ctx.data(n)
    if table is None:
        return {}
    fac = ctx.input(n, "fac")
    value = ctx.input(n, "value")
    low = np.float32(n["min_x"])
    size = np.float32(n["max_x"]) - low
    r = color_util.ramp_lookup(table, (value - low) / size, True, n["extrapolate"])
    return {"value": (1.0 - fac) * value + fac * r}


@node("output", "aov_output")
def _no_outputs(ctx, n):
    return {}
