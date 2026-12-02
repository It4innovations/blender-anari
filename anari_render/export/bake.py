# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Baked values of flattened materials (port of scene.cpp).

Flattened materials whose base color is computed by nodes a sampler can't express get it as an
image or as vertex colors, evaluated on the surface. The internal renderer evaluates with the
Cycles kernel, here it is the numpy evaluator in `svm`.
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from .. import log, svm
from ..sync import data as sd
from .material import (
    BAKE_BASE_COLOR,
    BAKE_EMISSION,
    BAKE_MASK,
    AnariPrincipled,
    AnariValue,
    link_bake,
)

# Texel budget of the atlas of one mesh and shader, the range of the cell size, and the number of
# texels along the diagonal of the scene which sets the texel size. Below the smallest cell the
# triangles are small enough for vertex colors.
ATLAS_TEXELS = 1 << 20
ATLAS_MIN_CELL = 6
ATLAS_MAX_CELL = 256
SCENE_TEXELS = 4096.0
# Name of the slot with the texture coordinates of baked images, not one of an attribute.
UV_ATTRIBUTE = "anari bake uv"


class Link:
    """What is baked of a shader: the graph and the input whose value is evaluated."""

    def __init__(self, source_graph, mode, graph, sock):
        self.source_graph = source_graph
        self.mode = mode
        self.graph = graph
        self.input = sock


def prepare(exporter, scene):
    """Find the shaders whose values are baked (`prepare_base_color_bakes`)."""
    # Only for shaders of meshes: the color is evaluated at the corners of triangles.
    mesh_shaders = set()
    other_shaders = set()
    for geom in scene.geometries.values():
        if geom.kind != "light":
            (mesh_shaders if geom.kind == "mesh" else other_shaders).update(geom.used_shaders)

    builder = exporter.new_builder(scene)
    builder.set_analysis(True)

    for shader in scene.shaders:
        link = exporter.baked.get(shader)
        calibrated = exporter.calibrated.get(shader)
        modified = shader in exporter.modified_shaders
        if not modified and (
                (link is not None and link.source_graph is shader.graph) or
                (calibrated is not None and calibrated.source_graph is shader.graph)):
            # Still the graph which was linked for baking.
            continue
        if link is not None:
            del exporter.baked[shader]
            exporter.rebake_shaders.add(shader)
        exporter.calibrated.pop(shader, None)
        if (shader.graph is None or not (modified or link is not None) or
                shader not in mesh_shaders or shader in other_shaders or
                exporter.graph_source_for(shader) is not None):
            continue
        try:
            _prepare_shader(exporter, builder, shader)
        except Exception:
            log.exception("bake of material {:s} could not be prepared".format(shader.name))

    current = set(scene.shaders)
    for table in (exporter.baked, exporter.calibrated):
        for shader in [shader for shader in table if shader not in current]:
            del table[shader]


def _prepare_shader(exporter, builder, shader):
    params = builder.evaluate_surface(shader)
    # The factor of a Mix Shader of two shaders with constant parameters, as a mask. Otherwise the
    # base color, when it is not exact and not a texture which a baked image would blur. Of
    # shaders which only emit the emission.
    if builder.evaluate_mask_mix(shader) is not None:
        mode = BAKE_MASK
    elif params.has_bsdf and params.base_color_lossy and params.base_color.is_constant():
        mode = BAKE_BASE_COLOR
    elif (not params.has_bsdf and params.has_emission and params.emissive_lossy and
          params.emissive.is_constant()):
        mode = BAKE_EMISSION
    else:
        # An image which other nodes change keeps its sampler, see `calibrate_base_color`.
        if params.has_bsdf and params.base_color_lossy and \
                params.base_color.type == AnariValue.IMAGE:
            result = link_bake(shader, BAKE_BASE_COLOR)
            if result is not None:
                log.trace("bake {:s}: base color linked for its average".format(shader.name))
                exporter.calibrated[shader] = Link(shader.graph, BAKE_BASE_COLOR, *result)
        return
    result = link_bake(shader, mode)
    if result is None:
        return
    log.trace("bake {:s}: {:s} linked for baking".format(shader.name, str(mode)))
    exporter.baked[shader] = Link(shader.graph, mode, *result)
    exporter.rebake_shaders.add(shader)
    # A slot for the texture coordinates of baked images, after the attributes of the shader.
    # Without a free one vertex colors are used.
    exporter.slots.get(shader).slot_for(UV_ATTRIBUTE)


def shader_surface_samples(scene, shader):
    """Some points of a few meshes which have the shader: (mesh, triangles, u, v).

    Values are averaged there over its surface. Of meshes with few triangles more than the
    centers: a wall is two triangles.
    """
    max_triangles = 256
    max_meshes = 8
    coordinates = np.array([[1.0 / 3.0, 1.0 / 3.0], [0.6, 0.2], [0.2, 0.6], [0.2, 0.2]],
                           dtype=np.float32)
    result = []
    for mesh in scene.geometries.values():
        if mesh.kind != "mesh" or shader not in mesh.used_shaders:
            continue
        triangles = np.flatnonzero(mesh.triangle_shaders == mesh.used_shaders.index(shader))
        if len(triangles) == 0:
            continue
        step = max(len(triangles) // max_triangles, 1)
        num_points = 4 if len(triangles) * 4 <= max_triangles else 1
        triangles = np.repeat(triangles[::step], num_points)
        uv = np.tile(coordinates[:num_points], (len(triangles) // num_points, 1))
        result.append((mesh, triangles, uv[:, 0], uv[:, 1]))
        if len(result) >= max_meshes:
            break
    return result


def surface_attribute(exporter, scene, shader, attribute):
    """Values (n, 4) of an attribute at some points of the meshes which have the shader.

    The attribute of the mesh a sampler of the shader reads by this name, see `export_mesh`. None
    when there are none.
    """
    slot = -1
    if attribute.startswith("attribute") and attribute[9:].isdigit():
        slot = int(attribute[9:])
    elif attribute != "color":
        return None
    name = None
    if slot > 0:
        slots = exporter.slots.get(shader)
        if slot >= slots.num_used or slots.slots[slot] == UV_ATTRIBUTE:
            return None
        name = slots.slots[slot]

    result = []
    for mesh, triangles, u, v in shader_surface_samples(scene, shader):
        if name is None:
            key = mesh.default_color if attribute == "color" else mesh.default_uv
            attr = mesh.attribute(key) if key else None
        else:
            attr = mesh.attribute(name)
        if attr is None:
            continue
        values = mesh.values_at(attr, triangles, u, v)
        if values is not None:
            result.append(values)
    return np.concatenate(result) if result else None


def calibrate_base_color(exporter, scene, builder, shader, params):
    """Correct the average of a base color which is an image changed by nodes.

    A base color which is an image changed by nodes a sampler can't express keeps the image:
    baking would blur it. Its average is corrected instead, with the color the evaluator returns
    at some triangles of the meshes which have the shader.
    """
    if params.base_color.type != AnariValue.IMAGE:
        return
    fitted = builder.average_value(params.base_color, shader)
    if fitted is None:
        return
    link = exporter.calibrated[shader]

    # The color at the points the average of the sampler was taken at.
    values = []
    for mesh, triangles, u, v in shader_surface_samples(scene, shader):
        colors = evaluate(exporter, scene, link, mesh, triangles, u, v)
        if colors is not None:
            values.append(colors[np.isfinite(colors).all(axis=1)])
    if not values or sum(len(x) for x in values) == 0:
        return

    # Scale the colors of the sampler to the average, which keeps black as it is and takes
    # contrast away where the shader darkens a texture. Not up by several times, and not a fit
    # whose average is next to nothing or negative: a ratio of such numbers would blow the texture
    # up, its colors are moved to the average instead.
    exact = np.concatenate(values).mean(axis=0)
    scale = [1.0, 1.0, 1.0, 1.0]
    offset = [0.0, 0.0, 0.0, 0.0]
    for i in range(3):
        ratio = float(exact[i] / fitted[i]) if fitted[i] > 0.01 else -1.0
        if 0.0 <= ratio <= 4.0:
            scale[i] = max(ratio, 0.02)
        else:
            offset[i] = float(exact[i] - fitted[i])
    params.base_color.apply_linear(tuple(scale), tuple(offset))
    log.trace("bake {:s}: average {:s}, of the sampler {:s}".format(
        shader.name, str(exact), str(fitted)))


def _first_object(scene, mesh):
    for obj in scene.objects:
        if obj.geometry is mesh:
            return obj
    return None


def _cross(a, b):
    result = np.empty_like(a)
    result[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    result[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    result[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return result


def surface_points(scene, mesh, triangles, u, v, names, grid=False):
    """Shading points on the triangles of a mesh, as the kernel sets them up for displacement.

    A point per triangle with its coordinates u and v. With `grid` every triangle has points at
    all of the coordinates, one triangle after the other: the cells of a baked image, where the
    values of the corners are not looked up again for every texel.
    """
    obj = _first_object(scene, mesh)
    if obj is None:
        return None
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    weights = (1.0 - u - v, u, v)
    if grid:
        n = len(triangles) * len(u)

        def interpolate(corners):
            """Values at the points, from the ones at the corners (triangles, 3, components)."""
            result = corners[:, None, 0] * weights[0][None, :, None]
            result = result + corners[:, None, 1] * weights[1][None, :, None]
            result += corners[:, None, 2] * weights[2][None, :, None]
            return result.reshape(n, corners.shape[2])

        def per_triangle(values):
            return np.repeat(values, len(u), axis=0)
    else:
        n = len(triangles)

        def interpolate(corners):
            result = corners[:, 0] * weights[0][:, None]
            result = result + corners[:, 1] * weights[1][:, None]
            result += corners[:, 2] * weights[2][:, None]
            return result

        def per_triangle(values):
            return values

    corners = mesh.positions[mesh.triangles[triangles]].astype(np.float64)
    local = interpolate(corners)
    local_normal = _cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    linear = obj.tfm[:, :3]
    inverse = sd.transform_inverse(obj.tfm)
    # Normals transform with the inverse transposed; mirrored objects turn them around.
    normal_matrix = inverse[:, :3].T
    flip = -1.0 if np.linalg.det(linear) < 0.0 else 1.0
    geometric = per_triangle(sd.normalize(local_normal @ normal_matrix.T))

    normal = geometric
    if mesh.corner_normals is not None:
        normals = mesh.corner_normals.reshape(-1, 3, 3)[triangles]
        normal = sd.normalize(interpolate(normals) @ normal_matrix.T)
    else:
        normal = geometric * flip

    def values(name):
        attribute = mesh.attribute(name) if name else None
        corners = mesh.corner_values(attribute, triangles) if attribute is not None else None
        return None if corners is None else interpolate(corners.reshape(-1, 3, 4))

    data = {
        "P": sd.transform_points(obj.tfm, local),
        "N": normal,
        "Ng": geometric,
        # Displacement has no direction of view: it looks along the normal.
        "I": normal,
        "object_to_world": obj.tfm,
        "world_to_object": inverse,
        "object_location": obj.tfm[:, 3],
        "object_color": obj.color,
        "object_alpha": obj.alpha,
        "object_random": (obj.random_id & 0xffffffff) / 0xffffffff,
        "object_index": float(obj.pass_id),
        "world_to_camera": sd.transform_inverse(scene.camera.matrix),
    }
    # What follows is made when a node reads it, see `svm.Points`: few graphs read all of it.

    def generated():
        value = values("generated")
        return value[:, :3] if value is not None else local

    def component(name, components):
        def make():
            value = values(name)
            return None if value is None else value[:, components]
        return make

    data["generated"] = generated
    if mesh.default_uv:
        data["uv"] = component(mesh.default_uv, slice(0, 3))
    for name in ("pointiness", "random_per_island"):
        if name in names:
            data[name] = component(name, 0)
    attributes = {name: component(name, slice(None)) for name in names}
    # The default color attribute is read without a name.
    if mesh.default_color:
        attributes[""] = component(mesh.default_color, slice(None))
    return svm.Points(n, attributes=attributes, **data)


def _needed_attributes(link):
    """Names of the attributes the graph of a link reads."""
    names = set()
    for node in link.graph.reachable(link.input):
        for key in ("attribute", "layer_name"):
            if node.values.get(key):
                names.add(node.values[key])
        if node.type.name == "geometry":
            names.update(("pointiness", "random_per_island"))
    return names


def evaluate(exporter, scene, link, mesh, triangles, u, v, grid=False):
    """Colors (n, 3) of a link at points of a mesh, None if they can't be evaluated.

    The points are the ones of `surface_points`.
    """
    names = _needed_attributes(link)
    chunk = svm.evaluator.BATCH
    if grid:
        # Whole triangles.
        chunk = max(chunk // max(len(u), 1), 1)
    result = []
    for first in range(0, len(triangles), chunk):
        part = slice(first, first + chunk)
        if grid:
            points = surface_points(scene, mesh, triangles[part], u, v, names, True)
        else:
            points = surface_points(scene, mesh, triangles[part], u[part], v[part], names)
        if points is None:
            return None
        values = svm.evaluate(link.graph, [link.input], points, exporter.image_manager)[0]
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = np.repeat(values[:, None], 3, axis=1)
        values = np.broadcast_to(values.reshape(-1, values.shape[-1])[:, :3],
                                 (points.n, 3))
        result.append(np.maximum(values, 0.0))
    return np.concatenate(result) if result else None


def _cache_entry(scene, link, mesh, triangles, what):
    """Key and owners of a baked result in the cache of the scene, see `sd.ExportCache`.

    The value is the one of the graph at these triangles of the mesh, on the first object which
    has it: nothing of the device is in it.
    """
    obj = _first_object(scene, mesh)
    state = None
    if obj is not None:
        state = (obj.tfm.tobytes(), tuple(obj.color), obj.alpha, obj.random_id, obj.pass_id)
    digest = hashlib.blake2b(np.ascontiguousarray(triangles).data, digest_size=8).digest()
    key = ("bake", what, id(link.source_graph), str(link.mode), id(mesh), digest, state)
    return key, (link.source_graph, mesh, mesh.positions)


def vertex_colors(exporter, scene, mesh, triangles, shader):
    """The baked value at the corners of the triangles (n * 3, 3), None if it failed."""
    start_time = time.perf_counter()
    n = len(triangles)
    link = exporter.baked[shader]
    key, owners = _cache_entry(scene, link, mesh, triangles, "corners")
    colors = scene.cache.get(key, owners)
    if colors is not None:
        return colors
    u = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    try:
        colors = evaluate(exporter, scene, link, mesh, triangles, u, v, True)
    except Exception:
        log.exception("bake of material {:s} failed".format(shader.name))
        return None
    if colors is not None:
        scene.cache.set(key, owners, colors)
    log.trace("bake {:s}: {:d} corners in {:.1f} ms".format(
        mesh.name, n * 3, (time.perf_counter() - start_time) * 1000.0))
    return colors


class Atlas:
    """Image with one square cell of texels per triangle.

    For meshes of few triangles where vertex colors have no resolution.
    """

    def __init__(self, cell, columns, rows, mode, uv_slot):
        self.cell = cell
        self.columns = columns
        self.width = columns * cell
        self.height = rows * cell
        # What was baked: 8-bit sRGB pixels for a base color, float pixels for an emission and
        # 8-bit linear pixels for a mask.
        self.mode = mode
        # Attribute slot of the texture coordinates.
        self.uv_slot = uv_slot
        self.pixels = None

    def corner_coordinates(self, num_triangles):
        """Texture coordinates of the corners: one texel inside of the cell of the triangle."""
        index = np.repeat(np.arange(num_triangles), 3)
        corner = np.tile(np.arange(3), num_triangles)
        x = (index % self.columns) * self.cell + np.where(corner == 1, self.cell - 1, 1)
        y = (index // self.columns) * self.cell + np.where(corner == 2, self.cell - 1, 1)
        result = np.zeros((num_triangles * 3, 4), dtype=np.float32)
        result[:, 0] = x / self.width
        result[:, 1] = y / self.height
        result[:, 3] = 1.0
        return result


def linear_to_srgb(values):
    values = np.maximum(values, 0.0)
    return np.where(values < 0.0031308, values * 12.92,
                    1.055 * np.power(values, 1.0 / 2.4) - 0.055)


def make_atlas(exporter, scene, mesh, triangles, shader, uv_slot):
    num_triangles = len(triangles)
    if num_triangles == 0:
        return None
    # The cell size from the longest edge of the triangles in the scene, so that small objects get
    # small images. All cells have the same size.
    cell = min(int(math.sqrt(ATLAS_TEXELS / num_triangles)), ATLAS_MAX_CELL)
    if cell < ATLAS_MIN_CELL:
        return None
    obj = _first_object(scene, mesh)
    linear = obj.tfm[:, :3] if obj is not None else np.eye(3)
    p = mesh.positions[mesh.triangles[triangles]].astype(np.float64) @ linear.T
    longest_edge = max(float(np.linalg.norm(p[:, a] - p[:, b], axis=1).max())
                       for a, b in ((1, 0), (2, 0), (2, 1)))
    if exporter.bake_texel_size > 0.0:
        cell = min(cell, int(math.ceil(longest_edge / exporter.bake_texel_size)) + 2)
    if cell < ATLAS_MIN_CELL:
        return None

    start_time = time.perf_counter()
    columns = int(math.ceil(math.sqrt(num_triangles)))
    rows = (num_triangles + columns - 1) // columns
    link = exporter.baked[shader]
    atlas = Atlas(cell, columns, rows, link.mode, uv_slot)
    key, owners = _cache_entry(scene, link, mesh, triangles, ("atlas", cell))
    atlas.pixels = scene.cache.get(key, owners)
    if atlas.pixels is not None:
        return atlas

    # The corners of a triangle are one texel inside of its cell. Texels beyond the edges of the
    # triangle get the color of the nearest point of it, so that filtered lookups along the edges
    # don't read anything else.
    axis = np.maximum((np.arange(cell, dtype=np.float32) - 0.5) / (cell - 2), 0.0)
    v, u = np.meshgrid(axis, axis, indexing="ij")
    total = np.maximum(u + v, 1.0)
    u = (u / total).reshape(-1)
    v = (v / total).reshape(-1)
    try:
        colors = evaluate(exporter, scene, link, mesh, triangles, u, v, True)
    except Exception:
        log.exception("bake of material {:s} failed".format(shader.name))
        return None
    if colors is None:
        return None

    # 8-bit sRGB for base colors, which are in [0, 1], float for emission, and 8-bit linear for
    # masks, which are numbers.
    hdr = link.mode == BAKE_EMISSION
    if not hdr:
        colors = np.clip(np.nan_to_num(colors), 0.0, 1.0)
        if link.mode == BAKE_BASE_COLOR:
            colors = np.clip(linear_to_srgb(colors), 0.0, 1.0)
        colors = (colors * 255.0 + 0.5).astype(np.uint8)
    image = np.zeros((rows * columns, cell, cell, 4), dtype=np.float32 if hdr else np.uint8)
    if hdr:
        image[..., 3] = 1.0
    else:
        image[...] = 255
    image[:num_triangles, :, :, :3] = colors.reshape(num_triangles, cell, cell, 3)
    image = image.reshape(rows, columns, cell, cell, 4).swapaxes(1, 2)
    atlas.pixels = np.ascontiguousarray(image.reshape(atlas.height, atlas.width, 4))
    scene.cache.set(key, owners, atlas.pixels)
    log.trace("bake {:s}: atlas {:d}x{:d}, {:d} triangles with cells of {:d} texels, in {:.1f} ms"
              .format(mesh.name, atlas.width, atlas.height, num_triangles, cell,
                      (time.perf_counter() - start_time) * 1000.0))
    return atlas


def baked_material(exporter, builder, shader, baked):
    """The flattened material of a baked shader, with the baked value from `baked`."""
    mode = exporter.baked[shader].mode
    if mode == BAKE_MASK:
        result = builder.evaluate_mask_mix(shader)
        if result is not None:
            return AnariPrincipled.mix_masked(result[0], result[1], baked)
        return builder.evaluate_surface(shader)
    params = builder.evaluate_surface(shader)
    if mode == BAKE_EMISSION:
        params.emissive = baked
    else:
        params.base_color = baked
    return params


def new_atlas_material(exporter, scene, shader, atlas):
    """The material of the shader, with samplers of the baked image."""
    device = exporter.device
    data_type = {BAKE_EMISSION: "FLOAT32_VEC4", BAKE_MASK: "UFIXED8_VEC4"}.get(
        atlas.mode, "UFIXED8_RGBA_SRGB")
    array = device.new_array2d(data_type, atlas.pixels)
    baked = AnariValue()
    baked.type = AnariValue.ARRAY
    baked.array = array
    baked.attribute = "attribute{:d}".format(atlas.uv_slot)
    builder = exporter.new_builder(scene)
    params = baked_material(exporter, builder, shader, baked)
    subtype = exporter.material_subtype_for(params)
    material = device.new("material", subtype)
    builder.set_material(material, subtype, params)
    array.release()
    return material
