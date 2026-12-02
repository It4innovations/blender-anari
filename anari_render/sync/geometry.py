# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Geometry of Blender objects as numpy arrays.

Port of blender/mesh.cpp, curves.cpp, pointcloud.cpp and volume.cpp of Cycles. Attributes which
are expensive are computed when a material asks for them; their functions hold numpy arrays only,
never Blender data, which is gone after the synchronization.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from .. import log
from ..svm.hashing import hash_uint, hash_uint2
from . import data as sd

# Attributes of Blender which are not data for shaders.
_INTERNAL_PREFIXES = (".",)
_MAX_VOLUME_RESOLUTION = 256

# The types of the arrays integers are read into. `foreach_get` copies the memory of Blender when
# the array has the type of C the property has, and converts value by value otherwise, which is a
# hundred times slower. For an `int` that is `numpy.intc`: `numpy.int32` is a `long` on Windows.
INT = np.intc
UINT = np.uintc

# Type of the attribute: property which is read, components and numpy type.
_ATTRIBUTE_TYPES = {
    'FLOAT': ("value", 1, np.float32),
    'INT': ("value", 1, INT),
    'INT8': ("value", 1, INT),
    'BOOLEAN': ("value", 1, np.bool_),
    'FLOAT2': ("vector", 2, np.float32),
    'FLOAT_VECTOR': ("vector", 3, np.float32),
    'FLOAT_COLOR': ("color", 4, np.float32),
    # `color` is the linear value of byte colors.
    'BYTE_COLOR': ("color", 4, np.float32),
    'INT32_2D': ("value", 2, INT),
    'INT16_2D': ("value", 2, INT),
    'QUATERNION': ("value", 4, np.float32),
    'FLOAT4': ("value", 4, np.float32),
}


def _uint_to_float(values):
    """Random number in [0, 1] from a hash, as uint_to_float_incl of Cycles."""
    return (np.asarray(values, dtype=np.float64) * (1.0 / 0xffffffff)).astype(np.float32)


def foreach(collection, name, components, dtype):
    """The property of all items of a collection. Integers are returned as int32."""
    values = np.empty(len(collection) * components, dtype=dtype)
    if len(values):
        collection.foreach_get(name, values)
    if values.dtype.kind in "iu" and values.dtype.itemsize == 4:
        values = values.view(np.int32)
    return values.reshape(-1, components) if components > 1 else values


def _builtin_attribute(blender_mesh, name, data_type, domain, count):
    """The data of an attribute Blender keeps the topology in, None if it is not there.

    Read as an attribute the memory is copied; through the vertices, edges and corners every
    value is computed.
    """
    attribute = blender_mesh.attributes.get(name)
    if attribute is None or attribute.data_type != data_type or attribute.domain != domain or \
            len(attribute.data) != count:
        return None
    return attribute.data


def _mesh_positions(blender_mesh):
    vertices = blender_mesh.vertices
    data = _builtin_attribute(blender_mesh, "position", 'FLOAT_VECTOR', 'POINT', len(vertices))
    if data is not None:
        return foreach(data, "vector", 3, np.float32)
    return foreach(vertices, "co", 3, np.float32)


def _mesh_corner_vertices(blender_mesh):
    loops = blender_mesh.loops
    data = _builtin_attribute(blender_mesh, ".corner_vert", 'INT', 'CORNER', len(loops))
    if data is not None:
        return foreach(data, "value", 1, INT)
    return foreach(loops, "vertex_index", 1, INT)


def _mesh_edges(blender_mesh):
    edges = blender_mesh.edges
    data = _builtin_attribute(blender_mesh, ".edge_verts", 'INT32_2D', 'EDGE', len(edges))
    if data is not None:
        return foreach(data, "value", 2, INT)
    return foreach(edges, "vertices", 2, UINT)


def _mesh_triangle_polygons(blender_mesh, loop_triangles):
    polygons = getattr(blender_mesh, "loop_triangle_polygons", None)
    if polygons is not None and len(polygons) == len(loop_triangles):
        return foreach(polygons, "value", 1, INT)
    return foreach(loop_triangles, "polygon_index", 1, INT)


def read_attribute(attribute):
    """Values of a generic attribute as float32 (n, components), None for types without them."""
    info = _ATTRIBUTE_TYPES.get(attribute.data_type)
    if info is None:
        return None
    name, components, dtype = info
    try:
        values = foreach(attribute.data, name, components, dtype)
    except (AttributeError, TypeError, RuntimeError) as ex:
        log.trace("attribute {:s}: {:s}".format(attribute.name, str(ex)))
        return None
    return values.astype(np.float32, copy=False).reshape(-1, components)


def _safe_attributes(attributes):
    for attribute in attributes:
        if attribute.name and not attribute.name.startswith(_INTERNAL_PREFIXES):
            yield attribute


def texture_space(blender_mesh):
    """Offset and scale of the generated coordinates, as mesh_texture_space of Cycles."""
    size = np.array(blender_mesh.texspace_size, dtype=np.float32)
    size = np.where(size != 0.0, 0.5 / np.where(size != 0.0, size, 1.0), 0.0)
    location = np.array(blender_mesh.texspace_location, dtype=np.float32) * size - 0.5
    return location, size


# ---------------------------------------------------------------------------------------------
# Meshes.

class _UnionFind:
    """Connected components of vertices, with the roots Cycles' DisjointSet returns."""

    @staticmethod
    def roots(num_vertices, edges):
        # The root decides the random number of an island. Union by rank in the order of the
        # edges can't be vectorized: run it on plain lists.
        parent = list(range(num_vertices))
        rank = [0] * num_vertices

        def find(x):
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:
                parent[x], x = root, parent[x]
            return root

        for a, b in edges.tolist():
            a = find(a)
            b = find(b)
            if a == b:
                continue
            if rank[a] < rank[b]:
                a, b = b, a
            parent[b] = a
            if rank[a] == rank[b]:
                rank[a] += 1
        return np.array([find(i) for i in range(num_vertices)], dtype=np.uint32)


def _weld(positions):
    """Index of the first vertex at the same position, for every vertex."""
    # Cycles compares sorted positions with a tolerance of FLT_EPSILON; exact matches after
    # rounding to that order are the same for the duplicates meshes have.
    scale = 1.0 / 3e-4
    keys = np.round(positions.astype(np.float64) * scale).astype(np.int64)
    _unique, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return first[inverse.reshape(-1)]


def pointiness(positions, vertex_normals, edges):
    """Port of attr_create_pointiness."""
    n = len(positions)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    origin = _weld(positions)
    normals = np.zeros((n, 3))
    np.add.at(normals, origin, vertex_normals)
    normals = sd.normalize(normals)[origin]

    welded = np.sort(origin[edges], axis=1)
    # Every edge counts once, also when both of its ends are duplicates of another one.
    welded = np.unique(welded, axis=0) if len(welded) else welded.reshape(0, 2)
    v0, v1 = welded[:, 0], welded[:, 1]
    directions = sd.normalize(positions[v1].astype(np.float64) - positions[v0])
    accumulated = np.zeros((n, 3))
    np.add.at(accumulated, v0, directions)
    np.add.at(accumulated, v1, -directions)
    counter = np.bincount(welded.reshape(-1), minlength=n)
    mean = accumulated / np.maximum(counter, 1)[:, None]
    angle = np.arccos(np.clip((normals * mean).sum(axis=1), -1.0, 1.0)) / np.pi
    raw = np.where(counter > 0, angle, 0.0)
    # Blur vertices to approximate the two ring neighborhood.
    blurred = raw.copy()
    np.add.at(blurred, v0, raw[v1])
    np.add.at(blurred, v1, raw[v0])
    blurred /= counter + 1
    return blurred[origin].astype(np.float32)


def triangle_tangents(positions, triangles, normals, uv):
    """Tangents (n * 3, 4) at the corners from the texture coordinates of the triangles.

    For meshes whose tangents Blender can't compute: the tangents of the triangles which share a
    vertex with the same normal and coordinate are averaged, like MikkTSpace does.
    """
    p = positions[triangles].astype(np.float64)
    t = uv.reshape(-1, 3, uv.shape[-1])[:, :, :2].astype(np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    sign = np.where(det < 0.0, -1.0, 1.0)
    tangent = sd.normalize((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * sign[:, None])
    corner_tangent = np.repeat(tangent, 3, axis=0)
    corner_sign = np.repeat(sign, 3)
    n = normals.reshape(-1, 3).astype(np.float64)
    corner_tangent = sd.normalize(
        corner_tangent - n * (corner_tangent * n).sum(axis=1, keepdims=True))
    # Average the corners which are one point of the surface.
    key = np.concatenate([triangles.reshape(-1, 1).astype(np.float64), np.round(n * 1024.0),
                          np.round(t.reshape(-1, 2) * 65536.0), corner_sign[:, None]], axis=1)
    _unique, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    total = np.zeros((inverse.max() + 1 if len(inverse) else 0, 3))
    np.add.at(total, inverse, corner_tangent)
    average = sd.normalize(total[inverse])
    average = np.where(np.any(average, axis=1, keepdims=True), average, corner_tangent)
    result = np.empty((len(n), 4), dtype=np.float32)
    result[:, :3] = average
    result[:, 3] = corner_sign
    return result


def read_mesh(key, name, blender_mesh, used_shaders):
    """`sd.Mesh` from an evaluated Blender mesh."""
    mesh = sd.Mesh(key, name)
    mesh.used_shaders = used_shaders
    num_polygons = len(blender_mesh.polygons)
    if num_polygons == 0:
        return mesh

    vertices = blender_mesh.vertices
    positions = _mesh_positions(blender_mesh)
    mesh.positions = positions
    loop_triangles = blender_mesh.loop_triangles
    # The corners of the triangles, and the vertices of the corners.
    loops = foreach(loop_triangles, "loops", 3, UINT)
    mesh.triangles = _mesh_corner_vertices(blender_mesh)[loops]
    polygons = _mesh_triangle_polygons(blender_mesh, loop_triangles)
    num_triangles = len(mesh.triangles)

    material_index = blender_mesh.attributes.get("material_index")
    if material_index is not None and material_index.domain == 'FACE':
        indices = foreach(material_index.data, "value", 1, INT)
        mesh.triangle_shaders = np.clip(indices, 0, max(len(used_shaders) - 1, 0))[polygons]
    else:
        mesh.triangle_shaders = np.zeros(num_triangles, dtype=np.int32)

    vertex_normals = foreach(blender_mesh.vertex_normals, "vector", 3, np.float32)
    domain = blender_mesh.normals_domain
    if domain == 'CORNER':
        normals = foreach(blender_mesh.corner_normals, "vector", 3, np.float32)
        mesh.corner_normals = normals[loops.reshape(-1)]
        mesh.has_split_normals = True
        sharp = blender_mesh.attributes.get("sharp_face")
        if sharp is not None and sharp.domain == 'FACE':
            mesh.triangle_smooth = ~foreach(sharp.data, "value", 1, np.bool_)[polygons]
        else:
            mesh.triangle_smooth = np.ones(num_triangles, dtype=bool)
    elif domain == 'POINT':
        mesh.corner_normals = vertex_normals[mesh.triangles.reshape(-1)]
        mesh.triangle_smooth = np.ones(num_triangles, dtype=bool)
    else:
        mesh.triangle_smooth = np.zeros(num_triangles, dtype=bool)

    # Standard attributes.
    location, size = texture_space(blender_mesh)
    undeformed = foreach(vertices, "undeformed_co", 3, np.float32)
    mesh.set_attribute("generated", lambda: sd.Attribute(
        "vertex", sd.as_float4(undeformed * size - location)))
    edges = _mesh_edges(blender_mesh)
    mesh.set_attribute("pointiness", lambda: sd.Attribute(
        "vertex", sd.as_float4(pointiness(positions, vertex_normals, edges))))

    first_vertices = mesh.triangles[:, 0]

    def random_per_island():
        roots = _UnionFind.roots(len(positions), edges)
        values = _uint_to_float(hash_uint(roots[first_vertices]))
        return sd.Attribute("face", sd.as_float4(values))

    mesh.set_attribute("random_per_island", random_per_island)

    # Generic attributes, among them UV maps and color attributes.
    corner_loops = loops.reshape(-1)
    for attribute in _safe_attributes(blender_mesh.attributes):
        if attribute.name in {"position", "material_index", "sharp_face", "sharp_edge"}:
            continue
        # Attributes of edges are not data for shaders.
        domain = attribute.domain
        if domain not in {'POINT', 'CORNER', 'FACE'}:
            continue
        values = read_attribute(attribute)
        if values is None or len(values) == 0:
            continue
        if domain == 'POINT' and len(values) == len(positions):
            mesh.set_attribute(attribute.name, sd.Attribute("vertex", sd.as_float4(values)))
        elif domain == 'CORNER':
            mesh.set_attribute(attribute.name,
                               sd.Attribute("corner", sd.as_float4(values[corner_loops])))
        elif domain == 'FACE':
            mesh.set_attribute(attribute.name,
                               sd.Attribute("face", sd.as_float4(values[polygons])))

    uv_layer = next((layer for layer in blender_mesh.uv_layers if layer.active_render), None)
    if uv_layer is None and blender_mesh.uv_layers:
        uv_layer = blender_mesh.uv_layers[0]
    if uv_layer is not None and mesh.has_attribute(uv_layer.name):
        mesh.default_uv = uv_layer.name
    colors = blender_mesh.color_attributes
    index = colors.render_color_index
    if 0 <= index < len(colors) and mesh.has_attribute(colors[index].name):
        mesh.default_color = colors[index].name

    # Tangents of the default UV map, where a normal map needs them.
    if mesh.corner_normals is not None and mesh.default_uv:
        needs = any(shader is not None and shader.needs_tangent for shader in used_shaders)
        tangents = None
        if needs:
            tangents = _read_tangents(blender_mesh, mesh.default_uv, corner_loops)

        corner_normals = mesh.corner_normals
        triangles = mesh.triangles
        uv = mesh.attribute(mesh.default_uv)
        uv_corners = mesh.corner_values(uv) if needs and tangents is None else None

        # The arrays of now: displacement and adaptive subdivision change the ones of the mesh.
        def make_tangents():
            if tangents is not None:
                return tangents
            if uv_corners is None:
                return None
            return triangle_tangents(positions, triangles, corner_normals, uv_corners)

        mesh.tangents = make_tangents
    return mesh


def _read_tangents(blender_mesh, uv_name, corner_loops):
    """Tangents of Blender (MikkTSpace), None where it can't compute them (n-gons)."""
    try:
        blender_mesh.calc_tangents(uvmap=uv_name)
    except RuntimeError:
        return None
    try:
        loops = blender_mesh.loops
        result = np.empty((len(loops), 4), dtype=np.float32)
        result[:, :3] = foreach(loops, "tangent", 3, np.float32)
        result[:, 3] = foreach(loops, "bitangent_sign", 1, np.float32)
    finally:
        blender_mesh.free_tangents()
    return result[corner_loops]


# ---------------------------------------------------------------------------------------------
# Curves.

def _add_curve_attributes(hair):
    """The outputs of the Hair Info node: intercept, length and random number."""
    keys = hair.keys
    first = hair.first_key
    counts = hair.num_keys

    def lengths():
        step = np.zeros(len(keys))
        step[1:] = np.linalg.norm(np.diff(keys.astype(np.float64), axis=0), axis=1)
        step[first[counts > 0]] = 0.0
        total = np.cumsum(step)
        curve = np.repeat(np.arange(len(first)), counts)
        along = total - total[first[curve]]
        length = np.zeros(len(first))
        used = counts > 0
        length[used] = along[first[used] + counts[used] - 1]
        return along, length, curve

    def intercept():
        along, length, curve = lengths()
        values = np.divide(along, length[curve], out=np.zeros_like(along),
                           where=length[curve] > 0.0)
        return sd.Attribute("key", sd.as_float4(values))

    hair.set_attribute("curve_intercept", intercept)
    hair.set_attribute("curve_length",
                       lambda: sd.Attribute("curve", sd.as_float4(lengths()[1])))
    hair.set_attribute("curve_random", lambda: sd.Attribute("curve", sd.as_float4(_uint_to_float(
        hash_uint2(np.arange(len(first), dtype=np.uint32),
                   np.zeros(len(first), dtype=np.uint32))))))


def read_curves(key, name, curves, used_shaders):
    """`sd.Hair` from a Curves data-block."""
    hair = sd.Hair(key, name)
    hair.used_shaders = used_shaders
    num_curves = len(curves.curves)
    if num_curves == 0:
        return hair
    hair.keys = foreach(curves.position_data, "vector", 3, np.float32)
    offsets = foreach(curves.curve_offset_data, "value", 1, INT)
    hair.first_key = offsets[:num_curves]
    hair.num_keys = np.diff(offsets[:num_curves + 1]).astype(np.int32)
    hair.curve_shaders = np.zeros(num_curves, dtype=np.int32)
    radius = curves.attributes.get("radius")
    if radius is not None and radius.domain == 'POINT' and len(radius.data) == len(hair.keys):
        hair.radii = foreach(radius.data, "value", 1, np.float32)
    else:
        hair.radii = np.full(len(hair.keys), 0.005, dtype=np.float32)

    _add_curve_attributes(hair)
    have_uv = False
    for attribute in _safe_attributes(curves.attributes):
        if attribute.name in {"position", "radius"}:
            continue
        values = read_attribute(attribute)
        if values is None:
            continue
        item = None
        if attribute.domain == 'POINT' and len(values) == len(hair.keys):
            item = sd.Attribute("key", sd.as_float4(values))
        elif attribute.domain == 'CURVE' and len(values) == num_curves:
            item = sd.Attribute("curve", sd.as_float4(values))
        if item is None:
            continue
        hair.set_attribute(attribute.name, item)
        # Weak, use the first float2 attribute as standard UV.
        if not have_uv and attribute.data_type == 'FLOAT2' and item.domain == "curve":
            hair.set_attribute("uv", item)
            have_uv = True
    # Generated coordinates of curves are their root in the bounds, as for particle hair.
    roots = hair.keys[np.minimum(hair.first_key, len(hair.keys) - 1)]
    lo, hi = hair.keys.min(axis=0), hair.keys.max(axis=0)
    extent = np.where(hi > lo, hi - lo, 1.0)
    if not hair.has_attribute("generated"):
        hair.set_attribute("generated", sd.Attribute("curve", sd.as_float4((roots - lo) / extent)))
    return hair


def shape_radius(shape, root, tip, t):
    radius = 1.0 - t
    if shape != 0.0:
        power = 1.0 + shape if shape < 0.0 else 1.0 / max(1.0 - shape, 1e-6)
        radius = np.power(radius, power)
    return radius * (root - tip) + tip


def hair_modifiers(blender_object, is_final):
    """The particle system modifiers of an object which are rendered as paths."""
    for modifier in blender_object.modifiers:
        if modifier.type != 'PARTICLE_SYSTEM':
            continue
        if not (modifier.show_render if is_final else modifier.show_viewport):
            continue
        system = modifier.particle_system
        if system is not None and system.settings.render_type == 'PATH' and \
                system.settings.type == 'HAIR':
            yield modifier, system


def has_particle_hair(blender_object, is_final):
    return any(True for _ in hair_modifiers(blender_object, is_final))


def read_particle_hair(key, name, blender_object, blender_mesh, used_shaders, is_final):
    """`sd.Hair` from the particle systems of an object, in object space."""
    hair = sd.Hair(key, name)
    hair.used_shaders = used_shaders
    world_to_object = sd.transform_inverse(np.array(blender_object.matrix_world)[:3])

    uv_names = [layer.name for layer in blender_mesh.uv_layers]
    default_uv = next((layer.name for layer in blender_mesh.uv_layers if layer.active_render), "")
    color_names = [attribute.name for attribute in blender_mesh.attributes
                   if attribute.data_type == 'BYTE_COLOR' and attribute.domain == 'CORNER']
    needed = set()
    for shader in used_shaders:
        if shader is not None:
            needed.update(shader.attribute_names())

    all_keys, all_radii, all_counts, all_shaders, all_times = [], [], [], [], []
    all_uvs = {name: [] for name in uv_names if name in needed or name == default_uv}
    all_colors = {name: [] for name in color_names if name in needed}

    for modifier, system in hair_modifiers(blender_object, is_final):
        settings = system.settings
        num_parents = len(system.particles)
        num_children = len(system.child_particles)
        if not is_final:
            num_children = int(num_children * settings.display_percentage / 100.0)
        first = 0
        if settings.child_type != 'NONE' and num_children != 0:
            first = num_parents
        total = num_parents + num_children
        if total <= first:
            continue
        steps = (1 << (settings.render_step if is_final else settings.display_step)) + 1
        if settings.kink == 'SPIRAL':
            steps += settings.kink_extra_steps

        # One call per key: there is no faster access to the particle cache.
        co_hair = system.co_hair
        flat = [component
                for particle in range(first, total)
                for step in range(steps)
                for component in co_hair(object=blender_object, particle_no=particle, step=step)]
        keys = np.array(flat, dtype=np.float64).reshape(-1, 3)
        keys = sd.transform_points(world_to_object, keys)
        # Cycles repeats the previous key where the cache has none (it returns the origin).
        num_curves = total - first
        curves = keys.reshape(num_curves, steps, 3)

        along = np.zeros((num_curves, steps))
        along[:, 1:] = np.cumsum(np.linalg.norm(np.diff(curves, axis=1), axis=2), axis=1)
        length = along[:, -1:]
        time = np.divide(along, length, out=np.zeros_like(along), where=length > 0.0)
        radius = settings.radius_scale * 0.5
        radii = shape_radius(settings.shape, radius * settings.root_radius,
                             radius * settings.tip_radius, time)
        if settings.use_close_tip:
            radii[:, -1] = 0.0

        all_keys.append(curves.reshape(-1, 3))
        all_radii.append(radii.reshape(-1))
        all_times.append(time.reshape(-1))
        all_counts.append(np.full(num_curves, steps, dtype=np.int32))
        shader = min(max(settings.material - 1, 0), max(len(used_shaders) - 1, 0))
        all_shaders.append(np.full(num_curves, shader, dtype=np.int32))

        particles = system.particles
        for uv_name, result in all_uvs.items():
            index = uv_names.index(uv_name)
            values = []
            for number in range(first, total):
                particle = particles[min(number, num_parents - 1) if number < num_parents else 0]
                try:
                    values.append(tuple(system.uv_on_emitter(
                        modifier, particle=particle, particle_no=number, uv_no=index)))
                except (RuntimeError, TypeError):
                    values.append((0.0, 0.0))
            result.append(np.array(values, dtype=np.float32).reshape(-1, 2))
        for color_name, result in all_colors.items():
            index = color_names.index(color_name)
            values = []
            for number in range(first, total):
                particle = particles[min(number, num_parents - 1) if number < num_parents else 0]
                try:
                    values.append(tuple(system.mcol_on_emitter(
                        modifier, particle, particle_no=number, vcol_no=index)))
                except (RuntimeError, TypeError):
                    values.append((0.0, 0.0, 0.0))
            colors = np.array(values, dtype=np.float32).reshape(-1, 3)
            result.append(np.where(colors <= 0.04045, colors / 12.92,
                                   np.power((colors + 0.055) / 1.055, 2.4)))

    if not all_keys:
        return hair
    hair.keys = np.concatenate(all_keys).astype(np.float32)
    hair.radii = np.concatenate(all_radii).astype(np.float32)
    hair.num_keys = np.concatenate(all_counts)
    hair.first_key = (np.cumsum(hair.num_keys) - hair.num_keys).astype(np.int32)
    hair.curve_shaders = np.concatenate(all_shaders)
    _add_curve_attributes(hair)
    times = np.concatenate(all_times)
    hair.set_attribute("curve_intercept", sd.Attribute("key", sd.as_float4(times)))
    # Generated coordinates from the first key.
    location, size = texture_space(blender_mesh)
    roots = hair.keys[hair.first_key]
    hair.set_attribute("generated", sd.Attribute("curve", sd.as_float4(roots * size - location)))
    for uv_name, result in all_uvs.items():
        item = sd.Attribute("curve", sd.as_float4(np.concatenate(result)))
        hair.set_attribute(uv_name, item)
        if uv_name == default_uv:
            hair.set_attribute("uv", item)
    for color_name, result in all_colors.items():
        hair.set_attribute(color_name,
                           sd.Attribute("curve", sd.as_float4(np.concatenate(result))))
    return hair


# ---------------------------------------------------------------------------------------------
# Point clouds.

def read_pointcloud(key, name, pointcloud, used_shaders):
    points = sd.PointCloud(key, name)
    points.used_shaders = used_shaders
    position = pointcloud.attributes.get("position")
    if position is None or len(position.data) == 0:
        return points
    points.points = foreach(position.data, "vector", 3, np.float32)
    n = len(points.points)
    radius = pointcloud.attributes.get("radius")
    if radius is not None and len(radius.data) == n:
        points.radii = foreach(radius.data, "value", 1, np.float32)
    else:
        points.radii = np.full(n, 0.01, dtype=np.float32)
    points.point_shaders = np.zeros(n, dtype=np.int32)
    for attribute in _safe_attributes(pointcloud.attributes):
        values = read_attribute(attribute)
        if values is not None and len(values) == n:
            points.set_attribute(attribute.name, sd.Attribute("point", sd.as_float4(values)))
    return points


# ---------------------------------------------------------------------------------------------
# Volumes.

def dense_grid(grid, index_to_object):
    """Resample a float grid of openvdb to a dense array in voxel index space."""
    if grid.activeVoxelCount() == 0:
        return None
    # The nodes of the tree which have active voxels, as the internal renderer finds the box from
    # the leaf nodes of the NanoVDB grid: multiples of 8.
    lo, hi = grid.evalActiveVoxelBoundingBox()
    lo = np.array([x & ~7 for x in lo], dtype=np.int64)
    hi = np.array([x | 7 for x in hi], dtype=np.int64)
    dim = hi - lo + 1
    stride = max(1, int(-(-dim.max() // _MAX_VOLUME_RESOLUTION)))
    size = -(-dim // stride)
    if stride == 1:
        values = np.zeros(tuple(int(x) for x in size), dtype=np.float32)
        grid.copyToArray(values, ijk=tuple(int(x) for x in lo))
    else:
        # In slices, to bound the memory.
        values = np.zeros(tuple(int(x) for x in size), dtype=np.float32)
        plane = np.zeros((1, int(dim[1]), int(dim[2])), dtype=np.float32)
        for x in range(int(size[0])):
            grid.copyToArray(plane, ijk=(int(lo[0]) + x * stride, int(lo[1]), int(lo[2])))
            values[x] = plane[0, ::stride, ::stride]
    values = np.ascontiguousarray(values.transpose(2, 1, 0))
    maximum = float(values.max()) if values.size else 0.0
    return sd.VolumeGrid(values, maximum, stride, tuple(float(x) for x in lo), index_to_object)


def _read_vdb(path, name):
    import openvdb
    grid = openvdb.read(path, name)
    if isinstance(grid, openvdb.FloatGrid):
        return grid
    if type(grid).__name__ in {"DoubleGrid", "Int32Grid", "Int64Grid", "BoolGrid"}:
        result = openvdb.FloatGrid()
        result.transform = grid.transform
        lo, hi = grid.evalActiveVoxelBoundingBox()
        size = tuple(b - a + 1 for a, b in zip(lo, hi))
        dtype = {"DoubleGrid": np.float64, "BoolGrid": np.bool_}.get(type(grid).__name__, np.int64)
        values = np.zeros(size, dtype=dtype)
        grid.copyToArray(values, ijk=lo)
        result.copyFromArray(values.astype(np.float32), ijk=lo)
        return result
    return None


def read_volume(key, name, volume, used_shaders, temporary_directory):
    """`sd.Volume` from an evaluated Volume data-block."""
    result = sd.Volume(key, name)
    result.used_shaders = used_shaders
    grids = volume.grids
    if not grids.is_loaded:
        grids.load()
    if len(grids) == 0:
        return result
    result.grid_names = [grid.name for grid in grids]
    matrices = {grid.name: np.array(grid.matrix_object, dtype=np.float64)[:3] for grid in grids}

    # The grids are only reachable through a file. Grids of a file are read from there, grids of
    # geometry nodes are written to a temporary one.
    path = grids.frame_filepath
    temporary = ""
    if not path or not os.path.isfile(path):
        handle, temporary = tempfile.mkstemp(suffix=".vdb", dir=temporary_directory or None)
        os.close(handle)
        if not grids.save(filepath=temporary):
            os.unlink(temporary)
            log.warning("volume {:s}: the grids could not be read".format(name))
            return result
        path = temporary

    loaded = {}
    try:
        # What the shaders read: the density, and the attributes which are used instead of it.
        needed = {"density"}
        for shader in used_shaders:
            if shader is not None:
                needed.update(shader.attribute_names())
        for grid_name in result.grid_names:
            if grid_name not in needed:
                continue
            try:
                grid = _read_vdb(path, grid_name)
                if grid is not None:
                    loaded[grid_name] = dense_grid(grid, matrices[grid_name])
            except Exception as ex:
                log.warning("volume {:s}, grid {:s}: {:s}".format(name, grid_name, str(ex)))
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    result.load_grid = loaded.get
    for grid in loaded.values():
        if grid is None:
            continue
        size = np.array(grid.values.shape[::-1]) * grid.stride
        lo = np.array(grid.origin)
        corners = np.array([[(lo, lo + size)[i >> k & 1][k] for k in range(3)] for i in range(8)])
        points = sd.transform_points(grid.index_to_object, corners)
        result.bounds = (points.min(axis=0), points.max(axis=0))
        break
    return result
