# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""True displacement and adaptive subdivision (port of mesh_displace.cpp).

Cycles displaces the vertices of meshes before the internal renderer exports them. Meshes with
adaptive subdivision are diced by Cycles; here their triangles are divided evenly, as finely as
the dicing rate asks for at the place where the mesh is largest in the image.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .. import log, svm
from ..sync import data as sd
from . import bake

# Triangles a mesh is divided into at most.
MAX_TRIANGLES = 4 << 20


def displacement_shaders(mesh):
    """Indices of the material slots with true displacement."""
    return [i for i, shader in enumerate(mesh.used_shaders)
            if shader is not None and shader.has_displacement and
            shader.displacement_method != "bump"]


class _Original:
    """What displacement changes of a mesh."""

    _names = ("positions", "triangles", "triangle_shaders", "triangle_smooth", "corner_normals",
              "tangents", "_attributes")

    def __init__(self, mesh):
        self.values = {name: getattr(mesh, name) for name in self._names}
        self.values["_attributes"] = dict(mesh._attributes)

    def restore(self, mesh):
        for name, value in self.values.items():
            setattr(mesh, name, value)
        mesh._attributes = dict(self.values["_attributes"])
        mesh._corners = False


def update(exporter, scene):
    """Displace the meshes which changed. Returns the keys of the meshes which are different."""
    changed = set()
    for key, mesh in scene.geometries.items():
        if mesh.kind != "mesh" or mesh.num_triangles == 0:
            continue
        slots = displacement_shaders(mesh)
        state = (mesh.version, tuple(slots),
                 tuple((id(mesh.used_shaders[i].graph), mesh.used_shaders[i].displacement_method)
                       for i in slots))
        previous = exporter.displaced.get(key)
        if previous == state or (previous is None and not slots):
            continue
        if any(shader in exporter.modified_shaders for shader in mesh.used_shaders) or \
                previous != state:
            original = getattr(mesh, "original", None)
            exporter.displaced[key] = state
            changed.add(key)
            if previous is None and original is not None and mesh.displaced_state == state:
                # Displaced like this for another device: the mesh is the one of the scene.
                continue
            if original is not None:
                original.restore(mesh)
                mesh.original = None
            mesh.displaced_state = None
            if not slots:
                continue
            mesh.original = _Original(mesh)
            start_time = time.perf_counter()
            try:
                if mesh.adaptive is not None:
                    tessellate(mesh, divisions(scene, mesh))
                displace(exporter, scene, mesh, slots)
                mesh.displaced_state = state
            except Exception:
                log.exception("mesh {:s} could not be displaced".format(mesh.name))
                mesh.original.restore(mesh)
            for obj in scene.objects:
                if obj.geometry is mesh:
                    obj._bounds = False
            log.trace("displace {:s}: {:d} triangles in {:.1f} ms".format(
                mesh.name, mesh.num_triangles, (time.perf_counter() - start_time) * 1000.0))
    for key in [key for key in exporter.displaced if key not in scene.geometries]:
        del exporter.displaced[key]
    return changed


def _vertex_normals(mesh, triangles):
    """Vertex normals from the normals of the given triangles, not weighted by their area."""
    corners = mesh.positions[mesh.triangles[triangles]].astype(np.float64)
    normals = sd.normalize(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    indices = mesh.triangles[triangles].reshape(-1)
    weights = np.repeat(normals, 3, axis=0)
    result = np.stack([np.bincount(indices, weights[:, i], minlength=len(mesh.positions))
                       for i in range(3)], axis=1)
    return sd.normalize(result), normals


def displace(exporter, scene, mesh, slots):
    obj = bake._first_object(scene, mesh)
    if obj is None:
        return
    all_triangles = np.arange(mesh.num_triangles)
    has_normals = mesh.corner_normals is not None
    before = _vertex_normals(mesh, all_triangles)[0] if has_normals and \
        mesh.has_split_normals else None

    positions = mesh.positions.astype(np.float64)
    world_to_object = sd.transform_inverse(obj.tfm)[:, :3]
    done = np.zeros(len(positions), dtype=bool)
    offsets = np.zeros_like(positions)
    chunk = svm.evaluator.BATCH
    # A vertex is displaced by the first of its triangles.
    for slot in slots:
        graph = mesh.used_shaders[slot].graph
        sock = graph.output.inputs["displacement"]
        link = bake.Link(graph, None, graph, sock)
        names = bake._needed_attributes(link)
        triangles = np.flatnonzero(mesh.triangle_shaders == slot)
        vertices, first = np.unique(mesh.triangles[triangles].reshape(-1), return_index=True)
        keep = ~done[vertices]
        vertices, first = vertices[keep], first[keep]
        done[vertices] = True
        tris = triangles[first // 3]
        corner = first % 3
        u = (corner == 1).astype(np.float32)
        v = (corner == 2).astype(np.float32)
        for begin in range(0, len(vertices), chunk):
            part = slice(begin, begin + chunk)
            points = bake.surface_points(scene, mesh, tris[part], u[part], v[part], names)
            values = np.asarray(svm.evaluate(graph, [sock], points, exporter.image_manager)[0],
                                dtype=np.float64)
            values = np.broadcast_to(values, (points.n, 3))
            # The output of the shader is in world space.
            offset = values @ world_to_object.T
            finite = np.isfinite(offset).all(axis=1, keepdims=True)
            offsets[vertices[part]] = np.where(finite, offset, 0.0)
    mesh.positions = (positions + offsets).astype(np.float32)
    mesh._corners = False
    if not has_normals:
        return

    corner_vertices = mesh.triangles.reshape(-1)
    if before is not None:
        # Corner normals of sharp edges are kept: they get the change of the vertex normals.
        after, faces = _vertex_normals(mesh, all_triangles)
        normals = mesh.corner_normals + (after - before)[corner_vertices]
        normals = sd.normalize(normals).reshape(-1, 3, 3)
        flat = ~mesh.triangle_smooth
        normals[flat] = faces[flat][:, None, :]
        mesh.corner_normals = normals.reshape(-1, 3).astype(np.float32)
        return
    # With the method "both" the bump in the shader alters the normal.
    use = np.isin(mesh.triangle_shaders,
                  [i for i in slots if mesh.used_shaders[i].displacement_method == "true"])
    if not use.any():
        return
    after, _faces = _vertex_normals(mesh, np.flatnonzero(use))
    touched = np.zeros(len(mesh.positions), dtype=bool)
    touched[mesh.triangles[use].reshape(-1)] = True
    mesh.corner_normals = np.where(touched[corner_vertices][:, None], after[corner_vertices],
                                   mesh.corner_normals).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Adaptive subdivision.

def divisions(scene, mesh):
    """How many times the edges of the triangles are divided."""
    space, rate, max_level = mesh.adaptive
    corners = mesh.positions[mesh.triangles].astype(np.float64)
    longest = 0.0
    camera = scene.camera
    # Size of a pixel at distance 1, or everywhere for orthographic cameras.
    pixel = max((camera.x1 - camera.x0) / max(camera.full_width, 1), 1e-9)
    for obj in scene.objects:
        if obj.geometry is not mesh:
            continue
        for tfm in obj.tfms[:16]:
            p = sd.transform_points(tfm, corners.reshape(-1, 3)).reshape(-1, 3, 3)
            edges = np.maximum(np.linalg.norm(p[:, 1] - p[:, 0], axis=1),
                               np.maximum(np.linalg.norm(p[:, 2] - p[:, 1], axis=1),
                                          np.linalg.norm(p[:, 0] - p[:, 2], axis=1)))
            if space == "pixel":
                size = pixel
                if camera.type == "perspective":
                    depth = (p.mean(axis=1) - camera.matrix[:, 3]) @ camera.matrix[:, 2]
                    # Nearer than its own size a triangle fills the image.
                    size = pixel * np.maximum(np.abs(depth) - edges * 0.5, edges * 0.5 + 1e-9)
                edges = edges / size
            longest = max(longest, float(edges.max()))
    wanted = int(math.ceil(longest / max(rate, 1e-6)))
    limit = int(math.sqrt(MAX_TRIANGLES / max(mesh.num_triangles, 1)))
    return max(min(wanted, limit, 1 << max_level), 1)


def tessellate(mesh, n):
    """Divide every triangle into n * n, with all attributes. Vertices on edges are shared."""
    if n <= 1:
        return
    old = _Original(mesh)
    triangles = mesh.triangles.astype(np.int64)
    num_triangles = len(triangles)
    num_vertices = len(mesh.positions)

    # Vertices of a divided triangle in rows: barycentric coordinates of (i, j).
    i, j = (x.reshape(-1) for x in np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"))
    inside = i + j <= n
    i, j = i[inside], j[inside]
    local = np.full((n + 1, n + 1), -1, dtype=np.int64)
    local[i, j] = np.arange(len(i))
    weights = np.stack([n - i - j, i, j], axis=1).astype(np.float64) / n
    up_i, up_j = np.nonzero(np.add.outer(np.arange(n), np.arange(n)) < n)
    down_i, down_j = np.nonzero(np.add.outer(np.arange(n), np.arange(n)) < n - 1)
    small = np.concatenate([
        np.stack([local[up_i, up_j], local[up_i + 1, up_j], local[up_i, up_j + 1]], axis=1),
        np.stack([local[down_i + 1, down_j], local[down_i + 1, down_j + 1],
                  local[down_i, down_j + 1]], axis=1)])

    # Index of every vertex of every divided triangle.
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, edge_index = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    edge_index = edge_index.reshape(num_triangles, 3)
    forward = (edges[:, 0] < edges[:, 1]).reshape(num_triangles, 3)
    first_edge = num_vertices
    first_inner = first_edge + len(unique) * (n - 1)
    index = np.empty((num_triangles, len(i)), dtype=np.int64)
    inner = (i > 0) & (j > 0) & (i + j < n)
    num_inner = int(inner.sum())
    index[:, inner] = first_inner + np.arange(num_triangles)[:, None] * num_inner + \
        np.arange(num_inner)
    for corner, (ci, cj) in enumerate(((0, 0), (n, 0), (0, n))):
        index[:, local[ci, cj]] = triangles[:, corner]
    steps = np.arange(1, n)
    for edge, (ei, ej) in enumerate(((steps, 0 * steps), (n - steps, steps),
                                     (0 * steps, n - steps))):
        k = np.where(forward[:, edge][:, None], steps - 1, n - 1 - steps)
        index[:, local[ei, ej]] = first_edge + edge_index[:, edge][:, None] * (n - 1) + k
    total = first_inner + num_triangles * num_inner

    def to_vertices(values):
        """Values of the vertices from the ones of the old vertices."""
        result = np.empty((total, values.shape[1]), dtype=np.float32)
        step = max((1 << 22) // len(i), 1)
        for begin in range(0, num_triangles, step):
            part = slice(begin, begin + step)
            result[index[part]] = np.einsum("wc,tck->twk", weights, values[triangles[part]])
        return result

    def to_corners(values):
        """Values at the new corners from the ones at the old corners (n * 3, k)."""
        values = values.reshape(num_triangles, 3, -1)
        at_points = np.einsum("wc,tck->twk", weights.astype(np.float32), values)
        return at_points[:, small].reshape(-1, values.shape[2])

    def convert(attribute):
        if attribute is None:
            return None
        if attribute.domain == "vertex":
            return sd.Attribute("vertex", to_vertices(attribute.data))
        if attribute.domain == "corner":
            return sd.Attribute("corner", to_corners(attribute.data))
        if attribute.domain == "face":
            return sd.Attribute("face", np.repeat(attribute.data, len(small), axis=0))
        return attribute

    def lazy(value):
        # The functions of the old mesh use its arrays, which they keep.
        return lambda: convert(value() if callable(value) else value)

    attributes = {name: lazy(value) for name, value in mesh._attributes.items()}
    # Vertices without triangles keep their positions.
    positions = np.zeros((total, 3), dtype=np.float32)
    positions[:num_vertices] = mesh.positions
    used = np.zeros(total, dtype=bool)
    used[index.reshape(-1)] = True
    positions[used] = to_vertices(mesh.positions)[used]
    if mesh.corner_normals is not None:
        mesh.corner_normals = sd.normalize(to_corners(mesh.corner_normals)).astype(np.float32)
    if mesh.tangents is not None:
        make_tangents = old.values["tangents"]

        def tangents():
            values = make_tangents()
            return None if values is None else to_corners(values)

        mesh.tangents = tangents
    mesh.positions = positions
    mesh.triangles = index[:, small].reshape(-1, 3).astype(np.int32)
    mesh.triangle_shaders = np.repeat(mesh.triangle_shaders, len(small))
    mesh.triangle_smooth = np.repeat(mesh.triangle_smooth, len(small))
    mesh._attributes = attributes
    mesh._corners = False
