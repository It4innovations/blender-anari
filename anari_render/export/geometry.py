# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Export of meshes, curves, point clouds and volumes (port of scene.cpp)."""

from __future__ import annotations

import numpy as np

from .. import log
from ..sync import data as sd
from . import bake
from .graph_source import FORMAT_CYCLES_XML


class GeometryData:
    """ANARI objects of a geometry."""

    def __init__(self):
        self.group = None
        self.surfaces = []
        # Materials of surfaces with a baked base color, which belong to the geometry.
        self.materials = []
        # Volume in its own group, its spatial field may be in voxel index space: the instance
        # transform has to be the object transform times this one.
        self.volume_group = None
        self.volume_transform = sd.IDENTITY

    def release(self):
        for obj in self.surfaces + self.materials + [self.group, self.volume_group]:
            if obj is not None:
                obj.release()
        self.__init__()


def sync_geometry(exporter, scene, geom, item):
    item.release()
    if geom.kind == "volume":
        export_volume(exporter, scene, geom, item)
        return
    if geom.kind == "mesh":
        export_mesh(exporter, scene, geom, item)
    elif geom.kind == "hair":
        export_hair(exporter, geom, item)
    elif geom.kind == "pointcloud":
        export_pointcloud(exporter, geom, item)
    if item.surfaces:
        item.group = exporter.device.new_group(surfaces=item.surfaces)


def add_surface(exporter, item, geometry, shader, material=None):
    geometry.commit()
    surface = exporter.device.new("surface")
    item.surfaces.append(surface)
    surface.set_object("geometry", geometry)
    if material is not None:
        # A material of this surface alone.
        item.materials.append(material)
    else:
        material = exporter.material_for_shader(shader)
    surface.set_object("material", material)
    if shader is not None:
        # Material pass index, read back through the object ID frame channel.
        surface.set("id", "UINT32", shader.pass_id & 0xffffffff)
    surface.commit()
    geometry.release()


def shader_has_surface(shader):
    """Shaders without surface (volume only) don't need ANARI surfaces."""
    return shader is None or shader.has_surface or not shader.has_volume


def _slot_attributes(exporter, geom, shader, default):
    """Attributes by slot which the material of the shader reads."""
    result = {}
    if default is not None:
        result[0] = default
    if shader is not None:
        slots = exporter.slots.get(shader)
        for i in range(1, slots.num_used):
            if slots.slots[i] != bake.UV_ATTRIBUTE:
                attribute = geom.attribute(slots.slots[i])
                if attribute is not None:
                    result[i] = attribute
    return result


def export_mesh(exporter, scene, mesh, item):
    device = exporter.device
    num_triangles = mesh.num_triangles
    if num_triangles == 0 or len(mesh.positions) == 0:
        return

    default_uv = mesh.attribute(mesh.default_uv) if mesh.default_uv else None
    default_color = mesh.attribute(mesh.default_color) if mesh.default_color else None
    use_normals = mesh.corner_normals is not None

    # Each triangle gets its own vertices, which allows per-corner attributes such as UV maps,
    # split normals and flat shaded faces without the faceVarying extension.
    for index in np.unique(mesh.triangle_shaders):
        shader = mesh.shader(int(index))
        # A device which takes the Cycles graph renders the volume inside the mesh from it.
        is_graph_volume = (shader is not None and exporter.graph_format == FORMAT_CYCLES_XML and
                           exporter.graph_source_for(shader) is not None)
        if not shader_has_surface(shader) and not is_graph_volume:
            continue

        tris = np.flatnonzero(mesh.triangle_shaders == index)
        # All triangles in their order need no selection.
        selection = None if len(tris) == num_triangles else tris
        verts = (mesh.triangles if selection is None else mesh.triangles[selection]).reshape(-1)

        # Only what the material reads, as the meshes of Cycles have it.
        attributes = _slot_attributes(
            exporter, mesh, shader, default_uv if shader is None or shader.uses_uv else None)
        bake_uv_slot = exporter.slots.get(shader).find(bake.UV_ATTRIBUTE) if shader else -1

        # The base color of the shader where a sampler can't express it: baked into an image with
        # a cell per triangle, or into vertex colors when the triangles are small.
        atlas = None
        baked_colors = None
        if shader is not None and shader in exporter.baked:
            if bake_uv_slot > 0:
                atlas = bake.make_atlas(exporter, scene, mesh, tris, shader, bake_uv_slot)
            if atlas is None:
                baked_colors = bake.vertex_colors(exporter, scene, mesh, tris, shader)

        geometry = device.new("geometry", "triangle")
        geometry.set_array1d("vertex.position", "FLOAT32_VEC3", mesh.positions[verts])
        # Explicit indices, some back-ends require them.
        geometry.set_array1d("primitive.index", "UINT32_VEC3",
                             np.arange(len(tris) * 3, dtype=np.uint32))
        if use_normals:
            normals = mesh.corner_normals.reshape(-1, 3, 3)
            normals = normals if selection is None else normals[selection]
            geometry.set_array1d("vertex.normal", "FLOAT32_VEC3", normals)
            # Tangents where a normal map reads them, as in Cycles.
            if mesh.tangents is not None and shader is not None and shader.needs_tangent:
                tangents = mesh.tangents()
                if tangents is not None:
                    tangents = tangents.reshape(-1, 3, 4)
                    tangents = tangents if selection is None else tangents[selection]
                    geometry.set_array1d("vertex.tangent", "FLOAT32_VEC4", tangents)
        if baked_colors is not None:
            geometry.set_array1d("vertex.color", "FLOAT32_VEC4", sd.as_float4(baked_colors))
        elif default_color is not None and (shader is None or shader.uses_color):
            colors = mesh.corner_values(default_color, selection)
            if colors is not None:
                geometry.set_array1d("vertex.color", "FLOAT32_VEC4", colors)
        for slot, attribute in attributes.items():
            values = mesh.corner_values(attribute, selection)
            if values is not None:
                geometry.set_array1d("vertex.attribute{:d}".format(slot), "FLOAT32_VEC4", values)
        if atlas is not None:
            geometry.set_array1d("vertex.attribute{:d}".format(bake_uv_slot), "FLOAT32_VEC4",
                                 atlas.corner_coordinates(len(tris)))

        material = bake.new_atlas_material(exporter, scene, shader, atlas) if atlas else None
        add_surface(exporter, item, geometry, shader, material)


def export_hair(exporter, hair, item):
    device = exporter.device
    if len(hair.keys) == 0 or len(hair.first_key) == 0:
        return
    default_uv = hair.attribute("uv")

    for index in np.unique(hair.curve_shaders):
        shader = hair.shader(int(index))
        if not shader_has_surface(shader):
            continue
        curves = np.flatnonzero((hair.curve_shaders == index) & (hair.num_keys >= 2))
        if len(curves) == 0:
            continue
        counts = hair.num_keys[curves]
        total = int(counts.sum())
        # Keys of the curves, one after the other.
        starts = np.cumsum(counts) - counts
        keys = np.arange(total) + np.repeat(hair.first_key[curves] - starts, counts)
        # Every key but the last one of a curve starts a segment.
        is_segment = np.ones(total, dtype=bool)
        is_segment[starts + counts - 1] = False

        geometry = device.new("geometry", "curve")
        geometry.set_array1d("vertex.position", "FLOAT32_VEC3", hair.keys[keys])
        geometry.set_array1d("vertex.radius", "FLOAT32", hair.radii[keys])
        geometry.set_array1d("primitive.index", "UINT32",
                             np.flatnonzero(is_segment).astype(np.uint32))
        # Attributes of the curves which the material reads, in the slots of its shader: the
        # texture coordinates of the surface a hair grows on, and what the Hair Info node
        # returns. One value per key; an attribute of the curve is repeated for its keys.
        for slot, attribute in _slot_attributes(
                exporter, hair, shader,
                default_uv if shader is None or shader.uses_uv else None).items():
            if attribute.domain == "curve":
                values = np.repeat(attribute.data[curves], counts, axis=0)
            elif attribute.domain == "key":
                values = attribute.data[keys]
            elif attribute.domain == "mesh":
                values = np.broadcast_to(attribute.data[0], (total, 4))
            else:
                values = np.zeros((total, 4), dtype=np.float32)
            geometry.set_array1d("vertex.attribute{:d}".format(slot), "FLOAT32_VEC4", values)
        add_surface(exporter, item, geometry, shader)


def export_pointcloud(exporter, pointcloud, item):
    if len(pointcloud.points) == 0:
        return
    for index in np.unique(pointcloud.point_shaders):
        shader = pointcloud.shader(int(index))
        if not shader_has_surface(shader):
            continue
        points = np.flatnonzero(pointcloud.point_shaders == index)
        geometry = exporter.device.new("geometry", "sphere")
        geometry.set_array1d("vertex.position", "FLOAT32_VEC3", pointcloud.points[points])
        geometry.set_array1d("vertex.radius", "FLOAT32", pointcloud.radii[points])
        add_surface(exporter, item, geometry, shader)


def export_volume(exporter, scene, volume, item):
    device = exporter.device
    shader = volume.shader(0)
    if shader is None:
        return
    params = exporter.new_builder(scene).evaluate_volume(shader)
    log.trace("volume {:s}: shader valid {:d}, density {:g}, attribute {:s}".format(
        volume.name, params.valid, params.density, params.density_attribute))
    if not params.valid or volume.load_grid is None:
        return

    # Density grid, resampled to a resolution all devices can handle.
    grid = None
    for name in dict.fromkeys((params.density_attribute, "density")):
        if name in volume.grid_names:
            grid = volume.load_grid(name)
            if grid is not None:
                break
    if grid is None or not grid.max_value > 0.0:
        log.trace("unsupported or empty density grid in volume " + volume.name)
        return

    field = device.new("spatialField", "structuredRegular")
    array = device.new_array3d("FLOAT32", grid.values)
    field.set_object("data", array)
    array.release()
    # Index space of the dense grid to object space. A scale and translation (the common case) is
    # expressed by the origin and spacing of the field, anything else by the transform of the
    # instance.
    translate = np.eye(3, 4)
    translate[:, 3] = grid.origin
    index_to_object = sd.transform_multiply(grid.index_to_object, translate)
    linear = index_to_object[:, :3]
    scale = np.diagonal(linear)
    spacing = np.full(3, float(grid.stride))
    origin = np.zeros(3)
    if np.all(linear == np.diag(scale)) and np.all(scale > 0.0):
        origin = index_to_object[:, 3]
        spacing = spacing * scale
        item.volume_transform = sd.IDENTITY
    else:
        item.volume_transform = index_to_object
    field.set("origin", "FLOAT32_VEC3", origin)
    field.set("spacing", "FLOAT32_VEC3", spacing)
    field.set("filter", "STRING", "linear")
    field.commit()

    # Volume shading. Cycles-ANARI has the Principled Volume of Cycles itself, other devices get a
    # transfer function: a constant albedo and an extinction proportional to the density.
    anari_volume = None
    if device.has_subtype("volume", "principled"):
        anari_volume = device.new("volume", "principled")
        anari_volume.set_object("value", field)
        anari_volume.set("densityScale", "FLOAT32", params.density)
        anari_volume.set("color", "FLOAT32_VEC3", params.color)
        anari_volume.set("anisotropy", "FLOAT32", params.anisotropy)
        anari_volume.set("absorptionColor", "FLOAT32_VEC3", params.absorption_color)
        anari_volume.set("emissionStrength", "FLOAT32", params.emission_strength)
        anari_volume.set("emissionColor", "FLOAT32_VEC3", params.emission_color)
    elif device.has_subtype("volume", "transferFunction1D"):
        anari_volume = device.new("volume", "transferFunction1D")
        anari_volume.set_object("value", field)
        anari_volume.set("valueRange", "FLOAT32_BOX1", (0.0, grid.max_value))
        color = np.asarray(params.color, dtype=np.float32)[:3]
        anari_volume.set_array1d("color", "FLOAT32_VEC3", np.array([color, color]))
        # The extinction has to be proportional to the density. The ANARI specification defines
        # the extinction as -ln(1 - opacity) / unitDistance, some devices use the linear
        # opacity / unitDistance instead. A small opacity range makes both agree (within half of
        # the maximum opacity), so the ramp only reaches `max_opacity` at the maximum value.
        max_opacity = 0.01
        anari_volume.set_array1d("opacity", "FLOAT32", np.array([0.0, max_opacity]))
        extinction = grid.max_value * params.density
        anari_volume.set("unitDistance", "FLOAT32",
                         max_opacity / extinction if extinction > 0.0 else 1.0)
    field.release()
    if anari_volume is None:
        log.trace("device has no supported volume subtype")
        return
    anari_volume.set("id", "UINT32", shader.pass_id & 0xffffffff)
    anari_volume.commit()
    item.volume_group = device.new_group(volumes=[anari_volume])
    anari_volume.release()
