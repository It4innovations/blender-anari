# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Synchronization of the dependency graph into `SceneData` (port of blender/sync.cpp)."""

from __future__ import annotations

import math
import time

import bpy
import numpy as np

from .. import log
from ..graph import builder, simplify
from ..svm.hashing import hash_uint2
from . import camera as camera_sync
from . import data as sd
from . import geometry as geometry_sync
from .images import ImageManager
from .shader import EMISSION_SAMPLING, Shader

# Curves, text, surfaces and metaballs come as objects of their own type, without geometry, and as
# instances of the mesh which is made of them.
_GEOMETRY_TYPES = {'MESH', 'CURVES', 'POINTCLOUD', 'VOLUME'}


def _hash_string(text):
    value = 0
    for byte in text.encode("utf-8"):
        value = (value * 37 + byte) & 0xffffffff
    return value


def _object_random(name):
    value = hash_uint2(np.array([_hash_string(name)], dtype=np.uint32),
                       np.zeros(1, dtype=np.uint32))
    return int(value[0])


def _ray_visibility(obj):
    flags = 0
    for name, flag in (("visible_camera", sd.VISIBLE_CAMERA),
                       ("visible_diffuse", sd.VISIBLE_DIFFUSE),
                       ("visible_glossy", sd.VISIBLE_GLOSSY),
                       ("visible_transmission", sd.VISIBLE_TRANSMISSION),
                       ("visible_volume_scatter", sd.VISIBLE_VOLUME_SCATTER),
                       ("visible_shadow", sd.VISIBLE_SHADOW)):
        if getattr(obj, name, True):
            flags |= flag
    return flags


def _cycles(data):
    """The settings of the Cycles add-on of a data-block, which this engine shares."""
    return getattr(data, "cycles", None)


def _get(settings, name, default):
    return getattr(settings, name, default) if settings is not None else default


# Rays every object of a group of instances is seen by.
VISIBLE_IN_ALL = sd.VISIBLE_CAMERA | sd.VISIBLE_SHADOW


class _InstanceInfo:
    """What the instances of an object have in common."""

    __slots__ = ("key", "name", "is_instance", "visibility", "pass_id", "color", "alpha",
                 "entries", "indices", "cull")

    def __init__(self):
        self.key = ()
        self.name = ""
        self.is_instance = False
        self.visibility = 0
        self.pass_id = 0
        self.color = (1.0, 1.0, 1.0)
        self.alpha = 1.0
        # Geometry, and whether it is the hair of the object.
        self.entries = []
        self.indices = []
        # Margins of camera and distance culling, None when the object is not culled.
        self.cull = None


class BlenderSync:
    """Keeps the scene data of one render or viewport up to date."""

    def __init__(self, is_final):
        self.scene = sd.SceneData()
        self.scene.is_final = is_final
        self.is_final = is_final
        self.images = ImageManager()
        # Shaders by (kind, session uid); None as uid for the defaults.
        self._shaders = {}
        self._used_shaders = set()
        # Signature of what a geometry was read from, by key.
        self._signatures = {}
        self._version = 0
        self._context = None
        self._first = True
        # What changed since the last synchronization.
        self._updated_ids = set()
        self._updated_geometry = set()
        self._updated_shading = set()
        self._frame = None
        self._view_settings = None

    # -----------------------------------------------------------------------------------------
    # Changes.

    def tag_updates(self, depsgraph):
        """Collect the changes of the dependency graph. Returns whether there are any."""
        changed = False
        for update in depsgraph.updates:
            id = update.id
            original = id.original if id.original is not None else id
            uid = original.session_uid
            changed = True
            self._updated_ids.add(uid)
            if update.is_updated_geometry:
                self._updated_geometry.add(uid)
            if update.is_updated_shading:
                self._updated_shading.add(uid)
            if isinstance(original, (bpy.types.Material, bpy.types.World, bpy.types.Light)):
                self._updated_shading.add(uid)
            elif isinstance(original, bpy.types.Image):
                self.images.tag_update(original)
                changed = True
        return changed

    # -----------------------------------------------------------------------------------------
    # Shaders.

    def _shader(self, id, kind):
        uid = id.original.session_uid if id is not None and id.original is not None else (
            id.session_uid if id is not None else None)
        key = (kind, uid)
        shader = self._shaders.get(key)
        if shader is None:
            shader = Shader(id.name if id is not None else "default_" + kind, kind)
            self._shaders[key] = shader
            stale = True
        else:
            stale = (uid in self._updated_shading or uid in self._updated_ids or
                     (shader.is_animated and self._frame_changed) or
                     (kind == "world" and self._view_changed))
        if key in self._used_shaders:
            return shader
        self._used_shaders.add(key)
        if stale:
            self._build_shader(shader, id, kind)
        else:
            # The evaluated data-block of this synchronization.
            shader.blender_id = id
        return shader

    def _build_shader(self, shader, id, kind):
        shader.blender_id = id
        if id is not None:
            shader.name = id.name
        context = self._context
        context.warnings = []
        try:
            if kind == "surface" and id is not None:
                settings = _cycles(id)
                shader.pass_id = id.pass_index
                shader.displacement_method = {'BUMP': "bump", 'DISPLACEMENT': "true",
                                              'BOTH': "both"}.get(
                    getattr(id, "displacement_method", 'BUMP'), "bump")
                shader.emission_sampling_method = EMISSION_SAMPLING.get(
                    _get(settings, "emission_sampling", 'AUTO'), "auto")
                shader.use_transparent_shadow = getattr(id, "use_transparent_shadow", True)
                shader.use_bump_map_correction = _get(settings, "use_bump_map_correction", True)
                _set_volume_settings(shader, settings)
            elif kind == "world" and id is not None:
                _set_volume_settings(shader, _cycles(id))
            if kind == "volume":
                graph = _default_volume_graph()
            elif kind == "surface" and id is None:
                graph = _default_surface_graph()
            elif kind == "light" and (id is None or id.node_tree is None):
                graph = _default_light_graph()
            else:
                graph = builder.build_graph(id, kind, context)
            simplify.simplify(graph)
        except Exception:
            log.exception("shader {:s} could not be converted".format(shader.name))
            graph = _default_surface_graph() if kind == "surface" else _default_light_graph()
        for message in context.warnings:
            log.trace("shader {:s}: {:s}".format(shader.name, str(message)))
        shader.set_graph(graph)
        self.scene.modified_shaders.add(shader)

    def _used_materials(self, obj, data):
        """The shaders of the material slots of an object."""
        override = self._view_layer.material_override
        materials = list(getattr(data, "materials", ()))
        slots = obj.material_slots
        for i, slot in enumerate(slots):
            if i >= len(materials):
                materials.append(slot.material)
            elif slot.link == 'OBJECT':
                materials[i] = slot.material
        if not materials:
            materials = [None]
        shaders = []
        for material in materials:
            if override is not None:
                material = override
            kind = "volume" if material is None and obj.type == 'VOLUME' else "surface"
            shaders.append(self._shader(material, kind))
        return shaders

    # -----------------------------------------------------------------------------------------
    # Objects.

    def sync(self, depsgraph, engine=None, region=None, space=None, region_data=None,
             size=(1, 1)):
        """Bring the scene data up to date with the dependency graph."""
        start_time = time.perf_counter()
        # The evaluated scene and layer, as Cycles: `depsgraph.scene` is the original, whose
        # animated and driven values (the settings, and the world with its nodes) are only the
        # ones of the frame in the dependency graph of a viewport, not in the one of a render.
        scene = depsgraph.scene_eval
        view_layer = depsgraph.view_layer_eval
        self._view_layer = view_layer
        self._scene = scene
        frame = (scene.frame_current, scene.frame_subframe)
        self._frame_changed = self._frame != frame
        self._frame = frame
        self.images.begin_update()

        shading = space.shading if space is not None else None
        self._context = builder.BuildContext(
            scene=scene, depsgraph=depsgraph, view_layer=view_layer,
            frame=scene.frame_current, is_viewport=not self.is_final,
            is_preview=bool(engine is not None and engine.is_preview),
            image_ref=self.images.ref)
        view_settings = None
        if shading is not None and shading.type == 'RENDERED':
            self._context.use_scene_world = shading.use_scene_world_render
            if not shading.use_scene_world_render:
                light = shading.selected_studio_light
                self._context.studiolight_path = light.path if light is not None else ""
                self._context.studiolight_rotate_z = shading.studiolight_rotate_z
                self._context.studiolight_intensity = shading.studiolight_intensity
                self._context.studiolight_background_alpha = shading.studiolight_background_alpha
            view_settings = (shading.use_scene_world_render, shading.use_scene_lights_render,
                             self._context.studiolight_path, shading.studiolight_rotate_z,
                             shading.studiolight_intensity,
                             shading.studiolight_background_alpha)
        self._view_changed = view_settings != self._view_settings
        self._view_settings = view_settings

        self._used_shaders = set()
        self._sync_settings(scene)
        self._sync_background(scene, view_layer)
        # The camera first, objects are culled with it.
        self._sync_camera(depsgraph, engine, region, space, region_data, size)
        self._cull = self._cull_settings(scene)
        self._sync_objects(depsgraph, space)

        # Shaders nothing uses any more.
        for key in [key for key in self._shaders if key not in self._used_shaders]:
            del self._shaders[key]
        self.scene.shaders = list(self._shaders.values())
        self.images.end_update()
        # Cached results of the export belong to the graphs and geometry of the scene.
        alive = {id(shader.graph) for shader in self.scene.shaders}
        for geom in self.scene.geometries.values():
            alive.add(id(geom))
            alive.add(id(getattr(geom, "positions", None)))
        self.scene.cache.prune(alive)
        self._updated_ids.clear()
        self._updated_geometry.clear()
        self._updated_shading.clear()
        self._first = False
        log.trace("sync: {:d} instances, {:d} geometries, {:d} shaders in {:.1f} ms".format(
            sum(obj.count for obj in self.scene.objects), len(self.scene.geometries),
            len(self.scene.shaders),
            (time.perf_counter() - start_time) * 1000.0))

    def _sync_settings(self, scene):
        settings = _cycles(scene)
        integrator = sd.Integrator()
        for name, source in (
                ("max_bounce", "max_bounces"),
                ("max_diffuse_bounce", "diffuse_bounces"),
                ("max_glossy_bounce", "glossy_bounces"),
                ("max_transmission_bounce", "transmission_bounces"),
                ("max_volume_bounce", "volume_bounces"),
                ("transparent_max_bounce", "transparent_max_bounces"),
                ("sample_clamp_direct", "sample_clamp_direct"),
                ("sample_clamp_indirect", "sample_clamp_indirect"),
                ("use_light_tree", "use_light_tree"),
                ("light_sampling_threshold", "light_sampling_threshold"),
                ("caustics_reflective", "caustics_reflective"),
                ("caustics_refractive", "caustics_refractive"),
                ("filter_glossy", "blur_glossy")):
            setattr(integrator, name, _get(settings, source, getattr(integrator, name)))
        if _get(settings, "use_fast_gi", False):
            integrator.ao_bounces = _get(
                settings, "ao_bounces_render" if self.is_final else "ao_bounces", 0)
        world = self._view_layer.world_override or scene.world
        light_settings = getattr(world, "light_settings", None) if world else None
        integrator.ao_distance = 10.0
        if light_settings is not None:
            integrator.ao_distance = light_settings.distance
            if _get(settings, "use_fast_gi", False) and \
                    _get(settings, "fast_gi_method", 'REPLACE') == 'REPLACE':
                integrator.ao_factor = light_settings.ao_factor
        self.scene.integrator = integrator

        film = sd.Film()
        film.filter_type = {'BOX': "box", 'GAUSSIAN': "gaussian"}.get(
            _get(settings, "pixel_filter_type", 'BLACKMAN_HARRIS'), "blackmanHarris")
        film.filter_width = 1.0 if film.filter_type == "box" else _get(settings, "filter_width",
                                                                       1.5)
        self.scene.film = film

        # Simplify: the size of textures.
        limit, resolution = 0, 1.0
        if scene.render.use_simplify:
            suffix = "_render" if self.is_final else ""
            text = _get(settings, "texture_limit" + suffix, 'OFF')
            limit = int(text) if text.isdigit() else 0
            resolution = min(_get(settings, "texture_resolution" + suffix, 1.0), 1.0)
        if self.images.set_limit(limit, resolution):
            # Materials hold samplers of the images, they are made again.
            self._updated_shading.update(uid for _kind, uid in self._shaders if uid is not None)

    def _sync_background(self, scene, view_layer):
        world = view_layer.world_override or scene.world
        background = sd.Background()
        background.transparent = scene.render.film_transparent
        visibility = getattr(world, "cycles_visibility", None) if world is not None else None
        if visibility is not None:
            flags = 0
            for name, flag in (("camera", sd.VISIBLE_CAMERA), ("diffuse", sd.VISIBLE_DIFFUSE),
                               ("glossy", sd.VISIBLE_GLOSSY),
                               ("transmission", sd.VISIBLE_TRANSMISSION),
                               ("scatter", sd.VISIBLE_VOLUME_SCATTER)):
                if getattr(visibility, name, True):
                    flags |= flag
            background.visibility = flags
        # The layer can leave the world out (Include > Environment).
        use_world = getattr(view_layer, "use_sky", True) or not self._context.use_scene_world
        if use_world and (world is not None or not self._context.use_scene_world):
            background.shader = self._shader(world, "world")
        self.scene.background = background

    def _sync_objects(self, depsgraph, space):
        scene = self.scene
        scene.default_surface = self._shader(None, "surface")
        scene.default_light = self._shader(None, "light")
        show_lights = True
        if space is not None and space.shading.type == 'RENDERED':
            show_lights = space.shading.use_scene_lights_render

        geometries = {}
        # The transforms of all instances in one go: a scene can have millions of them.
        instances = depsgraph.object_instances
        count = len(instances)
        matrices = np.empty(count * 16, dtype=np.float32)
        random_ids = np.empty(count, dtype=np.int32)
        if count:
            instances.foreach_get("matrix_world", matrices)
            instances.foreach_get("random_id", random_ids)
        # Rows of 4x4 matrices in column order.
        tfms = matrices.reshape(-1, 4, 4).transpose(0, 2, 1)[:, :3].astype(np.float64)
        random_ids = random_ids.view(np.uint32)

        # Everything but the transform and the random number is the same for the instances of an
        # object (with the same data) by the same parent.
        infos = {}
        index = -1
        for index, instance in enumerate(instances):
            if index >= count:
                break
            blender_object = instance.object
            data = blender_object.data
            data_key = data.as_pointer() if data is not None else 0
            show = (instance.show_self, instance.show_particles)
            if instance.is_instance:
                key = (instance.instance_object.as_pointer(), data_key,
                       instance.parent.as_pointer(), show)
            else:
                key = (blender_object.as_pointer(), data_key, 0, show)
            info = infos.get(key)
            if info is None:
                try:
                    info = self._instance_info(instance, blender_object, space, show_lights,
                                               geometries)
                except Exception:
                    log.exception("object {:s} could not be synchronized".format(
                        blender_object.name))
                    info = _InstanceInfo()
                infos[key] = info
            if info.entries:
                info.indices.append(index)

        objects = []
        for info in infos.values():
            if not info.indices:
                continue
            indices = np.array(info.indices, dtype=np.int64)
            ids = random_ids[indices] if info.is_instance else np.array(
                [_object_random(info.name)], dtype=np.uint32)
            for geom, is_hair in info.entries:
                every = VISIBLE_IN_ALL & info.visibility
                single = geom.kind in {"light", "volume"} or every != VISIBLE_IN_ALL
                part_indices, part_ids = indices, ids
                if info.cull:
                    keep = ~self._culled(info, geom, tfms[indices])
                    part_indices, part_ids = indices[keep], ids[keep]
                    if not len(part_indices):
                        continue
                parts = ([(number, part_indices[number:number + 1],
                           part_ids[number:number + 1])
                          for number in range(len(part_indices))]
                         if single else [(0, part_indices, part_ids)])
                for number, part, random_part in parts:
                    obj = sd.Object(info.key + (is_hair, geom.kind, number), info.name, geom)
                    obj.tfms = tfms[part]
                    obj.random_ids = random_part
                    obj.visibility = info.visibility
                    obj.pass_id = info.pass_id
                    obj.color = info.color
                    obj.alpha = info.alpha
                    objects.append(obj)
        scene.objects = objects
        for key in scene.geometries:
            if key not in geometries:
                self._signatures.pop(key, None)
        scene.geometries = geometries

    def _cull_settings(self, scene):
        """Simplify > Culling: (camera, distance) margins, None for what is off."""
        settings = _cycles(scene)
        camera = self.scene.camera
        if not scene.render.use_simplify or settings is None or scene.render.use_multiview or \
                camera.type not in {"perspective", "orthographic"}:
            return None, None
        use_camera = _get(settings, "use_camera_cull", False)
        distance = _get(settings, "distance_cull_margin", 0.0)
        use_distance = _get(settings, "use_distance_cull", False) and distance != 0.0
        return (_get(settings, "camera_cull_margin", 0.0) if use_camera else None,
                distance if use_distance else None)

    def _culled(self, info, geom, tfms):
        """Which instances are left out, port of object_cull.cpp."""
        corners = geom.local_corners()
        none = np.zeros(len(tfms), dtype=bool)
        if corners is None:
            return none
        camera = self.scene.camera
        camera_margin, distance_margin = info.cull
        world = corners[None] @ np.swapaxes(tfms[:, :, :3], 1, 2) + tfms[:, None, :, 3]
        by_camera = by_distance = none
        if camera_margin is not None:
            inverse = sd.transform_inverse(camera.matrix)
            p = world @ inverse[:, :3].T + inverse[:, 3]
            z = p[..., 2]
            scale = z if camera.type == "perspective" else np.ones_like(z)
            scale = np.where(scale == 0.0, 1e-30, scale)
            x = (p[..., 0] / scale - camera.x0) / (camera.x1 - camera.x0)
            y = (p[..., 1] / scale - camera.y0) / (camera.y1 - camera.y0)
            # Cycles mirrors what is behind the camera.
            x = np.where(z < 0.0, 1.0 - x, x)
            y = np.where(z < 0.0, 1.0 - y, y)
            behind = (z < -camera_margin).all(axis=1)
            by_camera = (behind | (x.min(axis=1) >= 1.0 + camera_margin) |
                         (y.min(axis=1) >= 1.0 + camera_margin) |
                         (x.max(axis=1) <= -camera_margin) | (y.max(axis=1) <= -camera_margin))
        if distance_margin is not None:
            position = camera.matrix[:, 3]
            closest = np.clip(position, world.min(axis=1), world.max(axis=1))
            by_distance = np.linalg.norm(position - closest, axis=1) > distance_margin
        if camera_margin is None:
            return by_distance
        if distance_margin is None:
            return by_camera
        return by_camera & by_distance

    def _instance_info(self, instance, blender_object, space, show_lights, geometries):
        info = _InstanceInfo()
        kind = blender_object.type
        is_light = kind == 'LIGHT'
        if not is_light and kind not in _GEOMETRY_TYPES:
            return info
        if is_light and not show_lights:
            return info
        parent = instance.parent if instance.is_instance else None
        owner = parent if parent is not None else blender_object
        if space is not None:
            original = owner.original
            if original is not None and not original.visible_in_viewport_get(space):
                return info

        visibility = _ray_visibility(blender_object)
        if parent is not None:
            visibility &= _ray_visibility(parent)
        original = owner.original if owner.original is not None else owner
        try:
            if not original.is_holdout and original.indirect_only_get():
                visibility &= ~sd.VISIBLE_CAMERA
        except (RuntimeError, ReferenceError):
            pass
        if not visibility:
            return info

        # View layer > Include: surfaces and volumes.
        layer = self._view_layer
        show_geometry = (kind not in {'MESH', 'VOLUME'} or
                         getattr(layer, "use_solid" if kind == 'MESH' else "use_volumes", True))
        if kind == 'CURVES' and not getattr(layer, "use_strand", True):
            show_geometry = False
        if not is_light and any(x is not None for x in self._cull):
            settings = _cycles(blender_object)
            cull = (self._cull[0] if _get(settings, "use_camera_cull", False) else None,
                    self._cull[1] if _get(settings, "use_distance_cull", False) else None)
            info.cull = cull if any(x is not None for x in cull) else None

        uid = blender_object.original.session_uid if blender_object.original is not None else 0
        info.key = (uid, parent.original.session_uid if parent is not None and
                    parent.original is not None else 0)
        info.name = blender_object.name
        info.is_instance = instance.is_instance
        info.visibility = visibility
        info.pass_id = blender_object.pass_index
        color = tuple(blender_object.color)
        info.color = color[:3]
        info.alpha = color[3]
        if instance.show_self and show_geometry:
            geom = self._light(blender_object, geometries) if is_light else self._geometry(
                instance, blender_object, parent, geometries)
            if geom is not None:
                geometries[geom.key] = geom
                info.entries.append((geom, False))
        if kind == 'MESH' and instance.show_particles and \
                getattr(self._view_layer, "use_strand", True):
            geom = self._particle_hair(instance, blender_object, geometries)
            if geom is not None:
                geometries[geom.key] = geom
                info.entries.append((geom, True))
        # Instances of one object can have different data (geometry nodes).
        if info.entries:
            info.key += (info.entries[0][0].key,)
        return info

    # -----------------------------------------------------------------------------------------
    # Geometry.

    def _is_updated(self, blender_object, data, parent):
        if not self._updated_geometry and not self._updated_shading:
            return False
        for id in (blender_object, data, parent):
            if id is None:
                continue
            original = id.original if id.original is not None else id
            if original.session_uid in self._updated_geometry:
                return True
        return False

    def _cached(self, key, signature, updated):
        geom = self.scene.geometries.get(key)
        if geom is not None and not updated and self._signatures.get(key) == signature:
            return geom
        self._signatures[key] = signature
        return None

    def _finish(self, geom):
        self._version += 1
        geom.version = self._version
        self.scene.modified_geometry.add(geom.key)
        return geom

    def _geometry(self, instance, blender_object, parent, geometries):
        data = blender_object.data
        if data is None:
            return None
        shaders = self._used_materials(blender_object, data)
        # What decides how the geometry is read, besides its data.
        needs = tuple((id(shader), shader.needs_tangent) for shader in shaders)
        # Instances share the evaluated data.
        key = (blender_object.type, data.as_pointer(), tuple(id(x) for x in shaders))
        if key in geometries:
            return geometries[key]
        if blender_object.type in {'CURVES', 'VOLUME'}:
            # Only the attributes and grids which materials ask for are read.
            needs = (needs, tuple(sorted(name for shader in shaders
                                         for name in shader.attribute_names())))
        updated = self._is_updated(blender_object, data, parent)
        cached = self._cached(key, needs, updated)
        if cached is not None:
            return cached

        name = data.name
        if blender_object.type == 'MESH':
            mesh = blender_object.to_mesh()
            if mesh is None:
                return None
            try:
                result = geometry_sync.read_mesh(key, name, mesh, shaders)
                result.adaptive = self._adaptive_subdivision(blender_object, data)
                return self._finish(result)
            finally:
                blender_object.to_mesh_clear()
        if blender_object.type == 'CURVES':
            return self._finish(geometry_sync.read_curves(key, name, data, shaders))
        if blender_object.type == 'POINTCLOUD':
            return self._finish(geometry_sync.read_pointcloud(key, name, data, shaders))
        return self._finish(geometry_sync.read_volume(key, name, data, shaders,
                                                      bpy.app.tempdir))

    def _adaptive_subdivision(self, blender_object, data):
        """Settings of adaptive subdivision, the last modifier of the object; None without."""
        modifiers = blender_object.modifiers
        # Other geometry of the object (instances of geometry nodes) is not subdivided.
        if not modifiers or not isinstance(data, bpy.types.Mesh):
            return None
        modifier = modifiers[len(modifiers) - 1]
        if modifier.type != 'SUBSURF' or not getattr(modifier, "use_adaptive_subdivision", False):
            return None
        if not (modifier.show_render if self.is_final else modifier.show_viewport):
            return None
        settings = _cycles(self._scene)
        dicing = _get(settings, "dicing_rate" if self.is_final else "preview_dicing_rate", 1.0)
        level = _get(settings, "max_subdivisions", 12)
        if getattr(modifier, "adaptive_space", 'PIXEL') == 'OBJECT':
            return ("object", modifier.adaptive_object_edge_length * dicing, level)
        return ("pixel", max(0.1, getattr(modifier, "adaptive_pixel_size", 1.0) * dicing), level)

    def _particle_hair(self, instance, blender_object, geometries):
        if not geometry_sync.has_particle_hair(blender_object, self.is_final):
            return None
        if blender_object.mode in {'PARTICLE_EDIT', 'EDIT'}:
            return None
        shaders = self._used_materials(blender_object, blender_object.data)
        uid = blender_object.original.session_uid if blender_object.original is not None else 0
        key = ('HAIR', uid, tuple(id(x) for x in shaders))
        if key in geometries:
            return geometries[key]
        needs = tuple(sorted(name for shader in shaders for name in shader.attribute_names()))
        updated = self._is_updated(blender_object, blender_object.data, None)
        cached = self._cached(key, needs, updated)
        if cached is not None:
            return cached
        mesh = blender_object.to_mesh()
        if mesh is None:
            return None
        try:
            hair = geometry_sync.read_particle_hair(
                key, blender_object.name, blender_object, mesh, shaders, self.is_final)
        finally:
            blender_object.to_mesh_clear()
        return self._finish(hair) if len(hair.keys) else None

    def _light(self, blender_object, geometries):
        data = blender_object.data
        uid = data.original.session_uid if data.original is not None else data.session_uid
        key = ('LIGHT', uid)
        # Objects share the light of their data: one geometry, with one version.
        if key in geometries:
            return geometries[key]
        shader = self._shader(data if data.node_tree is not None else None, "light")
        light = sd.Light(key, data.name)
        light.used_shaders = [shader]
        settings = _cycles(data)
        light.type = data.type.lower()
        color = np.array(data.color, dtype=np.float64)
        if data.use_temperature:
            color = color * np.array(data.temperature_color, dtype=np.float64)
        light.strength = tuple(color * data.energy * math.pow(2.0, data.exposure))
        light.normalize = data.normalize
        light.cast_shadow = data.use_shadow
        light.max_bounces = _get(settings, "max_bounces", 1024)
        if data.type in {'POINT', 'SPOT'}:
            light.radius = data.shadow_soft_size
            light.is_sphere = not data.use_soft_falloff
        if data.type == 'SPOT':
            light.spot_angle = data.spot_size
            light.spot_smooth = data.spot_blend
        elif data.type == 'SUN':
            light.sun_angle = data.angle
        elif data.type == 'AREA':
            light.size_u = data.size
            light.size_v = data.size if data.shape in {'SQUARE', 'DISK'} else data.size_y
            light.ellipse = data.shape in {'DISK', 'ELLIPSE'}
            light.is_portal = _get(settings, "is_portal", False)
        state = tuple(getattr(light, name) for name in (
            "type", "strength", "normalize", "cast_shadow", "max_bounces", "radius", "is_sphere",
            "spot_angle", "spot_smooth", "sun_angle", "size_u", "size_v", "ellipse", "is_portal"))
        previous = self.scene.geometries.get(key)
        signature = (state, id(shader))
        if previous is not None and self._signatures.get(key) == signature:
            return previous
        self._signatures[key] = signature
        return self._finish(light)

    # -----------------------------------------------------------------------------------------
    # Camera.

    def _sync_camera(self, depsgraph, engine, region, space, region_data, size):
        if region_data is not None:
            self.sync_view(depsgraph, region, space, region_data)
            return
        scene = depsgraph.scene
        camera_object = None
        if engine is not None:
            camera_object = engine.camera_override
        if camera_object is None:
            camera_object = scene.camera
        if camera_object is None or camera_object.type != 'CAMERA':
            return
        camera_object = camera_object.evaluated_get(depsgraph)
        aspect = (scene.render.pixel_aspect_x, scene.render.pixel_aspect_y)
        self.scene.camera = camera_sync.from_object(camera_object, depsgraph, engine, size[0],
                                                    size[1], aspect)

    def sync_view(self, depsgraph, region, space, region_data):
        """The camera of the viewport."""
        camera_object = space.camera if space.use_local_camera else depsgraph.scene.camera
        if camera_object is not None:
            camera_object = camera_object.evaluated_get(depsgraph)
        self.scene.camera = camera_sync.from_view(region, space, region_data, camera_object)


def _set_volume_settings(shader, settings):
    shader.volume_step_rate = _get(settings, "volume_step_size" if shader.kind == "world" else
                                   "volume_step_rate", 1.0)
    shader.volume_sampling_method = _get(settings, "volume_sampling",
                                         'MULTIPLE_IMPORTANCE').lower()
    shader.volume_interpolation_method = _get(settings, "volume_interpolation", 'LINEAR').lower()


def _default_surface_graph():
    """What an object without a material has, as ShaderManager::add_default."""
    from ..graph import ir, node_defs  # noqa: F401
    graph = ir.ShaderGraph()
    node = graph.add("principled_bsdf")
    graph.connect(next(iter(node.outputs.values())), graph.output.inputs["surface"])
    return graph


def _default_volume_graph():
    from ..graph import ir, node_defs  # noqa: F401
    graph = ir.ShaderGraph()
    node = graph.add("principled_volume")
    graph.connect(next(iter(node.outputs.values())), graph.output.inputs["volume"])
    return graph


def _default_light_graph():
    from ..graph import ir, node_defs  # noqa: F401
    graph = ir.ShaderGraph()
    graph.kind = "light"
    node = graph.add("emission")
    node["color"] = (1.0, 1.0, 1.0)
    node["strength"] = 1.0
    graph.connect(next(iter(node.outputs.values())), graph.output.inputs["surface"])
    return graph
