# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Mirror of the scene as ANARI objects (port of AnariScene in scene.cpp)."""

from __future__ import annotations

import math
import os
import time

import numpy as np

from .. import log
from ..sync import data as sd
from . import bake, displace, geometry, lights, world
from .graph_source import FORMAT_CYCLES_XML, FORMAT_MATERIALX, FORMAT_RDLA, FORMATS
from .material import AnariMaterialBuilder, AnariPrincipled, AnariValue, ImageCache
from .slots import MAX_SLOTS, ShaderSlots

# Opacity of an object which casts no shadows around a light, see `update_light_shells`.
LIGHT_SHELL_OPACITY = 0.5

VISIBILITY_FLAGS = (
    ("camera", sd.VISIBLE_CAMERA),
    ("diffuse", sd.VISIBLE_DIFFUSE),
    ("glossy", sd.VISIBLE_GLOSSY),
    ("transmission", sd.VISIBLE_TRANSMISSION),
    ("volumeScatter", sd.VISIBLE_VOLUME_SCATTER),
    ("shadow", sd.VISIBLE_SHADOW),
)


class GraphMaterialState:
    """What was last sent for a material which gets its shader graph as text."""

    def __init__(self):
        self.sent = False
        self.hash = ""
        self.samplers = []
        # The sides of the surface whose emission the device was asked to sample.
        self.emission_sampling = ""


class AnariScene:
    def __init__(self, device, image_manager):
        self.device = device
        self.image_manager = image_manager
        # `sd.ExportCache` of the scene which is exported.
        self.scene_cache = None

        log.trace("scene: world and renderer")
        self.world = device.new("world")
        self.world.commit()
        self.renderer = device.new("renderer", device.renderer_subtype)
        self.renderer.commit()
        self.camera = None
        self.camera_subtype = ""

        has = device.has_parameter
        self.material_subtype = ("physicallyBased"
                                 if device.has_subtype("material", "physicallyBased") else "matte")

        # Devices which evaluate shader graphs get them as text, see `graph_source.py`.
        self.graph_format = ""
        if device.use_graph_materials:
            for name in FORMATS:
                if device.has_subtype("material", name):
                    self.graph_format = name
                    break
        # For debugging the export: force a format, also on a device which does not take it.
        env_format = os.environ.get("ANARI_RENDER_GRAPH_FORMAT")
        if env_format is not None and (env_format in FORMATS or not env_format):
            self.graph_format = env_format

        # Not in the ANARI standard: devices which have the flags declare the parameters.
        self.instance_visibility = has("instance", "transform", "visibility.camera", "BOOL")
        self.instance_object_random = has("instance", "transform", "objectRandom", "FLOAT32")
        self.light_visibility = has("light", "point", "visibility.glossy", "BOOL")
        self.background_image = device.has_extension("ANARI_KHR_RENDERER_BACKGROUND_IMAGE")
        # More attributes than the four of ANARI, for materials which are exported as graph.
        num_slots = 4
        while num_slots < MAX_SLOTS and has("geometry", "triangle",
                                            "vertex.attribute{:d}".format(num_slots), "ARRAY1D"):
            num_slots += 1
        self.slots = ShaderSlots(num_slots)
        self.light_max_bounce = has("light", "point", "maxBounce", "INT32")
        self.light_cast_shadow = has("light", "point", "castShadow", "BOOL")
        # The device takes what the shader of a light does to its emission over the distance.
        self.light_falloff = has("light", "point", "falloff.distance", "ARRAY1D")
        # A path tracer without light sampling of emitting surfaces only finds a lamp by chance.
        # A device which can sample one with lights of its own says so with this parameter.
        self.emission_sampling = has("material", self.material_subtype, "emissionSampling",
                                     "STRING")
        self.emission_sampling_graph = bool(self.graph_format) and has(
            "material", self.graph_format, "emissionSampling", "STRING")
        # For measuring what it does: leave the emission to the surfaces.
        if os.environ.get("ANARI_RENDER_NO_EMISSION_SAMPLING"):
            self.emission_sampling = self.emission_sampling_graph = False
        self.light_world_graphs = self.graph_format == FORMAT_CYCLES_XML and (
            device.has_extension("CYCLES_SHADER_XML") or
            device.has_extension("ANARI_CYCLES_SHADER_XML"))
        log.trace("scene: material graphs {!r}, lights and world {:d}, emission sampling {:d} "
                  "(graphs {:d})".format(self.graph_format, self.light_world_graphs,
                                         self.emission_sampling, self.emission_sampling_graph))

        self.images = ImageCache(device, image_manager)

        # Shader -> material, subtype and graph.
        self.materials = {}
        self.material_graphs = {}
        self.material_subtypes = {}
        # Shaders whose material object was replaced in this update.
        self.recreated_materials = set()
        # Graphs which were written, by shader; states of what was sent.
        self.graph_sources = {}
        self.graph_attempted = {}
        self.graph_states = {}
        # Hash of the graph text the device could not evaluate, these shaders are flattened.
        self.rejected_graphs = {}
        # Light and world shaders which can have an entry in `graph_sources`.
        self.light_world_shaders = set()
        self.background_samplers = []
        # Shaders whose base color, emission or mix factor is baked: shader -> `bake.Link`.
        self.baked = {}
        self.calibrated = {}
        self.rebake_shaders = set()
        # Size of a texel of baked images in the scene.
        self.bake_texel_size = 0.0

        # What the meshes with true displacement were displaced with, by key.
        self.displaced = {}
        self.geometries = {}
        self.exported_slots_versions = {}
        self.exported_geometry_versions = {}

        self.lights = []
        self.light_instances = []
        self.background_light = None
        self.background_sun_light = None
        # Objects (keys) which were exported as quad lights instead of geometry.
        self.light_cards = set()
        # Objects which cast no shadows and have a light inside (the globe of a lamp).
        self.light_shell_objects = set()
        self.light_shell_shaders = set()
        self.light_shell_lights = set()
        # Instances of volumes, and the array of all instances.
        self.instances = []
        self.instance_array = None

        # Renderer background and ambient light.
        self.background_color = (0.0, 0.0, 0.0, 0.0)
        self.ambient_radiance = np.zeros(3)
        # The world as camera rays see it, where that is not what lights the scene.
        self.backdrop = None
        self.backdrop_modified = False
        self.backdrop_final = False

        # Change tracking.
        self.full_update = True
        self.modified_shaders = set()
        self.object_states = {}
        self.light_states = {}
        self.background_state = None
        self.background_graph = None
        self.renderer_state = None

        self.camera_state = None
        self.camera_data = sd.Camera()
        self.camera_modified = True
        self.frame_window = None
        self.frame_extent = (-1.0, -1.0, 1.0, 1.0)
        self.frame_objects_set = False

        # The default surface of Cycles is a diffuse BSDF.
        params = AnariPrincipled()
        params.has_bsdf = True
        params.is_diffuse = True
        subtype = self.material_subtype_for(params)
        self.default_material = device.new("material", subtype)
        AnariMaterialBuilder(device, None, self.slots, self.images).set_material(
            self.default_material, subtype, params)

    def release(self):
        for item in self.geometries.values():
            item.release()
        self.geometries.clear()
        for material in self.materials.values():
            material.release()
        self.materials.clear()
        lights.release_lights(self)
        for instance in self.instances:
            instance.release()
        self.instances.clear()
        for obj in (self.instance_array, self.background_light, self.background_sun_light,
                    self.default_material,
                    self.camera, self.renderer, self.world):
            if obj is not None:
                obj.release()
        self.images.release()

    # -----------------------------------------------------------------------------------------
    # Update.

    def update(self, scene):
        """Synchronize the ANARI objects with the `SceneData`."""
        start_time = time.perf_counter()
        self.scene_cache = scene.cache
        self._prepare(scene)

        # Bounds, averages over surfaces and baking work on the displaced meshes, as in Cycles.
        displaced = displace.update(self, scene)
        if displaced:
            self.objects_modified = True

        builder = self.new_builder(scene)
        builder.set_surface_attribute(
            lambda shader, attribute: bake.surface_attribute(self, scene, shader, attribute))

        if (self.full_update or self.objects_modified or self.lights_modified) and \
                self.update_light_shells(scene):
            self.lights_modified = True
            self.objects_modified = True

        log.trace("update: materials")
        # Materials first, they assign the attribute slots used by the geometry export.
        self.sync_materials(scene, builder)
        self.update_graph_images(scene)

        # The shaders whose attributes are in other slots than the geometry was exported with.
        self.slots.finish()
        slots_changed = set()
        for shader in scene.shaders:
            version = self.slots.get(shader).version
            exported = self.exported_slots_versions.setdefault(shader, version)
            if exported != version:
                self.exported_slots_versions[shader] = version
                slots_changed.add(shader)

        # Texel size of baked images, from the size of the scene.
        if self.baked:
            bounds = scene_bounds(scene)
            self.bake_texel_size = (float(np.linalg.norm(bounds[1] - bounds[0])) /
                                    bake.SCENE_TEXELS) if bounds is not None else 0.0

        log.trace("update: geometry")
        geometry_changed = False
        for key, geom in scene.geometries.items():
            if geom.kind == "light":
                continue
            item = self.geometries.get(key)
            # Rebuild surfaces when one of their materials was recreated, wants other attributes
            # or is baked again.
            need_export = (key in displaced or item is None or self.exported_geometry_versions.get(key) != geom.version
                           or self.full_update)
            for shader in geom.used_shaders:
                if (shader in self.recreated_materials or shader in self.rebake_shaders or
                        shader in slots_changed or
                        (shader in self.modified_shaders and shader not in self.materials)):
                    need_export = True
            if need_export:
                if item is None:
                    item = self.geometries[key] = geometry.GeometryData()
                try:
                    geometry.sync_geometry(self, scene, geom, item)
                except Exception:
                    log.exception("geometry {:s} could not be exported".format(geom.name))
                    item.release()
                self.exported_geometry_versions[key] = geom.version
                geometry_changed = True

        for key in [key for key in self.geometries if key not in scene.geometries]:
            self.geometries.pop(key).release()
            self.exported_geometry_versions.pop(key, None)
            geometry_changed = True

        log.trace("update: lights")
        world_lights_changed = False
        light_card_modified = False
        if not self.full_update and not self.objects_modified and self.modified_shaders:
            # The emission of a light card is the one of its material. The objects are the ones
            # of the last update here, otherwise the lights are exported again anyway.
            for obj in scene.objects:
                if obj.key in self.light_cards:
                    light_card_modified |= any(shader in self.modified_shaders
                                               for shader in obj.geometry.used_shaders)
        if self.full_update or self.lights_modified or self.objects_modified or \
                light_card_modified:
            lights.sync_lights(self, scene, builder)
            world_lights_changed = True

        background_shader = scene.background.shader
        background_graph = background_shader.graph if background_shader else None
        background_state = scene.background.state() + (scene.is_final,)
        if (self.full_update or background_state != self.background_state or
                background_graph is not self.background_graph or
                background_shader in self.modified_shaders):
            log.trace("update: background")
            try:
                world.sync_background(self, scene, builder)
            except Exception:
                log.exception("the world could not be exported")
            self.background_state = background_state
            self.background_graph = background_graph
            world_lights_changed = True
            self.renderer_modified = True

        if self.full_update or self.renderer_modified:
            log.trace("update: renderer")
            self.sync_renderer(scene)

        if self.full_update or self.objects_modified or geometry_changed or world_lights_changed:
            log.trace("update: instances")
            self.sync_instances(scene)
            log.trace("update: world")
            self.commit_world()

        log.trace("update: camera")
        self.sync_camera(scene)

        self.images.garbage_collect()
        log.trace("update: done in {:.1f} ms".format((time.perf_counter() - start_time) * 1000.0))

        self.full_update = False
        self.modified_shaders = set()
        self.rebake_shaders = set()
        scene.modified_shaders.clear()
        scene.modified_geometry.clear()
        self.device.drain()

    def new_builder(self, scene):
        return AnariMaterialBuilder(self.device, scene, self.slots, self.images)

    def _prepare(self, scene):
        """Find out what changed since the last update."""
        object_states = {}
        light_states = {}
        for obj in scene.objects:
            state = obj.state()
            if obj.geometry.kind == "light":
                light_states[obj.key] = (state, obj.geometry.version)
            else:
                object_states[obj.key] = state
        # Lights count as objects: they decide which objects are left out.
        self.objects_modified = (object_states != self.object_states or
                                 light_states != self.light_states)
        self.lights_modified = light_states != self.light_states
        self.object_states = object_states
        self.light_states = light_states

        self.modified_shaders = set(scene.modified_shaders)
        for shader in self.modified_shaders:
            # The attributes of the shader get their slots again.
            self.slots.restart(shader)

        if self.graph_format:
            self.export_graph_sources(scene)
        bake.prepare(self, scene)
        # Lights are exported again when the graph of their shader changed.
        light_shaders = {obj.geometry.light_shader for obj in scene.objects
                         if obj.geometry.kind == "light"}
        if not self.modified_shaders.isdisjoint(light_shaders):
            self.lights_modified = True

        renderer_state = (repr(scene.integrator), repr(scene.film), scene.background.state())
        self.renderer_modified = renderer_state != self.renderer_state
        self.renderer_state = renderer_state

    # -----------------------------------------------------------------------------------------
    # Materials.

    def material_for_shader(self, shader):
        return self.materials.get(shader, self.default_material)

    def material_subtype_for(self, params):
        if (params.is_diffuse and not params.has_emission and not params.has_normal_map and
                self.device.has_subtype("material", "matte")):
            return "matte"
        return self.material_subtype

    @staticmethod
    def find_surface_shaders(scene):
        """Only shaders of surfaces become materials; lights and the world are exported apart."""
        shaders = set()
        for geom in scene.geometries.values():
            if geom.kind != "light":
                shaders.update(shader for shader in geom.used_shaders if shader is not None)
        return shaders

    def _write_graph(self, shader, is_surface):
        if self.graph_format == FORMAT_CYCLES_XML:
            from . import graph_xml
            return graph_xml.write(shader, self.slots.get(shader), is_surface)
        if self.graph_format == FORMAT_RDLA:
            from . import graph_rdla
            return graph_rdla.write(shader, self.slots.get(shader))
        if self.graph_format == FORMAT_MATERIALX:
            from . import graph_materialx
            return graph_materialx.write(shader, slots=self.slots.get(shader))
        return None

    def export_graph_sources(self, scene):
        surface_shaders = self.find_surface_shaders(scene)

        # Shaders of lights and of the world, for devices which take them as graphs too.
        self.light_world_shaders = set()
        if self.light_world_graphs:
            for geom in scene.geometries.values():
                if geom.kind == "light":
                    shader = geom.light_shader
                    if shader is not None and shader is not scene.default_light:
                        self.light_world_shaders.add(shader)
            if scene.background.shader is not None:
                self.light_world_shaders.add(scene.background.shader)

        for shader in scene.shaders:
            is_surface = shader in surface_shaders
            if not is_surface and shader not in self.light_world_shaders:
                continue
            if shader.graph is None or (self.graph_attempted.get(shader) is shader.graph and
                                        shader not in self.modified_shaders):
                # Still the graph the text was written from.
                continue
            start_time = time.perf_counter()
            source = None
            try:
                source = self._write_graph(shader, is_surface)
            except Exception:
                log.exception("shader graph {:s}: the export failed".format(shader.name))
            self.graph_attempted[shader] = shader.graph
            log.trace("graph {:s}: {:s}, {:d} bytes, {:d} images, {:.3f} ms".format(
                shader.name, "exported" if source else "flattened",
                len(source.text) if source else 0, len(source.images) if source else 0,
                (time.perf_counter() - start_time) * 1000.0))
            if source is None:
                self.graph_sources.pop(shader, None)
                continue
            for note in source.notes:
                log.trace("graph {:s}: {:s}".format(shader.name, note))
            source.graph = shader.graph
            # For debugging the export: write the text of every graph to a directory.
            dump_directory = os.environ.get("ANARI_RENDER_GRAPH_DUMP")
            if dump_directory:
                path = os.path.join(dump_directory, shader.name + "." + self.graph_format)
                try:
                    with open(path, "w", encoding="utf-8") as file:
                        file.write(source.text)
                except OSError as ex:
                    log.error(str(ex))
            self.graph_sources[shader] = source

    def graph_source_for(self, shader):
        source = self.graph_sources.get(shader)
        if source is None or source.graph is not shader.graph:
            return None
        return source

    def set_graph_material(self, material, shader, source):
        state = self.graph_states.setdefault(shader, GraphMaterialState())
        samplers = [self.images.get_sampler(image.node) for image in source.images]

        # The sides of the surface which lights of the device sample, when the text has what that
        # takes.
        use_sampling = self.emission_sampling_graph and bool(source.sampled_material_name)
        emission_sampling = shader.emission_sampling if use_sampling else "none"

        # An unchanged text is not sent again: the device would rebuild and recompile the shader.
        text_hash = source.hash
        text_changed = not state.sent or state.hash != text_hash
        if not text_changed and samplers == state.samplers and \
                emission_sampling == state.emission_sampling:
            return

        if text_changed:
            material.unset_all()
            material.set("source", "STRING", source.text)
            if source.material_name:
                material.set("materialName", "STRING", source.material_name)
            if source.format == FORMAT_MATERIALX:
                material.set("sourceType", "STRING", "documentInline")
            if use_sampling:
                material.set("sampledMaterialName", "STRING", source.sampled_material_name)
                material.set("emissionColor", "FLOAT32_VEC3", source.emission_color)
                if source.emission_map:
                    material.set("emissionMap", "STRING", source.emission_map)
        if (text_changed or emission_sampling != state.emission_sampling) and \
                self.emission_sampling_graph:
            material.set("emissionSampling", "STRING", emission_sampling)
        for i, sampler in enumerate(samplers):
            if not text_changed and sampler is state.samplers[i]:
                continue
            if sampler is not None:
                material.set_object(source.images[i].parameter, sampler)
            else:
                material.unset(source.images[i].parameter)
        material.commit()
        log.trace("graph material {:s}: {:s}, emission sampling {:s}".format(
            shader.name, "text" if text_changed else "images", emission_sampling))

        state.sent = True
        state.hash = text_hash
        state.samplers = samplers
        state.emission_sampling = emission_sampling

    def update_graph_images(self, scene):
        # Images change without their shader being modified. This also keeps the samplers of all
        # graph materials in the image cache, which only keeps what was used since the last update.
        for shader in list(self.graph_states):
            source = self.graph_source_for(shader)
            material = self.materials.get(shader)
            if source is not None and material is not None:
                self.set_graph_material(material, shader, source)

        # The same for the images of the world shader.
        if self.light_world_graphs and self.background_samplers:
            shader = scene.background.shader
            source = self.graph_source_for(shader) if shader is not None else None
            samplers = []
            if source is not None:
                samplers = [self.images.get_sampler(image.node) for image in source.images]
            if samplers != self.background_samplers:
                self.renderer_modified = True

    def set_graph_source(self, obj, parameter, source):
        # The device compares the text and the images with what it has: setting them again does
        # not rebuild the shader.
        obj.set(parameter, "STRING", source.text)
        for image in source.images:
            sampler = self.images.get_sampler(image.node)
            if sampler is not None:
                obj.set_object(image.parameter, sampler)

    def _flattened(self, scene, builder, shader):
        if shader in self.baked:
            # The baked value is in the vertex colors of the meshes, see `bake.vertex_colors`.
            # Meshes of large triangles have their own materials with baked images.
            baked = AnariValue()
            baked.type = AnariValue.ATTRIBUTE
            baked.attribute = "color"
            params = bake.baked_material(self, builder, shader, baked)
        else:
            params = builder.evaluate_surface(shader)
            if shader in self.calibrated:
                bake.calibrate_base_color(self, scene, builder, shader, params)
            lights.average_surface_emission(scene, builder, shader, params)
        if shader in self.light_shell_shaders:
            # The globe of a lamp, see `update_light_shells`: what the camera sees of it stays
            # the same with half of it there and twice the emission.
            params.opacity.apply_linear((LIGHT_SHELL_OPACITY,) * 4, (0.0,) * 4)
            gain = 1.0 / LIGHT_SHELL_OPACITY
            params.emissive.apply_linear((gain, gain, gain, 1.0), (0.0,) * 4)
        return params

    def sync_materials(self, scene, builder):
        self.recreated_materials = set()
        current = self.find_surface_shaders(scene)

        for shader in scene.shaders:
            if shader not in current:
                continue
            is_new = shader not in self.materials
            graph_changed = not is_new and self.material_graphs.get(shader) is not shader.graph
            if not (self.full_update or is_new or graph_changed or
                    shader in self.modified_shaders):
                continue
            try:
                self._sync_material(scene, builder, shader, is_new)
            except Exception:
                log.exception("material {:s} could not be exported".format(shader.name))
                material = self.materials.pop(shader, None)
                if material is not None:
                    material.release()
                    self.recreated_materials.add(shader)
                self.graph_states.pop(shader, None)

        for shader in [shader for shader in self.materials if shader not in current]:
            self.materials.pop(shader).release()
            for table in (self.material_graphs, self.material_subtypes, self.graph_states,
                          self.rejected_graphs, self.exported_slots_versions,
                          self.graph_attempted):
                table.pop(shader, None)
            self.slots.forget(shader)
        for shader in list(self.graph_sources):
            if shader not in current and shader not in self.light_world_shaders:
                del self.graph_sources[shader]
                self.graph_attempted.pop(shader, None)

    def _sync_material(self, scene, builder, shader, is_new):
        # The shader graph as text when the device takes it, otherwise the flattened material.
        source = self.graph_source_for(shader)
        if source is not None and self.rejected_graphs.get(shader) == source.hash:
            source = None
        params = None
        if source is not None:
            subtype = source.format
        else:
            params = self._flattened(scene, builder, shader)
            subtype = self.material_subtype_for(params)

        material = self.materials.get(shader)
        if material is not None and self.material_subtypes.get(shader) != subtype:
            # The subtype of an ANARI object can't change, replace the material.
            material.release()
            material = None
            self.recreated_materials.add(shader)
        if material is None:
            material = self.device.new("material", subtype)
            self.graph_states.pop(shader, None)
            self.materials[shader] = material
        if source is not None:
            self.set_graph_material(material, shader, source)
            # A device which can't evaluate the text says so in the `valid` property of the
            # material (devices without the property leave the value alone). The flattened
            # material is closer to the shader than whatever the device shows instead. The text
            # is remembered, so that it is not tried again until it changes.
            if material.get_property("valid", "BOOL") is False:
                log.trace("graph {:s}: rejected by the device, flattened".format(shader.name))
                self.rejected_graphs[shader] = source.hash
                source = None
                material.release()
                if not is_new:
                    self.recreated_materials.add(shader)
                params = builder.evaluate_surface(shader)
                subtype = self.material_subtype_for(params)
                material = self.device.new("material", subtype)
                self.materials[shader] = material
        if source is None:
            log.trace("flattened material {:s}: {:s}".format(shader.name, subtype))
            builder.set_material(material, subtype, params)
            if self.emission_sampling and params.has_emission and \
                    subtype == self.material_subtype:
                # The device samples the emission with lights of its own.
                material.set("emissionSampling", "STRING", shader.emission_sampling)
                material.commit()
            self.graph_states.pop(shader, None)

        self.material_graphs[shader] = shader.graph
        self.material_subtypes[shader] = subtype

    # -----------------------------------------------------------------------------------------
    # Instances.

    def update_light_shells(self, scene):
        """Globes of lamps on devices without ray visibility.

        An object which casts no shadows is left out on devices without ray visibility, as it
        would shadow the scene. That is wrong for the globe of a lamp: it is what one sees of the
        lamp. With the light inside it has to let the light out as well. It stays with half of
        its opacity, which lets half of the light through, and the light is made twice as strong:
        every path from the light crosses the globe once, so the scene gets the light it gets in
        Cycles, and the camera sees the globe with the emission it has there (twice the emission
        on half of the samples). Only for small objects, and for shaders which nothing else uses.
        Returns whether anything changed.
        """
        shell_objects = set()
        shell_shaders = set()
        shell_lights = set()

        if not self.instance_visibility:
            light_objects = [obj for obj in scene.objects if obj.geometry.kind == "light"]
            bounds = scene_bounds(scene)
            size = float((bounds[1] - bounds[0]).max()) if bounds is not None else 0.0

            # The candidates with their lights, and the shaders which other objects use.
            candidates = []
            other_shaders = set()
            for obj in scene.objects:
                geom = obj.geometry
                if geom.kind == "light":
                    continue
                inside = []
                hidden = ~obj.visibility & (sd.VISIBLE_CAMERA | sd.VISIBLE_SHADOW)
                if hidden == sd.VISIBLE_SHADOW and geom.kind == "mesh" and obj.bounds is not None:
                    if float((obj.bounds[1] - obj.bounds[0]).max()) < 0.12 * size:
                        inside = [light for light in light_objects
                                  if inside_bounds(light.tfm[:, 3], obj.bounds)]
                if inside:
                    candidates.append((obj, inside))
                else:
                    other_shaders.update(geom.used_shaders)

            for obj, inside in candidates:
                if not other_shaders.isdisjoint(obj.geometry.used_shaders):
                    continue
                shell_objects.add(obj.key)
                shell_shaders.update(obj.geometry.used_shaders)
                shell_lights.update(light.key for light in inside)
                log.trace("object {:s}: casts no shadows around {:d} lights, kept half "
                          "transparent".format(obj.name, len(inside)))

        # Materials of shaders which became or stopped being the one of a globe.
        self.modified_shaders.update(
            shader for shader in shell_shaders ^ self.light_shell_shaders if shader is not None)

        changed = (shell_objects != self.light_shell_objects or
                   shell_shaders != self.light_shell_shaders or
                   shell_lights != self.light_shell_lights)
        self.light_shell_objects = shell_objects
        self.light_shell_shaders = shell_shaders
        self.light_shell_lights = shell_lights
        return changed

    def _left_out(self, obj, light_positions, scene_size):
        """Whether an object is left out on a device without ray visibility.

        Such devices have an object in all rays or in none. An object which is hidden from the
        camera would show up in the image, and one which casts no shadow would shadow the scene:
        windows and blinds are set up like that to let the light in. Leaving such objects out is
        the smaller error, unless they light the scene. Small emissive ones were exported as
        lights.
        """
        hidden = ~obj.visibility & (sd.VISIBLE_CAMERA | sd.VISIBLE_SHADOW)
        if not hidden:
            return False
        if obj.key in self.light_cards:
            return True
        # An object which emits may be larger: it is a lamp, not a window pane.
        emissive = any(shader is not None and shader.emission_sampling != "none"
                       for shader in obj.geometry.used_shaders)
        if not hidden & sd.VISIBLE_SHADOW:
            return not emissive
        # Also when it emits: the light it keeps out is usually more than its own. Unless it is
        # small and has no light inside, like the globe of a lamp which glows by itself: the
        # shadow it casts then is the one of any small object, and without it the lamp has
        # neither its globe nor its light.
        bounds = obj.bounds
        size = float((bounds[1] - bounds[0]).max()) if bounds is not None else 0.0
        keep = (not hidden & sd.VISIBLE_CAMERA and bounds is not None and
                size < (0.12 if emissive else 0.04) * scene_size)
        if keep and obj.key not in self.light_shell_objects:
            keep = not any(inside_bounds(position, bounds) for position in light_positions)
        log.trace("object {:s}: casts no shadows in Cycles, {:s} (size {:g} of a scene of {:g}"
                  "{:s})".format(obj.name, "kept" if keep else "left out", size, scene_size,
                                 ", emits" if emissive else ""))
        return not keep

    def sync_instances(self, scene):
        for instance in self.instances:
            instance.release()
        self.instances = []

        # For objects which cast no shadows on devices without ray visibility: where the lights
        # are, and how large the scene is.
        light_positions = []
        scene_size = 0.0
        if not self.instance_visibility:
            lo, hi = None, None
            for obj in scene.objects:
                bounds = obj.bounds
                if obj.geometry.kind == "light":
                    light_positions.append(obj.tfm[:, 3])
                elif bounds is None:
                    continue
                elif obj.key in self.light_cards:
                    light_positions.append((bounds[0] + bounds[1]) * 0.5)
                else:
                    lo = bounds[0] if lo is None else np.minimum(lo, bounds[0])
                    hi = bounds[1] if hi is None else np.maximum(hi, bounds[1])
            scene_size = float((hi - lo).max()) if lo is not None else 0.0

        # All instances of geometry in one array, volumes are objects of their own.
        groups = []
        counts = []
        members = []
        for obj in scene.objects:
            geom = obj.geometry
            if geom.kind == "light":
                continue
            item = self.geometries.get(geom.key)
            if item is None or not obj.visibility & sd.VISIBLE_ALL:
                continue
            if not self.instance_visibility and \
                    self._left_out(obj, light_positions, scene_size):
                continue
            if item.volume_group is not None:
                try:
                    for tfm in obj.tfms:
                        instance = self.device.new("instance", "transform")
                        self.instances.append(instance)
                        instance.set_object("group", item.volume_group)
                        tfm = sd.transform_multiply(tfm, item.volume_transform)
                        instance.set("transform", "FLOAT32_MAT4", sd.transform_to_mat4(tfm))
                        instance.set("id", "UINT32", obj.pass_id & 0xffffffff)
                        instance.commit()
                except Exception:
                    log.exception("object {:s} could not be exported".format(obj.name))
            if item.group is not None:
                groups.append(item.group)
                counts.append(obj.count)
                members.append(obj)

        old_array, self.instance_array = self.instance_array, None
        if members:
            def repeat(values, dtype):
                return np.repeat(np.array(values, dtype=dtype), counts, axis=0)

            # Object pass index, read back through the instance ID frame channel.
            parameters = [("id", "UINT32",
                           repeat([obj.pass_id & 0xffffffff for obj in members], np.uint32))]
            # The outputs of the Object Info node, for devices which evaluate shader graphs: the
            # color of the object as the uniform `color` attribute of the instance, and the
            # kernel's random number of the object. The other devices have no use for them, and
            # `color` is also the attribute which carries baked base colors on the geometry.
            if self.instance_object_random:
                parameters.append(("color", "FLOAT32_VEC4", repeat(
                    [tuple(obj.color) + (obj.alpha,) for obj in members], np.float32)))
                random = np.concatenate([obj.random_ids for obj in members])
                parameters.append(("objectRandom", "FLOAT32",
                                   (random / 0xffffffff).astype(np.float32)))
            # Ray visibility of the object, for devices which have it: scenes light rooms through
            # emissive planes which are invisible to camera and shadow rays.
            if self.instance_visibility:
                for name, flag in VISIBILITY_FLAGS:
                    parameters.append(("visibility." + name, "BOOL", repeat(
                        [bool(obj.visibility & flag) for obj in members], np.bool_)))
            transforms = np.concatenate([sd.transforms_to_mat4(obj.tfms) for obj in members])
            self.instance_array = self.device.new_instance_array(
                groups, repeat(np.arange(len(groups)), np.uint32), transforms, parameters,
                self.instances + self.light_instances)
        if old_array is not None:
            old_array.release()

    def commit_world(self):
        others = self.instances + self.light_instances
        if self.instance_array is not None:
            self.world.set_object("instance", self.instance_array)
        elif others:
            self.world.set_array1d("instance", "INSTANCE", others)
        else:
            self.world.unset("instance")
        all_lights = list(self.lights)
        all_lights.extend(light for light in (self.background_light, self.background_sun_light)
                          if light is not None)
        if all_lights:
            self.world.set_array1d("light", "LIGHT", all_lights)
        else:
            self.world.unset("light")
        self.world.commit()

    # -----------------------------------------------------------------------------------------
    # Renderer.

    def sync_renderer(self, scene):
        device = self.device
        renderer = self.renderer
        integrator = scene.integrator

        if self.backdrop is None:
            renderer.set("background", "FLOAT32_VEC4", self.background_color)
        else:
            # The background is an image for the camera of the frame, see `update_frame`.
            self.backdrop_modified = True

        if self.light_world_graphs:
            # The world shader as a graph, which replaces the background color and the hdri light.
            shader = scene.background.shader
            source = self.graph_source_for(shader) if shader is not None else None
            self.background_samplers = []
            # The ray visibility of the world: one which only the camera sees is a backdrop.
            # Camera rays are decided by the alpha of the background color.
            for name, flag in VISIBILITY_FLAGS[1:5]:
                renderer.set("backgroundVisibility." + name, "BOOL",
                             bool(scene.background.visibility & flag))
            if source is not None:
                self.set_graph_source(renderer, "backgroundSource", source)
                self.background_samplers = [self.images.get_sampler(image.node)
                                            for image in source.images]
            else:
                renderer.unset("backgroundSource")

        ambient = float(self.ambient_radiance.max())
        color = self.ambient_radiance / ambient if ambient > 0.0 else np.ones(3)
        renderer.set("ambientRadiance", "FLOAT32", ambient)
        renderer.set("ambientColor", "FLOAT32_VEC3", color)
        renderer.set("pixelSamples", "INT32", 1)
        renderer.set("maxRayDepth", "INT32", max(integrator.max_bounce, 1))

        # The denoiser of the device itself is off unless the user asks for it: the denoising
        # settings of the render are applied on this side. barney does not list the parameter of
        # its renderer.
        # The capture device of Vela describes the scene it mirrors, not the back-end it renders
        # with: it keeps every parameter and passes it on, and a back-end ignores what it does
        # not know. The settings of the renderer are sent to it without asking.
        capture = device.name == "vsr"

        def has(name, data_type):
            return capture or device.has_parameter("renderer", device.renderer_subtype, name,
                                                   data_type)

        if device.name == "barney" or has("denoise", "BOOL"):
            renderer.set("denoise", "BOOL", device.use_device_denoiser)
        if device.name == "cycles":
            self.sync_renderer_cycles(scene)
        elif device.name == "visrtx":
            # The default filter accumulates tone mapped samples, which darkens everything lit by
            # small bright sources: a room lit through an emissive plane renders at a third.
            renderer.set("fireflyFilterMode", "STRING", "none")

        if device.name != "cycles":
            # The limits of the path length per kind of bounce and the clamping decide how bright
            # an interior is, and they are not in the ANARI standard. A device which has them
            # declares the parameters, with the names of the Cycles device.
            # Fast GI replaces the bounces after its limit by ambient occlusion of the world: in
            # an interior that is no light at all. The nearest a device without it can do is to
            # end the paths there. Transmission bounces and the first glossy bounce are not
            # counted.
            max_diffuse = integrator.max_diffuse_bounce
            max_glossy = integrator.max_glossy_bounce
            if integrator.ao_bounces > 0:
                max_diffuse = min(max_diffuse, integrator.ao_bounces - 1)
                max_glossy = min(max_glossy, integrator.ao_bounces)
            for name, value in (
                    ("maxBounce", integrator.max_bounce),
                    ("maxDiffuseBounce", max_diffuse),
                    ("maxGlossyBounce", max_glossy),
                    ("maxTransmissionBounce", integrator.max_transmission_bounce),
                    ("maxVolumeBounce", integrator.max_volume_bounce),
                    ("maxTransparencyBounce", integrator.transparent_max_bounce)):
                if has(name, "INT32"):
                    renderer.set(name, "INT32", value)
            for name, value in (("clampDirect", integrator.sample_clamp_direct),
                                ("clampIndirect", integrator.sample_clamp_indirect)):
                if has(name, "FLOAT32"):
                    renderer.set(name, "FLOAT32", value)

        renderer.commit()

    def sync_renderer_cycles(self, scene):
        """The Cycles ANARI device exposes most of the integrator settings, pass them so it
        renders the same as Cycles itself. Sampling, denoising, exposure and resolution scaling
        are handled on this side."""
        renderer = self.renderer
        integrator = scene.integrator
        for name, value in (
                ("denoise", self.device.use_device_denoiser),
                ("adaptiveSampling", False),
                ("interactiveScaling", False),
                ("lightTree", integrator.use_light_tree),
                ("causticsReflective", integrator.caustics_reflective),
                ("causticsRefractive", integrator.caustics_refractive)):
            renderer.set(name, "BOOL", value)
        for name, value in (
                ("maxBounce", integrator.max_bounce),
                ("maxDiffuseBounce", integrator.max_diffuse_bounce),
                ("maxGlossyBounce", integrator.max_glossy_bounce),
                ("maxTransmissionBounce", integrator.max_transmission_bounce),
                ("maxVolumeBounce", integrator.max_volume_bounce),
                ("maxTransparencyBounce", integrator.transparent_max_bounce),
                ("aoBounces", integrator.ao_bounces)):
            renderer.set(name, "INT32", value)
        for name, value in (
                ("clampDirect", integrator.sample_clamp_direct),
                ("clampIndirect", integrator.sample_clamp_indirect),
                ("lightSamplingThreshold", integrator.light_sampling_threshold),
                ("filterGlossy", integrator.filter_glossy),
                ("aoFactor", integrator.ao_factor),
                ("aoDistance", integrator.ao_distance)):
            renderer.set(name, "FLOAT32", value)
        renderer.set("pixelFilter", "STRING", scene.film.filter_type)
        renderer.set("pixelFilterWidth", "FLOAT32", scene.film.filter_width)

    # -----------------------------------------------------------------------------------------
    # Camera.

    def sync_camera(self, scene):
        state = scene.camera.state()
        if state != self.camera_state:
            self.camera_state = state
            self.camera_data = scene.camera
            self.camera_modified = True

    def camera_axes(self):
        """Position, direction, up and right vectors of the camera in world space."""
        matrix = self.camera_data.matrix
        direction = sd.normalize(matrix[:, 2])
        up = sd.normalize(matrix[:, 1])
        return matrix[:, 3], direction, up, sd.normalize(np.cross(direction, up))

    def update_frame(self, frame, window):
        """Set world, renderer and camera on the frame and update the camera for the window.

        `window` is (x0, y0, x1, y1, width, height), the part of the full image in [0, 1] and the
        size in pixels. Returns whether the frame needs to be committed.
        """
        changed = False
        camera = self.camera_data
        subtype = {"orthographic": "orthographic", "panorama": "omnidirectional"}.get(
            camera.type, "perspective")

        if self.camera is None or self.camera_subtype != subtype:
            if self.camera is not None:
                self.camera.release()
            self.camera = self.device.new("camera", subtype)
            self.camera_subtype = subtype
            self.camera_modified = True
            self.frame_objects_set = False

        if not self.frame_objects_set:
            frame.set_object("world", self.world)
            frame.set_object("renderer", self.renderer)
            frame.set_object("camera", self.camera)
            self.frame_objects_set = True
            changed = True

        if self.camera_modified or window != self.frame_window:
            obj = self.camera
            # Camera space extent of the frame window.
            x0 = camera.x0 + (camera.x1 - camera.x0) * window[0]
            x1 = camera.x0 + (camera.x1 - camera.x0) * window[2]
            y0 = camera.y0 + (camera.y1 - camera.y0) * window[1]
            y1 = camera.y0 + (camera.y1 - camera.y0) * window[3]
            self.frame_extent = (x0, y0, x1, y1)

            position, direction, up, _right = self.camera_axes()
            obj.set("position", "FLOAT32_VEC3", position)
            obj.set("direction", "FLOAT32_VEC3", direction)
            obj.set("up", "FLOAT32_VEC3", up)

            if camera.type in {"perspective", "orthographic"}:
                # Symmetric frustum covering the window, the window itself is selected with the
                # image region. The frustum has the aspect ratio of the window, so that the region
                # is as wide as it is high: several devices take the aspect ratio from the size of
                # the frame instead of the camera parameter, which is the same thing then.
                aspect = max(x1 - x0, 1e-6) / max(y1 - y0, 1e-6)
                ty = max(abs(y0), abs(y1), max(abs(x0), abs(x1)) / aspect, 1e-6)
                tx = ty * aspect
                obj.set("aspect", "FLOAT32", aspect)

                if camera.type == "perspective":
                    obj.set("fovy", "FLOAT32", 2.0 * math.atan(ty))
                    if camera.aperture_radius > 0.0:
                        obj.set("apertureRadius", "FLOAT32", camera.aperture_radius)
                        obj.set("focusDistance", "FLOAT32", camera.focus_distance)
                    else:
                        obj.unset("apertureRadius")
                        obj.unset("focusDistance")
                else:
                    obj.set("height", "FLOAT32", 2.0 * ty)

                region = ((x0 / tx + 1.0) * 0.5, (y0 / ty + 1.0) * 0.5,
                          (x1 / tx + 1.0) * 0.5, (y1 / ty + 1.0) * 0.5)
                if max(abs(a - b) for a, b in zip(region, (0.0, 0.0, 1.0, 1.0))) < 1e-5:
                    obj.unset("imageRegion")
                else:
                    obj.set("imageRegion", "FLOAT32_BOX2", region)

                if camera.near_clip > 0.0:
                    obj.set("near", "FLOAT32", camera.near_clip)
                else:
                    obj.unset("near")
                if camera.far_clip < sd.FLT_MAX:
                    obj.set("far", "FLOAT32", camera.far_clip)
                else:
                    obj.unset("far")
            else:
                obj.set("imageRegion", "FLOAT32_BOX2", window[:4])
                obj.set("layout", "STRING", "equirectangular")

            obj.commit()
            self.camera_modified = False
            self.frame_window = window
            changed = True
            self.backdrop_modified = True

        if self.backdrop_modified:
            if self.backdrop is not None:
                world.update_backdrop(self, window)
                changed = True
            self.backdrop_modified = False
        return changed

    def depth_to_camera_z(self, depth):
        """Convert the distance along the ray in the depth channel to the depth of Cycles (the
        distance along the camera axis). Where nothing was hit it is the 1e10 which Cycles
        returns for the pixels of its depth pass without a value."""
        valid = np.isfinite(depth) & (depth > 0.0)
        if self.camera_data.type == "perspective":
            height, width = depth.shape
            x0, y0, x1, y1 = self.frame_extent
            x = x0 + (x1 - x0) * (np.arange(width, dtype=np.float32) + 0.5) / width
            y = y0 + (y1 - y0) * (np.arange(height, dtype=np.float32) + 0.5) / height
            # Cosine of the angle between the ray and the camera axis.
            depth = depth / np.sqrt(x[None, :] ** 2 + y[:, None] ** 2 + 1.0)
        return np.where(valid, depth, 1e10).astype(np.float32)


def inside_bounds(point, bounds):
    return bool(np.all(point >= bounds[0]) and np.all(point <= bounds[1]))


def scene_bounds(scene):
    """World space bounds of all geometry but lights, None when there is none."""
    lo, hi = None, None
    for obj in scene.objects:
        if obj.geometry.kind == "light" or obj.bounds is None:
            continue
        lo = obj.bounds[0] if lo is None else np.minimum(lo, obj.bounds[0])
        hi = obj.bounds[1] if hi is None else np.maximum(hi, obj.bounds[1])
    return None if lo is None else (lo, hi)
