# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Export of lights (port of scene.cpp)."""

from __future__ import annotations

import math

import numpy as np

from .. import log
from ..sync import data as sd
from .material import AnariMaterialBuilder, AnariPrincipled, AnariValue


def release_lights(exporter):
    for obj in exporter.lights + exporter.light_instances:
        obj.release()
    exporter.lights = []
    exporter.light_instances = []


def set_light_color(light, value, name):
    """Split the colored strength into a normalized color and a scalar intensity."""
    value = np.asarray(value, dtype=np.float64)
    scale = float(value.max())
    light.set("color", "FLOAT32_VEC3", value / scale if scale > 0.0 else np.ones(3))
    light.set(name, "FLOAT32", scale)


def add_emissive_quad(exporter, corner, edge1, edge2, radiance):
    device = exporter.device
    geometry = device.new("geometry", "triangle")
    geometry.set_array1d("vertex.position", "FLOAT32_VEC3",
                         np.array([corner, corner + edge1, corner + edge1 + edge2,
                                   corner + edge2]))
    geometry.set_array1d("primitive.index", "UINT32_VEC3", np.array([[0, 1, 2], [0, 2, 3]]))
    geometry.commit()

    material = device.new("material", exporter.material_subtype)
    params = AnariPrincipled()
    params.has_bsdf = True
    params.has_emission = True
    params.base_color = AnariValue.from_float3((0.0, 0.0, 0.0))
    params.specular = AnariValue.from_float(0.0)
    params.emissive = AnariValue.from_float3(tuple(float(x) for x in radiance))
    AnariMaterialBuilder(device, None, exporter.slots, exporter.images).set_material(
        material, exporter.material_subtype, params)

    surface = device.new("surface")
    surface.set_object("geometry", geometry)
    surface.set_object("material", material)
    surface.commit()
    group = device.new_group(surfaces=[surface])
    instance = device.new("instance", "transform")
    instance.set_object("group", group)
    instance.commit()
    for obj in (group, surface, material, geometry):
        obj.release()
    exporter.light_instances.append(instance)


def add_light(exporter, obj, light, strength, source, falloff):
    device = exporter.device
    tfm = obj.tfm
    position = tfm[:, 3]
    direction = sd.normalize(-tfm[:, 2])
    strength = np.asarray(strength, dtype=np.float64)
    soft_falloff = device.has_extension("ANARI_CYCLES_LIGHT_SOFT_FALLOFF")
    anari_light = None

    if light.type == "point":
        # Cycles evaluates point lights as `strength / (4 * pi)` radiant intensity.
        anari_light = device.new("light", "point")
        anari_light.set("position", "FLOAT32_VEC3", position)
        anari_light.set("radius", "FLOAT32", light.radius)
        if soft_falloff:
            anari_light.set("softFalloff", "BOOL", not light.is_sphere)
        # Unnormalized lights emit `strength / pi` radiance from the sphere surface.
        if light.normalize:
            intensity = strength * (0.25 / math.pi)
        elif light.radius > 0.0:
            intensity = strength * light.radius ** 2
        else:
            intensity = strength / math.pi
        set_light_color(anari_light, intensity, "intensity")
    elif light.type == "spot":
        half_angle = light.spot_angle * 0.5
        cos_half = math.cos(half_angle)
        cos_inner = cos_half + (1.0 - cos_half) * light.spot_smooth
        inner_angle = math.acos(max(min(cos_inner, 1.0), -1.0))

        supported = device.has_subtype("light", "spot")
        anari_light = device.new("light", "spot" if supported else "point")
        anari_light.set("position", "FLOAT32_VEC3", position)
        anari_light.set("radius", "FLOAT32", light.radius)
        if soft_falloff:
            anari_light.set("softFalloff", "BOOL", not light.is_sphere)
        if supported:
            anari_light.set("direction", "FLOAT32_VEC3", direction)
            anari_light.set("openingAngle", "FLOAT32", light.spot_angle)
            anari_light.set("falloffAngle", "FLOAT32", max(half_angle - inner_angle, 0.0))
        set_light_color(anari_light, strength * (0.25 / math.pi), "intensity")
    elif light.type == "sun":
        anari_light = device.new("light", "directional")
        anari_light.set("direction", "FLOAT32_VEC3", direction)
        anari_light.set("angularDiameter", "FLOAT32", light.sun_angle)
        # Sun strength is irradiance in W/m^2.
        set_light_color(anari_light, strength, "irradiance")
    elif light.type == "area":
        if light.is_portal:
            return
        edge_u = tfm[:, 0] * light.size_u
        edge_v = tfm[:, 1] * light.size_v
        if light.ellipse:
            # Approximate ellipses by a rectangle of the same area.
            scale = math.sqrt(math.pi / 4.0)
            edge_u = edge_u * scale
            edge_v = edge_v * scale
        surface_area = float(np.linalg.norm(edge_u) * np.linalg.norm(edge_v))
        if surface_area == 0.0:
            return
        # Lambertian emitter: radiance = power / (pi * area).
        radiance = strength / math.pi
        if light.normalize:
            radiance = radiance / surface_area
        # Emitting towards -Z of the light object: corner + edges with normal cross(e1, e2).
        corner = position - 0.5 * edge_u - 0.5 * edge_v
        if device.has_subtype("light", "quad"):
            anari_light = device.new("light", "quad")
            anari_light.set("position", "FLOAT32_VEC3", corner)
            anari_light.set("edge1", "FLOAT32_VEC3", edge_v)
            anari_light.set("edge2", "FLOAT32_VEC3", edge_u)
            anari_light.set("side", "STRING", "front")
            set_light_color(anari_light, radiance, "radiance")
        else:
            # Fall back to emissive geometry.
            add_emissive_quad(exporter, corner, edge_v, edge_u, radiance)

    if anari_light is None:
        return
    exporter.lights.append(anari_light)
    # Lights are hidden from the camera unless the object is visible to camera rays.
    anari_light.set("visible", "BOOL", bool(obj.visibility & sd.VISIBLE_CAMERA))
    # Which kinds of rays the light contributes to, for devices which have it: a light which
    # glossy rays don't see lights the room without showing up in the mirrors.
    if exporter.light_visibility:
        for name, flag in (("diffuse", sd.VISIBLE_DIFFUSE), ("glossy", sd.VISIBLE_GLOSSY),
                           ("transmission", sd.VISIBLE_TRANSMISSION),
                           ("volumeScatter", sd.VISIBLE_VOLUME_SCATTER)):
            anari_light.set("visibility." + name, "BOOL", bool(obj.visibility & flag))
    # Up to which bounce the light contributes: fill lights which only light what the camera sees
    # directly have 0.
    if exporter.light_max_bounce:
        anari_light.set("maxBounce", "INT32", light.max_bounces)
    if exporter.light_cast_shadow:
        anari_light.set("castShadow", "BOOL", light.cast_shadow)
    if source is not None:
        exporter.set_graph_source(anari_light, "source", source)
    if falloff is not None:
        anari_light.set_array1d("falloff.distance", "FLOAT32", falloff[0])
        anari_light.set_array1d("falloff.color", "FLOAT32_VEC3", falloff[1])
    anari_light.commit()


def light_shader_has_falloff(shader):
    """Whether the shader of a light changes the falloff of the light with the distance."""
    if shader.graph is None:
        return False
    for node in shader.graph.nodes:
        if node.type.name == "light_falloff":
            return True
        if node.type.name == "light_path":
            output = node.output("ray_length")
            if output is not None and output.links:
                return True
    return False


def _scene_points(scene):
    """Points on the surfaces of the scene (n, 3), None when there are none.

    Some of the vertices of every mesh, or the center of the bounds of other geometry. They are
    the same for all emitters, and until an object changes.
    """
    cache = getattr(scene, "cache", None)
    token = scene.objects_token() if cache is not None else None
    cached = cache.get(("scene points",), ()) if cache is not None else None
    if cached is not None and cached[0] == token:
        return cached[1]
    max_points_per_object = 256
    points = []
    for obj in scene.objects:
        geom = obj.geometry
        if geom.kind == "light" or obj.bounds is None:
            continue
        if geom.kind != "mesh" or len(geom.positions) == 0:
            points.append((obj.bounds[0] + obj.bounds[1])[None, :] * 0.5)
            continue
        step = max(len(geom.positions) // max_points_per_object, 1)
        # Of many instances some, with fewer points each.
        tfms = obj.tfms[::max(obj.count // 256, 1)]
        vertices = geom.positions[::step][::max(len(tfms) // 4, 1)]
        for tfm in tfms:
            points.append(sd.transform_points(tfm, vertices))
    points = np.concatenate(points) if points else None
    if cache is not None:
        cache.set(("scene points",), (), (token, points))
    return points


def scene_point_distances(scene, position, direction, one_sided, min_distance):
    """Distances at which an emitter illuminates the scene.

    A few of the distances from its position to the objects, evenly spread over all of them. For
    a one sided emitter over the objects in front of it, and only those further away than the
    emitter is large.
    """
    points = _scene_points(scene)
    if points is None:
        return [1.0]
    to_point = points - position
    distances = np.linalg.norm(to_point, axis=1)
    keep = distances >= min_distance
    if one_sided:
        keep &= to_point @ direction > 0.0
    distances = np.sort(distances[keep])
    if len(distances) == 0:
        return [1.0]
    num = min(len(distances), 16)
    return [float(distances[(2 * i + 1) * len(distances) // (2 * num)]) for i in range(num)]


def light_object_distances(scene, obj, light):
    """For area and spot lights the distances to the objects in front of the light."""
    if light.type == "sun":
        # Distant lights are infinitely far away.
        return [1e10]
    direction = sd.normalize(-obj.tfm[:, 2])
    return scene_point_distances(scene, obj.tfm[:, 3], direction, light.type in {"area", "spot"},
                                 0.0)


def _magnitude(value):
    """The size of a value: a constant, or the output transform of a sampler.

    Along the distances and directions only the strength changes, which scales all of it.
    """
    if value.is_constant():
        return float(np.abs(np.asarray(value.constant)[:3]).sum())
    total = float(np.abs(np.asarray(value.out_offset)[:3]).sum())
    return total + sum(float(np.abs(np.asarray(value.out_row[i])[:3]).sum()) for i in range(3))


def average_surface_emission(scene, builder, shader, params):
    """The emission of a surface whose shader fades it with the distance or direction of view.

    Like the shader of a light does (a lamp shade with a Light Falloff node, so that it does not
    burn out the ceiling next to it), or with the direction of view (a Layer Weight node, for a
    shade which is brightest seen face on): the emission is scaled to its average over the
    distances to the scene and over the hemisphere, so that the surface emits the same flux.
    """
    if not params.has_emission or shader.graph is None:
        return
    has_falloff = light_shader_has_falloff(shader)
    has_view = any(node.type.name in {"layer_weight", "fresnel"} for node in shader.graph.nodes)
    if not has_falloff and not has_view:
        return

    # Distances from the first objects which have the shader to the scene, not to the emitter
    # itself.
    distances = []
    if has_falloff:
        num_emitters = 0
        for obj in scene.objects:
            if obj.geometry.kind == "light" or obj.bounds is None or \
                    shader not in obj.geometry.used_shaders:
                continue
            lo, hi = obj.bounds
            radius = 0.5 * float(np.linalg.norm(hi - lo))
            distances.extend(scene_point_distances(scene, (lo + hi) * 0.5, np.zeros(3), False,
                                                   radius))
            num_emitters += 1
            if num_emitters >= 4:
                break
    if not distances:
        distances = [-1.0]
    # Directions of view over the hemisphere, weighted with the flux of a Lambertian emitter.
    cosines = [(i + 0.5) / 8.0 for i in range(8)] if has_view else [-1.0]

    surface_magnitude = _magnitude(params.emissive)
    if surface_magnitude <= 0.0:
        return

    # The average is one of the graph and the objects, whatever the device: hundreds of
    # evaluations of the shader which the export to the next device does not repeat.
    cache = getattr(scene, "cache", None)
    key = ("emission average", id(shader.graph), has_falloff, has_view)
    state = (scene.objects_token() if has_falloff and cache is not None else None,
             surface_magnitude)
    cached = cache.get(key, (shader.graph,)) if cache is not None else None
    if cached is not None and cached[0] == state:
        scale = cached[1]
        params.emissive.apply_linear((scale, scale, scale, 1.0), (0.0, 0.0, 0.0, 0.0))
        return

    total = 0.0
    weight_sum = 0.0
    try:
        for distance in distances:
            for cosine in cosines:
                builder.set_light_ray_length(distance)
                builder.set_view_cosine(cosine)
                faded = builder.evaluate_surface(shader)
                weight = 1.0 / max(distance ** 2, 1e-4) if distance > 0.0 else 1.0
                weight *= cosine if cosine > 0.0 else 1.0
                total += weight * (_magnitude(faded.emissive) if faded.has_emission else 0.0)
                weight_sum += weight
    finally:
        builder.set_light_ray_length(-1.0)
        builder.set_view_cosine(-1.0)

    scale = total / (weight_sum * surface_magnitude)
    if cache is not None:
        cache.set(key, (shader.graph,), (state, scale))
    log.trace("emission {:s}: scaled by {:g}, the average over {:d} distances and {:d} "
              "directions".format(shader.name, scale, len(distances), len(cosines)))
    params.emissive.apply_linear((scale, scale, scale, 1.0), (0.0, 0.0, 0.0, 0.0))


def light_shader_emission(scene, builder, obj, light, shader):
    """The constant emission of the shader of a light, None if it is not known.

    ANARI lights have a fixed inverse square falloff: a shader which makes its own falloff from
    the ray length is evaluated for the distances to the objects of the scene and averaged,
    weighted with the irradiance the objects receive. The scene then gets about the same light in
    total, distributed differently.
    """
    distances = [-1.0]
    if light_shader_has_falloff(shader):
        distances = light_object_distances(scene, obj, light)
    total = np.zeros(3)
    weight_sum = 0.0
    try:
        for distance in distances:
            builder.set_light_ray_length(distance)
            params = builder.evaluate_surface(shader)
            if params.has_emission and params.emissive.is_constant():
                weight = 1.0 / max(distance ** 2, 1e-4) if distance > 0.0 else 1.0
                total += weight * np.asarray(params.emissive.constant, dtype=np.float64)[:3]
                weight_sum += weight
    finally:
        builder.set_light_ray_length(-1.0)
    return None if weight_sum == 0.0 else total / weight_sum


def light_shader_falloff(scene, builder, obj, shader):
    """The emission of the shader of a light over the distance, for a device which takes a ramp.

    A shader which fades the light out with the ray length, or a Light Falloff node. The shader is
    evaluated from the light to the far end of the scene, more densely where the emission bends.
    Returns the largest emission, the distances and the colors relative to it; None when the
    emission does not change with the distance, or is not a constant at a distance (a texture).
    """
    # How far the scene reaches from the light.
    position = obj.tfm[:, 3]
    reach = 0.0
    for other in scene.objects:
        if other.geometry.kind == "light" or other.bounds is None:
            continue
        lo, hi = other.bounds
        far = np.maximum(np.abs(lo - position), np.abs(hi - position))
        reach = max(reach, float(np.linalg.norm(far)))
    if not reach > 0.0:
        return None

    constant = True

    def evaluate(distance):
        nonlocal constant
        builder.set_light_ray_length(distance)
        params = builder.evaluate_surface(shader)
        if not params.has_emission:
            return np.zeros(3)
        constant = constant and params.emissive.is_constant()
        return np.asarray(params.emissive.constant, dtype=np.float64)[:3].copy()

    class Sample:
        # `middle` is the emission half way to the next sample, `error` how far a line misses it.
        def __init__(self, distance, value):
            self.distance = distance
            self.value = value
            self.middle = np.zeros(3)
            self.error = 0.0

    def measure(a, b):
        a.middle = evaluate(0.5 * (a.distance + b.distance))
        a.error = float(np.abs(a.middle - 0.5 * (a.value + b.value)).max())

    num_first = 17
    num_most = 48
    try:
        samples = []
        for i in range(num_first):
            distance = reach * i / (num_first - 1)
            samples.append(Sample(distance, evaluate(distance)))
        for a, b in zip(samples, samples[1:]):
            measure(a, b)
        largest = max(max(float(s.value.max()), float(s.middle.max())) for s in samples)
        while constant and largest > 0.0 and len(samples) < num_most:
            worst = max(range(len(samples) - 1), key=lambda i: samples[i].error)
            if samples[worst].error < 0.005 * largest:
                break
            middle = Sample(0.5 * (samples[worst].distance + samples[worst + 1].distance),
                            samples[worst].middle)
            samples.insert(worst + 1, middle)
            measure(samples[worst], samples[worst + 1])
            measure(samples[worst + 1], samples[worst + 2])
            largest = max(largest, float(samples[worst].middle.max()),
                          float(samples[worst + 1].middle.max()))
    finally:
        builder.set_light_ray_length(-1.0)

    if not constant or not largest > 0.0:
        return None
    smallest = min(largest, min(float(s.value.min()) for s in samples))
    if largest - smallest < 1e-4 * largest and len(samples) == num_first:
        # The same at every distance.
        return None
    distances = np.array([s.distance for s in samples], dtype=np.float32)
    colors = np.maximum(np.array([s.value for s in samples]), 0.0) / largest
    return np.full(3, largest), distances, colors.astype(np.float32)


def sync_lights(exporter, scene, builder):
    release_lights(exporter)
    for obj in scene.objects:
        if obj.geometry.kind == "light" and obj.geometry.is_enabled:
            try:
                _sync_light(exporter, scene, builder, obj)
            except Exception:
                log.exception("light {:s} could not be exported".format(obj.name))

    exporter.light_cards = set()
    if not exporter.instance_visibility and exporter.device.has_subtype("light", "quad"):
        for obj in scene.objects:
            try:
                if add_light_card(exporter, builder, obj):
                    exporter.light_cards.add(obj.key)
            except Exception:
                log.exception("light card {:s} could not be exported".format(obj.name))


def _sync_light(exporter, scene, builder, obj):
    light = obj.geometry
    strength = np.asarray(light.strength, dtype=np.float64)

    # The node tree of the light as a graph when the device takes it, otherwise its constant
    # emission.
    shader = light.light_shader
    source = None
    falloff = None
    if shader is not None and shader is not scene.default_light:
        source = exporter.graph_source_for(shader) if exporter.light_world_graphs else None
        if source is None:
            result = None
            if exporter.light_falloff and light.type != "sun" and \
                    light_shader_has_falloff(shader):
                result = light_shader_falloff(scene, builder, obj, shader)
            if result is not None:
                # The device fades the light as the shader does.
                strength = strength * result[0]
                falloff = result[1:]
            else:
                emission = light_shader_emission(scene, builder, obj, light, shader)
                if emission is not None:
                    strength = strength * emission

    if obj.key in exporter.light_shell_lights:
        # Inside of a globe which lets half of the light through.
        from .scene import LIGHT_SHELL_OPACITY
        strength = strength * (1.0 / (1.0 - LIGHT_SHELL_OPACITY))

    log.trace("light {:s}: strength {:g} {:g} {:g}{:s}{:s}".format(
        obj.name, *strength, ", shader as graph" if source else "",
        ", falloff over {:g} in {:d} steps".format(falloff[0][-1], len(falloff[0]))
        if falloff else ""))
    if not strength.any():
        return
    if not exporter.light_visibility and not obj.visibility & sd.VISIBLE_DIFFUSE:
        # A light for reflections only. Without ray visibility on the device it would light
        # everything: leaving it out is the smaller error.
        return
    add_light(exporter, obj, light, strength, source, falloff)


def add_light_card(exporter, builder, obj):
    """Export a small emissive mesh which is hidden from camera or shadow rays as quad lights.

    Scenes are lit through emissive planes which are hidden from camera rays, shadow rays or
    both: in a window, or next to the camera. A device without ray visibility would show such a
    plane, and it would keep the sun out of the room. A quad light has the same emission and
    shadows nothing. Only for meshes of a few triangles with one constant emission.
    """
    mesh = obj.geometry
    if mesh.kind != "mesh" or not obj.visibility & sd.VISIBLE_ALL:
        return False
    if not ~obj.visibility & (sd.VISIBLE_CAMERA | sd.VISIBLE_SHADOW):
        return False
    num_triangles = mesh.num_triangles
    if not 0 < num_triangles <= 64 or len(mesh.used_shaders) != 1:
        return False
    shader = mesh.used_shaders[0]
    if shader is None or shader.emission_sampling == "none":
        return False
    params = builder.evaluate_surface(shader)
    # A textured emission is replaced by its average: the light is the same, a backdrop loses its
    # picture. Not with a textured opacity, which would cut the plane out.
    if not params.has_emission or not params.opacity.is_constant():
        return False
    emission = builder.average_value(params.emissive)
    if emission is None:
        return False
    radiance = np.maximum(np.asarray(emission, dtype=np.float64)[:3], 0.0)
    radiance = radiance * float(np.asarray(params.opacity.constant)[0])
    if not radiance.any():
        return False

    def add_quad(corner, edge1, edge2, value):
        if np.linalg.norm(np.cross(edge1, edge2)) == 0.0:
            return
        light = exporter.device.new("light", "quad")
        exporter.lights.append(light)
        light.set("position", "FLOAT32_VEC3", corner)
        light.set("edge1", "FLOAT32_VEC3", edge1)
        light.set("edge2", "FLOAT32_VEC3", edge2)
        light.set("side", "STRING", "both")
        # Not shown to the camera: a light is not clipped by the camera, and such planes are also
        # placed nearer than the clip start.
        light.set("visible", "BOOL", False)
        set_light_color(light, value, "radiance")
        light.commit()

    points = sd.transform_points(obj.tfm, mesh.positions[mesh.triangles])
    i = 0
    while i < num_triangles:
        a, b, c = points[i]
        # Two triangles of a parallelogram are one quad.
        if i + 1 < num_triangles:
            tri = mesh.triangles[i]
            following = mesh.triangles[i + 1]
            if following[0] == tri[0] and following[1] == tri[2]:
                e = points[i + 1][2]
                size = np.linalg.norm(b - a) + np.linalg.norm(e - a)
                if np.linalg.norm(a + c - b - e) < 1e-3 * size:
                    add_quad(a, b - a, e - a, radiance)
                    i += 2
                    continue
        # A single triangle: the parallelogram of twice its area, with half the radiance.
        add_quad(a, b - a, c - a, 0.5 * radiance)
        i += 1

    log.trace("light card {:s}: {:d} triangles".format(obj.name, num_triangles))
    return True
