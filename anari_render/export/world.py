# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Export of the world: environment light, sun and background (port of scene.cpp)."""

from __future__ import annotations

import math
import time

import numpy as np

from .. import log, svm
from ..sync import data as sd
from .lights import set_light_color


def equirectangular_directions(u, v):
    """Directions of the map coordinates, as `equirectangular_to_direction` of Cycles."""
    phi = -2.0 * math.pi * u + math.pi
    theta = -math.pi * v + math.pi
    sin_theta = np.sin(theta)
    return np.stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta)], axis=-1)


def evaluate_directions(exporter, graph, directions, camera, hide_sun):
    """Radiance of the world shader for directions (n, 3) which rays have."""
    n = len(directions)
    # As shader_setup_from_background. The kernel leaves the sun of a sky texture out where it is
    # sampled on its own.
    points = svm.Points.background(directions, is_camera=camera, hide_sun=hide_sun)
    result = svm.evaluate_emission(graph, graph.output.input("surface"), points,
                                   exporter.image_manager)
    result = np.asarray(result, dtype=np.float32).reshape(-1, 3)
    if len(result) != n:
        result = np.broadcast_to(result, (n, 3))
    return np.where(np.isfinite(result).all(axis=1, keepdims=True), result, 0.0)


def bake_background(exporter, graph, width, height, supersample, camera, hide_sun):
    """Evaluate the world shader for the directions of an equirectangular map.

    The way Cycles builds the importance map of its background light. Several samples per pixel,
    for small bright features. Returns the map (rows from the bottom up) and its average over the
    sphere. With `camera` the world is evaluated as camera rays see it, instead of as the light
    it is.
    """
    # The map is the one of the graph, whatever the device: see `sd.ExportCache`.
    cache = getattr(exporter, "scene_cache", None)
    key = ("background", id(graph), width, height, supersample, bool(camera), bool(hide_sun))
    cached = cache.get(key, (graph,)) if cache is not None else None
    if cached is not None:
        return cached

    sample_width = width * supersample
    u = (np.arange(sample_width) + 0.5) / sample_width
    pixels = np.zeros((height, width, 3), dtype=np.float32)
    # In bands of rows, to bound the memory of the samples.
    band_rows = max(svm.evaluator.BATCH // (sample_width * supersample), 1)
    for first in range(0, height, band_rows):
        rows = min(band_rows, height - first)
        v = (first * supersample + np.arange(rows * supersample) + 0.5) / (height * supersample)
        uu, vv = np.meshgrid(u, v)
        directions = equirectangular_directions(uu, vv).reshape(-1, 3)
        values = evaluate_directions(exporter, graph, directions, camera, hide_sun)
        values = values.reshape(rows, supersample, width, supersample, 3)
        pixels[first:first + rows] = values.mean(axis=(1, 3))

    # Average weighted by the solid angle of the rows.
    weights = np.sin(math.pi * (np.arange(height) + 0.5) / height)
    average = (pixels.mean(axis=1, dtype=np.float64) * weights[:, None]).sum(axis=0)
    result = (pixels, average / weights.sum())
    if cache is not None:
        cache.set(key, (graph,), result)
    return result


def find_sun(graph):
    """The sky texture whose sun Cycles samples on its own, None if there is none or several."""
    result = None
    for node in graph.reachable(*graph.output.inputs.values()):
        if node.type.name != "sky_texture" or not node["sun_disc"]:
            continue
        if node["sky_type"] not in {"single_scattering", "multiple_scattering"}:
            continue
        # The coordinates must not be transformed before they reach the node.
        link = node.input("vector").link
        if link is not None and (link.parent.type.name != "texture_coordinate" or
                                 link.name != "generated"):
            continue
        if result is not None:
            return None
        result = node
    return result


def sun_direction(node):
    latitude = node["sun_elevation"]
    longitude = node["sun_rotation"] + 0.5 * math.pi
    direction = np.array([math.cos(latitude) * math.cos(longitude),
                          math.cos(latitude) * math.sin(longitude), math.sin(latitude)])
    from .material_math import texture_mapping
    tfm = texture_mapping(node.values)
    if tfm is None:
        return direction
    tfm = np.asarray(tfm, dtype=np.float64).reshape(3, 4)
    return sd.normalize(sd.transform_inverse(tfm)[:, :3] @ direction)


def bake_background_sun(exporter, graph, node):
    """Irradiance, direction and angular diameter of the sun of a sky texture.

    The sun of a sky texture is too small and too bright for an environment map. Cycles samples
    it on its own and leaves it out of the map; here it becomes a directional light. Its
    irradiance is the integral of the world shader over the sun disc, with the sun minus without
    it, so that everything the shader does with the sky texture is included.
    """
    direction = sun_direction(node)
    half_angle = float(node["sun_size"]) * 0.5

    # A grid in spherical coordinates around the sun: theta from the zenith, phi around it.
    grid = 96
    theta_center = math.acos(max(min(direction[2], 1.0), -1.0))
    phi_center = math.atan2(direction[1], direction[0])
    theta_extent = 1.3 * half_angle
    phi_extent = min(math.pi, theta_extent / max(math.sin(theta_center), 1e-3))
    offsets = (np.arange(grid) + 0.5) / grid * 2.0 - 1.0
    theta, phi = np.meshgrid(theta_center + offsets * theta_extent,
                             phi_center + offsets * phi_extent, indexing="ij")
    theta = theta.reshape(-1)
    phi = phi.reshape(-1)
    # Solid angle of the cell, zero beyond the poles.
    weights = np.where((theta > 0.0) & (theta < math.pi),
                       np.sin(theta) * (2.0 / grid) ** 2 * theta_extent * phi_extent, 0.0)
    directions = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                           np.cos(theta)], axis=-1)
    sums = []
    for hide_sun in (False, True):
        values = evaluate_directions(exporter, graph, directions, False, hide_sun)
        sums.append((values.astype(np.float64) * weights[:, None]).sum(axis=0))
    irradiance = np.maximum(sums[0] - sums[1], 0.0)
    if not irradiance.any():
        return None
    return irradiance, direction, 2.0 * half_angle


def equirectangular_lookup(pixels, directions):
    """Bilinear lookup in a map of rows from the bottom up, as `bake_background` makes it."""
    height, width, _ = pixels.shape
    u = (np.arctan2(directions[:, 1], directions[:, 0]) - math.pi) / (-2.0 * math.pi)
    v = 1.0 - np.arccos(np.clip(directions[:, 2], -1.0, 1.0)) / math.pi
    x = u * width - 0.5
    y = np.clip(v * height - 0.5, 0.0, height - 1.0)
    ix = np.floor(x).astype(np.int64)
    iy = np.minimum(y.astype(np.int64), height - 1)
    fx = (x - ix)[:, None].astype(np.float32)
    fy = (y - iy)[:, None].astype(np.float32)
    x0 = ix % width
    x1 = (x0 + 1) % width
    y1 = np.minimum(iy + 1, height - 1)
    low = pixels[iy, x0] * (1.0 - fx) + pixels[iy, x1] * fx
    high = pixels[y1, x0] * (1.0 - fx) + pixels[y1, x1] * fx
    return low * (1.0 - fy) + high * fy


def update_backdrop(exporter, window):
    """Set the background image of the renderer from the backdrop, for the camera and window."""
    renderer = exporter.renderer
    camera = exporter.camera_data
    frame_width, frame_height = window[4], window[5]
    if camera.type == "panorama" or frame_width <= 0 or frame_height <= 0:
        # The image is stretched over the frame, which only fits a planar projection.
        renderer.set("background", "FLOAT32_VEC4", exporter.background_color)
        renderer.commit()
        return

    # The device stretches the image over the frame. In the viewport it is made again whenever
    # the view changes: keep it small there.
    step = 1 if exporter.backdrop_final else max((frame_width + 959) // 960, 1)
    width = max(frame_width // step, 1)
    height = max(frame_height // step, 1)
    _position, direction, up, right = exporter.camera_axes()
    if camera.type == "perspective":
        x0, y0, x1, y1 = exporter.frame_extent
        x = x0 + (x1 - x0) * (np.arange(width) + 0.5) / width
        y = y0 + (y1 - y0) * (np.arange(height) + 0.5) / height
        directions = (direction + right * x[None, :, None] + up * y[:, None, None])
        directions = sd.normalize(directions.reshape(-1, 3))
        colors = equirectangular_lookup(exporter.backdrop, directions).reshape(height, width, 3)
    else:
        color = equirectangular_lookup(exporter.backdrop, np.array([direction]))
        colors = np.broadcast_to(color, (height, width, 3))
    pixels = np.ones((height, width, 4), dtype=np.float32)
    pixels[..., :3] = colors
    image = exporter.device.new_array2d("FLOAT32_VEC4", pixels)
    renderer.set_object("background", image)
    image.release()
    renderer.commit()


def sync_background(exporter, scene, builder):
    device = exporter.device
    for name in ("background_light", "background_sun_light"):
        light = getattr(exporter, name)
        if light is not None:
            light.release()
            setattr(exporter, name, None)

    background = scene.background
    shader = background.shader
    transparent = background.transparent
    camera_visible = bool(background.visibility & sd.VISIBLE_CAMERA)
    lights_scene = bool(background.visibility & sd.VISIBLE_DIFFUSE)
    hidden = transparent or not camera_visible

    exporter.backdrop = None
    exporter.backdrop_modified = True
    exporter.backdrop_final = scene.is_final
    exporter.ambient_radiance = np.zeros(3)

    if shader is None or shader.graph is None:
        exporter.background_color = (0.0, 0.0, 0.0, 0.0 if hidden else 1.0)
        return

    if exporter.light_world_graphs and exporter.graph_source_for(shader) is not None:
        # The device evaluates the world shader itself, see `AnariScene.sync_renderer`. The alpha
        # of the background color tells it whether camera rays see the world.
        exporter.background_color = (0.0, 0.0, 0.0, 0.0 if hidden else 1.0)
        return

    world = builder.evaluate_background(shader)
    graph = shader.graph
    sun = find_sun(graph) if not world.exact else None

    # What camera rays see of the world is not always what lights the scene: the shader can tell
    # them apart with the Light Path node (a darker sky behind the characters than the one which
    # lights them), or the world is a backdrop which diffuse rays don't see. An environment light
    # can't be both, so the world is evaluated once more for camera rays and shown as the
    # background image of the renderer, see `update_backdrop`.
    has_light_path = any(node.type.name == "light_path" for node in
                         graph.reachable(graph.output.input("surface")))
    if (exporter.background_image and not hidden and
            (has_light_path or (not lights_scene and (world.image is not None or
                                                      not world.exact)))):
        width = 2048 if scene.is_final else 1024
        start_time = time.perf_counter()
        # With the sun, which camera rays see: only the map which lights the scene leaves it
        # to the light of its own.
        exporter.backdrop, average = bake_background(
            exporter, graph, width, width // 2, 1, True, False)
        log.trace("background: backdrop for camera rays {:d}x{:d} in {:.1f} ms, average {:s}"
                  .format(width, width // 2, (time.perf_counter() - start_time) * 1000.0,
                          str(average)))
    has_backdrop = exporter.backdrop is not None

    # A world shader which is more than a color or an environment image (a sky texture, mixed
    # backgrounds, color corrections) is evaluated for all directions, and the result is the
    # environment image.
    baked = None
    if not world.exact:
        # A smaller map in the viewport, where the world is baked on every edit.
        width = 2048 if scene.is_final else 1024
        start_time = time.perf_counter()
        try:
            baked, baked_average = bake_background(
                exporter, graph, width, width // 2, 2, False, sun is not None)
            log.trace("background: baked {:d}x{:d} in {:.1f} ms, average {:s}, maximum {:s}".format(
                width, width // 2, (time.perf_counter() - start_time) * 1000.0,
                str(baked_average), str(baked.max(axis=(0, 1)))))
        except Exception:
            log.exception("the world shader could not be evaluated, using a constant background")

        # The sun of a sky texture as a light of its own.
        if baked is not None and sun is not None:
            result = bake_background_sun(exporter, graph, sun)
            if result is not None:
                irradiance, direction, angle = result
                log.trace("background: sun irradiance {:s}, diameter {:g}".format(
                    str(irradiance), angle))
                light = device.new("light", "directional")
                exporter.background_sun_light = light
                light.set("direction", "FLOAT32_VEC3", -direction)
                light.set("angularDiameter", "FLOAT32", angle)
                set_light_color(light, irradiance, "irradiance")
                light.set("visible", "BOOL", not hidden and not has_backdrop)
                light.commit()

    if baked is not None:
        constant = baked_average
    else:
        constant = np.asarray(world.color, dtype=np.float64)[:3] * world.strength
    exporter.background_color = ((0.0, 0.0, 0.0, 0.0) if hidden
                                 else tuple(float(x) for x in constant) + (1.0,))

    if not lights_scene:
        # A world which diffuse rays don't see is a backdrop: the camera sees it, but it does not
        # light the scene. ANARI has no ray visibility for lights, so there is no environment
        # light then, only the background color.
        if exporter.background_sun_light is not None:
            exporter.background_sun_light.release()
            exporter.background_sun_light = None
        return

    if not device.has_subtype("light", "hdri"):
        # No environment lighting, approximate with ambient light.
        exporter.ambient_radiance = np.asarray(constant, dtype=np.float64)
        return

    radiance = None
    scale = world.strength
    direction = (1.0, 0.0, 0.0)
    up = (0.0, 0.0, 1.0)
    color = np.asarray(world.color, dtype=np.float32)[:3]
    if baked is not None:
        # Rows from the bottom up and +X in the center, like the environment images of Cycles.
        radiance = baked
        scale = 1.0
    elif world.image is not None:
        # Environment map, converted to linear float RGB.
        image = exporter.image_manager.get(world.image.image)
        if image is not None:
            radiance = image.linear_rgb() * color
            # The texture lookup direction is `mapping * world_direction`, the center of the
            # equirectangular image is +X and up is +Z.
            mapping = np.asarray(world.mapping, dtype=np.float64).reshape(3, 4)
            inverse = sd.transform_inverse(mapping)[:, :3]
            direction = sd.normalize(inverse @ np.array([1.0, 0.0, 0.0]))
            up = sd.normalize(inverse @ np.array([0.0, 0.0, 1.0]))
    if radiance is None:
        if not np.any(constant):
            return
        # Constant environment as a uniform map. Not too small: importance sampling of very coarse
        # maps is biased in some back-ends (Mitsuba's envmap is ~5% too bright at 4x2).
        radiance = np.broadcast_to(color, (32, 64, 3))

    light = device.new("light", "hdri")
    exporter.background_light = light
    array = device.new_array2d("FLOAT32_VEC3", radiance)
    light.set_object("radiance", array)
    array.release()
    light.set("scale", "FLOAT32", scale)
    light.set("direction", "FLOAT32_VEC3", direction)
    light.set("up", "FLOAT32_VEC3", up)
    # With a backdrop the light only lights.
    light.set("visible", "BOOL", not hidden and not has_backdrop)
    light.commit()
