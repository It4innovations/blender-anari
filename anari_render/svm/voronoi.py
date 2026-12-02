# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2013 Inigo Quilez
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# The smooth Voronoi functions are MIT, the original code is by Inigo Quilez.

"""Voronoi texture (kernel/svm/voronoi.h), for one to four dimensions."""

import itertools

import numpy as np

from . import hashing
from .vec import FLT_MAX, clamp, mix, safe_divide, smoothstep01


class Params:
    """Settings and parameters, floats of shape (1,) or (n,)."""

    __slots__ = ("dims", "scale", "detail", "roughness", "lacunarity", "smoothness", "exponent",
                 "randomness", "max_distance", "normalize", "feature", "metric")


def _hash_cell(dims, cells):
    """Random position in a cell, components in [0, 1]."""
    if dims == 1:
        return (hashing.hash_floats(cells[0].astype(np.float32)),)
    if dims == 2:
        return hashing.hash_int2_to_float2(*cells)
    if dims == 3:
        return hashing.hash_int3_to_float3(*cells)
    return hashing.hash_int4_to_float4(*cells)


def _hash_color(dims, cells):
    if dims == 1:
        return hashing.hash_float_to_float3(cells[0].astype(np.float32))
    if dims == 2:
        return hashing.hash_int3_to_float3(cells[0], cells[1], np.zeros(1, np.int32))
    if dims == 3:
        return hashing.hash_int3_to_float3(*cells)
    return hashing.hash_int4_to_float4(*cells)[:3]


class Cells:
    """The cells around the points, with their hashes."""

    def __init__(self, coord, border):
        self.dims = len(coord)
        self.cell_f = [np.floor(c) for c in coord]
        self.local = [c - f for c, f in zip(coord, self.cell_f)]
        self.cell = [f.astype(np.int32) for f in self.cell_f]
        self.n = coord[0].shape[0]
        self.table = None
        self.color_table = None
        self.dense = None
        if self.n >= 256:
            self.dense = hashing.dense_cells(self.cell, border, border, self.n)

    def offset_cells(self, offset):
        return [c + o if o else c for c, o in zip(self.cell, offset)]

    def position(self, offset, randomness):
        """Position of the point of a cell, relative to the cell of the coordinates."""
        if self.dense is not None:
            base, strides, coordinates = self.dense
            if self.table is None:
                self.table = _hash_cell(self.dims, coordinates)
            index = base + sum(s * o for s, o in zip(strides, offset))
            h = [t[index] for t in self.table]
        else:
            h = _hash_cell(self.dims, self.offset_cells(offset))
        result = []
        for c, o in zip(h, offset):
            c *= randomness
            if o:
                c += np.float32(o)
            result.append(c)
        return result

    def position_at(self, offsets, randomness):
        """Like `position`, with an offset per point."""
        h = _hash_cell(self.dims, [c + o for c, o in zip(self.cell, offsets)])
        return [o.astype(np.float32) + c * randomness for c, o in zip(h, offsets)]

    def color(self, offset):
        if self.dense is not None:
            base, strides, coordinates = self.dense
            if self.color_table is None:
                self.color_table = _hash_color(self.dims, coordinates)
            index = base + sum(s * o for s, o in zip(strides, offset))
            return tuple(t[index] for t in self.color_table)
        return _hash_color(self.dims, self.offset_cells(offset))

    def color_at(self, offsets):
        return _hash_color(self.dims, [c + o for c, o in zip(self.cell, offsets)])


def _offsets(dims, size):
    """Offsets of the cells in the order of the kernel: the first coordinate changes first."""
    for reverse in itertools.product(range(-size, size + 1), repeat=dims):
        yield reverse[::-1]


def _squared(v):
    total = v[0] * v[0]
    for c in v[1:]:
        total += c * c
    return total


def _delta(a, b):
    return [x - y for x, y in zip(a, b)]


def _bound(a, b, params):
    """Cheaper distance, in a way that does not change which one is the closest."""
    if params.dims == 1:
        return np.abs(a[0] - b[0])
    d = _delta(a, b)
    if params.metric == "euclidean":
        return _squared(d)
    if params.metric == "minkowski":
        total = np.power(np.abs(d[0]), params.exponent)
        for c in d[1:]:
            total = total + np.power(np.abs(c), params.exponent)
        return total
    total = np.abs(d[0])
    for c in d[1:]:
        c = np.abs(c)
        total = total + c if params.metric == "manhattan" else np.maximum(total, c)
    return total


def distance(a, b, params):
    d = _bound(a, b, params)
    if params.dims > 1:
        if params.metric == "euclidean":
            d = np.sqrt(d)
        elif params.metric == "minkowski":
            d = np.power(d, 1.0 / params.exponent)
    return d


def _offset_table(dims, size):
    table = np.array(list(_offsets(dims, size)), np.int32)
    return [table[:, d] for d in range(dims)]


class Output:
    __slots__ = ("distance", "color", "position")

    def __init__(self, distance, color, position):
        self.distance = distance
        self.color = color
        self.position = position


def _f1(params, coord, need):
    cells = Cells(coord, 1)
    nearest = np.full(cells.n, FLT_MAX, np.float32)
    target = np.zeros(cells.n, np.uint8)
    for i, offset in enumerate(_offsets(params.dims, 1)):
        d = _bound(cells.position(offset, params.randomness), cells.local, params)
        closer = d < nearest
        nearest = np.where(closer, d, nearest)
        target = np.where(closer, np.uint8(i), target)
    # No cell is closer than FLT_MAX: the kernel uses the cell of the point itself then.
    offsets = [t[target] for t in _offset_table(params.dims, 1)]
    if params.dims > 1 and (nearest == np.float32(FLT_MAX)).any():
        offsets = [np.where(nearest == np.float32(FLT_MAX), 0, o) for o in offsets]
    position = None
    if "position" in need:
        position = cells.position_at(offsets, params.randomness)
        position = [p + c for p, c in zip(position, cells.cell_f)]
    if params.dims > 1 and params.metric == "euclidean":
        nearest = np.sqrt(nearest)
    elif params.dims > 1 and params.metric == "minkowski":
        nearest = np.power(nearest, 1.0 / params.exponent)
    color = cells.color_at(offsets) if "color" in need else None
    return Output(nearest, color, position)


def _f2(params, coord, need):
    cells = Cells(coord, 1)
    first = np.full(cells.n, FLT_MAX, np.float32)
    second = first.copy()
    target1 = np.zeros(cells.n, np.uint8)
    target2 = target1
    for i, offset in enumerate(_offsets(params.dims, 1)):
        # Compared like the distance itself, which is computed at the end.
        d = _bound(cells.position(offset, params.randomness), cells.local, params)
        closer = d < first
        closer2 = d < second
        second = np.where(closer, first, np.where(closer2, d, second))
        target2 = np.where(closer, target1, np.where(closer2, np.uint8(i), target2))
        first = np.where(closer, d, first)
        target1 = np.where(closer, np.uint8(i), target1)
    offsets = [t[target2] for t in _offset_table(params.dims, 1)]
    if params.dims > 1 and params.metric == "euclidean":
        second = np.sqrt(second)
    elif params.dims > 1 and params.metric == "minkowski":
        second = np.power(second, 1.0 / params.exponent)
    color = cells.color_at(offsets) if "color" in need else None
    position = None
    if "position" in need:
        position = cells.position_at(offsets, params.randomness)
        position = [p + c for p, c in zip(position, cells.cell_f)]
    return Output(second, color, position)


def _smooth_f1(params, coord, need):
    cells = Cells(coord, 2)
    smooth_distance = None
    color = None
    position = None
    for offset in _offsets(params.dims, 2):
        point = cells.position(offset, params.randomness)
        d = distance(point, cells.local, params)
        if smooth_distance is None:
            # mix(0, value, 1) - 0.
            smooth_distance = d
            if "color" in need:
                color = list(cells.color(offset))
            if "position" in need:
                position = point
            continue
        h = smoothstep01(0.5 + 0.5 * (smooth_distance - d) / params.smoothness)
        correction = params.smoothness * h * (1.0 - h)
        smooth_distance = mix(smooth_distance, d, h) - correction
        if color is not None or position is not None:
            correction /= 1.0 + 3.0 * params.smoothness
        if color is not None:
            color = [mix(c, o, h) - correction for c, o in zip(color, cells.color(offset))]
        if position is not None:
            position = [mix(c, o, h) - correction for c, o in zip(position, point)]
    if position is not None:
        position = [p + c for p, c in zip(position, cells.cell_f)]
    return Output(smooth_distance, None if color is None else tuple(color), position)


def _distance_to_edge(params, coord):
    if params.dims == 1:
        cells = Cells(coord, 1)
        middle = cells.position((0,), params.randomness)[0]
        left = cells.position((-1,), params.randomness)[0]
        right = cells.position((1,), params.randomness)[0]
        return np.minimum(np.abs((middle + left) / 2.0 - cells.local[0]),
                          np.abs((middle + right) / 2.0 - cells.local[0]))

    cells = Cells(coord, 1)
    nearest = np.full(cells.n, FLT_MAX, np.float32)
    closest = [np.zeros(cells.n, np.float32) for _ in coord]
    for offset in _offsets(params.dims, 1):
        vector = _delta(cells.position(offset, params.randomness), cells.local)
        d = _squared(vector)
        closer = d < nearest
        nearest = np.where(closer, d, nearest)
        closest = [np.where(closer, v, c) for v, c in zip(vector, closest)]

    nearest = np.full(cells.n, FLT_MAX, np.float32)
    for offset in _offsets(params.dims, 1):
        vector = _delta(cells.position(offset, params.randomness), cells.local)
        perpendicular = _delta(vector, closest)
        squared = _squared(perpendicular)
        d = (closest[0] + vector[0]) * perpendicular[0]
        for c, v, p in zip(closest[1:], vector[1:], perpendicular[1:]):
            d += (c + v) * p
        d /= np.sqrt(squared)
        d *= 0.5
        nearest = np.where((squared > 0.0001) & (d < nearest), d, nearest)
    return nearest


def n_sphere_radius(params, coord):
    cells = Cells(coord, 1)
    nearest = np.full(cells.n, FLT_MAX, np.float32)
    closest = [np.zeros(cells.n, np.float32) for _ in coord]
    target = np.zeros(cells.n, np.uint8)
    for i, offset in enumerate(_offsets(params.dims, 1)):
        point = cells.position(offset, params.randomness)
        d = _squared(_delta(point, cells.local))
        closer = d < nearest
        nearest = np.where(closer, d, nearest)
        target = np.where(closer, np.uint8(i), target)
        closest = [np.where(closer, p, c) for p, c in zip(point, closest)]
    centers = [t[target] for t in _offset_table(params.dims, 1)]

    nearest = np.full(cells.n, FLT_MAX, np.float32)
    for offset in _offsets(params.dims, 1):
        if not any(offset):
            continue
        point = cells.position_at([c + np.int32(o) for c, o in zip(centers, offset)],
                                  params.randomness)
        nearest = np.minimum(nearest, _squared(_delta(closest, point)))
    return np.sqrt(nearest) / 2.0


_FEATURES = {"f1": _f1, "f2": _f2, "smooth_f1": _smooth_f1}


def _octave_masks(i, params, zero_input):
    """Which points use octave `i` entirely and which only a part of it."""
    entirely = ~zero_input & (i <= params.detail)
    remainder = params.detail - np.floor(params.detail)
    partly = ~zero_input & (i > params.detail) & (i <= np.ceil(params.detail)) & (remainder != 0.0)
    return entirely, partly, remainder


def _choose(mask, a, b):
    if mask.size == 1:
        return a if mask[0] else b
    return np.where(mask, a, b)


def fractal_x_fx(params, coord, need):
    """The fractalization logic is the same as for fBM noise, except that some additions are
    replaced by lerps."""
    function = _FEATURES[params.feature]
    use_smooth = params.smoothness != 0.0

    def evaluate(scale, first):
        scaled = coord if first else [c * scale for c in coord]
        if params.feature != "smooth_f1" or use_smooth.all():
            return function(params, scaled, need)
        if not use_smooth.any():
            return _f1(params, scaled, need)
        a = _smooth_f1(params, scaled, need)
        b = _f1(params, scaled, need)
        return Output(
            np.where(use_smooth, a.distance, b.distance),
            tuple(np.where(use_smooth, x, y) for x, y in zip(a.color, b.color))
            if a.color is not None else None,
            [np.where(use_smooth, x, y) for x, y in zip(a.position, b.position)]
            if a.position is not None else None)

    zero_input = (params.detail == 0.0) | (params.roughness == 0.0)
    amplitude = np.ones(1, np.float32)
    max_amplitude = np.zeros(1, np.float32)
    scale = np.ones(1, np.float32)
    zero = np.zeros(1, np.float32)
    out_distance = zero
    out_color = [zero] * 3
    out_position = [zero] * params.dims

    for i in range(int(np.ceil(params.detail).max()) + 1):
        entirely, partly, remainder = _octave_masks(i, params, zero_input)
        single = zero_input if i == 0 else np.zeros(1, bool)
        if not (entirely.any() or partly.any() or single.any()):
            break
        octave = evaluate(scale, i == 0)
        new_max = max_amplitude
        new_distance = out_distance
        new_color = out_color
        new_position = out_position
        if partly.any():
            more = max_amplitude + amplitude
            new_max = _choose(partly, mix(max_amplitude, more, remainder), new_max)
            more = out_distance + octave.distance * amplitude
            new_distance = _choose(partly, mix(out_distance, more, remainder), new_distance)
            if octave.color is not None:
                new_color = [_choose(partly, mix(c, c + o * amplitude, remainder), n)
                             for c, o, n in zip(out_color, octave.color, new_color)]
            if octave.position is not None:
                new_position = [
                    _choose(partly, mix(c, mix(c, o / scale, amplitude), remainder), n)
                    for c, o, n in zip(out_position, octave.position, new_position)]
        if entirely.any():
            new_max = _choose(entirely, max_amplitude + amplitude, new_max)
            new_distance = _choose(entirely, out_distance + octave.distance * amplitude,
                                   new_distance)
            if octave.color is not None:
                new_color = [_choose(entirely, c + o * amplitude, n)
                             for c, o, n in zip(out_color, octave.color, new_color)]
            if octave.position is not None:
                new_position = [_choose(entirely, mix(c, o / scale, amplitude), n)
                                for c, o, n in zip(out_position, octave.position, new_position)]
        if single.any():
            new_max = _choose(single, np.ones(1, np.float32), new_max)
            new_distance = _choose(single, octave.distance, new_distance)
            if octave.color is not None:
                new_color = [_choose(single, o, n) for o, n in zip(octave.color, new_color)]
            if octave.position is not None:
                new_position = [_choose(single, o, n)
                                for o, n in zip(octave.position, new_position)]
        if entirely.any():
            next_scale = _choose(entirely, scale * params.lacunarity, scale)
            amplitude = _choose(entirely, amplitude * params.roughness, amplitude)
            scale = next_scale
        max_amplitude = new_max
        out_distance = new_distance
        out_color = new_color
        out_position = new_position

    if params.normalize:
        out_distance = out_distance / (max_amplitude * params.max_distance)
        out_color = [c / max_amplitude for c in out_color]
    out_position = [safe_divide(p, params.scale) for p in out_position]
    return Output(out_distance, tuple(out_color), out_position)


def fractal_distance_to_edge(params, coord):
    zero_input = (params.detail == 0.0) | (params.roughness == 0.0)
    amplitude = np.ones(1, np.float32)
    max_amplitude = params.max_distance
    scale = np.ones(1, np.float32)
    result = np.full(1, 8.0, np.float32)
    for i in range(int(np.ceil(params.detail).max()) + 1):
        entirely, partly, remainder = _octave_masks(i, params, zero_input)
        single = zero_input if i == 0 else np.zeros(1, bool)
        if not (entirely.any() or partly.any() or single.any()):
            break
        octave = _distance_to_edge(params, [c * scale for c in coord] if i else coord)
        lerp_max = mix(max_amplitude, params.max_distance / scale, amplitude)
        lerp_distance = mix(result, np.minimum(result, octave / scale), amplitude)
        new_max = _choose(partly, mix(max_amplitude, lerp_max, remainder), max_amplitude)
        new = _choose(partly, mix(result, np.minimum(result, lerp_distance), remainder), result)
        new_max = _choose(entirely, lerp_max, new_max)
        new = _choose(entirely, lerp_distance, new)
        new = _choose(single, octave, new)
        next_scale = _choose(entirely, scale * params.lacunarity, scale)
        amplitude = _choose(entirely, amplitude * params.roughness, amplitude)
        scale = next_scale
        max_amplitude = new_max
        result = new
    if params.normalize:
        result = result / max_amplitude
    return result


def voronoi_texture(dims, coord, scale, detail, roughness, lacunarity, smoothness, exponent,
                    randomness, normalize, feature, metric, need):
    """Dictionary with the outputs. `coord` are the floats of the dimensions, of shape (n,)."""
    params = Params()
    params.dims = dims
    params.scale = scale
    params.feature = feature
    params.metric = metric
    params.detail = clamp(detail, 0.0, 15.0)
    params.roughness = clamp(roughness, 0.0, 1.0)
    params.lacunarity = lacunarity
    params.smoothness = clamp(smoothness / 2.0, 0.0, 0.5)
    params.exponent = exponent
    params.randomness = clamp(randomness, 0.0, 1.0)
    params.normalize = normalize

    if feature == "distance_to_edge":
        params.max_distance = 0.5 + 0.5 * params.randomness
        return {"distance": fractal_distance_to_edge(params, coord)}
    if feature == "n_sphere_radius":
        return {"radius": n_sphere_radius(params, coord)}

    corner = 0.5 + 0.5 * params.randomness
    if dims == 1:
        params.max_distance = corner
    else:
        zero = np.zeros(1, np.float32)
        params.max_distance = distance([zero] * dims, [corner] * dims, params)
    if feature == "f2":
        params.max_distance = params.max_distance * 2.0
    needed = set()
    if "color" in need:
        needed.add("color")
    if "position" in need or "w" in need:
        needed.add("position")
    output = fractal_x_fx(params, coord, needed)
    result = {"distance": output.distance, "color": output.color}
    position = output.position
    zero = np.zeros(1, np.float32)
    if dims == 1:
        result["position"] = (zero, zero, zero)
        result["w"] = position[0]
    else:
        result["position"] = tuple(position[:3]) + (zero,) * (3 - min(dims, 3))
        result["w"] = position[3] if dims == 4 else zero
    return result
