# SPDX-FileCopyrightText: 2024 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Gabor noise (kernel/svm/gabor.h)."""

import itertools
import math

import numpy as np

from . import hashing
from .vec import PI, TWO_PI, clamp, const, normalize

IMPULSES_COUNT = 8


def _unique_cells(cells):
    """The distinct cells of the points, and the index of the cell of every point."""
    n = cells[0].shape[0]
    integers = [c.astype(np.int64) for c in cells]
    key = None
    total = 1
    for c in integers:
        low = int(c.min())
        size = int(c.max()) - low + 1
        total *= size
        if total > (1 << 62):
            return cells, None
        key = (c - low) if key is None else key * size + (c - low)
    if total <= 4 * n:
        used = np.zeros(total, bool)
        used[key] = True
        keys = np.flatnonzero(used)
        index = np.zeros(total, np.intp)
        index[keys] = np.arange(keys.size)
        inverse = index[key]
    else:
        keys, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.reshape(-1)
    if keys.size * 2 > n:
        return cells, None
    first = np.zeros(keys.size, np.intp)
    first[inverse] = np.arange(n)
    return [c[first] for c in cells], inverse


def _noise(coord, frequency, isotropy, orientation):
    """Sum of the impulses of the cells around the points, the phasor."""
    dims = len(coord)
    cell_f = [np.floor(c) for c in coord]
    local = [c - f for c, f in zip(coord, cell_f)]
    # All random numbers belong to the cells: they are computed once per cell.
    cells, inverse = _unique_cells(cell_f)
    n = coord[0].shape[0]
    sum_x = np.zeros(n, np.float32)
    sum_y = np.zeros(n, np.float32)
    isotropic = bool((isotropy != 0.0).any())

    if dims == 3:
        inclination = np.arccos(orientation[2])
        azimuth = (np.where(orientation[1] < 0.0, np.float32(-1.0), np.float32(1.0)) *
                   np.arccos(orientation[0] / np.sqrt(orientation[0] * orientation[0] +
                                                      orientation[1] * orientation[1])))

    for reverse in itertools.product((-1.0, 0.0, 1.0), repeat=dims):
        offset = reverse[::-1]
        cell = [c + np.float32(o) for c, o in zip(cells, offset)]
        position = [p - np.float32(o) for p, o in zip(local, offset)]
        for i in range(IMPULSES_COUNT):
            seed = const(i * 3 + 1)
            if dims == 2:
                x, y = cell
                center = (hashing.hash_floats(x, y, seed), hashing.hash_floats(seed, x, y))
            else:
                x, y, z = cell
                center = hashing.hash_float4_to_float3(x, y, z, seed)
            if inverse is not None:
                center = [c[inverse] for c in center]
            p = [a - b for a, b in zip(position, center)]
            squared = p[0] * p[0]
            for c in p[1:]:
                squared += c * c
            # The kernel is windowed beyond the unit distance.
            inside = np.flatnonzero(squared < 1.0)
            if inside.size == 0:
                continue
            squared = squared[inside]
            p = [c[inside] for c in p]

            def at(values, index=inside):
                return values if values.size == 1 else values[index]

            if inverse is None:
                seeds = [c[inside] for c in cell]
                which = slice(None)
            else:
                seeds = cell
                which = inverse[inside]

            # Either add or subtract the kernel with equal probability.
            weight = hashing.hash_floats(*seeds, const(i * 3 + 2))[which]
            weight = np.where(weight < 0.5, np.float32(-1.0), np.float32(1.0))

            seed = const(i * 3)
            f = at(frequency)
            if dims == 2:
                # The range of the random orientation is pi instead of two pi: the kernel is
                # symmetric around pi.
                angle = at(orientation)
                if isotropic:
                    random = (hashing.hash_floats(*seeds, seed)[which] - 0.5) * PI
                    angle = angle + random * at(isotropy)
                dot = p[0] * (f * np.cos(angle)) + p[1] * (f * np.sin(angle))
            else:
                direction = [at(c) for c in orientation]
                if isotropic:
                    x, y, z = seeds
                    iso = at(isotropy)
                    random_x = hashing.hash_floats(x, y, z, seed)[which] * PI
                    random_y = hashing.hash_floats(z, x, seed, y)[which] * PI
                    theta = at(inclination) + random_x * iso
                    phi = at(azimuth) + random_y * iso
                    sin_theta = np.sin(theta)
                    random = (sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta))
                    direction = [np.where(iso == 0.0, a, b) for a, b in zip(direction, random)]
                dot = p[0] * (f * direction[0])
                for c, d in zip(p[1:], direction[1:]):
                    dot = dot + c * (f * d)
            angle = TWO_PI * dot
            weight *= (0.5 + 0.5 * np.cos(PI * squared)) * np.exp(-PI * squared)
            sum_x[inside] += weight * np.cos(angle)
            sum_y[inside] += weight * np.sin(angle)
    return sum_x, sum_y


def gabor_texture(coord, frequency, anisotropy, orientation_2d, orientation_3d, type):
    """Value, phase and intensity. The coordinates are scaled, of shape (n,)."""
    isotropy = 1.0 - clamp(anisotropy, 0.0, 1.0)
    frequency = np.maximum(0.001, frequency)
    if type == "2D":
        x, y = _noise(coord[:2], frequency, isotropy, orientation_2d)
        deviation = math.sqrt(IMPULSES_COUNT * 0.5 * 0.25)
    else:
        x, y = _noise(coord, frequency, isotropy, normalize(orientation_3d))
        deviation = math.sqrt(IMPULSES_COUNT * 0.5 * (1.0 / (4.0 * math.sqrt(2.0))))
    # Normalized by six times the standard deviation, which was determined empirically.
    factor = 6.0 * deviation
    value = (y / factor) * 0.5 + 0.5
    phase = (np.arctan2(y, x) + PI) / TWO_PI
    intensity = np.sqrt(x * x + y * y) / factor
    return value, phase, intensity
