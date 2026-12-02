# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Procedural textures: wave, magic, checker, brick, white noise and gradient."""

import numpy as np

from . import hashing, noise
from .vec import HALF_PI, TWO_PI, clamp, const, saturate


def wave(p, wave_type, bands_direction, rings_direction, profile, distortion, detail,
         detail_scale, detail_roughness, phase):
    # Prevent precision issues on unit coordinates.
    p = [(c + 0.000001) * 0.999999 for c in p]
    if wave_type == "bands":
        if bands_direction == "x":
            n = p[0] * 20.0
        elif bands_direction == "y":
            n = p[1] * 20.0
        elif bands_direction == "z":
            n = p[2] * 20.0
        else:
            n = (p[0] + p[1] + p[2]) * 10.0
    else:
        skipped = {"x": 0, "y": 1, "z": 2}.get(rings_direction)
        squared = sum(c * c for i, c in enumerate(p) if i != skipped)
        n = np.sqrt(squared) * 20.0
    n = n + phase
    if (distortion != 0.0).any():
        size = max(c.size for c in (*p, detail_scale, detail, detail_roughness))
        q = [np.broadcast_to(c * detail_scale, (size,)) for c in p]
        # The kernel does not clamp the detail here.
        f = noise.fbm(q, clamp(detail, 0.0, 30.0), detail_roughness, const(2.0), True)
        n = n + np.where(distortion != 0.0, distortion * (f * 2.0 - 1.0), np.float32(0.0))
    if profile == "sine":
        return 0.5 + 0.5 * np.sin(n - HALF_PI)
    n = n / TWO_PI
    if profile == "saw":
        return n - np.floor(n)
    return np.abs(n - np.floor(n + 0.5)) * 2.0


def magic(p, scale, depth, distortion):
    px, py, pz = (np.fmod(c * scale, np.float32(TWO_PI)) for c in p)
    sin = np.sin
    cos = np.cos
    x = sin((px + py + pz) * 5.0)
    y = cos((-px + py - pz) * 5.0)
    z = -cos((-px - py + pz) * 5.0)
    d = distortion
    if depth > 0:
        x = x * d
        y = y * d
        z = z * d
        y = -cos(x - y + z) * d
    if depth > 1:
        x = cos(x - y - z) * d
    if depth > 2:
        z = sin(-x - y - z) * d
    if depth > 3:
        x = -cos(-x + y - z) * d
    if depth > 4:
        y = -sin(-x + y + z) * d
    if depth > 5:
        y = -cos(-x + y + z) * d
    if depth > 6:
        x = cos(x + y + z) * d
    if depth > 7:
        z = sin(x + y - z) * d
    if depth > 8:
        x = -cos(-x - y + z) * d
    if depth > 9:
        y = -sin(x - y + z) * d
    divisor = np.where(d != 0.0, d * 2.0, np.float32(1.0))
    return (0.5 - x / divisor, 0.5 - y / divisor, 0.5 - z / divisor)


def checker(p):
    """Mask of the first color."""
    odd = [np.abs(np.floor((c + 0.000001) * 0.999999).astype(np.int32)) & 1 for c in p]
    return (odd[0] == odd[1]) == (odd[2] != 0)


def _brick_noise(n):
    """Fast integer noise."""
    n = (n + np.uint32(1013)) & np.uint32(0x7fffffff)
    n = (n >> np.uint32(13)) ^ n
    nn = n * (n * n * np.uint32(60493) + np.uint32(19990303)) + np.uint32(1376312589)
    nn &= np.uint32(0x7fffffff)
    return 0.5 * (nn.astype(np.float32) / np.float32(1073741824.0))


def brick(p, mortar_size, mortar_smooth, bias, brick_width, row_height, offset_amount,
          offset_frequency, squash_amount, squash_frequency):
    """Tint and mortar."""
    row = np.floor(p[1] / row_height).astype(np.int32)
    offset = const(0.0)
    if offset_frequency and squash_frequency:
        squashed = np.fmod(row, np.int32(squash_frequency)) == 0
        brick_width = brick_width * np.where(squashed, np.float32(squash_amount), np.float32(1.0))
        shifted = np.fmod(row, np.int32(offset_frequency)) == 0
        offset = np.where(shifted, brick_width * np.float32(offset_amount), np.float32(0.0))
    number = np.floor((p[0] + offset) / brick_width).astype(np.int32)
    x = (p[0] + offset) - brick_width * number.astype(np.float32)
    y = p[1] - row_height * row.astype(np.float32)
    tint = saturate(_brick_noise(((row << 16) + (number & 0xffff)).view(np.uint32)) + bias)
    distance = np.minimum(np.minimum(x, y), np.minimum(brick_width - x, row_height - y))
    t = saturate((1.0 - distance / mortar_size) / mortar_smooth)
    mortar = 3.0 * (t * t) - 2.0 * (t * t) * t
    mortar = np.where(mortar_smooth == 0.0, np.float32(1.0), mortar)
    mortar = np.where(distance >= mortar_size, np.float32(0.0), mortar)
    return tint, mortar


def white_noise_color(dims, v, w):
    if dims == 1:
        return hashing.hash_float_to_float3(w)
    if dims == 2:
        return hashing.hash_float2_to_float3(v[0], v[1])
    if dims == 3:
        return hashing.hash_float3_to_float3(*v)
    return hashing.hash_float4_to_float3(*v, w)


def white_noise_value(dims, v, w):
    if dims == 1:
        return hashing.hash_floats(w)
    if dims == 4:
        return hashing.hash_floats(*v, w)
    return hashing.hash_floats(*v[:dims])


def gradient(p, type):
    x, y, z = p
    if type == "linear":
        r = x
    elif type == "quadratic":
        r = np.maximum(x, 0.0)
        r = r * r
    elif type == "easing":
        r = saturate(x)
        t = r * r
        r = 3.0 * t - 2.0 * t * r
    elif type == "diagonal":
        r = (x + y) * 0.5
    elif type == "radial":
        r = np.arctan2(y, x) / TWO_PI + 0.5
    elif type in {"quadratic_sphere", "spherical"}:
        # Bias a little bit for the case where p is a unit length vector, to get exactly zero
        # instead of a small random value depending on float precision.
        r = np.maximum(0.999999 - np.sqrt(x * x + y * y + z * z), 0.0)
        if type == "quadratic_sphere":
            r = r * r
    else:
        r = const(0.0)
    return saturate(r)
