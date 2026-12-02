# SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0
#
# Adapted code from Open Shading Language (BSD-3-Clause); the fractal noise and the noise texture
# are ports of Cycles (Apache-2.0).

"""Perlin noise and its fractals (kernel/svm/noise.h, fractal_noise.h, noisetex.h).

Coordinates are lists of one to four floats of the same shape ``(n,)``.
"""

import functools

import numpy as np

from . import hashing
from .vec import saturate

NOISE_SCALE = (0.0, 0.25, 0.6616, 0.9820, 0.8344)


def _fade(t):
    r = t * 6.0
    r -= 15.0
    r *= t
    r += 10.0
    r *= t
    r *= t
    r *= t
    return r


def _flip(value, h, bit):
    """Negate the value where a bit of the hash is set."""
    s = h << np.uint32(31 - bit)
    if bit:
        s &= np.uint32(0x80000000)
    s ^= value.view(np.uint32)
    return s.view(np.float32)


def _grad1(h, p):
    h = h & 15
    g = (1 + (h & 7)).astype(np.float32)
    return _flip(g, h >> 3, 0) * p[0]


def _grad2(h, p):
    x, y = p
    low = (h & 7) < 4
    u = np.where(low, x, y)
    v = np.where(low, y, x)
    v *= 2.0
    r = _flip(u, h, 0)
    r += _flip(v, h, 1)
    return r


def _grad3(h, p):
    x, y, z = p
    m = h & 15
    u = np.where(m < 8, x, y)
    # x for 12 and 14, z for the others.
    v = np.where((m & 13) == 12, x, z)
    v = np.where(m < 4, y, v)
    r = _flip(u, h, 0)
    r += _flip(v, h, 1)
    return r


def _grad4(h, p):
    x, y, z, w = p
    m = h & 31
    r = _flip(np.where(m < 24, x, y), h, 0)
    r += _flip(np.where(m < 16, y, z), h, 1)
    r += _flip(np.where(m < 8, z, w), h, 2)
    return r


_GRAD = (None, _grad1, _grad2, _grad3, _grad4)


def perlin(p):
    dims = len(p)
    grad = _GRAD[dims]
    hash_uint = hashing.HASH_UINT[dims]
    n = p[0].shape[0]

    cells = []
    fractions = []
    for x in p:
        f = np.floor(x)
        cells.append(f.astype(np.int32))
        fractions.append(((x - f), None))
    fractions = [(f, f - 1.0) for f, _ in fractions]
    weights = [_fade(f[0]) for f in fractions]

    dense = hashing.dense_cells(cells, 0, 1, n) if n >= 256 else None
    if dense is not None:
        base, strides, coordinates = dense
        table = hash_uint(*(c.view(np.uint32) for c in coordinates))

        def corner_hash(corner):
            offset = sum(stride for stride, c in zip(strides, corner) if c)
            return table[base + offset if offset else base]
    else:
        corners = []
        for c in cells:
            c = c.view(np.uint32)
            corners.append((c, c + np.uint32(1)))

        def corner_hash(corner):
            return hash_uint(*(c[i] for c, i in zip(corners, corner)))

    # Corners in the order of the first coordinate, interpolated along x, then y, z and w.
    values = []
    for i in range(1 << dims):
        corner = [(i >> d) & 1 for d in range(dims)]
        values.append(grad(corner_hash(corner), [f[c] for f, c in zip(fractions, corner)]))
    for t in weights:
        merged = []
        for a, b in zip(values[0::2], values[1::2]):
            b -= a
            b *= t
            b += a
            merged.append(b)
        values = merged
    return values[0]


def snoise(p):
    """Signed noise. Repeats every 100000 to prevent problems of the representation of floats."""
    repeated = []
    for x in p:
        size = np.abs(x)
        # fmod is expensive and does nothing for coordinates which are small enough.
        if not size.max(initial=0.0) < 100000.0:
            x = np.fmod(x, np.float32(100000.0)) + 0.5 * (size >= 1000000.0).astype(np.float32)
        repeated.append(x)
    r = perlin(repeated)
    r *= np.float32(NOISE_SCALE[len(p)])
    return r


def _scaled(p, s):
    return [x * s for x in p]


class _Octaves:
    """The loop `for (i = first; i <= int(detail); i++)`, with a detail per point."""

    def __init__(self, detail):
        self.steps = detail.astype(np.int32)
        self.count = int(self.steps.max(initial=0))
        self.uniform = detail.size == 1 or bool((self.steps == self.count).all())
        self.remainder = detail - np.floor(detail)
        self.has_remainder = bool((self.remainder != 0.0).any())

    def update(self, i, old, new):
        if self.uniform:
            return new
        return np.where(i <= self.steps, new, old)

    def finish(self, old, new):
        if self.remainder.size == 1:
            return new
        return np.where(self.remainder != 0.0, new, old)


def fbm(p, detail, roughness, lacunarity, normalize):
    octaves = _Octaves(detail)
    fscale = amp = np.ones(1, np.float32)
    maxamp = np.zeros(1, np.float32)
    total = None
    for i in range(octaves.count + 1):
        t = snoise(_scaled(p, fscale) if i else p)
        t *= amp
        total = t if total is None else octaves.update(i, total, total + t)
        maxamp = octaves.update(i, maxamp, maxamp + amp)
        amp = octaves.update(i, amp, amp * roughness)
        fscale = octaves.update(i, fscale, fscale * lacunarity)
    result = 0.5 * total / maxamp + 0.5 if normalize else total
    if octaves.has_remainder:
        t = snoise(_scaled(p, fscale))
        total2 = total + t * amp
        if normalize:
            second = 0.5 * total2 / (maxamp + amp) + 0.5
        else:
            second = total2
        result = octaves.finish(result, result + octaves.remainder * (second - result))
    return result


def multi_fractal(p, detail, roughness, lacunarity):
    octaves = _Octaves(detail)
    value = pwr = np.ones(1, np.float32)
    for i in range(octaves.count + 1):
        value = octaves.update(i, value, value * (pwr * snoise(p) + 1.0))
        pwr = octaves.update(i, pwr, pwr * roughness)
        p = [octaves.update(i, x, x * lacunarity) for x in p]
    if octaves.has_remainder:
        value = octaves.finish(value, value * (octaves.remainder * pwr * snoise(p) + 1.0))
    return value


def hetero_terrain(p, detail, roughness, lacunarity, offset):
    octaves = _Octaves(detail)
    pwr = roughness
    # First unscaled octave of function, later octaves are scaled.
    value = offset + snoise(p)
    p = _scaled(p, lacunarity)
    for i in range(1, octaves.count + 1):
        increment = (snoise(p) + offset) * pwr * value
        value = octaves.update(i, value, value + increment)
        pwr = octaves.update(i, pwr, pwr * roughness)
        p = [octaves.update(i, x, x * lacunarity) for x in p]
    if octaves.has_remainder:
        increment = (snoise(p) + offset) * pwr * value
        value = octaves.finish(value, value + octaves.remainder * increment)
    return value


def hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain):
    octaves = _Octaves(detail)
    n = p[0].shape[0]
    pwr = np.ones(1, np.float32)
    value = np.zeros(n, np.float32)
    weight = np.ones(n, np.float32)
    active = np.ones(n, bool)
    for i in range(octaves.count + 1):
        active = active & (weight > 0.001)
        if not octaves.uniform:
            active &= i <= octaves.steps
        if not active.any():
            break
        w = np.minimum(weight, 1.0)
        signal = (snoise(p) + offset) * pwr
        value = np.where(active, value + w * signal, value)
        weight = np.where(active, w * gain * signal, weight)
        pwr = np.where(active, pwr * roughness, pwr)
        p = [np.where(active, x * lacunarity, x) for x in p]
    if octaves.has_remainder:
        w = np.minimum(weight, 1.0)
        signal = (snoise(p) + offset) * pwr
        last = np.where(weight > 0.001, value + octaves.remainder * w * signal, value)
        value = octaves.finish(value, last)
    return value


def ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain):
    octaves = _Octaves(detail)
    pwr = roughness
    signal = offset - np.abs(snoise(p))
    signal = signal * signal
    value = signal
    for i in range(1, octaves.count + 1):
        p = [octaves.update(i, x, x * lacunarity) for x in p]
        weight = saturate(signal * gain)
        new = offset - np.abs(snoise(p))
        new = new * new * weight
        signal = octaves.update(i, signal, new)
        value = octaves.update(i, value, value + signal * pwr)
        pwr = octaves.update(i, pwr, pwr * roughness)
    return value


@functools.lru_cache(maxsize=None)
def random_offset(dims, seed):
    """Offset of the coordinates in [100, 200], as a seed for distortion and colors."""
    s = np.array([seed], np.float32)
    if dims == 1:
        return (np.float32(100.0 + hashing.hash_floats(s)[0] * 100.0),)
    return tuple(
        np.float32(100.0 + hashing.hash_floats(s, np.array([i], np.float32))[0] * 100.0)
        for i in range(dims))


def _shifted(p, seed):
    return [x + o for x, o in zip(p, random_offset(len(p), float(seed)))]


def noise_texture(p, detail, roughness, lacunarity, offset, gain, distortion, type, normalize,
                  need_color):
    """Value and color, the color is None when it is not needed."""
    dims = len(p)
    if (distortion != 0.0).any():
        distorted = []
        for i in range(dims):
            noise = snoise(_shifted(p, i)) * distortion
            distorted.append(p[i] + np.where(distortion != 0.0, noise, np.float32(0.0)))
        p = distorted

    def noise(p):
        if type == "fBM":
            return fbm(p, detail, roughness, lacunarity, normalize)
        if type == "multifractal":
            return multi_fractal(p, detail, roughness, lacunarity)
        if type == "hybrid_multifractal":
            return hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain)
        if type == "ridged_multifractal":
            return ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain)
        if type == "hetero_terrain":
            return hetero_terrain(p, detail, roughness, lacunarity, offset)
        return np.zeros_like(p[0])

    value = noise(p)
    color = None
    if need_color:
        color = (value, noise(_shifted(p, dims)), noise(_shifted(p, dims + 1)))
    return value, color
