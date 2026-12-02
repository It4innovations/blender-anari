# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Image lookups (kernel/svm/image.h, kernel/device/cpu/image.h)."""

import numpy as np

from . import color as color_util
from .vec import saturate

_ROW_TYPES = {np.dtype(np.uint8): np.uint32, np.dtype(np.uint16): np.uint64,
              np.dtype(np.float16): np.uint64, np.dtype(np.float32): np.complex128}


class Texture:
    """Pixels (h, w, 4) prepared for lookups: a texel is one item of an array."""

    def __init__(self, pixels):
        pixels = np.asarray(pixels)
        if pixels.ndim == 2:
            pixels = pixels[:, :, None]
        if pixels.dtype not in _ROW_TYPES:
            pixels = pixels.astype(np.float32)
        if pixels.shape[2] != 4:
            one = np.array(255 if pixels.dtype == np.uint8 else
                           65535 if pixels.dtype == np.uint16 else 1, pixels.dtype)
            full = np.empty(pixels.shape[:2] + (4,), pixels.dtype)
            channels = pixels.shape[2]
            full[:, :, :3] = pixels[:, :, :3] if channels >= 3 else pixels[:, :, :1]
            full[:, :, 3] = pixels[:, :, 1] if channels == 2 else one
            pixels = full
        pixels = np.ascontiguousarray(pixels)
        self.height, self.width = pixels.shape[:2]
        self.dtype = pixels.dtype
        self.texels = pixels.view(_ROW_TYPES[pixels.dtype]).reshape(-1)

    def read(self, index):
        texels = self.texels[index].view(self.dtype).reshape(-1, 4)
        if self.dtype == np.uint8:
            texels = texels.astype(np.float32)
            texels *= np.float32(1.0 / 255.0)
        elif self.dtype == np.uint16:
            texels = texels.astype(np.float32)
            texels *= np.float32(1.0 / 65535.0)
        elif self.dtype == np.float16:
            texels = texels.astype(np.float32)
        return texels


def _split(x):
    """Integer and fraction, as `frac` of the kernel."""
    i = np.trunc(x)
    i -= x < 0.0
    return i.astype(np.int32), x - i


def _wrap(i, size, extension):
    if extension == "periodic":
        # Almost all coordinates are inside.
        if i.size and (i.min() < 0 or i.max() >= size):
            i = np.mod(i, np.int32(size))
        return i
    if extension == "mirror":
        m = np.abs(i + (i < 0)) % np.int32(2 * size)
        return np.where(m >= size, 2 * size - m - 1, m)
    return np.clip(i, 0, size - 1)


def _inside(i, size):
    return (i >= 0) & (i < size)


def _closest(texture, x, y, extension):
    ix, _ = _split(x)
    iy, _ = _split(y)
    w, h = texture.width, texture.height
    r = texture.read(_wrap(iy, h, extension).astype(np.intp) * w + _wrap(ix, w, extension))
    if extension == "black":
        r = r * (_inside(ix, w) & _inside(iy, h))[:, None]
    return r


def _linear(texture, x, y, extension):
    # A -0.5 offset is used to center the linear samples around the sample point.
    ix, tx = _split(x - 0.5)
    iy, ty = _split(y - 0.5)
    w, h = texture.width, texture.height
    if extension == "periodic":
        ix = _wrap(ix, w, extension)
        iy = _wrap(iy, h, extension)
    x0 = _wrap(ix, w, extension)
    x1 = _wrap(ix + 1, w, extension)
    row0 = _wrap(iy, h, extension).astype(np.intp) * w
    row1 = _wrap(iy + 1, h, extension).astype(np.intp) * w
    sx = 1.0 - tx
    sy = 1.0 - ty
    weights = [sy * sx, sy * tx, ty * sx, ty * tx]
    if extension == "black":
        in_x = (_inside(ix, w), _inside(ix + 1, w))
        in_y = (_inside(iy, h), _inside(iy + 1, h))
        masks = (in_y[0] & in_x[0], in_y[0] & in_x[1], in_y[1] & in_x[0], in_y[1] & in_x[1])
        weights = [weight * mask for weight, mask in zip(weights, masks)]
    result = texture.read(row0 + x0)
    result *= weights[0][:, None]
    for index, weight in ((row0 + x1, weights[1]), (row1 + x0, weights[2]),
                          (row1 + x1, weights[3])):
        texels = texture.read(index)
        texels *= weight[:, None]
        result += texels
    return result


def _spline_weights(t):
    return ((((-1.0 / 6.0) * t + 0.5) * t - 0.5) * t + (1.0 / 6.0),
            ((0.5 * t - 1.0) * t) * t + (2.0 / 3.0),
            ((-0.5 * t + 0.5) * t + 0.5) * t + (1.0 / 6.0),
            (1.0 / 6.0) * t * t * t)


def _cubic(texture, x, y, extension):
    ix, tx = _split(x - 0.5)
    iy, ty = _split(y - 0.5)
    w, h = texture.width, texture.height
    if extension == "periodic":
        ix = _wrap(ix, w, extension)
        iy = _wrap(iy, h, extension)
    u = _spline_weights(tx)
    v = _spline_weights(ty)
    if extension == "black":
        u = [weight * _inside(ix + k - 1, w) for k, weight in enumerate(u)]
        v = [weight * _inside(iy + k - 1, h) for k, weight in enumerate(v)]
    columns = [_wrap(ix + k - 1, w, extension) for k in range(4)]
    result = np.zeros((x.shape[0], 4), np.float32)
    for j in range(4):
        row = _wrap(iy + j - 1, h, extension).astype(np.intp) * w
        for k in range(4):
            texels = texture.read(row + columns[k])
            texels *= (v[j] * u[k])[:, None]
            result += texels
    return result


def interpolate(texture, u, v, interpolation, extension):
    """kernel_image_interp: rows of RGBA for coordinates of shape (n,)."""
    u, v = np.broadcast_arrays(u, v)
    x = u * np.float32(texture.width)
    y = v * np.float32(texture.height)
    # Coordinates which are not finite, or too large for integers, where the kernel has undefined
    # behavior.
    limit = np.float32(1e9)
    if not (np.abs(x).max(initial=0.0) < limit and np.abs(y).max(initial=0.0) < limit):
        x = np.where(np.abs(x) < limit, x, np.float32(0.0))
        y = np.where(np.abs(y) < limit, y, np.float32(0.0))
    if interpolation == "closest":
        return _closest(texture, x, y, extension)
    if interpolation == "linear":
        return _linear(texture, x, y, extension)
    return _cubic(texture, x, y, extension)


class Image:
    """What a node samples: a texture, or the textures of the UDIM tiles."""

    def __init__(self, texture=None, tiles=None, srgb=False, interpolation="linear",
                 extension="periodic", unassociate=False, ignore_alpha=False):
        self.texture = texture
        # Number of the tile (1001 ...) to texture, None for images without tiles.
        self.tiles = tiles
        self.srgb = srgb
        self.interpolation = interpolation
        self.extension = extension
        self.unassociate = unassociate
        self.ignore_alpha = ignore_alpha

    def sample(self, u, v, missing):
        """svm_image_texture: four floats."""
        u, v = np.broadcast_arrays(u, v)
        if self.tiles is not None:
            result = self._sample_tiles(u, v, missing)
        elif self.texture is None:
            return tuple(missing)
        else:
            result = interpolate(self.texture, u, v, self.interpolation, self.extension)
        rgba = [result[:, i] for i in range(4)]
        if self.ignore_alpha:
            rgba[3] = np.ones(1, np.float32)
        elif self.unassociate:
            alpha = rgba[3]
            mask = (alpha != 1.0) & (alpha != 0.0)
            if mask.any():
                divisor = np.where(mask, alpha, np.float32(1.0))
                rgba = [c / divisor for c in rgba[:3]] + [alpha]
        if self.srgb:
            rgba = [color_util.srgb_to_linear(c) for c in rgba[:3]] + [rgba[3]]
        return tuple(rgba)

    def _sample_tiles(self, u, v, missing):
        n = u.shape[0]
        limit = np.float32(1e6)
        u = np.where(np.abs(u) < limit, u, -limit)
        v = np.where(np.abs(v) < limit, v, -limit)
        tx = u.astype(np.int32)
        ty = v.astype(np.int32)
        valid = (tx >= 0) & (ty >= 0) & (tx < 10)
        tile = np.where(valid, 1001 + 10 * ty + tx, -1)
        result = np.empty((n, 4), np.float32)
        for c in range(4):
            result[:, c] = missing[c]
        for number, texture in self.tiles.items():
            if texture is None:
                continue
            index = np.flatnonzero(tile == number)
            if index.size:
                result[index] = interpolate(texture, u[index] - tx[index].astype(np.float32),
                                            v[index] - ty[index].astype(np.float32),
                                            self.interpolation, self.extension)
        return result


def box_weights(n, blend):
    """Weights of the three projections of a box for a normal in object space."""
    n = [np.abs(c) for c in n]
    total = n[0] + n[1] + n[2]
    x, y, z = (c / total for c in n)
    limit = 0.5 * (1.0 + blend)
    zero = np.float32(0.0)
    one = np.float32(1.0)
    only_x = (x > limit * (x + y)) & (x > limit * (x + z))
    only_y = (y > limit * (x + y)) & (y > limit * (y + z))
    only_z = (z > limit * (x + z)) & (z > limit * (y + z))
    if blend > 0.0:
        # In case of blending, mixes between two textures.
        no_z = z < (1.0 - limit) * (y + x)
        no_x = x < (1.0 - limit) * (y + z)
        no_y = y < (1.0 - limit) * (x + z)

        def part(a, b):
            return saturate((a / (a + b) - 0.5 * (1.0 - blend)) / blend)

        xy = part(x, y)
        yz = part(y, z)
        xz = part(x, z)
        # The last case is a mix between three.
        three = [((2.0 - limit) * c + (limit - 1.0)) / (2.0 * limit - 1.0) for c in (x, y, z)]
        wx = np.where(no_z, xy, np.where(no_x, zero, np.where(no_y, xz, three[0])))
        wy = np.where(no_z, 1.0 - xy, np.where(no_x, yz, np.where(no_y, zero, three[1])))
        wz = np.where(no_z, zero, np.where(no_x, 1.0 - yz, np.where(no_y, 1.0 - xz, three[2])))
    else:
        # Desperate mode, no valid choice anyway, fall back to one side.
        wx, wy, wz = np.ones_like(x), np.zeros_like(x), np.zeros_like(x)
    wx = np.where(only_x, one, np.where(only_y | only_z, zero, wx))
    wy = np.where(only_x, zero, np.where(only_y, one, np.where(only_z, zero, wy)))
    wz = np.where(only_x | only_y, zero, np.where(only_z, one, wz))
    return wx, wy, wz


def sample_box(image, co, normal, blend, missing):
    weights = box_weights(normal, blend)
    # Map so that no textures are flipped, rotation is somewhat arbitrary.
    uvs = ((np.where(normal[0] < 0.0, 1.0 - co[1], co[1]), co[2]),
           (np.where(normal[1] > 0.0, 1.0 - co[0], co[0]), co[2]),
           (np.where(normal[2] > 0.0, 1.0 - co[1], co[1]), co[0]))
    n = max(c.size for c in (*co, *normal))
    result = [np.zeros(n, np.float32) for _ in range(4)]
    for weight, (u, v) in zip(weights, uvs):
        weight = np.broadcast_to(weight, (n,))
        index = np.flatnonzero(weight > 0.0)
        if index.size == 0:
            continue
        u = np.broadcast_to(u, (n,))[index]
        v = np.broadcast_to(v, (n,))[index]
        rgba = image.sample(u, v, [m if m.size == 1 else m[index] for m in missing])
        for c in range(4):
            result[c][index] += weight[index] * rgba[c]
    return tuple(result)
