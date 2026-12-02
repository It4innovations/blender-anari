# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Functions of the Cycles kernel for arrays of values, as the flattening of materials needs them.

On top of the functions of the evaluator, plus a port of ``util/transform.h``. Numbers are arrays
of any shape, colors of shape (n, 3), both float32.
"""

from __future__ import annotations

import math

import numpy as np

from ..svm import color, vec
from ..svm.nodes import _MATH as MATH

FLT_MAX = float(np.finfo(np.float32).max)

# --------------------------------------------------------------------
# Numbers. Minimum and maximum are the ones of the kernel, also for NaN.


def fmin(a, b):
    return np.where(a < b, a, b)


def fmax(a, b):
    return np.where(a > b, a, b)


def clamp(x, low, high):
    return fmin(fmax(x, low), high)


def saturate(x):
    return clamp(x, 0.0, 1.0)


def svm_math(math_type, a, b, c):
    """`svm_math`. The operands are numbers or arrays, which are broadcast."""
    function = MATH.get(math_type)
    a, b, c = np.broadcast_arrays(*(np.asarray(x, dtype=np.float32) for x in (a, b, c)))
    if function is None:
        return np.zeros_like(a)
    with np.errstate(all="ignore"):
        return np.asarray(function(a, b, c), dtype=np.float32)


# --------------------------------------------------------------------
# Colors. The evaluator has a color as a tuple of its channels.


def _channels(colors):
    return tuple(colors[:, i] for i in range(3))


def _joined(channels):
    return np.stack(np.broadcast_arrays(*channels), axis=1).astype(np.float32)


def srgb_to_linear(c):
    with np.errstate(all="ignore"):
        return color.srgb_to_linear(np.asarray(c, dtype=np.float32)).astype(np.float32)


def hue_saturation(colors, hue, saturation, value, fac):
    """`svm_node_hsv`."""
    with np.errstate(all="ignore"):
        h, s, v = color.rgb_to_hsv(_channels(colors))
        rgb = _joined(color.hsv_to_rgb((vec.fract(h + hue + 0.5), saturate(s * saturation),
                                        v * value)))
        return fmax(fac * rgb + (1.0 - fac) * colors, 0.0)


def svm_mix(blend, t, a, b):
    """`svm_mix` for a constant factor and colors of shape (n, 3) or (3,)."""
    a, b = np.broadcast_arrays(*(np.atleast_2d(np.asarray(x, dtype=np.float32)) for x in (a, b)))
    with np.errstate(all="ignore"):
        result = color.mix_color(blend, np.float32(t), _channels(a), _channels(b))
        return _joined(result)


def gamma_color(colors, gamma):
    with np.errstate(all="ignore"):
        return _joined(color.gamma(_channels(colors), np.float32(gamma)))


def brightness_contrast(colors, brightness, contrast):
    return _joined(color.brightness_contrast(_channels(colors), brightness, contrast))


def rgb_ramp_lookup(table, f, interpolate, extrapolate):
    """`rgb_ramp_lookup` at positions of shape (n,), for a table of shape (size, 3)."""
    return np.stack([color.ramp_lookup(table[:, i], f, interpolate, extrapolate)
                     for i in range(3)], axis=1)


def float_ramp_lookup(table, f, interpolate, extrapolate):
    """`float_ramp_lookup` at positions of any shape, for a table of shape (size,)."""
    return color.ramp_lookup(table, f, interpolate, extrapolate)


# --------------------------------------------------------------------
# Transforms: arrays of shape (3, 4).


_IDENTITY = np.eye(3, 4, dtype=np.float32)


def transform_identity():
    # A copy is a tenth of the time of `np.eye`, and materials are made of many of them.
    return _IDENTITY.copy()


def transform_translate(t):
    tfm = transform_identity()
    tfm[:, 3] = t
    return tfm


def transform_scale(scale):
    tfm = np.zeros((3, 4), dtype=np.float32)
    tfm[0, 0], tfm[1, 1], tfm[2, 2] = scale
    return tfm


def transform_euler(euler):
    """Rotation about X, then Y, then Z."""
    cx, cy, cz = (math.cos(a) for a in euler)
    sx, sy, sz = (math.sin(a) for a in euler)
    rx = np.array(((1, 0, 0, 0), (0, cx, -sx, 0), (0, sx, cx, 0)), dtype=np.float32)
    ry = np.array(((cy, 0, sy, 0), (0, 1, 0, 0), (-sy, 0, cy, 0)), dtype=np.float32)
    rz = np.array(((cz, -sz, 0, 0), (sz, cz, 0, 0), (0, 0, 1, 0)), dtype=np.float32)
    return transform_multiply(rz, ry, rx)


def transform_multiply(*transforms):
    result = transforms[0]
    for tfm in transforms[1:]:
        product = result[:, :3] @ tfm
        product[:, 3] += result[:, 3]
        result = product
    return result


def transform_inverse(tfm):
    tfm = np.asarray(tfm, dtype=np.float32)
    m = tfm[:, :3].copy()
    with np.errstate(all="ignore"):
        det = np.dot(m[:, 0], np.cross(m[:, 1], m[:, 2]))
        if det == 0.0:
            # Degenerate (a scale of 0 on some axis): invert it anyway with a tweak.
            m += np.eye(3, dtype=np.float32) * np.float32(1e-8)
            det = np.dot(m[:, 0], np.cross(m[:, 1], m[:, 2]))
            if det == 0.0:
                det = np.float32(FLT_MAX)
        result = np.zeros((3, 4), dtype=np.float32)
        result[:, :3] = np.stack((np.cross(m[:, 1], m[:, 2]),
                                  np.cross(m[:, 2], m[:, 0]),
                                  np.cross(m[:, 0], m[:, 1]))) / det
        result[:, 3] = 0.0 - result[:, :3] @ tfm[:, 3]
    return result


def transform_transposed_inverse(tfm):
    result = np.zeros((3, 4), dtype=np.float32)
    result[:, :3] = transform_inverse(tfm)[:, :3].T
    return result


def transform_points(tfm, points):
    return points[:, :3] @ tfm[:, :3].T + tfm[:, 3]


def mapping_transform(mapping_type, location, rotation, scale):
    """Transform of a Mapping node (`MappingNode` of Cycles)."""
    rot = transform_euler(rotation)
    if mapping_type in ("point", "texture"):
        tfm = transform_multiply(
            transform_translate(location), rot, transform_scale(scale))
        return tfm if mapping_type == "point" else transform_inverse(tfm)
    if mapping_type == "vector":
        return transform_multiply(rot, transform_scale(scale))
    return rot


def texture_mapping(values):
    """Transform of the texture mapping of a node itself (`TextureMapping::compute_transform` of
    Cycles) from the values of the node, None when it does nothing."""
    translation = tuple(values.get("tex_mapping.translation", (0.0, 0.0, 0.0)))
    rotation = tuple(values.get("tex_mapping.rotation", (0.0, 0.0, 0.0)))
    scale = tuple(values.get("tex_mapping.scale", (1.0, 1.0, 1.0)))
    axes = tuple(values.get("tex_mapping." + name + "_mapping", name) for name in "xyz")
    if (translation == (0.0, 0.0, 0.0) and rotation == (0.0, 0.0, 0.0) and
            scale == (1.0, 1.0, 1.0) and axes == ("x", "y", "z") and
            not values.get("tex_mapping.use_minmax", False)):
        return None

    axis_matrix = np.zeros((3, 4), dtype=np.float32)
    for row, axis in enumerate(axes):
        if axis != "none":
            axis_matrix[row, "xyz".index(axis)] = 1.0

    mapping_type = values.get("tex_mapping.type", "texture")
    if mapping_type in ("texture", "normal"):
        # Keep the matrix invertible.
        scale = tuple((-1e-5 if s < 0.0 else 1e-5) if abs(s) < 1e-5 else s for s in scale)
    if mapping_type == "normal":
        # No translation for normals, and inverse transpose.
        tfm = transform_transposed_inverse(
            mapping_transform("vector", translation, rotation, scale))
    else:
        tfm = mapping_transform(mapping_type, translation, rotation, scale)
    # Projection last.
    return transform_multiply(tfm, axis_matrix)
