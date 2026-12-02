# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Procedural textures of Cycles whose formulas are simple enough for nodes of MaterialX: the
checker texture (kernel/svm/checker.h) and the gradient texture (kernel/svm/gradient.h).

The functions take the ``Builder`` of the document and the values of the inputs.
"""

from __future__ import annotations

import math

from .values import COLOR3, VECTOR3, constant


def checker(b, vector, scale):
    """Fac of the checker texture: 1 where the cells of x, y and z have parities which agree as
    (x even == y even) == z odd, else 0."""
    p = b.mul(vector, scale)
    # Avoid precision issues on unit coordinates.
    p = b.mul(b.add(p, constant(0.000001)), constant(0.999999))
    parities = [b.binary("modulo", b.abs(b.floor(c)), constant(2.0),
                         lambda x, y: x - y * math.floor(x / y))
                for c in b.components(b.convert(p, VECTOR3))]
    same_xy = b.one_minus(b.abs(b.sub(parities[0], parities[1])))
    return b.one_minus(b.abs(b.sub(same_xy, parities[2])))


def checker_color(b, fac, color1, color2):
    return b.mix(b.convert(color2, COLOR3), b.convert(color1, COLOR3), fac)


def gradient(b, vector, kind):
    """Fac of the gradient texture, clamped to [0, 1]; None for an unknown type."""
    x, y, z = b.components(b.convert(vector, VECTOR3))
    zero = constant(0.0)
    if kind == "linear":
        f = x
    elif kind == "quadratic":
        r = b.maximum(x, zero)
        f = b.mul(r, r)
    elif kind == "easing":
        r = b.saturate(x)
        t = b.mul(r, r)
        f = b.sub(b.mul(t, constant(3.0)), b.mul(b.mul(t, r), constant(2.0)))
    elif kind == "diagonal":
        f = b.mul(b.add(x, y), constant(0.5))
    elif kind == "radial":
        angle = b.fold(lambda p, q: math.atan2(p, q), "float", y, x)
        if angle is None:
            angle = b.node("atan2", "float", (("iny", y), ("inx", x)))
        f = b.add(b.mul(angle, constant(1.0 / (2.0 * math.pi))), constant(0.5))
    elif kind in {"quadratic_sphere", "spherical"}:
        # Bias a little for unit vectors, to get exactly zero.
        r = b.maximum(b.sub(constant(0.999999), b.length(b.combine(VECTOR3, (x, y, z)))), zero)
        f = b.mul(r, r) if kind == "quadratic_sphere" else r
    else:
        return None
    return b.saturate(f)
