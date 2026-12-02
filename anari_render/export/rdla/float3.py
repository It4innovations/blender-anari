# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0
#
# The color, transform and texture mapping functions are ports of Cycles (util/color.h,
# util/transform.h, scene/shader_nodes.cpp).

"""32-bit float arithmetic of Cycles: what is written to the text are the numbers of 32-bit
floats. A float3 is a tuple of three numpy.float32. Python floats in an operation with them are
32-bit floats too (NEP 50), as the constants of the C++ code.
"""

from __future__ import annotations

import numpy as np

F = np.float32

M_PI_F = F(3.1415926535897932)
M_PI_2_F = F(1.5707963267948966)
M_1_PI_F = F(0.3183098861837067)
M_2PI_F = F(6.2831853071795864)
FLT_MAX = np.finfo(np.float32).max

ZERO3 = (F(0.0), F(0.0), F(0.0))
ONE3 = (F(1.0), F(1.0), F(1.0))


# Formatting.

def number(value):
    return "%.9g" % float(value)


def rgb(value):
    return "Rgb(%.9g, %.9g, %.9g)" % (float(value[0]), float(value[1]), float(value[2]))


def vec3(value):
    return "Vec3(%.9g, %.9g, %.9g)" % (float(value[0]), float(value[1]), float(value[2]))


def vec2(value):
    return "Vec2(%.9g, %.9g)" % (float(value[0]), float(value[1]))


# Floats. The ones which are functions of the C library are correctly rounded.

def fmin(a, b):
    return a if a < b else b


def fmax(a, b):
    return a if a > b else b


def fclamp(a, low, high):
    return F(fmin(fmax(a, low), high))


def mix(a, b, t):
    return a + t * (b - a)


def sqr(a):
    return a * a


def fsin(a):
    return F(np.sin(np.float64(a)))


def fcos(a):
    return F(np.cos(np.float64(a)))


def ftan(a):
    return F(np.tan(np.float64(a)))


def facos(a):
    return F(np.arccos(np.float64(a)))


def fexp(a):
    return F(np.exp(np.float64(a)))


def flog(a):
    return F(np.log(np.float64(a)))


def fsqrt(a):
    return F(np.sqrt(F(a)))


def fpow(a, b):
    return F(np.power(np.float64(a), np.float64(b)))


def ffmod(a, b):
    return F(np.fmod(F(a), F(b)))


def ffloor(a):
    return F(np.floor(F(a)))


# The same functions for arrays.

def array_function(function):
    return lambda a: function(a.astype(np.float64)).astype(np.float32)


array_sin = array_function(np.sin)
array_cos = array_function(np.cos)
array_acos = array_function(np.arccos)
array_exp = array_function(np.exp)


# float3.

def float3(x, y=None, z=None):
    if y is None:
        x = F(x)
        return (x, x, x)
    return (F(x), F(y), F(z))


def is_uniform(a):
    return bool(a[0] == a[1] and a[1] == a[2])


def is_zero(a):
    return bool(a[0] == 0.0 and a[1] == 0.0 and a[2] == 0.0)


def equal3(a, b):
    return bool(a[0] == b[0] and a[1] == b[1] and a[2] == b[2])


def luminance(a):
    return F(0.2126) * a[0] + F(0.7152) * a[1] + F(0.0722) * a[2]


def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul3(a, b):
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def scale3(a, f):
    f = F(f)
    return (a[0] * f, a[1] * f, a[2] * f)


def div3(a, f):
    f = F(f)
    return (a[0] / f, a[1] / f, a[2] / f)


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def len3(a):
    return np.sqrt(dot3(a, a))


def cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _fused(a, b, c, d):
    """a * b - c * d, with the first product not rounded (a fused multiply and subtract)."""
    return F(np.float64(a) * np.float64(b) - np.float64(c * d))


def _cross3_fused(a, b):
    return (_fused(a[1], b[2], a[2], b[1]),
            _fused(a[2], b[0], a[0], b[2]),
            _fused(a[0], b[1], a[1], b[0]))


def mix3(a, b, t):
    t = F(t)
    return (mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t))


def min3(a, b):
    return (fmin(a[0], b[0]), fmin(a[1], b[1]), fmin(a[2], b[2]))


def max3(a, b):
    return (fmax(a[0], b[0]), fmax(a[1], b[1]), fmax(a[2], b[2]))


def clamp3(a, low, high):
    return min3(max3(a, low), high)


def saturate3(a):
    return clamp3(a, ZERO3, ONE3)


def reduce_min(a):
    return fmin(fmin(a[0], a[1]), a[2])


def reduce_max(a):
    return fmax(fmax(a[0], a[1]), a[2])


def safe_normalize(a):
    t = len3(a)
    return scale3(a, 1.0 / t) if t != 0.0 else a


def map3(function, a):
    return (function(a[0]), function(a[1]), function(a[2]))


def rgb_to_hsv(color):
    cmax = fmax(color[0], fmax(color[1], color[2]))
    cmin = fmin(color[0], fmin(color[1], color[2]))
    cdelta = cmax - cmin
    s = cdelta / cmax if cmax != 0.0 else F(0.0)
    h = F(0.0)
    if s != 0.0:
        c = div3(sub3((cmax, cmax, cmax), color), cdelta)
        if color[0] == cmax:
            h = c[2] - c[1]
        elif color[1] == cmax:
            h = 2.0 + c[0] - c[2]
        else:
            h = 4.0 + c[1] - c[0]
        h = h / F(6.0)
        if h < 0.0:
            h = h + F(1.0)
    return (h, s, cmax)


def hsv_to_rgb(hsv):
    h, s, v = hsv
    if s == 0.0:
        return (v, v, v)
    if h == 1.0:
        h = F(0.0)
    h = h * F(6.0)
    i = ffloor(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - (s * f))
    t = v * (1.0 - (s * (1.0 - f)))
    if i == 0.0:
        return (v, t, p)
    if i == 1.0:
        return (q, v, p)
    if i == 2.0:
        return (p, v, t)
    if i == 3.0:
        return (p, q, v)
    if i == 4.0:
        return (t, p, v)
    return (v, p, q)


# Transforms, three rows of four.

IDENTITY = ((F(1), F(0), F(0), F(0)), (F(0), F(1), F(0), F(0)), (F(0), F(0), F(1), F(0)))


def _transform(*values):
    values = [F(value) for value in values]
    return (tuple(values[0:4]), tuple(values[4:8]), tuple(values[8:12]))


def transform_scale(s):
    return _transform(s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0)


def transform_translate(t):
    return _transform(1, 0, 0, t[0], 0, 1, 0, t[1], 0, 0, 1, t[2])


def _transform_rotate(angle, axis):
    s = fsin(angle)
    c = fcos(angle)
    t = F(1.0) - c
    # The compiler folds this for the unit axes, and 1 - c + c is one then (/fp:fast).
    x, y, z = axis

    def diagonal(component):
        return F(1.0) if component else c

    return _transform(
        diagonal(x), x * y * t - s * z, x * z * t + s * y, 0,
        y * x * t + s * z, diagonal(y), y * z * t - s * x, 0,
        z * x * t - s * y, z * y * t + s * x, diagonal(z), 0)


def transform_euler(euler):
    """Euler is assumed to be in XYZ order."""
    return transform_multiply(
        transform_multiply(_transform_rotate(euler[2], (0, 0, 1)),
                           _transform_rotate(euler[1], (0, 1, 0))),
        _transform_rotate(euler[0], (1, 0, 0)))


def _dot4(a, b):
    return (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])


def transform_multiply(a, b):
    columns = ((b[0][0], b[1][0], b[2][0], F(0.0)),
               (b[0][1], b[1][1], b[2][1], F(0.0)),
               (b[0][2], b[1][2], b[2][2], F(0.0)),
               (b[0][3], b[1][3], b[2][3], F(1.0)))
    return tuple(tuple(_dot4(row, column) for column in columns) for row in a)


def transform_inverse(tfm):
    x, y, z, w = ((tfm[0][i], tfm[1][i], tfm[2][i]) for i in range(4))
    det = dot3(x, _cross3_fused(y, z))
    if det == 0.0:
        # Matrix is degenerate (e.g. 0 scale on some axis), ideally we should never be in this
        # situation, but try to invert it anyway with tweak.
        x = (x[0] + F(1e-8), x[1], x[2])
        y = (y[0], y[1] + F(1e-8), y[2])
        z = (z[0], z[1], z[2] + F(1e-8))
        det = dot3(x, cross3(y, z))
        if det == 0.0:
            det = FLT_MAX
    rows = (div3(_cross3_fused(y, z), det), div3(_cross3_fused(z, x), det),
            div3(_cross3_fused(x, y), det))
    return tuple(row + (-dot3(row, w),) for row in rows)


def transform_transposed_inverse(tfm):
    i = transform_inverse(tfm)
    return tuple((i[0][row], i[1][row], i[2][row], F(0.0)) for row in range(3))


class TextureMapping:
    """A mapping of texture coordinates which changes nothing yet."""

    AXES = {"none": 0, "x": 1, "y": 2, "z": 3}

    def __init__(self):
        self.translation = ZERO3
        self.rotation = ZERO3
        self.scale = ONE3
        self.use_minmax = False
        self.type = "point"
        self.axes = (1, 2, 3)

    @staticmethod
    def of_node(node):
        """The mapping a texture node has itself."""
        mapping = TextureMapping()
        mapping.translation = float3(*node["tex_mapping.translation"])
        mapping.rotation = float3(*node["tex_mapping.rotation"])
        mapping.scale = float3(*node["tex_mapping.scale"])
        mapping.use_minmax = bool(node["tex_mapping.use_minmax"])
        mapping.type = node["tex_mapping.type"]
        mapping.axes = tuple(TextureMapping.AXES[node["tex_mapping." + name]]
                             for name in ("x_mapping", "y_mapping", "z_mapping"))
        return mapping

    def skip(self):
        return (is_zero(self.translation) and is_zero(self.rotation) and
                equal3(self.scale, ONE3) and self.axes == (1, 2, 3) and not self.use_minmax)

    def compute_transform(self):
        projection = tuple(tuple(F(1.0 if axis == column + 1 else 0.0) for column in range(4))
                           for axis in self.axes)
        scale = self.scale
        if self.type in {"texture", "normal"}:
            # Keep matrix invertible.
            scale = tuple((F(-1.0) if s < 0.0 else F(1.0)) * F(1e-5) if abs(s) < F(1e-5) else s
                          for s in scale)
        smat = transform_scale(scale)
        rmat = transform_euler(self.rotation)
        if self.type in {"texture", "point"}:
            mat = transform_multiply(
                transform_multiply(transform_translate(self.translation), rmat), smat)
            if self.type == "texture":
                # Inverse transform on texture coordinate gives forward transform on texture.
                mat = transform_inverse(mat)
        else:
            # No translation for vectors.
            mat = transform_multiply(rmat, smat)
            if self.type == "normal":
                # No translation for normals, and inverse transpose.
                mat = transform_transposed_inverse(mat)
        # Projection last.
        return transform_multiply(mat, projection)
