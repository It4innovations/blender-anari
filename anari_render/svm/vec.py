# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Math of the kernel on numpy arrays (util/math_base.h, math_float3.h, transform.h).

A float is a float32 array of shape ``(n,)`` or ``(1,)`` (the same for all points), a vector is a
tuple of three of them. Everything broadcasts. Numbers of Python do not change the precision.
"""

import math

import numpy as np

PI = math.pi
TWO_PI = 2.0 * math.pi
HALF_PI = 0.5 * math.pi
FLT_MAX = 3.4028234663852886e38
FLT_EPSILON = 1.1920929e-07


def const(value):
    return np.array([value], np.float32)


ZERO = const(0.0)
ONE = const(1.0)
ZERO3 = (ZERO, ZERO, ZERO)
ONE3 = (ONE, ONE, ONE)
for _array in (ZERO, ONE):
    _array.flags.writeable = False


def const3(value):
    return tuple(const(v) for v in value)


def is_uniform(*arrays):
    return all(a.size == 1 for a in arrays)


def saturate(a):
    return np.minimum(np.maximum(a, 0.0), 1.0)


def clamp(a, low, high):
    return np.minimum(np.maximum(a, low), high)


def mix(a, b, t):
    return a + t * (b - a)


def endvalue_preserving_mix(a, b, t):
    return (1.0 - t) * a + t * b


def safe_divide(a, b):
    return np.where(b != 0.0, a / b, np.float32(0.0))


def fract(a):
    return a - np.floor(a)


def wrap(value, high, low):
    size = high - low
    return np.where(size != 0.0, value - size * np.floor((value - low) / size), low)


def pingpong(a, b):
    return np.where(b != 0.0, np.abs(fract((a - b) / (b * 2.0)) * b * 2.0 - b), np.float32(0.0))


def smoothmin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    low = np.minimum(a, b)
    return np.where(k != 0.0, low - h * h * h * k * (1.0 / 6.0), low)


def sign(a):
    return np.where(a < 0.0, np.float32(-1.0), np.float32(1.0))


def compatible_sign(a):
    return np.where(a == 0.0, np.float32(0.0), sign(a))


def to_int(a):
    """float_to_int, truncates."""
    return a.astype(np.int32)


def compatible_pow(x, y):
    r = np.power(x, y)
    r = np.where(x == 0.0, np.float32(0.0), r)
    return np.where(y == 0.0, np.float32(1.0), r)


def safe_pow(a, b):
    return np.where((a < 0.0) & (b != np.trunc(b)), np.float32(0.0), compatible_pow(a, b))


def safe_log(a, b):
    return np.where((a <= 0.0) | (b <= 0.0), np.float32(0.0), safe_divide(np.log(a), np.log(b)))


def safe_modulo(a, b):
    return np.where(b != 0.0, np.fmod(a, b), np.float32(0.0))


def safe_floored_modulo(a, b):
    return np.where(b != 0.0, a - np.floor(a / b) * b, np.float32(0.0))


def safe_sqrt(a):
    return np.sqrt(np.maximum(a, 0.0))


def inverse_sqrt(a):
    return np.where(a > 0.0, 1.0 / np.sqrt(a), np.float32(0.0))


def safe_asin(a):
    return np.arcsin(clamp(a, -1.0, 1.0))


def safe_acos(a):
    return np.arccos(clamp(a, -1.0, 1.0))


def smoothstep(edge0, edge1, x):
    t = (x - edge0) / (edge1 - edge0)
    result = (3.0 - 2.0 * t) * (t * t)
    result = np.where(x >= edge1, np.float32(1.0), result)
    return np.where(x < edge0, np.float32(0.0), result)


def smoothstep01(x):
    """smoothstep(0, 1, x), which is exact with a clamp."""
    t = saturate(x)
    return (3.0 - 2.0 * t) * (t * t)


def cubic_interp(a, b, c, d, x):
    return 0.5 * (((d + 3.0 * (b - c) - a) * x + (2.0 * a - 5.0 * b + 4.0 * c - d)) * x +
                  (c - a)) * x + b


# Vectors.

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a):
    return np.sqrt(dot(a, a))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, b):
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def neg(a):
    return (-a[0], -a[1], -a[2])


def each(function, *vectors):
    """Apply a function of floats to the components."""
    return tuple(function(*components) for components in zip(*vectors))


def select(mask, a, b):
    return tuple(np.where(mask, x, y) for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def safe_normalize(a, fallback=None):
    t = length(a)
    inverse = 1.0 / t
    if fallback is None:
        fallback = a
    return select(t != 0.0, scale(a, inverse), fallback)


def normalize(a):
    return scale(a, 1.0 / length(a))


def average(a):
    return (a[0] + a[1] + a[2]) * (1.0 / 3.0)


def mix3(a, b, t):
    return tuple(mix(x, y, t) for x, y in zip(a, b))


def reflect(incident, normal):
    d = 2.0 * dot(incident, normal)
    return tuple(i - n * d for i, n in zip(incident, normal))


def refract(incident, normal, eta):
    d = dot(normal, incident)
    k = 1.0 - eta * eta * (1.0 - d * d)
    factor = eta * d + np.sqrt(k)
    return select(k < 0.0, ZERO3, tuple(eta * i - factor * n for i, n in zip(incident, normal)))


def project(v, p):
    len_squared = dot(p, p)
    return select(len_squared != 0.0, scale(p, dot(v, p) / len_squared), ZERO3)


# Transforms: three rows of four floats.

def transform_from_array(matrix):
    """Rows of a transform, of 12 numbers or an array (3, 4) or (4, 4), for all points."""
    m = np.asarray(matrix, np.float32).reshape(-1, 4)
    return tuple(tuple(const(m[i, j]) for j in range(4)) for i in range(3))


def transform_point(t, p):
    return tuple(p[0] * r[0] + p[1] * r[1] + p[2] * r[2] + r[3] for r in t)


def transform_direction(t, p):
    return tuple(p[0] * r[0] + p[1] * r[1] + p[2] * r[2] for r in t)


def transform_direction_transposed(t, p):
    return tuple(p[0] * t[0][i] + p[1] * t[1][i] + p[2] * t[2][i] for i in range(3))


def invert_matrix(matrix):
    """Inverse of (..., 3, 4) transforms, float32."""
    m = np.asarray(matrix, np.float64)
    full = np.zeros(m.shape[:-2] + (4, 4))
    full[..., :3, :] = m[..., :3, :]
    full[..., 3, 3] = 1.0
    try:
        inverse = np.linalg.inv(full)
    except np.linalg.LinAlgError:
        inverse = np.linalg.pinv(full)
    return inverse[..., :3, :].astype(np.float32)


def euler_to_transform(euler):
    cx, cy, cz = (np.cos(c) for c in euler)
    sx, sy, sz = (np.sin(c) for c in euler)
    return ((cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz, ZERO),
            (cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz, ZERO),
            (-sy, cy * sx, cy * cx, ZERO))


def rotate_around_axis(p, axis, angle):
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1.0 - c
    ax, ay, az = axis
    return (((c + t * ax * ax) * p[0]) + ((t * ax * ay - az * s) * p[1]) +
            ((t * ax * az + ay * s) * p[2]),
            ((t * ax * ay + az * s) * p[0]) + ((c + t * ay * ay) * p[1]) +
            ((t * ay * az - ax * s) * p[2]),
            ((t * ax * az - ay * s) * p[0]) + ((t * ay * az + ax * s) * p[1]) +
            ((c + t * az * az) * p[2]))


# Projections.

def direction_to_spherical(d):
    return safe_acos(d[2]), np.arctan2(d[1], d[0])


def direction_to_equirectangular(d):
    u = (np.arctan2(d[1], d[0]) - PI) / -TWO_PI
    v = (np.arccos(clamp(d[2] / length(d), -1.0, 1.0)) - PI) / -PI
    zero = (d[0] == 0.0) & (d[1] == 0.0) & (d[2] == 0.0)
    if zero.any():
        u = np.where(zero, np.float32(0.0), u)
        v = np.where(zero, np.float32(0.0), v)
    return u, v


def direction_to_mirrorball(d):
    y = d[1] - 1.0
    div = 2.0 * np.sqrt(np.maximum(-0.5 * y, 0.0))
    inverse = np.where(div > 0.0, 1.0 / div, np.float32(1.0))
    return 0.5 * (d[0] * inverse + 1.0), 0.5 * (d[2] * inverse + 1.0)


def map_to_tube(co):
    size = np.sqrt(co[0] * co[0] + co[1] * co[1])
    valid = size > 0.0
    u = (1.0 - (np.arctan2(co[0] / size, co[1] / size) / PI)) * 0.5
    v = (co[2] + 1.0) * 0.5
    return np.where(valid, u, np.float32(0.0)), np.where(valid, v, np.float32(0.0))


def map_to_sphere(co):
    squared = dot(co, co)
    valid = squared > 0.0
    pole = (co[0] == 0.0) & (co[1] == 0.0)
    u = np.where(pole, np.float32(0.0), 0.5 - np.arctan2(co[0], co[1]) * (0.5 / PI))
    v = 1.0 - safe_acos(co[2] / np.sqrt(squared)) * (1.0 / PI)
    return np.where(valid, u, np.float32(0.0)), np.where(valid, v, np.float32(0.0))


def precise_angle(a, b):
    return 2.0 * np.arctan2(length(sub(a, b)), length(add(a, b)))
