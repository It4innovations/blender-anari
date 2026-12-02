# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Math of the nodes for constant folding, with 32 bit floats as the kernel of Cycles has it.

Port of ``kernel/svm/math_util.h``, ``color_util.h``, ``mapping_util.h``, ``ramp_util.h``,
``boolean_math.h`` and ``integer_math.h`` for single values. Floats are ``numpy.float32``, colors
and vectors arrays of three of them.
"""

from __future__ import annotations

import numpy as np

F = np.float32

FLT_EPSILON = F(1.1920929e-07)

BLACKBODY_TABLE_R = np.array((
    (1.61919106e+03, -2.05010916e-03, 5.02995757e+00),
    (2.48845471e+03, -1.11330907e-03, 3.22621544e+00),
    (3.34143193e+03, -4.86551192e-04, 1.76486769e+00),
    (4.09461742e+03, -1.27446582e-04, 7.25731635e-01),
    (4.67028036e+03, 2.91258199e-05, 1.26703442e-01),
    (4.59509185e+03, 2.87495649e-05, 1.50345020e-01),
    (3.78717450e+03, 9.35907826e-06, 3.99075871e-01)), F)

BLACKBODY_TABLE_G = np.array((
    (-4.88999748e+02, 6.04330754e-04, -7.55807526e-02),
    (-7.55994277e+02, 3.16730098e-04, 4.78306139e-01),
    (-1.02363977e+03, 1.20223470e-04, 9.36662319e-01),
    (-1.26571316e+03, 4.87340896e-06, 1.27054498e+00),
    (-1.42529332e+03, -4.01150431e-05, 1.43972784e+00),
    (-1.17554822e+03, -2.16378048e-05, 1.30408023e+00),
    (-5.00799571e+02, -4.59832026e-06, 1.09098763e+00)), F)

BLACKBODY_TABLE_B = np.array((
    (5.96945309e-11, -4.85742887e-08, -9.70622247e-05, -4.07936148e-03),
    (2.40430366e-11, 5.55021075e-08, -1.98503712e-04, 2.89312858e-02),
    (-1.40949732e-11, 1.89878968e-07, -3.56632824e-04, 9.10767778e-02),
    (-3.61460868e-11, 2.84822009e-07, -4.93211319e-04, 1.56723440e-01),
    (-1.97075738e-11, 1.75359352e-07, -2.50542825e-04, -2.22783266e-02),
    (-1.61997957e-13, -1.64216008e-08, 3.86216271e-04, -7.38077418e-01),
    (6.72650283e-13, -2.73078809e-08, 4.24098264e-04, -7.52335691e-01)), F)


def float3(value):
    return np.array(value, F)


def saturate(value):
    return np.minimum(np.maximum(value, F(0.0)), F(1.0))


def interp(a, b, t):
    return a + t * (b - a)


def safe_divide(a, b):
    return F(a / b) if b != 0.0 else F(0.0)


def safe_divide3(a, b):
    return float3([safe_divide(x, y) for x, y in zip(a, b)])


def safe_pow(a, b):
    if a < 0.0 and b != np.trunc(b):
        return F(0.0)
    if b == 0.0:
        # x^0 -> 1, including 0^0.
        return F(1.0)
    if a == 0.0:
        return F(0.0)
    return np.power(a, b)


def safe_log(a, b):
    if a <= 0.0 or b <= 0.0:
        return F(0.0)
    return safe_divide(np.log(a), np.log(b))


def safe_normalize(a):
    length = np.sqrt(np.dot(a, a))
    return a * (F(1.0) / length) if length != 0.0 else a


def compatible_sign(a):
    return np.sign(a)


def wrap(value, maximum, minimum):
    value_range = maximum - minimum
    if value_range == 0.0:
        return minimum
    return value - value_range * np.floor((value - minimum) / value_range)


def pingpong(a, b):
    if b == 0.0:
        return F(0.0)
    x = (a - b) / (b * F(2.0))
    return np.abs((x - np.floor(x)) * b * F(2.0) - b)


def smooth_min(a, b, k):
    if k != 0.0:
        h = np.maximum(k - np.abs(a - b), F(0.0)) / k
        return np.minimum(a, b) - h * h * h * k * F(1.0 / 6.0)
    return np.minimum(a, b)


_MATH = {
    "add": lambda a, b, c: a + b,
    "subtract": lambda a, b, c: a - b,
    "multiply": lambda a, b, c: a * b,
    "divide": lambda a, b, c: safe_divide(a, b),
    "power": lambda a, b, c: safe_pow(a, b),
    "logarithm": lambda a, b, c: safe_log(a, b),
    "sqrt": lambda a, b, c: np.sqrt(np.maximum(a, F(0.0))),
    "inversesqrt": lambda a, b, c: F(1.0) / np.sqrt(a) if a > 0.0 else F(0.0),
    "absolute": lambda a, b, c: np.abs(a),
    "radians": lambda a, b, c: a * F(F(np.pi) / F(180.0)),
    "degrees": lambda a, b, c: a * F(F(180.0) / F(np.pi)),
    "minimum": lambda a, b, c: np.fmin(a, b),
    "maximum": lambda a, b, c: np.fmax(a, b),
    "less_than": lambda a, b, c: F(a < b),
    "greater_than": lambda a, b, c: F(a > b),
    "round": lambda a, b, c: np.floor(a + F(0.5)),
    "floor": lambda a, b, c: np.floor(a),
    "ceil": lambda a, b, c: np.ceil(a),
    "fraction": lambda a, b, c: a - np.floor(a),
    "modulo": lambda a, b, c: np.fmod(a, b) if b != 0.0 else F(0.0),
    "floored_modulo": lambda a, b, c: a - np.floor(a / b) * b if b != 0.0 else F(0.0),
    "trunc": lambda a, b, c: np.floor(a) if a >= 0.0 else np.ceil(a),
    "snap": lambda a, b, c: np.floor(safe_divide(a, b)) * b,
    "wrap": wrap,
    "pingpong": lambda a, b, c: pingpong(a, b),
    "sine": lambda a, b, c: np.sin(a),
    "cosine": lambda a, b, c: np.cos(a),
    "tangent": lambda a, b, c: np.tan(a),
    "sinh": lambda a, b, c: np.sinh(a),
    "cosh": lambda a, b, c: np.cosh(a),
    "tanh": lambda a, b, c: np.tanh(a),
    "arcsine": lambda a, b, c: np.arcsin(np.clip(a, F(-1.0), F(1.0))),
    "arccosine": lambda a, b, c: np.arccos(np.clip(a, F(-1.0), F(1.0))),
    "arctangent": lambda a, b, c: np.arctan(a),
    "arctan2": lambda a, b, c: np.arctan2(a, b) if a != 0.0 or b != 0.0 else F(0.0),
    "sign": lambda a, b, c: compatible_sign(a),
    "exponent": lambda a, b, c: np.exp(a),
    "compare": lambda a, b, c: F(a == b or np.abs(a - b) <= np.fmax(c, FLT_EPSILON)),
    "multiply_add": lambda a, b, c: a * b + c,
    "smoothmin": smooth_min,
    "smoothmax": lambda a, b, c: -smooth_min(-a, -b, c),
}


def math(type, a, b, c):
    return F(_MATH[type](F(a), F(b), F(c)))


def _refract(incident, normal, eta):
    cos = np.dot(normal, incident)
    k = F(1.0) - eta * eta * (F(1.0) - cos * cos)
    if k < 0.0:
        return float3((0.0, 0.0, 0.0))
    return eta * incident - (eta * cos + np.sqrt(k)) * normal


def _project(v, proj):
    squared = np.dot(proj, proj)
    return (np.dot(v, proj) / squared) * proj if squared != 0.0 else float3((0.0, 0.0, 0.0))


def _reflect(incident, normal):
    return incident - F(2.0) * normal * np.dot(incident, normal)


def _fmod3(a, b):
    return np.where(b == 0.0, F(0.0), a - np.trunc(a / b) * b)


def _wrap3(value, maximum, minimum):
    a, b = value - minimum, maximum - minimum
    return np.where(b == 0.0, F(0.0), a - np.floor(a / b) * b) + minimum


_VECTOR_MATH = {
    "add": lambda a, b, c, s: a + b,
    "subtract": lambda a, b, c, s: a - b,
    "multiply": lambda a, b, c, s: a * b,
    "divide": lambda a, b, c, s: safe_divide3(a, b),
    "cross_product": lambda a, b, c, s: np.cross(a, b),
    "project": lambda a, b, c, s: _project(a, b),
    "reflect": lambda a, b, c, s: _reflect(a, safe_normalize(b)),
    "refract": lambda a, b, c, s: _refract(a, safe_normalize(b), s),
    "faceforward": lambda a, b, c, s: a if np.dot(c, b) < 0.0 else -a,
    "multiply_add": lambda a, b, c, s: a * b + c,
    "scale": lambda a, b, c, s: a * s,
    "normalize": lambda a, b, c, s: safe_normalize(a),
    "snap": lambda a, b, c, s: np.floor(safe_divide3(a, b)) * b,
    "round": lambda a, b, c, s: np.floor(a + F(0.5)),
    "floor": lambda a, b, c, s: np.floor(a),
    "ceil": lambda a, b, c, s: np.ceil(a),
    "modulo": lambda a, b, c, s: _fmod3(a, b),
    "wrap": lambda a, b, c, s: _wrap3(a, b, c),
    "fraction": lambda a, b, c, s: a - np.floor(a),
    "absolute": lambda a, b, c, s: np.abs(a),
    "power": lambda a, b, c, s: float3([safe_pow(x, y) for x, y in zip(a, b)]),
    "sign": lambda a, b, c, s: compatible_sign(a),
    "minimum": lambda a, b, c, s: np.minimum(a, b),
    "maximum": lambda a, b, c, s: np.maximum(a, b),
    "sine": lambda a, b, c, s: np.sin(a),
    "cosine": lambda a, b, c, s: np.cos(a),
    "tangent": lambda a, b, c, s: np.tan(a),
}

_VECTOR_MATH_VALUE = {
    "dot_product": lambda a, b: np.dot(a, b),
    "distance": lambda a, b: np.sqrt(np.dot(a - b, a - b)),
    "length": lambda a, b: np.sqrt(np.dot(a, a)),
}


def vector_math(type, a, b, c, scale):
    """Value and vector, the result of the operation is only in one of them."""
    a, b, c = float3(a), float3(b), float3(c)
    if type in _VECTOR_MATH_VALUE:
        return F(_VECTOR_MATH_VALUE[type](a, b)), float3((0.0, 0.0, 0.0))
    return F(0.0), float3(_VECTOR_MATH[type](a, b, c, F(scale)))


def _wrap_int(value):
    """Overflow as a 32 bit integer."""
    return (value + 0x80000000) % 0x100000000 - 0x80000000


def _divide(a, b):
    return _wrap_int(abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1))


def _modulo(a, b):
    return a - _divide(a, b) * b


def _divide_floor(a, b):
    d, r = _divide(a, b), _modulo(a, b)
    return d - int((a < 0) != (b < 0)) if r != 0 else d


def _gcd(a, b):
    a, b = abs(a), abs(b)
    while b != 0:
        a, b = b, a % b
    return a


def _power(base, exponent):
    if exponent < 0:
        if base in {1, -1}:
            return -1 if base < 0 and exponent & 1 else 1
        return 0
    result = 1
    while exponent != 0:
        if exponent & 1:
            result = _wrap_int(result * base)
        exponent >>= 1
        base = _wrap_int(base * base)
    return result


def integer_math(type, a, b, c):
    result = 0
    if type == "add":
        result = a + b
    elif type == "subtract":
        result = a - b
    elif type == "multiply":
        result = a * b
    elif type == "divide":
        result = _divide(a, b) if b != 0 else 0
    elif type == "multiply_add":
        result = a * b + c
    elif type == "power":
        result = _power(a, b)
    elif type == "floored_modulo":
        result = _modulo(_modulo(a, b) + b, b) if b != 0 else 0
    elif type == "absolute":
        result = abs(a)
    elif type == "minimum":
        result = min(a, b)
    elif type == "maximum":
        result = max(a, b)
    elif type == "gcd":
        result = _gcd(a, b)
    elif type == "lcm":
        gcd = _gcd(a, b)
        result = abs(_wrap_int(_divide(a, gcd) * b)) if gcd != 0 else 0
    elif type == "negate":
        result = -a
    elif type == "sign":
        result = int(0 < a) - int(a < 0)
    elif type == "divide_floor":
        result = _divide_floor(a, b) if b != 0 else 0
    elif type == "divide_ceil":
        result = -_divide_floor(a, -b) if b != 0 else 0
    elif type == "divide_round":
        sign_b = int(0 < b) - int(b < 0)
        value = _divide(2 * abs(a) + abs(b), 2 * abs(b)) if b != 0 else 0
        result = (value if a >= 0 else -value) * sign_b
    elif type == "modulo":
        result = _modulo(a, b) if b != 0 else 0
    return _wrap_int(result)


def boolean_math(type, a, b):
    a, b = a > 0, b > 0
    return int({
        "and": a and b,
        "or": a or b,
        "not": not a,
        "nand": not (a and b),
        "nor": not (a or b),
        "xnor": a == b,
        "xor": a != b,
        "imply": not a or b,
        "nimply": a and not b,
    }[type])


def euler_to_matrix(euler):
    cx, cy, cz = np.cos(euler)
    sx, sy, sz = np.sin(euler)
    return np.array((
        (cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz),
        (cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz),
        (-sy, cy * sx, cy * cx)), F)


def mapping(type, vector, location, rotation, scale):
    vector, location, scale = float3(vector), float3(location), float3(scale)
    matrix = euler_to_matrix(float3(rotation))
    if type == "point":
        return matrix @ (vector * scale) + location
    if type == "texture":
        return safe_divide3(matrix.T @ (vector - location), scale)
    if type == "vector":
        return matrix @ (vector * scale)
    return safe_normalize(matrix @ safe_divide3(vector, scale))


def rgb_to_hsv(rgb):
    cmax, cmin = np.max(rgb), np.min(rgb)
    delta = cmax - cmin
    s = delta / cmax if cmax != 0.0 else F(0.0)
    h = F(0.0)
    if s != 0.0:
        c = (cmax - rgb) / delta
        if rgb[0] == cmax:
            h = c[2] - c[1]
        elif rgb[1] == cmax:
            h = F(2.0) + c[0] - c[2]
        else:
            h = F(4.0) + c[1] - c[0]
        h /= F(6.0)
        if h < 0.0:
            h += F(1.0)
    return float3((h, s, cmax))


def hsv_to_rgb(hsv):
    h, s, v = hsv
    if s == 0.0:
        return float3((v, v, v))
    if h == 1.0:
        h = F(0.0)
    h = h * F(6.0)
    i = np.floor(h)
    f = h - i
    p = v * (F(1.0) - s)
    q = v * (F(1.0) - (s * f))
    t = v * (F(1.0) - (s * (F(1.0) - f)))
    table = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v))
    return float3(table[int(i)] if i in {0.0, 1.0, 2.0, 3.0, 4.0} else (v, p, q))


def rgb_to_hsl(rgb):
    cmax, cmin = np.max(rgb), np.min(rgb)
    lightness = np.minimum(F(1.0), (cmax + cmin) / F(2.0))
    h = s = F(0.0)
    if cmax != cmin:
        delta = cmax - cmin
        s = delta / (F(2.0) - cmax - cmin) if lightness > 0.5 else delta / (cmax + cmin)
        if cmax == rgb[0]:
            h = (rgb[1] - rgb[2]) / delta + F(6.0 if rgb[1] < rgb[2] else 0.0)
        elif cmax == rgb[1]:
            h = (rgb[2] - rgb[0]) / delta + F(2.0)
        else:
            h = (rgb[0] - rgb[1]) / delta + F(4.0)
    return float3((h / F(6.0), s, lightness))


def hsl_to_rgb(hsl):
    h, s, lightness = hsl
    rgb = saturate(float3((np.abs(h * F(6.0) - F(3.0)) - F(1.0),
                           F(2.0) - np.abs(h * F(6.0) - F(2.0)),
                           F(2.0) - np.abs(h * F(6.0) - F(4.0)))))
    chroma = (F(1.0) - np.abs(F(2.0) * lightness - F(1.0))) * s
    return (rgb - F(0.5)) * chroma + lightness


def combine_color(type, color):
    color = float3(color)
    return {"hsv": hsv_to_rgb, "hsl": hsl_to_rgb}.get(type, float3)(color)


def separate_color(type, color):
    color = float3(color)
    return {"hsv": rgb_to_hsv, "hsl": rgb_to_hsl}.get(type, float3)(color)


def _mix_overlay(t, a, b):
    tm = F(1.0) - t
    return np.where(a < 0.5, a * (tm + F(2.0) * t * b),
                    F(1.0) - (tm + F(2.0) * t * (F(1.0) - b)) * (F(1.0) - a))


def _mix_divide(t, a, b):
    tm = F(1.0) - t
    return np.where(b != 0.0, tm * a + t * a / b, a)


def _mix_dodge(t, a, b):
    tmp = F(1.0) - t * b
    result = np.where(tmp <= 0.0, F(1.0), np.minimum(a / tmp, F(1.0)))
    return np.where(a != 0.0, result, a)


def _mix_burn(t, a, b):
    tmp = F(1.0) - t + t * b
    return np.where(tmp <= 0.0, F(0.0), saturate(F(1.0) - (F(1.0) - a) / tmp))


def _mix_hue(t, a, b):
    hsv2 = rgb_to_hsv(b)
    if hsv2[1] == 0.0:
        return a
    hsv = rgb_to_hsv(a)
    return interp(a, hsv_to_rgb((hsv2[0], hsv[1], hsv[2])), t)


def _mix_saturation(t, a, b):
    hsv = rgb_to_hsv(a)
    if hsv[1] == 0.0:
        return a
    s = (F(1.0) - t) * hsv[1] + t * rgb_to_hsv(b)[1]
    return hsv_to_rgb((hsv[0], s, hsv[2]))


def _mix_value(t, a, b):
    hsv = rgb_to_hsv(a)
    return hsv_to_rgb((hsv[0], hsv[1], (F(1.0) - t) * hsv[2] + t * rgb_to_hsv(b)[2]))


def _mix_color(t, a, b):
    hsv2 = rgb_to_hsv(b)
    if hsv2[1] == 0.0:
        return a
    return interp(a, hsv_to_rgb((hsv2[0], hsv2[1], rgb_to_hsv(a)[2])), t)


def _mix_soft(t, a, b):
    screen = F(1.0) - (F(1.0) - b) * (F(1.0) - a)
    return (F(1.0) - t) * a + t * ((F(1.0) - a) * b * a + a * screen)


def _mix_exclusion(t, a, b):
    return np.maximum(interp(a, a + b - F(2.0) * a * b, t), F(0.0))


_MIX = {
    "mix": lambda t, a, b: (F(1.0) - t) * a + t * b,
    "add": lambda t, a, b: a + t * b,
    "multiply": lambda t, a, b: a * (F(1.0) - t + t * b),
    "screen": lambda t, a, b:
        F(1.0) - (F(1.0) - t + t * (F(1.0) - b)) * (F(1.0) - a),
    "overlay": _mix_overlay,
    "subtract": lambda t, a, b: a - t * b,
    "divide": _mix_divide,
    "difference": lambda t, a, b: interp(a, np.abs(a - b), t),
    "exclusion": _mix_exclusion,
    "darken": lambda t, a, b: interp(a, np.minimum(a, b), t),
    "lighten": lambda t, a, b: interp(a, np.maximum(a, b), t),
    "dodge": _mix_dodge,
    "burn": _mix_burn,
    "hue": _mix_hue,
    "saturation": _mix_saturation,
    "value": _mix_value,
    "color": _mix_color,
    "soft_light": _mix_soft,
    "linear_light": lambda t, a, b: a + t * (F(2.0) * b + F(-1.0)),
}


def mix(type, t, a, b):
    return float3(_MIX[type](F(t), float3(a), float3(b)))


def brightness_contrast(color, brightness, contrast):
    a = F(1.0) + F(contrast)
    b = F(brightness) - F(contrast) * F(0.5)
    return np.maximum(a * float3(color) + b, F(0.0))


def gamma_color(color, gamma):
    if gamma == 0.0:
        return float3((1.0, 1.0, 1.0))
    color = float3(color)
    return float3([np.power(c, F(gamma)) if c > 0.0 else c for c in color])


def blackbody_color_rec709(t):
    """Color in the range 800..12000 using an approximation.

    The result of this can be negative to support a gamut wider than rec.709, it just needs to be
    clamped.
    """
    t = F(t)
    if t >= 12000.0:
        return float3((0.8262954810464208, 0.9945080501520986, 1.566307710274283))
    if t < 800.0:
        # Arbitrary lower limit where light is very dim, matching OSL.
        return float3((5.413294490189271, -0.20319390035873933, -0.0822535242887164))
    i = sum(t >= limit for limit in (965.0, 1167.0, 1449.0, 1902.0, 3315.0, 6365.0))
    r, g, b = BLACKBODY_TABLE_R[i], BLACKBODY_TABLE_G[i], BLACKBODY_TABLE_B[i]
    t_inv = F(1.0) / t
    return float3((r[0] * t_inv + r[1] * t + r[2],
                   g[0] * t_inv + g[1] * t + g[2],
                   ((b[0] * t + b[1]) * t + b[2]) * t + b[3]))


def ramp_lookup(ramp, f, interpolate, extrapolate):
    """Value of a table at f, for ramps of colors and of floats."""
    f = F(f)
    size = len(ramp)
    if (f < 0.0 or f > 1.0) and extrapolate:
        if f < 0.0:
            t0 = ramp[0]
            dy = t0 - ramp[1]
            f = -f
        else:
            t0 = ramp[size - 1]
            dy = t0 - ramp[size - 2]
            f = f - F(1.0)
        return t0 + dy * f * F(size - 1)
    f = saturate(f) * F(size - 1)
    # Clamp int as well in case of NaN.
    i = min(max(int(f), 0), size - 1) if np.isfinite(f) else 0
    t = f - F(i)
    result = ramp[i]
    if interpolate and t > 0.0:
        result = (F(1.0) - t) * result + t * ramp[i + 1]
    return result


def curves(curves, value, fac, min_x, max_x, extrapolate):
    value = float3(value)
    pos = (value - F(min_x)) / (F(max_x) - F(min_x))
    result = float3([ramp_lookup(curves, pos[i], True, extrapolate)[i] for i in range(3)])
    return interp(value, result, F(fac))


def float_curve(curve, value, fac, min_x, max_x, extrapolate):
    value = F(value)
    pos = (value - F(min_x)) / (F(max_x) - F(min_x))
    return value + F(fac) * (ramp_lookup(curve, pos, True, extrapolate) - value)
