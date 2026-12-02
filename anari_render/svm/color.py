# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Colors (util/color.h, kernel/svm/color_util.h, math_util.h, ramp.h)."""

import numpy as np

from .vec import ZERO3, clamp, const3, dot, each, mix, saturate, select

_F0 = np.float32(0.0)
_F1 = np.float32(1.0)


_XYZ_TO_REC709 = ((3.2409699419, -1.5373831776, -0.4986107603),
                  (-0.9692436363, 1.8759675015, 0.0415550574),
                  (0.0556300797, -0.2039769589, 1.0569715142))


class ColorSpace:
    """The scene linear space: what the film has in the kernel. Rec.709 unless changed."""

    def __init__(self, xyz_to_rgb=None, rec709_to_rgb=None):
        if xyz_to_rgb is None:
            xyz_to_rgb = _XYZ_TO_REC709
        matrix = np.asarray(xyz_to_rgb, np.float64).reshape(3, 3)
        self.xyz_to_rgb = [const3(row) for row in matrix]
        self.rgb_to_y = const3(np.linalg.inv(matrix)[1])
        self.rec709_to_rgb = None
        if rec709_to_rgb is not None:
            matrix = np.asarray(rec709_to_rgb, np.float64).reshape(3, 3)
            if not np.allclose(matrix, np.eye(3), atol=1e-5):
                self.rec709_to_rgb = [const3(row) for row in matrix]

    @classmethod
    def of_graph(cls, graph):
        """The space the graph was built for."""
        rec709_to_rgb = np.asarray(graph.rec709_to_rgb, np.float64).reshape(3, 3)
        space = cls(rec709_to_rgb @ np.asarray(_XYZ_TO_REC709), rec709_to_rgb)
        space.rgb_to_y = const3(graph.rgb_to_y)
        return space

    def from_xyz(self, xyz):
        return tuple(dot(row, xyz) for row in self.xyz_to_rgb)

    def from_xyz_clamped(self, xyz):
        return each(lambda c: np.maximum(c, 0.0), self.from_xyz(xyz))

    def from_rec709(self, rgb):
        if self.rec709_to_rgb is None:
            return rgb
        return tuple(dot(row, rgb) for row in self.rec709_to_rgb)

    def to_gray(self, rgb):
        return dot(rgb, self.rgb_to_y)


def srgb_to_linear(c):
    low = np.where(c < 0.0, _F0, c * (1.0 / 12.92))
    high = np.power((c + 0.055) * (1.0 / 1.055), np.float32(2.4))
    return np.where(c < 0.04045, low, high)


def rgb_to_hsv(rgb):
    r, g, b = rgb
    cmax = np.maximum(r, np.maximum(g, b))
    cmin = np.minimum(r, np.minimum(g, b))
    delta = cmax - cmin
    s = np.where(cmax != 0.0, delta / cmax, _F0)
    cr = (cmax - r) / delta
    cg = (cmax - g) / delta
    cb = (cmax - b) / delta
    h = np.where(r == cmax, cb - cg, np.where(g == cmax, 2.0 + cr - cb, 4.0 + cg - cr))
    h = h / 6.0
    h = np.where(h < 0.0, h + 1.0, h)
    h = np.where(s != 0.0, h, _F0)
    return h, s, cmax


def hsv_to_rgb(hsv):
    h, s, v = hsv
    h = np.where(h == 1.0, _F0, h) * 6.0
    i = np.floor(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - (s * f))
    t = v * (1.0 - (s * (1.0 - f)))
    m0 = i == 0.0
    m1 = i == 1.0
    m2 = i == 2.0
    m3 = i == 3.0
    m4 = i == 4.0
    r = np.where(m0, v, np.where(m1, q, np.where(m2 | m3, p, np.where(m4, t, v))))
    g = np.where(m0, t, np.where(m1 | m2, v, np.where(m3, q, p)))
    b = np.where(m0 | m1, p, np.where(m2, t, np.where(m3 | m4, v, q)))
    gray = s == 0.0
    return np.where(gray, v, r), np.where(gray, v, g), np.where(gray, v, b)


def rgb_to_hsl(rgb):
    r, g, b = rgb
    cmax = np.maximum(r, np.maximum(g, b))
    cmin = np.minimum(r, np.minimum(g, b))
    l = np.minimum(1.0, (cmax + cmin) / 2.0)
    delta = cmax - cmin
    s = np.where(l > 0.5, delta / (2.0 - cmax - cmin), delta / (cmax + cmin))
    h = np.where(cmax == r, (g - b) / delta + np.where(g < b, np.float32(6.0), _F0),
                 np.where(cmax == g, (b - r) / delta + 2.0, (r - g) / delta + 4.0))
    gray = cmax == cmin
    return np.where(gray, _F0, h) / 6.0, np.where(gray, _F0, s), l


def hsl_to_rgb(hsl):
    h, s, l = hsl
    r = clamp(np.abs(h * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    g = clamp(2.0 - np.abs(h * 6.0 - 2.0), 0.0, 1.0)
    b = clamp(2.0 - np.abs(h * 6.0 - 4.0), 0.0, 1.0)
    chroma = (1.0 - np.abs(2.0 * l - 1.0)) * s
    return (r - 0.5) * chroma + l, (g - 0.5) * chroma + l, (b - 0.5) * chroma + l


def xyy_to_xyz(x, y, Y):
    X = np.where(y != 0.0, (x / y) * Y, _F0)
    Z = np.where((y != 0.0) & (Y != 0.0), (1.0 - x - y) / y * Y, _F0)
    return X, Y, Z


def _overlay(t, a, b):
    tm = 1.0 - t
    return np.where(a < 0.5, a * (tm + 2.0 * t * b), 1.0 - (tm + 2.0 * t * (1.0 - b)) * (1.0 - a))


def _divide(t, a, b):
    return np.where(b != 0.0, (1.0 - t) * a + t * a / b, a)


def _dodge(t, a, b):
    tmp = 1.0 - t * b
    r = a / tmp
    r = np.where((tmp <= 0.0) | (r > 1.0), _F1, r)
    return np.where(a != 0.0, r, a)


def _burn(t, a, b):
    tmp = (1.0 - t) + t * b
    r = saturate(1.0 - (1.0 - a) / tmp)
    return np.where(tmp <= 0.0, _F0, r)


def _soft(t, a, b):
    screen = 1.0 - (1.0 - b) * (1.0 - a)
    return (1.0 - t) * a + t * ((1.0 - a) * b * a + a * screen)


_MIX = {
    "mix": lambda t, a, b: (1.0 - t) * a + t * b,
    "add": lambda t, a, b: a + t * b,
    "multiply": lambda t, a, b: a * ((1.0 - t) + t * b),
    "screen": lambda t, a, b: 1.0 - ((1.0 - t) + t * (1.0 - b)) * (1.0 - a),
    "overlay": _overlay,
    "subtract": lambda t, a, b: a - t * b,
    "divide": _divide,
    "difference": lambda t, a, b: mix(a, np.abs(a - b), t),
    "exclusion": lambda t, a, b: np.maximum(mix(a, a + b - 2.0 * a * b, t), 0.0),
    "darken": lambda t, a, b: mix(a, np.minimum(a, b), t),
    "lighten": lambda t, a, b: mix(a, np.maximum(a, b), t),
    "dodge": _dodge,
    "burn": _burn,
    "soft_light": _soft,
    "linear_light": lambda t, a, b: a + t * (2.0 * b - 1.0),
}


def mix_color(type, t, a, b):
    """svm_mix: the blend types of the mix nodes."""
    function = _MIX.get(type)
    if function is not None:
        return tuple(function(t, x, y) for x, y in zip(a, b))
    if type == "hue":
        hsv2 = rgb_to_hsv(b)
        hsv = rgb_to_hsv(a)
        rgb = hsv_to_rgb((hsv2[0], hsv[1], hsv[2]))
        return select(hsv2[1] != 0.0, tuple(mix(x, y, t) for x, y in zip(a, rgb)), a)
    if type == "saturation":
        hsv = rgb_to_hsv(a)
        hsv2 = rgb_to_hsv(b)
        rgb = hsv_to_rgb((hsv[0], (1.0 - t) * hsv[1] + t * hsv2[1], hsv[2]))
        return select(hsv[1] != 0.0, rgb, a)
    if type == "value":
        hsv = rgb_to_hsv(a)
        hsv2 = rgb_to_hsv(b)
        return hsv_to_rgb((hsv[0], hsv[1], (1.0 - t) * hsv[2] + t * hsv2[2]))
    if type == "color":
        hsv2 = rgb_to_hsv(b)
        hsv = rgb_to_hsv(a)
        rgb = hsv_to_rgb((hsv2[0], hsv2[1], hsv[2]))
        return select(hsv2[1] != 0.0, tuple(mix(x, y, t) for x, y in zip(a, rgb)), a)
    if type == "clamp":
        return each(saturate, a)
    return ZERO3


def brightness_contrast(color, brightness, contrast):
    a = 1.0 + contrast
    b = brightness - contrast * 0.5
    return each(lambda c: np.maximum(a * c + b, 0.0), color)


def gamma(color, g):
    def channel(c):
        r = np.where(c > 0.0, np.power(c, g), c)
        return np.where(g == 0.0, _F1, r)
    return each(channel, color)


def combine(type, color):
    if type == "hsv":
        return hsv_to_rgb(color)
    if type == "hsl":
        return hsl_to_rgb(color)
    return color


def separate(type, color):
    if type == "hsv":
        return rgb_to_hsv(color)
    if type == "hsl":
        return rgb_to_hsl(color)
    return color


def ramp_lookup(table, f, interpolate, extrapolate):
    """Lookup of the floats of a table, float_ramp_lookup."""
    last = table.shape[0] - 1
    position = saturate(f) * np.float32(last)
    index = np.clip(np.nan_to_num(position).astype(np.int32), 0, last)
    t = position - index.astype(np.float32)
    result = table[index]
    if interpolate:
        following = table[np.minimum(index + 1, last)]
        result = np.where(t > 0.0, (1.0 - t) * result + t * following, result)
    if extrapolate and last > 0:
        low = table[0] + (table[0] - table[1]) * (-f) * np.float32(last)
        high = table[last] + (table[last] - table[last - 1]) * (f - 1.0) * np.float32(last)
        result = np.where(f < 0.0, low, np.where(f > 1.0, high, result))
    return result


_BLACKBODY_R = np.array((
    (1.61919106e+03, -2.05010916e-03, 5.02995757e+00),
    (2.48845471e+03, -1.11330907e-03, 3.22621544e+00),
    (3.34143193e+03, -4.86551192e-04, 1.76486769e+00),
    (4.09461742e+03, -1.27446582e-04, 7.25731635e-01),
    (4.67028036e+03, 2.91258199e-05, 1.26703442e-01),
    (4.59509185e+03, 2.87495649e-05, 1.50345020e-01),
    (3.78717450e+03, 9.35907826e-06, 3.99075871e-01)), np.float32)
_BLACKBODY_G = np.array((
    (-4.88999748e+02, 6.04330754e-04, -7.55807526e-02),
    (-7.55994277e+02, 3.16730098e-04, 4.78306139e-01),
    (-1.02363977e+03, 1.20223470e-04, 9.36662319e-01),
    (-1.26571316e+03, 4.87340896e-06, 1.27054498e+00),
    (-1.42529332e+03, -4.01150431e-05, 1.43972784e+00),
    (-1.17554822e+03, -2.16378048e-05, 1.30408023e+00),
    (-5.00799571e+02, -4.59832026e-06, 1.09098763e+00)), np.float32)
_BLACKBODY_B = np.array((
    (5.96945309e-11, -4.85742887e-08, -9.70622247e-05, -4.07936148e-03),
    (2.40430366e-11, 5.55021075e-08, -1.98503712e-04, 2.89312858e-02),
    (-1.40949732e-11, 1.89878968e-07, -3.56632824e-04, 9.10767778e-02),
    (-3.61460868e-11, 2.84822009e-07, -4.93211319e-04, 1.56723440e-01),
    (-1.97075738e-11, 1.75359352e-07, -2.50542825e-04, -2.22783266e-02),
    (-1.61997957e-13, -1.64216008e-08, 3.86216271e-04, -7.38077418e-01),
    (6.72650283e-13, -2.73078809e-08, 4.24098264e-04, -7.52335691e-01)), np.float32)
_BLACKBODY_STEPS = np.array((965.0, 1167.0, 1449.0, 1902.0, 3315.0, 6365.0), np.float32)


def blackbody_rec709(t):
    """Color of a temperature in 800..12000, with approximations: a/x+bx+c for R and G and
    ((at + b)t + c)t + d) for B. Can be negative, to support a gamut wider than Rec.709."""
    i = np.searchsorted(_BLACKBODY_STEPS, t, side="right")
    r = _BLACKBODY_R[i]
    g = _BLACKBODY_G[i]
    b = _BLACKBODY_B[i]
    inverse = 1.0 / t
    color = (r[:, 0] * inverse + r[:, 1] * t + r[:, 2],
             g[:, 0] * inverse + g[:, 1] * t + g[:, 2],
             ((b[:, 0] * t + b[:, 1]) * t + b[:, 2]) * t + b[:, 3])
    high = const3((0.8262954810464208, 0.9945080501520986, 1.566307710274283))
    # Arbitrary lower limit where light is very dim, matching OSL.
    low = const3((5.413294490189271, -0.20319390035873933, -0.0822535242887164))
    return select(t >= 12000.0, high, select(t < 800.0, low, color))


# CIE 1931 color matching functions, 2 degree observer, 380 to 780 nm in steps of 5 nm.
CIE_COLOR_MATCH = np.array((
    0.0014, 0.0000, 0.0065, 0.0022, 0.0001, 0.0105, 0.0042, 0.0001, 0.0201,
    0.0076, 0.0002, 0.0362, 0.0143, 0.0004, 0.0679, 0.0232, 0.0006, 0.1102,
    0.0435, 0.0012, 0.2074, 0.0776, 0.0022, 0.3713, 0.1344, 0.0040, 0.6456,
    0.2148, 0.0073, 1.0391, 0.2839, 0.0116, 1.3856, 0.3285, 0.0168, 1.6230,
    0.3483, 0.0230, 1.7471, 0.3481, 0.0298, 1.7826, 0.3362, 0.0380, 1.7721,
    0.3187, 0.0480, 1.7441, 0.2908, 0.0600, 1.6692, 0.2511, 0.0739, 1.5281,
    0.1954, 0.0910, 1.2876, 0.1421, 0.1126, 1.0419, 0.0956, 0.1390, 0.8130,
    0.0580, 0.1693, 0.6162, 0.0320, 0.2080, 0.4652, 0.0147, 0.2586, 0.3533,
    0.0049, 0.3230, 0.2720, 0.0024, 0.4073, 0.2123, 0.0093, 0.5030, 0.1582,
    0.0291, 0.6082, 0.1117, 0.0633, 0.7100, 0.0782, 0.1096, 0.7932, 0.0573,
    0.1655, 0.8620, 0.0422, 0.2257, 0.9149, 0.0298, 0.2904, 0.9540, 0.0203,
    0.3597, 0.9803, 0.0134, 0.4334, 0.9950, 0.0087, 0.5121, 1.0000, 0.0057,
    0.5945, 0.9950, 0.0039, 0.6784, 0.9786, 0.0027, 0.7621, 0.9520, 0.0021,
    0.8425, 0.9154, 0.0018, 0.9163, 0.8700, 0.0017, 0.9786, 0.8163, 0.0014,
    1.0263, 0.7570, 0.0011, 1.0567, 0.6949, 0.0010, 1.0622, 0.6310, 0.0008,
    1.0456, 0.5668, 0.0006, 1.0026, 0.5030, 0.0003, 0.9384, 0.4412, 0.0002,
    0.8544, 0.3810, 0.0002, 0.7514, 0.3210, 0.0001, 0.6424, 0.2650, 0.0000,
    0.5419, 0.2170, 0.0000, 0.4479, 0.1750, 0.0000, 0.3608, 0.1382, 0.0000,
    0.2835, 0.1070, 0.0000, 0.2187, 0.0816, 0.0000, 0.1649, 0.0610, 0.0000,
    0.1212, 0.0446, 0.0000, 0.0874, 0.0320, 0.0000, 0.0636, 0.0232, 0.0000,
    0.0468, 0.0170, 0.0000, 0.0329, 0.0119, 0.0000, 0.0227, 0.0082, 0.0000,
    0.0158, 0.0057, 0.0000, 0.0114, 0.0041, 0.0000, 0.0081, 0.0029, 0.0000,
    0.0058, 0.0021, 0.0000, 0.0041, 0.0015, 0.0000, 0.0029, 0.0010, 0.0000,
    0.0020, 0.0007, 0.0000, 0.0014, 0.0005, 0.0000, 0.0010, 0.0004, 0.0000,
    0.0007, 0.0002, 0.0000, 0.0005, 0.0002, 0.0000, 0.0003, 0.0001, 0.0000,
    0.0002, 0.0001, 0.0000, 0.0002, 0.0001, 0.0000, 0.0001, 0.0000, 0.0000,
    0.0001, 0.0000, 0.0000, 0.0001, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
), np.float32).reshape(-1, 3)


def wavelength_xyz(lambda_nm):
    position = (lambda_nm - 380.0) * (1.0 / 5.0)  # Scaled 0..80.
    i = np.nan_to_num(np.clip(position, -1e6, 1e6)).astype(np.int32)
    last = CIE_COLOR_MATCH.shape[0] - 1
    valid = (i >= 0) & (i < last)
    j = np.clip(i, 0, last - 1)
    t = position - i.astype(np.float32)
    a = CIE_COLOR_MATCH[j]
    b = CIE_COLOR_MATCH[j + 1]
    return tuple(np.where(valid, mix(a[:, c], b[:, c], t), _F0) for c in range(3))
