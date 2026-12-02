# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The sky texture on a surface: a light portal, a backdrop."""

from __future__ import annotations

import math

import numpy as np

from .float3 import (
    F, M_2PI_F, M_PI_2_F, M_PI_F, ZERO3, array_acos, array_cos, array_exp, array_sin, facos,
    fclamp, fcos, float3, fsin, ftan, is_zero, safe_normalize, scale3)
from .nodes import is_linked
from .textures import TextureWriter
from .values import (
    CHANNEL_B, OP_DOT, OP_MAXIMUM, OP_NORMALIZE, as_scalar, constant3, grey_table, not_scalar)

# XYZ to linear Rec.709.
XYZ_TO_RGB = np.array(((3.2404542, -1.5371385, -0.4985314),
                       (-0.9692660, 1.8760108, 0.0415560),
                       (0.0556434, -0.2040259, 1.0572252)), np.float32)


def _poly(theta, cubic, square, linear, constant):
    theta2 = theta * theta
    return F(cubic) * (theta2 * theta) + F(square) * theta2 + F(linear) * theta + F(constant)


def _perez(lam, view_theta, gamma):
    cos_gamma = array_cos(gamma)
    return ((F(1.0) + lam[0] * array_exp(lam[1] / array_cos(view_theta))) *
            (F(1.0) + lam[2] * array_exp(lam[3] * gamma) + lam[4] * cos_gamma * cos_gamma))


class _Preetham:
    """The formulas of #sky_texture_precompute_preetham."""

    def __init__(self, sun, turbidity):
        T = F(turbidity)
        T2 = T * T
        theta = facos(fclamp(sun[2], F(-1.0), F(1.0)))
        chi = (F(4.0) / F(9.0) - T / F(120.0)) * (M_PI_F - F(2.0) * theta)
        self.sun = np.array(sun, np.float32)
        self.zenith_Y = (((F(4.0453) * T - F(4.9710)) * ftan(chi) - F(0.2155) * T + F(2.4192)) *
                         F(0.06))
        self.zenith_x = (_poly(theta, 0.00166, -0.00375, 0.00209, 0.0) * T2 +
                         _poly(theta, -0.02903, 0.06377, -0.03202, 0.00394) * T +
                         _poly(theta, 0.11693, -0.21196, 0.06052, 0.25886))
        self.zenith_y = (_poly(theta, 0.00275, -0.00610, 0.00317, 0.0) * T2 +
                         _poly(theta, -0.04214, 0.08970, -0.04153, 0.00516) * T +
                         _poly(theta, 0.15346, -0.26756, 0.06670, 0.26688))
        self.perez_Y = [F(a) * T + F(b) for a, b in (
            (0.1787, -1.4630), (-0.3554, 0.4275), (-0.0227, 5.3251), (0.1206, -2.5771),
            (-0.0670, 0.3703))]
        self.perez_x = [F(a) * T + F(b) for a, b in (
            (-0.0193, -0.2592), (-0.0665, 0.0008), (-0.0004, 0.2125), (-0.0641, -0.8989),
            (-0.0033, 0.0452))]
        self.perez_y = [F(a) * T + F(b) for a, b in (
            (-0.0167, -0.2608), (-0.0950, 0.0092), (-0.0079, 0.2102), (-0.0441, -1.6537),
            (-0.0109, 0.0529))]
        zero, at_sun = np.zeros(1, np.float32), np.full(1, theta)
        self.zenith_Y = self.zenith_Y / _perez(self.perez_Y, zero, at_sun)[0]
        self.zenith_x = self.zenith_x / _perez(self.perez_x, zero, at_sun)[0]
        self.zenith_y = self.zenith_y / _perez(self.perez_y, zero, at_sun)[0]

    def sun_angle(self, dirs):
        cosine = (dirs[:, 0] * self.sun[0] + dirs[:, 1] * self.sun[1] +
                  dirs[:, 2] * self.sun[2])
        return array_acos(np.clip(cosine, F(-1.0), F(1.0)))

    def sun_factor(self, gamma):
        """The part of the luminance which depends on the angle to the sun."""
        cosine = array_cos(gamma)
        return (F(1.0) + self.perez_Y[2] * array_exp(self.perez_Y[3] * gamma) +
                self.perez_Y[4] * cosine * cosine)

    def radiance(self, dirs):
        view_theta = np.minimum(array_acos(np.clip(dirs[:, 2], F(-1.0), F(1.0))),
                                M_PI_2_F - F(0.001))
        gamma = self.sun_angle(dirs)
        x = self.zenith_x * _perez(self.perez_x, view_theta, gamma)
        y = self.zenith_y * _perez(self.perez_y, view_theta, gamma)
        Y = self.zenith_Y * _perez(self.perez_Y, view_theta, gamma)
        valid = (y > F(1e-6)) & np.isfinite(Y)
        y = np.where(valid, y, F(1.0))
        # xyY to XYZ to linear Rec.709
        X = x / y * Y
        Z = (F(1.0) - x - y) / y * Y
        m = XYZ_TO_RGB
        result = np.stack([m[c, 0] * X + m[c, 1] * Y + m[c, 2] * Z for c in range(3)], axis=1)
        return np.where(valid[:, None], np.maximum(result, F(0.0)), F(0.0))


def _hosek_model_state(turbidity, albedo, elevation):
    """SKY_arhosek_xyz_skymodelstate_alloc_init: the 9 parameters and the radiance of X, Y and
    Z.
    """
    from ...svm import sky_hosek_data
    low = min(max(int(turbidity), 1), 10)
    rest = max(turbidity - low, 0.0)
    t = math.pow(elevation / (math.pi / 2.0), 1.0 / 3.0)
    s = 1.0 - t
    bezier = np.array((s ** 5, 5.0 * s ** 4 * t, 10.0 * s ** 3 * t ** 2, 10.0 * s ** 2 * t ** 3,
                       5.0 * s * t ** 4, t ** 5))

    def cook(dataset):
        dataset = np.asarray(dataset, np.float64).reshape(2, 10, 6, -1)
        result = 0.0
        for index, weight in ((low - 1, 1.0 - rest), (low, rest)):
            if index < 10:
                for a, b in ((0, 1.0 - albedo), (1, albedo)):
                    result = result + b * weight * (bezier[:, None] * dataset[a, index]).sum(0)
        return result

    return ([cook(data) for data in sky_hosek_data.CONFIG],
            [cook(data)[0] for data in sky_hosek_data.RADIANCE])


class _Hosek:
    """Each of the X, Y and Z of the Hosek and Wilkie sky is A(elevation) * (Q(angle to the
    sun) + H(elevation)), see #sky_radiance_hosek.
    """

    def __init__(self, sun, turbidity, ground_albedo):
        sun_theta = fclamp(facos(fclamp(sun[2], F(-1.0), F(1.0))), F(0.0), M_PI_2_F)
        configs, radiances = _hosek_model_state(
            float(fclamp(F(turbidity), F(0.0), F(10.0))), float(F(ground_albedo)),
            float(M_PI_2_F - sun_theta))
        self.config = np.asarray(configs, np.float64).astype(np.float32)
        self.radiance = np.asarray(radiances, np.float64).astype(np.float32)

    def by_elevation(self, z):
        cos_theta = np.maximum(z, fcos(M_PI_2_F - F(0.001)))
        scale, zenith = [], []
        for config, radiance in zip(self.config, self.radiance):
            scale.append((F(1.0) + config[0] * array_exp(config[1] / (cos_theta + F(0.01)))) *
                         radiance)
            zenith.append(config[7] * np.sqrt(cos_theta))
        return np.stack(scale, axis=1), np.stack(zenith, axis=1)

    def by_sun(self, cos_gamma):
        gamma = array_acos(np.clip(cos_gamma, F(-1.0), F(1.0)))
        result = []
        for config in self.config:
            base = (F(1.0) + config[8] * config[8] - F(2.0) * config[8] * cos_gamma)
            mie = ((F(1.0) + cos_gamma * cos_gamma) /
                   np.power(base.astype(np.float64), 1.5).astype(np.float32))
            result.append(config[2] + config[3] * array_exp(config[4] * gamma) +
                          config[5] * cos_gamma * cos_gamma + config[6] * mie)
        return np.stack(result, axis=1)


class SkyWriter(TextureWriter):

    def sky_vector(self, node):
        if is_linked(node, "vector"):
            return self.to_world(self.input_value(node, "vector"))
        return self.to_world(self.render_normal())

    def sky_value(self, node, output):
        """MoonRay has no sky model in its maps, but the Preetham model is a product of a
        function of the elevation and one of the angle to the sun for its luminance: two ramps,
        with the color of the first one. It is used whatever the type of the sky is.
        """
        if node["sky_type"] == "hosek_wilkie":
            return self.hosek_sky_value(node)
        return self.preetham_sky_value(node)

    def preetham_sky_value(self, node):
        self.note_node(node, "a sky on a surface is the Preetham model, with its color by the "
                             "elevation only")
        sun = float3(*node["sun_direction"])
        if node["sky_type"] not in {"preetham", "hosek_wilkie"}:
            elevation = F(node["sun_elevation"])
            rotation = F(node["sun_rotation"])
            sun = (fsin(rotation) * fcos(elevation), fcos(rotation) * fcos(elevation),
                   fsin(elevation))
        sun = safe_normalize(sun)
        if is_zero(sun):
            sun = float3(0.0, 0.0, 1.0)
        sky = _Preetham(sun, node["turbidity"])

        # By the elevation: the mean color around the horizon, without the factor of the sun.
        size = 64
        turns = 48
        z = np.arange(size).astype(np.float32) / F(size - 1)
        r = np.sqrt(np.maximum(F(1.0) - z * z, F(0.0)))
        phi = M_2PI_F * (np.arange(turns).astype(np.float32) + F(0.5)) / F(turns)
        dirs = np.empty((size, turns, 3), np.float32)
        dirs[:, :, 0] = r[:, None] * array_cos(phi)
        dirs[:, :, 1] = r[:, None] * array_sin(phi)
        dirs[:, :, 2] = z[:, None]
        dirs = dirs.reshape(-1, 3)
        # Added up one after the other, as 32-bit floats.
        color = np.add.accumulate(sky.radiance(dirs).reshape(size, turns, 3), axis=1)[:, -1]
        factor = np.add.accumulate(
            sky.sun_factor(sky.sun_angle(dirs)).reshape(size, turns), axis=1)[:, -1]
        by_elevation = color / np.maximum(factor, F(1e-6))[:, None]
        # By the cosine of the angle to the sun, from -1 to 1.
        cosine = F(2.0) * np.arange(size).astype(np.float32) / F(size - 1) - F(1.0)
        by_sun = sky.sun_factor(array_acos(cosine))

        vector = self.sky_vector(node)
        if vector.is_constant:
            dirs = np.array([safe_normalize(vector.scale)], np.float32)
            return constant3(tuple(sky.radiance(dirs)[0]))
        direction = self.op(OP_NORMALIZE, vector)
        color, _ = self.ramp_map(self.to_float(direction, CHANNEL_B), by_elevation, True,
                                 0.0, 1.0, False)
        factor, _ = self.ramp_map(as_scalar(self.op(OP_DOT, direction, constant3(sun))),
                                  grey_table(by_sun), True, -1.0, 1.0, True)
        return not_scalar(self.multiply(color, factor))

    def hosek_sky_value(self, node):
        """The Hosek and Wilkie sky as three ramps."""
        sun = safe_normalize(float3(*node["sun_direction"]))
        if is_zero(sun):
            sun = float3(0.0, 0.0, 1.0)
        try:
            sky = _Hosek(sun, node["turbidity"], node["ground_albedo"])
        except ImportError:
            # Without the data sets of the model.
            return self.preetham_sky_value(node)
        # XYZ to linear Rec.709, with the strength of the model in Cycles.
        strength = M_2PI_F / F(683.0)
        to_rgb = [scale3(float3(*row), strength) for row in XYZ_TO_RGB]

        lookup = self.sky_vector(node)
        if lookup.is_constant:
            direction = np.array(safe_normalize(lookup.scale), np.float32)
            scale, zenith = sky.by_elevation(direction[2:3])
            cosine = (direction[0] * sun[0] + direction[1] * sun[1] + direction[2] * sun[2])
            xyz = (scale * (sky.by_sun(np.full(1, cosine)) + zenith))[0]
            return constant3(tuple(
                max(row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2], F(0.0))
                for row in to_rgb))

        t = np.arange(256).astype(np.float32) / F(255.0)
        scale, zenith = sky.by_elevation(t)
        sun_table = sky.by_sun(F(2.0) * t - F(1.0))
        direction = self.op(OP_NORMALIZE, lookup)
        elevation = self.to_float(direction, CHANNEL_B)
        cosine = as_scalar(self.op(OP_DOT, direction, constant3(sun)))
        zenith_ramp, _ = self.ramp_map(elevation, scale * zenith, True, 0.0, 1.0, False)
        sun_ramp, _ = self.ramp_map(cosine, sun_table, True, -1.0, 1.0, False)
        scale_ramp, _ = self.ramp_map(elevation, scale, True, 0.0, 1.0, False)
        xyz = not_scalar(self.add(self.multiply(scale_ramp, sun_ramp), zenith_ramp))
        blue = self.op(OP_DOT, xyz, constant3(to_rgb[2]))
        green = self.op(OP_DOT, xyz, constant3(to_rgb[1]))
        red = self.op(OP_DOT, xyz, constant3(to_rgb[0]))
        result = self.combine(red, green, blue)
        return not_scalar(self.op(OP_MAXIMUM, result, constant3(ZERO3)))
