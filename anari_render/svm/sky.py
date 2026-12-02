# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2011-2025 Blender Authors
# SPDX-FileCopyrightText: 2012-2013 Lukas Hosek and Alexander Wilkie
# SPDX-FileCopyrightText: 2022 Fernando García Liñán
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause

"""Sky texture: the models of Preetham and of Hosek and Wilkie, single and multiple scattering
(kernel/svm/sky.h, the sky part of scene/shader_nodes.cpp, intern/sky)."""

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import color as color_util
from . import image
from .vec import (HALF_PI, PI, TWO_PI, const, const3, direction_to_spherical, dot, fract, length,
                  mix, safe_acos, sub)

WIDTH = 512
HEIGHT = 256
F = np.float32

# ------------------------------------------------------------------------------------------------
# Multiple scattering, a converted version of the ShaderToy written by Fernando García Liñán. It
# renders with four wavelengths (630, 560, 490, 430 nm), and fits of the multiple scattering.

_GROUND_ALBEDO = F(0.3)
_PHASE_ISOTROPIC = F(1.0 / (4.0 * PI))
_RAYLEIGH_PHASE_SCALE = F((3.0 / 16.0) / PI)
_MS_G = F(0.8)
_MS_SQR_G = F(_MS_G * _MS_G)
_MS_EARTH_RADIUS = F(6371.0)
_MS_THICKNESS = F(100.0)
_MS_ATMOSPHERE_RADIUS = F(_MS_EARTH_RADIUS + _MS_THICKNESS)
_MS_STEPS = 64
_LUT_X = 256
_LUT_Y = 64
_SUN_IRRADIANCE = np.array((1.679, 1.828, 1.986, 1.307), F)
_MOLECULAR_SCATTERING = np.array((6.605e-3, 1.067e-2, 1.842e-2, 3.156e-2), F)
_OZONE_CROSS_SECTION = np.array((3.472e-25, 3.914e-25, 1.349e-25, 11.03e-27), F)
_OZONE_MEAN_DOBSON = F(334.5)
_AEROSOL_ABSORPTION = np.array((2.8722e-24, 4.6168e-24, 7.9706e-24, 1.3578e-23), F)
_AEROSOL_SCATTERING = np.array((1.5908e-22, 1.7711e-22, 2.0942e-22, 2.4033e-22), F)
_AEROSOL_BASE_DENSITY = F(1.3681e20)
_AEROSOL_BACKGROUND = F(2e6)
_AEROSOL_HEIGHT_SCALE = F(0.73)
_SPECTRAL_XYZ = np.array((
    (53.386917738564668023, 22.981337506691024754, 0.0),
    (43.904844466369358263, 71.347795700053393866, 0.102506867965741307),
    (1.6137278251608962005, 18.422960591455485011, 31.742921188390805758),
    (20.762668673810577145, 2.3614213523314368527, 110.48009643252140334)), F)


def _parallel(function, count, step):
    """Call function(begin, end) for ranges of rows."""
    ranges = [(i, min(i + step, count)) for i in range(0, count, step)]

    def run(item):
        with np.errstate(all="ignore"):
            function(*item)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as executor:
        list(executor.map(run, ranges))


def _ray_sphere(pz, dx, dz, radius):
    """Distance along rays to a sphere of `radius` around the origin, -1 where there is none.

    The rays start at (0, 0, pz) and have the unit directions
    (dx, 0, dz); arguments are float32 numpy arrays (broadcasting) or scalars. The result is the
    distance to the first intersection in front of the origin: the exit point for an origin
    inside the sphere, the entry point for one outside; -1 where the ray misses the sphere or
    the sphere is behind the origin.

    The points of the ray are o + t d with |o + t d| = radius, so t^2 + 2 b t + c = 0 with
    b = o.d = pz dz and c = |o|^2 - radius^2 (|d| = 1, so dx is not needed). The roots are
    -b -+ sqrt(b^2 - c). They are computed in this plain form, in float32: rounded like this the
    multiple scattering sky is 10 to 20 times closer to the one of Cycles than with terms formed
    to keep the precision at the size of the earth (tests/blender_test_svm.py). An origin on the
    sphere counts as inside: the ray leaves it at the far side, or at once when it points out.
    """
    f32 = np.float32
    pz, dz = np.asarray(pz, f32), np.asarray(dz, f32)
    radius = f32(radius)
    b = pz * dz
    c = pz * pz - radius * radius
    discriminant = b * b - c
    s = np.sqrt(np.maximum(discriminant, f32(0.0)))
    # Inside, the far root is in front. Outside, the near root is in front if the ray points
    # towards the center and the line meets the sphere.
    outside = np.where((b < 0.0) & (discriminant >= 0.0), -b - s, f32(-1.0))
    return np.where(c <= 0.0, s - b, outside).astype(f32)


def _collision_coefficients(altitude, air, aerosol, ozone):
    """Extinction, scattering of aerosols and scattering of molecules."""
    aerosols = _AEROSOL_BASE_DENSITY * (np.exp(-altitude / _AEROSOL_HEIGHT_SCALE) +
                                        _AEROSOL_BACKGROUND / _AEROSOL_BASE_DENSITY) * aerosol
    log_h = np.log(np.maximum(altitude, F(1e-4)))
    square = (log_h - F(3.22261)) * (log_h - F(3.22261))
    density = F(3.78547397e20) * np.exp(-square * F(5.55555555) - log_h)
    molecular_absorption = (_OZONE_CROSS_SECTION * _OZONE_MEAN_DOBSON) * density[..., None] * ozone
    molecular_scattering = (_MOLECULAR_SCATTERING * np.exp(
        F(-0.07771971) * np.power(altitude, F(1.16364243)))[..., None]) * air
    aerosols = aerosols[..., None]
    aerosol_absorption = _AEROSOL_ABSORPTION * aerosols
    aerosol_scattering = _AEROSOL_SCATTERING * aerosols
    extinction = (aerosol_absorption + aerosol_scattering + molecular_absorption +
                  molecular_scattering)
    return extinction, aerosol_scattering, molecular_scattering


def _transmittance(cos_theta, normalized_altitude, air, aerosol, ozone):
    """Transmittance of the atmosphere from an altitude to the sun."""
    cos_theta = np.asarray(cos_theta, F)
    dx = -np.sqrt(F(1.0) - cos_theta * cos_theta)
    dz = cos_theta
    pz = np.broadcast_to(mix(_MS_EARTH_RADIUS, _MS_ATMOSPHERE_RADIUS, normalized_altitude),
                         cos_theta.shape)
    step = _ray_sphere(pz, dx, dz, _MS_ATMOSPHERE_RADIUS) / F(_MS_STEPS)
    result = np.zeros(cos_theta.shape + (4,), F)
    for i in range(_MS_STEPS):
        t = F(i + 0.5) * step
        x = dx * t
        z = pz + dz * t
        altitude = np.maximum(np.sqrt(x * x + z * z) - _MS_EARTH_RADIUS, F(0.0))
        extinction, _, _ = _collision_coefficients(altitude, air, aerosol, ozone)
        result += extinction * step[..., None]
    return np.exp(-result)


def _multiple_scattering_lut(air, aerosol, ozone):
    lut = np.empty((_LUT_Y, _LUT_X, 4), F)
    u = np.arange(_LUT_X, dtype=F) / F(_LUT_X - 1)
    v = np.arange(_LUT_Y, dtype=F) / F(_LUT_Y - 1)

    def rows(begin, end):
        cos_theta = np.broadcast_to(u * F(2.0) - F(1.0), (end - begin, _LUT_X))
        lut[begin:end] = _transmittance(cos_theta, v[begin:end, None], air, aerosol, ozone)

    _parallel(rows, _LUT_Y, 16)
    return lut


def multiple_scattering_texture(sun_elevation, altitude, air, aerosol, ozone):
    """SKY_multiple_scattering_precompute_texture: XYZ, (256, 512, 3)."""
    air, aerosol, ozone = F(air), F(aerosol), F(ozone)
    lut = _multiple_scattering_lut(air, aerosol, ozone)
    # Clamp altitude to avoid numerical issues.
    altitude = F(min(max(altitude, 1.0), 99999.0)) / F(1000.0)
    half = WIDTH // 2
    sun_cos = np.cos(F(HALF_PI) - F(sun_elevation))
    sun_x = -np.sqrt(F(1.0) - sun_cos * sun_cos)
    sun_z = sun_cos
    azimuth = F(TWO_PI) * ((np.arange(half, dtype=F) + F(0.5)) / F(WIDTH))
    cos_azimuth = np.cos(azimuth)
    pixels = np.empty((HEIGHT, WIDTH, 3), F)
    last_x = F(_LUT_X - 1)
    last_y = F(_LUT_Y - 1)

    def rows(begin, end):
        # A non-linear transformation of the elevation, to dedicate more texels to the horizon,
        # where having more detail matters.
        l = ((np.arange(begin, end, dtype=F) + F(0.5)) / F(HEIGHT)) * F(2.0) - F(1.0)
        elevation = np.copysign(l * l, l) * F(HALF_PI)
        # The ray in the plane of its azimuth: across and up. The altitude and what depends on
        # it is the same for all azimuths.
        across = np.cos(elevation)
        up = np.sin(elevation)
        origin = _MS_EARTH_RADIUS + altitude
        atmosphere = _ray_sphere(origin, across, up, _MS_ATMOSPHERE_RADIUS)
        ground = _ray_sphere(origin, across, up, _MS_EARTH_RADIUS)
        t_d = np.where(ground < 0.0, atmosphere, ground)
        ray_x = across[:, None] * cos_azimuth[None, :]
        cos_theta = -ray_x * sun_x + (-up * sun_z)[:, None]
        molecular_phase = (_RAYLEIGH_PHASE_SCALE * (F(1.0) + cos_theta * cos_theta))[..., None]
        den = F(1.0) + _MS_SQR_G + F(2.0) * _MS_G * cos_theta
        aerosol_phase = (_PHASE_ISOTROPIC * (F(1.0) - _MS_SQR_G) / (den * np.sqrt(den)))[..., None]
        dt = t_d / F(_MS_STEPS)
        count = end - begin
        molecular = np.zeros((count, half, 3), F)
        aerosols = np.zeros((count, half, 3), F)
        multiple = np.zeros((count, half, 3), F)
        transmittance = np.ones((count, 4), F)
        to_sun_ground = lut[0, _LUT_X - 1]
        row_offset = (np.arange(count) * _LUT_X)[:, None]
        table = np.empty((count, _LUT_X, 18), F)
        values = np.empty((count, half, 18), F)
        ms_spectrum = F(0.02) * np.array((0.217, 0.347, 0.594, 1.0), F)
        for i in range(_MS_STEPS):
            t = F(i + 0.5) * dt
            x = across * t
            z = origin + up * t
            d = np.sqrt(x * x + z * z)
            h = np.maximum(d - _MS_EARTH_RADIUS, F(0.0))
            normalized = h / _MS_THICKNESS
            extinction, aerosol_s, molecular_s = _collision_coefficients(h, air, aerosol, ozone)
            # Cosine of the sun at the sample.
            sample_cos = (ray_x * t[:, None] * sun_x + (z * sun_z)[:, None]) / d[:, None]

            # lookup_transmittance, of which the row is the same for all azimuths.
            y = last_y * np.clip(normalized, F(0.0), F(1.0))
            y1 = y.astype(np.int32)
            y2 = np.minimum(y1 + 1, _LUT_Y - 1)
            lut_rows = mix(lut[y1], lut[y2], (y - y1.astype(F))[:, None, None])
            u = last_x * np.clip(sample_cos * F(0.5) + F(0.5), F(0.0), F(1.0))
            x1 = u.astype(np.int32)
            fx = (u - x1.astype(F))[..., None]

            # Energy-conserving analytical integration "Physically Based Sky, Atmosphere and
            # Cloud Rendering in Frostbite" by Sebastien Hillaire.
            step_transmittance = np.exp(-dt[:, None] * extinction)
            weight = transmittance * _SUN_IRRADIANCE * (
                (F(1.0) - step_transmittance) / np.maximum(extinction, F(1e-7)))
            transmittance = transmittance * step_transmittance
            molecular_weight = molecular_s * weight
            aerosol_weight = aerosol_s * weight
            both = molecular_weight + aerosol_weight

            # lookup_multiscattering: the solid angle subtended by the planet, the light of the
            # ground and a fit of what comes from other points in the atmosphere.
            ratio = _MS_EARTH_RADIUS / d
            omega = F(TWO_PI) * (F(1.0) - np.sqrt(np.maximum(F(1.0) - ratio * ratio, F(0.0))))
            factor = (_PHASE_ISOTROPIC * omega)[:, None] * (_GROUND_ALBEDO * F(1.0 / PI))
            ground = factor * (to_sun_ground / lut_rows[:, _LUT_X - 1]) * both

            # The light of the sun and of the ground along the rows of the table, in XYZ, with
            # the differences to the next entry: they are interpolated once for all wavelengths.
            table[:, :, 0:3] = (lut_rows * molecular_weight[:, None, :]) @ _SPECTRAL_XYZ
            table[:, :, 3:6] = (lut_rows * aerosol_weight[:, None, :]) @ _SPECTRAL_XYZ
            table[:, :, 6:9] = (lut[0] * ground[:, None, :]) @ _SPECTRAL_XYZ
            np.subtract(table[:, 1:, :9], table[:, :-1, :9], out=table[:, :-1, 9:])
            table[:, -1, 9:] = 0.0
            np.take(table.reshape(-1, 18), row_offset + x1, axis=0, out=values, mode="clip")
            values[..., 9:] *= fx
            values[..., :9] += values[..., 9:]
            molecular += values[..., 0:3]
            aerosols += values[..., 3:6]
            multiple += values[..., 6:9] * sample_cos[..., None]
            fit = F(1.0) / (F(1.0) + F(5.0) * np.exp(F(-17.92) * sample_cos))
            multiple += fit[..., None] * ((ms_spectrum * both) @ _SPECTRAL_XYZ)[:, None, :]
        xyz = molecular_phase * molecular + aerosol_phase * aerosols + multiple
        pixels[begin:end, :half] = xyz
        pixels[begin:end, half:] = xyz[:, ::-1]

    _parallel(rows, HEIGHT, 32)
    return pixels


def multiple_scattering_sun(sun_elevation, angular_diameter, altitude, air, aerosol, ozone):
    """XYZ of the lowest and the highest point of the disc of the sun."""
    altitude = F(min(max(altitude, 1.0), 99999.0)) / F(1000.0)
    half_angular = F(angular_diameter) / F(2.0)
    solid_angle = F(TWO_PI) * (F(1.0) - np.cos(half_angular))
    result = []
    for elevation in (F(sun_elevation) - half_angular, F(sun_elevation) + half_angular):
        cos_angle = np.cos(F(HALF_PI) - elevation)
        transmittance = _transmittance(np.array([cos_angle], F), altitude / _MS_THICKNESS, F(air),
                                       F(aerosol), F(ozone))[0]
        result.append((_SUN_IRRADIANCE * transmittance / solid_angle) @ _SPECTRAL_XYZ)
    return result


# ------------------------------------------------------------------------------------------------
# Single scattering.

_SS_RAYLEIGH_SCALE = F(8e3)
_SS_MIE_SCALE = F(1.2e3)
_SS_MIE_COEFF = F(2e-5)
_SS_MIE_G = F(0.76)
_SS_SQR_G = F(_SS_MIE_G * _SS_MIE_G)
_SS_EARTH_RADIUS = F(6360e3)
_SS_ATMOSPHERE_RADIUS = F(6420e3)
_SS_STEPS = 32
_SS_STEP_LAMBDA = F(20.0)
_SS_IRRADIANCE = np.array((
    1.45756829855592995315, 1.56596305559738380175, 1.65148449067670455293,
    1.71496242737209314555, 1.75797983805020541226, 1.78256407885924539336,
    1.79095108475838560302, 1.78541550133410664714, 1.76815554864306845317,
    1.74122069647250410362, 1.70647127164943679389, 1.66556087452739887134,
    1.61993437242451854274, 1.57083597368892080581, 1.51932335059305478886,
    1.46628494965214395407, 1.41245852740172450623, 1.35844961970384092709,
    1.30474913844739281998, 1.25174963272610817455, 1.19975998755420620867), F)
_SS_RAYLEIGH_COEFF = np.array((
    0.00005424820087636473, 0.00004418549866505454, 0.00003635151910165377,
    0.00003017929012024763, 0.00002526320226989157, 0.00002130859310621843,
    0.00001809838025320633, 0.00001547057129129042, 0.00001330284977336850,
    0.00001150184784075764, 0.00000999557429990163, 0.00000872799973630707,
    0.00000765513700977967, 0.00000674217203751443, 0.00000596134125832052,
    0.00000529034598065810, 0.00000471115687557433, 0.00000420910481110487,
    0.00000377218381260133, 0.00000339051255477280, 0.00000305591531679811), F)
_SS_OZONE_COEFF = np.array((
    0.00000000325126849861, 0.00000000585395365047, 0.00000001977191155085,
    0.00000007309568762914, 0.00000020084561514287, 0.00000040383958096161,
    0.00000063551335912363, 0.00000096707041180970, 0.00000154797400424410,
    0.00000209038647223331, 0.00000246128056164565, 0.00000273551299461512,
    0.00000215125863128643, 0.00000159051840791988, 0.00000112356197979857,
    0.00000073527551487574, 0.00000046450130357806, 0.00000033096079921048,
    0.00000022512612292678, 0.00000014879129266490, 0.00000016828623364192), F)
_SS_CMF_XYZ = np.array((
    (0.00136800000, 0.00003900000, 0.00645000100), (0.01431000000, 0.00039600000, 0.06785001000),
    (0.13438000000, 0.00400000000, 0.64560000000), (0.34828000000, 0.02300000000, 1.74706000000),
    (0.29080000000, 0.06000000000, 1.66920000000), (0.09564000000, 0.13902000000, 0.81295010000),
    (0.00490000000, 0.32300000000, 0.27200000000), (0.06327000000, 0.71000000000, 0.07824999000),
    (0.29040000000, 0.95400000000, 0.02030000000), (0.59450000000, 0.99500000000, 0.00390000000),
    (0.91630000000, 0.87000000000, 0.00165000100), (1.06220000000, 0.63100000000, 0.00080000000),
    (0.85444990000, 0.38100000000, 0.00019000000), (0.44790000000, 0.17500000000, 0.00002000000),
    (0.16490000000, 0.06100000000, 0.00000000000), (0.04677000000, 0.01700000000, 0.00000000000),
    (0.01135916000, 0.00410200000, 0.00000000000), (0.00289932700, 0.00104700000, 0.00000000000),
    (0.00069007860, 0.00024920000, 0.00000000000), (0.00016615050, 0.00006000000, 0.00000000000),
    (0.00004150994, 0.00001499000, 0.00000000000)), F)
_SS_NODES = np.array((0.006811185292, 0.03614807107, 0.09004346519, 0.1706680068, 0.2818362161,
                      0.4303406404, 0.6296271457, 0.9145252695), F)
_SS_WEIGHTS = np.array((0.01750893642, 0.04135477391, 0.06678839063, 0.09507698807, 0.1283416365,
                        0.1707430204, 0.2327233347, 0.3562490486), F)


def _ss_density(height):
    ozone = np.maximum(F(0.0), F(1.0) - np.abs(height - F(25000.0)) / F(15000.0))
    return (np.exp(-height / _SS_RAYLEIGH_SCALE), np.exp(-height / _SS_MIE_SCALE), ozone)


def _ss_optical_depth(x, y, z, direction):
    """Optical depth of Rayleigh, Mie and ozone along a ray to the end of the atmosphere, with a
    Gauss-Laguerre quadrature."""
    b = F(-2.0) * (direction[0] * -x + direction[1] * -y + direction[2] * -z)
    c = x * x + y * y + z * z - _SS_ATMOSPHERE_RADIUS * _SS_ATMOSPHERE_RADIUS
    # The direction is normalized, this is the distance to the end.
    t = (-b + np.sqrt(b * b - F(4.0) * c)) / F(2.0)
    total = [F(0.0), F(0.0), F(0.0)]
    for node, weight in zip(_SS_NODES, _SS_WEIGHTS):
        s = node * t
        px = x + s * direction[0]
        py = y + s * direction[1]
        pz = z + s * direction[2]
        height = np.sqrt(px * px + py * py + pz * pz) - _SS_EARTH_RADIUS
        for i, density in enumerate(_ss_density(height)):
            total[i] = total[i] + density * weight
    return [value * t for value in total]


def single_scattering_texture(sun_elevation, altitude, air, aerosol, ozone):
    """SKY_single_scattering_precompute_texture: XYZ, (256, 512, 3)."""
    altitude = F(min(max(altitude, 1.0), 59999.0))
    half_width = WIDTH // 2
    half_height = HEIGHT // 2
    camera_z = _SS_EARTH_RADIUS + altitude
    sun = (np.cos(F(sun_elevation)), F(0.0), np.sin(F(sun_elevation)))
    longitude = (F(TWO_PI) / F(WIDTH)) * np.arange(half_width, dtype=F) - F(PI)
    cos_lon = np.cos(longitude)
    sin_lon = np.sin(longitude)
    scales = (F(air), F(aerosol), F(ozone))
    pixels = np.zeros((HEIGHT, WIDTH, 3), F)

    def rows(begin, end):
        # Sample more pixels toward the horizon.
        l = np.arange(begin + half_height, end + half_height, dtype=F) / F(half_height) - F(1.0)
        latitude = F(HALF_PI) * (l * l)
        cos_lat = np.cos(latitude)[:, None]
        dir_x = cos_lat * cos_lon
        dir_y = cos_lat * sin_lon
        dir_z = np.sin(latitude)[:, None]
        b = F(-2.0) * (dir_z * -camera_z)
        c = camera_z * camera_z - _SS_ATMOSPHERE_RADIUS * _SS_ATMOSPHERE_RADIUS
        ray_length = (-b + np.sqrt(b * b - F(4.0) * c)) / F(2.0)
        segment = ray_length / F(_SS_STEPS)
        mu = dir_x * sun[0] + dir_z * sun[2]
        phase_rayleigh = (F(0.1875) / F(PI)) * (F(1.0) + mu * mu)
        phase_mie = (F(3.0) * (F(1.0) - _SS_SQR_G) * (F(1.0) + mu * mu)) / (
            F(8.0 * PI) * (F(2.0) + _SS_SQR_G) *
            np.power(F(1.0) + _SS_SQR_G - F(2.0) * _SS_MIE_G * mu, F(1.5)))
        optical_depth = [F(0.0), F(0.0), F(0.0)]
        seg_x = segment * dir_x
        seg_y = segment * dir_y
        seg_z = segment * dir_z
        # The density and in-scattering of each segment is evaluated at its middle.
        x = F(0.5) * seg_x
        y = F(0.5) * seg_y
        z = camera_z + F(0.5) * seg_z
        spectrum = np.zeros((end - begin, half_width, 21), F)
        for _ in range(_SS_STEPS):
            height = np.sqrt(x * x + y * y + z * z) - _SS_EARTH_RADIUS
            density = [d * s for d, s in zip(_ss_density(height), scales)]
            optical_depth = [o + segment * d for o, d in zip(optical_depth, density)]
            # If the Earth isn't in the way, evaluate inscattering from the Sun.
            lit = np.ones((1, 1), bool)
            if sun[2] < 0.0:
                b = F(-2.0) * (sun[0] * -x + sun[2] * -z)
                c = x * x + y * y + z * z - _SS_EARTH_RADIUS * _SS_EARTH_RADIUS
                lit = ~(b * b - F(4.0) * c >= 0.0)
            if lit.any():
                light = _ss_optical_depth(x, y, z, sun)
                total = [o + a * s for o, a, s in zip(optical_depth, light, scales)]
                attenuation = np.exp(-(total[0][..., None] * _SS_RAYLEIGH_COEFF +
                                       total[1][..., None] * (F(1.11) * _SS_MIE_COEFF) +
                                       total[2][..., None] * _SS_OZONE_COEFF))
                attenuation *= ((phase_rayleigh * density[0])[..., None] * _SS_RAYLEIGH_COEFF +
                                (phase_mie * density[1])[..., None] * _SS_MIE_COEFF)
                attenuation *= (segment * lit)[..., None]
                spectrum += attenuation
            x = x + seg_x
            y = y + seg_y
            z = z + seg_z
        xyz = (spectrum * _SS_IRRADIANCE) @ _SS_CMF_XYZ * _SS_STEP_LAMBDA
        pixels[half_height + begin:half_height + end, :half_width] = xyz
        pixels[half_height + begin:half_height + end, half_width:] = xyz[:, ::-1]

    _parallel(rows, half_height, 32)

    # Fill in the lower hemisphere by fading out the horizon.
    l = np.arange(half_height, dtype=F) / F(half_height) - F(1.0)
    dir_z = np.sin(F(HALF_PI) * (l * l))
    fade = F(1.0) - dir_z * F(2.5)
    fade = np.where(dir_z < 0.4, fade * fade * fade, F(0.0))
    pixels[:half_height] = pixels[half_height][None] * fade[:, None, None]
    return pixels


def single_scattering_sun(sun_elevation, angular_diameter, altitude, air, aerosol):
    """XYZ of the lowest and the highest point of the disc of the sun."""
    altitude = F(min(max(altitude, 1.0), 59999.0))
    half_angular = F(angular_diameter) / F(2.0)
    solid_angle = F(TWO_PI) * (F(1.0) - np.cos(half_angular))
    bottom = max(F(sun_elevation) - half_angular, F(0.0))
    top = max(F(sun_elevation) + half_angular, F(0.0))
    # Black pixels if the sun is below the horizon.
    if not top > 0.0:
        return [np.zeros(3, F), np.zeros(3, F)]
    result = []
    for elevation in (bottom, top):
        direction = (np.cos(elevation), F(0.0), np.sin(elevation))
        position = [np.array([c], F) for c in (0.0, 0.0, _SS_EARTH_RADIUS + altitude)]
        depth = _ss_optical_depth(*position, direction)
        transmittance = (_SS_RAYLEIGH_COEFF * depth[0] * F(air) +
                         F(1.11) * _SS_MIE_COEFF * depth[1] * F(aerosol))
        spectrum = _SS_IRRADIANCE * np.exp(-transmittance) / solid_angle
        result.append(spectrum @ _SS_CMF_XYZ * _SS_STEP_LAMBDA)
    return result


def earth_intersection_angle(altitude):
    return HALF_PI - math.asin(_MS_EARTH_RADIUS / (_MS_EARTH_RADIUS + F(altitude) / F(1000.0)))


# ------------------------------------------------------------------------------------------------
# Hosek and Wilkie.

def hosek_state(turbidity, albedo, elevation):
    """Parameters and radiances of the channels X, Y and Z."""
    from . import sky_hosek_data as data

    # The data starts with a turbidity of 1.
    turbidity = min(max(turbidity, 1.0), 10.0)
    index = int(turbidity)
    remainder = turbidity - index
    t = max(elevation / HALF_PI, 0.0) ** (1.0 / 3.0)
    bezier = np.array([(1.0 - t) ** 5, 5.0 * (1.0 - t) ** 4 * t, 10.0 * (1.0 - t) ** 3 * t ** 2,
                       10.0 * (1.0 - t) ** 2 * t ** 3, 5.0 * (1.0 - t) * t ** 4, t ** 5])
    configs = []
    radiances = []
    for config, radiance in zip(data.CONFIG, data.RADIANCE):
        c = np.zeros(9)
        r = 0.0
        for a, albedo_weight in ((0, 1.0 - albedo), (1, albedo)):
            for step, weight in ((index - 1, 1.0 - remainder), (index, remainder)):
                if step > 9:
                    continue
                c += albedo_weight * weight * (bezier @ config[a, step])
                r += albedo_weight * weight * (bezier @ radiance[a, step])
        configs.append(c)
        radiances.append(r)
    return configs, radiances


# ------------------------------------------------------------------------------------------------
# The node.

_cache = {}
_cache_lock = threading.Lock()


def scattering_texture(multiple, sun_elevation, altitude, air, aerosol, ozone):
    """Lookup table of the sky, for image.interpolate. The last ones are kept."""
    key = (bool(multiple),) + tuple(float(F(v)) for v in
                                    (sun_elevation, altitude, air, aerosol, ozone))
    with _cache_lock:
        texture = _cache.get(key)
        if texture is None:
            function = multiple_scattering_texture if multiple else single_scattering_texture
            with np.errstate(all="ignore"):
                xyz = function(*key[1:])
            # Values which are not finite are replaced by black, as when Cycles loads images.
            xyz[~np.isfinite(xyz).all(axis=2)] = 0.0
            rgba = np.ones(xyz.shape[:2] + (4,), F)
            rgba[:, :, :3] = xyz
            texture = image.Texture(rgba)
            while len(_cache) >= 8:
                _cache.pop(next(iter(_cache)))
            _cache[key] = texture
    return texture


def simplify_settings(sun_elevation, sun_rotation):
    """SkyTextureNode::simplify_settings: the angles in the ranges which the shading code supports,
    so that users are able to animate the daylight cycle."""
    elevation = math.fmod(sun_elevation, TWO_PI)
    rotation = sun_rotation
    if abs(elevation) >= PI:
        elevation -= math.copysign(2.0, elevation) * PI
    if elevation >= HALF_PI or elevation <= -HALF_PI:
        elevation = math.copysign(PI, elevation) - elevation
        rotation += PI
    rotation = math.fmod(rotation, TWO_PI)
    if rotation < 0.0:
        rotation += TWO_PI
    return elevation, TWO_PI - rotation


def _perez(lam, theta, gamma):
    cos_gamma = np.cos(gamma)
    return ((1.0 + lam[0] * np.exp(lam[1] / np.cos(theta))) *
            (1.0 + lam[2] * np.exp(lam[3] * gamma) + lam[4] * cos_gamma * cos_gamma))


def _angles(d, sun_theta, sun_phi):
    """Angles to the zenith and to the sun."""
    theta, phi = direction_to_spherical(d)
    phi = -phi + HALF_PI
    cos_psi = (np.sin(theta) * math.sin(sun_theta) * np.cos(sun_phi - phi) +
               np.cos(theta) * math.cos(sun_theta))
    # Clamp theta to horizon.
    return np.minimum(theta, HALF_PI - 0.001), safe_acos(cos_psi)


class Sky:
    """Settings of a sky texture node, precomputed for lookups."""

    def __init__(self, node, simplified):
        self.type = node["sky_type"]
        if self.type in {"preetham", "hosek_wilkie"}:
            x, y, z = node["sun_direction"]
            self.theta = math.acos(min(max(z, -1.0), 1.0))
            self.phi = math.atan2(x, y)
            if self.type == "preetham":
                self._init_preetham(node["turbidity"])
            else:
                self._init_hosek(node["turbidity"], node["ground_albedo"])
            return
        multiple = self.type != "single_scattering"
        elevation = node["sun_elevation"]
        rotation = node["sun_rotation"]
        if not simplified:
            elevation, rotation = simplify_settings(elevation, rotation)
        altitude = node["altitude"]
        air = node["air_density"]
        aerosol = node["aerosol_density"]
        ozone = node["ozone_density"]
        self.elevation = elevation
        self.rotation = rotation
        # Clamping for numerical precision.
        size = max(node["sun_size"], 0.0005)
        self.angular_diameter = size if node["sun_disc"] else -1.0
        self.intensity = node["sun_intensity"]
        self.earth_angle = -earth_intersection_angle(altitude)
        with np.errstate(all="ignore"):
            if multiple:
                sun = multiple_scattering_sun(elevation, size, altitude, air, aerosol, ozone)
            else:
                sun = single_scattering_sun(elevation, size, altitude, air, aerosol)
        self.pixel_bottom, self.pixel_top = (const3(c) for c in sun)
        self.texture = scattering_texture(multiple, elevation, altitude, air, aerosol, ozone)

    def _init_preetham(self, T):
        theta = self.theta
        theta2 = theta * theta
        theta3 = theta2 * theta
        T2 = T * T
        chi = (4.0 / 9.0 - T / 120.0) * (PI - 2.0 * theta)
        Y = ((4.0453 * T - 4.9710) * math.tan(chi) - 0.2155 * T + 2.4192) * 0.06
        x = ((0.00166 * theta3 - 0.00375 * theta2 + 0.00209 * theta) * T2 +
             (-0.02903 * theta3 + 0.06377 * theta2 - 0.03202 * theta + 0.00394) * T +
             (0.11693 * theta3 - 0.21196 * theta2 + 0.06052 * theta + 0.25886))
        y = ((0.00275 * theta3 - 0.00610 * theta2 + 0.00317 * theta) * T2 +
             (-0.04214 * theta3 + 0.08970 * theta2 - 0.04153 * theta + 0.00516) * T +
             (0.15346 * theta3 - 0.26756 * theta2 + 0.06670 * theta + 0.26688))
        self.config = (
            (0.1787 * T - 1.4630, -0.3554 * T + 0.4275, -0.0227 * T + 5.3251,
             0.1206 * T - 2.5771, -0.0670 * T + 0.3703),
            (-0.0193 * T - 0.2592, -0.0665 * T + 0.0008, -0.0004 * T + 0.2125,
             -0.0641 * T - 0.8989, -0.0033 * T + 0.0452),
            (-0.0167 * T - 0.2608, -0.0950 * T + 0.0092, -0.0079 * T + 0.2102,
             -0.0441 * T - 1.6537, -0.0109 * T + 0.0529))
        with np.errstate(all="ignore"):
            self.radiance = [float(value / _perez(lam, 0.0, theta))
                             for value, lam in zip((Y, x, y), self.config)]

    def _init_hosek(self, turbidity, albedo):
        self.theta = min(max(self.theta, 0.0), HALF_PI)
        configs, radiances = hosek_state(turbidity, albedo, HALF_PI - self.theta)
        self.config = [[float(v) for v in c] for c in configs]
        self.radiance = [float(r) for r in radiances]

    def evaluate(self, d, space, hide_sun):
        """Color for directions, `space` is the color.ColorSpace of the result."""
        if self.type == "preetham":
            theta, gamma = _angles(d, self.theta, self.phi)
            Y, x, y = (radiance * _perez(lam, theta, gamma)
                       for radiance, lam in zip(self.radiance, self.config))
            return space.from_xyz_clamped(color_util.xyy_to_xyz(x, y, Y))
        if self.type == "hosek_wilkie":
            return self._evaluate_hosek(d, space)
        return self._evaluate_scattering(d, space, hide_sun)

    def _evaluate_hosek(self, d, space):
        theta, gamma = _angles(d, self.theta, self.phi)
        cos_theta = np.cos(theta)
        cos_gamma = np.cos(gamma)
        ray = cos_gamma * cos_gamma
        zenith = np.sqrt(cos_theta)
        xyz = []
        for c, radiance in zip(self.config, self.radiance):
            exp = np.exp(c[4] * gamma)
            mie = (1.0 + ray) / np.power(1.0 + c[8] * c[8] - 2.0 * c[8] * cos_gamma, F(1.5))
            value = (1.0 + c[0] * np.exp(c[1] / (cos_theta + 0.01))) * (
                c[2] + c[3] * exp + c[5] * ray + c[6] * mie + c[7] * zenith)
            xyz.append(value * radiance)
        return tuple(c * (TWO_PI / 683.0) for c in space.from_xyz_clamped(xyz))

    def _sun(self, d, elevation, xyz):
        """Add the disc of the sun."""
        half = self.angular_diameter * 0.5
        theta = self.elevation - HALF_PI
        phi = self.rotation - HALF_PI
        sun = const3((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi),
                      math.cos(theta)))
        # Most directions are far away from the sun.
        n = max(c.size for c in (*d, *xyz))
        near = dot(d, sun) >= length(d) * math.cos(min(half + 0.01, PI))
        index = np.flatnonzero(np.broadcast_to(near, (n,)))
        if index.size == 0:
            return xyz

        def at(a):
            return np.broadcast_to(a, (n,))[index]

        e = at(elevation)
        a = tuple(at(c) for c in d)
        angle = 2.0 * np.arctan2(length(sub(a, sun)), length(tuple(x + y for x, y in zip(a, sun))))
        y = ((e - self.elevation) / self.angular_diameter) + 0.5
        ratio = angle / half
        # Limb darkening, coefficient is 0.6.
        darkening = 1.0 - 0.6 * (1.0 - np.sqrt(1.0 - ratio * ratio))
        inside = (angle < half) & (e > self.earth_angle)
        result = []
        for c, bottom, top in zip(xyz, self.pixel_bottom, self.pixel_top):
            c = np.array(np.broadcast_to(c, (n,)))
            c[index] += np.where(inside, mix(bottom, top, y) * self.intensity * darkening, F(0.0))
            result.append(c)
        return tuple(result)

    def _evaluate_scattering(self, d, space, hide_sun):
        theta, phi = direction_to_spherical(d)
        elevation = HALF_PI - theta
        x = fract((-phi - HALF_PI + self.rotation) * (0.5 / PI))
        # Undo the non-linear transformation from the sky LUT.
        y = np.copysign(np.sqrt(np.abs(elevation) * (2.0 / PI)), elevation) * 0.5 + 0.5
        rgba = image.interpolate(self.texture, x, y, "linear", "clamp")
        xyz = (rgba[:, 0], rgba[:, 1], rgba[:, 2])
        if self.angular_diameter >= 0.0 and not hide_sun:
            xyz = self._sun(d, elevation, xyz)
        return space.from_xyz_clamped(xyz)
