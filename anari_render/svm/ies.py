# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""IES files (util/ies.cpp) and their lookup (kernel/util/ies.h)."""

import functools
import math

import numpy as np

from .vec import PI, TWO_PI, cubic_interp


def _close(a, b):
    return abs(a - b) < 1e-4


class _Parser:
    def __init__(self, text):
        self.words = text.replace(",", " ").split()
        self.position = 0

    def double(self):
        value = float(self.words[self.position])
        self.position += 1
        return value

    def long(self):
        return int(self.double())


def _parse(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = text.find("\nTILT=")
    if start < 0:
        return None
    if text.startswith("\nTILT=INCLUDE", start):
        parser = _Parser(text[start + 13:])
        parser.double()  # Lamp to Luminaire geometry.
        for _ in range(2 * parser.long()):  # Angles and factors.
            parser.double()
    else:
        line = text.find("\n", start + 1)
        if line < 0:
            return None
        parser = _Parser(text[line + 1:])
    parser.long()  # Number of lamps.
    parser.double()  # Lumens per lamp.
    factor = parser.double()  # Candela multiplier.
    v_count = parser.long()
    h_count = parser.long()
    kind = parser.long()
    if kind not in {1, 2, 3}:
        return None
    parser.long()  # Unit of the geometry data.
    for _ in range(3):  # Width, length and height.
        parser.double()
    factor *= parser.double()  # Ballast factor.
    factor *= parser.double()  # Ballast-Lamp Photometric factor.
    parser.double()  # Input Watts.
    # From candela to the Watt Cycles expects for the strength of lights, with the luminous
    # efficacy of the standard illuminant D65: 4*pi/177.83.
    factor *= 0.0706650768394
    v_angles = [parser.double() for _ in range(v_count)]
    h_angles = [parser.double() for _ in range(h_count)]
    intensity = [[factor * parser.double() for _ in range(v_count)] for _ in range(h_count)]
    return kind, v_angles, h_angles, intensity


def _process_type_a(v_angles, h_angles, intensity):
    v_angles = [a + 90.0 for a in v_angles]
    # Type A goes from -90 to 90 degrees, which is mapped to 270 to 90 respectively in Type C.
    new_angles = [180.0 - a for a in reversed(h_angles)]
    new_intensity = list(reversed(intensity))
    if _close(h_angles[0], 0.0):
        # Mirrored, the negative range comes after the original entries.
        new_angles += [180.0 + a for a in h_angles[1:]]
        new_intensity += intensity[1:]
    return v_angles, new_angles, new_intensity


def _process_type_b(v_angles, h_angles, intensity):
    # A different coordinate system where the polar axis is horizontal: the angles are transposed.
    intensity = [list(row) for row in zip(*intensity)]
    h_angles, v_angles = v_angles, h_angles
    if _close(h_angles[0], 0.0):
        new_angles = ([90.0 - a for a in reversed(h_angles[1:])] + [90.0 + a for a in h_angles])
        intensity = list(reversed(intensity[1:])) + intensity
        h_angles = new_angles
    else:
        h_angles = [a + 90.0 for a in h_angles]
    if _close(v_angles[0], 0.0):
        intensity = [list(reversed(row[1:])) + row for row in intensity]
        v_angles = ([90.0 - a for a in reversed(v_angles[1:])] + [90.0 + a for a in v_angles])
    else:
        v_angles = [a + 90.0 for a in v_angles]
    return v_angles, h_angles, intensity


def _process_type_c(v_angles, h_angles, intensity):
    if _close(h_angles[0], 90.0):
        # Some files are stored from 90 to 270 degrees, rotate them to the regular range.
        h_angles = [a - 90.0 for a in h_angles]
    if len(h_angles) == 1:
        h_angles = [0.0, 360.0]
        intensity = intensity + [intensity[0]]
    # Only one quadrant or two of them are defined.
    for limit, full in ((90.0, 180.0), (180.0, 360.0)):
        if _close(h_angles[-1], limit):
            count = len(h_angles)
            h_angles = h_angles + [full - h_angles[i] for i in range(count - 2, -1, -1)]
            intensity = intensity + [intensity[i] for i in range(count - 2, -1, -1)]
    # Some files skip the 360 degrees entry (contrary to the standard).
    if _close(h_angles[0], 0.0) and not _close(h_angles[-1], 360.0):
        last_step = h_angles[-1] - h_angles[-2]
        first_step = h_angles[1] - h_angles[0]
        gap = 360.0 - h_angles[-1]
        if _close(last_step, gap) or _close(first_step, gap):
            h_angles = h_angles + [360.0]
            intensity = intensity + [intensity[0]]
    return v_angles, h_angles, intensity


class IES:
    def __init__(self, v_angles, h_angles, intensity):
        radians = np.float32(PI) / np.float32(180.0)
        self.v_angles = np.array(v_angles, np.float32) * radians
        self.h_angles = np.array(h_angles, np.float32) * radians
        self.intensity = np.array(intensity, np.float32)

    def lookup(self, h_angle, v_angle):
        """kernel_ies_interp, for angles of shape (n,)."""
        h_angles = self.h_angles
        v_angles = self.v_angles
        h_count = h_angles.size
        v_count = v_angles.size
        if h_count < 2 or v_count < 2:
            return np.zeros_like(h_angle)
        v_low, v_high = float(v_angles[0]), float(v_angles[-1])
        h_low, h_high = float(h_angles[0]), float(h_angles[-1])
        valid = ((v_angle >= v_low) & (v_angle < v_high) &
                 (h_angle >= h_low) & (h_angle < h_high))
        # Wrap around for cubic interpolation where the angles cover the full range. In float32 as
        # in the kernel, where nothing is left of the tolerance at the upper end.
        tolerance = np.float32(1e-7)
        wrap_h = h_low < 1e-7 and h_high > np.float32(TWO_PI) - tolerance
        wrap_vlow = v_low < 1e-7
        wrap_vhigh = v_high > np.float32(PI) - tolerance
        h_i = np.clip(np.searchsorted(h_angles, h_angle, side="left") - 1, 0, h_count - 2)
        v_i = np.clip(np.searchsorted(v_angles, v_angle, side="left") - 1, 0, v_count - 2)
        h_frac = (h_angle - h_angles[h_i]) / (h_angles[h_i + 1] - h_angles[h_i])
        v_frac = (v_angle - v_angles[v_i]) / (v_angles[v_i + 1] - v_angles[v_i])
        table = self.intensity

        def vertical(h):
            c = table[h, v_i + 1]
            b = table[h, v_i]
            a = np.where(v_i > 0, table[h, np.maximum(v_i - 1, 0)], table[h, 1] if wrap_vlow else b)
            d = np.where(v_i + 2 < v_count, table[h, np.minimum(v_i + 2, v_count - 1)],
                         table[h, v_count - 2] if wrap_vhigh else c)
            return cubic_interp(a, b, c, d, v_frac)

        b = vertical(h_i)
        c = vertical(h_i + 1)
        # The last entry (360 degrees) equals the first one, the one before is used.
        before = vertical(np.where(h_i > 0, h_i - 1, h_count - 2))
        a = before if wrap_h else np.where(h_i > 0, before, b)
        after = vertical(np.where(h_i + 2 < h_count, h_i + 2, 1))
        d = after if wrap_h else np.where(h_i + 2 < h_count, after, b)
        # Cubic interpolation can result in negative values, so get rid of them.
        result = np.maximum(cubic_interp(a, b, c, d, h_frac), 0.0)
        return np.where(valid, result, np.float32(0.0))


@functools.lru_cache(maxsize=32)
def load(text):
    """IES of the text of a file, None when it is not valid."""
    try:
        parsed = _parse(text)
        if parsed is None:
            return None
        kind, v_angles, h_angles, intensity = parsed
        if not v_angles or not h_angles:
            return None
        process = {1: _process_type_c, 2: _process_type_b, 3: _process_type_a}[kind]
        ies = IES(*process(v_angles, h_angles, intensity))
    except (ValueError, IndexError):
        return None
    if not all(math.isfinite(float(a[0])) for a in (ies.v_angles, ies.h_angles)):
        return None
    return ies
