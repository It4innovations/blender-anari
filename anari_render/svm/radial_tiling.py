# SPDX-FileCopyrightText: 2024-2025 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Radial tiling (kernel/svm/radial_tiling_shared.h).

Naming convention of the original: let x and y be 2D vectors. The length of X is expressed as l_x.
The counterclockwise unsigned angle from X to Y is expressed as x_A_y, the signed angle as x_SA_y,
a mirrored signed angle as x_MSA_y. The ratio of scalars z/w is expressed as z_R_w.
"""

import numpy as np

from .vec import PI, TWO_PI, clamp, mix

_F0 = np.float32(0.0)
_F1 = np.float32(1.0)


def _segments(sides, x, y):
    x_A_coord = np.arctan2(y, x) + np.where(y < 0.0, np.float32(TWO_PI), _F0)
    half = PI / sides
    segment_id = np.floor(x_A_coord / (2.0 * half))
    return x_A_coord, half, segment_id, x_A_coord - segment_id * (2.0 * half)


def _signed(value, mask):
    return np.where(mask, -value, value)


def _rounded_parameter(l, angle, coord_A_bevel_start, spline_start):
    """The parameter in the rounded part next to a segment divider."""
    cos = l * np.cos(angle)
    near = (cos * coord_A_bevel_start +
            0.5 * (1.0 - cos) * coord_A_bevel_start * coord_A_bevel_start / spline_start)
    far = spline_start * (0.5 * cos - 0.5) + coord_A_bevel_start
    return l * np.sin(angle) + np.where(coord_A_bevel_start < spline_start, near, far)


def _size(l, slope, spline_start, roundness, bevel_start):
    """What normalizes the parameter: its value at the segment divider."""
    return l * slope + spline_start * (0.5 * l + 0.5) + roundness * bevel_start


def _regular_rounded(normalize, roundness, l_coord, half, coord_angle):
    """Both parts of a regular polygon with roundness in between 0 and 1."""
    tan = np.tan(half)
    bevel_start = half - np.arctan((1.0 - roundness) * tan)
    rest = half - bevel_start
    spline_start = (1.0 - roundness) * bevel_start
    unit = np.tan(rest) + spline_start + roundness * bevel_start
    negative = coord_angle < half

    # Straight part.
    l_s = l_coord * np.cos(half - coord_angle)
    r_s = l_s * np.tan(np.abs(half - coord_angle))
    if normalize:
        r_s = r_s / _size(l_s, np.tan(rest), spline_start, roundness, bevel_start)

    # Rounded part.
    nearest = coord_angle - np.where(coord_angle > half, 2.0 * half, _F0)
    l_center = (1.0 - roundness) / np.cos(half)
    c = np.cos(nearest) * l_center
    l_r = l_coord / (c + np.sqrt(c * c + roundness * roundness - l_center * l_center))
    coord_A_bevel_start = bevel_start - np.abs(nearest)
    r_r = _rounded_parameter(l_coord, rest, coord_A_bevel_start, spline_start)
    if normalize:
        r_r = r_r / mix(_size(l_r, np.tan(rest), spline_start, roundness, bevel_start),
                        l_coord * np.sin(rest) +
                        spline_start * (0.5 * l_coord * np.cos(rest) + 0.5) +
                        roundness * bevel_start,
                        coord_A_bevel_start / bevel_start)

    rounded = (coord_angle >= 2.0 * half - bevel_start) | (coord_angle < bevel_start)
    return (np.where(rounded, l_r, l_s), _signed(np.where(rounded, r_r, r_s), negative), unit)


def _irregular(normalize, sides, roundness, l_coord, x, y):
    x_A_coord, half, segment_id, coord_angle = _segments(sides, x, y)
    bevel_start = half - np.arctan((1.0 - roundness) * np.tan(half))
    rest = half - bevel_start
    spline_start = (1.0 - roundness) * bevel_start

    last_half = PI - np.floor(sides) * half
    last = 2.0 * last_half
    inner_start = last_half - np.arctan((1.0 - roundness) * np.tan(last_half))
    inner_rest = last_half - inner_start
    inner_spline = (1.0 - roundness) * inner_start
    l_radius = roundness * np.tan(last_half) / np.tan(0.5 * (half + last_half))
    center_x = np.cos(inner_start) / np.cos(inner_rest) - l_radius * np.cos(last_half)
    center_y = l_radius * np.sin(last_half) - np.sin(inner_start) / np.cos(inner_rest)
    outer_start = np.arctan((center_y + l_radius * np.sin(half)) /
                            (center_x + l_radius * np.cos(half)))
    outer_rest = half - outer_start
    effective = 1.0 - np.tan(half - outer_start) / np.tan(half)
    outer_spline = (1.0 - effective) * outer_start
    ratio = np.cos(half) / np.cos(last_half)

    regular = (x_A_coord >= outer_start) & (x_A_coord < TWO_PI - last - outer_start)
    regular_unit = np.tan(rest) + spline_start + roundness * bevel_start
    regular_angle = segment_id * (2.0 * half) + half
    last_angle = segment_id * (2.0 * half) + last_half
    below = coord_angle < half
    below_last = coord_angle < last_half

    # Regular straight part, next to the irregular one its size is another one.
    l_1 = l_coord * np.cos(half - coord_angle)
    r_1 = l_1 * np.tan(np.abs(half - coord_angle))
    outer = (x_A_coord >= TWO_PI - last - half) | (x_A_coord < half)
    if normalize:
        r_1 = r_1 / np.where(
            outer, _size(l_1, np.tan(outer_rest), outer_spline, effective, outer_start),
            _size(l_1, np.tan(rest), spline_start, roundness, bevel_start))
    r_1 = _signed(r_1, below)
    straight = (((coord_angle >= bevel_start) & (coord_angle < 2.0 * half - bevel_start)) |
                (x_A_coord >= TWO_PI - last - bevel_start) | (x_A_coord < bevel_start))

    # Regular rounded part.
    nearest = coord_angle - np.where(coord_angle > half, 2.0 * half, _F0)
    l_center = (1.0 - roundness) / np.cos(half)
    c = np.cos(nearest) * l_center
    l_2 = l_coord / (c + np.sqrt(c * c + roundness * roundness - l_center * l_center))
    to_start = bevel_start - np.abs(nearest)
    r_2 = _rounded_parameter(l_coord, rest, to_start, spline_start)
    if normalize:
        r_2 = r_2 / mix(_size(l_2, np.tan(rest), spline_start, roundness, bevel_start),
                        l_coord * np.sin(rest) +
                        spline_start * (0.5 * l_coord * np.cos(rest) + 0.5) +
                        roundness * bevel_start, to_start / bevel_start)
    r_2 = _signed(r_2, below)

    # Irregular straight part.
    l_last = l_coord * np.cos(last_half - coord_angle)
    l_3 = ratio * l_last
    r_3 = l_3 * np.tan(np.abs(last_half - coord_angle))
    if normalize:
        r_3 = r_3 / (ratio * _size(l_last, np.tan(inner_rest), inner_spline, roundness,
                                   inner_start))
    r_3 = _signed(r_3, below_last)
    irregular_unit = np.tan(inner_rest) + ratio * (
        inner_spline * ((0.5 / ratio) + 0.5) + roundness * inner_start)
    irregular_straight = ((x_A_coord >= TWO_PI - last + inner_start) &
                          (x_A_coord < TWO_PI - inner_start))

    # Irregular rounded parts. The values are mirrored around the last angle bisector to avoid a
    # case distinction.
    mirrored = np.arctan2(y, x)
    flip = (x_A_coord >= TWO_PI - last - outer_start) & (x_A_coord < TWO_PI - last_half)
    mirrored = np.where(flip, -(mirrored + last), mirrored)
    c = np.sin(mirrored) * center_y + np.cos(mirrored) * center_x
    l_last = l_coord / (c + np.sqrt(c * c + l_radius * l_radius - center_x * center_x -
                                    center_y * center_y))
    l_4 = ratio * l_last
    inner = mirrored < 0.0

    to_start = inner_start - np.abs(mirrored)
    r_4 = ratio * _rounded_parameter(l_coord, inner_rest, to_start, inner_spline)
    if normalize:
        r_4 = r_4 / (ratio * mix(
            _size(l_last, np.tan(inner_rest), inner_spline, roundness, inner_start),
            l_coord * np.sin(inner_rest) +
            inner_spline * (0.5 * l_coord * np.cos(inner_rest) + 0.5) + roundness * inner_start,
            to_start / inner_start))
    r_4 = _signed(r_4, below_last)

    to_start = outer_start - np.abs(mirrored)
    r_5 = _rounded_parameter(l_coord, outer_rest, to_start, outer_spline)
    if normalize:
        r_5 = r_5 / mix(
            _size(l_4, np.tan(outer_rest), outer_spline, effective, outer_start),
            l_coord * np.sin(outer_rest) +
            outer_spline * (0.5 * l_coord * np.cos(outer_rest) + 0.5) + effective * outer_start,
            to_start / outer_start)
    r_5 = _signed(r_5, below)

    def choose(a, b, c, d, e):
        return np.where(regular, np.where(straight, a, b),
                        np.where(irregular_straight, c, np.where(inner, d, e)))

    return (choose(l_1, l_2, l_3, l_4, l_4), choose(r_1, r_2, r_3, r_4, r_5),
            choose(regular_unit, regular_unit, irregular_unit, irregular_unit, regular_unit),
            choose(regular_angle, regular_angle, last_angle, last_angle, regular_angle))


def radial_tiling(x, y, sides, roundness, normalize):
    """Segment coordinates, segment ID, width and rotation."""
    sides = np.maximum(sides, 2.0)
    roundness = clamp(roundness, 0.0, 1.0)
    l_coord = np.sqrt(x * x + y * y)
    x_A_coord, half, segment_id, coord_angle = _segments(sides, x, y)
    below = coord_angle < half
    angle = segment_id * (2.0 * half) + half
    is_integer = sides == np.floor(sides)

    # Straight, of a regular polygon or the regular part of an irregular one.
    l = l_coord * np.cos(half - coord_angle)
    r = l * np.tan(np.abs(half - coord_angle))
    if normalize:
        r = np.where(sides != 2.0, r / (l * np.tan(half)), r)
    r = _signed(r, below)
    unit = np.where(sides != 2.0, np.tan(half), _F0)

    if not is_integer.all():
        # The last segment of an irregular polygon without roundness.
        last_half = PI - np.floor(sides) * half
        ratio = np.cos(half) / np.cos(last_half)
        l_2 = ratio * (l_coord * np.cos(last_half - coord_angle))
        r_2 = l_2 * np.tan(np.abs(last_half - coord_angle))
        if normalize:
            r_2 = r_2 / (l_2 * np.tan(last_half))
        r_2 = _signed(r_2, coord_angle < last_half)
        last = ~is_integer & (x_A_coord >= TWO_PI - 2.0 * last_half)
        l = np.where(last, l_2, l)
        r = np.where(last, r_2, r)
        unit = np.where(last, np.tan(last_half), unit)
        angle = np.where(last, segment_id * (2.0 * half) + last_half, angle)

    round_regular = is_integer & (roundness != 0.0)
    if round_regular.any():
        l_3, r_3, unit_3 = _regular_rounded(normalize, roundness, l_coord, half, coord_angle)
        full = roundness == 1.0
        r_4 = np.abs(half - coord_angle)
        if normalize:
            r_4 = r_4 / half
        r_4 = _signed(r_4, below)
        l = np.where(round_regular, np.where(full, l_coord, l_3), l)
        r = np.where(round_regular, np.where(full, r_4, r_3), r)
        unit = np.where(round_regular, np.where(full, half, unit_3), unit)

    round_irregular = ~is_integer & (roundness != 0.0)
    if round_irregular.any():
        l_5, r_5, unit_5, angle_5 = _irregular(normalize, sides, roundness, l_coord, x, y)
        l = np.where(round_irregular, l_5, l)
        r = np.where(round_irregular, r_5, r)
        unit = np.where(round_irregular, unit_5, unit)
        angle = np.where(round_irregular, angle_5, angle)

    # The parameter is defined to be 0 when the input coordinate is the zero vector.
    r = np.where((x == 0.0) & (y == 0.0), _F0, r)
    if normalize:
        r = 0.5 * r + 0.5
    else:
        l = l - 1.0
    identifier = np.floor(sides * ((np.arctan2(y, x) / TWO_PI) + np.where(y < 0.0, _F1, _F0)))
    return (r, l, np.zeros(1, np.float32)), identifier, unit, angle
