# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Tables of ramps and curves as piecewise linear or piecewise constant functions.

Cycles keeps a color ramp or a curve as a table of evenly spaced samples, which it interpolates
linearly (or not at all, for a ramp with constant interpolation). The same function in MaterialX
is a sum of clamped linear pieces between the samples where the slope changes; samples on a line
through their neighbors are left out. A curved function needs many pieces: the samples which
deviate most are kept, up to a limit, and the error which remains is reported.
"""

from __future__ import annotations

import numpy as np

# Most pieces of one function.
MAX_PIECES = 32
# Deviation of a sample which is accepted, relative to the range of the values (at least one).
TOLERANCE = 1e-4


def _scale(table):
    return max(float(np.max(table) - np.min(table)), 1.0) if table.size else 1.0


def linear_knots(table, keep=()):
    """Indices of the samples which the linear pieces join, and the largest deviation.

    `table` has a row for each sample and a column for each channel. The first and the last
    sample are always knots, and the ones in `keep`.
    """
    table = np.asarray(table, np.float64).reshape(table.shape[0], -1)
    count = table.shape[0]
    if count <= 2:
        return list(range(count)), 0.0
    tolerance = TOLERANCE * _scale(table)
    knots = sorted({0, count - 1, *(i for i in keep if 0 <= i < count)})
    positions = np.arange(count, dtype=np.float64)
    while True:
        # The interpolation between the knots, and where it deviates most.
        fitted = np.empty_like(table)
        for channel in range(table.shape[1]):
            fitted[:, channel] = np.interp(positions, knots, table[knots, channel])
        errors = np.max(np.abs(fitted - table), axis=1)
        worst = int(np.argmax(errors))
        error = float(errors[worst])
        if error <= tolerance or len(knots) > MAX_PIECES:
            return knots, error
        knots = sorted(knots + [worst])


def constant_steps(table):
    """Indices of the samples where a piecewise constant table changes, the first sample
    included, at most MAX_PIECES of them (the largest changes), and the largest deviation."""
    table = np.asarray(table, np.float64).reshape(table.shape[0], -1)
    if table.shape[0] == 0:
        return [], 0.0
    changes = np.max(np.abs(np.diff(table, axis=0)), axis=1)
    steps = [int(i) + 1 for i in np.nonzero(changes > TOLERANCE * _scale(table))[0]]
    error = 0.0
    if len(steps) > MAX_PIECES:
        order = sorted(steps, key=lambda i: -changes[i - 1])
        steps = sorted(order[:MAX_PIECES])
        kept = [0] + steps
        # The value of each sample is the one of the step before it.
        index = np.searchsorted(kept, np.arange(table.shape[0]), side="right") - 1
        error = float(np.max(np.abs(table[np.asarray(kept)[index]] - table)))
    return [0] + steps, error
