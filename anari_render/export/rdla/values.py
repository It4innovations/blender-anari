# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Values, scene objects, operations and lookup tables."""

from __future__ import annotations

import bisect
import os
from typing import NamedTuple

import numpy as np

from .float3 import (
    F, FLT_MAX, ONE3, ZERO3, clamp3, cross3, dot3, equal3, facos, fclamp, fcos,
    ffloor, ffmod, float3, fmax, fmin, fpow, fsin, is_uniform, is_zero, len3, luminance, mix3,
    mul3, number, reduce_max, reduce_min, rgb, safe_normalize, saturate3, vec3)


class Value(NamedTuple):
    """A bindable attribute has a value and optionally a map, the two are multiplied. Values of
    the Cycles graph are therefore kept as a constant factor times a map.
    """
    scale: tuple = ONE3
    # Object expression of the map, empty for a constant.
    map: str = ""
    # All channels are equal: the value of a float socket.
    scalar: bool = False
    # A direction in the render space of MoonRay, which is the world space rotated: normals and
    # the viewing direction are kept there as long as they only meet each other, which saves the
    # maps which transform them.
    render_space: bool = False
    # The third component is zero.
    planar: bool = False

    @property
    def is_constant(self):
        return not self.map

    @property
    def x(self):
        return self.scale[0]


# Operations of the OpMap class.
OP_ADD = 0
OP_SUBTRACT = 1
OP_MULTIPLY = 2
OP_DIVIDE = 3
OP_MAXIMUM = 4
OP_MINIMUM = 5
OP_POWER = 6
OP_CROSS = 7
OP_DOT = 8
OP_INVERT = 9
OP_NORMALIZE = 10
OP_OP1 = 11
OP_OVERLAY = 13
OP_SCREEN = 14
OP_ABS = 15
OP_CEIL = 16
OP_FLOOR = 17
OP_MODULO = 18
OP_FRACTION = 19
OP_LENGTH = 20
OP_SINE = 21
OP_COSINE = 22
OP_ROUND = 23
OP_ACOS = 24
OP_LESS_THAN = 25
OP_LESS_EQUAL = 26
OP_GREATER_THAN = 27
OP_GREATER_EQUAL = 28
OP_EQUAL = 29

# Modes of the RgbToFloatMap class.
CHANNEL_R = 0
CHANNEL_G = 1
CHANNEL_B = 2
CHANNEL_MIN = 3
CHANNEL_MAX = 4
CHANNEL_AVERAGE = 5
CHANNEL_SUM = 6
CHANNEL_LUMINANCE = 7

# Spaces of the TransformSpaceMap class.
SPACE_RENDER = 0
SPACE_CAMERA = 1
SPACE_WORLD = 2
SPACE_SCREEN = 3
SPACE_OBJECT = 4
SPACE_INSTANCE = 7
TRANSFORM_POINT = 0
TRANSFORM_VECTOR = 1
TRANSFORM_NORMAL = 2

# The kinds of ray MoonRay can have another material for (RaySwitchMaterial), and shadow rays,
# which only see the presence of a material.
RAY_CAMERA = 0
RAY_DIFFUSE = 1
RAY_GLOSSY = 2
RAY_SINGULAR = 3
RAY_SHADOW = 4
RAY_NUM = 5

# A RampMap takes this many control points.
RAMP_MAX_POINTS = 10

LUMINANCE_WEIGHTS = float3(0.2126, 0.7152, 0.0722)


def quoted(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


# Constants.

def constant3(value, scalar=False):
    return Value(scale=value, scalar=scalar)


def constant(value):
    return Value(scale=float3(value), scalar=True)


def is_constant(value, f):
    return value.is_constant and equal3(value.scale, float3(f))


def same_value(a, b):
    return a.map == b.map and equal3(a.scale, b.scale)


def scaled3(value, factor):
    return value._replace(scale=mul3(value.scale, factor),
                          scalar=value.scalar and is_uniform(factor))


def scaled(value, factor):
    return scaled3(value, float3(factor))


def as_scalar(value):
    return value._replace(scalar=True, render_space=False)


def not_scalar(value):
    return value._replace(scalar=False)


def _round(a):
    # A whole number from a conversion to int: there is no negative zero.
    value = F(np.trunc(a - F(0.5) if a < 0.0 else a + F(0.5)))
    return F(0.0) if value == 0.0 else value


def _truth(condition):
    return F(1.0) if condition else F(0.0)


_FOLD = {
    OP_ADD: lambda a, b: a + b,
    OP_SUBTRACT: lambda a, b: a - b,
    OP_MULTIPLY: lambda a, b: a * b,
    OP_DIVIDE: lambda a, b: a / fmax(b, F(0.00001)),
    OP_MAXIMUM: fmax,
    OP_MINIMUM: fmin,
    OP_POWER: lambda a, b: fpow(fmax(a, F(1e-6)), b),
    OP_INVERT: lambda a, b: F(1.0) - a,
    OP_ABS: lambda a, b: abs(a),
    OP_CEIL: lambda a, b: F(np.ceil(a)),
    OP_FLOOR: lambda a, b: ffloor(a),
    OP_MODULO: lambda a, b: ffmod(a, fmax(b, F(0.00001))),
    OP_FRACTION: lambda a, b: a - ffloor(a),
    OP_SINE: lambda a, b: fsin(a),
    OP_COSINE: lambda a, b: fcos(a),
    OP_ROUND: lambda a, b: _round(a),
    OP_ACOS: lambda a, b: facos(fclamp(a, F(-1.0), F(1.0))),
    OP_LESS_THAN: lambda a, b: _truth(a < b),
    OP_LESS_EQUAL: lambda a, b: _truth(a <= b),
    OP_GREATER_THAN: lambda a, b: _truth(a > b),
    OP_GREATER_EQUAL: lambda a, b: _truth(a >= b),
    OP_OP1: lambda a, b: a,
}


def _screen(a, b):
    return F(1.0) - (F(1.0) - a) * (F(1.0) - b)


def _overlay(a, b):
    if b < 0.5:
        return a * b * F(2.0)
    return F(1.0) - (F(1.0) - a) * (F(1.0) - b) * F(2.0)


def fold(operation, a, b):
    """The result of an OpMap with constant operands."""
    if operation == OP_CROSS:
        return cross3(a, b)
    if operation == OP_DOT:
        return float3(dot3(a, b))
    if operation == OP_LENGTH:
        return float3(len3(a))
    if operation == OP_NORMALIZE:
        return safe_normalize(a)
    if operation == OP_SCREEN:
        return saturate3(tuple(map(_screen, a, b)))
    if operation == OP_OVERLAY:
        return saturate3(tuple(map(_overlay, a, b)))
    function = _FOLD.get(operation, _FOLD[OP_OP1])
    return tuple(map(function, a, b))


def ramp_points(table, interpolate):
    """A lookup table as a RampMap: the control points which reproduce it best with linear
    interpolation, as many as the map takes. Returns them and the largest error.
    """
    size = len(table)
    error = F(0.0)
    if not interpolate:
        # Steps: a point where the value changes.
        points = [0]
        rows = [tuple(row) for row in table]
        last = rows[0]
        for i in range(1, size):
            row = rows[i]
            if row != last and len3((row[0] - last[0], row[1] - last[1],
                                     row[2] - last[2])) > F(1e-5):
                points.append(i)
                last = row
        while len(points) > RAMP_MAX_POINTS:
            # Drop the smallest step.
            smallest = 1
            smallest_step = FLT_MAX
            for i in range(1, len(points)):
                a, b = rows[points[i]], rows[points[i - 1]]
                step = len3((a[0] - b[0], a[1] - b[1], a[2] - b[2]))
                if step < smallest_step:
                    smallest_step = step
                    smallest = i
            error = fmax(error, smallest_step)
            del points[smallest]
        return points, error

    # Add the entry with the largest distance to the polyline until it is close enough.
    points = [0, size - 1]
    indices = np.arange(size)
    while True:
        error = F(0.0)
        worst = -1
        if size > 2:
            segment = np.clip(np.searchsorted(points, indices, side="right") - 1,
                              0, len(points) - 2)
            start = np.asarray(points)[segment]
            end = np.asarray(points)[segment + 1]
            t = ((indices - start).astype(np.float32) *
                 (F(1.0) / (end - start).astype(np.float32)))
            low = table[start]
            difference = low + t[:, None] * (table[end] - low) - table
            squared = difference * difference
            distance = np.sqrt(squared[:, 0] + squared[:, 1] + squared[:, 2])
            distance[points] = 0.0
            index = int(np.argmax(distance))
            if distance[index] > 0.0:
                error = distance[index]
                worst = index
        if worst < 0 or error < F(2e-4) or len(points) >= RAMP_MAX_POINTS:
            break
        points.insert(bisect.bisect_right(points, worst), worst)
    return points, error


class Object:
    __slots__ = ("name", "expr", "body")

    def __init__(self, name, expr):
        self.name = name
        self.expr = expr
        self.body = ""


class ValueWriter:
    """The objects of the text and the operations with values."""

    def __init__(self, shader, slots, source):
        self.shader = shader
        self.slots = slots
        self.source = source
        # Object names are unique per material and never in the name space of the device.
        name = "".join(
            chr(c) if c < 128 and (chr(c).isalnum() or chr(c) in "_-.") else "_"
            for c in shader.name.encode("utf-8", "surrogateescape"))
        self.prefix = "/blender/" + name + "/"
        self.use_bump = "CYCLES_ANARI_RDLA_NO_BUMP" not in os.environ

        self.objects = []
        # The kind of ray the graph is evaluated for, see root_material().
        self.ray_type = RAY_CAMERA
        self.ray_dependent = {}
        self.values = {}
        self.visiting = set()
        self.closures = {}
        # Values many nodes share, such as the position.
        self.shared = {}
        # Normal maps by the output they come from.
        self.normals = {}
        self.base_normal_expr = ""
        self.base_normal_done = False

    # Objects.

    def new_object(self, class_name):
        # The class is part of the name: a MoonRay object can't change its class, and the same
        # names are used again when the material is edited.
        name = "{:s}{:s}{:d}".format(self.prefix, class_name, len(self.objects))
        obj = Object(name, '{:s}("{:s}")'.format(class_name, name))
        self.objects.append(obj)
        return obj

    @staticmethod
    def set(obj, attribute, value):
        if isinstance(value, bool):
            value = "true" if value else "false"
        obj.body += '    ["{:s}"] = {!s:s},\n'.format(attribute, value)

    @staticmethod
    def map_value(obj, scalar=False):
        return Value(map=obj.expr, scalar=scalar)

    def expr_of(self, name):
        """The expression of the object of this name."""
        for obj in self.objects:
            if obj.name == name:
                return obj.expr
        return ""

    def note(self, text):
        """What the export had to approximate, once each."""
        if text not in self.source.notes:
            self.source.notes.append(text)

    def note_node(self, node, text):
        self.note(node.type.name + ": " + text)

    # Bindings.

    def bind_rgb(self, value):
        """Value of a bindable Rgb attribute. A map is not evaluated when its factor is black."""
        if value.is_constant or is_zero(value.scale):
            return rgb(value.scale)
        return "bind(" + value.map + ", " + rgb(value.scale) + ")"

    def bind_float(self, value):
        """Value of a bindable Float attribute: the average of the channels of a bound map, times
        the value. Colors are converted with their luminance, like in Cycles.
        """
        if value.is_constant:
            return number(value.x if value.scalar else luminance(value.scale))
        if value.scalar and is_uniform(value.scale):
            if value.x == 0.0:
                return "0"
            return "bind(" + value.map + ", " + number(value.x) + ")"
        channel = self.to_float(value, CHANNEL_AVERAGE if value.scalar else CHANNEL_LUMINANCE)
        return "bind(" + channel.map + ", 1)"

    def bind_vec3(self, value):
        """Value of a bindable Vec3f attribute. The value of the attribute is not multiplied with
        a bound map there, so the factor has to be in the map.
        """
        if value.is_constant:
            return vec3(value.scale)
        if equal3(value.scale, ONE3):
            return "bind(" + value.map + ", Vec3(1, 1, 1))"
        obj = self.new_object("OpMap")
        self.set(obj, "operation", OP_OP1)
        self.set(obj, "op1", self.bind_rgb(value))
        return "bind(" + obj.expr + ", Vec3(1, 1, 1))"

    # Operations.

    def op(self, operation, a, b=None):
        """An OpMap, or the result itself when the operands are constant."""
        to_scalar = operation in {OP_DOT, OP_LENGTH}
        vector_op = to_scalar or operation in {OP_CROSS, OP_NORMALIZE}
        scalar = to_scalar or (not vector_op and a.scalar and (b is None or b.scalar))
        if a.is_constant and (b is None or b.is_constant):
            return Value(scale=fold(operation, a.scale, b.scale if b else ONE3), scalar=scalar)
        obj = self.new_object("OpMap")
        self.set(obj, "operation", operation)
        self.set(obj, "op1", self.bind_rgb(a))
        if b is not None:
            self.set(obj, "op2", self.bind_rgb(b))
        return Value(map=obj.expr, scalar=scalar)

    def multiply(self, a, b):
        if a.is_constant:
            return scaled3(b, a.scale)._replace(scalar=a.scalar and b.scalar,
                                                render_space=b.render_space and a.scalar)
        if b.is_constant:
            return scaled3(a, b.scale)._replace(scalar=a.scalar and b.scalar,
                                                render_space=a.render_space and b.scalar)
        return self.op(OP_MULTIPLY, a, b)

    def add(self, a, b):
        if is_constant(a, 0.0):
            return b
        if is_constant(b, 0.0):
            return a
        return self.op(OP_ADD, a, b)

    def subtract(self, a, b):
        if is_constant(b, 0.0):
            return a
        return self.op(OP_SUBTRACT, a, b)

    def divide(self, a, b):
        """a / b where b is not negative: the OpMap divides by at least a small positive
        number."""
        if b.is_constant and b.scale[0] > 0.0 and b.scale[1] > 0.0 and b.scale[2] > 0.0:
            inverse = tuple(F(1.0) / channel for channel in b.scale)
            return self.multiply(a, constant3(inverse, b.scalar))
        return self.op(OP_DIVIDE, a, b)

    def invert(self, a):
        """1 - a"""
        return self.op(OP_INVERT, a)

    def affine3(self, a, factor, offset):
        """a * factor + offset"""
        uniform = is_uniform(offset)
        result = self.add(scaled3(a, factor), constant3(offset, uniform))
        return result._replace(scalar=a.scalar and is_uniform(factor) and uniform)

    def affine(self, a, factor, offset):
        return self.affine3(a, float3(factor), float3(offset))

    def clamp_value(self, a, low, high):
        if a.is_constant:
            return constant3(clamp3(a.scale, float3(low), float3(high)), a.scalar)
        obj = self.new_object("ClampMap")
        self.set(obj, "input", self.bind_rgb(a))
        self.set(obj, "clamp_min", number(F(low)))
        self.set(obj, "clamp_max", number(F(high)))
        return self.map_value(obj, a.scalar)

    def to_float(self, value, mode):
        """One channel, or a weighted sum of the channels, as a float value."""
        c = value.scale
        if value.is_constant:
            if mode in {CHANNEL_R, CHANNEL_G, CHANNEL_B}:
                f = c[mode]
            elif mode == CHANNEL_MIN:
                f = reduce_min(c)
            elif mode == CHANNEL_MAX:
                f = reduce_max(c)
            elif mode == CHANNEL_SUM:
                f = c[0] + c[1] + c[2]
            elif mode == CHANNEL_LUMINANCE:
                f = luminance(c)
            else:
                f = (c[0] + c[1] + c[2]) * (F(1.0) / F(3.0))
            return constant(f)
        if value.scalar and is_uniform(c) and mode != CHANNEL_SUM:
            # A grey value already.
            return as_scalar(value)
        if mode == CHANNEL_LUMINANCE:
            # The luminance of MoonRay has other weights than the one of Cycles.
            return self.op(OP_DOT, value, constant3(LUMINANCE_WEIGHTS))
        obj = self.new_object("RgbToFloatMap")
        self.set(obj, "input", self.bind_rgb(value))
        self.set(obj, "mode", mode)
        return self.map_value(obj, True)

    def combine(self, x, y, z):
        if x.is_constant and y.is_constant and z.is_constant:
            return constant3((x.x, y.x, z.x))
        obj = self.new_object("FloatToRgbMap")
        self.set(obj, "R", self.bind_float(x))
        self.set(obj, "G", self.bind_float(y))
        self.set(obj, "B", self.bind_float(z))
        return self.map_value(obj)._replace(planar=is_constant(z, 0.0))

    def blend(self, a, b, factor):
        """lerp(a, b, factor), the factor is clamped to 0..1."""
        if factor.is_constant:
            f = factor.x if factor.scalar else luminance(factor.scale)
            if f <= 0.0:
                return a
            if f >= 1.0:
                return b
            if a.is_constant and b.is_constant:
                return constant3(mix3(a.scale, b.scale, f), a.scalar and b.scalar)
            if is_constant(a, 0.0):
                return scaled(b, f)
            if is_constant(b, 0.0):
                return scaled(a, F(1.0) - f)
        elif same_value(a, b):
            return a
        obj = self.new_object("BlendMap")
        self.set(obj, "color_A", self.bind_rgb(a))
        self.set(obj, "color_B", self.bind_rgb(b))
        self.set(obj, "blend_amount", self.bind_float(factor))
        return self.map_value(obj, a.scalar and b.scalar)._replace(
            render_space=a.render_space and b.render_space, planar=a.planar and b.planar)

    def to_world(self, value):
        """Directions in render space become directions in world space."""
        if not value.render_space:
            return value
        if value.is_constant:
            return value._replace(render_space=False)
        obj = self.new_object("TransformSpaceMap")
        self.set(obj, "input", self.bind_vec3(value))
        self.set(obj, "input_type", TRANSFORM_VECTOR)
        self.set(obj, "from_space", SPACE_RENDER)
        self.set(obj, "to_space", SPACE_WORLD)
        return self.map_value(obj)

    def same_space(self, a, b):
        """Two vectors which are both in render space can stay there for what does not depend on
        the space, all others are taken to world space. Returns the two and whether they are in
        render space.
        """
        if a.render_space and b.render_space:
            return a, b, True
        a = self.to_world(a)
        b = self.to_world(b)
        return a, b, False

    # Lookup tables.

    def ramp_map(self, input, table, interpolate, low, high, scalar):
        """The table over the input range low..high, looked up with the float value `input`.
        Returns the value and the largest error.
        """
        size = len(table)
        if size == 0:
            return constant(0.0), F(0.0)
        if size == 1:
            return constant3(tuple(table[0]), scalar), F(0.0)
        low = F(low)
        high = F(high)
        size_range = high - low if high - low != 0.0 else F(1.0)
        if input.is_constant:
            # Look it up here.
            value = input.x if input.scalar else luminance(input.scale)
            t = fclamp((value - low) / size_range, F(0.0), F(1.0)) * F(size - 1)
            i = min(max(int(t), 0), size - 2)
            if interpolate and t > F(i):
                result = mix3(tuple(table[i]), tuple(table[i + 1]), t - F(i))
            else:
                result = tuple(table[min(max(int(t), 0), size - 1)])
            return constant3(result, scalar), F(0.0)
        # The positions are in 0..1.
        normalized = self.to_float(input, CHANNEL_LUMINANCE)
        if low != 0.0 or size_range != 1.0:
            normalized = self.affine(normalized, F(1.0) / size_range, -low / size_range)
        return self._ramp_segment(normalized, table, interpolate, 0, size - 1, scalar, 2, F(0.0))

    def _ramp_segment(self, normalized, whole, interpolate, first, last, scalar, depth,
                      max_error):
        """The entries first..last of a table as a RampMap of the normalized input. A table which
        ten control points do not reproduce is cut in two halves with a map each, and a BlendMap
        which switches between them.
        """
        size = len(whole)
        table = whole[first:last + 1]
        points, error = [], F(0.0)
        if len(table) > 1:
            points, error = ramp_points(table, interpolate)
        if len(points) < 2:
            return constant3(tuple(table[0]), scalar), max_error
        if error > F(0.004) and depth > 0 and last - first >= 8:
            middle = (first + last) // 2
            low, max_error = self._ramp_segment(
                normalized, whole, interpolate, first, middle, scalar, depth - 1, max_error)
            high, max_error = self._ramp_segment(
                normalized, whole, interpolate, middle, last, scalar, depth - 1, max_error)
            position = F(middle) / F(size - 1)
            obj = self.new_object("BlendMap")
            self.set(obj, "color_A", self.bind_rgb(low))
            self.set(obj, "color_B", self.bind_rgb(high))
            self.set(obj, "blend_amount", self.bind_float(normalized))
            self.set(obj, "threshold_min", number(position))
            self.set(obj, "threshold_max", number(position))
            return self.map_value(obj, scalar), max_error
        max_error = fmax(max_error, error)

        # A step is at the entry where the value changes.
        step = F(1.0) / F(size - 1)
        positions = ", ".join(number(F(first + i) * step) for i in points)
        colors = ", ".join(rgb(table[i]) for i in points)
        # Linear or none, see RampInterpolatorMode.
        interpolations = ", ".join(("1" if interpolate else "0",) * len(points))

        obj = self.new_object("RampMap")
        self.set(obj, "ramp_type", 8)
        self.set(obj, "input", self.bind_float(normalized))
        self.set(obj, "positions", "{" + positions + "}")
        self.set(obj, "colors", "{" + colors + "}")
        self.set(obj, "interpolations", "{" + interpolations + "}")
        self.set(obj, "wrap_type", 1)
        return self.map_value(obj, scalar), max_error

    def function_ramp(self, input, function, size=256):
        """A function of a float value in 0..1, as a RampMap. It is called with an array."""
        x = np.arange(size).astype(np.float32) * (F(1.0) / F(size - 1))
        return self.ramp_map(input, grey_table(function(x)), True, 0.0, 1.0, True)[0]

    # What the shading point has.

    def cached(self, key, function):
        value = self.shared.get(key)
        if value is None:
            value = self.shared[key] = function()
        return value

    def state_value(self, map_type):
        """One of the values of the AttributeMap class, see AttributeMapType."""
        obj = self.new_object("AttributeMap")
        self.set(obj, "map_type", map_type)
        return self.map_value(obj)

    def primitive_attribute(self, name, type, missing):
        obj = self.new_object("AttributeMap")
        self.set(obj, "map_type", 0)
        self.set(obj, "primitive_attribute_name", quoted(name))
        self.set(obj, "primitive_attribute_type", type)
        self.set(obj, "default_value", rgb(missing))
        return self.map_value(obj, type == 0)

    def transform_space(self, value, type, from_space, to_space):
        obj = self.new_object("TransformSpaceMap")
        self.set(obj, "input", self.bind_vec3(value))
        self.set(obj, "input_type", type)
        self.set(obj, "from_space", from_space)
        self.set(obj, "to_space", to_space)
        return self.map_value(obj)

    def to_object_space(self, value, type):
        """From the render space to the space of the object. The object space of MoonRay is the
        one of the geometry, which for an instanced geometry is not that of the instance.
        """
        result = self.transform_space(
            self.transform_space(value, type, SPACE_RENDER, SPACE_OBJECT),
            type, SPACE_WORLD, SPACE_INSTANCE)
        # A scaled object changes the length of a normal.
        return self.op(OP_NORMALIZE, result) if type == TRANSFORM_NORMAL else result

    def render_position(self):
        return self.cached("P", lambda: self.state_value(1))

    # Directions in render space.

    def render_normal(self):
        return self.cached("N", lambda: self.state_value(3)._replace(render_space=True))

    def render_incoming(self):
        return self.cached("wo", lambda: self.state_value(20)._replace(render_space=True))

    def world_position(self):
        return self.cached("P world", lambda: self.transform_space(
            self.render_position(), TRANSFORM_POINT, SPACE_RENDER, SPACE_WORLD))

    def object_position(self):
        return self.cached("P object", lambda: self.to_object_space(
            self.render_position(), TRANSFORM_POINT))

    def object_normal(self):
        return self.cached("N object", lambda: self.to_object_space(
            self.render_normal()._replace(render_space=False), TRANSFORM_NORMAL))

    def camera_position(self):
        # The camera of MoonRay looks along -z, the one of Cycles along z.
        return self.cached("P camera", lambda: scaled3(
            self.transform_space(self.render_position(), TRANSFORM_POINT, SPACE_RENDER,
                                 SPACE_CAMERA),
            float3(1.0, 1.0, -1.0)))

    def uv_value(self):
        """The default UV map: the texture coordinates of the MoonRay mesh."""
        return self.cached("st", lambda: self.state_value(2)._replace(planar=True))

    def slot_value(self, name):
        """An attribute of the mesh, which the scene export puts into one of the generic
        attributes of the ANARI geometry. The device has them as primitive attributes of these
        names. None when no slot is left.
        """
        slot = self.slots.slot_for(name)
        if slot < 0:
            return None
        if slot == 0:
            return self.uv_value()
        key = "anari_attribute{:d}".format(slot)
        return self.cached(key, lambda: self.primitive_attribute(key, 2, ZERO3))

    def generated_value(self):
        value = self.slot_value("generated")
        if value is not None:
            return value
        self.note("generated coordinates: no attribute slot is left, object coordinates are used")
        return self.object_position()


def grey_table(values):
    """Table of a RampMap from an array of floats."""
    values = np.asarray(values, np.float32).reshape(-1, 1)
    return np.broadcast_to(values, (len(values), 3))


def color_table(values):
    return np.asarray(values, np.float32).reshape(-1, 3)
