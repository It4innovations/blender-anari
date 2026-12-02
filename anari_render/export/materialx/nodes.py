# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The value nodes of Cycles as nodes of the MaterialX standard library.

Each output of a node of the graph becomes a ``Value``. What a node of Cycles computes is
written with the nodes of MaterialX which compute the same: the safe operations of Cycles (a
division by zero gives zero) get the conditions they need, the blend types of the mix nodes and
the math operations which MaterialX has no node for are composed of simpler nodes. Nodes which
need what MaterialX does not have (procedural textures of Blender, the view direction, ray types,
object data) raise an ``ExportError``.
"""

from __future__ import annotations

import math

import numpy as np

from ...graph.simplify import equals_value
from ..graph_source import GraphImage
from . import cycles_textures, tables
from .values import (
    COLOR3, COLOR4, EPSILON, FLOAT, VECTOR2, VECTOR3, ExportError, Filename, constant, same)

# Types of sockets of Cycles as types of MaterialX; integers and booleans are floats here.
MX_TYPES = {"float": FLOAT, "int": FLOAT, "uint": FLOAT, "boolean": FLOAT, "color": COLOR3,
            "vector": VECTOR3, "point": VECTOR3, "normal": VECTOR3}

# ANARI devices read the generic attributes 0 to 3 as texture coordinates of MDL.
MAX_TEXCOORDS = 4

# Names of color spaces for data in common configurations, for images which do not say it.
_DATA_COLORSPACES = frozenset(("data", "Non-Color", "Raw", "Utility - Raw"))

_ADDRESS_MODES = {"periodic": None, "clamp": "clamp", "black": "constant", "mirror": "mirror"}
_FILTER_TYPES = {"closest": "closest", "linear": None, "cubic": "cubic", "smart": "cubic"}
_SPACES = {"world": "world", "object": "object"}

ZERO = constant(0.0)
ONE = constant(1.0)
HALF = constant(0.5)


def describe(node):
    """The node for messages: its name in Blender and its type in Cycles."""
    name = node.label or node.name
    return "'{:s}' ({:s})".format(name, node.type.name) if name else node.type.name


def _is_data(node):
    is_data = getattr(node.image, "is_data", None)
    if is_data is not None:
        return bool(is_data)
    return node["colorspace"] in _DATA_COLORSPACES


def euler_matrix(rx, ry, rz):
    """Rows of the rotation by Euler angles in the order X, Y, Z: Rz Ry Rx."""
    cx, cy, cz = math.cos(rx), math.cos(ry), math.cos(rz)
    sx, sy, sz = math.sin(rx), math.sin(ry), math.sin(rz)
    return ((cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz),
            (cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz),
            (-sy, cy * sx, cy * cx))


class ValueNodes:
    """Needs ``self.b`` (the Builder), ``self.graph``, ``self.slots``, ``self.source`` (the
    GraphSource, for images) and ``self.note``."""

    def init_values(self):
        self.values = {}
        self.visiting = set()
        self.image_values = {}
        # Keys of the values which are the defaults of the inputs of shading nodes.
        self.default_normal_keys = set()
        self.default_tangent_keys = set()

    # Inputs and outputs.

    @staticmethod
    def unsupported(node, what="is not supported"):
        raise ExportError("the node {:s} {:s}".format(describe(node), what))

    @staticmethod
    def setting(node, name):
        """A setting or unlinked input as a constant."""
        socket = node.type.input_by_name[name]
        value = node.values[name]
        if socket.type in {"boolean", "int", "uint"}:
            value = float(value)
        return constant(value, MX_TYPES.get(socket.type, FLOAT))

    def input(self, node, name):
        sock = node.inputs.get(name)
        if sock is None or sock.link is None:
            return self.setting(node, name)
        return self.b.convert(self.output_value(sock.link), MX_TYPES.get(sock.type, FLOAT))

    @staticmethod
    def is_linked(node, name):
        sock = node.inputs.get(name)
        return sock is not None and sock.link is not None

    def output_value(self, output):
        value = self.values.get(output)
        if value is not None:
            return value
        if output in self.visiting:
            raise ExportError("the graph has a cycle")
        node = output.parent
        if output.type not in MX_TYPES:
            self.unsupported(node, "gives a {:s}, which is not supported as a value".format(
                output.type))
        self.visiting.add(output)
        if node.is_a("autoconvert"):
            value = self.convert_value(node, output)
        else:
            method = _VALUE_NODES.get(node.type.name)
            if method is None:
                self.unsupported(node)
            value = getattr(self, method)(node, output.name)
        value = self.b.convert(value, MX_TYPES[output.type])
        self.visiting.discard(output)
        self.values[output] = value
        return value

    def unsupported_output(self, node, output):
        self.unsupported(node, "has no counterpart for its output '{:s}'".format(
            node.outputs[output].ui_name))

    # Geometry.

    def default_normal(self):
        value = self.b.node("normal", VECTOR3, (("space", "world"),))
        self.default_normal_keys.add(value.key)
        return value

    def default_tangent(self):
        value = self.b.node("tangent", VECTOR3, (("space", "world"),))
        self.default_tangent_keys.add(value.key)
        return value

    def normal_input(self, node, name):
        """A normal for an input of a shading node, None for the normal of the surface."""
        value = self.input(node, name)
        return None if value.key in self.default_normal_keys else value

    def tangent_input(self, node, name):
        value = self.input(node, name)
        return None if value.key in self.default_tangent_keys else value

    def texcoord(self, slot):
        index = int(slot) if slot else None
        return self.b.node("texcoord", VECTOR2, (("index", index),))

    def attribute_slot(self, node, name):
        slot = self.slots.slot_for(name)
        if slot < 0 or slot >= MAX_TEXCOORDS:
            self.unsupported(node, "reads the attribute '{:s}', for which no texture coordinates "
                                   "are left".format(name))
        return slot

    def texture_coordinate_value(self, node, output):
        if node["from_dupli"]:
            self.unsupported(node, "uses the coordinates of the instancer")
        if output == "UV":
            return self.b.convert(self.texcoord(0), VECTOR3)
        if output == "object":
            if node["use_transform"]:
                self.unsupported(node, "uses the coordinates of another object")
            return self.b.node("position", VECTOR3, (("space", "object"),))
        if output == "normal":
            return self.b.node("normal", VECTOR3, (("space", "object"),))
        self.unsupported_output(node, output)

    def geometry_value(self, node, output):
        if output == "position":
            return self.b.node("position", VECTOR3, (("space", "world"),))
        if output == "normal":
            return self.default_normal()
        if output == "true_normal":
            self.note("the true normal is the shading normal")
            return self.default_normal()
        if output == "tangent":
            return self.default_tangent()
        self.unsupported_output(node, output)

    def uv_map_value(self, node, output):
        if node["from_dupli"]:
            self.unsupported(node, "uses the coordinates of the instancer")
        slot = self.attribute_slot(node, node["attribute"])
        return self.b.convert(self.texcoord(slot), VECTOR3)

    def attribute_data(self, node, name, output):
        if not name or ord(name[0]) < 0x20:
            self.unsupported(node, "reads an attribute of the object, which is not supported")
        slot = self.attribute_slot(node, name)
        vector = self.b.node("texcoord", VECTOR3, (("index", int(slot) if slot else None),))
        if output == "alpha":
            self.note("the alpha of the attribute '{:s}' is one".format(name))
            return ONE
        if output == "fac":
            return self.b.dot(vector, constant((1.0 / 3.0,) * 3))
        if output == "color":
            return self.b.convert(vector, COLOR3)
        return vector

    def attribute_value(self, node, output):
        return self.attribute_data(node, node["attribute"], output)

    def vertex_color_value(self, node, output):
        if not node["layer_name"]:
            self.unsupported(node, "reads the default color attribute, which is not supported")
        return self.attribute_data(node, node["layer_name"], output)

    def tangent_value(self, node, output):
        if node["direction_type"] != "uv_map":
            self.unsupported(node, "has radial tangents, which are not supported")
        slot = self.attribute_slot(node, node["attribute"]) if node["attribute"] else 0
        if slot == 0:
            return self.default_tangent()
        return self.b.node("tangent", VECTOR3, (("space", "world"), ("index", int(slot))))

    # Constants and conversions.

    def value_value(self, node, output):
        return constant(node["value"])

    def color_value(self, node, output):
        return constant(node["value"], COLOR3)

    def convert_value(self, node, output):
        source, target = node.type.name[len("convert_"):].split("_to_")
        if source in {"closure", "string"} or target in {"closure", "string"}:
            self.unsupported(node)
        value = self.input(node, next(iter(node.inputs)))
        if target in {"float", "int"}:
            if source == "color":
                return self.b.luminance(value, self.graph.rgb_to_y)
            if source in {"vector", "point", "normal"}:
                return self.b.dot(value, constant((1.0 / 3.0,) * 3))
            return value
        return self.b.convert(value, MX_TYPES[target])

    def rgb_to_bw_value(self, node, output):
        return self.b.luminance(self.input(node, "color"), self.graph.rgb_to_y)

    # Math.

    def math_value(self, node, output):
        b = self.b
        x = self.input(node, "value1")
        y = self.input(node, "value2")
        z = self.input(node, "value3")
        operation = _MATH.get(node["math_type"])
        if operation is None:
            self.unsupported(node, "has the operation '{:s}'".format(node["math_type"]))
        result = operation(self, x, y, z)
        # A simplified graph has a clamp node for it.
        if node["use_clamp"] and not self.graph.simplified:
            result = b.saturate(result)
        return result

    def trunc(self, x):
        b = self.b
        return b.select("ifgreatereq", x, ZERO, b.floor(x), b.unary("ceil", x, math.ceil))

    def safe_power(self, x, y):
        """pow, zero for a negative base with an exponent which is not an integer."""
        b = self.b
        power = b.power(x, y)
        if x.is_const and x.const >= 0.0:
            return power
        if y.is_const and float(y.const).is_integer():
            return power
        return b.select("ifgreatereq", x, ZERO, power,
                        b.select("ifequal", y, b.floor(y), power, ZERO))

    def safe_log(self, x, y):
        b = self.b
        result = b.safe_div(b.ln(b.maximum(x, constant(EPSILON))),
                            b.ln(b.maximum(y, constant(EPSILON))))
        return b.select("ifgreater", x, ZERO, b.select("ifgreater", y, ZERO, result, ZERO), ZERO)

    def safe_modulo(self, x, y):
        """fmod: the remainder of the division truncated to an integer, zero for y = 0."""
        b = self.b
        remainder = b.sub(x, b.mul(y, self.trunc(b.safe_div(x, y))))
        return b.select("ifequal", y, ZERO, ZERO, remainder)

    def floored_modulo(self, x, y):
        b = self.b
        remainder = b.sub(x, b.mul(b.floor(b.safe_div(x, y)), y))
        return b.select("ifequal", y, ZERO, ZERO, remainder)

    def wrap(self, x, high, low):
        b = self.b
        size = b.sub(high, low)
        wrapped = b.sub(x, b.mul(size, b.floor(b.safe_div(b.sub(x, low), size))))
        return b.select("ifequal", size, ZERO, low, wrapped)

    def pingpong(self, x, y):
        b = self.b
        twice = b.mul(y, constant(2.0))
        result = b.abs(b.sub(b.mul(b.fract(b.safe_div(b.sub(x, y), twice)), twice), y))
        return b.select("ifequal", y, ZERO, ZERO, result)

    def smoothmin(self, x, y, k):
        b = self.b
        low = b.minimum(x, y)
        h = b.safe_div(b.maximum(b.sub(k, b.abs(b.sub(x, y))), ZERO), k)
        smooth = b.sub(low, b.mul(b.mul(b.mul(h, h), b.mul(h, k)), constant(1.0 / 6.0)))
        return b.select("ifequal", k, ZERO, low, smooth)

    def atan2(self, y, x):
        """The angle of (x, y), zero for (0, 0)."""
        folded = self.b.fold(lambda p, q: math.atan2(p, q), FLOAT, y, x)
        if folded is not None:
            return folded
        return self.b.node("atan2", FLOAT, (("iny", y), ("inx", x)))

    def tanh(self, x):
        b = self.b
        # 1 - 2 / (e^2x + 1), which stays finite for large x.
        return b.sub(ONE, b.div(constant(2.0), b.add(b.exp(b.mul(x, constant(2.0))), ONE)))

    def vector_math_value(self, node, output):
        b = self.b
        kind = node["math_type"]
        x = self.input(node, "vector1")
        y = self.input(node, "vector2")
        z = self.input(node, "vector3")
        if kind in {"dot_product", "distance", "length"}:
            if output != "value":
                return constant(0.0, VECTOR3)
            if kind == "dot_product":
                return b.dot(x, y)
            return b.length(b.sub(x, y) if kind == "distance" else x)
        if output == "value":
            return ZERO
        operation = _VECTOR_MATH.get(kind)
        if operation is None:
            self.unsupported(node, "has the operation '{:s}'".format(kind))
        return operation(self, x, y, z, self.input(node, "scale"))

    def per_float(self, function, *values):
        return self.b.per_component(VECTOR3, function, *values)

    def project(self, x, y):
        b = self.b
        size = b.dot(y, y)
        projected = b.mul(y, b.safe_div(b.dot(x, y), size))
        return b.select("ifequal", size, ZERO, constant(0.0, VECTOR3), projected)

    def reflect(self, x, y):
        b = self.b
        n = b.normalize(y)
        return b.sub(x, b.mul(n, b.mul(b.dot(x, n), constant(2.0))))

    def refract(self, x, y, eta):
        b = self.b
        n = b.normalize(y)
        d = b.dot(n, x)
        k = b.sub(ONE, b.mul(b.mul(eta, eta), b.sub(ONE, b.mul(d, d))))
        factor = b.add(b.mul(eta, d), b.sqrt(b.maximum(k, ZERO)))
        refracted = b.sub(b.mul(x, eta), b.mul(n, factor))
        return b.select("ifgreater", ZERO, k, constant(0.0, VECTOR3), refracted)

    def boolean_math_value(self, node, output):
        b = self.b
        x = b.select("ifgreater", self.input(node, "boolean1"), ZERO, ONE, ZERO)
        y = b.select("ifgreater", self.input(node, "boolean2"), ZERO, ONE, ZERO)
        both = b.mul(x, y)
        either = b.maximum(x, y)
        equal = b.select("ifequal", x, y, ONE, ZERO)
        return {
            "and": lambda: both, "or": lambda: either, "not": lambda: b.one_minus(x),
            "nand": lambda: b.one_minus(both), "nor": lambda: b.one_minus(either),
            "xnor": lambda: equal, "xor": lambda: b.one_minus(equal),
            "imply": lambda: b.maximum(b.one_minus(x), y),
            "nimply": lambda: b.mul(x, b.one_minus(y)),
        }[node["math_type"]]()

    def integer_math_value(self, node, output):
        b = self.b
        x = self.input(node, "value1")
        y = self.input(node, "value2")
        z = self.input(node, "value3")
        operations = {
            "add": lambda: b.add(x, y), "subtract": lambda: b.sub(x, y),
            "multiply": lambda: b.mul(x, y), "multiply_add": lambda: b.add(b.mul(x, y), z),
            "divide": lambda: self.trunc(b.safe_div(x, y)),
            "divide_floor": lambda: b.floor(b.safe_div(x, y)),
            "divide_ceil": lambda: b.unary("ceil", b.safe_div(x, y), math.ceil),
            "modulo": lambda: self.safe_modulo(x, y),
            "floored_modulo": lambda: self.floored_modulo(x, y),
            "absolute": lambda: b.abs(x), "negate": lambda: b.neg(x),
            "sign": lambda: b.unary("sign", x, lambda v: (v > 0) - (v < 0)),
            "minimum": lambda: b.minimum(x, y), "maximum": lambda: b.maximum(x, y),
        }
        operation = operations.get(node["math_type"])
        if operation is None:
            self.unsupported(node, "has the operation '{:s}'".format(node["math_type"]))
        return operation()

    def clamp_value(self, node, output):
        b = self.b
        x = self.input(node, "value")
        low = self.input(node, "min")
        high = self.input(node, "max")
        result = b.clamp(x, low, high)
        if node["clamp_type"] == "range":
            result = b.select("ifgreater", low, high, b.clamp(x, high, low), result)
        return result

    def smootherstep(self, edge0, edge1, x):
        b = self.b
        t = b.saturate(b.safe_div(b.sub(x, edge0), b.sub(edge1, edge0)))
        inner = b.add(b.mul(t, b.sub(b.mul(t, constant(6.0)), constant(15.0))), constant(10.0))
        return b.mul(b.mul(b.mul(t, t), t), inner)

    def map_range_factor(self, kind, x, from_min, from_max, steps):
        b = self.b
        if kind in {"smoothstep", "smootherstep"}:
            if kind == "smoothstep":
                def step(e0, e1):
                    return b.node("smoothstep", FLOAT, (("in", x), ("low", e0), ("high", e1)))
            else:
                def step(e0, e1):
                    return self.smootherstep(e0, e1, x)
            return b.select("ifgreater", from_min, from_max, b.one_minus(step(from_max, from_min)),
                            step(from_min, from_max))
        factor = b.safe_div(b.sub(x, from_min), b.sub(from_max, from_min))
        if kind == "stepped":
            stepped = b.safe_div(b.floor(b.mul(factor, b.add(steps, ONE))), steps)
            factor = b.select("ifgreater", steps, ZERO, stepped, ZERO)
        return factor

    def map_range_value(self, node, output):
        b = self.b
        kind = node["range_type"]
        to_min = self.input(node, "to_min")
        to_max = self.input(node, "to_max")
        from_min = self.input(node, "from_min")
        from_max = self.input(node, "from_max")
        factor = self.map_range_factor(kind, self.input(node, "value"), from_min, from_max,
                                       self.input(node, "steps"))
        result = b.add(to_min, b.mul(factor, b.sub(to_max, to_min)))
        result = b.select("ifequal", from_max, from_min, ZERO, result)
        if not self.graph.simplified and kind in {"linear", "stepped"}:
            # A simplified graph has a clamp node for it.
            if self.is_linked(node, "clamp"):
                self.unsupported(node, "has a linked Clamp")
            if node["clamp"]:
                result = b.select("ifgreater", to_min, to_max, b.clamp(result, to_max, to_min),
                                  b.clamp(result, to_min, to_max))
        return result

    def vector_map_range_value(self, node, output):
        b = self.b
        kind = node["range_type"]
        use_clamp = node["use_clamp"] and kind in {"linear", "stepped"}

        def channel(x, from_min, from_max, to_min, to_max, steps):
            factor = b.safe_div(b.sub(x, from_min), b.sub(from_max, from_min))
            if kind == "stepped":
                stepped = b.safe_div(b.floor(b.mul(factor, b.add(steps, ONE))), steps)
                factor = b.select("ifgreater", steps, ZERO, stepped, ZERO)
            elif kind == "smoothstep":
                t = b.saturate(factor)
                factor = b.mul(b.sub(constant(3.0), b.mul(t, constant(2.0))), b.mul(t, t))
            elif kind == "smootherstep":
                factor = self.smootherstep(ZERO, ONE, factor)
            result = b.add(to_min, b.mul(factor, b.sub(to_max, to_min)))
            if use_clamp:
                result = b.select("ifgreater", to_min, to_max, b.clamp(result, to_max, to_min),
                                  b.clamp(result, to_min, to_max))
            return result

        return self.per_float(channel, *(self.input(node, name) for name in (
            "vector", "from_min", "from_max", "to_min", "to_max", "steps")))

    # Vectors.

    def rotate_x(self, v, angle, axis):
        """Rotation about one of the axes, by an angle which is a value."""
        b = self.b
        c = b.cos(angle)
        s = b.sin(angle)
        x, y, z = b.components(v)
        if axis == 0:
            return b.combine(VECTOR3, (x, b.sub(b.mul(y, c), b.mul(z, s)),
                                       b.add(b.mul(y, s), b.mul(z, c))))
        if axis == 1:
            return b.combine(VECTOR3, (b.add(b.mul(x, c), b.mul(z, s)), y,
                                       b.sub(b.mul(z, c), b.mul(x, s))))
        return b.combine(VECTOR3, (b.sub(b.mul(x, c), b.mul(y, s)),
                                   b.add(b.mul(x, s), b.mul(y, c)), z))

    def rotate_euler(self, v, rotation, transpose=False):
        """Rotation by Euler angles XYZ (Rz Ry Rx v), or by its inverse."""
        b = self.b
        if rotation.is_const:
            rows = euler_matrix(*rotation.const)
            if transpose:
                rows = tuple(zip(*rows))
            if all(abs(rows[i][j] - (i == j)) < 1e-7 for i in range(3) for j in range(3)):
                return v
            return b.combine(VECTOR3, [b.dot(v, constant(tuple(row))) for row in rows])
        angles = b.components(rotation)
        order = (2, 1, 0) if transpose else (0, 1, 2)
        for axis in order:
            angle = b.neg(angles[axis]) if transpose else angles[axis]
            if not angle.equals(0.0):
                v = self.rotate_x(v, angle, axis)
        return v

    def rotate_axis(self, v, axis, angle):
        """Rotation about a unit axis by the right hand rule (Rodrigues' formula)."""
        b = self.b
        c = b.cos(angle)
        s = b.sin(angle)
        return b.add(b.add(b.mul(v, c), b.mul(b.cross(axis, v), s)),
                     b.mul(axis, b.mul(b.dot(axis, v), b.one_minus(c))))

    def mapping_value(self, node, output):
        b = self.b
        v = self.input(node, "vector")
        location = self.input(node, "location")
        rotation = self.input(node, "rotation")
        scale = self.input(node, "scale")
        kind = node["mapping_type"]
        if kind == "point":
            return b.add(self.rotate_euler(b.mul(v, scale), rotation), location)
        if kind == "texture":
            moved = self.rotate_euler(b.sub(v, location), rotation, transpose=True)
            return b.safe_div(moved, scale)
        if kind == "vector":
            return self.rotate_euler(b.mul(v, scale), rotation)
        return b.normalize(self.rotate_euler(b.safe_div(v, scale), rotation))

    def vector_rotate_value(self, node, output):
        b = self.b
        v = self.input(node, "vector")
        center = self.input(node, "center")
        kind = node["rotate_type"]
        moved = b.sub(v, center)
        if kind == "euler_xyz":
            rotated = self.rotate_euler(moved, self.input(node, "rotation"), node["invert"])
            return b.add(rotated, center)
        axes = {"x_axis": (1.0, 0.0, 0.0), "y_axis": (0.0, 1.0, 0.0), "z_axis": (0.0, 0.0, 1.0)}
        axis = constant(axes[kind]) if kind in axes else self.input(node, "axis")
        angle = self.input(node, "angle")
        if node["invert"]:
            angle = b.neg(angle)
        if angle.equals(0.0):
            return v
        rotated = b.add(self.rotate_axis(moved, b.normalize(axis), angle), center)
        if axis.is_const:
            return v if all(c == 0.0 for c in axis.const) else rotated
        return b.select("ifequal", b.length(axis), ZERO, v, rotated)

    def vector_transform_value(self, node, output):
        source = node["convert_from"]
        target = node["convert_to"]
        v = self.input(node, "vector")
        if source == target:
            return v
        if source not in _SPACES or target not in _SPACES:
            self.unsupported(node, "transforms to or from the camera")
        category = {"vector": "transformvector", "point": "transformpoint",
                    "normal": "transformnormal"}[node["transform_type"]]
        return self.b.node(category, VECTOR3, (("in", v), ("fromspace", _SPACES[source]),
                                               ("tospace", _SPACES[target])))

    def separate_xyz_value(self, node, output):
        return self.b.extract(self.input(node, "vector"), "xyz".index(output))

    def combine_xyz_value(self, node, output):
        return self.b.combine(VECTOR3, [self.input(node, name) for name in "xyz"])

    def get_vector_component_value(self, node, output):
        b = self.b
        parts = b.components(self.input(node, "vector"))
        index = self.input(node, "index")
        if index.is_const:
            return parts[int(index.const)] if index.const in (0.0, 1.0, 2.0) else ZERO
        result = ZERO
        for i in (2, 1, 0):
            result = b.select("ifequal", index, constant(float(i)), parts[i], result)
        return result

    def normal_value(self, node, output):
        direction = self.b.normalize(constant(tuple(node["direction"])))
        if output == "normal":
            return direction
        return self.b.dot(direction, self.b.normalize(self.input(node, "normal")))

    # Colors.

    def blend(self, kind, t, x, y):
        """The blend types of the mix nodes: x blended with y by t."""
        b = self.b
        one = constant(1.0, COLOR3)
        if kind == "mix":
            return b.mix(x, y, t)
        if kind == "add":
            return b.add(x, b.mul(y, t))
        if kind == "multiply":
            return b.mul(x, b.add(b.one_minus(t), b.mul(y, t)))
        if kind == "screen":
            return b.sub(one, b.mul(b.add(b.one_minus(t), b.mul(b.sub(one, y), t)),
                                    b.sub(one, x)))
        if kind == "subtract":
            return b.sub(x, b.mul(y, t))
        if kind == "difference":
            return b.mix(x, b.abs(b.sub(x, y)), t)
        if kind == "exclusion":
            return b.maximum(b.mix(x, b.sub(b.add(x, y), b.mul(b.mul(x, y), constant(2.0))), t),
                             ZERO)
        if kind == "darken":
            return b.mix(x, b.minimum(x, y), t)
        if kind == "lighten":
            return b.mix(x, b.maximum(x, y), t)
        if kind == "linear_light":
            return b.add(x, b.mul(b.sub(b.mul(y, constant(2.0)), one), t))
        if kind == "soft_light":
            screen = b.sub(one, b.mul(b.sub(one, y), b.sub(one, x)))
            soft = b.add(b.mul(b.mul(b.sub(one, x), y), x), b.mul(x, screen))
            return b.add(b.mul(x, b.one_minus(t)), b.mul(soft, t))
        if kind in {"overlay", "divide", "dodge", "burn"}:
            return b.per_component(COLOR3, lambda p, q: self.blend_channel(kind, t, p, q), x, y)
        if kind in {"hue", "saturation", "value", "color"}:
            return self.blend_hsv(kind, t, x, y)
        raise ExportError("the blend type '{:s}' is not supported".format(kind))

    def blend_channel(self, kind, t, x, y):
        b = self.b
        tm = b.one_minus(t)
        if kind == "overlay":
            low = b.mul(x, b.add(tm, b.mul(b.mul(t, constant(2.0)), y)))
            high = b.sub(ONE, b.mul(b.add(tm, b.mul(b.mul(t, constant(2.0)), b.one_minus(y))),
                                    b.one_minus(x)))
            return b.select("ifgreater", HALF, x, low, high)
        if kind == "divide":
            divided = b.add(b.mul(tm, x), b.mul(t, b.safe_div(x, y)))
            return b.select("ifequal", y, ZERO, x, divided)
        if kind == "dodge":
            rest = b.sub(ONE, b.mul(t, y))
            r = b.safe_div(x, rest)
            r = b.select("ifgreater", r, ONE, ONE, r)
            r = b.select("ifgreater", rest, ZERO, r, ONE)
            return b.select("ifequal", x, ZERO, x, r)
        rest = b.add(tm, b.mul(t, y))
        r = b.saturate(b.sub(ONE, b.safe_div(b.one_minus(x), rest)))
        return b.select("ifgreater", rest, ZERO, r, ZERO)

    def blend_hsv(self, kind, t, x, y):
        b = self.b
        hsv_x = b.node("rgbtohsv", COLOR3, (("in", x),))
        hsv_y = b.node("rgbtohsv", COLOR3, (("in", y),))
        hx, sx, vx = b.components(hsv_x)
        hy, sy, vy = b.components(hsv_y)

        def rgb(h, s, v):
            return b.node("hsvtorgb", COLOR3, (("in", b.combine(COLOR3, (h, s, v))),))

        if kind == "hue":
            return b.select("ifequal", sy, ZERO, x, b.mix(x, rgb(hy, sx, vx), t))
        if kind == "color":
            return b.select("ifequal", sy, ZERO, x, b.mix(x, rgb(hy, sy, vx), t))
        if kind == "saturation":
            return b.select("ifequal", sx, ZERO, x, rgb(hx, b.mix(sx, sy, t), vx))
        return rgb(hx, sx, b.mix(vx, vy, t))

    def mix_value(self, node, output):
        b = self.b
        t = b.saturate(self.input(node, "fac"))
        result = self.blend(node["mix_type"], t, self.input(node, "color1"),
                            self.input(node, "color2"))
        return b.saturate(result) if node["use_clamp"] else result

    def mix_color_value(self, node, output):
        b = self.b
        t = self.input(node, "fac")
        if node["use_clamp"]:
            t = b.saturate(t)
        result = self.blend(node["blend_type"], t, self.input(node, "a"), self.input(node, "b"))
        return b.saturate(result) if node["use_clamp_result"] else result

    def mix_float_value(self, node, output):
        t = self.input(node, "fac")
        if node["use_clamp"]:
            t = self.b.saturate(t)
        return self.b.mix(self.input(node, "a"), self.input(node, "b"), t)

    def mix_vector_non_uniform_value(self, node, output):
        b = self.b
        t = self.input(node, "fac")
        if node["use_clamp"]:
            t = b.saturate(t)
        x = self.input(node, "a")
        y = self.input(node, "b")
        return b.add(x, b.mul(b.sub(y, x), t))

    def invert_value(self, node, output):
        color = self.input(node, "color")
        return self.b.mix(color, self.b.one_minus(color), self.input(node, "fac"))

    def gamma_value(self, node, output):
        b = self.b
        g = self.input(node, "gamma")
        if g.equals(0.0):
            return constant(1.0, COLOR3)
        result = b.per_component(
            COLOR3, lambda c: b.select("ifgreater", c, ZERO, b.power(c, g), c),
            self.input(node, "color"))
        if g.is_const:
            return result
        return b.select("ifequal", g, ZERO, constant(1.0, COLOR3), result)

    def brightness_contrast_value(self, node, output):
        b = self.b
        contrast = self.input(node, "contrast")
        a = b.add(ONE, contrast)
        offset = b.sub(self.input(node, "bright"), b.mul(contrast, HALF))
        return b.maximum(b.add(b.mul(self.input(node, "color"), a), offset), ZERO)

    def hsl_to_rgb(self, h, s, l):
        b = self.b
        h6 = b.mul(h, constant(6.0))
        r = b.saturate(b.sub(b.abs(b.sub(h6, constant(3.0))), ONE))
        g = b.saturate(b.sub(constant(2.0), b.abs(b.sub(h6, constant(2.0)))))
        bl = b.saturate(b.sub(constant(2.0), b.abs(b.sub(h6, constant(4.0)))))
        chroma = b.mul(b.sub(ONE, b.abs(b.sub(b.mul(l, constant(2.0)), ONE))), s)
        return b.combine(COLOR3, [b.add(b.mul(b.sub(c, HALF), chroma), l) for c in (r, g, bl)])

    def combine_color_value(self, node, output):
        b = self.b
        r, g, bl = (self.input(node, name) for name in "rgb")
        kind = node["color_type"]
        if kind == "hsl":
            return self.hsl_to_rgb(r, g, bl)
        color = b.combine(COLOR3, (r, g, bl))
        if kind == "hsv":
            return b.node("hsvtorgb", COLOR3, (("in", color),))
        return color

    def separate_color_value(self, node, output):
        b = self.b
        color = self.input(node, "color")
        kind = node["color_type"]
        if kind == "hsl":
            self.unsupported(node, "separates HSL, which is not supported")
        if kind == "hsv":
            color = b.node("rgbtohsv", COLOR3, (("in", color),))
        return b.extract(color, "rgb".index(output))

    def hsv_value(self, node, output):
        b = self.b
        color = self.input(node, "color")
        h, s, v = b.components(b.node("rgbtohsv", COLOR3, (("in", color),)))
        h = b.fract(b.add(b.add(h, self.input(node, "hue")), HALF))
        s = b.saturate(b.mul(s, self.input(node, "saturation")))
        v = b.mul(v, self.input(node, "value"))
        rgb = b.node("hsvtorgb", COLOR3, (("in", b.combine(COLOR3, (h, s, v))),))
        return b.maximum(b.mix(color, rgb, self.input(node, "fac")), ZERO)

    def blackbody_value(self, node, output):
        self.note("the color of a temperature is the one of MaterialX")
        return self.b.node("blackbody", COLOR3, (("temperature", self.input(node, "temperature")),))

    # Ramps and curves.

    def table_function(self, x, table, interpolate, low, high, extrapolate, node):
        """The function a table of samples on [low, high] is, of the float x."""
        b = self.b
        table = np.asarray(table, np.float64)
        table = table.reshape(table.shape[0], -1)
        count, channels = table.shape
        type = {1: FLOAT, 3: COLOR3}[channels]
        if count == 0:
            return constant(0.0, type)

        def value_at(i):
            row = table[i]
            return constant(float(row[0])) if channels == 1 else constant(tuple(row), type)

        def position(i):
            return low + (high - low) * i / max(count - 1, 1)

        if count == 1:
            return value_at(0)
        result = value_at(0)
        if interpolate:
            keep = (1, count - 2) if extrapolate else ()
            knots, error = tables.linear_knots(table, keep)
            last = len(knots) - 1
            for j in range(1, len(knots)):
                i0, i1 = knots[j - 1], knots[j]
                delta = table[i1] - table[i0]
                if not np.any(delta):
                    continue
                t = b.node("remap", FLOAT, (("in", x), ("inlow", constant(position(i0))),
                                            ("inhigh", constant(position(i1)))))
                if x.is_const:
                    p0, p1 = position(i0), position(i1)
                    t = constant((x.const - p0) / (p1 - p0))
                lower = not (extrapolate and j == 1)
                upper = not (extrapolate and j == last)
                if lower and upper:
                    t = b.saturate(t)
                elif lower:
                    t = b.maximum(t, ZERO)
                elif upper:
                    t = b.minimum(t, ONE)
                step = constant(float(delta[0])) if channels == 1 else constant(tuple(delta), type)
                result = b.add(result, b.mul(step, t))
            pieces = len(knots) - 1
        else:
            steps, error = tables.constant_steps(table)
            for i in steps[1:]:
                result = b.select("ifgreatereq", x, constant(position(i)), value_at(i), result)
            pieces = len(steps)
        if error > tables.TOLERANCE * max(float(np.ptp(table)), 1.0):
            self.note("{:s} is approximated by {:d} pieces, within {:.2g}".format(
                describe(node), pieces, error))
        return result

    def rgb_ramp_value(self, node, output):
        x = self.input(node, "fac")
        if output == "alpha":
            table = np.asarray(node["ramp_alpha"], np.float64).reshape(-1)
        else:
            table = np.asarray(node["ramp"], np.float64).reshape(-1, 3)
        return self.table_function(x, table, node["interpolate"], 0.0, 1.0, False, node)

    def curve_range(self, node):
        low = float(node["min_x"])
        high = float(node["max_x"])
        if high == low:
            self.unsupported(node, "has an empty range")
        return low, high

    def float_curve_value(self, node, output):
        x = self.input(node, "value")
        low, high = self.curve_range(node)
        table = np.asarray(node["curve"], np.float64).reshape(-1)
        curve = self.table_function(x, table, True, low, high, node["extrapolate"], node)
        return self.b.mix(x, curve, self.input(node, "fac"))

    def curves_value(self, node, output):
        b = self.b
        value = self.input(node, "value")
        low, high = self.curve_range(node)
        table = np.asarray(node["curves"], np.float64).reshape(-1, 3)
        if table.shape[0] == 0:
            return value
        parts = [self.table_function(part, table[:, i], True, low, high, node["extrapolate"],
                                     node)
                 for i, part in enumerate(b.components(value))]
        return b.mix(value, b.combine(value.type, parts), self.input(node, "fac"))

    # Normals.

    def normal_map_value(self, node, output):
        b = self.b
        color = b.convert(self.input(node, "color"), VECTOR3)
        strength = self.input(node, "strength")
        x, y, z = b.components(color)
        space = node["space"]
        if node["convention"] == "directx":
            y = b.one_minus(y)
        if space == "tangent":
            if node["attribute"]:
                self.note("the normal map uses the tangents of the default UV map")
            if not strength.equals(1.0):
                self.note("the strength of a tangent space normal map scales the tangent "
                          "components only")
            return b.node("normalmap", VECTOR3, (("in", b.combine(VECTOR3, (x, y, z))),
                                                 ("scale", strength)))
        n = [b.sub(b.mul(c, constant(2.0)), ONE) for c in (x, y, z)]
        if space in {"blender_object", "blender_world"}:
            n[1] = b.neg(n[1])
            n[2] = b.neg(n[2])
        n = b.combine(VECTOR3, n)
        if space in {"object", "blender_object"}:
            n = b.node("transformnormal", VECTOR3, (("in", n), ("fromspace", "object"),
                                                     ("tospace", "world")))
        n = b.normalize(n)
        if strength.equals(1.0):
            return n
        return b.normalize(b.mix(self.default_normal(), n, b.maximum(strength, ZERO)))

    def bump_value(self, node, output):
        b = self.b
        normal = self.input(node, "normal")
        name = "sample_center" if self.is_linked(node, "sample_center") else "height"
        if not self.is_linked(node, name):
            return normal
        scale = self.input(node, "distance")
        if node["invert"]:
            scale = b.neg(scale)
        self.note("bump mapping is approximated: MaterialX takes the slope of the height along "
                  "the texture coordinates")
        bumped = b.node("bump", VECTOR3, (
            ("height", self.input(node, name)), ("scale", scale),
            ("normal", None if normal.key in self.default_normal_keys else normal)))
        strength = b.saturate(self.input(node, "strength"))
        if strength.equals(1.0):
            return bumped
        return b.normalize(b.mix(normal, bumped, strength))

    # Images.

    def check_texture_mapping(self, node):
        """The mapping of the texture node itself (not in the user interface of shader nodes)
        must change nothing; its type only matters when it does."""
        identity = {"tex_mapping.translation": (0.0, 0.0, 0.0),
                    "tex_mapping.rotation": (0.0, 0.0, 0.0),
                    "tex_mapping.scale": (1.0, 1.0, 1.0), "tex_mapping.use_minmax": False,
                    "tex_mapping.x_mapping": "x", "tex_mapping.y_mapping": "y",
                    "tex_mapping.z_mapping": "z"}
        for name, value in identity.items():
            if name in node.values and not equals_value(node.values[name], value):
                self.unsupported(node, "has a texture mapping of its own")

    def image(self, node):
        """The image node of a texture node, its output is a color4."""
        value = self.image_values.get(node)
        if value is not None:
            return value
        b = self.b
        if node["projection"] != "flat":
            self.unsupported(node, "has the projection '{:s}'".format(node["projection"]))
        if len(node["tiles"]) > 1:
            self.unsupported(node, "is a tiled image")
        extension = node["extension"]
        texcoord = b.convert(self.input(node, "vector"), VECTOR2)
        address = _ADDRESS_MODES[extension]
        value = b.node("image", COLOR4, (
            # A name of the image which is unique, replaced by the parameter below.
            ("file", Filename("image.{:d}".format(len(self.source.images)))),
            ("texcoord", None if same(texcoord, self.texcoord(0)) else texcoord),
            ("uaddressmode", address), ("vaddressmode", address),
            ("filtertype", _FILTER_TYPES[node["interpolation"]])))
        # The device binds the sampler of an image to the path of its file input.
        parameter = value.node.getName() + "/file"
        value.node.getInput("file").setValueString(parameter)
        self.source.images.append(GraphImage(parameter, node))
        self.image_values[node] = value
        return value

    def texture_vector(self, node):
        """The coordinates of a procedural texture, which must be linked: the generated
        coordinates of Cycles, its default, need the bounds of the object."""
        self.check_texture_mapping(node)
        if not self.is_linked(node, "vector"):
            self.unsupported(node, "uses the generated coordinates, which are not supported")
        sock = node.inputs["vector"]
        if (sock.link.parent.type.name == "texture_coordinate" and
                sock.link.name == "generated"):
            self.unsupported(node, "uses the generated coordinates, which are not supported")
        return self.input(node, "vector")

    def checker_texture_value(self, node, output):
        fac = cycles_textures.checker(self.b, self.texture_vector(node), self.input(node, "scale"))
        if output == "fac":
            return fac
        return cycles_textures.checker_color(self.b, fac, self.input(node, "color1"),
                                             self.input(node, "color2"))

    def gradient_texture_value(self, node, output):
        fac = cycles_textures.gradient(self.b, self.texture_vector(node), node["gradient_type"])
        if fac is None:
            self.unsupported(node, "has the type '{:s}'".format(node["gradient_type"]))
        return fac

    def image_texture_value(self, node, output):
        b = self.b
        self.check_texture_mapping(node)
        if node.image is None and not node["filename"]:
            name = "missing_alpha" if output == "alpha" else "missing"
            return self.input(node, name)
        rgba = self.image(node)
        if output == "alpha":
            return b.extract(rgba, 3)
        alpha_out = node.outputs.get("alpha")
        if (alpha_out is not None and alpha_out.links and
                node["alpha_type"] not in {"channel_packed", "ignore"} and not _is_data(node)):
            # The pixels have their alpha associated, Cycles divides the color by the alpha when
            # the alpha output is used.
            rgba = b.node("unpremult", COLOR4, (("in", rgba),))
        return b.convert(rgba, COLOR3)


def _math_operations():
    def b(self):
        return self.b

    return {
        "add": lambda s, x, y, z: b(s).add(x, y),
        "subtract": lambda s, x, y, z: b(s).sub(x, y),
        "multiply": lambda s, x, y, z: b(s).mul(x, y),
        "divide": lambda s, x, y, z: b(s).safe_div(x, y),
        "multiply_add": lambda s, x, y, z: b(s).add(b(s).mul(x, y), z),
        "power": lambda s, x, y, z: s.safe_power(x, y),
        "logarithm": lambda s, x, y, z: s.safe_log(x, y),
        "sqrt": lambda s, x, y, z: b(s).sqrt(b(s).maximum(x, ZERO)),
        "inversesqrt": lambda s, x, y, z: b(s).select(
            "ifgreater", x, ZERO, b(s).div(ONE, b(s).sqrt(x)), ZERO),
        "absolute": lambda s, x, y, z: b(s).abs(x),
        "radians": lambda s, x, y, z: b(s).mul(x, constant(math.pi / 180.0)),
        "degrees": lambda s, x, y, z: b(s).mul(x, constant(180.0 / math.pi)),
        "minimum": lambda s, x, y, z: b(s).minimum(x, y),
        "maximum": lambda s, x, y, z: b(s).maximum(x, y),
        "less_than": lambda s, x, y, z: b(s).select("ifgreater", y, x, ONE, ZERO),
        "greater_than": lambda s, x, y, z: b(s).select("ifgreater", x, y, ONE, ZERO),
        "round": lambda s, x, y, z: b(s).floor(b(s).add(x, HALF)),
        "floor": lambda s, x, y, z: b(s).floor(x),
        "ceil": lambda s, x, y, z: b(s).unary("ceil", x, math.ceil),
        "fraction": lambda s, x, y, z: b(s).fract(x),
        "modulo": lambda s, x, y, z: s.safe_modulo(x, y),
        "floored_modulo": lambda s, x, y, z: s.floored_modulo(x, y),
        "trunc": lambda s, x, y, z: s.trunc(x),
        "snap": lambda s, x, y, z: b(s).mul(b(s).floor(b(s).safe_div(x, y)), y),
        "wrap": lambda s, x, y, z: s.wrap(x, y, z),
        "pingpong": lambda s, x, y, z: s.pingpong(x, y),
        "sine": lambda s, x, y, z: b(s).sin(x),
        "cosine": lambda s, x, y, z: b(s).cos(x),
        "tangent": lambda s, x, y, z: b(s).unary("tan", x, math.tan),
        "sinh": lambda s, x, y, z: b(s).mul(b(s).sub(b(s).exp(x), b(s).exp(b(s).neg(x))), HALF),
        "cosh": lambda s, x, y, z: b(s).mul(b(s).add(b(s).exp(x), b(s).exp(b(s).neg(x))), HALF),
        "tanh": lambda s, x, y, z: s.tanh(x),
        "arcsine": lambda s, x, y, z: b(s).unary("asin", b(s).clamp(x, -1.0, 1.0), math.asin),
        "arccosine": lambda s, x, y, z: b(s).unary("acos", b(s).clamp(x, -1.0, 1.0), math.acos),
        "arctangent": lambda s, x, y, z: s.atan2(x, ONE),
        "arctan2": lambda s, x, y, z: s.atan2(x, y),
        "sign": lambda s, x, y, z: b(s).unary("sign", x, lambda v: (v > 0) - (v < 0)),
        "exponent": lambda s, x, y, z: b(s).exp(x),
        "compare": lambda s, x, y, z: b(s).select(
            "ifgreater", b(s).abs(b(s).sub(x, y)), b(s).maximum(z, constant(1.1920929e-07)),
            ZERO, ONE),
        "smoothmin": lambda s, x, y, z: s.smoothmin(x, y, z),
        "smoothmax": lambda s, x, y, z: b(s).neg(s.smoothmin(b(s).neg(x), b(s).neg(y), z)),
    }


def _vector_operations():
    def b(self):
        return self.b

    def per(function):
        return lambda s, x, y, z, w: s.per_float(lambda p, q, r: function(s, p, q, r), x, y, z)

    return {
        "add": lambda s, x, y, z, w: b(s).add(x, y),
        "subtract": lambda s, x, y, z, w: b(s).sub(x, y),
        "multiply": lambda s, x, y, z, w: b(s).mul(x, y),
        "divide": lambda s, x, y, z, w: b(s).safe_div(x, y),
        "cross_product": lambda s, x, y, z, w: b(s).cross(x, y),
        "project": lambda s, x, y, z, w: s.project(x, y),
        "reflect": lambda s, x, y, z, w: s.reflect(x, y),
        "refract": lambda s, x, y, z, w: s.refract(x, y, w),
        "faceforward": lambda s, x, y, z, w: b(s).select(
            "ifgreater", ZERO, b(s).dot(z, y), x, b(s).neg(x)),
        "multiply_add": lambda s, x, y, z, w: b(s).add(b(s).mul(x, y), z),
        "scale": lambda s, x, y, z, w: b(s).mul(x, w),
        "normalize": lambda s, x, y, z, w: b(s).normalize(x),
        "snap": per(lambda s, p, q, r: s.b.mul(s.b.floor(s.b.safe_div(p, q)), q)),
        "round": lambda s, x, y, z, w: b(s).floor(b(s).add(x, HALF)),
        "floor": lambda s, x, y, z, w: b(s).floor(x),
        "ceil": lambda s, x, y, z, w: b(s).unary("ceil", x, math.ceil),
        "modulo": per(lambda s, p, q, r: s.safe_modulo(p, q)),
        "wrap": per(lambda s, p, q, r: s.b.add(s.floored_modulo(s.b.sub(p, r), s.b.sub(q, r)),
                                               r)),
        "fraction": lambda s, x, y, z, w: b(s).fract(x),
        "absolute": lambda s, x, y, z, w: b(s).abs(x),
        "power": per(lambda s, p, q, r: s.safe_power(p, q)),
        "sign": lambda s, x, y, z, w: b(s).unary("sign", x, lambda v: (v > 0) - (v < 0)),
        "minimum": lambda s, x, y, z, w: b(s).minimum(x, y),
        "maximum": lambda s, x, y, z, w: b(s).maximum(x, y),
        "sine": lambda s, x, y, z, w: b(s).sin(x),
        "cosine": lambda s, x, y, z, w: b(s).cos(x),
        "tangent": lambda s, x, y, z, w: b(s).unary("tan", x, math.tan),
    }


_MATH = _math_operations()
_VECTOR_MATH = _vector_operations()

# Methods for the outputs of the node types.
_VALUE_NODES = {
    "value": "value_value",
    "color": "color_value",
    "rgb_to_bw": "rgb_to_bw_value",
    "math": "math_value",
    "vector_math": "vector_math_value",
    "boolean_math": "boolean_math_value",
    "integer_math": "integer_math_value",
    "clamp": "clamp_value",
    "map_range": "map_range_value",
    "vector_map_range": "vector_map_range_value",
    "mapping": "mapping_value",
    "vector_rotate": "vector_rotate_value",
    "vector_transform": "vector_transform_value",
    "separate_xyz": "separate_xyz_value",
    "combine_xyz": "combine_xyz_value",
    "get_vector_component": "get_vector_component_value",
    "normal": "normal_value",
    "mix": "mix_value",
    "mix_color": "mix_color_value",
    "mix_float": "mix_float_value",
    "mix_vector": "mix_float_value",
    "mix_vector_non_uniform": "mix_vector_non_uniform_value",
    "invert": "invert_value",
    "gamma": "gamma_value",
    "brightness_contrast": "brightness_contrast_value",
    "combine_color": "combine_color_value",
    "separate_color": "separate_color_value",
    "hsv": "hsv_value",
    "blackbody": "blackbody_value",
    "rgb_ramp": "rgb_ramp_value",
    "float_curve": "float_curve_value",
    "rgb_curves": "curves_value",
    "vector_curves": "curves_value",
    "normal_map": "normal_map_value",
    "bump": "bump_value",
    "image_texture": "image_texture_value",
    "checker_texture": "checker_texture_value",
    "gradient_texture": "gradient_texture_value",
    "texture_coordinate": "texture_coordinate_value",
    "geometry": "geometry_value",
    "uvmap": "uv_map_value",
    "attribute": "attribute_value",
    "vertex_color": "vertex_color_value",
    "tangent": "tangent_value",
}
