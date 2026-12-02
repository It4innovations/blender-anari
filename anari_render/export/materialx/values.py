# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Values of a MaterialX document and the nodes which compute them.

A ``Value`` is a constant or an output of a node of the document. The ``Builder`` makes the
nodes: where all inputs of an operation are constants the result is computed here, operations
with a neutral constant (adding zero, multiplying by one) return the other input, and a node is
only added once for the same inputs. The documents stay as small as the graph allows.
"""

from __future__ import annotations

import math

import numpy as np

FLOAT = "float"
VECTOR2 = "vector2"
COLOR3 = "color3"
VECTOR3 = "vector3"
COLOR4 = "color4"
BSDF = "BSDF"
EDF = "EDF"
SURFACE = "surfaceshader"
MATERIAL = "material"

SIZES = {FLOAT: 1, VECTOR2: 2, COLOR3: 3, VECTOR3: 3, COLOR4: 4}

FLT_MAX = 3.4028234663852886e38
# Divisors which must not be zero are kept above this.
EPSILON = 1e-6


class ExportError(Exception):
    """The graph has something MaterialX can't express, the message says what."""


class Filename(str):
    """A string which is written as an input of the type filename."""


class Value:
    """A constant (``const``: a float, or a tuple for the other types) or the output of a node."""

    __slots__ = ("type", "const", "node", "output")

    def __init__(self, type, const=None, node=None, output=""):
        self.type = type
        self.const = const
        self.node = node
        self.output = output

    @property
    def is_const(self):
        return self.node is None

    @property
    def key(self):
        if self.node is None:
            return ("c", self.type, self.const)
        return ("n", self.node.getName(), self.output)

    def equals(self, number):
        """Whether the value is the constant, in all components."""
        if self.node is not None:
            return False
        if isinstance(self.const, tuple):
            return all(c == number for c in self.const)
        return self.const == number

    def __repr__(self):
        if self.node is None:
            return "<Value {:s} {!r}>".format(self.type, self.const)
        return "<Value {:s} {:s}>".format(self.type, self.node.getName())


def constant(value, type=None):
    """A constant, of the type the number of components gives or of the type given."""
    if isinstance(value, (bool, int, float, np.floating, np.integer)):
        value = float(value)
        if type is None or type == FLOAT:
            return Value(FLOAT, value)
        return Value(type, (value,) * SIZES[type])
    value = tuple(float(c) for c in value)
    if type is None:
        type = {1: FLOAT, 2: VECTOR2, 3: VECTOR3, 4: COLOR4}[len(value)]
    if type == FLOAT:
        return Value(FLOAT, value[0])
    return Value(type, value)


def same(a, b):
    return a is b or a.key == b.key


def format_number(x):
    """Shortest text of the number as a float32, which MaterialX reads back unchanged."""
    if math.isnan(x):
        x = 0.0
    x = min(max(x, -FLT_MAX), FLT_MAX)
    return str(np.float32(x))


def format_value(value):
    if isinstance(value.const, tuple):
        return ", ".join(format_number(c) for c in value.const)
    return format_number(value.const)


def _apply(function, *consts):
    """The function for each component, None when it can't be computed."""
    size = max((len(c) for c in consts if isinstance(c, tuple)), default=0)
    try:
        if size == 0:
            result = function(*consts)
            return float(result) if math.isfinite(result) else None
        result = tuple(float(function(*(c[i] if isinstance(c, tuple) else c for c in consts)))
                       for i in range(size))
        return result if all(math.isfinite(c) for c in result) else None
    except (ArithmeticError, ValueError):
        return None


def _safe_divide(a, b):
    return a / b if b != 0.0 else 0.0


class Builder:
    """Adds the nodes of values to a document."""

    def __init__(self, document):
        self.document = document
        self._cache = {}
        self._counts = {}
        # Values which a node only changes the type or the layout of: what they came from.
        self._converted = {}
        self._extracted = {}
        self._combined = {}
        self._subtracted = {}
        # Values which are never negative.
        self._nonnegative = set()

    # Nodes.

    @staticmethod
    def _input_key(value):
        if isinstance(value, Value):
            return value.key
        return (type(value).__name__, value)

    def node(self, category, type, inputs=(), output=""):
        """The output of a node; inputs are (name, Value | str | Filename | bool | int),
        inputs which are None are left out."""
        inputs = [(name, value) for name, value in inputs if value is not None]
        key = (category, type, output, tuple((name, self._input_key(value))
                                             for name, value in inputs))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        number = self._counts.get(category, 0) + 1
        self._counts[category] = number
        element = self.document.addNode(category, "{:s}_{:d}".format(category, number), type)
        for name, value in inputs:
            self._set_input(element, name, value)
        result = Value(type, node=element, output=output)
        self._cache[key] = result
        return result

    @staticmethod
    def _set_input(element, name, value):
        if isinstance(value, Value):
            sock = element.addInput(name, value.type)
            if value.node is None:
                sock.setValueString(format_value(value))
            else:
                sock.setNodeName(value.node.getName())
                if value.output:
                    sock.setOutputString(value.output)
        elif isinstance(value, Filename):
            element.addInput(name, "filename").setValueString(str(value))
        elif isinstance(value, bool):
            element.addInput(name, "boolean").setValueString("true" if value else "false")
        elif isinstance(value, int):
            element.addInput(name, "integer").setValueString(str(value))
        else:
            element.addInput(name, "string").setValueString(str(value))

    # Types.

    def convert(self, value, type):
        """The value as another type of the same data: a float for all components, a vector2
        with z = 0, a color4 with alpha 1; or the first components."""
        if value.type == type:
            return value
        if value.is_const:
            c = value.const
            if not isinstance(c, tuple):
                return constant(c, type)
            size = SIZES[type]
            if type == FLOAT:
                return constant(c[0])
            if len(c) < size:
                c = c + ((1.0,) if type == COLOR4 else (0.0,)) * (size - len(c))
            return Value(type, tuple(c[:size]))
        if value.type == FLOAT and type == VECTOR2:
            return self.combine(VECTOR2, (value, value))
        origin = self._converted.get(value.key)
        if origin is not None and origin.type == type:
            return origin
        result = self.node("convert", type, (("in", value),))
        if value.type != FLOAT and SIZES[type] >= SIZES[value.type] or (
                {value.type, type} == {COLOR3, VECTOR3}):
            # Nothing was lost: converting back gives the value.
            self._converted[result.key] = value
        return result

    @staticmethod
    def common_type(*values):
        for value in values:
            if value.type != FLOAT:
                return value.type
        return FLOAT

    def fold(self, function, type, *values):
        """The constant result, or None."""
        if not all(value.is_const for value in values):
            return None
        result = _apply(function, *(value.const for value in values))
        return None if result is None else constant(result, type)

    # Components.

    def extract(self, value, index):
        if value.type == FLOAT:
            return value
        if value.is_const:
            return constant(value.const[index])
        parts = self._combined.get(value.key)
        if parts is not None:
            return parts[index]
        origin = self._converted.get(value.key)
        if origin is not None and origin.type != FLOAT:
            if index < SIZES[origin.type]:
                return self.extract(origin, index)
            if origin.type == VECTOR2:
                return constant(0.0)
        result = self.node("extract", FLOAT, (("in", value), ("index", int(index))))
        self._extracted[result.key] = (value, index)
        return result

    def components(self, value):
        return [self.extract(value, i) for i in range(SIZES[value.type])]

    def combine(self, type, parts):
        parts = [self.convert(part, FLOAT) for part in parts]
        if all(part.is_const for part in parts):
            return constant(tuple(part.const for part in parts), type)
        # The components of one value, in their order.
        origins = [self._extracted.get(part.key) for part in parts]
        if all(origin is not None for origin in origins):
            source = origins[0][0]
            if (all(same(origin[0], source) for origin in origins) and
                    [origin[1] for origin in origins] == list(range(len(parts))) and
                    SIZES[source.type] == len(parts)):
                return self.convert(source, type)
        category = {2: "combine2", 3: "combine3", 4: "combine4"}[len(parts)]
        result = self.node(category, type, [("in{:d}".format(i + 1), part)
                                            for i, part in enumerate(parts)])
        self._combined[result.key] = parts
        return result

    def per_component(self, type, function, *values):
        """The function of floats for each component of the values."""
        size = SIZES[type]
        if size == 1:
            return function(*(self.convert(value, FLOAT) for value in values))
        columns = [self.components(self.convert(value, type)) for value in values]
        return self.combine(type, [function(*(column[i] for column in columns))
                                   for i in range(size)])

    # Arithmetic.

    def binary(self, category, a, b, function, has_float_variant=True):
        type = self.common_type(a, b)
        folded = self.fold(function, type, a, b)
        if folded is not None:
            return folded
        a = self.convert(a, type)
        if not (has_float_variant and b.type == FLOAT):
            b = self.convert(b, type)
        return self.node(category, type, (("in1", a), ("in2", b)))

    def unary(self, category, a, function):
        folded = self.fold(function, a.type, a)
        if folded is not None:
            return folded
        return self.node(category, a.type, (("in", a),))

    def add(self, a, b):
        if a.equals(0.0):
            return self.convert(b, self.common_type(a, b))
        if b.equals(0.0):
            return self.convert(a, self.common_type(a, b))
        return self.binary("add", a, b, lambda x, y: x + y)

    def sub(self, a, b):
        if b.equals(0.0):
            return self.convert(a, self.common_type(a, b))
        if same(a, b):
            return constant(0.0, a.type)
        # c - (c - x) = x
        origin = self._subtracted.get(b.key)
        if origin is not None and a.is_const and origin[0] == a.const:
            return origin[1]
        result = self.binary("subtract", a, b, lambda x, y: x - y)
        if a.is_const and not b.is_const and a.type == b.type:
            self._subtracted[result.key] = (a.const, b)
        return result

    def mul(self, a, b):
        type = self.common_type(a, b)
        if a.equals(1.0):
            return self.convert(b, type)
        if b.equals(1.0):
            return self.convert(a, type)
        if a.equals(0.0) or b.equals(0.0):
            return constant(0.0, type)
        if a.type == FLOAT and b.type != FLOAT:
            # The variant of the node with a float takes it second.
            a, b = b, a
        return self.binary("multiply", a, b, lambda x, y: x * y)

    def div(self, a, b):
        """a / b for a divisor which is not zero."""
        if b.equals(1.0):
            return self.convert(a, self.common_type(a, b))
        if same(a, b):
            return constant(1.0, a.type)
        if b.is_const and not a.is_const and all(
                c != 0.0 for c in (b.const if isinstance(b.const, tuple) else (b.const,))):
            return self.mul(a, self.fold(lambda x: 1.0 / x, b.type, b))
        return self.binary("divide", a, b, _safe_divide)

    def safe_div(self, a, b):
        """a / b, zero where b is zero."""
        type = self.common_type(a, b)
        if type != FLOAT and b.type != FLOAT and not b.is_const:
            return self.per_component(type, self.safe_div, a, b)
        if b.is_const:
            divisors = b.const if isinstance(b.const, tuple) else (b.const,)
            if all(c != 0.0 for c in divisors):
                return self.div(a, b)
            if all(c == 0.0 for c in divisors):
                return constant(0.0, type)
            return self.per_component(type, self.safe_div, a, b)
        folded = self.fold(_safe_divide, type, a, b)
        if folded is not None:
            return folded
        if same(a, b):
            return self.select("ifequal", b, constant(0.0), constant(0.0, type),
                               constant(1.0, type))
        return self.select("ifequal", b, constant(0.0), constant(0.0, type), self.div(a, b))

    def neg(self, a):
        return self.mul(a, constant(-1.0))

    def one_minus(self, a):
        return self.sub(constant(1.0, a.type), a)

    def minimum(self, a, b):
        return self.binary("min", a, b, min)

    def maximum(self, a, b):
        if b.equals(0.0) and a.key in self._nonnegative:
            return a
        result = self.binary("max", a, b, max)
        if b.is_const and min(b.const if isinstance(b.const, tuple) else (b.const,)) >= 0.0:
            self._nonnegative.add(result.key)
        return result

    def clamp(self, value, low=0.0, high=1.0):
        low = low if isinstance(low, Value) else constant(low)
        high = high if isinstance(high, Value) else constant(high)
        folded = self.fold(lambda x, lo, hi: min(max(x, lo), hi), value.type, value, low, high)
        if folded is not None:
            return folded
        if value.type != FLOAT:
            if low.type != FLOAT or high.type != FLOAT:
                low = self.convert(low, value.type)
                high = self.convert(high, value.type)
        result = self.node("clamp", value.type, (("in", value), ("low", low), ("high", high)))
        if low.is_const and min(low.const if isinstance(low.const, tuple) else (low.const,)) >= 0:
            self._nonnegative.add(result.key)
        return result

    def saturate(self, value):
        return self.clamp(value, 0.0, 1.0)

    def floor(self, a):
        return self.unary("floor", a, math.floor)

    def fract(self, a):
        return self.unary("fract", a, lambda x: x - math.floor(x))

    def abs(self, a):
        return self.unary("absval", a, abs)

    def sqrt(self, a):
        return self.unary("sqrt", a, math.sqrt)

    def sin(self, a):
        return self.unary("sin", a, math.sin)

    def cos(self, a):
        return self.unary("cos", a, math.cos)

    def exp(self, a):
        return self.unary("exp", a, math.exp)

    def ln(self, a):
        return self.unary("ln", a, math.log)

    def power(self, a, b):
        if b.equals(1.0):
            return a
        return self.binary("power", a, b, math.pow)

    def mix(self, bg, fg, t):
        """bg + (fg - bg) t, t is a float."""
        if t.equals(0.0) or same(bg, fg):
            return bg
        if t.equals(1.0):
            return fg
        if bg.type not in (BSDF, EDF, SURFACE):
            type = self.common_type(bg, fg)
            folded = self.fold(lambda b, f, x: b + (f - b) * x, type, bg, fg, t)
            if folded is not None:
                return folded
            bg = self.convert(bg, type)
            fg = self.convert(fg, type)
        return self.node("mix", fg.type, (("fg", fg), ("bg", bg), ("mix", t)))

    def select(self, category, value1, value2, in1, in2):
        """ifgreater, ifgreatereq or ifequal: in1 where value1 > (>=, ==) value2, else in2."""
        tests = {"ifgreater": lambda x, y: x > y, "ifgreatereq": lambda x, y: x >= y,
                 "ifequal": lambda x, y: x == y}
        if value1.is_const and value2.is_const:
            return in1 if tests[category](value1.const, value2.const) else in2
        if same(in1, in2):
            return in1
        type = self.common_type(in1, in2)
        return self.node(category, type, (
            ("value1", self.convert(value1, FLOAT)), ("value2", self.convert(value2, FLOAT)),
            ("in1", self.convert(in1, type)), ("in2", self.convert(in2, type))))

    # Vectors.

    def dot(self, a, b):
        a = self.convert(a, VECTOR3)
        b = self.convert(b, VECTOR3)
        if a.is_const and not b.is_const:
            a, b = b, a
        if b.is_const:
            if a.is_const:
                return constant(sum(x * y for x, y in zip(a.const, b.const)))
            if all(c == 0.0 for c in b.const):
                return constant(0.0)
            terms = [(i, c) for i, c in enumerate(b.const) if c != 0.0]
            if len(terms) == 1:
                return self.mul(self.extract(a, terms[0][0]), constant(terms[0][1]))
        return self.node("dotproduct", FLOAT, (("in1", a), ("in2", b)))

    def cross(self, a, b):
        a = self.convert(a, VECTOR3)
        b = self.convert(b, VECTOR3)
        if a.is_const and b.is_const:
            x, y = a.const, b.const
            return constant((x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                             x[0] * y[1] - x[1] * y[0]))
        return self.node("crossproduct", VECTOR3, (("in1", a), ("in2", b)))

    def length(self, a):
        a = self.convert(a, VECTOR3)
        if a.is_const:
            return constant(math.sqrt(sum(c * c for c in a.const)))
        return self.node("magnitude", FLOAT, (("in", a),))

    def normalize(self, a):
        """The unit vector, or the vector itself when its length is zero."""
        a = self.convert(a, VECTOR3)
        if a.is_const:
            size = math.sqrt(sum(c * c for c in a.const))
            return a if size == 0.0 else constant(tuple(c / size for c in a.const))
        return self.select("ifequal", self.length(a), constant(0.0), a,
                           self.node("normalize", VECTOR3, (("in", a),)))

    def luminance(self, color, weights):
        """The dot product of a color with the luminance of the primaries."""
        return self.dot(self.convert(color, VECTOR3), constant(tuple(weights)))
