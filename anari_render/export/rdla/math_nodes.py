# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Math, Vector Math, Mix, Clamp and Map Range."""

from __future__ import annotations

from .float3 import (
    F, M_PI_2_F, M_PI_F, ONE3, ZERO3, ffloor, ffmod, flog, fmax, fmin, fpow, is_uniform,
    reduce_min)
from .nodes import NodeWriter
from .values import (
    CHANNEL_AVERAGE, CHANNEL_B, CHANNEL_G, CHANNEL_R, OP_ABS, OP_ACOS, OP_CEIL, OP_COSINE,
    OP_CROSS, OP_DIVIDE, OP_DOT, OP_FLOOR, OP_FRACTION, OP_GREATER_EQUAL, OP_GREATER_THAN,
    OP_LENGTH, OP_LESS_EQUAL, OP_LESS_THAN, OP_MAXIMUM, OP_MINIMUM, OP_MODULO, OP_NORMALIZE,
    OP_OVERLAY, OP_POWER, OP_ROUND, OP_SCREEN, OP_SINE, as_scalar, constant, constant3,
    is_constant, not_scalar, scaled)

# Operations which are one OpMap, by the type of the node.
_MATH_UNARY = {
    "sine": OP_SINE, "cosine": OP_COSINE, "arccosine": OP_ACOS, "round": OP_ROUND,
    "absolute": OP_ABS, "floor": OP_FLOOR, "ceil": OP_CEIL, "fraction": OP_FRACTION,
}
_MATH_BINARY = {
    "minimum": OP_MINIMUM, "maximum": OP_MAXIMUM, "less_than": OP_LESS_THAN,
    "greater_than": OP_GREATER_THAN,
}
_VECTOR_UNARY = {
    "floor": OP_FLOOR, "ceil": OP_CEIL, "round": OP_ROUND, "fraction": OP_FRACTION,
    "absolute": OP_ABS, "sine": OP_SINE, "cosine": OP_COSINE, "normalize": OP_NORMALIZE,
}
_VECTOR_BINARY = {
    "minimum": OP_MINIMUM, "maximum": OP_MAXIMUM, "cross_product": OP_CROSS,
}


class MathWriter(NodeWriter):

    def clamp_node_value(self, node, output):
        value = self.input_float(node, "value")
        low = self.input_float(node, "min")
        high = self.input_float(node, "max")
        is_range = node["clamp_type"] == "range"
        if low.is_constant and high.is_constant:
            a = low.x
            b = high.x
            if is_range and a > b:
                a, b = b, a
            return self.clamp_value(value, a, b)
        if is_range:
            smaller = self.op(OP_MINIMUM, low, high)
            high = self.op(OP_MAXIMUM, low, high)
            low = smaller
        return self.op(OP_MINIMUM, self.op(OP_MAXIMUM, value, low), high)

    def map_range_value(self, node, output):
        value = self.input_float(node, "value")
        from_min = self.input_float(node, "from_min")
        from_max = self.input_float(node, "from_max")
        to_min = self.input_float(node, "to_min")
        to_max = self.input_float(node, "to_max")
        type = node["range_type"]

        if not (from_min.is_constant and from_max.is_constant and to_min.is_constant and
                to_max.is_constant):
            if type != "linear":
                self.note_node(node, "with a range which is not constant only the linear type is "
                                     "exported")
            obj = self.new_object("RemapMap")
            self.set(obj, "input", self.bind_rgb(value))
            self.set(obj, "input_min", self.bind_float(from_min))
            self.set(obj, "input_max", self.bind_float(from_max))
            self.set(obj, "output_min", self.bind_float(to_min))
            self.set(obj, "output_max", self.bind_float(to_max))
            self.set(obj, "clamp", False)
            result = self.map_value(obj, True)
            if node["clamp"]:
                largest = self.op(OP_MAXIMUM, to_min, to_max)
                smallest = self.op(OP_MINIMUM, to_min, to_max)
                result = self.op(OP_MINIMUM, self.op(OP_MAXIMUM, result, smallest), largest)
            return result

        a = from_min.x
        b = from_max.x
        c = to_min.x
        d = to_max.x
        if a == b:
            return constant(0.0)
        # The position in the range.
        t = self.affine(value, F(1.0) / (b - a), -a / (b - a))
        if type == "stepped":
            steps = self.input_constant(node, "steps", 4.0)
            if steps > 0.0:
                t = scaled(self.op(OP_FLOOR, scaled(t, steps + F(1.0))), F(1.0) / steps)
        elif type == "smoothstep":
            t = self.function_ramp(t, lambda x: x * x * (F(3.0) - F(2.0) * x))
        elif type == "smootherstep":
            t = self.function_ramp(
                t, lambda x: x * x * x * (x * (x * F(6.0) - F(15.0)) + F(10.0)))
        result = self.affine(t, d - c, c)
        if node["clamp"] and type == "linear":
            result = self.clamp_value(result, fmin(c, d), fmax(c, d))
        return result

    def safe_divide_value(self, a, b):
        """a / b as Cycles divides: zero when b is."""
        if b.is_constant:
            inverse = tuple(F(1.0) / channel if channel != 0.0 else F(0.0)
                            for channel in b.scale)
            return self.multiply(a, constant3(inverse, b.scalar))._replace(
                scalar=a.scalar and b.scalar)
        # The OpMap divides by at least a small positive number: a b / b^2
        square = self.multiply(b, b)
        return self.op(OP_DIVIDE, self.multiply(a, b), square)

    def power_value(self, node, a, b):
        """a^b as Cycles has it: also for a negative a when b is a whole number, zero otherwise.
        The OpMap makes the base positive.
        """
        zero = constant3(ZERO3)
        if a.is_constant and b.is_constant:
            result = []
            for base, exponent in zip(a.scale, b.scale):
                power = F(0.0)
                if not (base < 0.0 and exponent != ffloor(exponent)):
                    power = fpow(base, exponent)
                if not abs(power) < float("inf"):
                    power = F(0.0)
                result.append(power)
            return constant3(tuple(result), a.scalar and b.scalar)
        if a.is_constant and reduce_min(a.scale) > 0.0:
            return self.op(OP_POWER, a, b)
        if b.is_constant and is_uniform(b.scale):
            exponent = b.x
            whole = exponent == ffloor(exponent)
            odd = whole and ffmod(abs(exponent), F(2.0)) == 1.0
            if whole and not odd:
                return self.op(OP_POWER, self.op(OP_ABS, a), b)
            positive = self.op(OP_GREATER_THAN, a, zero)
            if odd:
                # |a|^b with the sign of a
                sign = self.subtract(positive, self.op(OP_LESS_THAN, a, zero))
                return self.multiply(self.op(OP_POWER, self.op(OP_ABS, a), b), sign)
            if exponent > 0.0:
                # A small positive base gives next to nothing already.
                return self.op(OP_POWER, a, b)
            return self.multiply(self.op(OP_POWER, a, b), positive)
        self.note_node(node, "a power with an exponent which is not constant is zero for a "
                             "negative base")
        positive = self.op(OP_GREATER_THAN, a, zero)
        return self.multiply(self.op(OP_POWER, a, b), positive)

    def arctan2(self, y, x):
        """atan2(y, x) = sign(y) acos(x / sqrt(x^2 + y^2))"""
        y2 = self.multiply(y, y)
        x2 = self.multiply(x, x)
        length = self.op(OP_POWER, self.add(x2, y2), constant(0.5))
        angle = self.op(OP_ACOS, self.op(OP_DIVIDE, x, length))
        sign = self.affine(self.op(OP_GREATER_EQUAL, y, constant(0.0)), 2.0, -1.0)
        return as_scalar(self.multiply(angle, sign))

    def logarithm(self, a):
        """The natural logarithm, which the OpMap does not have: n (x^(1/n) - 1) for a large n,
        zero for what is not positive.
        """
        if a.is_constant:
            return constant(flog(a.x) if a.x > 0.0 else 0.0)
        n = 1024.0
        root = self.op(OP_POWER, a, constant(1.0 / n))
        positive = self.op(OP_GREATER_THAN, a, constant(0.0))
        return self.multiply(self.affine(root, n, -n), positive)

    def floored_modulo(self, a, b):
        """a - floor(a / b) * b"""
        return self.subtract(
            a, self.multiply(self.op(OP_FLOOR, self.safe_divide_value(a, b)), b))

    def wrap(self, a, b, c):
        # value, max, min
        span = self.subtract(b, c)
        turns = self.op(OP_FLOOR, self.safe_divide_value(self.subtract(a, c), span))
        return self.subtract(a, self.multiply(span, turns))

    def sign_of(self, a, zero):
        negative = self.op(OP_LESS_THAN, a, zero)
        return self.subtract(self.op(OP_GREATER_THAN, a, zero), negative)

    def tangent_of(self, a):
        cosine = self.op(OP_COSINE, a)
        return self.safe_divide_value(self.op(OP_SINE, a), cosine)

    def math_value(self, node, output):
        a = self.input_float(node, "value1")
        b = self.input_float(node, "value2")
        c = self.input_float(node, "value3")
        type = node["math_type"]

        if type in _MATH_UNARY:
            result = self.op(_MATH_UNARY[type], a)
        elif type in _MATH_BINARY:
            result = self.op(_MATH_BINARY[type], a, b)
        elif type == "add":
            result = self.add(a, b)
        elif type == "subtract":
            result = self.subtract(a, b)
        elif type == "multiply":
            result = self.multiply(a, b)
        elif type == "divide":
            result = self.safe_divide_value(a, b)
        elif type == "tangent":
            result = self.tangent_of(a)
        elif type == "arctan2":
            result = self.arctan2(a, b)
        elif type == "arcsine":
            result = self.affine(self.op(OP_ACOS, a), -1.0, M_PI_2_F)
        elif type == "arctangent":
            # atan(x) = asin(x / sqrt(1 + x^2))
            length = self.op(OP_POWER, self.add(self.multiply(a, a), constant(1.0)),
                             constant(0.5))
            result = self.affine(self.op(OP_ACOS, self.op(OP_DIVIDE, a, length)), -1.0, M_PI_2_F)
        elif type == "power":
            result = self.power_value(node, a, b)
        elif type == "logarithm":
            # log(a) / log(b), zero unless both are positive.
            log_b = self.logarithm(b)
            result = self.safe_divide_value(self.logarithm(a), log_b)
        elif type == "smoothmin":
            self.note_node(node, "the smooth minimum is the plain minimum")
            result = self.op(OP_MINIMUM, a, b)
        elif type == "smoothmax":
            self.note_node(node, "the smooth maximum is the plain maximum")
            result = self.op(OP_MAXIMUM, a, b)
        elif type == "modulo":
            result = self.op(OP_MODULO, a, self.op(OP_ABS, b))
        elif type == "floored_modulo":
            result = self.floored_modulo(a, b)
        elif type == "trunc":
            result = self.subtract(a, self.op(OP_MODULO, a, constant(1.0)))
        elif type == "sqrt":
            result = self.op(OP_POWER, a, constant(0.5))
        elif type == "inversesqrt":
            result = self.power_value(node, a, constant(-0.5))
        elif type == "sign":
            result = self.sign_of(a, constant(0.0))
        elif type == "exponent":
            result = self.op(OP_POWER, constant(2.718281828), a)
        elif type == "radians":
            result = scaled(a, M_PI_F / F(180.0))
        elif type == "degrees":
            result = scaled(a, F(180.0) / M_PI_F)
        elif type in {"sinh", "cosh", "tanh"}:
            e = constant(2.718281828)
            up = self.op(OP_POWER, e, a)
            down = self.op(OP_POWER, e, scaled(a, -1.0))
            if type == "sinh":
                result = scaled(self.subtract(up, down), 0.5)
            elif type == "cosh":
                result = scaled(self.add(up, down), 0.5)
            else:
                total = self.add(up, down)
                result = self.op(OP_DIVIDE, self.subtract(up, down), total)
        elif type == "snap":
            result = self.multiply(self.op(OP_FLOOR, self.safe_divide_value(a, b)), b)
        elif type == "wrap":
            result = self.wrap(a, b, c)
        elif type == "pingpong":
            # fabs(fract((a - b) / (b * 2)) * b * 2 - b)
            twice = scaled(b, 2.0)
            turns = self.op(OP_FRACTION, self.safe_divide_value(self.subtract(a, b), twice))
            result = self.op(OP_ABS, self.subtract(self.multiply(turns, twice), b))
        elif type == "compare":
            epsilon = self.op(OP_MAXIMUM, c, constant(1e-5))
            result = self.op(OP_LESS_EQUAL, self.op(OP_ABS, self.subtract(a, b)), epsilon)
        elif type == "multiply_add":
            result = self.add(self.multiply(a, b), c)
        else:
            self.note_node(node, "an operation without a counterpart, its first value is used "
                                 "unchanged")
            result = a
        result = as_scalar(result)
        if node["use_clamp"]:
            result = self.clamp_value(result, 0.0, 1.0)
        return result

    def vector_math_value(self, node, output):
        type = node["math_type"]
        a = not_scalar(self.input_value(node, "vector1"))
        b = not_scalar(self.input_value(node, "vector2"))

        # What does not depend on the space the vectors are in.
        render_space = False
        if type in {"add", "subtract", "cross_product", "project", "reflect", "dot_product",
                    "distance"}:
            a, b, render_space = self.same_space(a, b)
        elif type in {"length", "scale", "normalize"}:
            render_space = a.render_space
        else:
            a = self.to_world(a)
            b = self.to_world(b)

        zero = constant3(ZERO3)
        vector = zero
        value = constant(0.0)
        if type in _VECTOR_UNARY:
            vector = self.op(_VECTOR_UNARY[type], a)
        elif type in _VECTOR_BINARY:
            vector = self.op(_VECTOR_BINARY[type], a, b)
        elif type == "add":
            vector = self.add(a, b)
        elif type == "subtract":
            vector = self.subtract(a, b)
        elif type == "multiply":
            vector = self.multiply(a, b)
        elif type == "divide":
            vector = self.safe_divide_value(a, b)
        elif type == "project":
            square = self.op(OP_DOT, b, b)
            vector = self.multiply(b, self.op(OP_DIVIDE, self.op(OP_DOT, a, b), square))
        elif type == "reflect":
            normal = self.op(OP_NORMALIZE, b)
            vector = self.subtract(
                a, scaled(self.multiply(normal, self.op(OP_DOT, a, normal)), 2.0))
        elif type == "dot_product":
            value = self.op(OP_DOT, a, b)
        elif type == "distance":
            value = self.op(OP_LENGTH, self.subtract(a, b))
        elif type == "length":
            value = self.op(OP_LENGTH, a)
        elif type == "scale":
            vector = self.multiply(a, self.input_float(node, "scale"))
        elif type == "snap":
            vector = self.multiply(self.op(OP_FLOOR, self.safe_divide_value(a, b)), b)
        elif type == "modulo":
            vector = self.op(OP_MODULO, a, self.op(OP_ABS, b))
        elif type == "wrap":
            vector = self.wrap(a, b, self.to_world(self.input_value(node, "vector3")))
        elif type == "tangent":
            vector = self.tangent_of(a)
        elif type == "power":
            vector = self.power_value(node, a, b)
        elif type == "sign":
            vector = self.sign_of(a, zero)
        elif type == "multiply_add":
            c = self.to_world(self.input_value(node, "vector3"))
            vector = self.add(self.multiply(a, b), c)
        else:
            self.note_node(node, "an operation without a counterpart, its first vector is used "
                                 "unchanged")
            vector = a
        if output.name == "value":
            return as_scalar(value)
        return vector._replace(scalar=False,
                               render_space=render_space and not vector.is_constant)

    def mix_hsv(self, blend_type, base, other, factor):
        """The HSV of `base` with channels taken from `other`, weighted by `factor`."""
        hsv_base = self.rgb_to_hsv_value(base)
        hsv_other = self.rgb_to_hsv_value(other)
        h1 = self.to_float(hsv_base, CHANNEL_R)
        s1 = self.to_float(hsv_base, CHANNEL_G)
        v1 = self.to_float(hsv_base, CHANNEL_B)
        h2 = self.to_float(hsv_other, CHANNEL_R)
        s2 = self.to_float(hsv_other, CHANNEL_G)
        v2 = self.to_float(hsv_other, CHANNEL_B)
        if blend_type == "value":
            return self.hsv_to_rgb_value(self.combine(h1, s1, self.blend(v1, v2, factor)))
        if blend_type == "saturation":
            return self.hsv_to_rgb_value(self.combine(h1, self.blend(s1, s2, factor), v1))
        if blend_type == "hue":
            return self.blend(base, self.hsv_to_rgb_value(self.combine(h2, s1, v1)), factor)
        return self.blend(base, self.hsv_to_rgb_value(self.combine(h2, s2, v1)), factor)

    def mix_value(self, node, output):
        node_type = node.type.name
        legacy = node_type == "mix"
        a = self.input_value(node, "color1" if legacy else "a")
        b = self.input_value(node, "color2" if legacy else "b")
        factor = self.input_value(node, "fac")
        non_uniform = node_type == "mix_vector_non_uniform"
        if not non_uniform and not factor.scalar:
            factor = self.to_float(self.to_world(factor), CHANNEL_AVERAGE)

        blend_type = "mix"
        clamp_result = False
        if node_type == "mix_color":
            blend_type = node["blend_type"]
            clamp_result = node["use_clamp_result"]
        elif legacy:
            blend_type = node["mix_type"]
            clamp_result = node["use_clamp"]

        if blend_type != "mix":
            a = self.to_world(a)
            b = self.to_world(b)
        elif a.render_space != b.render_space:
            a, b, _ = self.same_space(a, b)

        if non_uniform and not factor.scalar:
            # A factor for each component: a + (b - a) * factor
            clamped = self.clamp_value(factor, 0.0, 1.0)
            return not_scalar(self.add(a, self.multiply(self.subtract(b, a), clamped)))

        one = constant3(ONE3)
        # Most of these are lerp(a, f(a, b), factor) in Cycles.
        if blend_type == "mix":
            result = self.blend(a, b, factor)
        elif blend_type == "add":
            if factor.is_constant:
                result = self.add(a, self.multiply(b, self.clamp_value(factor, 0.0, 1.0)))
            else:
                result = self.blend(a, self.add(a, b), factor)
        elif blend_type == "subtract":
            if factor.is_constant:
                result = self.subtract(a, self.multiply(b, self.clamp_value(factor, 0.0, 1.0)))
            else:
                result = self.blend(a, self.subtract(a, b), factor)
        elif blend_type == "multiply":
            result = self.blend(a, self.multiply(a, b), factor)
        elif blend_type == "screen":
            result = self.blend(a, self.op(OP_SCREEN, a, b), factor)
        elif blend_type == "overlay":
            result = self.blend(a, self.op(OP_OVERLAY, b, a), factor)
        elif blend_type == "divide":
            result = self.blend(a, self.op(OP_DIVIDE, a, b), factor)
        elif blend_type == "difference":
            result = self.blend(a, self.op(OP_ABS, self.subtract(a, b)), factor)
        elif blend_type == "exclusion":
            product = scaled(self.multiply(a, b), 2.0)
            total = self.add(a, b)
            result = self.op(OP_MAXIMUM, self.blend(a, self.subtract(total, product), factor),
                             constant3(ZERO3))
        elif blend_type == "darken":
            result = self.blend(a, self.op(OP_MINIMUM, a, b), factor)
        elif blend_type == "lighten":
            result = self.blend(a, self.op(OP_MAXIMUM, a, b), factor)
        elif blend_type == "dodge":
            # a / (1 - factor * b), at most 1
            weighted = b
            if not is_constant(factor, 1.0):
                weighted = self.multiply(b, self.clamp_value(factor, 0.0, 1.0))
            result = self.op(OP_MINIMUM, self.op(OP_DIVIDE, a, self.invert(weighted)), one)
        elif blend_type == "burn":
            # 1 - (1 - a) / (1 - factor + factor * b), in 0..1
            divisor = self.blend(one, b, factor)
            result = self.clamp_value(
                self.invert(self.op(OP_DIVIDE, self.invert(a), divisor)), 0.0, 1.0)
        elif blend_type == "soft_light":
            screen = self.op(OP_SCREEN, a, b)
            bright = self.multiply(a, screen)
            dark = self.multiply(self.multiply(self.invert(a), b), a)
            result = self.blend(a, self.add(dark, bright), factor)
        elif blend_type == "linear_light":
            clamped = self.clamp_value(factor, 0.0, 1.0)
            result = self.add(a, self.multiply(self.affine(b, 2.0, -1.0), clamped))
        elif blend_type in {"hue", "saturation", "value", "color"}:
            result = self.mix_hsv(blend_type, a, b, factor)
        else:
            self.note_node(node, "a blend type without a counterpart, the plain mix is used")
            result = self.blend(a, b, factor)
        if node_type == "mix_float":
            result = as_scalar(result)
        elif blend_type != "mix":
            result = not_scalar(result)
        if clamp_result:
            render_space = result.render_space
            result = self.clamp_value(result, 0.0, 1.0)._replace(render_space=render_space)
        return result
