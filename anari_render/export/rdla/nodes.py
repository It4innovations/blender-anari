# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Value nodes: inputs, geometry, colors, ramps and vectors."""

from __future__ import annotations

import numpy as np

from ...graph import ir
from .float3 import (
    F, ONE3, ZERO3, TextureMapping, add3, dot3, fclamp, ffmod, float3, fmax, hsv_to_rgb,
    is_uniform, is_zero, luminance, max3, number, rgb, rgb_to_hsv)
from .values import (
    CHANNEL_AVERAGE, CHANNEL_B, CHANNEL_G, CHANNEL_LUMINANCE, CHANNEL_R, OP_ABS, OP_DOT,
    OP_FRACTION, OP_LENGTH, OP_MAXIMUM, OP_NORMALIZE, OP_POWER, RAMP_MAX_POINTS, RAY_CAMERA,
    RAY_DIFFUSE, RAY_GLOSSY, RAY_SHADOW, RAY_SINGULAR, SPACE_CAMERA, SPACE_INSTANCE,
    SPACE_OBJECT, SPACE_RENDER, SPACE_SCREEN, SPACE_WORLD, TRANSFORM_NORMAL, TRANSFORM_POINT,
    TRANSFORM_VECTOR, ValueWriter, color_table, constant, constant3, grey_table, is_constant,
    not_scalar, scaled, scaled3)


def find_input(node, name):
    """The linkable input by its socket name."""
    return node.inputs.get(name)


def is_linked(node, name):
    sock = node.inputs.get(name)
    return sock is not None and sock.link is not None


def fresnel_dielectric(cosine, eta):
    """Array of the reflectances for an array of cosines."""
    c = np.abs(cosine)
    # In the order the compiler evaluates them (/fp:fast).
    g = eta * eta + c * c - F(1.0)
    total = g <= 0.0
    g = np.sqrt(np.where(total, F(1.0), g))
    a = (g - c) / (g + c)
    b = (c * (g + c) - F(1.0)) / (c * (g - c) + F(1.0))
    return np.where(total, F(1.0), (F(1.0) + b * b) * F(0.5) * a * a)


class NodeWriter(ValueWriter):

    # Inputs.

    @staticmethod
    def socket_value(node, socket):
        value = node.values[socket.name]
        if socket.type in {"float", "int"}:
            return constant(value)
        if socket.type == "boolean":
            return constant(1.0 if value else 0.0)
        if socket.type in {"color", "vector", "point", "normal"}:
            return constant3(float3(*value))
        return constant(0.0)

    def input_socket_value(self, sock):
        if sock.link is not None:
            return self.output_value(sock.link)
        return self.socket_value(sock.parent, sock.socket)

    def input_value(self, node, name):
        sock = find_input(node, name)
        if sock is None:
            return constant(0.0)
        return self.input_socket_value(sock)

    def input_float(self, node, name):
        """The same as a float value."""
        value = self.input_value(node, name)
        return value if value.scalar else self.to_float(self.to_world(value), CHANNEL_AVERAGE)

    def input_constant(self, node, name, fallback=0.0):
        """The value of an input which has to be a constant here."""
        fallback = F(fallback)
        sock = find_input(node, name)
        if sock is None:
            return fallback
        if sock.link is None and sock.type == "float":
            return F(node.values[name])
        value = self.input_value(node, name)
        if value.is_constant:
            return value.x if value.scalar else luminance(value.scale)
        self.note_node(node, "the input '" + name + "' is not a constant, its default " +
                       number(fallback) + " is used")
        return fallback

    def input_constant3(self, node, name, fallback):
        sock = find_input(node, name)
        if sock is None:
            return fallback
        value = self.input_value(node, name)
        if value.is_constant:
            return value.scale
        self.note_node(node, "the input '" + name +
                       "' is not a constant, its default is used")
        return fallback

    def texture_vector(self, node, mapping):
        """The texture coordinates of a texture node, with its own mapping."""
        sock = find_input(node, "vector")
        value = constant3(ZERO3)
        if sock is not None:
            if sock.link is not None:
                value = self.to_world(self.output_value(sock.link))
            elif sock.socket.flags & ir.LINK_TEXTURE_UV:
                value = self.uv_value()
            elif sock.socket.flags & ir.LINK_TEXTURE_GENERATED:
                value = self.generated_value()
        if not mapping.skip():
            value = self.transformed(value, mapping.compute_transform())
        return value

    def transformed(self, value, matrix):
        """matrix * value"""
        rows = [row[:3] for row in matrix]
        offset = (matrix[0][3], matrix[1][3], matrix[2][3])
        if value.is_constant:
            return constant3(add3(tuple(dot3(row, value.scale) for row in rows), offset))
        diagonal = (rows[0][1] == 0.0 and rows[0][2] == 0.0 and rows[1][0] == 0.0 and
                    rows[1][2] == 0.0 and rows[2][0] == 0.0 and rows[2][1] == 0.0)
        if diagonal:
            result = not_scalar(scaled3(value, (rows[0][0], rows[1][1], rows[2][2])))
        else:
            channels = [constant(0.0) if is_zero(row) else self.op(OP_DOT, value, constant3(row))
                        for row in rows]
            result = self.combine(*channels)
        planar = bool((value.planar or is_zero(rows[2])) and offset[2] == 0.0)
        result = result._replace(planar=planar)
        if not is_zero(offset):
            result = self.add(result, constant3(offset))._replace(planar=planar)
        return result

    # Values.

    def depends_on_ray(self, node):
        """Whether what the node computes depends on the kind of ray, by a Light Path node."""
        result = self.ray_dependent.get(node)
        if result is not None:
            return result
        # For a graph with a cycle.
        self.ray_dependent[node] = False
        result = node.type.name == "light_path"
        for sock in node.inputs.values():
            if not result and sock.link is not None:
                result = self.depends_on_ray(sock.link.parent)
        self.ray_dependent[node] = result
        return result

    def ray_of(self, node):
        """The kind of ray a result of the node is kept for: the current one where it matters."""
        return self.ray_type if self.depends_on_ray(node) else RAY_CAMERA

    def output_value(self, output):
        key = (output, self.ray_of(output.parent))
        value = self.values.get(key)
        if value is not None:
            return value
        # A graph with a cycle is not valid, but must not hang the export.
        if output in self.visiting:
            return constant(0.0)
        self.visiting.add(output)
        value = self.evaluate_output(output)
        self.visiting.discard(output)
        self.values[key] = value
        return value

    def fallback_value(self, node, output, reason="no counterpart in MoonRay"):
        """A node without a counterpart: the input it mostly passes on, or a constant."""
        for name in ("color", "value", "vector", "color1", "a"):
            sock = find_input(node, name)
            if sock is not None and sock.type != "closure":
                self.note_node(node, reason + ", its input '" + name + "' is used unchanged")
                return self.input_value(node, name)
        self.note_node(node, reason + ", the output '" + output.name + "' is a constant")
        if output.type in {"float", "int"}:
            return constant(0.5)
        return constant3(float3(0.5 if output.type == "color" else 0.0))

    def convert_value(self, node, output):
        sock = next(iter(node.inputs.values()))
        value = self.input_socket_value(sock)
        from_float = sock.type in {"float", "int"}
        to_float = output.type in {"float", "int"}
        if to_float and sock.type == "color":
            return self.to_float(self.to_world(value), CHANNEL_LUMINANCE)
        if to_float and not from_float:
            return self.to_float(self.to_world(value), CHANNEL_AVERAGE)
        if not to_float and from_float:
            # A float value is grey here already, but no longer one float.
            value = value._replace(scalar=value.scalar and is_uniform(value.scale))
        return value

    def evaluate_output(self, output):
        node = output.parent
        if node.is_a("autoconvert"):
            return self.convert_value(node, output)
        method = _EVALUATORS.get(node.type.name)
        if method is None:
            return self.fallback_value(node, output)
        return getattr(self, method)(node, output)

    # Constants.

    def constant_color_value(self, node, output):
        return constant3(float3(*node["value"]))

    def constant_float_value(self, node, output):
        return constant(node["value"])

    # Geometry.

    def tangent_value(self):
        def evaluate():
            dpds = self.state_value(5)._replace(render_space=True)
            return self.to_world(self.op(OP_NORMALIZE, dpds)._replace(render_space=True))

        return self.cached("tangent", evaluate)

    def attribute_value(self, node, output):
        is_color = node.type.name == "vertex_color"
        name = node["layer_name"] if is_color else node["attribute"]
        alpha = output.name == "alpha"
        if not name and is_color:
            # The default color attribute is the vertex color of the ANARI geometry.
            if alpha:
                return self.cached("color alpha", lambda: self.primitive_attribute(
                    "anari_color_alpha", 0, ONE3))
            value = self.cached("Cd", lambda: self.primitive_attribute("Cd", 3, ONE3))
        elif not name or ord(name[0]) < 0x20:
            # Attributes of the object, the instancer or the view layer.
            self.note_node(node, "the attribute '" + name + "' is not exported, it is zero")
            return constant(1.0) if alpha else constant3(ZERO3)
        else:
            value = self.slot_value(name)
            if value is None:
                self.note_node(node, "no attribute slot is left for '" + name + "', it is zero")
                return constant(1.0) if alpha else constant3(ZERO3)
            if alpha:
                self.note_node(node, "the alpha of the attribute '" + name +
                               "' is not exported, it is 1")
                return constant(1.0)
        return self.to_float(value, CHANNEL_AVERAGE) if output.name == "fac" else value

    def uv_map_value(self, node, output):
        if node["from_dupli"]:
            self.note_node(node, "the coordinates of the instancer are not exported, the UV map "
                                 "is used")
            return self.uv_value()
        value = self.slot_value(node["attribute"]) if node["attribute"] else None
        if value is None:
            return self.uv_value()
        return value._replace(planar=True)

    def texture_coordinate_value(self, node, output):
        name = output.name
        if node["from_dupli"]:
            self.note_node(node, "the coordinates of the instancer are not exported, those of "
                                 "the object are used")
        if name == "UV":
            return self.uv_value()
        if name == "generated":
            return self.generated_value()
        if name == "object":
            if node["use_transform"]:
                self.note_node(node, "the coordinates of another object are not exported, those "
                                     "of the object itself are used")
            return self.object_position()
        if name == "normal":
            return self.object_normal()
        if name == "camera":
            return self.camera_position()
        if name == "window":
            self.note_node(node, "window coordinates are approximate")
            half = float3(0.5, 0.5, 0.0)
            return self.cached("P window", lambda: self.affine3(
                self.transform_space(self.render_position(), TRANSFORM_POINT, SPACE_RENDER,
                                     SPACE_SCREEN),
                half, half))
        if name == "reflection":
            # 2 (N . I) N - I
            def evaluate():
                normal = self.render_normal()
                incoming = self.render_incoming()
                projected = self.multiply(self.op(OP_DOT, normal, incoming), normal)
                reflection = self.subtract(scaled(projected, 2.0), incoming)
                return self.to_world(reflection._replace(render_space=True))

            return self.cached("reflection", evaluate)
        return self.fallback_value(node, output)

    def geometry_value(self, node, output):
        name = output.name
        if name == "position":
            return self.world_position()
        if name == "normal":
            return self.render_normal()
        if name == "true_normal":
            return self.cached("Ng", lambda: self.state_value(4)._replace(render_space=True))
        if name == "incoming":
            return self.render_incoming()
        if name == "tangent":
            self.note_node(node, "the tangent is the one of the UV map")
            return self.tangent_value()
        if name == "backfacing":
            def evaluate():
                obj = self.new_object("TwoSidedMap")
                self.set(obj, "front_color", rgb(ZERO3))
                self.set(obj, "back_color", rgb(ONE3))
                return self.map_value(obj, True)

            return self.cached("backfacing", evaluate)
        if name in {"pointiness", "random_per_island"}:
            # Values Cycles computes for the mesh, exported as an attribute.
            value = self.slot_value(name)
            if value is not None:
                return self.to_float(value, CHANNEL_R)
            self.note_node(node, "no attribute slot is left for '" + name + "', it is 0.5")
            return constant(0.5)
        return self.fallback_value(node, output)

    def hair_info_value(self, node, output):
        """What the MoonRay device computes for every curve geometry: where along its curve a
        point is, a random number and the length of the curve. On a mesh they are not there, and
        the values are the ones Cycles has for what is not a strand.
        """
        entry = {
            "is_strand": ("is curve", "anari_is_curve"),
            "intercept": ("curve intercept", "anari_curve_intercept"),
            "size": ("curve length", "anari_curve_length"),
            "index": ("curve random", "anari_curve_random"),
        }.get(output.name)
        if entry is None:
            return self.fallback_value(node, output)
        return self.cached(entry[0], lambda: self.primitive_attribute(entry[1], 0, ZERO3))

    def object_info_value(self, node, output):
        name = output.name
        if name == "location":
            return self.cached("object location", lambda: self.transform_space(
                self.transform_space(constant3(ZERO3), TRANSFORM_POINT, SPACE_OBJECT,
                                     SPACE_WORLD),
                TRANSFORM_POINT, SPACE_INSTANCE, SPACE_WORLD))
        if name == "color":
            return self.cached("object color", lambda: self.primitive_attribute(
                "anari_object_color", 3, ONE3))
        if name == "random":
            return self.cached("object random", lambda: self.primitive_attribute(
                "anari_object_random", 0, ZERO3))
        if name == "object_index":
            return self.cached("object index", lambda: self.primitive_attribute(
                "anari_object_index", 0, ZERO3))
        if name == "material_index":
            return constant(getattr(self.shader, "pass_id", 0))
        if name == "alpha":
            self.note_node(node, "the alpha of the object color is not exported, it is 1")
            return constant(1.0)
        return self.fallback_value(node, output)

    def light_path_value(self, node, output):
        """A map of MoonRay does not know the kind of ray. The material is written once for each
        kind MoonRay can switch materials by, see root_material(), with the value of that kind
        here.
        """
        name = output.name
        ray = self.ray_type
        if name == "ray_length":
            self.note_node(node, "the ray length is the distance to the camera for every kind "
                                 "of ray")
            return self.cached("ray length",
                               lambda: self.op(OP_LENGTH, self.camera_position()))
        if name == "is_camera_ray":
            return constant(1.0 if ray == RAY_CAMERA else 0.0)
        if name == "is_shadow_ray":
            return constant(1.0 if ray == RAY_SHADOW else 0.0)
        if name in {"is_diffuse_ray", "diffuse_depth"}:
            return constant(1.0 if ray == RAY_DIFFUSE else 0.0)
        if name in {"is_glossy_ray", "glossy_depth"}:
            return constant(1.0 if ray in {RAY_GLOSSY, RAY_SINGULAR} else 0.0)
        if name == "is_singular_ray":
            return constant(1.0 if ray == RAY_SINGULAR else 0.0)
        if name == "is_reflection_ray":
            self.note_node(node, "reflection and transmission rays are not told apart, both are "
                                 "reflection rays")
            return constant(1.0 if ray in {RAY_DIFFUSE, RAY_GLOSSY, RAY_SINGULAR} else 0.0)
        if name == "ray_depth":
            self.note_node(node, "the ray depth is 0 for camera rays and 1 for all others")
            return constant(0.0 if ray == RAY_CAMERA else 1.0)
        self.note_node(node, "the output '" + name + "' has no counterpart, it is 0")
        return constant(0.0)

    def camera_value(self, node, output):
        if output.name == "view_vector":
            return self.op(OP_NORMALIZE, self.camera_position())
        if output.name == "view_z_depth":
            return self.to_float(self.camera_position(), CHANNEL_B)
        if output.name == "view_distance":
            return self.op(OP_LENGTH, self.camera_position())
        return self.fallback_value(node, output)

    def facing_cosine(self, node):
        """The cosine between the viewing direction and the normal input of the node."""
        normal = (self.input_value(node, "normal") if is_linked(node, "normal")
                  else self.render_normal())
        incoming = self.render_incoming()
        normal, incoming, _ = self.same_space(normal, incoming)
        return self.op(OP_ABS, self.op(OP_DOT, normal, incoming))

    def fresnel_value(self, node, output):
        """The Fresnel reflectance of a dielectric, a function of the cosine: a ramp. The inside
        of the surface (back faces) is not told apart.
        """
        eta = fmax(self.input_constant(node, "IOR", 1.5), F(1e-5))
        return self.function_ramp(self.facing_cosine(node),
                                  lambda cosine: fresnel_dielectric(cosine, eta))

    def layer_weight_value(self, node, output):
        blend = self.input_constant(node, "blend", 0.5)
        if output.name == "fresnel":
            eta = F(1.0) / fmax(F(1.0) - blend, F(1e-5))
            return self.function_ramp(self.facing_cosine(node),
                                      lambda cosine: fresnel_dielectric(cosine, eta))
        cosine = self.facing_cosine(node)
        if blend == 0.5:
            return self.invert(cosine)
        exponent = fclamp(blend, F(0.0), F(1.0) - F(1e-5))
        exponent = F(2.0) * exponent if exponent < 0.5 else F(0.5) / (F(1.0) - exponent)
        return self.invert(self.op(OP_POWER, cosine, constant(exponent)))

    # Colors.

    def rgb_to_bw_value(self, node, output):
        return self.to_float(self.input_value(node, "color"), CHANNEL_LUMINANCE)

    def invert_value(self, node, output):
        color = self.input_value(node, "color")
        fac = self.input_float(node, "fac")
        return self.blend(color, self.invert(color), fac)

    def gamma_value(self, node, output):
        # Cycles leaves what is not positive as it is, the OpMap makes it zero.
        gamma = self.input_float(node, "gamma")
        return not_scalar(self.op(OP_POWER, self.input_value(node, "color"), gamma))

    def rgb_to_hsv_value(self, color):
        if color.is_constant:
            return constant3(rgb_to_hsv(color.scale))
        obj = self.new_object("RgbToHsvMap")
        self.set(obj, "input", self.bind_rgb(color))
        return self.map_value(obj)

    def hsv_to_rgb_value(self, color):
        if color.is_constant:
            return constant3(hsv_to_rgb(color.scale))
        obj = self.new_object("HsvToRgbMap")
        self.set(obj, "input", self.bind_rgb(color))
        return self.map_value(obj)

    def separate_value(self, node, output):
        is_color = node.type.name == "separate_color"
        value = self.to_world(self.input_value(node, "color" if is_color else "vector"))
        if is_color and node["color_type"] != "rgb":
            if node["color_type"] == "hsl":
                self.note_node(node, "HSL has no counterpart, HSV is used")
            value = self.rgb_to_hsv_value(value)
        index = list(node.outputs.values()).index(output)
        return self.to_float(value, (CHANNEL_R, CHANNEL_G, CHANNEL_B)[min(index, 2)])

    def combine_value(self, node, output):
        channels = []
        for sock in list(node.inputs.values())[:3]:
            value = self.input_socket_value(sock)
            if not value.scalar:
                value = self.to_float(self.to_world(value), CHANNEL_AVERAGE)
            channels.append(value)
        result = self.combine(*channels)
        if node.type.name == "combine_color" and node["color_type"] != "rgb":
            if node["color_type"] == "hsl":
                self.note_node(node, "HSL has no counterpart, HSV is used")
            result = self.hsv_to_rgb_value(result)
        return result

    def hsv_value(self, node, output):
        color = self.input_value(node, "color")
        hue = self.input_float(node, "hue")
        saturation = self.input_float(node, "saturation")
        value = self.input_float(node, "value")
        fac = self.input_float(node, "fac")

        if (color.is_constant and hue.is_constant and saturation.is_constant and
                value.is_constant):
            h, s, v = rgb_to_hsv(color.scale)
            hsv = (ffmod(h + hue.x + F(0.5), F(1.0)),
                   fclamp(s * saturation.x, F(0.0), F(1.0)),
                   v * value.x)
            result = constant3(max3(hsv_to_rgb(hsv), ZERO3))
        elif is_constant(hue, 0.5) and is_constant(saturation, 1.0):
            # Only brighter or darker.
            result = not_scalar(self.multiply(color, value))
        elif not (saturation.is_constant and saturation.x <= 1.0):
            # The saturation is limited to 1, which the ColorCorrectHsvMap does not do.
            hsv = self.rgb_to_hsv_value(color)
            h = self.to_float(hsv, CHANNEL_R)
            if not is_constant(hue, 0.5):
                h = self.op(OP_FRACTION, self.add(self.add(h, hue), constant(0.5)))
            s = self.clamp_value(self.multiply(self.to_float(hsv, CHANNEL_G), saturation),
                                 0.0, 1.0)
            v = self.multiply(self.to_float(hsv, CHANNEL_B), value)
            result = self.hsv_to_rgb_value(self.combine(h, s, v))
        else:
            obj = self.new_object("ColorCorrectHsvMap")
            self.set(obj, "input", self.bind_rgb(color))
            # Degrees, and a hue of a half is no change.
            if hue.is_constant:
                shift = ffmod(hue.x + F(0.5), F(1.0))
                if shift != 0.0:
                    self.set(obj, "hue_shift", number(shift * F(360.0)))
            else:
                self.set(obj, "hue_shift", self.bind_float(self.affine(hue, 360.0, 180.0)))
            if not is_constant(saturation, 1.0):
                self.set(obj, "saturation_factor", self.bind_float(saturation))
            if not is_constant(value, 1.0):
                self.set(obj, "value_factor", self.bind_float(value))
            result = self.map_value(obj)
        return self.blend(color, result, fac)

    def bright_contrast_value(self, node, output):
        color = self.input_value(node, "color")
        bright = self.input_float(node, "bright")
        contrast = self.input_float(node, "contrast")
        if bright.is_constant and contrast.is_constant:
            result = self.affine(color, F(1.0) + contrast.x, bright.x - contrast.x * F(0.5))
        else:
            offset = self.subtract(bright, scaled(contrast, 0.5))
            factor = self.add(contrast, constant(1.0))
            result = self.add(self.multiply(color, factor), offset)
        return not_scalar(self.op(OP_MAXIMUM, result, constant3(ZERO3)))

    # Ramps and curves are lookup tables in Cycles.

    def ramp_value(self, node, output):
        alpha = output.name == "alpha"
        fac = self.input_float(node, "fac")
        table = grey_table(node["ramp_alpha"]) if alpha else color_table(node["ramp"])
        result, error = self.ramp_map(fac, table, node["interpolate"], 0.0, 1.0, alpha)
        if error > F(0.02):
            self.note_node(node, "the ramp is approximated with {:d} control points, off by up "
                                 "to {:.2f}".format(RAMP_MAX_POINTS, float(error)))
        return result

    def curve_channel(self, node, input, table, min_x, max_x):
        min_x = F(min_x)
        max_x = F(max_x)
        # The curve which changes nothing needs no map.
        if min_x <= 0.0 and max_x >= 1.0:
            size = len(table)
            x = (min_x + (max_x - min_x) * np.arange(size).astype(np.float32) /
                 F(max(size - 1, 1)))
            if (np.abs(table[:, 0] - x) < F(1e-3)).all():
                return input
        result, error = self.ramp_map(input, table, True, min_x, max_x, True)
        if error > F(0.02):
            self.note_node(node, "a curve is approximated with {:d} control points, off by up "
                                 "to {:.2f}".format(RAMP_MAX_POINTS, float(error)))
        return result

    def curves_value(self, node, output):
        value = self.to_world(self.input_value(node, "value"))
        fac = self.input_float(node, "fac")
        curves = color_table(node["curves"])
        channels = [
            self.curve_channel(node, self.to_float(value, CHANNEL_R + c),
                               grey_table(curves[:, c]), node["min_x"], node["max_x"])
            for c in range(3)]
        return self.blend(value, self.combine(*channels), fac)

    def float_curve_value(self, node, output):
        value = self.input_float(node, "value")
        table = grey_table(node["curve"])
        result = self.curve_channel(node, value, table, node["min_x"], node["max_x"])
        return self.blend(value, result, self.input_float(node, "fac"))

    # Vectors.

    def mapping_value(self, node, output):
        vector = self.to_world(self.input_value(node, "vector"))
        mapping = TextureMapping()
        mapping.type = node["mapping_type"]
        mapping.rotation = self.input_constant3(node, "rotation", ZERO3)
        mapping.scale = self.input_constant3(node, "scale", ONE3)

        # A location which is not constant is added or subtracted with a map.
        location = constant3(ZERO3)
        if mapping.type in {"point", "texture"}:
            location = self.to_world(self.input_value(node, "location"))
        if location.is_constant:
            mapping.translation = location.scale
        elif mapping.type == "texture":
            vector = self.subtract(vector, location)

        result = self.transformed(vector, mapping.compute_transform())
        if not location.is_constant and mapping.type == "point":
            result = self.add(result, location)
        if mapping.type == "normal":
            result = self.op(OP_NORMALIZE, result)
        return result

    def vector_transform_value(self, node, output):
        value = self.to_world(self.input_value(node, "vector"))
        from_space = node["convert_from"]
        to_space = node["convert_to"]
        if from_space == to_space:
            return value
        type = {"point": TRANSFORM_POINT,
                "normal": TRANSFORM_NORMAL}.get(node["transform_type"], TRANSFORM_VECTOR)
        flip_z = float3(1.0, 1.0, -1.0)

        # To world space first.
        if from_space == "object":
            value = self.transform_space(
                self.transform_space(value, type, SPACE_OBJECT, SPACE_WORLD),
                type, SPACE_INSTANCE, SPACE_WORLD)
        elif from_space == "camera":
            value = self.transform_space(scaled3(value, flip_z), type, SPACE_CAMERA, SPACE_WORLD)
        if to_space == "object":
            value = self.transform_space(
                self.transform_space(value, type, SPACE_WORLD, SPACE_OBJECT),
                type, SPACE_WORLD, SPACE_INSTANCE)
        elif to_space == "camera":
            value = scaled3(self.transform_space(value, type, SPACE_WORLD, SPACE_CAMERA), flip_z)
        return value

    def normal_value(self, node, output):
        direction = float3(*node["direction"])
        if output.name == "dot":
            return self.op(OP_DOT, self.to_world(self.input_value(node, "normal")),
                           constant3(direction))
        return constant3(direction)

    def ambient_occlusion_value(self, node, output):
        self.note_node(node, "there is no ambient occlusion in a MoonRay shader, nothing is "
                             "occluded")
        return constant(1.0) if output.name == "ao" else self.input_value(node, "color")

    def normal_map_value(self, node, output):
        # The normal map these are for a BSDF, see normal_of(), read back as a vector.
        normal, _ = self.normal_of(output, False)
        if not normal:
            return self.render_normal()
        obj = self.new_object("NormalToRgbMap")
        self.set(obj, "input", normal)
        return self.map_value(obj)._replace(render_space=True)

    def bevel_value(self, node, output):
        self.note_node(node, "no counterpart in MoonRay, the normal or tangent of the surface is "
                             "used")
        return self.tangent_value() if node.type.name == "tangent" else self.render_normal()

    def light_falloff_value(self, node, output):
        return self.input_float(node, "strength")

    def wireframe_value(self, node, output):
        self.note_node(node, "no counterpart in MoonRay, no wire is drawn")
        return constant(0.0)


# Methods of the writer by the type of the node.
_EVALUATORS = {
    # Constants.
    "color": "constant_color_value",
    "value": "constant_float_value",
    # Textures.
    "image_texture": "image_texture_value",
    "checker_texture": "checker_value",
    "noise_texture": "noise_value",
    "voronoi_texture": "voronoi_value",
    "white_noise_texture": "white_noise_value",
    "gradient_texture": "gradient_value",
    "wave_texture": "wave_value",
    "magic_texture": "procedural_fallback",
    "brick_texture": "procedural_fallback",
    "sky_texture": "sky_value",
    # Geometry.
    "attribute": "attribute_value",
    "vertex_color": "attribute_value",
    "uvmap": "uv_map_value",
    "texture_coordinate": "texture_coordinate_value",
    "geometry": "geometry_value",
    "object_info": "object_info_value",
    "hair_info": "hair_info_value",
    "light_path": "light_path_value",
    "camera_info": "camera_value",
    "fresnel": "fresnel_value",
    "layer_weight": "layer_weight_value",
    # Colors and numbers.
    "rgb_to_bw": "rgb_to_bw_value",
    "separate_color": "separate_value",
    "separate_xyz": "separate_value",
    "combine_color": "combine_value",
    "combine_xyz": "combine_value",
    "invert": "invert_value",
    "math": "math_value",
    "vector_math": "vector_math_value",
    "mix_color": "mix_value",
    "mix_float": "mix_value",
    "mix": "mix_value",
    "mix_vector": "mix_value",
    "mix_vector_non_uniform": "mix_value",
    "rgb_ramp": "ramp_value",
    "rgb_curves": "curves_value",
    "vector_curves": "curves_value",
    "float_curve": "float_curve_value",
    "clamp": "clamp_node_value",
    "map_range": "map_range_value",
    "hsv": "hsv_value",
    "gamma": "gamma_value",
    "brightness_contrast": "bright_contrast_value",
    "mapping": "mapping_value",
    "vector_transform": "vector_transform_value",
    "normal": "normal_value",
    "ambient_occlusion": "ambient_occlusion_value",
    "bump": "normal_map_value",
    "normal_map": "normal_map_value",
    "bevel": "bevel_value",
    "tangent": "bevel_value",
    "light_falloff": "light_falloff_value",
    "wireframe": "wireframe_value",
}
