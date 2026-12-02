# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Bump, normal maps and the displacement as a bump map."""

from __future__ import annotations

from .float3 import F, TextureMapping, float3, number
from .nodes import find_input, is_linked
from .sky import SkyWriter
from .textures import PLANAR
from .values import (
    OP_NORMALIZE, SPACE_INSTANCE, SPACE_OBJECT, SPACE_RENDER, SPACE_WORLD, TRANSFORM_NORMAL,
    as_scalar, constant, is_constant, quoted, scaled3)


class NormalWriter(SkyWriter):

    def base_normal(self):
        """The normal every BSDF starts from: the bump of the displacement output, if there is
        one.
        """
        if self.base_normal_done:
            return self.base_normal_expr
        self.base_normal_done = True
        displacement = find_input(self.shader.graph.output, "displacement")
        if displacement is None or displacement.link is None:
            return ""
        node = displacement.link.parent
        if node.type.name != "displacement":
            self.note_node(node, "as the displacement of the material it is not exported, the "
                                 "surface is smooth")
            return ""
        if getattr(self.shader, "displacement_method", "bump") != "bump":
            self.note("true displacement is not exported, the displacement is a bump map only")
        if not self.use_bump:
            return ""
        scale = self.input_float(node, "scale")
        midlevel = self.input_float(node, "midlevel")
        height = self.multiply(self.subtract(self.input_float(node, "height"), midlevel), scale)
        if height.is_constant:
            return ""
        obj = self.new_object("AnariBumpNormalMap")
        self.set(obj, "input_height", self.bind_float(as_scalar(height)))
        # A displacement along the normal in object space has the size of the object.
        self.set(obj, "object_space", node["space"] == "object")
        self.base_normal_expr = obj.expr
        return self.base_normal_expr

    def on_base_normal(self, normal_map):
        """The base normal with a normal map on top of it."""
        base = self.base_normal()
        if not base:
            return normal_map
        obj = self.new_object("CombineNormalMap")
        self.set(obj, "input_1", base)
        self.set(obj, "input_2", normal_map)
        return obj.expr

    def bump_normal(self, node):
        inner, _ = self.normal_map(find_input(node, "normal"), False)
        # Simplifying the graph moves the link of the height to the first of three samples, see
        # #ShaderGraph::refine_bump_nodes.
        height = self.input_float(
            node, "sample_center" if is_linked(node, "sample_center") else "height")
        if height.is_constant or not self.use_bump:
            return inner
        obj = self.new_object("AnariBumpNormalMap")
        self.set(obj, "input_height", self.bind_float(height))
        strength = self.input_float(node, "strength")
        if not is_constant(strength, 1.0):
            self.set(obj, "strength", self.bind_float(strength))
        distance = self.input_float(node, "distance")
        if not is_constant(distance, 1.0):
            self.set(obj, "distance", self.bind_float(distance))
        if node["invert"]:
            self.set(obj, "invert", True)
        self.set(obj, "object_space", bool(node["use_object_space"]))
        filter_width = self.input_constant(node, "filter_width", 0.1)
        if filter_width != F(0.1):
            self.set(obj, "filter_width", number(filter_width))
        if inner:
            self.set(obj, "input_normal", inner)
        return obj.expr

    def vector_normal(self, render_vector):
        """A vector in render space as a normal map."""
        obj = self.new_object("RgbToNormalMap")
        self.set(obj, "input", self.bind_rgb(render_vector))
        return obj.expr

    def normal_map_node(self, node, want_dial):
        """Returns the expression of the normal map and how much of it is used."""
        strength = self.input_float(node, "strength")
        dial = constant(1.0)
        if want_dial:
            if strength.is_constant and strength.x > 1.0:
                self.note_node(node, "a strength above 1 is 1")
            dial = self.clamp_value(strength, 0.0, 1.0) if strength.is_constant else strength
        elif not is_constant(strength, 1.0):
            self.note_node(node, "under a bump map the strength of the normal map is 1")
        return self.normal_map_expr(node), dial

    def normal_map_expr(self, node):
        space = node["space"]
        directx = node["convention"] == "directx"
        color = find_input(node, "color")
        if color is None or color.link is None:
            return self.base_normal()

        if space == "tangent":
            image = color.link.parent
            parameter = None
            if (not directx and image.type.name == "image_texture" and
                    color.link.name == "color" and image["projection"] == "flat"):
                parameter = self.image_parameter(image)
            if parameter is not None:
                # The texture itself: looked up with the footprint of the pixel.
                obj = self.new_object("ImageNormalMap")
                self.set(obj, "tangent_space_normal_texture", quoted(parameter))
                self.set(obj, "wrap_around", image["extension"] not in {"clamp", "black"})
                mapping = self.default_uv_mapping(image)
                if mapping is not None:
                    self.set_uv_mapping(obj, *mapping)
                else:
                    uv = self.texture_vector(image, TextureMapping.of_node(image))
                    if not uv.planar:
                        uv = scaled3(uv, PLANAR)
                    self.set(obj, "texture_coordinates", 1)
                    self.set(obj, "input_texture_coordinates", self.bind_vec3(uv))
                return self.on_base_normal(obj.expr)

            # A color which something computes: decoded and taken from the tangent space of the
            # UV map to render space.
            encoded = self.to_world(self.output_value(color.link))
            if directx:
                encoded = self.affine3(encoded, float3(1.0, -1.0, 1.0), float3(0.0, 1.0, 0.0))
            obj = self.new_object("TransformNormalMap")
            self.set(obj, "input_normal", self.bind_vec3(encoded))
            self.set(obj, "transform", 0)
            self.set(obj, "decode_input_normal", True)
            return self.on_base_normal(self.vector_normal(self.map_value(obj)))

        # Object and world space: -1..1 from the color, then to render space.
        factor = float3(2.0)
        offset = float3(-1.0)
        if space in {"blender_object", "blender_world"}:
            factor = float3(2.0, -2.0, -2.0)
            offset = float3(-1.0, 1.0, 1.0)
        normal = self.affine3(self.to_world(self.output_value(color.link)), factor, offset)
        if space in {"object", "blender_object"}:
            normal = self.transform_space(
                self.transform_space(normal, TRANSFORM_NORMAL, SPACE_INSTANCE, SPACE_WORLD),
                TRANSFORM_NORMAL, SPACE_OBJECT, SPACE_RENDER)
        else:
            normal = self.transform_space(normal, TRANSFORM_NORMAL, SPACE_WORLD, SPACE_RENDER)
        return self.vector_normal(self.op(OP_NORMALIZE, normal))

    def normal_map(self, sock, want_dial):
        """The normal input of a BSDF as a normal map of MoonRay: the expression of the object,
        empty for the normal of the geometry, and how much of it is used, where the node has such
        a strength and the caller can take it.
        """
        if sock is None or sock.link is None:
            return self.base_normal(), constant(1.0)
        return self.normal_of(sock.link, want_dial)

    def normal_of(self, link, want_dial):
        """The same for the output the normal comes from."""
        node = link.parent
        key = (link, want_dial, self.ray_of(node))
        cached = self.normals.get(key)
        if cached is not None:
            return cached

        strength = constant(1.0)
        if node.type.name == "bump":
            result = self.bump_normal(node)
        elif node.type.name == "normal_map":
            result, strength = self.normal_map_node(node, want_dial)
        elif node.type.name == "geometry" and link.name == "normal":
            result = self.base_normal()
        else:
            # A vector which something computes.
            vector = self.output_value(link)
            if vector.is_constant:
                result = self.base_normal()
            else:
                if not vector.render_space:
                    vector = self.transform_space(vector, TRANSFORM_NORMAL, SPACE_WORLD,
                                                  SPACE_RENDER)
                vector = vector._replace(render_space=False)
                result = self.vector_normal(self.op(OP_NORMALIZE, vector))
        self.normals[key] = (result, strength)
        return result, strength
