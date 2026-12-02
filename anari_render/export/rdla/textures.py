# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Image and procedural textures."""

from __future__ import annotations

from ...graph import ir
from ..graph_source import GraphImage
from .float3 import (
    F, IDENTITY, M_2PI_F, M_PI_2_F, ONE3, ZERO3, TextureMapping, fclamp, ffloor, float3, fmax,
    number, rgb, transform_multiply, vec2)
from .math_nodes import MathWriter
from .nodes import find_input, is_linked
from .values import (
    CHANNEL_B, CHANNEL_G, CHANNEL_MIN, CHANNEL_R, CHANNEL_SUM, OP_ABS, OP_DIVIDE, OP_DOT,
    OP_FLOOR, OP_FRACTION, OP_GREATER_EQUAL, OP_LENGTH, OP_LESS_EQUAL, OP_MAXIMUM, OP_MODULO,
    OP_MULTIPLY, OP_SINE, Value, constant, constant3, is_constant, not_scalar, quoted, scaled,
    scaled3)

PLANAR = float3(1.0, 1.0, 0.0)

# Cycles moves the coordinates of its lattice textures a little off the lattice.
LATTICE_FACTOR = F(0.999999)
LATTICE_OFFSET = F(0.000001) * F(0.999999)


def is_default_uv(output):
    source = output.parent
    if source.type.name == "texture_coordinate":
        return output.name == "UV" and not source["from_dupli"]
    if source.type.name == "uvmap":
        return not source["attribute"] and not source["from_dupli"]
    return False


class TextureWriter(MathWriter):

    # Images.

    def image_parameter(self, node):
        """Record the image of the node, returns the name the text uses for it, None without an
        image.
        """
        if node.image is None and not node["filename"]:
            return None
        if len(node["tiles"]) > 1:
            self.note_node(node, "UDIM tiles are not exported")
            return None
        for image in self.source.images:
            if image.node is node:
                return image.parameter
        parameter = "image.{:d}".format(len(self.source.images))
        self.source.images.append(GraphImage(parameter, node))
        return parameter

    def default_uv_mapping(self, node):
        """Whether the texture coordinates of the image are the default UV map, moved and scaled
        at most: then the ImageMap looks the texture up with the texture coordinates of the mesh,
        which have the footprint of the pixel for filtering. Returns the scale and the offset, or
        None.
        """
        transform = IDENTITY
        vector = find_input(node, "vector")
        if vector is None:
            return None
        source = vector.link
        if source is not None and source.parent.type.name == "mapping":
            mapping = source.parent
            if (is_linked(mapping, "location") or is_linked(mapping, "rotation") or
                    is_linked(mapping, "scale") or not is_linked(mapping, "vector")):
                return None
            tex_mapping = TextureMapping()
            tex_mapping.translation = float3(*mapping["location"])
            tex_mapping.rotation = float3(*mapping["rotation"])
            tex_mapping.scale = float3(*mapping["scale"])
            tex_mapping.type = mapping["mapping_type"]
            transform = tex_mapping.compute_transform()
            source = find_input(mapping, "vector").link
        if source is not None:
            if not is_default_uv(source):
                return None
        elif not vector.socket.flags & ir.LINK_TEXTURE_UV:
            return None
        tex_mapping = TextureMapping.of_node(node)
        if not tex_mapping.skip():
            transform = transform_multiply(tex_mapping.compute_transform(), transform)
        if abs(transform[0][1]) > F(1e-6) or abs(transform[1][0]) > F(1e-6):
            # Rotated.
            return None
        return (transform[0][0], transform[1][1]), (transform[0][3], transform[1][3])

    def set_uv_mapping(self, obj, scale, offset):
        if scale[0] != 1.0 or scale[1] != 1.0:
            self.set(obj, "scale", vec2(scale))
        if offset[0] != 0.0 or offset[1] != 0.0:
            self.set(obj, "offset", vec2(offset))

    def clip_mask(self, uv):
        """1 inside of the unit square of the texture coordinates, 0 outside."""
        below = self.op(OP_LESS_EQUAL, uv, constant3(ONE3))
        above = self.op(OP_GREATER_EQUAL, uv, constant3(ZERO3))
        return self.to_float(self.op(OP_MULTIPLY, above, below), CHANNEL_MIN)

    def image_texture_value(self, node, output):
        return self.image_value(node, output.name == "alpha")

    def image_value(self, node, alpha):
        key = ("image", node, alpha)
        value = self.shared.get(key)
        if value is None:
            value = self.shared[key] = self.image_lookup(node, alpha)
        return value

    def image_lookup(self, node, alpha):
        parameter = self.image_parameter(node)
        if parameter is None:
            # The color of a missing image.
            if alpha:
                return constant(node["missing_alpha"])
            return constant3(float3(*node["missing"]))

        extension = node["extension"]
        wrap = extension in {"periodic", "mirror"}
        if extension == "mirror":
            self.note_node(node, "the image is repeated instead of mirrored")

        if node["projection"] == "box":
            if alpha:
                self.note_node(node, "a box projected image has no alpha in MoonRay, it is 1")
                return constant(1.0)
            return self.box_projection(node, parameter, wrap)
        if node["projection"] != "flat":
            self.note_node(node, "sphere and tube projections are not exported, the image is "
                                 "projected flat")

        obj = self.new_object("ImageMap")
        self.set(obj, "texture", quoted(parameter))
        self.set(obj, "wrap_around", wrap)
        # The pixels are the ones Cycles loaded, linear already.
        self.set(obj, "gamma", 0)
        if alpha:
            self.set(obj, "alpha_only", True)

        uv = Value()
        mapping = self.default_uv_mapping(node)
        if mapping is not None:
            scale, offset = mapping
            self.set_uv_mapping(obj, scale, offset)
            if extension == "black":
                uv = self.affine3(self.uv_value(), float3(scale[0], scale[1], 0.0),
                                  float3(offset[0], offset[1], 0.0))
        else:
            uv = self.texture_vector(node, TextureMapping.of_node(node))
            if not uv.planar:
                # A negative third component makes the ImageMap black.
                uv = scaled3(uv, PLANAR)._replace(planar=True)
            self.set(obj, "texture_coordinates", 2)
            self.set(obj, "input_texture_coordinates", self.bind_vec3(uv))

        result = self.map_value(obj, alpha)
        if extension == "black":
            # Black and transparent outside of the image.
            mask = self.cached("clip " + uv.map + rgb(uv.scale), lambda: self.clip_mask(uv))
            result = self.op(OP_MULTIPLY, result, mask)._replace(scalar=alpha)
        if not alpha:
            # Cycles has the colors with the alpha associated, and gives the color without it
            # when the alpha is used as well.
            alpha_output = node.output("alpha")
            if alpha_output is not None and alpha_output.links:
                result = not_scalar(self.op(OP_DIVIDE, result, self.image_value(node, True)))
        return result

    def box_projection(self, node, parameter, wrap):
        """Box projection as a ProjectTriplanarMap: it is given the texture coordinates as
        position and the normal in object space, and looks the image up on the plane the normal
        points along most. The six faces are turned so that they are the planes of Cycles.
        """
        # The map adds a half to the coordinates of each plane.
        position = self.add(
            self.to_world(self.texture_vector(node, TextureMapping.of_node(node))),
            constant3(float3(-0.5)))

        obj = self.new_object("ProjectTriplanarMap_v2")
        self.set(obj, "projection_mode", 1)
        self.set(obj, "input_position_source", 2)
        self.set(obj, "input_position", self.bind_vec3(position))
        self.set(obj, "input_normal", self.bind_vec3(self.object_normal()))
        self.set(obj, "number_of_textures", 6)
        self.set(obj, "transition_width",
                 number(fclamp(F(node["projection_blend"]), F(0.0), F(1.0))))
        self.set(obj, "gamma", 0)
        for face in ("positive_x", "negative_x", "positive_y", "negative_y", "positive_z",
                     "negative_z"):
            self.set(obj, face + "_texture", quoted(parameter))
            if not wrap:
                self.set(obj, face + "_wrap_around", False)
        self.set(obj, "positive_x_rotation", "-90")
        self.set(obj, "negative_x_rotation", "90")
        self.set(obj, "positive_y_invert_s", True)
        self.set(obj, "positive_y_invert_t", True)
        self.set(obj, "positive_z_rotation", "90")
        self.set(obj, "negative_z_rotation", "-90")
        if node["extension"] == "black":
            self.note_node(node, "a box projected image is not clipped, its border is extended")
        return self.map_value(obj)

    # Procedural textures.

    def checker_value(self, node, output):
        scale = self.input_float(node, "scale")
        coordinates = self.multiply(
            self.to_world(self.texture_vector(node, TextureMapping.of_node(node))), scale)
        coordinates = self.affine(coordinates, LATTICE_FACTOR, LATTICE_OFFSET)
        # The parity of the sum of the cell indices.
        cells = self.to_float(self.op(OP_FLOOR, coordinates), CHANNEL_SUM)
        odd = self.op(OP_MODULO, self.op(OP_ABS, cells), constant(2.0))
        if output.name == "fac":
            return odd
        color1 = self.input_value(node, "color1")
        return self.blend(self.input_value(node, "color2"), color1, odd)

    def noise_coordinates(self, node, dimensions):
        """The coordinates of a noise map, with the dimensions of the Cycles texture."""
        coordinates = self.to_world(self.texture_vector(node, TextureMapping.of_node(node)))
        if dimensions == "1D":
            return self.combine(self.input_float(node, "w"), constant(0.0), constant(0.0))
        if dimensions == "2D" and not coordinates.planar:
            return scaled3(coordinates, PLANAR)
        return coordinates

    def noise_value(self, node, output):
        dimensions = node["dimensions"]
        if node["type"] != "fBM":
            self.note_node(node, "only the fBM noise has a counterpart, it is used for the other "
                                 "types too")
        detail = fclamp(self.input_constant(node, "detail", 2.0), F(0.0), F(15.0))
        roughness = fmax(self.input_constant(node, "roughness", 0.5), F(0.0))

        obj = self.new_object("NoiseMap_v2")
        self.set(obj, "space", 7)
        self.set(obj, "input_texture_coordinates",
                 self.bind_vec3(self.noise_coordinates(node, dimensions)))
        self.set(obj, "frequency_multiplier", self.bind_float(self.input_float(node, "scale")))
        self.set(obj, "max_level", number(detail + F(1.0)))
        self.set(obj, "persistence", number(roughness))
        self.set(obj, "lacunarity", self.bind_float(self.input_float(node, "lacunarity")))
        distortion = self.input_float(node, "distortion")
        if not is_constant(distortion, 0.0):
            self.set(obj, "distortion", self.bind_float(distortion))
        if dimensions == "4D":
            self.set(obj, "use_4D_noise", True)
            self.set(obj, "time", self.bind_float(self.input_float(node, "w")))

        # MoonRay adds up the octaves, Cycles divides the sum by the largest value it can have.
        amplitude = F(0.0)
        octave = F(1.0)
        for _ in range(int(detail) + 1):
            amplitude = amplitude + octave
            octave = octave * roughness
        amplitude = amplitude + octave * (detail - ffloor(detail))
        # The Perlin noise of MoonRay has about three quarters of the contrast of the one of
        # Cycles (measured with the node tests).
        contrast = F(1.3)
        normalize = node["use_normalize"]
        gain = contrast * F(0.5) / fmax(amplitude, F(1e-6)) if normalize else contrast
        center = F(0.5) if normalize else F(0.0)
        if output.name == "color":
            # Three noises in 0..1, around a half.
            self.set(obj, "color", True)
            return self.affine(self.map_value(obj), F(2.0) * gain, center - gain)
        self.set(obj, "color_A", rgb(float3(center - gain)))
        self.set(obj, "color_B", rgb(float3(center + gain)))
        return self.map_value(obj, True)

    def voronoi_value(self, node, output):
        name = output.name
        if name in {"w", "radius"}:
            self.note_node(node, "the output '" + name +
                           "' has no counterpart, it is a constant")
            return constant(0.5)
        detail = fclamp(self.input_constant(node, "detail", 0.0), F(0.0), F(15.0))

        obj = self.new_object("NoiseWorleyMap_v3")
        self.set(obj, "space", 7)
        self.set(obj, "input_texture_coordinates",
                 self.bind_vec3(self.noise_coordinates(node, node["dimensions"])))
        self.set(obj, "frequency", self.bind_float(self.input_float(node, "scale")))
        self.set(obj, "jitter", self.bind_float(self.input_float(node, "randomness")))
        self.set(obj, "max_level", number(detail + F(1.0)))
        metric = node["metric"]
        if metric == "euclidean":
            # What MoonRay calls linear is the squared distance, and the other way round.
            self.set(obj, "distance_method", 1)
        elif metric == "manhattan":
            self.set(obj, "distance_method", 2)
        elif metric == "chebychev":
            self.set(obj, "distance_method", 3)
        elif metric == "minkowski":
            self.set(obj, "distance_method", 5)
            self.set(obj, "minkowski_number", number(self.input_constant(node, "exponent", 0.5)))

        if name != "distance":
            # A random color for each cell.
            if name == "position":
                self.note_node(node, "the position of the cell is a random vector")
            self.set(obj, "output_mode", 2)
            return self.map_value(obj)
        feature = node["feature"]
        if feature == "f2":
            self.set(obj, "F1", "0")
            self.set(obj, "F2", "1")
        elif feature == "distance_to_edge":
            self.set(obj, "F1", "-0.5")
            self.set(obj, "F2", "0.5")
        elif feature == "n_sphere_radius":
            self.set(obj, "F1", "0.5")
        elif feature == "smooth_f1":
            self.note_node(node, "smooth F1 is the plain F1")
        return self.map_value(obj, True)

    def white_noise_value(self, node, output):
        color = output.name == "color"
        dimensions = node["dimensions"]
        value = constant(0.0)
        if dimensions != "1D":
            value = self.to_world(self.input_value(node, "vector"))
        # One number which differs between points.
        hashed = self.op(OP_DOT, value, constant3(float3(12.9898, 78.233, 37.719)))
        if dimensions in {"1D", "4D"}:
            hashed = self.add(hashed, scaled(self.input_float(node, "w"), 53.3147))
        obj = self.new_object("RandomMap")
        self.set(obj, "input", self.bind_rgb(self.op(OP_ABS, hashed)))
        self.set(obj, "monochrome", not color)
        return self.map_value(obj, not color)

    def gradient_value(self, node, output):
        p = self.to_world(self.texture_vector(node, TextureMapping.of_node(node)))
        x = self.to_float(p, CHANNEL_R)
        type = node["gradient_type"]
        if type == "quadratic":
            r = self.op(OP_MAXIMUM, x, constant(0.0))
            f = self.op(OP_MULTIPLY, r, r)
        elif type == "easing":
            f = self.function_ramp(x, lambda r: r * r * (F(3.0) - F(2.0) * r))
        elif type == "diagonal":
            f = scaled(self.add(x, self.to_float(p, CHANNEL_G)), 0.5)
        elif type in {"spherical", "quadratic_sphere"}:
            r = self.op(OP_MAXIMUM, self.affine(self.op(OP_LENGTH, p), -1.0, 0.999999),
                        constant(0.0))
            f = r if type == "spherical" else self.op(OP_MULTIPLY, r, r)
        elif type == "radial":
            # atan2(y, x) / (2 pi) + 0.5
            f = self.affine(self.arctan2(self.to_float(p, CHANNEL_G), x), F(1.0) / M_2PI_F, 0.5)
        else:
            f = x
        return self.clamp_value(f, 0.0, 1.0)

    def wave_value(self, node, output):
        scale = self.input_float(node, "scale")
        p = self.multiply(
            self.to_world(self.texture_vector(node, TextureMapping.of_node(node))), scale)
        p = self.affine(p, LATTICE_FACTOR, LATTICE_OFFSET)

        if node["wave_type"] == "bands":
            channel = {"x": CHANNEL_R, "y": CHANNEL_G,
                       "z": CHANNEL_B}.get(node["bands_direction"])
            if channel is not None:
                n = scaled(self.to_float(p, channel), 20.0)
            else:
                n = scaled(self.to_float(p, CHANNEL_SUM), 10.0)
        else:
            direction = node["rings_direction"]
            mask = float3(*(0.0 if direction == axis else 1.0 for axis in "xyz"))
            n = scaled(self.op(OP_LENGTH, scaled3(p, mask)), 20.0)
        n = self.add(n, self.input_float(node, "phase"))

        distortion = self.input_float(node, "distortion")
        if not is_constant(distortion, 0.0):
            detail = fclamp(self.input_constant(node, "detail", 2.0), F(0.0), F(15.0))
            roughness = fmax(self.input_constant(node, "detail_roughness", 0.5), F(0.0))
            obj = self.new_object("NoiseMap_v2")
            self.set(obj, "space", 7)
            self.set(obj, "input_texture_coordinates", self.bind_vec3(p))
            self.set(obj, "frequency_multiplier",
                     self.bind_float(self.input_float(node, "detail_scale")))
            self.set(obj, "max_level", number(detail + F(1.0)))
            self.set(obj, "persistence", number(roughness))
            # The noise in -1..1.
            self.set(obj, "color_A", rgb(float3(-1.0)))
            self.set(obj, "color_B", rgb(float3(1.0)))
            n = self.add(n, self.multiply(self.map_value(obj, True), distortion))

        profile = node["profile"]
        if profile == "saw":
            return self.op(OP_FRACTION, scaled(n, F(1.0) / M_2PI_F))
        if profile == "tri":
            turns = scaled(n, F(1.0) / M_2PI_F)
            nearest = self.op(OP_FLOOR, self.add(turns, constant(0.5)))
            return scaled(self.op(OP_ABS, self.subtract(turns, nearest)), 2.0)
        return self.affine(self.op(OP_SINE, self.add(n, constant(-M_PI_2_F))), 0.5, 0.5)

    def procedural_fallback(self, node, output):
        if output.name == "fac":
            self.note_node(node, "no counterpart in MoonRay, its factor is 0.5")
            return constant(0.5)
        if find_input(node, "color1") is not None:
            self.note_node(node, "no counterpart in MoonRay, it has its first color everywhere")
            return self.input_value(node, "color1")
        self.note_node(node, "no counterpart in MoonRay, it is grey")
        return constant3(float3(0.5))
