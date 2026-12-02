# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The closures of the graph as lobes of one material."""

from __future__ import annotations

import copy

from .float3 import (
    F, M_PI_F, ONE3, ZERO3, add3, div3, fclamp, fexp, flog, float3, fmax, fmin, fsqrt,
    is_uniform, luminance, map3, max3, mix, reduce_max, reduce_min, scale3)
from .nodes import find_input, is_linked
from .normals import NormalWriter
from .values import (
    CHANNEL_AVERAGE, CHANNEL_LUMINANCE, CHANNEL_MAX, OP_DIVIDE, OP_POWER, as_scalar,
    constant, constant3, is_constant, not_scalar, same_value, scaled)


class Weight:
    """The weight of a lobe of the material. Weights mix linearly, and most of them are never
    needed as a map: they are kept as expressions, and written when an attribute needs one.
    """
    __slots__ = ("kind", "constant", "value", "a", "b", "written")

    CONSTANT = 0
    VALUE = 1
    MIX = 2

    def __init__(self, kind=CONSTANT, constant=F(0.0), value=None, a=None, b=None):
        self.kind = kind
        self.constant = constant
        # VALUE, and the factor of MIX.
        self.value = value
        self.a = a
        self.b = b
        self.written = None


def weight(value):
    return Weight(constant=F(value))


def weight_of(value):
    if value.is_constant:
        return weight(value.x if value.scalar else luminance(value.scale))
    return Weight(Weight.VALUE, value=value)


def weight_is(w, value):
    return w.kind == Weight.CONSTANT and bool(w.constant == value)


def same_weight(a, b):
    if a is b:
        return True
    if a.kind != b.kind:
        return False
    if a.kind == Weight.CONSTANT:
        return bool(a.constant == b.constant)
    if a.kind == Weight.VALUE:
        return same_value(a.value, b.value)
    return same_value(a.value, b.value) and same_weight(a.a, b.a) and same_weight(a.b, b.b)


def mix_weight(a, b, factor):
    """lerp(a, b, factor)"""
    if same_weight(a, b):
        return a
    if factor.is_constant:
        f = fclamp(factor.x, F(0.0), F(1.0))
        if f == 0.0:
            return a
        if f == 1.0:
            return b
        if a.kind == Weight.CONSTANT and b.kind == Weight.CONSTANT:
            return weight(mix(a.constant, b.constant, f))
    return Weight(Weight.MIX, value=factor, a=a, b=b)


class Lobes:
    """The closures of the graph as lobes of one DwaBaseMaterial. The material is a hierarchy: a
    part of the surface is there at all (presence), a part of that is a conductor, a part of the
    rest refracts, a part of what is left then is diffuse transmission and the rest diffuse
    reflection. The fractions are values of their own; the weights say how much of the whole each
    part is, which is what mixing two materials weights their attributes with.
    """

    # Weights: the surface, the conductor, what is not conductor, refraction, the diffuse part,
    # diffuse reflection, diffuse transmission, and what has a specular roughness. The surface is
    # hair for a part, which is a material of its own, and the lobes above are the rest of it,
    # the body.
    WEIGHTS = ("w_surface", "w_conductor", "w_rest", "w_refraction", "w_diffuse_part",
               "w_diffuse", "w_translucent", "w_rough", "w_fuzz", "w_coat", "w_subsurface",
               "w_body", "w_hair", "w_hair_r", "w_hair_tt")

    # The attributes, with the weight of the lobe they belong to, in the order they are mixed.
    ATTRIBUTES = (
        ("hair", "w_surface"),
        ("emission", "w_surface"),
        ("conductor", "w_body"),
        ("fuzz", "w_body"),
        ("coat", "w_body"),
        ("hair_color", "w_hair"),
        ("hair_front", "w_hair"),
        ("hair_back", "w_hair"),
        ("hair_second", "w_hair"),
        ("hair_roughness", "w_hair_r"),
        ("hair_back_roughness", "w_hair_tt"),
        ("hair_azimuthal_roughness", "w_hair_tt"),
        ("dielectric", "w_rest"),
        ("refraction", "w_rest"),
        ("translucent", "w_diffuse_part"),
        ("albedo", "w_diffuse"),
        ("subsurface_radius", "w_diffuse"),
        ("translucent_color", "w_translucent"),
        ("refraction_color", "w_refraction"),
        ("conductor_color", "w_conductor"),
        ("conductor_edge_color", "w_conductor"),
        ("roughness", "w_rough"),
        ("anisotropy", "w_rough"),
        ("fuzz_color", "w_fuzz"),
        ("fuzz_roughness", "w_fuzz"),
        ("coat_roughness", "w_coat"),
        ("subsurface_color", "w_subsurface"),
    )

    def __init__(self):
        for name in self.WEIGHTS:
            setattr(self, name, weight(0.0))
        zero = constant(0.0)
        black = constant3(ZERO3)
        white = constant3(ONE3)
        # The part of the surface which is hair.
        self.hair = zero
        # Color of the fiber (what it absorbs), and the tints of the reflection, of the
        # transmission and of the second reflection: for the Hair BSDF of Cycles these are its
        # colors.
        self.hair_color = white
        self.hair_front = self.hair_back = self.hair_second = black
        # How bright a channel of the two colors of the Hair BSDF can be, with what comes out of
        # a map taken to be at most one.
        self.hair_front_most = F(0.0)
        self.hair_back_most = F(0.0)
        self.hair_roughness = self.hair_back_roughness = constant(0.5)
        self.hair_azimuthal_roughness = constant(1.0)
        self.hair_second_roughness = F(1.0)
        self.hair_offset = F(0.0)
        self.hair_ior = F(1.55)
        # The Principled Hair BSDF, a fiber with absorption, rather than the two lobes of the
        # Hair BSDF.
        self.hair_principled = False

        # Fractions, each of the part above it.
        self.conductor = self.refraction = self.translucent = zero
        # Weight of the dielectric reflection on what is not conductor.
        self.dielectric = zero

        self.albedo = black
        self.translucent_color = self.refraction_color = white
        self.conductor_color = self.conductor_edge_color = white
        self.roughness = constant(0.5)
        self.anisotropy = zero
        self.emission = black
        self.fuzz = self.coat = zero
        self.fuzz_color = white
        self.fuzz_roughness = constant(0.5)
        self.coat_roughness = constant(0.03)
        # Subsurface scattering: the longest radius of Cycles, the radius of each channel
        # relative to it, and what gives the radius its meaning: the method of Cycles, with its
        # index of refraction and anisotropy.
        self.subsurface_radius = zero
        self.subsurface_color = white
        self.subsurface_method = "random_walk"
        self.subsurface_ior = F(1.4)
        self.subsurface_anisotropy = F(0.0)
        self.ior = F(1.5)
        self.coat_ior = F(1.5)
        self.has_ior = False
        self.beckmann = False
        self.has_distribution = False
        # Object expression of the normal map, and how much of it is used.
        self.normal = ""
        self.normal_dial = constant(1.0)

        # Nothing but emission: added to another material by an Add Shader.
        self.only_emission = False
        # Nothing but transparency.
        self.only_transparent = False
        # One glossy BSDF with a constant color: `conductor` is its weight.
        self.leaf_glossy = False

    def copy(self):
        return copy.copy(self)

    def set_weights(self, value, *names):
        for name in names:
            setattr(self, name, value)


def diffuse_lobes(color):
    lobes = Lobes()
    lobes.set_weights(weight(1.0), "w_surface", "w_body", "w_rest", "w_diffuse_part",
                      "w_diffuse")
    lobes.albedo = color
    return lobes


def distribution_is_beckmann(node):
    return node["distribution"] == "beckmann"


# Rows: roughness U 0.1, 0.25, 0.5 and 1, columns: roughness V 0.3, 0.6 and 1, each with the
# factor for the front and for the back color.
_HAIR_REFLECTION = (
    ((1.818, 0.000), (1.299, 0.135), (0.901, 0.344)),
    ((2.582, 0.000), (1.713, 0.005), (1.159, 0.318)),
    ((3.198, 0.000), (2.107, 0.000), (1.448, 0.212)),
    ((3.592, 0.000), (2.401, 0.000), (1.627, 0.047)))
_HAIR_TRANSMISSION = (
    ((0.000, 2.797), (0.000, 2.278), (0.000, 1.915)),
    ((0.000, 3.513), (0.000, 2.837), (0.000, 2.354)),
    ((0.000, 3.120), (0.000, 2.523), (0.000, 2.095)),
    ((0.000, 2.660), (0.000, 2.158), (0.000, 1.797)))


def hair_factors(transmission, u, v):
    """The Hair BSDF of Cycles does not keep the energy of its color: how much it sends to the
    side of the light and to the other side depends on its two roughnesses. These are the factors
    for the two colors of a HairDiffuseMaterial which give the same brightness, measured on a
    sheet of fibers lit from the front and from behind.
    """
    us = [F(value) for value in (0.1, 0.25, 0.5, 1.0)]
    vs = [F(value) for value in (0.3, 0.6, 1.0)]
    table = _HAIR_TRANSMISSION if transmission else _HAIR_REFLECTION
    cu = fclamp(u, us[0], us[3])
    cv = fclamp(v, vs[0], vs[2])
    i = 0
    while i < 2 and cu > us[i + 1]:
        i += 1
    j = 1 if cv > vs[1] else 0
    tu = (cu - us[i]) / (us[i + 1] - us[i])
    tv = (cv - vs[j]) / (vs[j + 1] - vs[j])
    return tuple(
        mix(mix(F(table[i][j][k]), F(table[i + 1][j][k]), tu),
            mix(F(table[i][j + 1][k]), F(table[i + 1][j + 1][k]), tu), tv)
        for k in range(2))


class ClosureWriter(NormalWriter):

    # Weights.

    def weight_value(self, w):
        """The weight as a value, written when it is asked for the first time."""
        if w.kind == Weight.CONSTANT:
            return constant(w.constant)
        if w.kind == Weight.VALUE:
            return w.value
        if w.written is None:
            a = self.weight_value(w.a)
            b = self.weight_value(w.b)
            if not w.value.is_constant and is_constant(a, 0.0) and is_constant(b, 1.0):
                # The factor itself: what takes it clamps it to 0..1.
                w.written = w.value
            else:
                w.written = self.blend(a, b, w.value)
        return w.written

    def mix_attribute(self, a, b, wa, wb, factor):
        """Mix an attribute of two materials whose lobe has the weights `wa` and `wb` in them: by
        the factor when both have as much of it, and by the share of the lobe otherwise.
        """
        if weight_is(wb, 0.0):
            return a
        if weight_is(wa, 0.0):
            return b
        if same_value(a, b):
            return a
        if same_weight(wa, wb):
            return self.blend(a, b, factor)
        # factor * wb / lerp(wa, wb, factor)
        value_b = self.weight_value(wb)
        share = self.multiply(self.clamp_factor(factor), value_b)
        total = self.weight_value(mix_weight(wa, wb, factor))
        return self.blend(a, b, self.divide(share, total))

    def clamp_factor(self, factor):
        return self.clamp_value(factor, 0.0, 1.0) if factor.is_constant else factor

    # Lobes.

    def glossy_lobes(self, color, edge_color, fresnel):
        """The glossy BSDF of Cycles has no Fresnel term: its color is the reflectance at every
        angle. A conductor of MoonRay reflects fully at grazing angles whatever its color is,
        which is far too bright for a dark one, and less than its color in between. So the BSDF
        is a white conductor, which reflects everything at every angle, of the weight of the
        color. With `fresnel` the color is the one of a conductor with a Fresnel term.
        """
        lobes = Lobes()
        lobes.set_weights(weight(1.0), "w_surface", "w_body", "w_rough")
        lobes.leaf_glossy = not fresnel and color.is_constant
        if fresnel or (color.is_constant and reduce_min(color.scale) >= 1.0):
            lobes.w_conductor = weight(1.0)
            lobes.conductor = constant(1.0)
            lobes.conductor_color = color
            lobes.conductor_edge_color = edge_color
            return lobes
        if color.is_constant:
            brightest = fmax(reduce_max(color.scale), F(0.0))
            amount = constant(brightest)
            lobes.conductor_color = constant3(
                div3(color.scale, brightest) if brightest > 0.0 else ONE3)
        else:
            # The brightest channel is the weight, the color divided by it the hue.
            amount = self.to_float(color, CHANNEL_MAX)
            if not color.scalar:
                lobes.conductor_color = not_scalar(self.op(OP_DIVIDE, color, amount))
        lobes.conductor_edge_color = lobes.conductor_color
        lobes.conductor = amount
        lobes.w_conductor = weight_of(amount)
        # The rest is black.
        lobes.set_weights(mix_weight(weight(1.0), weight(0.0), amount),
                          "w_rest", "w_diffuse_part", "w_diffuse")
        return lobes

    def mix_lobes(self, a, b, factor):
        factor = as_scalar(factor if factor.scalar else
                           self.to_float(factor, CHANNEL_LUMINANCE))
        if factor.is_constant and factor.x <= 0.0:
            return a
        if factor.is_constant and factor.x >= 1.0:
            return b

        lobes = Lobes()
        for name in Lobes.WEIGHTS:
            setattr(lobes, name, mix_weight(getattr(a, name), getattr(b, name), factor))
        for name, weight_name in Lobes.ATTRIBUTES:
            setattr(lobes, name, self.mix_attribute(
                getattr(a, name), getattr(b, name), getattr(a, weight_name),
                getattr(b, weight_name), factor))

        # What is one setting of the material.
        more_of_b = factor.is_constant and factor.x > 0.5
        if a.has_ior and b.has_ior and a.ior != b.ior:
            self.note("a mix of two indices of refraction has their mean")
            lobes.ior = F(0.5) * (a.ior + b.ior)
        else:
            lobes.ior = a.ior if a.has_ior else b.ior
        lobes.has_ior = a.has_ior or b.has_ior
        if weight_is(a.w_hair, 0.0) or weight_is(b.w_hair, 0.0):
            # The colors of the side which is hair.
            fibers = b if weight_is(a.w_hair, 0.0) else a
            lobes.hair_front_most = fibers.hair_front_most
            lobes.hair_back_most = fibers.hair_back_most
        elif factor.is_constant:
            lobes.hair_front_most = mix(a.hair_front_most, b.hair_front_most, factor.x)
            lobes.hair_back_most = mix(a.hair_back_most, b.hair_back_most, factor.x)
        else:
            lobes.hair_front_most = fmax(a.hair_front_most, b.hair_front_most)
            lobes.hair_back_most = fmax(a.hair_back_most, b.hair_back_most)
        scattering = b if weight_is(a.w_subsurface, 0.0) else a
        lobes.subsurface_method = scattering.subsurface_method
        lobes.subsurface_ior = scattering.subsurface_ior
        lobes.subsurface_anisotropy = scattering.subsurface_anisotropy
        lobes.coat_ior = b.coat_ior if weight_is(a.w_coat, 0.0) else a.coat_ior
        if a.has_distribution and b.has_distribution:
            lobes.beckmann = b.beckmann if more_of_b else a.beckmann
        else:
            lobes.beckmann = a.beckmann if a.has_distribution else b.beckmann
        lobes.has_distribution = a.has_distribution or b.has_distribution

        a_shaded = not weight_is(a.w_surface, 0.0)
        b_shaded = not weight_is(b.w_surface, 0.0)
        if a_shaded and b_shaded and a.normal != b.normal and a.normal and b.normal:
            self.note("a mix of two shaders with different normal or bump maps has the one of "
                      "one side")
        use_b = not a_shaded or (b_shaded and (not a.normal or more_of_b) and bool(b.normal))
        lobes.normal = b.normal if use_b else a.normal
        lobes.normal_dial = b.normal_dial if use_b else a.normal_dial

        fiber = b if weight_is(a.w_hair, 0.0) else a
        lobes.hair_principled = a.hair_principled or b.hair_principled
        lobes.hair_offset = fiber.hair_offset
        lobes.hair_ior = fiber.hair_ior
        lobes.hair_second_roughness = fiber.hair_second_roughness

        lobes.only_emission = a.only_emission and b.only_emission
        lobes.only_transparent = a.only_transparent and b.only_transparent
        return lobes

    def set_normal(self, lobes, node):
        lobes.normal, lobes.normal_dial = self.normal_map(find_input(node, "normal"), True)

    def set_roughness(self, lobes, node, anisotropy_name, principled):
        """Roughness and anisotropy of a microfacet BSDF. MoonRay stretches one roughness, Cycles
        derives two from the anisotropy: `principled` is how it does that.
        """
        lobes.roughness = self.input_float(node, "roughness")
        lobes.has_distribution = True
        if find_input(node, anisotropy_name) is None:
            return
        anisotropy = self.input_float(node, anisotropy_name)
        if is_constant(anisotropy, 0.0):
            return
        if not anisotropy.is_constant or not lobes.roughness.is_constant:
            self.note_node(node, "anisotropy is exported for a constant anisotropy and roughness "
                                 "only")
            return
        a = fclamp(anisotropy.x, F(-0.99), F(0.99))
        if principled:
            aspect = fsqrt(F(1.0) - F(0.9) * abs(a))
            lobes.anisotropy = constant(-(F(1.0) - aspect))
            lobes.roughness = constant(fmin(lobes.roughness.x / fsqrt(aspect), F(1.0)))
        else:
            lobes.anisotropy = constant(a)
            lobes.roughness = constant(
                fmin(lobes.roughness.x / fsqrt(F(1.0) - abs(a)), F(1.0)))
        # The GGX of MoonRay is isotropic.
        lobes.beckmann = True

    def set_subsurface(self, lobes, radius, strength):
        """The radius of a subsurface BSDF. MoonRay scatters over the distance radius * color."""
        longest = fmax(reduce_max(radius), F(1e-6))
        lobes.subsurface_radius = self.multiply(strength, constant(longest))
        lobes.subsurface_color = constant3(div3(radius, longest))
        lobes.w_subsurface = weight(1.0)

    def principled_lobes(self, node):
        base_color = self.input_value(node, "base_color")
        metallic = self.input_float(node, "metallic")
        transmission = self.input_float(node, "transmission_weight")
        alpha = self.input_float(node, "alpha")
        specular = self.input_float(node, "specular_ior_level")
        specular_tint = self.input_value(node, "specular_tint")
        ior = self.input_constant(node, "ior", 1.5)
        beckmann = distribution_is_beckmann(node)

        # The diffuse part under the dielectric coating. A specular level of a half is the
        # Fresnel reflectance of the index of refraction.
        base = diffuse_lobes(base_color)
        if specular.is_constant:
            base.dielectric = constant(fclamp(specular.x * F(2.0), F(0.0), F(1.0)))
        else:
            base.dielectric = self.clamp_value(scaled(specular, 2.0), 0.0, 1.0)
        base.w_rough = weight(1.0)
        base.ior = ior
        base.has_ior = True

        subsurface = self.input_float(node, "subsurface_weight")
        if not is_constant(subsurface, 0.0):
            radius = self.input_constant3(node, "subsurface_radius", float3(1.0, 0.2, 0.1))
            self.set_subsurface(
                base, radius,
                self.multiply(subsurface, self.input_float(node, "subsurface_scale")))
            base.subsurface_method = node["subsurface_method"]
            base.subsurface_ior = ior
            if base.subsurface_method == "random_walk_skin":
                base.subsurface_ior = self.input_constant(node, "subsurface_ior", 1.4)
            base.subsurface_anisotropy = self.input_constant(node, "subsurface_anisotropy", 0.0)
            if not subsurface.is_constant or subsurface.x < 1.0:
                self.note_node(node, "a subsurface weight below one is a shorter scattering "
                                     "radius, not a mix with a diffuse BSDF")

        result = base
        if not is_constant(transmission, 0.0):
            # Cycles tints the light at each of the two interfaces with the square root.
            glass = Lobes()
            glass.set_weights(weight(1.0), "w_surface", "w_body", "w_rest", "w_refraction",
                              "w_rough")
            glass.refraction = constant(1.0)
            glass.dielectric = base.dielectric
            glass.refraction_color = not_scalar(self.op(OP_POWER, base_color, constant(0.5)))
            glass.ior = ior
            glass.has_ior = True
            result = self.mix_lobes(base, glass, transmission)
        if not is_constant(metallic, 0.0):
            metal = Lobes()
            metal.set_weights(weight(1.0), "w_surface", "w_body", "w_conductor", "w_rough")
            metal.conductor = constant(1.0)
            metal.conductor_color = base_color
            metal.conductor_edge_color = not_scalar(self.multiply(base_color, specular_tint))
            result = self.mix_lobes(result, metal, metallic)
        result = result.copy()

        self.set_roughness(result, node, "anisotropic", True)
        result.beckmann = result.beckmann or beckmann

        sheen = self.input_float(node, "sheen_weight")
        if not is_constant(sheen, 0.0):
            # The fuzz of MoonRay is about ten times as bright as the sheen of Cycles.
            result.fuzz = scaled(sheen, 0.1)
            result.fuzz_color = self.input_value(node, "sheen_tint")
            result.fuzz_roughness = self.input_float(node, "sheen_roughness")
            result.w_fuzz = weight(1.0)
        coat = self.input_float(node, "coat_weight")
        if not is_constant(coat, 0.0):
            result.coat = coat
            result.coat_roughness = self.input_float(node, "coat_roughness")
            result.coat_ior = self.input_constant(node, "coat_ior", 1.5)
            result.w_coat = weight(1.0)
        strength = self.input_float(node, "emission_strength")
        emission = self.multiply(self.input_value(node, "emission_color"), strength)
        if not is_constant(emission, 0.0):
            result.emission = not_scalar(emission)
        self.set_normal(result, node)

        if not is_constant(alpha, 1.0):
            result = self.mix_lobes(Lobes(), result, alpha)
        return result

    def closure(self, output):
        key = (output, self.ray_of(output.parent))
        lobes = self.closures.get(key)
        if lobes is None:
            lobes = self.closures[key] = self.evaluate_closure(output)
        return lobes.copy()

    def input_closure(self, node, name):
        sock = find_input(node, name)
        if sock is None or sock.link is None:
            # Nothing connected: black.
            return diffuse_lobes(constant3(ZERO3))
        return self.closure(sock.link)

    def evaluate_closure(self, output):
        node = output.parent
        method = _CLOSURES.get(node.type.name)
        if method is None:
            self.note_node(node, "a closure without a counterpart, it is black")
            return diffuse_lobes(constant3(ZERO3))
        return getattr(self, method)(node)

    def diffuse_closure(self, node):
        # The rough diffuse BSDF of MoonRay is a fifth darker than the one of Cycles, the plain
        # one is closer to it.
        lobes = diffuse_lobes(self.input_value(node, "color"))
        self.set_normal(lobes, node)
        return lobes

    def glossy_closure(self, node):
        color = self.input_value(node, "color")
        lobes = self.glossy_lobes(color, color, False)
        self.set_roughness(lobes, node, "anisotropy", False)
        lobes.beckmann = lobes.beckmann or distribution_is_beckmann(node)
        self.set_normal(lobes, node)
        return lobes

    def metallic_closure(self, node):
        edge_tint = self.input_value(node, "edge_tint")
        lobes = self.glossy_lobes(self.input_value(node, "color"), edge_tint, True)
        self.set_roughness(lobes, node, "anisotropy", False)
        lobes.beckmann = lobes.beckmann or distribution_is_beckmann(node)
        self.set_normal(lobes, node)
        return lobes

    def glass_closure(self, node):
        lobes = Lobes()
        lobes.set_weights(weight(1.0), "w_surface", "w_body", "w_rest", "w_refraction")
        lobes.refraction = constant(1.0)
        lobes.refraction_color = self.input_value(node, "color")
        # The color of the glass of Cycles is on its reflection too, which MoonRay can only
        # weight.
        if node.type.name == "refraction_bsdf":
            lobes.dielectric = constant(0.0)
        else:
            lobes.dielectric = self.clamp_factor(
                self.to_float(lobes.refraction_color, CHANNEL_LUMINANCE))
        lobes.w_rough = weight(1.0)
        lobes.roughness = self.input_float(node, "roughness")
        lobes.ior = self.input_constant(node, "IOR", 1.5)
        lobes.has_ior = True
        lobes.has_distribution = True
        lobes.beckmann = distribution_is_beckmann(node)
        self.set_normal(lobes, node)
        return lobes

    def transparent_closure(self, node):
        # Mixed with other materials by their presence.
        lobes = Lobes()
        color = constant(1.0)
        if node.type.name == "transparent_bsdf":
            color = self.input_value(node, "color")
            if not color.scalar and not (color.is_constant and is_uniform(color.scale)):
                self.note_node(node, "colored transparency has no counterpart, it has the mean "
                                     "of the color")
            color = self.to_float(color, CHANNEL_AVERAGE)
        else:
            self.note_node(node, "no counterpart in MoonRay, it is transparent")
        # What is left of the surface is black.
        lobes.set_weights(mix_weight(weight(1.0), weight(0.0), color), "w_surface", "w_body",
                          "w_rest", "w_diffuse_part", "w_diffuse")
        lobes.only_transparent = True
        return lobes

    def translucent_closure(self, node):
        lobes = Lobes()
        lobes.set_weights(weight(1.0), "w_surface", "w_body", "w_rest", "w_diffuse_part",
                          "w_translucent")
        lobes.translucent = constant(1.0)
        lobes.translucent_color = self.input_value(node, "color")
        self.set_normal(lobes, node)
        return lobes

    def emission_closure(self, node):
        lobes = diffuse_lobes(constant3(ZERO3))
        strength = self.input_float(node, "strength")
        lobes.emission = not_scalar(self.multiply(self.input_value(node, "color"), strength))
        lobes.only_emission = True
        return lobes

    def subsurface_closure(self, node):
        lobes = diffuse_lobes(self.input_value(node, "color"))
        radius = self.input_constant3(node, "radius", float3(1.0, 0.2, 0.1))
        self.set_subsurface(lobes, radius, self.input_float(node, "scale"))
        lobes.subsurface_method = node["method"]
        lobes.subsurface_ior = self.input_constant(node, "subsurface_ior", 1.4)
        lobes.subsurface_anisotropy = self.input_constant(node, "subsurface_anisotropy", 0.0)
        self.set_normal(lobes, node)
        return lobes

    def sheen_closure(self, node):
        lobes = diffuse_lobes(constant3(ZERO3))
        lobes.fuzz = constant(0.1)
        lobes.fuzz_color = self.input_value(node, "color")
        lobes.fuzz_roughness = self.input_float(node, "roughness")
        lobes.w_fuzz = weight(1.0)
        self.set_normal(lobes, node)
        return lobes

    def toon_closure(self, node):
        self.note_node(node, "no counterpart is exported, it is a diffuse BSDF of its color")
        lobes = diffuse_lobes(self.input_value(node, "color"))
        if find_input(node, "normal") is not None:
            self.set_normal(lobes, node)
        return lobes

    def mix_closure(self, node):
        factor = self.input_float(node, "fac")
        b = self.input_closure(node, "closure2")
        a = self.input_closure(node, "closure1")
        return self.mix_lobes(a, b, factor)

    def add_lobes(self, node):
        """One material can't reflect more than all the light. Emission is simply added; two
        BSDFs each cover half of the surface with twice their color, which is their sum as long
        as the colors can be doubled.
        """
        a = self.input_closure(node, "closure1")
        b = self.input_closure(node, "closure2")
        if a.only_emission and not b.only_emission:
            a, b = b, a
        if b.only_emission:
            a.emission = not_scalar(self.add(a.emission, b.emission))
            return a
        if a.only_transparent and not b.only_transparent:
            a, b = b, a
        if (b.only_transparent and weight_is(b.w_surface, 0.0) and a.leaf_glossy and
                a.conductor.is_constant):
            # All the light passes and a part of it is reflected on top of that: of 1 + g parts,
            # g are a full reflection.
            g = a.conductor.x
            a.w_conductor = weight(1.0)
            a.set_weights(weight(0.0), "w_rest", "w_diffuse_part", "w_diffuse")
            a.conductor = constant(1.0)
            return self.mix_lobes(b, a, constant(g / (F(1.0) + g)))
        for lobes in (a, b):
            for name in ("albedo", "translucent_color", "refraction_color", "emission",
                         "hair_front", "hair_back", "hair_second"):
                setattr(lobes, name, scaled(getattr(lobes, name), 2.0))
            lobes.hair_front_most = lobes.hair_front_most * F(2.0)
            lobes.hair_back_most = lobes.hair_back_most * F(2.0)
            if lobes.leaf_glossy and lobes.conductor.is_constant and lobes.conductor.x <= 0.5:
                # Twice the weight of the white conductor.
                amount = F(2.0) * lobes.conductor.x
                lobes.conductor = constant(amount)
                lobes.w_conductor = weight(amount)
                lobes.set_weights(weight(F(1.0) - amount), "w_rest", "w_diffuse_part",
                                  "w_diffuse")
            elif not weight_is(lobes.w_conductor, 0.0):
                self.note_node(node, "the glossy part of an added BSDF is half as strong")
        return self.mix_lobes(a, b, constant(0.5))

    # Hair.

    def hair_closure(self, node):
        lobes = Lobes()
        lobes.set_weights(weight(1.0), "w_surface", "w_hair")
        lobes.hair = constant(1.0)
        color = self.input_value(node, "color")
        transmission = node["component"] == "transmission"
        v = self.input_constant(node, "roughness_v", 1.0)
        u = self.input_constant(node, "roughness_u", 0.5)
        factors = hair_factors(transmission, u, v)
        # In a head of hair the fibers light each other, which makes it a little brighter than
        # the sheet the factors were measured on.
        bulk = F(0.88)
        lobes.hair_front = not_scalar(scaled(color, factors[0] * bulk))
        lobes.hair_back = not_scalar(scaled(color, factors[1] * bulk))
        lobes.hair_front_most = reduce_max(lobes.hair_front.scale)
        lobes.hair_back_most = reduce_max(lobes.hair_back.scale)
        return lobes

    def principled_hair_closure(self, node):
        """The fiber of Chiang et al., which MoonRay's hair is as well: the color is what the
        fiber absorbs, by the same formula in both.
        """
        lobes = Lobes()
        lobes.set_weights(weight(1.0), "w_surface", "w_hair", "w_hair_r", "w_hair_tt")
        lobes.hair = constant(1.0)
        lobes.hair_principled = True
        if node["model"] != "Chiang":
            self.note_node(node, "the model of Huang has no counterpart, the one of Chiang is "
                                 "used")

        roughness = fclamp(self.input_constant(node, "roughness", 0.3), F(0.001), F(1.0))
        radial = fclamp(self.input_constant(node, "radial_roughness", 0.3), F(0.01), F(1.0))
        coat = fclamp(self.input_constant(node, "coat", 0.0), F(0.0), F(1.0))
        lobes.hair_roughness = constant(roughness * (F(1.0) - coat))
        lobes.hair_back_roughness = constant(F(0.5) * roughness)
        lobes.hair_second_roughness = fmin(F(2.0) * roughness, F(1.0))
        lobes.hair_azimuthal_roughness = constant(radial)
        lobes.hair_offset = self.input_constant(node, "offset", F(2.0) * M_PI_F / F(180.0))
        lobes.hair_ior = self.input_constant(node, "ior", 1.55)
        lobes.hair_front = lobes.hair_back = lobes.hair_second = constant3(ONE3)

        # The absorption for a color, and back.
        r2 = radial * radial
        scale = (F(5.969) - F(0.215) * radial + F(2.532) * r2 - F(10.73) * r2 * radial +
                 F(5.574) * r2 * r2 + F(0.245) * r2 * r2 * radial)

        def absorption_of(color):
            sigma = div3(map3(flog, max3(color, float3(1e-5))), scale)
            return map3(lambda s: s * s, sigma)

        def color_of(sigma):
            return map3(lambda s: fexp(-fsqrt(s) * scale), max3(sigma, ZERO3))

        parametrization = node["parametrization"]
        if parametrization == "Melanin concentration":
            melanin = -flog(fmax(F(1.0) - self.input_constant(node, "melanin", 0.8), F(0.0001)))
            redness = self.input_constant(node, "melanin_redness", 1.0)
            tint = self.input_constant3(node, "tint", ONE3)
            sigma = add3(
                add3(scale3(float3(0.506, 0.841, 1.653), melanin * (F(1.0) - redness)),
                     scale3(float3(0.343, 0.733, 1.924), melanin * redness)),
                absorption_of(tint))
            lobes.hair_color = constant3(color_of(sigma))
        elif parametrization == "Absorption coefficient":
            lobes.hair_color = constant3(color_of(self.input_constant3(
                node, "absorption_coefficient", float3(0.245531, 0.52, 1.365))))
        else:
            lobes.hair_color = self.input_value(node, "color")
        if (is_linked(node, "random_color") or is_linked(node, "random_roughness") or
                self.input_constant(node, "random_color", 0.0) != 0.0 or
                self.input_constant(node, "random_roughness", 0.0) != 0.0):
            self.note_node(node, "the random color and roughness per fiber are not exported")
        return lobes


# Methods of the writer by the type of the node.
_CLOSURES = {
    "principled_bsdf": "principled_lobes",
    "diffuse_bsdf": "diffuse_closure",
    "glossy_bsdf": "glossy_closure",
    "metallic_bsdf": "metallic_closure",
    "glass_bsdf": "glass_closure",
    "refraction_bsdf": "glass_closure",
    "transparent_bsdf": "transparent_closure",
    "ray_portal_bsdf": "transparent_closure",
    "holdout": "transparent_closure",
    "translucent_bsdf": "translucent_closure",
    "emission": "emission_closure",
    "subsurface_scattering": "subsurface_closure",
    "sheen_bsdf": "sheen_closure",
    "hair_bsdf": "hair_closure",
    "principled_hair_bsdf": "principled_hair_closure",
    "toon_bsdf": "toon_closure",
    "mix_closure": "mix_closure",
    "add_closure": "add_lobes",
}
