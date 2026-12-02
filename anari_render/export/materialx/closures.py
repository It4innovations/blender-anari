# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The closures of a surface as a surface shader of MaterialX.

The closure tree of Cycles is first flattened into weighted terms: BSDFs of the MaterialX
physically based library, Principled BSDFs, emission colors and transparency. A Mix Shader scales
the terms of its two sides by 1 - fac and fac, an Add Shader joins them.

The terms then become one surface shader:

- Without a Principled BSDF: a ``surface`` node, whose BSDF is the sum of the weighted BSDFs and
  whose opacity is one minus the weight of the transparency. The opacity of MaterialX cuts the
  whole surface out, so the BSDFs and the emission are divided by it.
- With Principled BSDFs: each is an ``open_pbr_surface``, and the other BSDFs together a
  ``surface``; the surface shaders are mixed by their weights. A surface shader can't be scaled
  or added to another one: a Principled BSDF which is added to another BSDF can't be exported.
  What is left of a total weight below one is a surface which does not scatter; the emission goes
  to it, or to one of the shaders.
"""

from __future__ import annotations

import math

from .nodes import ONE, ZERO, describe
from .values import (
    BSDF, COLOR3, EDF, EPSILON, SURFACE, VECTOR2, ExportError, Value, constant, same)

TWO_PI = constant(2.0 * math.pi)

# Inputs of open_pbr_surface whose value is the default, they are left out.
_OPEN_PBR_DEFAULTS = {
    "base_color": (0.8, 0.8, 0.8), "base_diffuse_roughness": 0.0, "base_metalness": 0.0,
    "specular_weight": 1.0, "specular_color": (1.0, 1.0, 1.0), "specular_roughness": 0.3,
    "specular_ior": 1.5, "specular_roughness_anisotropy": 0.0, "transmission_weight": 0.0,
    "transmission_color": (1.0, 1.0, 1.0), "transmission_dispersion_scale": 0.0,
    "transmission_dispersion_abbe_number": 20.0, "subsurface_weight": 0.0,
    "subsurface_color": (0.8, 0.8, 0.8), "subsurface_radius": 1.0,
    "subsurface_radius_scale": (1.0, 0.5, 0.25), "subsurface_scatter_anisotropy": 0.0,
    "fuzz_weight": 0.0, "fuzz_color": (1.0, 1.0, 1.0), "fuzz_roughness": 0.5,
    "coat_weight": 0.0, "coat_color": (1.0, 1.0, 1.0), "coat_roughness": 0.0, "coat_ior": 1.6,
    "thin_film_weight": 0.0, "thin_film_thickness": 0.5, "thin_film_ior": 1.4,
    "emission_luminance": 0.0, "emission_color": (1.0, 1.0, 1.0), "geometry_opacity": 1.0,
}

_BEAMS = frozenset(("beckmann", "ashikhmin_shirley"))


def _is_default(name, value):
    default = _OPEN_PBR_DEFAULTS.get(name)
    if default is None or not value.is_const:
        return False
    const = value.const if isinstance(value.const, tuple) else (value.const,)
    default = default if isinstance(default, tuple) else (default,)
    return all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(const, default))


class Shading:
    """Weighted terms: (weight, kind, payload) with the kinds "bsdf" (a BSDF value),
    "principled" (the node), "emission" (a color) and "transparent" (a float).

    `unit`: the weights of the scattering and transparent terms sum to exactly one. `empty`:
    there are no such terms. `bound`: the largest sum of their weights there can be.
    """

    __slots__ = ("terms", "unit", "empty", "bound")

    def __init__(self, terms=(), unit=False, empty=True, bound=0.0):
        self.terms = list(terms)
        self.unit = unit
        self.empty = empty
        self.bound = bound

    @classmethod
    def single(cls, kind, payload):
        if kind == "emission":
            return cls([(ONE, kind, payload)])
        return cls([(ONE, kind, payload)], unit=True, empty=False, bound=1.0)


class ClosureNodes:
    """Needs what ValueNodes needs, and is mixed with it."""

    def init_closures(self):
        self.shadings = {}

    # The closure tree.

    def closure_input(self, node, name):
        sock = node.inputs.get(name)
        if sock is None or sock.link is None:
            return Shading()
        return self.closure(sock.link)

    def scaled(self, shading, weight):
        b = self.b
        return [(b.mul(w, weight), kind, payload) for w, kind, payload in shading.terms]

    def closure(self, output):
        shading = self.shadings.get(output)
        if shading is not None:
            return shading
        if output in self.visiting:
            raise ExportError("the graph has a cycle")
        self.visiting.add(output)
        node = output.parent
        name = node.type.name
        if name == "mix_closure":
            shading = self.mix_closure(node)
        elif name == "add_closure":
            first = self.closure_input(node, "closure1")
            second = self.closure_input(node, "closure2")
            shading = Shading(first.terms + second.terms,
                              (first.unit and second.empty) or (first.empty and second.unit),
                              first.empty and second.empty, first.bound + second.bound)
        elif name == "principled_bsdf":
            shading = self.principled_terms(node)
        elif name == "emission":
            color = self.b.mul(self.input(node, "color"), self.input(node, "strength"))
            shading = Shading.single("emission", color)
        elif name == "transparent_bsdf":
            shading = self.transparent_terms(node)
        else:
            method = _BSDFS.get(name)
            if method is None:
                self.unsupported(node)
            shading = Shading.single("bsdf", getattr(self, method)(node))
        self.visiting.discard(output)
        self.shadings[output] = shading
        return shading

    def mix_closure(self, node):
        b = self.b
        fac = b.saturate(self.input(node, "fac"))
        first = self.closure_input(node, "closure1")
        second = self.closure_input(node, "closure2")
        if fac.equals(0.0):
            return first
        if fac.equals(1.0):
            return second
        terms = self.scaled(first, b.one_minus(fac)) + self.scaled(second, fac)
        return Shading(terms, first.unit and second.unit, first.empty and second.empty,
                       max(first.bound, second.bound))

    def principled_terms(self, node):
        """The Principled BSDF is mixed with transparency by its alpha."""
        b = self.b
        alpha = b.saturate(self.input(node, "alpha"))
        if alpha.equals(1.0):
            return Shading.single("principled", node)
        terms = [(alpha, "principled", node), (b.one_minus(alpha), "transparent", ONE)]
        return Shading(terms, unit=True, empty=False, bound=1.0)

    def transparent_terms(self, node):
        b = self.b
        color = self.input(node, "color")
        if not (color.is_const and len(set(color.const)) == 1):
            self.note("the color of a Transparent BSDF is its average")
        amount = b.dot(color, constant((1.0 / 3.0,) * 3))
        shading = Shading.single("transparent", amount)
        # What is not let through is black.
        shading.unit = amount.equals(1.0)
        return shading

    # BSDFs.

    def roughness(self, node, name="roughness"):
        """The roughness of Cycles is the square root of the alpha of the microfacets."""
        roughness = self.b.saturate(self.input(node, name))
        return self.b.mul(roughness, roughness)

    def alpha(self, alpha, anisotropy=None, aspect=False):
        """The alphas along the tangent and the bitangent, as a vector2.

        `aspect`: the anisotropy of the Principled and the Metallic BSDF, which keeps the product
        of the alphas; else the one of the Glossy and the Glass BSDF.
        """
        b = self.b
        if anisotropy is None or anisotropy.equals(0.0):
            return b.combine(VECTOR2, (alpha, alpha))
        if aspect:
            ratio = b.sqrt(b.sub(ONE, b.mul(b.saturate(anisotropy), constant(0.9))))
            return b.combine(VECTOR2, (b.div(alpha, ratio), b.mul(alpha, ratio)))
        a = b.clamp(anisotropy, -0.99, 0.99)
        wider = b.sub(ONE, a)
        narrower = b.add(ONE, a)
        positive = (b.mul(alpha, wider), b.div(alpha, wider))
        negative = (b.div(alpha, narrower), b.mul(alpha, narrower))
        return b.combine(VECTOR2, [b.select("ifgreatereq", a, ZERO, p, n)
                                   for p, n in zip(positive, negative)])

    def tangent(self, node, normal, rotation_name, tangent_name="tangent"):
        """The tangent input, rotated about the normal by the rotation input (in turns); None for
        the tangent of the surface."""
        b = self.b
        tangent = self.tangent_input(node, tangent_name)
        if tangent is None:
            self.note("the tangent of anisotropic reflection is the one of the default UV map")
        rotation = self.input(node, rotation_name)
        if rotation.equals(0.0):
            return tangent
        return self.rotate_axis(tangent or self.default_tangent(),
                                normal or self.default_normal(), b.mul(rotation, TWO_PI))

    def check_distribution(self, node):
        if node["distribution"] in _BEAMS:
            self.note("the microfacet distribution of {:s} is GGX".format(describe(node)))

    def anisotropic_inputs(self, node, aspect=False):
        normal = self.normal_input(node, "normal")
        anisotropy = self.input(node, "anisotropy")
        roughness = self.alpha(self.roughness(node), anisotropy, aspect)
        tangent = None if anisotropy.equals(0.0) else self.tangent(node, normal, "rotation")
        return [("roughness", roughness), ("normal", normal), ("tangent", tangent)]

    def thin_film_inputs(self, node):
        thickness = self.input(node, "thin_film_thickness")
        if thickness.equals(0.0):
            return []
        return [("thinfilm_thickness", thickness),
                ("thinfilm_ior", self.input(node, "thin_film_ior"))]

    def diffuse_bsdf(self, node):
        return self.b.node("oren_nayar_diffuse_bsdf", BSDF, (
            ("color", self.input(node, "color")),
            ("roughness", self.b.saturate(self.input(node, "roughness"))),
            ("normal", self.normal_input(node, "normal"))))

    def glossy_bsdf(self, node):
        self.check_distribution(node)
        color = self.input(node, "color")
        return self.b.node("generalized_schlick_bsdf", BSDF, [
            ("color0", color), ("color90", color)] + self.anisotropic_inputs(node))

    def metallic_bsdf(self, node):
        self.check_distribution(node)
        inputs = self.anisotropic_inputs(node, aspect=True) + self.thin_film_inputs(node)
        if node["fresnel_type"] == "physical_conductor":
            b = self.b
            return b.node("conductor_bsdf", BSDF, [
                ("ior", b.convert(self.input(node, "ior"), COLOR3)),
                ("extinction", b.convert(self.input(node, "k"), COLOR3))] + inputs)
        return self.b.node("generalized_schlick_bsdf", BSDF, [
            ("color0", self.input(node, "color")),
            ("color82", self.input(node, "edge_tint"))] + inputs)

    def glass_bsdf(self, node):
        self.check_distribution(node)
        return self.b.node("dielectric_bsdf", BSDF, [
            ("tint", self.input(node, "color")), ("ior", self.input(node, "IOR"))] +
            self.anisotropic_inputs(node) + self.thin_film_inputs(node) +
            [("scatter_mode", "RT")])

    def refraction_bsdf(self, node):
        self.check_distribution(node)
        alpha = self.roughness(node)
        return self.b.node("dielectric_bsdf", BSDF, (
            ("tint", self.input(node, "color")), ("ior", self.input(node, "IOR")),
            ("roughness", self.alpha(alpha)), ("normal", self.normal_input(node, "normal")),
            ("scatter_mode", "T")))

    def translucent_bsdf(self, node):
        return self.b.node("translucent_bsdf", BSDF, (
            ("color", self.input(node, "color")), ("normal", self.normal_input(node, "normal"))))

    def sheen_bsdf(self, node):
        if node["distribution"] != "microfiber":
            self.note("the Ashikhmin sheen is the one of Conty and Kulla")
        return self.b.node("sheen_bsdf", BSDF, (
            ("color", self.input(node, "color")),
            ("roughness", self.b.saturate(self.input(node, "roughness"))),
            ("normal", self.normal_input(node, "normal")),
            ("mode", "zeltner" if node["distribution"] == "microfiber" else None)))

    def subsurface_bsdf(self, node):
        b = self.b
        radius = b.mul(b.convert(self.input(node, "radius"), COLOR3), self.input(node, "scale"))
        return b.node("subsurface_bsdf", BSDF, (
            ("color", self.input(node, "color")), ("radius", radius),
            ("anisotropy", self.input(node, "subsurface_anisotropy")),
            ("normal", self.normal_input(node, "normal"))))

    # The Principled BSDF.

    def open_pbr(self, node, opacity, extra_emission=None):
        """The Principled BSDF as an open_pbr_surface."""
        b = self.b
        inputs = []

        def put(name, value):
            if value is not None and not (isinstance(value, Value) and
                                          _is_default(name, value)):
                inputs.append((name, value))

        def get(name):
            return self.input(node, name)

        base_color = get("base_color")
        normal = self.normal_input(node, "normal")
        put("base_color", base_color)
        put("base_metalness", get("metallic"))
        put("base_diffuse_roughness", get("diffuse_roughness"))
        put("specular_weight", b.mul(b.maximum(get("specular_ior_level"), ZERO), constant(2.0)))
        put("specular_color", get("specular_tint"))
        roughness = b.saturate(get("roughness"))
        anisotropic = b.saturate(get("anisotropic"))
        if not anisotropic.equals(0.0):
            # The ratio of the alphas of Cycles is 1 - 0.9 anisotropic, the one of OpenPBR 1 -
            # its anisotropy. Cycles keeps the product of the alphas, OpenPBR makes it smaller
            # by k = 2 (1 - a) / (1 + (1 - a)^2): the roughness is divided by k^(1/4).
            amount = b.mul(anisotropic, constant(0.9))
            rest = b.one_minus(amount)
            k = b.div(b.mul(rest, constant(2.0)), b.add(ONE, b.mul(rest, rest)))
            roughness = b.minimum(b.mul(roughness, b.power(k, constant(-0.25))), ONE)
            put("specular_roughness_anisotropy", amount)
            put("geometry_tangent", self.tangent(node, normal, "anisotropic_rotation"))
        put("specular_roughness", roughness)
        put("specular_ior", get("ior"))

        transmission = get("transmission_weight")
        put("transmission_weight", transmission)
        if not transmission.equals(0.0):
            put("transmission_color", base_color)
            put("transmission_dispersion_scale", get("transmission_dispersion_scale"))
            put("transmission_dispersion_abbe_number",
                get("transmission_dispersion_abbe_number"))

        subsurface = get("subsurface_weight")
        put("subsurface_weight", subsurface)
        if not subsurface.equals(0.0):
            put("subsurface_color", base_color)
            put("subsurface_radius", get("subsurface_scale"))
            put("subsurface_radius_scale", b.convert(get("subsurface_radius"), COLOR3))
            put("subsurface_scatter_anisotropy", get("subsurface_anisotropy"))

        sheen = get("sheen_weight")
        put("fuzz_weight", sheen)
        if not sheen.equals(0.0):
            put("fuzz_color", get("sheen_tint"))
            put("fuzz_roughness", get("sheen_roughness"))

        coat = get("coat_weight")
        put("coat_weight", coat)
        if not coat.equals(0.0):
            put("coat_color", get("coat_tint"))
            put("coat_roughness", get("coat_roughness"))
            put("coat_ior", get("coat_ior"))
            put("geometry_coat_normal", self.normal_input(node, "coat_normal"))

        thickness = get("thin_film_thickness")
        if not thickness.equals(0.0):
            # Nanometers in Cycles, micrometers in OpenPBR.
            put("thin_film_weight", ONE)
            put("thin_film_thickness", b.mul(thickness, constant(0.001)))
            put("thin_film_ior", get("thin_film_ior"))

        color = get("emission_color")
        strength = get("emission_strength")
        if extra_emission is not None:
            color = b.add(b.mul(color, strength), extra_emission)
            strength = ONE
        if not strength.equals(0.0):
            put("emission_color", color)
            put("emission_luminance", strength)

        put("geometry_opacity", opacity)
        if self.is_linked(node, "thin_wall"):
            self.note("the Thin Wall of {:s} is linked, the surface is not thin".format(
                describe(node)))
        elif node["thin_wall"]:
            inputs.append(("geometry_thin_walled", True))
        put("geometry_normal", normal)
        return b.node("open_pbr_surface", SURFACE, inputs)

    # The surface shader.

    def surface_shader(self, shading):
        b = self.b
        transparency = ZERO
        emission = None
        scattering = []
        for weight, kind, payload in shading.terms:
            if kind == "transparent":
                transparency = b.add(transparency, b.mul(weight, payload))
            elif kind == "emission":
                term = b.mul(payload, weight)
                emission = term if emission is None else b.add(emission, term)
            else:
                scattering.append((weight, kind, payload))
        if emission is not None and emission.equals(0.0):
            emission = None
        opacity = b.maximum(b.one_minus(transparency), ZERO)
        safe_opacity = b.maximum(opacity, constant(EPSILON))

        def share(weight):
            """The weight relative to the opacity."""
            if opacity.equals(1.0):
                return weight
            if same(weight, opacity) or (shading.unit and len(scattering) == 1):
                return ONE
            return b.div(weight, safe_opacity)

        def emitted(divisor=ONE):
            if emission is None:
                return None
            return b.node("uniform_edf", EDF, (
                ("color", b.div(emission, b.mul(safe_opacity, divisor))),))

        surface_opacity = None if opacity.equals(1.0) else opacity
        if not any(kind == "principled" for _, kind, _ in scattering):
            bsdf = self.weighted_bsdf([(share(w), payload) for w, _, payload in scattering])
            return b.node("surface", SURFACE, (("bsdf", bsdf), ("edf", emitted()),
                                               ("opacity", surface_opacity)))

        if shading.bound > 1.0 + 1e-6:
            raise ExportError("a Principled BSDF is added to another BSDF, MaterialX can't add "
                              "surface shaders")
        components = []
        lobes = []
        total = ZERO
        for weight, kind, payload in scattering:
            share_of = share(weight)
            total = b.add(total, share_of)
            if kind == "principled":
                components.append([share_of, "principled", payload])
            else:
                lobes.append((share_of, payload))
        if len(lobes) == 1:
            components.append([lobes[0][0], "lobes", lobes[0][1]])
        elif lobes:
            lobe_share = ZERO
            for share_of, _ in lobes:
                lobe_share = b.add(lobe_share, share_of)
            safe_share = b.maximum(lobe_share, constant(EPSILON))
            bsdf = self.weighted_bsdf([(b.div(s, safe_share), payload) for s, payload in lobes])
            components.append([lobe_share, "lobes", bsdf])
        remainder = None if shading.unit else b.maximum(b.one_minus(total), ZERO)
        if remainder is not None and remainder.equals(0.0):
            remainder = None
        if remainder is not None:
            components.append([remainder, "rest", None])

        # The emission goes to the last component which can take it.
        emission_target = None
        if emission is not None:
            for component in reversed(components):
                if component[1] in {"rest", "lobes"}:
                    emission_target = component
                    break
            if emission_target is None:
                emission_target = components[0]

        shaders = []
        for component in components:
            share_of, kind, payload = component
            divisor = b.maximum(share_of, constant(EPSILON))
            if kind == "principled":
                extra = None
                if component is emission_target:
                    extra = b.div(emission, b.mul(safe_opacity, divisor))
                shader = self.open_pbr(payload, surface_opacity, extra)
            else:
                edf = emitted(divisor) if component is emission_target else None
                shader = b.node("surface", SURFACE, (("bsdf", payload), ("edf", edf),
                                                     ("opacity", surface_opacity)))
            shaders.append((share_of, shader))

        # Mixed one after the other: the k-th shader by its share of the shares so far. With the
        # remainder, or for a unit sum, all shares together are one.
        accumulated, result = shaders[0]
        for index, (share_of, shader) in enumerate(shaders[1:], 1):
            accumulated = b.add(accumulated, share_of)
            if index == len(shaders) - 1 and (shading.unit or remainder is not None):
                t = share_of
            else:
                t = b.div(share_of, b.maximum(accumulated, constant(EPSILON)))
            result = b.mix(result, shader, t)
        return result

    def weighted_bsdf(self, terms):
        """The sum of BSDFs times their weights, None for no terms."""
        b = self.b
        result = None
        for weight, bsdf in terms:
            if weight.equals(0.0):
                continue
            if not weight.equals(1.0):
                bsdf = b.node("multiply", BSDF, (("in1", bsdf), ("in2", weight)))
            result = bsdf if result is None else b.node("add", BSDF, (("in1", result),
                                                                     ("in2", bsdf)))
        return result


# Methods for the BSDF nodes which are one BSDF of MaterialX.
_BSDFS = {
    "diffuse_bsdf": "diffuse_bsdf",
    "glossy_bsdf": "glossy_bsdf",
    "metallic_bsdf": "metallic_bsdf",
    "glass_bsdf": "glass_bsdf",
    "refraction_bsdf": "refraction_bsdf",
    "translucent_bsdf": "translucent_bsdf",
    "sheen_bsdf": "sheen_bsdf",
    "subsurface_scattering": "subsurface_bsdf",
}
