# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The lobes as materials of MoonRay, and the root of a shader."""

from __future__ import annotations

from .closures import ClosureWriter, weight_is
from .float3 import (
    F, M_1_PI_F, M_PI_F, ZERO3, div3, fclamp, fexp, fmax, fmin, fpow, fsqrt,
    map3, max3, mix, number, reduce_max, scale3, sqr)
from .values import (
    CHANNEL_MAX, OP_DIVIDE, OP_MAXIMUM, OP_POWER, RAY_CAMERA, RAY_DIFFUSE, RAY_GLOSSY, RAY_NUM,
    RAY_SHADOW, RAY_SINGULAR, constant, constant3, is_constant, not_scalar, scaled)

# How much the exponent of the saturation grows with what a fiber sends on, measured on orange
# hair whose transmission is 1.2 and 1.6 times its color.
HAIR_SATURATION = F(1.5)

# Subsurface scattering.
#
# Cycles and MoonRay both take a surface albedo and a radius for each channel, and mean different
# lengths with the radius:
#
#  - The random walk of MoonRay scatters in a volume with the mean free path radius / 3 * s(A),
#    s(A) = 1.9 - A + 3.5 (A - 0.8)^2 for the albedo A (Chiang et al., Practical and Controllable
#    Subsurface Scattering for Production Path Tracing).
#  - The random walk of Cycles has the radius itself as the mean free path, its older random walk
#    and its diffusion profile the radius / (4 pi), and its random walk for skin the radius times
#    the sqrt(3 (1 - alpha')) of the dipole whose reflectance is the albedo. An anisotropic phase
#    function is the isotropic one of a longer mean free path.
#  - The normalized diffusion of MoonRay has the profile of Christensen and Burley with
#    d = radius / (3.5 + 100 (A - 0.33)^4), the one of Cycles d = radius / (4 pi).
#
# The single scattering albedo follows from the surface albedo in both renderers by fits which
# agree to a percent.


def subsurface_absorption(A):
    """1 - the single scattering albedo of an isotropic volume with the surface albedo A (van de
    Hulst, as fitted by Chiang et al.).
    """
    return sqr(F(4.20863) * A - fsqrt(F(9.59217) + F(41.6808) * A + F(17.7126) * A * A) +
               F(4.09712))


def subsurface_dipole_factor(A, ior):
    """sqrt(3 (1 - alpha')) of the dipole of Jensen et al. with the diffuse reflectance A under a
    surface with an index of refraction, found by bisection in as many steps as Cycles takes.
    """
    if A < F(1e-4):
        return fsqrt(F(3.0))
    if A >= F(0.995):
        return fsqrt(F(3.0) * F(1e-6))
    inv_eta = F(1.0) / ior
    F_dr = inv_eta * (F(-1.440) * inv_eta + F(0.710)) + F(0.668) + F(0.0636) * ior
    boundary = (F(4.0) / F(3.0)) * (F(1.0) + F_dr) / (F(1.0) - F_dr)
    low = F(0.0)
    high = F(1.0)
    alpha = F(0.5)
    for _ in range(12):
        alpha = F(0.5) * (low + high)
        k = fsqrt(F(3.0) * (F(1.0) - alpha))
        reflectance = F(0.5) * alpha * (F(1.0) + fexp(-boundary * k)) * fexp(-k)
        if reflectance < A:
            low = alpha
        else:
            high = alpha
    return fsqrt(F(3.0) * (F(1.0) - alpha))


def subsurface_path(lobes, A):
    """Mean free path of the isotropic random walk which does what the one of Cycles does with a
    radius of one.
    """
    legacy = lobes.subsurface_method == "random_walk_legacy"
    g = fclamp(lobes.subsurface_anisotropy, F(-0.99), F(0.9) if legacy else F(0.99))
    # Similarity: the reduced scattering coefficient is the one of the isotropic volume.
    path = F(1.0) - g * subsurface_absorption(A)
    if legacy:
        # The free path was divided by 1 - g already, except for a negative g.
        return path * (F(0.25) * M_1_PI_F / (F(1.0) - g if g < 0.0 else F(1.0)))
    if lobes.subsurface_method == "random_walk_skin":
        ior = fclamp(lobes.subsurface_ior, F(1.01), F(3.8))
        return path * (subsurface_dipole_factor(A, ior) / (F(1.0) - g))
    return path / (F(1.0) - g)


def subsurface_factor(lobes, albedo):
    """Scattering radius of MoonRay for a radius of one in Cycles and the albedo A."""
    A = fclamp(albedo, F(0.0), F(1.0))
    if lobes.subsurface_method == "burley":
        return (F(3.5) + F(100.0) * sqr(sqr(A - F(0.33)))) / (F(4.0) * M_PI_F)
    return (F(3.0) * subsurface_path(lobes, A) /
            (F(1.9) - A + F(3.5) * sqr(A - F(0.8))))


def skin_cubic(lobes):
    """The cubic which fits the factor of the random walk for skin best."""
    count = 25
    sums = [0.0] * 7
    right = [0.0] * 4
    for i in range(count):
        A = F(0.02) + F(0.96) * F(i) / F(count - 1)
        f = float(subsurface_factor(lobes, A))
        power = 1.0
        for k in range(7):
            sums[k] += power
            if k < 4:
                right[k] += power * f
            power *= float(A)
    matrix = [[sums[row + column] for column in range(4)] + [right[row]] for row in range(4)]
    for pivot in range(4):
        for row in range(4):
            if row != pivot:
                f = matrix[row][pivot] / matrix[pivot][pivot]
                for column in range(pivot, 5):
                    matrix[row][column] -= f * matrix[pivot][column]
    return [F(matrix[k][4] / matrix[k][k]) for k in range(4)]


class MaterialWriter(ClosureWriter):

    def subsurface_factor_value(self, lobes, albedo):
        """The same for the albedo as a value: a color, of which the highest possible channel is
        returned as well.
        """
        if albedo.is_constant:
            factor = map3(lambda channel: subsurface_factor(lobes, channel), albedo.scale)
            return constant3(factor), reduce_max(factor)
        if lobes.subsurface_method == "burley":
            t = self.affine(albedo, 1.0, -0.33)
            t2 = self.multiply(t, t)
            factor = self.affine(self.multiply(t2, t2), F(100.0) / (F(4.0) * M_PI_F),
                                 F(3.5) / (F(4.0) * M_PI_F))
            highest = subsurface_factor(lobes, F(1.0))
        elif lobes.subsurface_method == "random_walk_skin":
            # No closed form.
            c = skin_cubic(lobes)
            highest = F(0.0)
            for i in range(51):
                A = F(0.02) * F(i)
                highest = fmax(highest, c[0] + A * (c[1] + A * (c[2] + A * c[3])))
            inner = self.affine(self.multiply(albedo, self.affine(albedo, c[3], c[2])), 1.0,
                                c[1])
            factor = self.affine(self.multiply(albedo, inner), 1.0, c[0])
            self.note("the scattering radius of skin follows a textured color approximately")
        else:
            # The anisotropy for a medium albedo.
            path = subsurface_path(lobes, F(0.5))
            s = self.affine(self.multiply(albedo, self.affine(albedo, 3.5, -6.6)), 1.0, 4.14)
            factor = self.divide(constant3((F(3.0) * path,) * 3), s)
            # s is 1.0286 where it is least.
            highest = F(3.0) * path / F(1.0286)
        return not_scalar(factor), highest

    def write_material(self, lobes):
        """The lobes as a material: a DwaBaseMaterial, or a hair material. Returns the name of
        the object.

        The Hair BSDF of Cycles is a HairDiffuseMaterial, whose two colors are what the fiber
        sends back to the side of the light and what it lets through, and the Principled Hair
        BSDF a HairMaterial. Neither can be layered with a DwaBaseMaterial: where a shader mixes
        hair with other BSDFs, their diffuse color goes into the hair material and the rest of
        them is left out.
        """
        presence = self.weight_value(lobes.w_surface)
        if weight_is(lobes.w_hair, 0.0):
            return self.write_body(lobes, presence)
        has_body = not weight_is(lobes.w_body, 0.0)
        body_front = constant3(ZERO3)
        if has_body:
            if not (weight_is(lobes.w_conductor, 0.0) and weight_is(lobes.w_refraction, 0.0) and
                    weight_is(lobes.w_translucent, 0.0)):
                self.note("of a shader which mixes hair with other BSDFs only their diffuse "
                          "color is exported")
            if not weight_is(lobes.w_diffuse, 0.0):
                # A diffuse fiber, measured against the HairDiffuseMaterial.
                body_front = not_scalar(scaled(lobes.albedo, 2.4))
        hair = self.clamp_factor(lobes.hair)
        if not lobes.hair_principled:
            front = lobes.hair_front
            back = lobes.hair_back
            # How bright the two colors can be.
            front_most = lobes.hair_front_most
            back_most = lobes.hair_back_most
            # A fiber of Cycles whose color times the factor of a lobe is above one sends on more
            # light than it gets. A fiber of MoonRay cannot: its brightest channel is kept within
            # one below, and what one side has above one goes to the other side as far as there
            # is room, until the fiber absorbs nothing. A head of such hair is also far more
            # saturated in Cycles than the color of its fibers, the more the further they are
            # above one: the color is saturated by that.
            power = self.hair_saturation(front, back, fmax(front_most, back_most))
            if back_most > 1.0 and front_most > 0.0 and front_most < 1.0:
                boost = fmin(front_most + back_most - F(1.0), F(1.0)) / front_most
                front = scaled(front, boost)
                front_most = front_most * boost
            elif front_most > 1.0 and back_most > 0.0 and back_most < 1.0:
                boost = fmin(back_most + front_most - F(1.0), F(1.0)) / back_most
                back = scaled(back, boost)
                back_most = back_most * boost
            front = self.saturated(front, power)
            back = self.saturated(back, power)
            if has_body:
                body_most = reduce_max(body_front.scale)
                if hair.is_constant:
                    front_most = mix(body_most, front_most, hair.x)
                    back_most = back_most * hair.x
                else:
                    front_most = fmax(body_most, front_most)
                front = self.blend(body_front, front, hair)
                back = self.blend(constant3(ZERO3), back, hair)
            back = self.within_one(back, back_most)
            front = self.within_one(front, front_most)
            return self.write_hair_diffuse(lobes, presence, front, back).name
        fiber = self.write_principled_hair(lobes, presence)
        if not has_body:
            return fiber.name
        diffuse = self.write_hair_diffuse(
            lobes, presence, self.within_one(body_front, reduce_max(body_front.scale)),
            constant3(ZERO3))
        obj = self.new_object("HairLayerMaterial")
        # The mask is the weight of the first one.
        self.set(obj, "hair_material_A", fiber.expr)
        self.set(obj, "hair_material_B", diffuse.expr)
        self.set(obj, "mask", self.bind_float(hair))
        return obj.name

    def set_presence_and_emission(self, obj, lobes, presence):
        if not is_constant(presence, 1.0):
            self.set(obj, "presence", self.bind_float(presence))
        if not is_constant(lobes.emission, 0.0):
            self.set(obj, "show_emission", True)
            self.set(obj, "emission", self.bind_rgb(lobes.emission))

    def write_hair_diffuse(self, lobes, presence, front, back):
        obj = self.new_object("HairDiffuseMaterial")
        self.set_presence_and_emission(obj, lobes, presence)
        self.set(obj, "use_independent_front_and_back_hair_color", True)
        self.set(obj, "front_hair_color", self.bind_rgb(front))
        self.set(obj, "back_hair_color", self.bind_rgb(back))
        return obj

    def hair_saturation(self, front, back, most):
        """Exponent for saturated(): one for a fiber which sends on no more than it gets. `most`
        is how bright a channel of the two colors can be.
        """
        if most <= 1.0:
            return constant(1.0)
        if front.is_constant and back.is_constant:
            gain = fmax(reduce_max(front.scale), reduce_max(back.scale))
            return constant(
                fclamp(F(1.0) + HAIR_SATURATION * (gain - F(1.0)), F(1.0), F(2.0)))
        gain = self.to_float(self.op(OP_MAXIMUM, front, back), CHANNEL_MAX)
        return self.clamp_value(
            self.affine(gain, HAIR_SATURATION, F(1.0) - HAIR_SATURATION), 1.0, 2.0)

    def saturated(self, color, power):
        """The color with its channels other than the brightest one lowered: M (c / M)^power for
        the brightest channel M.
        """
        if is_constant(power, 1.0):
            return color
        if color.is_constant and power.is_constant:
            c = max3(color.scale, ZERO3)
            most = reduce_max(c)
            if most <= 0.0:
                return color
            return constant3(scale3(map3(lambda x: fpow(x / most, power.x), c), most))
        # The OpMap divides by at least a small number: black stays black.
        most = self.to_float(color, CHANNEL_MAX)
        result = self.op(OP_POWER, self.op(OP_DIVIDE, color, most), power)
        return not_scalar(self.multiply(result, most))

    def within_one(self, color, most):
        """A color whose brightest channel is at most one, with the hue kept: the hair materials
        of MoonRay clamp their colors channel by channel, which turns a bright orange yellow.
        `most` is how bright a channel of the color can be.
        """
        if most <= 1.0:
            return color
        self.note("a hair color is brighter than the hair material of MoonRay can be: its hue is "
                  "kept, the hair is darker")
        if color.is_constant:
            return constant3(div3(color.scale, fmax(reduce_max(color.scale), F(1.0))))
        divisor = self.op(OP_MAXIMUM, self.to_float(color, CHANNEL_MAX), constant(1.0))
        return not_scalar(self.op(OP_DIVIDE, color, divisor))

    def write_principled_hair(self, lobes, presence):
        """The longitudinal roughness of the Principled Hair BSDF and of MoonRay's hair are the
        same parameter (Chiang et al.).
        """
        obj = self.new_object("HairMaterial_v3")
        self.set_presence_and_emission(obj, lobes, presence)
        self.set(obj, "hair_color", self.bind_rgb(lobes.hair_color))
        self.set(obj, "refractive_index", number(lobes.hair_ior))
        offset = lobes.hair_offset * (F(180.0) / M_PI_F)
        self.set(obj, "primary_specular_roughness", self.bind_float(lobes.hair_roughness))
        self.set(obj, "primary_specular_offset", number(F(-2.0) * offset))
        self.set(obj, "use_independent_transmission_roughness", True)
        self.set(obj, "independent_transmission_roughness",
                 self.bind_float(lobes.hair_back_roughness))
        self.set(obj, "transmission_azimuthal_roughness",
                 self.bind_float(lobes.hair_azimuthal_roughness))
        self.set(obj, "transmission_offset", number(-offset))
        self.set(obj, "use_independent_secondary_specular_roughness", True)
        self.set(obj, "independent_secondary_specular_roughness",
                 number(lobes.hair_second_roughness))
        self.set(obj, "secondary_specular_offset", number(F(-4.0) * offset))
        return obj

    def write_body(self, lobes, presence):
        """The lobes of the body as the attributes of a DwaBaseMaterial."""
        obj = self.new_object("DwaBaseMaterial")
        if not is_constant(presence, 1.0):
            self.set(obj, "presence", self.bind_float(presence))
        if presence.is_constant and presence.x <= 0.0:
            return obj.name

        no_conductor = weight_is(lobes.w_conductor, 0.0)
        all_conductor = not no_conductor and weight_is(lobes.w_rest, 0.0)
        has_refraction = not weight_is(lobes.w_refraction, 0.0)
        has_dielectric = not all_conductor and (has_refraction or
                                                not is_constant(lobes.dielectric, 0.0))
        # Most of the surface is conductor.
        strong_conductor = lobes.conductor.is_constant and lobes.conductor.x >= 0.5
        conductor = self.clamp_factor(lobes.conductor)

        # The conductor is the part `specular * metallic` of the material, the rest has a
        # dielectric reflection of the weight `specular`.
        if all_conductor:
            self.set(obj, "metallic", "1")
        elif not has_dielectric:
            if no_conductor:
                self.set(obj, "specular", "0")
            else:
                # No dielectric reflection: one with the index of refraction of the surroundings.
                self.set(obj, "specular", self.bind_float(conductor))
                self.set(obj, "metallic", "0.999")
                self.set(obj, "refractive_index", "1")
        else:
            dielectric = self.clamp_factor(lobes.dielectric)
            if no_conductor:
                self.set(obj, "specular", self.bind_float(dielectric))
            elif is_constant(dielectric, 1.0):
                self.set(obj, "metallic", self.bind_float(conductor))
            else:
                # specular = 1 - (1 - dielectric) (1 - conductor), metallic = conductor / specular
                inverse = self.invert(conductor)
                specular = self.invert(self.multiply(self.invert(dielectric), inverse))
                self.set(obj, "specular", self.bind_float(specular))
                self.set(obj, "metallic", self.bind_float(self.divide(conductor, specular)))
            self.set(obj, "refractive_index", number(lobes.ior))
            if not has_refraction:
                # An opaque surface reflects from its back side as from its front, as in Cycles.
                # MoonRay takes a hit on the back side as a ray which leaves the material and
                # turns the index of refraction around: several times the reflection, total
                # beyond 44 degrees. Meshes with faces turned the wrong way are common (Lone
                # Monk).
                self.set(obj, "thin_geometry", True)

        if not weight_is(lobes.w_rough, 0.0):
            roughness = lobes.roughness
            if not no_conductor and not all_conductor and not strong_conductor:
                # MoonRay adds the energy rough microfacets lose at full strength whatever the
                # weight of the lobe is, which shows above a roughness of a half.
                if roughness.is_constant:
                    roughness = constant(fmin(roughness.x, F(0.5)))
                else:
                    roughness = self.clamp_value(roughness, 0.0, 0.5)
            self.set(obj, "roughness", self.bind_float(roughness))
            if not is_constant(lobes.anisotropy, 0.0):
                self.set(obj, "anisotropy", self.bind_float(lobes.anisotropy))
            if lobes.beckmann:
                self.set(obj, "specular_model", 0)
        if not no_conductor:
            self.set(obj, "metallic_color", self.bind_rgb(lobes.conductor_color))
            self.set(obj, "metallic_edge_color", self.bind_rgb(lobes.conductor_edge_color))

        # The diffuse part: reflection and transmission. MoonRay takes the transmitted color off
        # the reflected one.
        albedo = constant3(ZERO3) if weight_is(lobes.w_diffuse, 0.0) else lobes.albedo
        if weight_is(lobes.w_translucent, 0.0):
            self.set(obj, "diffuse_transmission", "0")
        else:
            translucent = self.clamp_factor(lobes.translucent)
            self.set(obj, "diffuse_transmission", self.bind_float(translucent))
            self.set(obj, "diffuse_transmission_color", self.bind_rgb(lobes.translucent_color))
            self.set(obj, "diffuse_transmission_blending_behavior", 0)
            if not is_constant(albedo, 0.0):
                # albedo (1 - translucent) / (1 - translucent * color)
                transmitted = self.multiply(lobes.translucent_color, translucent)
                divisor = self.invert(transmitted)
                albedo = not_scalar(
                    self.multiply(albedo, self.divide(self.invert(translucent), divisor)))
        self.set(obj, "albedo", self.bind_rgb(albedo))
        if (not weight_is(lobes.w_subsurface, 0.0) and
                not is_constant(lobes.subsurface_radius, 0.0)):
            # The radius of each channel is the color times the radius, and the color is clamped
            # to one.
            factor, highest = self.subsurface_factor_value(lobes, albedo)
            radius = not_scalar(self.multiply(lobes.subsurface_color, factor))
            if radius.is_constant:
                highest = fmax(reduce_max(radius.scale), F(1e-6))
            else:
                highest = highest * fmax(reduce_max(lobes.subsurface_color.scale), F(1e-6))
            self.set(obj, "scattering_radius",
                     self.bind_float(scaled(lobes.subsurface_radius, highest)))
            self.set(obj, "scattering_color", self.bind_rgb(scaled(radius, F(1.0) / highest)))
            # The diffusion profile of Christensen and Burley is the normalized diffusion of
            # MoonRay; the other methods are random walks, which let light through thin parts.
            self.set(obj, "bssrdf", 0 if lobes.subsurface_method == "burley" else 2)

        if has_refraction:
            self.set(obj, "transmission", self.bind_float(self.clamp_factor(lobes.refraction)))
            self.set(obj, "transmission_color", self.bind_rgb(lobes.refraction_color))
            # Without this the light behind glass is lost.
            self.set(obj, "casts_caustics", True)
        if not is_constant(lobes.emission, 0.0):
            self.set(obj, "show_emission", True)
            self.set(obj, "emission", self.bind_rgb(lobes.emission))
        if not weight_is(lobes.w_fuzz, 0.0) and not is_constant(lobes.fuzz, 0.0):
            self.set(obj, "show_fuzz", True)
            self.set(obj, "fuzz", self.bind_float(lobes.fuzz))
            self.set(obj, "fuzz_albedo", self.bind_rgb(lobes.fuzz_color))
            self.set(obj, "fuzz_roughness", self.bind_float(lobes.fuzz_roughness))
        if not weight_is(lobes.w_coat, 0.0) and not is_constant(lobes.coat, 0.0):
            self.set(obj, "show_clearcoat", True)
            self.set(obj, "clearcoat", self.bind_float(lobes.coat))
            self.set(obj, "clearcoat_roughness", self.bind_float(lobes.coat_roughness))
            self.set(obj, "clearcoat_refractive_index", number(lobes.coat_ior))
        if lobes.normal:
            self.set(obj, "input_normal", lobes.normal)
            if not is_constant(lobes.normal_dial, 1.0):
                self.set(obj, "input_normal_dial", self.bind_float(lobes.normal_dial))
        return obj.name

    def write_ray_switch(self, names):
        obj = self.new_object("RaySwitchMaterial")
        self.set(obj, "default_material", self.expr_of(names[RAY_SHADOW]))
        self.set(obj, "camera_ray_material", self.expr_of(names[RAY_CAMERA]))
        self.set(obj, "indirect_diffuse_ray_material", self.expr_of(names[RAY_DIFFUSE]))
        self.set(obj, "indirect_glossy_ray_material", self.expr_of(names[RAY_GLOSSY]))
        self.set(obj, "indirect_mirror_ray_material", self.expr_of(names[RAY_SINGULAR]))
        return obj.name

    def root_material(self, output):
        """The material of the surface output, returns the name of its object. A shader which
        uses the Light Path node is written for each kind of ray, as a RaySwitchMaterial of the
        results which differ. Shadow rays only see the presence of a material, which the
        RaySwitchMaterial takes from its default material: that makes a shader which is
        transparent for shadow rays cast no shadow.
        """
        if not self.depends_on_ray(output.parent):
            return self.write_material(self.closure(output))
        names = []
        bodies = []
        for ray in range(RAY_NUM):
            self.ray_type = ray
            name = self.write_material(self.closure(output))
            last = self.objects[-1]
            names.append(name)
            bodies.append(last.body)
            if last.name == name:
                for other in range(ray):
                    if bodies[other] == bodies[ray]:
                        # The same material again.
                        self.objects.pop()
                        names[ray] = names[other]
                        break
        self.ray_type = RAY_CAMERA
        if all(name == names[0] for name in names):
            return names[0]
        return self.write_ray_switch(names)

    def write_emitter(self, output):
        """A path tracer which does not sample emitting surfaces only finds a lamp by chance. The
        MoonRay device can put a light on the surface (the material parameter
        `emissionSampling`); the surface then must not emit for the rays which the light is seen
        by, or its light would be counted twice. This writes what that takes: a root which emits
        for camera and mirror rays only - a light is not seen by those - and the emission the
        lights have: the one a diffuse ray sees, as a color and a map. Whether the device uses
        any of it is decided when the scene is exported, from what Cycles samples.
        """
        self.ray_type = RAY_DIFFUSE
        lit = self.closure(output)
        radiance = lit.emission
        if not is_constant(radiance, 0.0):
            # A surface which is only there in part emits in part.
            presence = self.weight_value(lit.w_surface)
            if not is_constant(presence, 1.0):
                radiance = self.multiply(radiance, presence)
        self.ray_type = RAY_CAMERA
        if is_constant(radiance, 0.0):
            return
        map_name = ""
        if radiance.map:
            for obj in self.objects:
                if obj.expr == radiance.map:
                    map_name = obj.name
            if not map_name:
                # Not a map of this text.
                return

        names = []
        for ray in range(RAY_NUM):
            self.ray_type = ray
            lobes = self.closure(output)
            if ray not in {RAY_CAMERA, RAY_SINGULAR}:
                lobes.emission = constant3(ZERO3)
            name = self.write_material(lobes)
            # The material which is there already, when nothing differs.
            last = self.objects[-1]
            if last.name == name:
                class_name = last.expr[:last.expr.index("(") + 1]
                for other in self.objects[:-1]:
                    if other.body == last.body and other.expr.startswith(class_name):
                        name = other.name
                        self.objects.pop()
                        break
            names.append(name)
        self.ray_type = RAY_CAMERA

        self.source.sampled_material_name = self.write_ray_switch(names)
        self.source.emission_color = tuple(float(channel) for channel in radiance.scale)
        self.source.emission_map = map_name
