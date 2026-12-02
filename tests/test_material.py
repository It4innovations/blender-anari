# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Tests of export/material.py with a device which records what is set.

Run with any Python with numpy: ``python tests/test_material.py``.
"""

import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anari_render import log  # noqa: E402
from anari_render.export import material as mat  # noqa: E402
from anari_render.export import material_bake, material_math as mm  # noqa: E402
from anari_render.export.material import AnariPrincipled, AnariValue  # noqa: E402
from anari_render.export.slots import ShaderSlots  # noqa: E402
from anari_render.graph import ir  # noqa: E402


class FakeObject:
    def __init__(self, type, subtype):
        self.type = type
        self.subtype = subtype
        self.params = {}
        self.types = {}
        self.commits = 0
        self.releases = 0

    def set(self, name, data_type, value):
        if data_type == "FLOAT32":
            assert isinstance(value, float), (name, value)
        elif data_type == "STRING":
            assert isinstance(value, str), (name, value)
        elif data_type.startswith("FLOAT32_VEC"):
            assert len(value) == int(data_type[-1]), (name, value)
        elif data_type == "FLOAT32_MAT4":
            assert len(value) == 16, (name, value)
        else:
            raise AssertionError(data_type)
        self.params[name] = value
        self.types[name] = data_type

    def set_object(self, name, obj):
        assert obj.releases == 0
        self.params[name] = obj
        self.types[name] = "OBJECT"

    def unset_all(self):
        self.params.clear()
        self.types.clear()

    def commit(self):
        self.commits += 1

    def release(self):
        self.releases += 1
        assert self.releases == 1


class FakeDevice:
    def __init__(self):
        self.objects = []

    def new(self, type, subtype):
        self.objects.append(FakeObject(type, subtype))
        return self.objects[-1]

    def new_array2d(self, data_type, data):
        assert data.ndim == 3 and data.shape[2] == 4 and data.flags["C_CONTIGUOUS"]
        assert data.dtype == (np.float32 if data_type == "FLOAT32_VEC4" else np.uint8)
        array = FakeObject("array2D", data_type)
        array.data = np.array(data)
        self.objects.append(array)
        return array


class FakeImages:
    def __init__(self):
        self.images = {}

    def add(self, ref, pixels, srgb=False, version=1):
        self.images[ref] = SimpleNamespace(pixels=pixels, srgb=srgb, version=version)

    def get(self, ref):
        return self.images.get(ref)


class Shader:
    def __init__(self, graph):
        self.name = "Test"
        self.graph = graph
        self.displacement_method = "bump"
        self.has_surface = True
        self.has_volume = False


def noisy_image(seed=0, size=32, low=0.0, high=1.0):
    pixels = np.random.default_rng(seed).uniform(low, high, (size, size, 4)).astype(np.float32)
    pixels[:, :, 3] = 1.0
    return pixels


class Base(unittest.TestCase):
    def setUp(self):
        # Errors of the export are logged and replaced by fallbacks: not here.
        def fail(message):
            raise AssertionError(message) from sys.exc_info()[1]
        patch = mock.patch.object(log, "exception", fail)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(log, "warning", lambda message: self.warnings.append(message))
        patch.start()
        self.addCleanup(patch.stop)
        self.warnings = []

        self.device = FakeDevice()
        self.manager = FakeImages()
        self.manager.add("noise", noisy_image())
        self.manager.add("other", noisy_image(1, low=0.2, high=0.3))
        self.images = mat.ImageCache(self.device, self.manager)
        self.slots = ShaderSlots()
        self.graph = ir.ShaderGraph()
        self.shader = Shader(self.graph)
        self.new_builder()

    def new_builder(self):
        self.builder = mat.AnariMaterialBuilder(self.device, None, self.slots, self.images)
        return self.builder

    def node(self, type_name, image=None, **values):
        node = self.graph.add(type_name)
        for name, value in values.items():
            node[name] = value
        node.image = image
        return node

    def link(self, from_node, output, to_node, input):
        self.graph.connect(from_node.output(output), to_node.input(input))
        self.assertIsNotNone(to_node.input(input).link)

    def surface(self, node, output=None):
        out = node.output(output) if output else next(iter(node.outputs.values()))
        self.graph.output.input("Surface").disconnect()
        self.graph.connect(out, self.graph.output.input("Surface"))
        return self.builder.evaluate_surface(self.shader)

    def color(self, node, output, **kwargs):
        """The base color of a principled BSDF with the output linked to it."""
        bsdf = self.node("principled_bsdf")
        self.link(node, output, bsdf, "Base Color")
        self.p = self.surface(bsdf)
        return self.p.base_color

    def scalar(self, node, output):
        """The roughness of a principled BSDF with the output linked to it."""
        bsdf = self.node("principled_bsdf")
        self.link(node, output, bsdf, "Roughness")
        self.p = self.surface(bsdf)
        return self.p.roughness

    def texture(self, image="noise", **values):
        return self.node("image_texture", image=image, **values)

    def rgb(self, value):
        return self.node("color", value=value)

    def assertClose(self, a, b, tolerance=1e-5):
        np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                                   atol=tolerance, rtol=tolerance)

    def assertConstant(self, value, expected, tolerance=1e-5):
        self.assertTrue(value.is_constant(), value)
        expected = (expected,) * 3 if isinstance(expected, (int, float)) else expected
        self.assertClose(value.constant[:3], expected, tolerance)

    def apply(self, value, texels):
        return value.transformed(np.asarray(texels, dtype=np.float32).reshape(-1, 4))

    def assertTransform(self, value, function, tolerance=1e-4):
        """The output transform is exactly the function of the color."""
        texels = np.random.default_rng(5).uniform(0.0, 1.0, (50, 4)).astype(np.float32)
        texels[:, 3] = 1.0
        self.assertClose(self.apply(value, texels)[:, :3], function(texels[:, :3]), tolerance)

    def assertFit(self, value, function, image="noise"):
        """The output transform is the least squares fit of the function for the image."""
        texels = self.manager.images[image].pixels.reshape(-1, 4).astype(np.float64)
        x = np.concatenate((texels[:, :3], np.ones((len(texels), 1))), axis=1)
        target = function(texels[:, :3].astype(np.float32))
        solution = np.linalg.lstsq(x, target, rcond=None)[0]
        self.assertClose(self.apply(value, texels)[:, :3], x @ solution, 2e-3)


class Closures(Base):
    def test_principled(self):
        bsdf = self.node(
            "principled_bsdf", base_color=(0.1, 0.2, 0.3), metallic=0.4, roughness=0.6, ior=1.4,
            alpha=0.75, transmission_weight=0.25, specular_ior_level=0.25,
            specular_tint=(0.9, 0.8, 0.7), coat_weight=0.3, coat_roughness=0.2, sheen_weight=0.5,
            sheen_tint=(1.0, 0.5, 0.0), sheen_roughness=0.35, emission_color=(1.0, 2.0, 3.0),
            emission_strength=2.0, thin_film_thickness=400.0, thin_film_ior=1.4)
        p = self.surface(bsdf)
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        self.assertConstant(p.metallic, 0.4)
        self.assertConstant(p.roughness, 0.6)
        self.assertAlmostEqual(p.ior, 1.4)
        self.assertConstant(p.opacity, 0.75)
        self.assertConstant(p.transmission, 0.25)
        self.assertConstant(p.specular, 0.5)
        self.assertConstant(p.specular_color, (0.9, 0.8, 0.7))
        self.assertConstant(p.clearcoat, 0.3)
        self.assertConstant(p.clearcoat_roughness, 0.2)
        self.assertConstant(p.sheen_color, (0.5, 0.25, 0.0))
        self.assertConstant(p.sheen_roughness, 0.35)
        self.assertConstant(p.emissive, (2.0, 4.0, 6.0))
        self.assertEqual((p.iridescence, p.iridescence_thickness), (1.0, 400.0))
        self.assertAlmostEqual(p.iridescence_ior, 1.4)
        self.assertTrue(p.has_bsdf and p.has_emission)
        self.assertFalse(p.is_diffuse or p.base_color_lossy or p.has_normal_map)

        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        self.assertEqual(set(material.params), {
            "baseColor", "metallic", "roughness", "opacity", "alphaMode", "ior", "transmission",
            "thickness", "specular", "specularColor", "clearcoat", "clearcoatRoughness",
            "sheenColor", "sheenRoughness", "emissive", "iridescence", "iridescenceThickness",
            "iridescenceIor"})
        self.assertEqual(material.types["baseColor"], "FLOAT32_VEC3")
        self.assertEqual(material.params["alphaMode"], "blend")
        self.assertEqual(material.params["thickness"], 1.0)
        self.assertEqual(material.commits, 1)

    def test_principled_defaults(self):
        p = self.surface(self.node("principled_bsdf"))
        self.assertFalse(p.has_emission)
        self.assertConstant(p.specular, 1.0)
        self.assertConstant(p.emissive, 0.0)
        material = self.device.new("material", "physicallyBased")
        material.params["old"] = 1
        self.builder.set_material(material, "physicallyBased", p)
        for name in ("old", "emissive", "iridescence", "normal", "thickness", "alphaMode"):
            self.assertNotIn(name, material.params)

    def test_constant_only_inputs(self):
        # A linked input which is only read as a constant gets its default.
        bsdf = self.node("principled_bsdf", ior=1.9, emission_strength=3.0)
        self.link(self.node("value", value=1.3), "Value", bsdf, "IOR")
        self.link(self.node("value", value=1.0), "Value", bsdf, "Emission Strength")
        p = self.surface(bsdf)
        self.assertEqual(p.ior, 1.5)
        self.assertFalse(p.has_emission)

    def test_normal_map(self):
        bsdf = self.node("principled_bsdf")
        normal = self.node("normal_map", space="tangent")
        self.link(self.texture(), "Color", normal, "Color")
        self.link(normal, "Normal", bsdf, "Normal")
        p = self.surface(bsdf)
        self.assertTrue(p.has_normal_map)
        self.assertTrue(p.normal_map.out_transform_is_identity())
        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        sampler = material.params["normal"]
        self.assertEqual((sampler.subtype, sampler.releases), ("image2D", 1))
        normal["space"] = "object"
        self.assertFalse(self.surface(bsdf).has_normal_map)
        normal["space"] = "tangent"
        normal.input("Color").disconnect()
        self.assertFalse(self.surface(bsdf).has_normal_map)

    def test_diffuse(self):
        for name, diffuse in (("diffuse_bsdf", True), ("subsurface_scattering", True),
                              ("translucent_bsdf", False), ("toon_bsdf", False)):
            p = self.surface(self.node(name, color=(0.1, 0.2, 0.3)))
            self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
            self.assertConstant(p.roughness, 1.0)
            self.assertConstant(p.specular, 0.0)
            self.assertEqual((p.is_diffuse, p.has_bsdf), (diffuse, True))

    def test_glossy(self):
        p = self.surface(self.node("glossy_bsdf", color=(0.1, 0.2, 0.3), roughness=0.3))
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        self.assertConstant(p.metallic, 1.0)
        self.assertConstant(p.roughness, 0.3)
        p = self.surface(self.node("metallic_bsdf", color=(0.3, 0.2, 0.1), roughness=0.1))
        self.assertConstant(p.base_color, (0.3, 0.2, 0.1))
        self.assertConstant(p.metallic, 1.0)

    def test_glass(self):
        for name in ("glass_bsdf", "refraction_bsdf"):
            p = self.surface(self.node(name, color=(0.9, 1.0, 0.8), roughness=0.1, IOR=1.33))
            self.assertConstant(p.base_color, (0.9, 1.0, 0.8))
            self.assertConstant(p.roughness, 0.1)
            self.assertConstant(p.transmission, 1.0)
            self.assertAlmostEqual(p.ior, 1.33)

    def test_sheen(self):
        p = self.surface(self.node("sheen_bsdf", color=(0.9, 0.1, 0.1), roughness=0.7))
        self.assertConstant(p.base_color, 0.0)
        self.assertConstant(p.sheen_color, (0.9, 0.1, 0.1))
        self.assertConstant(p.sheen_roughness, 0.7)

    def test_transparent(self):
        for name in ("transparent_bsdf", "ray_portal_bsdf"):
            p = self.surface(self.node(name))
            self.assertConstant(p.opacity, 0.0)
            self.assertTrue(p.has_bsdf)
        p = self.surface(self.node("holdout"))
        self.assertConstant(p.opacity, 0.0)
        self.assertTrue(p.is_holdout)
        self.assertFalse(p.has_bsdf)

    def test_emission(self):
        p = self.surface(self.node("emission", color=(1.0, 0.5, 0.25), strength=4.0))
        self.assertConstant(p.emissive, (4.0, 2.0, 1.0))
        self.assertConstant(p.base_color, 0.0)
        self.assertConstant(p.specular, 0.0)
        self.assertEqual((p.has_emission, p.has_bsdf, p.emissive_lossy), (True, False, False))
        # The strength of other nodes.
        node = self.node("emission", color=(1.0, 0.5, 0.25))
        self.link(self.node("value", value=3.0), "Value", node, "Strength")
        self.assertConstant(self.surface(node).emissive, (3.0, 1.5, 0.75))
        node.input("Strength").disconnect()
        self.link(self.texture(), "Alpha", node, "Strength")
        p = self.surface(node)
        self.assertConstant(p.emissive, (1.0, 0.5, 0.25))
        self.assertTrue(p.emissive_lossy)

    def closures(self, name, a, b, **values):
        node = self.node(name, **values)
        for closure, input in ((a, "Closure1"), (b, "Closure2")):
            if closure is not None:
                self.link(closure, closure.type.outputs[0].ui_name, node, input)
        return node

    def test_add(self):
        diffuse = self.node("diffuse_bsdf", color=(0.1, 0.2, 0.3))
        emission = self.node("emission", color=(1.0, 1.0, 1.0), strength=2.0)
        for a, b in ((diffuse, emission), (emission, diffuse)):
            p = self.surface(self.closures("add_closure", a, b))
            self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
            self.assertConstant(p.emissive, 2.0)
            self.assertTrue(p.has_bsdf and p.has_emission)
        glossy = self.node("glossy_bsdf", color=(0.3, 0.2, 0.1))
        p = self.surface(self.closures("add_closure", diffuse, glossy))
        self.assertConstant(p.base_color, 0.2)
        self.assertConstant(p.metallic, 0.5)

    def test_mix_constant(self):
        a = self.node("diffuse_bsdf", color=(0.0, 0.0, 0.0))
        b = self.node("glossy_bsdf", color=(1.0, 1.0, 1.0), roughness=0.0)
        p = self.surface(self.closures("mix_closure", a, b, fac=0.25))
        self.assertConstant(p.base_color, 0.25)
        self.assertConstant(p.metallic, 0.25)
        self.assertConstant(p.roughness, 0.75)
        self.assertConstant(p.specular, 0.25)
        self.assertFalse(p.is_diffuse)
        # Two diffuse BSDFs stay one, a constant and a texture are folded.
        c = self.node("diffuse_bsdf")
        self.link(self.texture(), "Color", c, "Color")
        p = self.surface(self.closures("mix_closure", a, c, fac=0.25))
        self.assertTrue(p.is_diffuse)
        self.assertTransform(p.base_color, lambda x: 0.25 * x)
        self.assertFalse(p.base_color_lossy)
        # Two textures: the one with the larger weight.
        d = self.node("diffuse_bsdf")
        self.link(self.texture("other"), "Color", d, "Color")
        p = self.surface(self.closures("mix_closure", c, d, fac=0.75))
        self.assertEqual(p.base_color.image.image, "other")
        self.assertTrue(p.base_color_lossy)

    def test_mix_transparent(self):
        transparent = self.node("transparent_bsdf")
        diffuse = self.node("diffuse_bsdf", color=(0.1, 0.2, 0.3))
        p = self.surface(self.closures("mix_closure", transparent, diffuse, fac=0.25))
        self.assertConstant(p.opacity, 0.25)
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        p = self.surface(self.closures("mix_closure", diffuse, transparent, fac=0.25))
        self.assertConstant(p.opacity, 0.75)
        # An alpha mask.
        node = self.closures("mix_closure", transparent, diffuse)
        self.link(self.texture(), "Alpha", node, "Fac")
        p = self.surface(node)
        self.assertEqual(p.opacity.type, AnariValue.IMAGE)
        self.assertClose(self.apply(p.opacity, (0.1, 0.2, 0.3, 0.4))[0], (0.4, 0.4, 0.4, 1.0))
        node = self.closures("mix_closure", diffuse, transparent)
        self.link(self.texture(), "Alpha", node, "Fac")
        p = self.surface(node)
        self.assertClose(self.apply(p.opacity, (0.1, 0.2, 0.3, 0.4))[0], (0.6, 0.6, 0.6, 1.0))

    def test_mix_textured_factor(self):
        a = self.node("diffuse_bsdf", color=(0.0, 0.0, 0.0))
        b = self.node("diffuse_bsdf", color=(1.0, 1.0, 1.0))
        node = self.closures("mix_closure", a, b)
        self.link(self.texture("other"), "Color", node, "Fac")
        p = self.surface(node)
        texels = self.manager.images["other"].pixels[:, :, :3].reshape(-1, 3)
        average = texels.mean(axis=0) @ (0.2126, 0.7152, 0.0722)
        self.assertConstant(p.base_color, float(average), 1e-4)
        self.assertTrue(p.base_color_lossy and p.emissive_lossy)
        # Without an average: half of each.
        node = self.closures("mix_closure", a, b)
        self.link(self.node("vertex_color"), "Color", node, "Fac")
        self.assertConstant(self.surface(node).base_color, 0.5)
        # From a node which can't be evaluated: the default.
        node = self.closures("mix_closure", a, b)
        self.link(self.node("noise_texture"), "Fac", node, "Fac")
        p = self.surface(node)
        self.assertConstant(p.base_color, 0.5)
        self.assertTrue(p.base_color_lossy and p.emissive_lossy)

    def test_mix_camera_ray(self):
        a = self.node("transparent_bsdf")
        b = self.node("glass_bsdf", color=(0.1, 0.2, 0.3))
        node = self.closures("mix_closure", a, b)
        self.link(self.node("light_path"), "Is Camera Ray", node, "Fac")
        p = self.surface(node)
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        self.assertConstant(p.opacity, 1.0)

    def test_mix_empty(self):
        emission = self.node("emission", color=(1.0, 1.0, 1.0), strength=4.0)
        p = self.surface(self.closures("mix_closure", None, emission, fac=0.25))
        self.assertConstant(p.emissive, 1.0)
        diffuse = self.node("glossy_bsdf", color=(0.8, 0.8, 0.8))
        p = self.surface(self.closures("mix_closure", diffuse, None, fac=0.25))
        self.assertConstant(p.base_color, 0.6)
        self.assertConstant(p.specular, 0.75)

    def test_mix_fresnel(self):
        diffuse = self.node("diffuse_bsdf", color=(0.1, 0.2, 0.3))
        glossy = self.node("glossy_bsdf", roughness=0.2)
        for a, b in ((diffuse, glossy), (glossy, diffuse)):
            node = self.closures("mix_closure", a, b)
            scale = self.node("math", math_type="multiply", value2=0.5)
            self.link(self.node("layer_weight"), "Facing", scale, "Value1")
            self.link(scale, "Value", node, "Fac")
            p = self.surface(node)
            self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
            self.assertConstant(p.metallic, 0.0)
            self.assertConstant(p.specular, 1.0)
            self.assertConstant(p.roughness, 0.2)
            self.assertFalse(p.is_diffuse)
        # A reflection on clear glass: the factor for a typical direction of view.
        node = self.closures("mix_closure", self.node("transparent_bsdf"), glossy)
        self.link(self.node("layer_weight"), "Facing", node, "Fac")
        p = self.surface(node)
        self.assertConstant(p.opacity, 1.0 / 3.0)
        self.assertEqual(self.builder._view_cosine, -1.0)

    def test_other_closures(self):
        p = self.surface(self.node("hair_bsdf", color=(0.1, 0.2, 0.3)))
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        self.assertConstant(p.specular, 0.0)
        p = self.surface(self.node("principled_hair_bsdf", color=(0.1, 0.2, 0.3)))
        self.assertConstant(p.base_color, (0.1, 0.2, 0.3))
        p = self.surface(self.node("volume_coefficients"))
        self.assertTrue(p.has_bsdf)
        self.assertConstant(p.base_color, 0.8)
        # An empty closure mix.
        p = self.surface(self.node("mix_closure"))
        self.assertTrue(p.has_bsdf)

    def test_no_surface(self):
        p = self.builder.evaluate_surface(self.shader)
        self.assertConstant(p.opacity, 1.0)
        self.assertConstant(p.base_color, 0.0)
        self.assertFalse(p.has_bsdf)
        self.shader.has_volume = True
        self.assertConstant(self.builder.evaluate_surface(self.shader).opacity, 0.0)
        self.assertConstant(self.builder.evaluate_surface(None).base_color, 0.8)

    def test_error(self):
        bsdf = self.node("principled_bsdf")
        self.link(self.texture(), "Color", bsdf, "Base Color")
        messages = []
        with mock.patch.object(log, "exception", messages.append), \
                mock.patch.object(self.builder, "_evaluate_node", side_effect=KeyError("x")):
            p = self.surface(bsdf)
        self.assertTrue(p.has_bsdf)
        self.assertConstant(p.base_color, 0.8)
        self.assertEqual(len(messages), 1)

    def test_matte(self):
        p = self.surface(self.node("diffuse_bsdf", color=(0.1, 0.2, 0.3)))
        material = self.device.new("material", "matte")
        self.builder.set_material(material, "matte", p)
        self.assertEqual(set(material.params), {"color", "opacity"})
        p.opacity = AnariValue.from_float(0.5)
        self.builder.set_material(material, "matte", p)
        self.assertEqual(material.params["alphaMode"], "blend")


class Values(Base):
    def test_image(self):
        value = self.color(self.texture(), "Color")
        self.assertEqual((value.type, value.attribute), (AnariValue.IMAGE, "attribute0"))
        self.assertTrue(value.out_transform_is_identity())
        self.assertFalse(self.p.base_color_lossy)
        value = self.scalar(self.texture(), "Alpha")
        self.assertClose(self.apply(value, (0.1, 0.2, 0.3, 0.4))[0], (0.4, 0.4, 0.4, 1.0))
        # No image: the default. Except before the scene update.
        self.assertConstant(self.color(self.texture(None), "Color"), 0.8)
        self.builder.set_analysis(True)
        self.assertEqual(self.color(self.texture(None), "Color").type, AnariValue.IMAGE)

    def test_environment_texture(self):
        value = self.color(self.node("environment_texture", image="noise"), "Color")
        self.assertEqual(value.type, AnariValue.IMAGE)

    def test_vertex_color(self):
        value = self.color(self.node("vertex_color"), "Color")
        self.assertEqual((value.type, value.attribute), (AnariValue.ATTRIBUTE, "color"))
        value = self.color(self.node("vertex_color", layer_name="Col"), "Color")
        self.assertEqual(value.attribute, "attribute1")
        self.assertEqual(self.slots.get(self.shader).slots, ["", "Col"])
        value = self.scalar(self.node("vertex_color"), "Alpha")
        self.assertClose(value.out_row[0], (0, 0, 0, 1))

    def test_attribute(self):
        value = self.color(self.node("attribute", attribute="A"), "Color")
        self.assertEqual((value.type, value.attribute), (AnariValue.ATTRIBUTE, "attribute1"))
        value = self.scalar(self.node("attribute", attribute="A"), "Fac")
        self.assertClose(value.out_row[0], (1 / 3, 1 / 3, 1 / 3, 0))
        value = self.scalar(self.node("attribute", attribute="A"), "Alpha")
        self.assertClose(value.out_row[1], (0, 0, 0, 1))
        self.assertEqual(self.color(self.node("attribute"), "Color").attribute, "attribute0")
        # No free slot.
        for name in "BC":
            self.color(self.node("attribute", attribute=name), "Color")
        self.assertConstant(self.color(self.node("attribute", attribute="D"), "Color"), 0.8)
        self.assertEqual(len(self.warnings), 1)

    def test_constants(self):
        self.assertConstant(self.color(self.rgb((0.1, 0.2, 0.3)), "Color"), (0.1, 0.2, 0.3))
        self.assertConstant(self.scalar(self.node("value", value=0.3), "Value"), 0.3)

    def test_conversions(self):
        value = self.scalar(self.texture(), "Color")
        self.assertTransform(
            value, lambda x: np.repeat((x @ (0.2126, 0.7152, 0.0722))[:, None], 3, axis=1))
        value = self.scalar(self.node("attribute", attribute="A"), "Vector")
        self.assertTransform(value, lambda x: np.repeat(x.mean(axis=1)[:, None], 3, axis=1))
        bw = self.node("rgb_to_bw")
        self.link(self.rgb((1.0, 0.5, 0.0)), "Color", bw, "Color")
        self.assertConstant(self.scalar(bw, "Val"), 0.2126 + 0.3576)

    def test_separate_color(self):
        for i, output in enumerate(("Red", "Green", "Blue")):
            node = self.node("separate_color")
            self.link(self.texture(), "Color", node, "Color")
            value = self.scalar(node, output)
            self.assertClose(self.apply(value, (0.1, 0.2, 0.3, 1.0))[0, :3], (0.1 * (i + 1),) * 3)
        node = self.node("separate_color", color_type="hsv")
        self.link(self.texture(), "Color", node, "Color")
        self.assertClose(self.scalar(node, "Red").out_row[0], (0.2126, 0.7152, 0.0722, 0))

    def test_invert(self):
        node = self.node("invert", fac=0.75)
        self.link(self.texture(), "Color", node, "Color")
        self.assertTransform(self.color(node, "Color"), lambda x: 0.25 * x + 0.75 * (1 - x))

    def mix(self, type_name, blend, fac, a, b):
        legacy = type_name == "mix"
        node = self.node(type_name, fac=fac)
        if blend:
            node["mix_type" if legacy else "blend_type"] = blend
        for value, name in ((a, "Color1" if legacy else "A"), (b, "Color2" if legacy else "B")):
            if isinstance(value, tuple):
                node.input(name).value = value
            else:
                self.link(value, value.type.outputs[0].ui_name, node, name)
        return node, "Color" if legacy else "Result"

    def test_mix_linear(self):
        c = np.array((0.2, 0.4, 0.6))
        functions = {
            "mix": lambda a, b: 0.7 * a + 0.3 * b,
            "multiply": lambda a, b: a * (0.7 + 0.3 * b),
            "add": lambda a, b: a + 0.3 * b,
            "subtract": lambda a, b: a - 0.3 * b,
        }
        for type_name in ("mix", "mix_color"):
            for blend, f in functions.items():
                node = self.mix(type_name, blend, 0.3, self.texture(), tuple(c))
                self.assertTransform(self.color(*node), lambda x: f(x, c))
                node = self.mix(type_name, blend, 0.3, tuple(c), self.texture())
                self.assertTransform(self.color(*node), lambda x: f(c, x))
                node = self.mix(type_name, blend, 0.3, (0.5, 0.6, 0.7), tuple(c))
                self.assertConstant(self.color(*node), f(np.array((0.5, 0.6, 0.7)), c))
                self.assertFalse(self.p.base_color_lossy)

    def test_mix_blend_modes(self):
        c = np.array((0.2, 0.4, 0.6), dtype=np.float32)
        for blend in ("screen", "overlay", "divide", "difference", "exclusion", "darken",
                      "lighten", "dodge", "burn", "hue", "saturation", "value", "color",
                      "soft_light", "linear_light"):
            node = self.mix("mix_color", blend, 0.3, (0.5, 0.6, 0.7), tuple(c.tolist()))
            expected = mm.svm_mix(blend, 0.3, (0.5, 0.6, 0.7), c)[0]
            self.assertConstant(self.color(*node), expected)
            node = self.mix("mix", blend, 0.3, self.texture(), tuple(c.tolist()))
            self.assertFit(self.color(*node), lambda x: mm.svm_mix(blend, 0.3, x, c))
            node = self.mix("mix", blend, 0.3, tuple(c.tolist()), self.texture())
            self.assertFit(self.color(*node), lambda x: mm.svm_mix(blend, 0.3, c, x))

    def test_mix_float_and_vector(self):
        node = self.node("mix_float", fac=0.25, a=1.0, b=0.0)
        self.assertConstant(self.scalar(node, "Result"), 0.75)
        node = self.node("mix_vector", fac=0.25, a=(1.0, 0.0, 0.0), b=(0.0, 1.0, 0.0))
        self.assertConstant(self.color(node, "Result"), (0.75, 0.25, 0.0))

    def test_mix_unknown(self):
        # The other input alone.
        node = self.mix("mix", "multiply", 0.5, self.node("noise_texture"), (0.1, 0.2, 0.3))
        self.assertConstant(self.color(*node), (0.1, 0.2, 0.3))
        self.assertTrue(self.p.base_color_lossy)
        node = self.mix("mix", "multiply", 0.5, self.texture(), self.node("noise_texture"))
        self.assertTrue(self.color(*node).out_transform_is_identity())

    def test_mix_fac_links(self):
        node, output = self.mix("mix", "mix", 0.9, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.link(self.node("value", value=0.3), "Value", node, "Fac")
        self.assertConstant(self.color(node, output), 0.3)
        self.assertFalse(self.p.base_color_lossy)
        # A textured one is its average.
        node.input("Fac").disconnect()
        self.link(self.texture("other"), "Alpha", node, "Fac")
        self.assertConstant(self.color(node, output), 1.0)
        self.assertTrue(self.p.base_color_lossy)
        # An unknown one is what the nodes return for the default.
        node.input("Fac").disconnect()
        ramp = self.node("rgb_ramp", ramp=np.array(((0, 0, 0), (0.5, 0.5, 0.5)), np.float32),
                         ramp_alpha=np.ones(2, np.float32))
        self.link(self.node("geometry"), "Pointiness", ramp, "Fac")
        self.link(ramp, "Color", node, "Fac")
        self.assertConstant(self.color(node, output), 0.25)
        # A facing one is for a typical direction of view.
        node.input("Fac").disconnect()
        self.link(self.node("layer_weight"), "Facing", node, "Fac")
        self.assertConstant(self.color(node, output), 1.0 / 3.0)
        self.assertTrue(self.p.base_color_lossy)

    def test_mix_two_textures(self):
        # The one which varies more is kept, the other one is its average.
        other = self.manager.images["other"].pixels.reshape(-1, 4)[:, :3].mean(axis=0)
        node = self.mix("mix", "multiply", 1.0, self.texture(), self.texture("other"))
        value = self.color(*node)
        self.assertEqual(value.image.image, "noise")
        self.assertTransform(value, lambda x: x * other, 1e-3)
        node = self.mix("mix", "multiply", 1.0, self.texture("other"), self.texture())
        value = self.color(*node)
        self.assertEqual(value.image.image, "noise")
        self.assertTransform(value, lambda x: x * other, 1e-3)
        self.assertTrue(self.p.base_color_lossy)
        # Weighted by the factor.
        node = self.mix("mix", "mix", 0.01, self.texture("other"), self.texture())
        self.assertEqual(self.color(*node).image.image, "other")
        # Not known: the first one, or the one with more weight.
        a, b = (self.node("attribute", attribute=name) for name in "AB")
        self.assertEqual(self.color(*self.mix("mix", "mix", 0.4, a, b)).attribute, "attribute1")
        self.assertEqual(self.color(*self.mix("mix", "mix", 0.6, a, b)).attribute, "attribute2")
        self.assertEqual(
            self.color(*self.mix("mix", "multiply", 0.6, a, b)).attribute, "attribute1")
        self.assertEqual(
            self.color(*self.mix("mix", "overlay", 0.6, a, b)).attribute, "attribute1")

    def math(self, math_type, a, b, value3=0.0, use_clamp=False):
        node = self.node("math", math_type=math_type, value3=value3, use_clamp=use_clamp)
        for value, name in ((a, "Value1"), (b, "Value2")):
            if isinstance(value, float):
                node.input(name).value = value
            else:
                self.link(value, "Alpha", node, name)
        return self.scalar(node, "Value")

    def alpha(self, value, alpha):
        return float(self.apply(value, (0.1, 0.2, 0.3, alpha))[0, 0])

    def test_math_linear(self):
        for math_type, f in (("multiply", lambda a, b: a * b), ("add", lambda a, b: a + b),
                             ("subtract", lambda a, b: a - b), ("divide", lambda a, b: a / b)):
            value = self.math(math_type, self.texture(), 0.3)
            self.assertAlmostEqual(self.alpha(value, 0.7), f(0.7, 0.3), 5)
            self.assertAlmostEqual(self.math(math_type, 0.7, 0.3).constant[0], f(0.7, 0.3), 5)
            if math_type != "divide":
                value = self.math(math_type, 0.3, self.texture())
                self.assertAlmostEqual(self.alpha(value, 0.7), f(0.3, 0.7), 5)
        self.assertConstant(self.math("add", 0.7, 0.6, use_clamp=True), 1.0)

    def test_math_functions(self):
        # Constants of what can't be folded.
        for math_type in mm.MATH:
            expected = float(mm.svm_math(math_type, 0.7, 0.3, 0.2))
            self.assertConstant(self.math(math_type, 0.7, 0.3, 0.2), expected)
        gray = noisy_image(3)
        gray[:, :, 3] = gray[:, :, 0]
        self.manager.add("alpha", gray)
        for math_type, f in (("power", lambda a: a ** 2.0), ("minimum", lambda a: min(a, 0.5)),
                             ("sine", math.sin)):
            c = 2.0 if math_type == "power" else 0.5
            value = self.math(math_type, self.texture("alpha"), c)
            alphas = gray[:, :, 3].ravel()
            target = np.array([f(a) for a in alphas])
            line = np.polyval(np.polyfit(alphas, target, 1), 0.6)
            self.assertAlmostEqual(
                float(value.out_row[0].sum() * 0.6 + value.out_offset[0]), line, 1)
            fitted = value.transformed(gray.reshape(-1, 4))[:, 0]
            best = np.polyval(np.polyfit(alphas, target, 1), alphas)
            self.assertLessEqual(((fitted - target) ** 2).sum(),
                                 ((best - target) ** 2).sum() * 1.001)

    def test_math_unknown_and_textures(self):
        node = self.node("math", math_type="multiply", value1=0.7)
        self.link(self.node("noise_texture"), "Fac", node, "Value2")
        self.assertConstant(self.scalar(node, "Value"), 0.7)
        node = self.node("math", math_type="multiply", value2=0.7)
        self.link(self.node("noise_texture"), "Fac", node, "Value1")
        value = self.scalar(node, "Value")
        self.assertConstant(value, 0.5)
        self.assertTrue(value.unknown)
        # The second texture is its average.
        self.manager.add("half", np.full((4, 4, 4), 0.5, np.float32))
        value = self.math("multiply", self.texture(), self.texture("half"))
        self.assertAlmostEqual(self.alpha(value, 0.8), 0.4, 5)
        value = self.math("add", self.node("attribute", attribute="A"),
                          self.node("attribute", attribute="B"))
        self.assertEqual(value.attribute, "attribute1")

    RAMP = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)), np.float32)
    RAMP_ALPHA = np.array((0.0, 0.25, 0.5, 1.0), np.float32)

    def ramp(self, **values):
        return self.node("rgb_ramp", ramp=self.RAMP, ramp_alpha=self.RAMP_ALPHA, **values)

    def test_ramp(self):
        node = self.ramp(fac=0.5)
        self.assertConstant(self.color(node, "Color"), (1.0, 0.5, 0.0))
        self.assertConstant(self.scalar(node, "Alpha"), 0.375)
        node = self.ramp(fac=0.5, interpolate=False)
        self.assertConstant(self.color(node, "Color"), (1.0, 0.0, 0.0))
        self.assertConstant(self.color(self.ramp(fac=2.0), "Color"), 1.0)
        # An empty ramp is the default.
        self.assertConstant(self.color(self.node("rgb_ramp"), "Color"), 0.8)

    def test_ramp_fit(self):
        node = self.ramp()
        bw = self.node("separate_color")
        self.link(self.texture(), "Color", bw, "Color")
        self.link(bw, "Red", node, "Fac")
        self.assertFit(self.color(node, "Color"), lambda x: np.stack(
            [np.interp(x[:, 0], np.linspace(0, 1, 4), self.RAMP[:, i]) for i in range(3)], axis=1))

    def test_ramp_spread(self):
        for name, output, spread in (("noise_texture", "Fac", 0.13),
                                     ("voronoi_texture", "Distance", 0.29),
                                     ("hair_info", "Random", 0.29),
                                     ("object_info", "Random", 0.29),
                                     ("geometry", "Pointiness", 0.0)):
            node = self.ramp()
            self.link(self.node(name), output, node, "Fac")
            value = self.color(node, "Color")
            total = np.zeros(3)
            for i in range(32):
                u = (i + 0.5) / 32
                x = min(max(0.5 + spread * 0.5513 * math.log(u / (1 - u)), 0.0), 1.0)
                total += [np.interp(x, np.linspace(0, 1, 4), self.RAMP[:, c]) for c in range(3)]
            self.assertConstant(value, total / 32)
            self.assertTrue(value.unknown)
            self.assertEqual(value.unknown_spread, 0.0)
            self.assertTrue(self.p.base_color_lossy)

    def test_curves(self):
        curves = np.stack((np.linspace(0, 1, 5) ** 2, np.linspace(0, 1, 5),
                           1 - np.linspace(0, 1, 5)), axis=1).astype(np.float32)
        node = self.node("rgb_curves", curves=curves, fac=0.5, value=(0.5, 0.25, 0.25))
        self.assertConstant(self.color(node, "Color"), (0.375, 0.25, 0.5))
        # Extrapolated.
        node["value"] = (0.0, 1.5, 0.0)
        self.assertConstant(self.color(node, "Color"), (0.0, 1.5, 0.5))
        node["extrapolate"] = False
        self.assertConstant(self.color(node, "Color"), (0.0, 1.25, 0.5))
        self.link(self.texture(), "Color", node, "Color")
        self.assertFit(self.color(node, "Color"), lambda x: np.stack(
            (0.5 * x[:, 0] + 0.5 * np.interp(x[:, 0], np.linspace(0, 1, 5), curves[:, 0]),
             x[:, 1], np.full(len(x), 0.5)), axis=1))
        # An empty curve passes the color.
        self.assertConstant(
            self.color(self.node("rgb_curves", value=(0.1, 0.2, 0.3)), "Color"), (0.1, 0.2, 0.3))

    def test_float_curve(self):
        node = self.node("float_curve", curve=np.array((0.0, 0.5, 2.0), np.float32),
                         fac=1.0, value=0.75)
        self.assertConstant(self.scalar(node, "Value"), 1.25)
        node = self.node("float_curve", curve=np.array((0.0, 1.0), np.float32),
                         min_x=-1.0, max_x=1.0, fac=1.0, value=0.0)
        self.assertConstant(self.scalar(node, "Value"), 0.5)

    def test_hsv(self):
        node = self.node("hsv", value=0.25)
        self.link(self.texture(), "Color", node, "Color")
        self.assertTransform(self.color(node, "Color"), lambda x: 0.25 * x)
        node = self.node("hsv", value=0.5, hue=0.5 + 1.0 / 3.0, color=(1.0, 0.0, 0.0), fac=0.5)
        self.assertConstant(self.color(node, "Color"), (0.5, 0.25, 0.0))
        node = self.node("hsv", saturation=0.0, color=(1.0, 0.25, 0.0))
        self.assertConstant(self.color(node, "Color"), 1.0)
        node = self.node("hsv", saturation=0.5)
        self.link(self.texture(), "Color", node, "Color")
        self.assertFit(self.color(node, "Color"),
                       lambda x: 0.5 * x + 0.5 * x.max(axis=1, keepdims=True))

    def test_gamma(self):
        node = self.node("gamma", gamma=2.0, color=(0.5, 0.0, -0.5))
        self.assertConstant(self.color(node, "Color"), (0.25, 0.0, -0.5))
        node = self.node("gamma", gamma=2.0)
        self.link(self.texture(), "Color", node, "Color")
        self.assertFit(self.color(node, "Color"), lambda x: x ** 2)
        node = self.node("gamma", gamma=1.0)
        self.link(self.texture(), "Color", node, "Color")
        self.assertTrue(self.color(node, "Color").out_transform_is_identity())

    def test_bright_contrast(self):
        node = self.node("brightness_contrast", bright=0.1, contrast=0.5, color=(0.5, 1.0, 0.0))
        self.assertConstant(self.color(node, "Color"), (0.6, 1.35, 0.0))

    def test_clamp(self):
        node = self.node("clamp", value=0.9, min=0.2, max=0.6)
        self.assertConstant(self.scalar(node, "Result"), 0.6)
        node = self.node("clamp", value=0.5, min=0.6, max=0.2)
        self.assertConstant(self.scalar(node, "Result"), 0.2)
        node["clamp_type"] = "range"
        self.assertConstant(self.scalar(node, "Result"), 0.5)

    def test_map_range(self):
        values = dict(value=0.3, from_min=0.1, from_max=0.9, to_min=2.0, to_max=4.0)
        self.assertConstant(self.scalar(self.node("map_range", **values), "Result"), 2.5)
        node = self.node("map_range", range_type="stepped", steps=3.0, **values)
        self.assertConstant(self.scalar(node, "Result"), 2.0 + 2.0 * 1.0 / 3.0)
        node = self.node("map_range", range_type="smoothstep", **values)
        self.assertConstant(self.scalar(node, "Result"), 2.0 + 2.0 * (0.0625 * 2.5))
        node = self.node("map_range", range_type="smootherstep", **values)
        t = 0.25
        self.assertConstant(self.scalar(node, "Result"),
                            2.0 + 2.0 * t ** 3 * (t * (t * 6 - 15) + 10))
        node = self.node("map_range", from_min=1.0, from_max=1.0)
        self.assertConstant(self.scalar(node, "Result"), 0.0)
        node = self.node("map_range", **values)
        self.link(self.texture(), "Alpha", node, "Value")
        self.assertAlmostEqual(self.alpha(self.scalar(node, "Result"), 0.3), 2.5, 5)

    def test_unknown(self):
        for name in ("checker_texture", "brick_texture", "gradient_texture", "wave_texture",
                     "magic_texture", "noise_texture", "gabor_texture", "voronoi_texture",
                     "white_noise_texture", "sky_texture", "combine_color", "blackbody",
                     "wavelength", "object_info", "vector_math", "geometry", "ambient_occlusion"):
            node = self.node(name)
            output = next(o.ui_name for o in node.type.outputs)
            value = self.color(node, output)
            self.assertConstant(value, 0.8)
            self.assertTrue(value.unknown)
            self.assertTrue(self.p.base_color_lossy)
        # Only the base color counts.
        bsdf = self.node("principled_bsdf")
        self.link(self.node("noise_texture"), "Fac", bsdf, "Roughness")
        self.assertFalse(self.surface(bsdf).base_color_lossy)

    def test_fit_on_attribute(self):
        # Without texels: over the unit cube.
        node = self.node("gamma", gamma=2.0)
        self.link(self.node("vertex_color"), "Color", node, "Color")
        value = self.color(node, "Color")
        x = (np.arange(6) + 0.5) / 6
        slope, offset = np.polyfit(x, x ** 2, 1)
        self.assertClose(value.out_row[:3, :3], np.eye(3) * slope, 1e-3)
        self.assertClose(value.out_offset[:3], (offset,) * 3, 1e-3)

    def test_chained_fit(self):
        # A fit over a linear transform replaces it.
        invert = self.node("invert")
        self.link(self.texture(), "Color", invert, "Color")
        gamma = self.node("gamma", gamma=2.0)
        self.link(invert, "Color", gamma, "Color")
        bright = self.node("brightness_contrast", bright=2.0)
        self.link(gamma, "Color", bright, "Color")
        self.assertFit(self.color(bright, "Color"), lambda x: (1 - x) ** 2 + 2.0)

    def test_constant_image_fit(self):
        self.manager.add("half", np.full((4, 4, 4), 0.5, np.float32))
        node = self.node("gamma", gamma=2.0)
        self.link(self.texture("half"), "Color", node, "Color")
        value = self.color(node, "Color")
        self.assertClose(self.apply(value, (0.5,) * 4)[0, :3], (0.25,) * 3, 1e-4)

    def test_analysis_does_not_read_images(self):
        node = self.node("gamma", gamma=2.0)
        self.link(self.texture(), "Color", node, "Color")
        self.builder.set_analysis(True)
        with mock.patch.object(self.manager, "get", side_effect=AssertionError):
            value = self.color(node, "Color")
        self.assertEqual(value.type, AnariValue.IMAGE)

    def test_shared_nodes(self):
        # A chain in which every node uses the one before it twice.
        node = self.texture()
        for _i in range(25):
            mix = self.node("mix", mix_type="mix", fac=0.5)
            for input in ("Color1", "Color2"):
                self.link(node, "Color", mix, input)
            node = mix
        self.assertEqual(self.color(node, "Color").type, AnariValue.IMAGE)
        self.assertTrue(self.p.base_color_lossy)


class LightAndView(Base):
    def test_ray_length(self):
        node = self.node("math", math_type="multiply", value2=2.0)
        self.link(self.node("light_path"), "Ray Length", node, "Value1")
        emission = self.node("emission", color=(1.0, 1.0, 1.0))
        self.link(node, "Value", emission, "Strength")
        self.builder.set_light_ray_length(3.0)
        self.assertConstant(self.surface(emission).emissive, 6.0)
        self.builder.set_light_ray_length(-1.0)
        self.assertTrue(self.surface(emission).emissive_lossy)

    def test_falloff(self):
        for output, expected in (("Quadratic", 10.0), ("Linear", 30.0), ("Constant", 90.0)):
            emission = self.node("emission", color=(1.0, 1.0, 1.0))
            falloff = self.node("light_falloff", strength=10.0)
            self.link(falloff, output, emission, "Strength")
            self.assertConstant(self.surface(emission).emissive, 10.0)
            self.builder.set_light_ray_length(3.0)
            self.assertConstant(self.surface(emission).emissive, expected)
            falloff["smooth"] = 1.0
            self.assertConstant(self.surface(emission).emissive, expected * 0.9)
            self.builder.set_light_ray_length(-1.0)

    @staticmethod
    def fresnel(eta, c):
        g = math.sqrt(eta * eta - 1 + c * c)
        a = (g - c) / (g + c)
        b = (c * (g + c) - 1) / (c * (g - c) + 1)
        return 0.5 * a * a * (1 + b * b)

    def test_view_cosine(self):
        c = 0.4
        self.builder.set_view_cosine(c)
        node = self.node("layer_weight")
        self.assertConstant(self.scalar(node, "Facing"), 0.6)
        self.assertConstant(self.scalar(node, "Fresnel"), self.fresnel(2.0, c))
        node = self.node("layer_weight", blend=0.25)
        self.assertConstant(self.scalar(node, "Facing"), 1 - c ** 0.5)
        node = self.node("layer_weight", blend=0.75)
        self.assertConstant(self.scalar(node, "Facing"), 1 - c ** 2)
        self.assertConstant(self.scalar(self.node("fresnel", IOR=1.4), "Fac"),
                            self.fresnel(1.4, c))
        # Total reflection.
        self.assertConstant(self.scalar(self.node("fresnel", IOR=0.5), "Fac"), 1.0)
        self.builder.set_view_cosine(-1.0)
        value = self.scalar(self.node("fresnel"), "Fac")
        self.assertTrue(value.unknown)
        self.assertConstant(value, 0.5)


class Coordinates(Base):
    def mapped(self, vector_node, output, **values):
        texture = self.texture(**values)
        self.link(vector_node, output, texture, "Vector")
        return self.color(texture, "Color")

    def test_sources(self):
        node = self.node("texture_coordinate")
        self.assertEqual(self.mapped(node, "UV").attribute, "attribute0")
        self.assertEqual(self.mapped(node, "Object").attribute, "objectPosition")
        self.assertEqual(self.mapped(node, "Normal").attribute, "objectNormal")
        self.assertEqual(self.mapped(node, "Generated").attribute, "attribute1")
        self.assertEqual(self.slots.get(self.shader).find("generated"), 1)
        self.assertEqual(
            self.mapped(self.node("uvmap", attribute="UV2"), "UV").attribute, "attribute2")
        self.assertEqual(
            self.mapped(self.node("attribute", attribute="UV3"), "Vector").attribute, "attribute3")
        self.assertEqual(self.mapped(self.node("uvmap"), "UV").attribute, "attribute0")
        # All slots used: the default UV map.
        self.assertEqual(
            self.mapped(self.node("uvmap", attribute="UV4"), "UV").attribute, "attribute0")
        # Through a conversion.
        self.assertEqual(
            self.mapped(self.node("attribute", attribute="UV2"), "Color").attribute, "attribute2")
        # Not supported.
        self.assertEqual(
            self.mapped(self.node("noise_texture"), "Color").attribute, "attribute0")

    def test_generated_without_slot(self):
        self.slots.get(self.shader).num_slots = 1
        self.slots.num_slots = 1
        value = self.mapped(self.node("texture_coordinate"), "Generated")
        self.assertEqual(value.attribute, "objectPosition")

    def point(self, value, p):
        return mm.transform_points(value.in_transform, np.array([p], np.float32))[0]

    def test_mapping(self):
        values = dict(location=(1.0, 2.0, 3.0), rotation=(0.0, 0.0, math.pi / 2),
                      scale=(2.0, 3.0, 4.0))
        expected = {
            "point": (1.0 - 6.0, 2.0 + 2.0, 3.0 + 4.0),
            "vector": (-6.0, 2.0, 4.0),
            "normal": (-2.0, 1.0, 1.0),
        }
        for mapping_type, result in expected.items():
            node = self.node("mapping", mapping_type=mapping_type, **values)
            value = self.mapped(node, "Vector")
            self.assertClose(self.point(value, (1.0, 2.0, 1.0)), result, 1e-5)
        node = self.node("mapping", mapping_type="texture", **values)
        value = self.mapped(node, "Vector")
        self.assertClose(self.point(value, expected["point"]), (1.0, 2.0, 1.0), 1e-5)
        # Two mappings: the one next to the image is applied last.
        first = self.node("mapping", location=(1.0, 0.0, 0.0))
        second = self.node("mapping", scale=(2.0, 2.0, 2.0))
        self.link(self.node("texture_coordinate"), "Object", first, "Vector")
        self.link(first, "Vector", second, "Vector")
        value = self.mapped(second, "Vector")
        self.assertClose(self.point(value, (1.0, 1.0, 1.0)), (4.0, 2.0, 2.0))
        self.assertEqual(value.attribute, "objectPosition")

    def test_texture_mapping(self):
        texture = self.texture()
        texture["tex_mapping.translation"] = (1.0, 0.0, 0.0)
        texture["tex_mapping.scale"] = (2.0, 2.0, 0.0)
        texture["tex_mapping.type"] = "point"
        texture["tex_mapping.x_mapping"] = "y"
        texture["tex_mapping.y_mapping"] = "x"
        texture["tex_mapping.z_mapping"] = "none"
        value = self.color(texture, "Color")
        self.assertClose(self.point(value, (0.25, 0.5, 5.0)), (2.0, 0.5, 0.0))
        texture["tex_mapping.type"] = "texture"
        value = self.color(texture, "Color")
        self.assertClose(self.point(value, (0.25, 0.5, 5.0)), (-0.25, 0.125, 0.0))

    def test_euler_order(self):
        a = mm.transform_euler((0.3, 0.5, 0.7))
        from anari_render.svm import vec
        rows = vec.euler_to_transform(tuple(np.float32(x) for x in (0.3, 0.5, 0.7)))
        self.assertClose(a[:, :3], [[float(x) for x in row[:3]] for row in rows])

    def test_singular_inverse(self):
        self.assertTrue(np.isfinite(mm.transform_inverse(mm.transform_scale((0, 0, 0)))).all())
        tfm = mm.transform_multiply(mm.transform_translate((1, 2, 3)),
                                    mm.transform_euler((0.3, 0.5, 0.7)),
                                    mm.transform_scale((2, 3, 4)))
        self.assertClose(mm.transform_multiply(tfm, mm.transform_inverse(tfm)), np.eye(3, 4), 1e-5)


class Statistics(Base):
    def test_surface(self):
        # The left half of the image is black, the right one white; the mesh only uses the left.
        pixels = np.zeros((8, 8, 4), np.float32)
        pixels[:, 4:] = 1.0
        self.manager.add("halves", pixels)
        calls = []

        def attribute(shader, name):
            calls.append((shader, name))
            return np.array([(x / 10, 0.5, 0, 1) for x in range(5)], np.float32)

        self.builder.set_surface_attribute(attribute)
        value = self.color(self.texture("halves"), "Color")
        self.assertClose(self.builder.average_value(value), (0, 0, 0, 0))
        average, variance = self.builder.value_statistics(value, self.shader)
        self.assertEqual(variance, 0.0)
        self.assertEqual(calls, [(self.shader, "attribute0")])
        # With the transform of the texture coordinates and the one of the output.
        value.in_transform = mm.transform_translate((0.5, 0, 0))
        value.apply_scale(0.5)
        self.assertClose(self.builder.average_value(value), (0.5, 0.5, 0.5, 1.0))
        # Not for the analysis.
        self.builder.set_analysis(True)
        self.assertIsNone(self.builder.average_value(value))

    def test_variance(self):
        pixels = np.zeros((8, 8, 4), np.float32)
        pixels[:, 4:, 0] = 1.0
        self.manager.add("halves", pixels)
        value = self.color(self.texture("halves"), "Color")
        average, variance = self.builder.value_statistics(value)
        self.assertClose(average, (0.5, 0, 0, 0))
        self.assertAlmostEqual(variance, 0.25)

    def test_attribute(self):
        value = self.color(self.node("vertex_color"), "Color")
        self.assertIsNone(self.builder.average_value(value))
        self.builder.set_surface_attribute(
            lambda shader, name: np.array(((0, 0, 0, 1), (1, 0.5, 0, 1)), np.float32))
        self.assertClose(self.builder.average_value(value), (0.5, 0.25, 0, 1))
        self.assertEqual(self.builder.value_statistics(AnariValue.from_float(0.5))[1], 0.0)

    def test_without_attribute(self):
        self.builder.set_surface_attribute(lambda shader, name: None)
        value = self.color(self.texture("other"), "Color")
        mean = self.manager.images["other"].pixels.reshape(-1, 4).mean(axis=0)
        self.assertClose(self.builder.average_value(value), mean, 1e-4)


class MaskMix(Base):
    def mask_mix(self, fac_node, output, a=None, b=None):
        node = self.node("mix_closure")
        a = a or self.node("diffuse_bsdf", color=(0.1, 0.2, 0.3))
        b = b or self.node("glossy_bsdf", color=(0.9, 0.9, 0.9), roughness=0.25)
        self.link(a, a.type.outputs[0].ui_name, node, "Closure1")
        self.link(b, b.type.outputs[0].ui_name, node, "Closure2")
        if fac_node is not None:
            self.link(fac_node, output, node, "Fac")
        self.surface(node)
        return self.builder.evaluate_mask_mix(self.shader)

    def test_mask(self):
        a, b = self.mask_mix(self.node("noise_texture"), "Fac")
        mask = AnariValue(AnariValue.ARRAY)
        mask.array = self.device.new_array2d("UFIXED8_VEC4", np.zeros((4, 4, 4), np.uint8))
        mask.attribute = "attribute3"
        p = AnariPrincipled.mix_masked(a, b, mask)
        self.assertEqual(p.base_color.type, AnariValue.ARRAY)
        self.assertClose(self.apply(p.base_color, (0.25, 9, 9, 9))[0], (0.3, 0.375, 0.45, 1.0))
        self.assertClose(self.apply(p.roughness, (0.5, 9, 9, 9))[0, 0], 0.625)
        self.assertConstant(p.opacity, 1.0)
        self.assertTrue(p.has_bsdf)
        self.assertFalse(p.is_diffuse)
        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        sampler = material.params["baseColor"]
        self.assertIs(sampler.params["image"], mask.array)
        self.assertEqual(sampler.params["inAttribute"], "attribute3")
        self.assertEqual(sampler.params["wrapMode1"], "clampToEdge")
        self.assertNotIn("inTransform", sampler.params)
        self.assertEqual(mask.array.releases, 0)

    def test_film(self):
        a = AnariPrincipled(has_bsdf=True, ior=1.2)
        b = AnariPrincipled(has_bsdf=True, ior=1.6, iridescence=1.0, iridescence_thickness=300.0)
        p = AnariPrincipled.mix_masked(a, b, AnariValue(AnariValue.ATTRIBUTE))
        self.assertAlmostEqual(p.ior, 1.4)
        self.assertEqual(p.iridescence_thickness, 300.0)
        b.has_bsdf = False
        self.assertAlmostEqual(AnariPrincipled.mix_masked(
            a, b, AnariValue(AnariValue.ATTRIBUTE)).ior, 1.2)

    def test_refused(self):
        # Constant factors, view dependent ones, textured parameters, cutouts.
        self.assertIsNone(self.mask_mix(None, None))
        self.assertIsNone(self.mask_mix(self.node("value", value=0.3), "Value"))
        self.assertIsNone(self.mask_mix(self.node("layer_weight"), "Facing"))
        textured = self.node("diffuse_bsdf")
        self.link(self.texture(), "Color", textured, "Color")
        self.assertIsNone(self.mask_mix(self.node("noise_texture"), "Fac", a=textured))
        transparent = self.node("transparent_bsdf")
        self.assertIsNone(self.mask_mix(self.texture(), "Alpha", a=transparent))
        self.assertIsNotNone(self.mask_mix(self.texture(), "Alpha"))
        self.assertIsNotNone(self.mask_mix(self.node("noise_texture"), "Fac", a=transparent))
        self.surface(self.node("diffuse_bsdf"))
        self.assertIsNone(self.builder.evaluate_mask_mix(self.shader))
        self.assertIsNone(self.builder.evaluate_mask_mix(None))


class World(Base):
    def background(self, **values):
        node = self.node("background_shader", **values)
        self.graph.output.input("Surface").disconnect()
        self.graph.connect(node.output("Background"), self.graph.output.input("Surface"))
        return node

    def evaluate(self):
        return self.builder.evaluate_background(self.shader)

    def test_constant(self):
        self.background(color=(0.1, 0.2, 0.3), strength=2.0)
        b = self.evaluate()
        self.assertEqual((b.color, b.strength, b.exact), ((0.1, 0.2, 0.3), 2.0, True))
        self.assertIsNone(b.image)

    def test_image(self):
        node = self.background()
        texture = self.node("environment_texture", image="noise")
        mapping = self.node("mapping", rotation=(0.0, 0.0, 0.5))
        self.link(self.node("texture_coordinate"), "Generated", mapping, "Vector")
        self.link(mapping, "Vector", texture, "Vector")
        self.link(texture, "Color", node, "Color")
        b = self.evaluate()
        self.assertIs(b.image, texture)
        self.assertTrue(b.exact)
        self.assertEqual(b.color, (1.0, 1.0, 1.0))
        self.assertClose(b.mapping, mm.transform_euler((0.0, 0.0, 0.5)))
        texture["projection"] = "mirror_ball"
        self.assertFalse(self.evaluate().exact)
        # Scaled.
        texture["projection"] = "equirectangular"
        node.input("Color").disconnect()
        mix = self.node("mix", mix_type="multiply", fac=1.0, color2=(0.5, 1.0, 2.0))
        self.link(texture, "Color", mix, "Color1")
        self.link(mix, "Color", node, "Color")
        b = self.evaluate()
        self.assertEqual((b.color, b.exact), ((0.5, 1.0, 2.0), False))

    def test_procedural(self):
        node = self.background()
        self.link(self.node("sky_texture"), "Color", node, "Color")
        b = self.evaluate()
        self.assertFalse(b.exact)
        self.assertEqual(b.color, (0.0, 0.0, 0.0))
        node.input("Color").disconnect()
        self.link(self.node("vertex_color"), "Color", node, "Color")
        self.assertClose(self.evaluate().color, (0.05,) * 3)
        node.input("Color").disconnect()
        self.link(self.rgb((0.1, 0.2, 0.3)), "Color", node, "Color")
        b = self.evaluate()
        self.assertClose(b.color, (0.1, 0.2, 0.3))
        self.assertFalse(b.exact)
        self.link(self.node("value", value=1.0), "Value", node, "Strength")
        self.assertFalse(self.evaluate().exact)

    def test_mix(self):
        a = self.node("background_shader", color=(1.0, 0.0, 0.0))
        b = self.node("background_shader", color=(0.0, 1.0, 0.0))
        mix = self.node("mix_closure")
        self.link(a, "Background", mix, "Closure1")
        self.graph.connect(mix.output("Closure"), self.graph.output.input("Surface"))
        self.assertEqual(self.evaluate().color, (1.0, 0.0, 0.0))
        self.link(b, "Background", mix, "Closure2")
        result = self.evaluate()
        self.assertEqual((result.color, result.exact), ((0.0, 1.0, 0.0), False))

    def test_none(self):
        self.assertTrue(self.evaluate().exact)
        self.assertEqual(self.evaluate().color, (0.0, 0.0, 0.0))
        self.assertTrue(self.builder.evaluate_background(None).exact)
        diffuse = self.node("diffuse_bsdf")
        self.graph.connect(diffuse.output("BSDF"), self.graph.output.input("Surface"))
        self.assertFalse(self.evaluate().exact)

    def test_slots_of_the_last_shader(self):
        self.surface(self.node("principled_bsdf"))
        world = Shader(ir.ShaderGraph())
        node = world.graph.add("background_shader")
        texture = world.graph.add("environment_texture")
        texture.image = "noise"
        coordinate = world.graph.add("texture_coordinate")
        world.graph.connect(coordinate.output("Generated"), texture.input("Vector"))
        world.graph.connect(texture.output("Color"), node.input("Color"))
        world.graph.connect(node.output("Background"), world.graph.output.input("Surface"))
        self.builder.evaluate_background(world)
        self.assertEqual(self.slots.get(self.shader).slots, [""])


class VolumeTest(Base):
    def volume(self, node):
        self.graph.output.input("Volume").disconnect()
        self.graph.connect(next(iter(node.outputs.values())), self.graph.output.input("Volume"))
        return self.builder.evaluate_volume(self.shader)

    def test_nodes(self):
        self.assertFalse(self.builder.evaluate_volume(self.shader).valid)
        v = self.volume(self.node(
            "principled_volume", color=(0.1, 0.2, 0.3), density=2.0, anisotropy=0.5,
            absorption_color=(0.5, 0.5, 0.5), emission_color=(1.0, 0.0, 0.0),
            emission_strength=3.0, density_attribute="smoke"))
        self.assertTrue(v.valid)
        self.assertClose(v.color, (0.1, 0.2, 0.3))
        self.assertClose(v.absorption_color, (0.5,) * 3)
        self.assertEqual((v.density, v.anisotropy, v.emission_strength, v.density_attribute),
                         (2.0, 0.5, 3.0, "smoke"))
        v = self.volume(self.node("principled_volume"))
        self.assertEqual(v.density_attribute, "density")
        v = self.volume(self.node("scatter_volume", color=(0.1, 0.2, 0.3), density=3.0,
                                  anisotropy=0.2))
        self.assertClose(v.color, (0.1, 0.2, 0.3))
        self.assertEqual(v.density, 3.0)
        v = self.volume(self.node("absorption_volume", color=(0.1, 0.2, 0.3), density=3.0))
        self.assertClose(v.absorption_color, (0.1, 0.2, 0.3))
        self.assertClose(v.color, (0.0,) * 3)
        v = self.volume(self.node("emission", color=(0.1, 0.2, 0.3), strength=2.0))
        self.assertEqual((v.density, v.emission_strength), (0.0, 2.0))

    def test_combined(self):
        a = self.node("scatter_volume", color=(1.0, 0.0, 0.0), density=1.0, anisotropy=0.3)
        b = self.node("scatter_volume", color=(0.0, 1.0, 0.0), density=3.0)
        for name, density in (("add_closure", 4.0), ("mix_closure", 2.0)):
            node = self.node(name)
            self.link(a, "Volume", node, "Closure1")
            v = self.volume(node)
            self.assertEqual(v.density, 1.0)
            self.link(b, "Volume", node, "Closure2")
            v = self.volume(node)
            self.assertClose(v.density, density)
            self.assertClose(v.color, (0.25, 0.75, 0.0))
            self.assertClose(v.anisotropy, 0.3)
            self.assertEqual(v.emission_strength, 1.0)
            self.assertClose(v.emission_color, (0.0, 0.0, 0.0))


class Samplers(Base):
    def test_image(self):
        for extension, wrap in (("periodic", "repeat"), ("clamp", "clampToEdge"),
                                ("black", "clampToBorder"), ("mirror", "mirrorRepeat")):
            value = self.color(self.texture(extension=extension), "Color")
            sampler = self.builder.create_sampler(value)
            self.assertEqual(sampler.subtype, "image2D")
            self.assertEqual(sampler.commits, 1)
            self.assertEqual(set(sampler.params), {
                "image", "wrapMode1", "wrapMode2", "filter", "inAttribute"})
            self.assertEqual(sampler.params["wrapMode1"], wrap)
            self.assertEqual(sampler.params["wrapMode2"], wrap)
            self.assertEqual(sampler.params["filter"], "linear")
            self.assertEqual(sampler.params["inAttribute"], "attribute0")
        value = self.color(self.texture(interpolation="closest"), "Color")
        self.assertEqual(self.builder.create_sampler(value).params["filter"], "nearest")
        value = self.color(self.node("environment_texture", image="noise"), "Color")
        self.assertEqual(self.builder.create_sampler(value).params["wrapMode1"], "repeat")

    def test_transforms(self):
        texture = self.texture()
        mapping = self.node("mapping", location=(5.0, 6.0, 7.0), scale=(2.0, 3.0, 4.0))
        self.link(mapping, "Vector", texture, "Vector")
        value = self.color(texture, "Color")
        value.out_row = np.arange(16, dtype=np.float32).reshape(4, 4)
        value.out_offset = np.array((1, 2, 3, 4), np.float32)
        sampler = self.builder.create_sampler(value)
        # Column-major.
        self.assertClose(sampler.params["inTransform"],
                         (2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 5, 6, 7, 1))
        self.assertClose(sampler.params["outTransform"],
                         (0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15))
        self.assertEqual(sampler.params["outOffset"], (1.0, 2.0, 3.0, 4.0))

    def test_attribute(self):
        p = self.surface(self.node("principled_bsdf"))
        p.base_color = AnariValue(AnariValue.ATTRIBUTE)
        p.base_color.attribute = "color"
        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        self.assertEqual((material.params["baseColor"], material.types["baseColor"]),
                         ("color", "STRING"))
        p.base_color.apply_scale(0.5)
        self.builder.set_material(material, "physicallyBased", p)
        sampler = material.params["baseColor"]
        self.assertEqual((sampler.subtype, sampler.releases), ("transform", 1))
        self.assertEqual(set(sampler.params), {"inAttribute", "outTransform", "outOffset"})

    def test_textured_parameters(self):
        bsdf = self.node("principled_bsdf")
        texture = self.texture()
        self.link(texture, "Alpha", bsdf, "Alpha")
        self.link(texture, "Alpha", bsdf, "Transmission Weight")
        p = self.surface(bsdf)
        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        self.assertEqual(material.params["alphaMode"], "blend")
        self.assertEqual(material.params["thickness"], 1.0)
        self.assertIs(material.params["opacity"].params["image"],
                      material.params["transmission"].params["image"])

    def test_missing_image(self):
        p = self.surface(self.node("principled_bsdf"))
        p.base_color = self.color(self.texture("missing"), "Color")
        self.assertEqual(p.base_color.type, AnariValue.IMAGE)
        material = self.device.new("material", "physicallyBased")
        self.builder.set_material(material, "physicallyBased", p)
        self.assertNotIn("baseColor", material.params)
        self.assertIsNone(self.builder.create_sampler(AnariValue.from_float(0.5)))


class ImageCacheTest(Base):
    def test_formats(self):
        byte = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        self.manager.add("byte", byte)
        self.manager.add("srgb", byte, srgb=True)
        self.manager.add("gray", np.array(((1, 2), (3, 4)), np.uint8))
        self.manager.add("half", np.full((2, 2, 4), 0.5, np.float16))
        self.manager.add("short", np.full((2, 2, 4), 65535, np.uint16))
        for ref, data_type in (("byte", "UFIXED8_VEC4"), ("srgb", "UFIXED8_RGBA_SRGB"),
                               ("gray", "UFIXED8_VEC4"), ("noise", "FLOAT32_VEC4"),
                               ("half", "FLOAT32_VEC4"), ("short", "FLOAT32_VEC4")):
            self.assertEqual(self.images.get(self.texture(ref)).subtype, data_type)
        np.testing.assert_array_equal(self.images.get(self.texture("byte")).data, byte)
        np.testing.assert_array_equal(
            self.images.get(self.texture("gray")).data[1, 0], (3, 3, 3, 255))
        self.assertEqual(self.images.get(self.texture("short")).data[0, 0, 0], 1.0)
        self.assertIsNone(self.images.get(self.texture("missing")))
        self.assertIsNone(self.images.get(self.texture(None)))
        self.assertIsNone(self.images.get(None))
        # UDIM tiles are not available.
        self.assertIsNone(self.images.get(
            self.texture("byte", tiles=np.array((1001, 1002), np.int32))))

    def test_versions(self):
        node = self.texture()
        array = self.images.get(node)
        sampler = self.images.get_sampler(node)
        self.assertIs(self.images.get(node), array)
        self.assertIs(self.images.get_sampler(SimpleNamespace(image="noise")), sampler)
        self.assertIs(sampler.params["image"], array)
        self.manager.images["noise"].version = 2
        self.assertIsNot(self.images.get(node), array)
        self.assertEqual((array.releases, sampler.releases), (1, 1))
        self.assertIsNot(self.images.get_sampler(node), sampler)

    def test_garbage_collect(self):
        array = self.images.get(self.texture())
        other = self.images.get(self.texture("other"))
        self.images.garbage_collect()
        self.images.get(self.texture())
        self.images.garbage_collect()
        self.assertEqual((array.releases, other.releases), (0, 1))
        self.images.release()
        self.assertEqual(array.releases, 1)

    def test_sample(self):
        pixels = np.zeros((4, 8, 4), np.uint8)
        pixels[:, :, 0] = np.arange(8) * 10
        pixels[:, :, 1] = np.arange(4)[:, None]
        pixels[:, :, 3] = 128
        self.manager.add("byte", pixels)
        texels = self.images.sample_texels(self.texture("byte"), 4)
        self.assertEqual(texels.dtype, np.float32)
        self.assertClose(texels * 255, ((20, 1, 0, 128), (60, 1, 0, 128),
                                        (20, 3, 0, 128), (60, 3, 0, 128)), 1e-3)
        self.assertEqual(len(self.images.sample_texels(self.texture("byte"), 4096)), 32)
        self.assertIsNone(self.images.sample_texels(self.texture("missing"), 4))
        self.manager.images["byte"].srgb = True
        texels = self.images.sample_texels(self.texture("byte"), 4)
        self.assertClose(texels[0, 0], ((20 / 255 + 0.055) / 1.055) ** 2.4)
        self.assertClose(texels[0, 3], 128 / 255)

    def test_lookup(self):
        pixels = np.zeros((2, 4, 4), np.float32)
        pixels[:, :, 0] = np.arange(4)
        pixels[:, :, 1] = np.arange(2)[:, None]
        pixels[:, :, 3] = 1.0
        self.manager.add("grid", pixels)

        def lookup(extension, *uv):
            node = self.texture("grid", extension=extension)
            return self.images.lookup_texels(node, np.array([uv], np.float32))[0].tolist()

        self.assertEqual(lookup("periodic", 0.3, 0.6), [1, 1, 0, 1])
        self.assertEqual(lookup("periodic", -0.1, 1.1), [3, 0, 0, 1])
        self.assertEqual(lookup("clamp", -0.1, 1.1), [0, 1, 0, 1])
        self.assertEqual(lookup("clamp", 1e38, -1e38), [3, 0, 0, 1])
        self.assertEqual(lookup("black", -0.1, 0.5), [0, 0, 0, 0])
        self.assertEqual(lookup("black", 1.0, 0.5), [3, 1, 0, 1])
        self.assertEqual(lookup("mirror", 1.1, 0.1), [3, 0, 0, 1])
        self.assertEqual(lookup("mirror", -0.1, 0.1), [0, 0, 0, 1])
        self.assertEqual(lookup("periodic", float("nan"), float("inf")), [0, 0, 0, 1])


class Bake(Base):
    def link_surface(self, node):
        self.surface(node)

    def bake(self, mode):
        return mat.link_bake(self.shader, mode)

    def baked_value(self, mode):
        """What the baked input is for constant nodes, with the builder instead of the
        evaluator."""
        graph, sock = self.bake(mode)
        self.assertIsNot(graph, self.graph)
        self.assertIs(sock, graph.output.input("Displacement"))
        return self.builder._evaluate_input(sock, AnariValue.from_float(0.0))

    def lit(self, color):
        node = self.node("noise_texture")
        mix = self.node("mix", mix_type="mix", fac=1.0, color2=color)
        self.link(node, "Color", mix, "Color1")
        return mix

    def test_base_color(self):
        for name in ("principled_bsdf", "metallic_bsdf", "diffuse_bsdf", "glass_bsdf"):
            bsdf = self.node(name)
            input = "Base Color" if name in ("principled_bsdf", "metallic_bsdf") else "Color"
            self.link(self.node("checker_texture"), "Color", bsdf, input)
            self.link_surface(bsdf)
            graph, sock = self.bake(mat.BAKE_BASE_COLOR)
            # Converted from color to vector.
            self.assertEqual(sock.link.parent.type.name, "convert_color_to_vector")
            self.assertEqual(
                next(iter(sock.link.parent.inputs.values())).link.parent.type.name,
                "checker_texture")
            # The graph of the shader is as it was.
            self.assertIsNone(self.graph.output.input("Displacement").link)
        # A constant color.
        self.link_surface(self.node("diffuse_bsdf"))
        self.assertIsNone(self.bake(mat.BAKE_BASE_COLOR))

    def test_displacement_method(self):
        bsdf = self.node("diffuse_bsdf")
        self.link(self.node("checker_texture"), "Color", bsdf, "Color")
        self.link_surface(bsdf)
        self.assertIsNotNone(self.bake(mat.BAKE_BASE_COLOR))
        for method in ("true", "both"):
            self.shader.displacement_method = method
            self.assertIsNone(self.bake(mat.BAKE_BASE_COLOR))

    def test_linked_displacement(self):
        bsdf = self.node("diffuse_bsdf")
        self.link(self.node("checker_texture"), "Color", bsdf, "Color")
        self.link_surface(bsdf)
        displacement = self.node("displacement")
        self.link(displacement, "Displacement", self.graph.output, "Displacement")
        _graph, sock = self.bake(mat.BAKE_BASE_COLOR)
        self.assertEqual(sock.link.parent.type.name, "convert_color_to_vector")

    def mixed(self, fac_node, output, a, b):
        mix = self.node("mix_closure")
        self.link(a, a.type.outputs[0].ui_name, mix, "Closure1")
        self.link(b, b.type.outputs[0].ui_name, mix, "Closure2")
        if fac_node is not None:
            self.link(fac_node, output, mix, "Fac")
        return mix

    def diffuse(self, color):
        node = self.node("diffuse_bsdf")
        self.link(self.rgb(color), "Color", node, "Color")
        return node

    def test_mixed_base_color(self):
        a = self.diffuse((1.0, 0.0, 0.0))
        b = self.node("principled_bsdf", base_color=(0.0, 1.0, 0.0))
        mix = self.mixed(self.node("value", value=0.25), "Value", a, b)
        self.link_surface(mix)
        self.assertConstant(self.baked_value(mat.BAKE_BASE_COLOR), (0.75, 0.25, 0.0))
        # Closures without a color of their own.
        mix = self.mixed(self.node("noise_texture"), "Fac", self.node("transparent_bsdf"), a)
        self.link_surface(mix)
        self.assertConstant(self.baked_value(mat.BAKE_BASE_COLOR), (1.0, 0.0, 0.0))
        # A Fresnel factor: the color of the diffuse shader.
        glossy = self.node("glossy_bsdf")
        self.link(self.rgb((0.0, 0.0, 1.0)), "Color", glossy, "Color")
        for pair in ((a, glossy), (glossy, a)):
            self.link_surface(self.mixed(self.node("fresnel"), "Fac", *pair))
            self.assertConstant(self.baked_value(mat.BAKE_BASE_COLOR), (1.0, 0.0, 0.0))
        # Added: the first one which has a color.
        add = self.node("add_closure")
        self.link(self.node("emission"), "Emission", add, "Closure1")
        self.link(a, "BSDF", add, "Closure2")
        self.link_surface(add)
        self.assertConstant(self.baked_value(mat.BAKE_BASE_COLOR), (1.0, 0.0, 0.0))

    def test_emission(self):
        emission = self.node("emission", color=(0.1, 0.2, 0.3), strength=2.0)
        self.link_surface(emission)
        graph, sock = self.bake(mat.BAKE_EMISSION)
        multiply = sock.link.parent
        self.assertEqual(multiply.type.name, "vector_math")
        self.assertEqual(multiply["math_type"], "multiply")
        self.assertEqual(multiply["vector1"], (0.1, 0.2, 0.3))
        self.assertEqual(multiply["vector2"], (2.0, 2.0, 2.0))
        # Mixed with a shader which does not emit.
        mix = self.mixed(self.node("noise_texture"), "Fac", self.diffuse((1.0, 1.0, 1.0)), emission)
        self.link_surface(mix)
        graph, sock = self.bake(mat.BAKE_EMISSION)
        node = next(iter(sock.link.parent.inputs.values())).link.parent
        self.assertEqual(node.type.name, "mix")
        self.assertEqual(node["color1"], (0.0, 0.0, 0.0))
        self.assertIsNone(node.input("Color1").link)
        self.assertIsNotNone(node.input("Color2").link)
        self.link_surface(self.diffuse((1.0, 1.0, 1.0)))
        self.assertIsNone(self.bake(mat.BAKE_EMISSION))

    def test_mask(self):
        a, b = self.diffuse((1.0, 0.0, 0.0)), self.diffuse((0.0, 0.0, 0.0))
        self.link_surface(self.mixed(self.node("value", value=0.25), "Value", a, b))
        self.assertConstant(self.baked_value(mat.BAKE_MASK), 0.25)
        self.link_surface(self.mixed(None, None, a, b))
        self.assertIsNone(self.bake(mat.BAKE_MASK))
        self.link_surface(a)
        self.assertIsNone(self.bake(mat.BAKE_MASK))

    def test_path_dependent(self):
        for name, output in (("light_path", "Is Camera Ray"), ("camera_info", "View Distance"),
                             ("geometry", "Incoming"), ("geometry", "Backfacing"),
                             ("texture_coordinate", "Window"),
                             ("texture_coordinate", "Reflection"),
                             ("texture_coordinate", "Camera")):
            bsdf = self.node("diffuse_bsdf")
            mix = self.node("mix")
            self.link(self.node(name), output, mix, "Color1")
            self.link(mix, "Color", bsdf, "Color")
            self.link_surface(bsdf)
            self.assertIsNone(self.bake(mat.BAKE_BASE_COLOR), (name, output))
        bsdf = self.node("diffuse_bsdf")
        self.link(self.node("geometry"), "Position", bsdf, "Color")
        self.link_surface(bsdf)
        self.assertIsNotNone(self.bake(mat.BAKE_BASE_COLOR))

    def test_view(self):
        # Inputs fed by Layer Weight get the value for a typical direction of view.
        bsdf = self.node("diffuse_bsdf")
        mix = self.node("mix", mix_type="mix", color1=(0.0, 0.0, 0.0), color2=(1.0, 0.5, 0.0))
        self.link(self.node("layer_weight"), "Facing", mix, "Fac")
        self.link(mix, "Color", bsdf, "Color")
        self.link_surface(bsdf)
        value = self.baked_value(mat.BAKE_BASE_COLOR)
        self.assertConstant(value, (1.0 / 3.0, 1.0 / 6.0, 0.0))
        graph, sock = self.bake(mat.BAKE_BASE_COLOR)
        copied = next(node for node in graph.nodes if node.type.name == "mix")
        self.assertIsNone(copied.input("Fac").link)
        self.assertAlmostEqual(copied["fac"], 1.0 / 3.0)
        # Not in the graph of the shader.
        self.assertIsNotNone(mix.input("Fac").link)
        # What is behind a Layer Weight node does not count.
        self.link(self.node("geometry"), "Incoming", mix.input("Fac").link.parent, "Blend")
        self.assertIsNotNone(self.bake(mat.BAKE_BASE_COLOR))

    def test_depth_limits(self):
        node = self.node("layer_weight")
        output = node.output("Facing")
        for i in range(1, 70):
            math_node = self.node("math")
            self.graph.connect(output, math_node.input("Value1"))
            output = math_node.output("Value")
            self.assertEqual(material_bake.depends_on_fresnel(output), i <= 16)
            self.assertEqual(material_bake.depends_on_view(output), i <= 64)

    def test_evaluation(self):
        from anari_render import svm
        points = svm.Points(4)
        a = self.diffuse((1.0, 0.0, 0.0))
        b = self.node("principled_bsdf", base_color=(0.0, 1.0, 0.0))
        self.link_surface(self.mixed(self.node("value", value=0.25), "Value", a, b))
        graph, sock = self.bake(mat.BAKE_BASE_COLOR)
        (values,) = svm.evaluate(graph, [sock], points, self.manager)
        self.assertClose(values, [(0.75, 0.25, 0.0)] * 4)
        graph, sock = self.bake(mat.BAKE_MASK)
        (values,) = svm.evaluate(graph, [sock], points, self.manager)
        self.assertClose(values, np.full((4, 3), 0.25))

    def test_evaluation_of_textures(self):
        # The same as what the evaluator bakes on its own.
        from anari_render import svm
        from anari_render.graph.simplify import simplify
        rng = np.random.default_rng(2)
        uv = np.concatenate((rng.uniform(0, 1, (50, 2)), np.zeros((50, 1))), axis=1)
        points = svm.Points(50, P=rng.uniform(-1, 1, (50, 3)), generated=uv, uv=uv)
        a, b = self.node("diffuse_bsdf"), self.node("emission", strength=3.0)
        c = self.node("glossy_bsdf", color=(0.1, 0.2, 0.3))
        self.link(self.texture(), "Color", a, "Color")
        self.link(self.node("checker_texture", scale=5.0, color1=(1.0, 0.0, 0.5)), "Color",
                  b, "Color")
        tint = self.node("mix", mix_type="mix", color2=(1.0, 1.0, 1.0))
        self.link(a.input("Color").link.parent, "Color", tint, "Color1")
        self.link(self.node("layer_weight", blend=0.3), "Facing", tint, "Fac")
        a.input("Color").disconnect()
        self.link(tint, "Color", a, "Color")
        inner = self.mixed(self.node("noise_texture", scale=3.0), "Fac", a, c)
        self.link_surface(self.mixed(self.node("noise_texture", scale=4.0), "Fac", inner, b))
        for simplified in (False, True):
            if simplified:
                simplify(self.graph)
            for mode in (mat.BAKE_BASE_COLOR, mat.BAKE_EMISSION, mat.BAKE_MASK):
                graph, sock = self.bake(mode)
                (values,) = svm.evaluate(graph, [sock], points, self.manager)
                expected = svm.evaluate_base_color(
                    graph, graph.output.input("Surface"), points, self.manager, mode)
                self.assertEqual(values.shape, (50, 3))
                self.assertGreater(values.std(axis=0).max(), 0.01)
                self.assertClose(values, expected, 1e-4)


class Simplified(Base):
    """Graphs as the export gets them, after the simplification."""

    def test_surface(self):
        from anari_render.graph.simplify import simplify
        texture = self.texture()
        mapping = self.node("mapping", scale=(2.0, 3.0, 4.0))
        self.link(self.node("texture_coordinate"), "UV", mapping, "Vector")
        self.link(mapping, "Vector", texture, "Vector")
        tint = self.node("mix", mix_type="multiply", fac=1.0)
        self.link(texture, "Color", tint, "Color1")
        self.link(self.rgb((0.5, 0.25, 1.0)), "Color", tint, "Color2")
        ranged = self.node("map_range", clamp=True, to_min=0.25, to_max=0.5)
        self.link(self.node("value", value=2.0), "Value", ranged, "Value")
        bsdf = self.node("principled_bsdf")
        self.link(tint, "Color", bsdf, "Base Color")
        self.link(ranged, "Result", bsdf, "Roughness")
        mix = self.node("mix_closure", fac=0.25)
        self.link(self.node("transparent_bsdf"), "BSDF", mix, "Closure1")
        self.link(bsdf, "BSDF", mix, "Closure2")
        self.graph.connect(mix.output("Closure"), self.graph.output.input("Surface"))
        simplify(self.graph)
        p = self.builder.evaluate_surface(self.shader)
        self.assertEqual((p.base_color.image.image, p.base_color.attribute),
                         ("noise", "attribute0"))
        self.assertTransform(p.base_color, lambda x: x * (0.5, 0.25, 1.0))
        self.assertClose(p.base_color.in_transform, mm.transform_scale((2.0, 3.0, 4.0)))
        self.assertConstant(p.roughness, 0.5)
        self.assertConstant(p.opacity, 0.25)
        self.assertFalse(p.base_color_lossy or p.has_normal_map)

    def test_default_coordinates(self):
        from anari_render.graph.simplify import simplify
        bsdf = self.node("principled_bsdf")
        self.link(self.texture(), "Color", bsdf, "Base Color")
        self.graph.connect(bsdf.output("BSDF"), self.graph.output.input("Surface"))
        simplify(self.graph)
        p = self.builder.evaluate_surface(self.shader)
        self.assertEqual(p.base_color.attribute, "attribute0")
        self.assertEqual(self.slots.get(self.shader).slots, [""])
        _graph, sock = mat.link_bake(self.shader, mat.BAKE_BASE_COLOR)
        self.assertEqual(sock.link.parent.type.name, "convert_color_to_vector")


class Math(Base):
    """Functions against the scalar code of the kernel which constant folding has."""

    def test_math(self):
        from anari_render.graph import fold_math
        rng = np.random.default_rng(7)
        a, b, c = rng.uniform(-2.0, 2.0, (3, 200)).astype(np.float32)
        a[:10] = 0.0
        b[5:15] = 0.0
        c[:5] = 0.0
        self.assertEqual(set(mm.MATH), set(fold_math._MATH))
        for math_type in mm.MATH:
            with np.errstate(all="ignore"):
                expected = [fold_math.math(math_type, *x) for x in zip(a, b, c)]
            np.testing.assert_allclose(mm.svm_math(math_type, a, b, c), expected,
                                       rtol=2e-5, atol=2e-5, err_msg=math_type)

    def test_mix(self):
        from anari_render.graph import fold_math
        rng = np.random.default_rng(8)
        a, b = rng.uniform(0.0, 1.5, (2, 200, 3)).astype(np.float32)
        a[:5] = 0.5
        b[:10] = 0.25
        a[10:12] = 0.0
        b[14:16] = 0.0
        for blend in fold_math._MIX:
            for t in (0.0, 0.3, 1.0):
                with np.errstate(all="ignore"):
                    expected = [fold_math.mix(blend, t, x, y) for x, y in zip(a, b)]
                np.testing.assert_allclose(mm.svm_mix(blend, t, a, b), expected, rtol=2e-4,
                                           atol=2e-5, err_msg=blend)

    def test_ramp(self):
        table = np.random.default_rng(9).uniform(0, 1, (7, 3)).astype(np.float32)
        x = np.array((-0.5, 0.0, 0.1, 0.5, 0.999, 1.0, 1.5, np.nan), np.float32)
        for interpolate in (False, True):
            for extrapolate in (False, True):
                result = mm.rgb_ramp_lookup(table, x, interpolate, extrapolate)
                for f, row in zip(x.tolist(), result):
                    if extrapolate and f < 0.0:
                        expected = table[0] + (table[0] - table[1]) * -f * 6
                    elif extrapolate and f > 1.0:
                        expected = table[-1] + (table[-1] - table[-2]) * (f - 1.0) * 6
                    else:
                        position = (min(max(f, 0.0), 1.0) if f == f else 0.0) * 6
                        i = int(position)
                        t = position - i
                        expected = table[i]
                        if interpolate and t > 0.0:
                            expected = (1.0 - t) * table[i] + t * table[i + 1]
                    if f == f:
                        self.assertClose(row, expected, 1e-4)


if __name__ == "__main__":
    unittest.main()
