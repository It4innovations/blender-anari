# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Tests of the RDLA writer with graphs built by hand, in a plain Python with numpy."""

import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anari_render.export import graph_rdla  # noqa: E402
from anari_render.export.rdla import float3  # noqa: E402
from anari_render.export.rdla.values import ramp_points  # noqa: E402
from anari_render.export.slots import AttributeSlots  # noqa: E402
from anari_render.graph import ir  # noqa: E402


class RdlaTest(unittest.TestCase):

    def setUp(self):
        self.graph = ir.ShaderGraph()
        self.slots = AttributeSlots(4)
        self.name = "Mat.1 x"
        self.displacement_method = "bump"

    def add(self, type, **values):
        node = self.graph.add(type)
        for name, value in values.items():
            node[name] = value
        return node

    def link(self, node, output, to_node, name):
        self.graph.link(node.outputs[output], to_node.inputs[name])

    def surface(self, node):
        output = next(iter(node.outputs.values()))
        self.graph.link(output, self.graph.output.inputs["surface"])

    def write(self):
        shader = types.SimpleNamespace(name=self.name, graph=self.graph, pass_id=3,
                                       displacement_method=self.displacement_method)
        return graph_rdla.write(shader, self.slots)

    def test_no_surface(self):
        self.assertIsNone(self.write())

    def test_diffuse(self):
        self.surface(self.add("diffuse_bsdf", color=(0.8, 0.5, 0.0)))
        source = self.write()
        self.assertEqual(
            source.text,
            'DwaBaseMaterial("/blender/Mat.1_x/DwaBaseMaterial0") {\n'
            '    ["specular"] = 0,\n'
            '    ["diffuse_transmission"] = 0,\n'
            '    ["albedo"] = Rgb(0.800000012, 0.5, 0),\n'
            '}\n')
        self.assertEqual(source.format, "rdla")
        self.assertEqual(source.material_name, "/blender/Mat.1_x/DwaBaseMaterial0")
        self.assertEqual(source.notes, [])
        self.assertIs(source.graph, self.graph)

    def test_name_bytes(self):
        self.name = "ü/a"
        self.surface(self.add("diffuse_bsdf"))
        self.assertIn('"/blender/___a/', self.write().text)

    def test_image_with_alpha(self):
        image = self.add("image_texture")
        image.image = object()
        bsdf = self.add("principled_bsdf")
        self.link(image, "color", bsdf, "base_color")
        self.link(image, "alpha", bsdf, "alpha")
        self.surface(bsdf)
        source = self.write()
        self.assertEqual([i.parameter for i in source.images], ["image.0"])
        self.assertIs(source.images[0].node, image)
        self.assertIn('["alpha_only"] = true', source.text)
        self.assertEqual(source.text.count('["texture"] = "image.0"'), 2)
        self.assertEqual(self.slots.slots, [""])

    def test_missing_image(self):
        image = self.add("image_texture")
        bsdf = self.add("diffuse_bsdf")
        self.link(image, "color", bsdf, "color")
        self.surface(bsdf)
        source = self.write()
        self.assertEqual(source.images, [])
        self.assertIn('["albedo"] = Rgb(1, 0, 1)', source.text)

    def test_slots(self):
        bsdf = self.add("diffuse_bsdf")
        for name in ("a", "b", "c", "d"):
            attribute = self.add("attribute", attribute=name)
            mix = self.add("mix_vector")
            if bsdf.inputs["color"].link:
                self.graph.link(bsdf.inputs["color"].link, mix.inputs["a"])
            self.link(attribute, "vector", mix, "b")
            self.link(mix, "result", bsdf, "color")
        self.surface(bsdf)
        source = self.write()
        self.assertEqual(sorted(self.slots.slots), ["", "a", "b", "c"])
        self.assertEqual(source.notes, ["attribute: no attribute slot is left for 'd', it is "
                                        "zero"])

    def test_light_path(self):
        path = self.add("light_path")
        mix = self.add("mix_closure")
        self.link(path, "is_shadow_ray", mix, "fac")
        self.graph.link(self.add("diffuse_bsdf").outputs["BSDF"], mix.inputs["closure1"])
        self.graph.link(self.add("transparent_bsdf").outputs["BSDF"], mix.inputs["closure2"])
        self.surface(mix)
        source = self.write()
        self.assertTrue(source.material_name.startswith("/blender/Mat.1_x/RaySwitchMaterial"))
        self.assertEqual(source.text.count("DwaBaseMaterial(\"/blender/Mat.1_x/"
                                           "DwaBaseMaterial"), 2 + 5)
        self.assertIn('["presence"] = 0', source.text)

    def test_emitter(self):
        self.surface(self.add("emission", color=(1.0, 0.5, 0.25), strength=2.0))
        source = self.write()
        self.assertEqual(source.emission_color, (2.0, 1.0, 0.5))
        self.assertEqual(source.emission_map, "")
        self.assertIn('RaySwitchMaterial("{:s}")'.format(source.sampled_material_name),
                      source.text)

    def test_cycle(self):
        a = self.add("math")
        b = self.add("math")
        self.link(a, "value", b, "value1")
        self.link(b, "value", a, "value1")
        bsdf = self.add("diffuse_bsdf")
        self.link(b, "value", bsdf, "roughness")
        glossy = self.add("glossy_bsdf")
        self.link(b, "value", glossy, "roughness")
        self.surface(glossy)
        self.assertIsNotNone(self.write())

    def test_long_chain(self):
        previous = self.add("geometry").outputs["pointiness"]
        for _ in range(3000):
            node = self.add("math", math_type="add", value2=0.5)
            self.graph.link(previous, node.inputs["value1"])
            previous = node.outputs["value"]
        bsdf = self.add("glossy_bsdf")
        self.graph.link(previous, bsdf.inputs["roughness"])
        self.surface(bsdf)
        limit = sys.getrecursionlimit()
        source = self.write()
        self.assertEqual(source.text.count("OpMap(\"/blender/Mat.1_x/OpMap"), 2 * 3000)
        self.assertEqual(sys.getrecursionlimit(), limit)

    def test_all_node_types(self):
        """Every output of every node type can be written, with and without linked inputs."""
        for type in list(ir.NodeType.registry.values()):
            if type.name in {"output", "aov_output"}:
                continue
            for output in type.outputs:
                for linked in (False, True):
                    with self.subTest(type=type.name, output=output.name, linked=linked):
                        self.setUp()
                        node = self.graph.add(type.name)
                        if linked:
                            attribute = self.add("attribute", attribute="a")
                            for sock in node.inputs.values():
                                if sock.type != "closure":
                                    self.graph.link(attribute.outputs["vector"], sock)
                        if output.type == "closure":
                            self.surface(node)
                        else:
                            bsdf = self.add("glossy_bsdf")
                            self.graph.link(node.outputs[output.name], bsdf.inputs["color"])
                            self.graph.link(node.outputs[output.name], bsdf.inputs["normal"])
                            self.surface(bsdf)
                        self.assertIsNotNone(self.write())

    def test_all_enums(self):
        for type in list(ir.NodeType.registry.values()):
            for socket in type.inputs:
                if socket.type != "enum" or not type.outputs:
                    continue
                for item in socket.enum:
                    with self.subTest(type=type.name, socket=socket.name, item=item):
                        self.setUp()
                        node = self.graph.add(type.name)
                        node[socket.name] = item
                        node.image = object()
                        attribute = self.add("attribute", attribute="a")
                        for sock in node.inputs.values():
                            if sock.type != "closure":
                                self.graph.link(attribute.outputs["vector"], sock)
                        output = next(iter(node.outputs.values()))
                        if output.type == "closure":
                            self.surface(node)
                        else:
                            bsdf = self.add("diffuse_bsdf")
                            self.graph.link(output, bsdf.inputs["color"])
                            self.surface(bsdf)
                        self.assertIsNotNone(self.write())


class ValuesTest(unittest.TestCase):

    def test_inverse(self):
        mapping = float3.TextureMapping()
        mapping.type = "texture"
        mapping.translation = float3.float3(1.0, 2.0, 3.0)
        mapping.rotation = float3.float3(0.3, 0.2, -0.7)
        mapping.scale = float3.float3(2.0, 0.5, 4.0)
        inverse = mapping.compute_transform()
        mapping.type = "point"
        product = float3.transform_multiply(inverse, mapping.compute_transform())
        np.testing.assert_allclose(product, float3.IDENTITY, atol=1e-6)

    def test_singular_mapping(self):
        mapping = float3.TextureMapping()
        mapping.type = "texture"
        mapping.scale = float3.ZERO3
        self.assertTrue(np.isfinite(mapping.compute_transform()).all())

    def test_hsv(self):
        for color in ((0.2, 0.5, 0.9), (0.9, 0.1, 0.1), (0.4, 0.4, 0.4), (0.0, 0.0, 0.0)):
            color = float3.float3(*color)
            np.testing.assert_allclose(float3.hsv_to_rgb(float3.rgb_to_hsv(color)), color,
                                       atol=1e-6)

    def test_ramp_points(self):
        table = np.zeros((256, 3), np.float32)
        table[100:] = 1.0
        points, error = ramp_points(table, False)
        self.assertEqual(points, [0, 100])
        self.assertEqual(error, 0.0)
        points, error = ramp_points(table, True)
        self.assertEqual(points, [0, 99, 100, 255])
        self.assertEqual(error, 0.0)


if __name__ == "__main__":
    unittest.main()
