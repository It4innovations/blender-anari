# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Tests of graph/ and export/graph_xml.py in plain Python: python tests/test_graph.py"""

import math
import os
import sys
import types
import unittest
import xml.etree.ElementTree as ElementTree

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The subpackages are tested without the extension itself, which needs Blender.
if "anari_render" not in sys.modules:
    package = types.ModuleType("anari_render")
    package.__path__ = [os.path.join(ROOT, "anari_render")]
    sys.modules["anari_render"] = package
    sys.path.insert(0, ROOT)

from anari_render.export import graph_xml, slots  # noqa: E402
from anari_render.graph import fold_math, ir, node_defs, simplify  # noqa: E402


class Shader:
    def __init__(self, graph, **attributes):
        self.name = "Test"
        self.graph = graph
        self.displacement_method = "bump"
        self.__dict__.update(attributes)


def diffuse_graph():
    graph = ir.ShaderGraph()
    diffuse = graph.add("diffuse_bsdf")
    graph.connect(diffuse.outputs["BSDF"], graph.output.inputs["surface"])
    return graph, diffuse


def fold_color(node_type, values, output=None, linked=()):
    """Color a node gives, folded into a diffuse BSDF."""
    graph, diffuse = diffuse_graph()
    node = graph.add(node_type)
    for name, value in values.items():
        node[name] = value
    noise = graph.add("noise_texture")
    for name in linked:
        graph.connect(noise.outputs["color"], node.inputs[name])
    sock = node.outputs[output] if output else next(iter(node.outputs.values()))
    graph.connect(sock, diffuse.inputs["color"])
    simplify.simplify(graph)
    return graph, diffuse, node


class NodeDefsTest(unittest.TestCase):
    def test_registry(self):
        registry = ir.NodeType.registry
        self.assertEqual(len(registry), 100 + 64)
        for node_type in registry.values():
            for socket in node_type.inputs:
                if socket.type == "enum":
                    self.assertIn(socket.default, socket.enum)
                    values = node_defs.ENUM_VALUES[node_type.name, socket.name]
                    self.assertEqual(tuple(values), socket.enum)
                if socket.type == "float":
                    self.assertEqual(socket.default, float(np.float32(socket.default)))

    def test_bases(self):
        registry = ir.NodeType.registry
        for name, base in (("principled_bsdf", "bsdf"), ("principled_bsdf", "bssrdf"),
                           ("subsurface_scattering", "bssrdf"), ("scatter_volume", "volume"),
                           ("volume_coefficients", "volume"), ("noise_texture", "texture"),
                           ("image_texture", "image_slot"), ("environment_texture", "texture"),
                           ("vector_math", "math"), ("rgb_curves", "curves"),
                           ("rgb_ramp", "ramp"), ("convert_float_to_color", "convert"),
                           ("bump", "bump"), ("output", "output"), ("geometry", "geometry"),
                           ("mix_closure", "combine_closure")):
            self.assertIn(base, registry[name].bases, name)
        self.assertNotIn("bssrdf", registry["diffuse_bsdf"].bases)

    def test_values(self):
        graph = ir.ShaderGraph()
        node = graph.add("principled_volume")
        self.assertEqual(node["density_attribute"], "density")
        self.assertEqual(node.type.input_by_name["density_attribute"].default, "")
        principled = graph.add("principled_bsdf")
        self.assertEqual(principled["base_color"], (float(np.float32(0.8)),) * 3)
        self.assertEqual(principled.input("Normal").socket.flags, ir.LINK_NORMAL)
        self.assertTrue(principled.input("SurfaceMixWeight").socket.flags & ir.INTERNAL)
        self.assertEqual(node_defs.enum_value("math", "math_type", "floored_modulo"), 40)
        self.assertEqual(node_defs.enum_value("image_texture", "extension", "mirror"), 3)


class ConnectTest(unittest.TestCase):
    def test_conversion(self):
        graph, diffuse = diffuse_graph()
        noise = graph.add("noise_texture")
        graph.connect(noise.outputs["fac"], diffuse.inputs["color"])
        self.assertEqual(diffuse.inputs["color"].link.parent.type.name, "convert_float_to_color")
        # An input which is linked already stays as it is.
        graph.connect(noise.outputs["color"], diffuse.inputs["color"])
        self.assertEqual(diffuse.inputs["color"].link.parent.type.name, "convert_float_to_color")

    def test_closure(self):
        graph, diffuse = diffuse_graph()
        graph.connect(diffuse.outputs["BSDF"], diffuse.inputs["color"])
        self.assertIsNone(diffuse.inputs["color"].link)

    def test_emission(self):
        for output, name in (("fac", "strength"), ("color", "color")):
            graph = ir.ShaderGraph()
            noise = graph.add("noise_texture")
            graph.connect(noise.outputs[output], graph.output.inputs["surface"])
            emission = graph.output.inputs["surface"].link.parent
            self.assertEqual(emission.type.name, "emission")
            self.assertTrue(emission.from_auto_conversion)
            self.assertIs(emission.inputs[name].link, noise.outputs[output])
            self.assertEqual(emission["strength"], 1.0)

    def test_proxies(self):
        graph, diffuse = diffuse_graph()
        proxy = graph.add("convert_color_to_color")
        proxy["value_color"] = (0.5, 0.25, 0.125)
        graph.connect(proxy.outputs["value_color"], diffuse.inputs["color"])
        second = graph.add("convert_float_to_float")
        noise = graph.add("noise_texture")
        graph.connect(noise.outputs["fac"], second.inputs["value_float"])
        graph.connect(second.outputs["value_float"], diffuse.inputs["roughness"])
        simplify.remove_proxy_nodes(graph)
        self.assertEqual(diffuse["color"], (0.5, 0.25, 0.125))
        self.assertIs(diffuse.inputs["roughness"].link, noise.outputs["fac"])
        self.assertEqual(len(graph.nodes), 3)


class FoldTest(unittest.TestCase):
    def assert_color(self, diffuse, expected):
        self.assertIsNone(diffuse.inputs["color"].link)
        self.assertTrue(diffuse.inputs["color"].constant_folded_in)
        np.testing.assert_allclose(diffuse["color"], expected, rtol=1e-6, atol=1e-6)

    def test_mix(self):
        a, b = (0.8, 0.4, 0.2), (0.1, 0.5, 0.9)
        expected = {
            "mix": [0.625, 0.425, 0.375],
            "add": [0.825, 0.525, 0.425],
            "multiply": [0.62, 0.35, 0.195],
            "subtract": [0.775, 0.275, -0.025],
            "difference": [0.775, 0.325, 0.325],
            "darken": [0.625, 0.4, 0.2],
            "lighten": [0.8, 0.425, 0.375],
        }
        for blend_type, value in expected.items():
            _, diffuse, _ = fold_color("mix_color", {"blend_type": blend_type, "fac": 0.25,
                                                     "a": a, "b": b})
            self.assert_color(diffuse, value)
            _, diffuse, _ = fold_color("mix", {"mix_type": blend_type, "fac": 0.25,
                                               "color1": a, "color2": b})
            self.assert_color(diffuse, value)
        _, diffuse, _ = fold_color("mix_color", {
            "blend_type": "subtract", "fac": 0.25, "a": a, "b": b, "use_clamp_result": True})
        self.assert_color(diffuse, [0.775, 0.275, 0.0])

    def test_all_operations(self):
        for (name, socket), items in node_defs.ENUM_VALUES.items():
            if name not in {
                    "mix", "mix_color", "math", "vector_math", "integer_math", "boolean_math",
                    "combine_color", "separate_color", "mapping", "clamp"}:
                continue
            for item in items:
                for output in ir.NodeType.registry[name].outputs:
                    _, diffuse, _ = fold_color(name, {socket: item}, output.name)
                    self.assertIsNone(diffuse.inputs["color"].link, (name, item))

    def test_math(self):
        cases = (("power", -2.0, 0.5, 0.0), ("power", 2.0, 3.0, 8.0), ("divide", 1.0, 0.0, 0.0),
                 ("wrap", 5.5, 4.0, 1.5), ("pingpong", 2.5, 1.0, 0.5), ("modulo", -5.0, 3.0, -2.0),
                 ("floored_modulo", -5.0, 3.0, 1.0), ("round", 1.5, 0.0, 2.0),
                 ("sign", -3.0, 0.0, -1.0), ("compare", 1.0, 1.0, 1.0), ("snap", 5.4, 2.0, 4.0),
                 ("logarithm", 8.0, 2.0, 3.0), ("degrees", math.pi, 0.0, 180.0))
        for operation, a, b, expected in cases:
            _, diffuse, _ = fold_color("math", {"math_type": operation, "value1": a, "value2": b,
                                                "value3": 0.0})
            self.assert_color(diffuse, [expected] * 3)

    def test_integer_math(self):
        for operation, a, b, expected in (
                ("divide", -7, 2, -3), ("divide_floor", -7, 2, -4), ("divide_ceil", 7, 2, 4),
                ("divide_round", -7, 2, -4), ("modulo", -7, 3, -1), ("floored_modulo", -7, 3, 2),
                ("gcd", 12, -18, 6), ("lcm", 4, 6, 12), ("power", 3, 4, 81), ("power", 2, -1, 0),
                ("multiply", 1 << 20, 1 << 20, 0), ("divide", 1, 0, 0)):
            self.assertEqual(fold_math.integer_math(operation, a, b, 0), expected, operation)

    def test_color_spaces(self):
        rng = np.random.default_rng(1)
        for color in rng.random((20, 3)):
            for mode in ("hsv", "hsl"):
                separated = fold_math.separate_color(mode, color)
                np.testing.assert_allclose(fold_math.combine_color(mode, separated), color,
                                           atol=1e-6)

    def test_curves(self):
        ramp = np.linspace(0.0, 1.0, 257, dtype=np.float32)[:, None].repeat(3, 1)
        _, diffuse, _ = fold_color("rgb_ramp", {"ramp": ramp, "ramp_alpha": ramp[:, 0],
                                                "fac": 0.3})
        self.assert_color(diffuse, [0.3] * 3)
        _, diffuse, _ = fold_color("rgb_curves", {"curves": ramp * 2, "fac": 1.0,
                                                  "value": (0.5, 2.0, -1.0)})
        self.assert_color(diffuse, [1.0, 4.0, -2.0])
        _, diffuse, _ = fold_color("float_curve", {"curve": ramp[:, 0] * 2, "fac": 0.5,
                                                   "value": 0.5})
        self.assert_color(diffuse, [0.75] * 3)

    def test_mapping(self):
        _, diffuse, _ = fold_color("mapping", {
            "vector": (1.0, 2.0, 3.0), "location": (1.0, 0.0, 0.0),
            "rotation": (0.0, 0.0, math.pi / 2), "scale": (2.0, 1.0, 1.0)})
        self.assert_color(diffuse, [-1.0, 2.0, 3.0])
        # No transformation, the node is bypassed.
        graph, diffuse, node = fold_color("mapping", {}, None, ("vector",))
        self.assertNotIn(node, graph.nodes)

    def test_bypass(self):
        for name, values, linked, constant in (
                ("math", {"math_type": "multiply", "value2": 1.0}, ["value1"], None),
                ("math", {"math_type": "multiply", "value2": 0.0}, ["value1"], 0.0),
                ("math", {"math_type": "power", "value2": 0.0}, ["value1"], 1.0),
                ("math", {"math_type": "add", "value1": 0.0}, ["value2"], None),
                ("mix_color", {"fac": 0.0, "a": (0.5, 0.5, 0.5)}, ["b"], 0.5),
                ("mix_color", {"fac": 1.0}, ["b"], None),
                ("gamma", {"gamma": 1.0}, ["color"], None),
                ("invert", {"fac": 0.0}, ["color"], None)):
            graph, diffuse, node = fold_color(name, values, None, linked)
            self.assertNotIn(node, graph.nodes, name)
            if constant is None:
                self.assertIsNotNone(diffuse.inputs["color"].link, name)
            else:
                self.assert_color(diffuse, [constant] * 3)

    def test_blackbody(self):
        _, diffuse, _ = fold_color("blackbody", {"temperature": 6500.0})
        self.assertAlmostEqual(diffuse["color"][1], 0.98405, 4)
        _, diffuse, _ = fold_color("blackbody", {"temperature": 100.0})
        self.assertEqual(diffuse["color"][1:], (0.0, 0.0))

    def test_rgb_to_bw(self):
        _, diffuse, _ = fold_color("rgb_to_bw", {"color": (1.0, 0.0, 0.0)})
        self.assert_color(diffuse, [0.2126729] * 3)

    def test_closures(self):
        graph = ir.ShaderGraph()
        mix = graph.add("mix_closure")
        mix["fac"] = 1.0
        diffuse, emission = graph.add("diffuse_bsdf"), graph.add("emission")
        graph.connect(diffuse.outputs["BSDF"], mix.inputs["closure1"])
        graph.connect(emission.outputs["emission"], mix.inputs["closure2"])
        graph.connect(mix.outputs["closure"], graph.output.inputs["surface"])
        simplify.simplify(graph)
        self.assertIs(graph.output.inputs["surface"].link.parent, emission)
        self.assertEqual(len(graph.nodes), 2)

    def test_black_emission(self):
        graph = ir.ShaderGraph()
        emission = graph.add("emission")
        emission["strength"] = 0.0
        graph.connect(emission.outputs["emission"], graph.output.inputs["surface"])
        simplify.simplify(graph)
        self.assertIsNone(graph.output.inputs["surface"].link)


class SimplifyTest(unittest.TestCase):
    def test_default_inputs(self):
        graph, diffuse = diffuse_graph()
        noise = graph.add("noise_texture")
        graph.connect(noise.outputs["color"], diffuse.inputs["color"])
        simplify.simplify(graph)
        self.assertEqual(noise.inputs["vector"].link.name, "generated")
        self.assertEqual(diffuse.inputs["normal"].link.parent.type.name, "geometry")

    def test_expand(self):
        graph, diffuse, node = fold_color(
            "math", {"use_clamp": True, "math_type": "sine"}, None, ["value1"])
        names = [node.type.name for node in graph.nodes]
        self.assertIn("clamp", names)
        graph, diffuse, node = fold_color("map_range", {"clamp": True, "to_max": 0.5}, None,
                                          ["value"])
        clamp = next(node for node in graph.nodes if node.type.name == "clamp")
        self.assertEqual((clamp["clamp_type"], clamp["min"], clamp["max"]), ("range", 0.0, 0.5))

    def test_deduplicate(self):
        graph, diffuse = diffuse_graph()
        a, b, c = (graph.add("noise_texture") for _ in range(3))
        c["scale"] = 3.0
        graph.connect(a.outputs["color"], diffuse.inputs["color"])
        graph.connect(b.outputs["fac"], diffuse.inputs["roughness"])
        graph.connect(c.outputs["color"], diffuse.inputs["normal"])
        simplify.simplify(graph)
        self.assertIn(a, graph.nodes)
        self.assertNotIn(b, graph.nodes)
        self.assertIn(c, graph.nodes)
        self.assertIs(diffuse.inputs["roughness"].link.parent, a)

    def test_cycle(self):
        graph, diffuse = diffuse_graph()
        a, b = graph.add("math"), graph.add("math")
        graph.connect(a.outputs["value"], b.inputs["value1"])
        graph.connect(b.outputs["value"], a.inputs["value1"])
        graph.connect(b.outputs["value"], diffuse.inputs["roughness"])
        simplify.log.disabled = True
        simplify.simplify(graph)
        simplify.log.disabled = False
        self.assertIsNone(graph_cycle(graph))

    def test_deep(self):
        graph, diffuse = diffuse_graph()
        sock = graph.add("noise_texture").outputs["fac"]
        for _ in range(3000):
            node = graph.add("math")
            node["math_type"] = "sine"
            graph.connect(sock, node.inputs["value1"])
            sock = node.outputs["value"]
        graph.connect(sock, diffuse.inputs["roughness"])
        simplify.simplify(graph)
        self.assertGreater(len(graph.nodes), 3000)
        self.assertIsNotNone(graph_xml.write(Shader(graph), slots.AttributeSlots()))

    def test_bump(self):
        graph, diffuse = diffuse_graph()
        noise, bump = graph.add("noise_texture"), graph.add("bump")
        graph.connect(noise.outputs["fac"], bump.inputs["height"])
        graph.connect(bump.outputs["normal"], diffuse.inputs["normal"])
        simplify.simplify(graph)
        self.assertIsNone(bump.inputs["height"].link)
        self.assertEqual([bump.inputs[name].link.parent.bump
                          for name in ("sample_center", "sample_x", "sample_y")],
                         ["center", "dx", "dy"])
        copy, mapping = graph.copy()
        self.assertEqual(mapping[noise].bump, "center")
        # Without height the bump node is removed.
        graph, diffuse = diffuse_graph()
        bump = graph.add("bump")
        graph.connect(bump.outputs["normal"], diffuse.inputs["normal"])
        simplify.simplify(graph)
        self.assertNotIn(bump, graph.nodes)
        self.assertEqual(diffuse.inputs["normal"].link.parent.type.name, "geometry")

    def test_bump_from_displacement(self):
        graph, _ = diffuse_graph()
        noise, displacement = graph.add("noise_texture"), graph.add("displacement")
        graph.connect(noise.outputs["fac"], displacement.inputs["height"])
        graph.connect(displacement.outputs["displacement"], graph.output.inputs["displacement"])
        simplify.simplify(graph)
        simplify.bump_from_displacement(graph)
        self.assertEqual(graph.output.inputs["normal"].link.parent.type.name, "set_normal")

    def test_constant_displacement(self):
        graph, _ = diffuse_graph()
        value = graph.add("color")
        value["value"] = (1.0, 2.0, 3.0)
        graph.connect(value.outputs["color"], graph.output.inputs["displacement"])
        simplify.simplify(graph)
        self.assertIsNotNone(graph.output.inputs["displacement"].link)

    def test_volume(self):
        graph, diffuse = diffuse_graph()
        graph.connect(diffuse.outputs["BSDF"], graph.output.inputs["volume"])
        self.assertIsNotNone(graph.output.inputs["volume"].link)
        simplify.optimize_volume_output(graph)
        self.assertIsNone(graph.output.inputs["volume"].link)

    def test_principled(self):
        graph = ir.ShaderGraph()
        node, noise = graph.add("principled_bsdf"), graph.add("noise_texture")
        graph.connect(node.outputs["BSDF"], graph.output.inputs["surface"])
        for name in ("subsurface_radius", "coat_tint", "sheen_tint", "base_color"):
            graph.connect(noise.outputs["color"], node.inputs[name])
        simplify.simplify(graph)
        self.assertIsNone(node.inputs["subsurface_radius"].link)
        self.assertIsNone(node.inputs["coat_tint"].link)
        self.assertIsNotNone(node.inputs["base_color"].link)

    def test_sky(self):
        graph = ir.ShaderGraph()
        sky, background = graph.add("sky_texture"), graph.add("background_shader")
        sky["sun_rotation"] = 1.0
        sky["sun_elevation"] = 2.0
        graph.connect(sky.outputs["color"], background.inputs["color"])
        graph.connect(background.outputs["background"], graph.output.inputs["surface"])
        simplify.simplify(graph)
        self.assertAlmostEqual(sky["sun_elevation"], math.pi - 2.0, 6)
        self.assertAlmostEqual(sky["sun_rotation"], 2 * math.pi - (1.0 + math.pi), 6)
        source = graph_xml.write(Shader(graph), slots.AttributeSlots(), False)
        node = ElementTree.fromstring(source.text).find("sky_texture")
        value = next(s for s in node if s.get("name") == "sun_rotation").get("value")
        self.assertAlmostEqual(float(value), 1.0 + math.pi, 6)


def graph_cycle(graph):
    """A node which depends on itself."""
    for node in graph.nodes:
        for sock in node.inputs.values():
            if node in simplify.find_dependencies(sock):
                return node
    return None


class XmlTest(unittest.TestCase):
    def parse(self, graph, table=None, is_surface=True, **attributes):
        simplify.simplify(graph)
        source = graph_xml.try_write(Shader(graph, **attributes),
                                     table or slots.AttributeSlots(4), is_surface)
        root = ElementTree.fromstring(source.text)
        sockets = {node.get("name"): {s.get("name"): s.get("value") for s in node}
                   for node in root if node.tag not in {"connect", "socket"}}
        links = {(c.get("to_node"), c.get("to_socket")): (c.get("from_node"), c.get("from_socket"))
                 for c in root.findall("connect")}
        return source, root, sockets, links

    def test_text(self):
        graph, diffuse = diffuse_graph()
        diffuse["color"] = (0.5, 0.25, float(np.float32(0.1)))
        source, *_ = self.parse(graph)
        self.assertEqual(
            source.text,
            '<shader name="Test"><diffuse_bsdf name="n0">'
            '<socket name="color" value="0.5 0.25 0.100000001 0"/></diffuse_bsdf>'
            '<geometry name="n1"></geometry>'
            '<connect from_node="n0" from_socket="BSDF" to_node="output" to_socket="surface"/>'
            '<connect from_node="n1" from_socket="normal" to_node="n0" to_socket="normal"/>'
            '</shader>')

    def test_attributes(self):
        graph, diffuse = diffuse_graph()
        uv, noise = graph.add("uvmap"), graph.add("noise_texture")
        uv["attribute"] = "Second"
        graph.connect(uv.outputs["UV"], diffuse.inputs["color"])
        graph.connect(noise.outputs["fac"], diffuse.inputs["roughness"])
        table = slots.AttributeSlots(4)
        _, _, sockets, links = self.parse(graph, table)
        self.assertEqual(sorted(table.slots), sorted(["", "Second", "generated"]))
        self.assertEqual(sorted(sockets[name]["attribute"] for name in ("a0", "a1")),
                         ["vertex.attribute1", "vertex.attribute2"])
        # Without slots left.
        graph, diffuse = diffuse_graph()
        noise = graph.add("noise_texture")
        graph.connect(noise.outputs["fac"], diffuse.inputs["roughness"])
        _, _, sockets, links = self.parse(graph, slots.AttributeSlots(1))
        vector = next(link for (node, name), link in links.items() if name == "vector")
        self.assertEqual(vector[1], "object")

    def test_vertex_color(self):
        for layer, expected in (("", "vertex.color"), ("Col", "vertex.attribute1")):
            graph, diffuse = diffuse_graph()
            node = graph.add("vertex_color")
            node["layer_name"] = layer
            graph.connect(node.outputs["color"], diffuse.inputs["color"])
            _, _, sockets, _ = self.parse(graph)
            self.assertIn({"layer_name": expected}, list(sockets.values()))

    def test_image(self):
        graph, diffuse = diffuse_graph()
        node = graph.add("image_texture")
        node.image = types.SimpleNamespace(is_data=True)
        node["filename"] = "C:/a.png"
        node["alpha_type"] = "channel_packed"
        node["extension"] = "clamp"
        graph.connect(node.outputs["color"], diffuse.inputs["color"])
        source, _, sockets, _ = self.parse(graph)
        self.assertIn({"extension": "clamp", "alpha_type": "channel_packed", "colorspace": "data",
                       "filename": "image.0"}, list(sockets.values()))
        self.assertEqual([(i.parameter, i.node) for i in source.images], [("image.0", node)])

    def test_tiled(self):
        graph, diffuse = diffuse_graph()
        node = graph.add("image_texture")
        node["tiles"] = np.array([1001, 1002], np.int32)
        graph.connect(node.outputs["color"], diffuse.inputs["color"])
        with self.assertRaisesRegex(graph_xml.GraphExportError, "tiled image"):
            self.parse(graph)
        self.assertIsNone(graph_xml.write(Shader(graph), slots.AttributeSlots()))

    def test_no_surface(self):
        with self.assertRaisesRegex(graph_xml.GraphExportError, "no surface"):
            self.parse(ir.ShaderGraph())

    def test_bump(self):
        graph, diffuse = diffuse_graph()
        noise, bump = graph.add("noise_texture"), graph.add("bump")
        graph.connect(noise.outputs["fac"], bump.inputs["height"])
        graph.connect(bump.outputs["normal"], diffuse.inputs["normal"])
        _, root, sockets, links = self.parse(graph)
        self.assertEqual(len(root.findall("noise_texture")), 1)
        self.assertEqual({name for (_, name) in links} & {"height", "sample_center", "sample_x"},
                         {"height"})

    def test_displacement(self):
        for method, linked in (("bump", True), ("true", False), ("both", True)):
            graph, _ = diffuse_graph()
            noise = graph.add("noise_texture")
            graph.connect(noise.outputs["color"], graph.output.inputs["displacement"])
            *_, links = self.parse(graph, displacement_method=method)
            self.assertEqual(("output", "displacement") in links, linked)

    def test_shader_sockets(self):
        graph, _ = diffuse_graph()
        _, root, _, _ = self.parse(graph, use_transparent_shadow=False, volume_step_rate=0.5,
                                   emission_sampling_method="front", name='A<&"\x01')
        self.assertEqual({s.get("name"): s.get("value") for s in root.findall("socket")},
                         {"use_transparent_shadow": "false", "volume_step_rate": "0.5",
                          "emission_sampling_method": "front"})
        self.assertEqual(root.get("name"), 'A<&"_')

    def test_arrays(self):
        self.assertEqual(graph_xml.format_value("color_array", np.float32([[1, 2, 3], [4, 5, 6]])),
                         "1 2 3 0 4 5 6 0")
        self.assertEqual(graph_xml.format_value("float_array", np.float32([0.1, 1e-7])),
                         "0.100000001 1.00000001e-07")
        self.assertEqual(graph_xml.format_value("int_array", np.int32([1, 2])), "1 2")
        self.assertIsNone(graph_xml.format_value("closure", None))


if __name__ == "__main__":
    unittest.main()
