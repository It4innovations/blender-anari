# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Unit tests of anari_render.svm, in a plain Python with numpy: python -m unittest tests.test_svm

The comparison with Cycles is tests/blender_test_svm.py.
"""

import logging
import math
import os
import sys
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if "anari_render" not in sys.modules:
    # Without the extension itself, which needs Blender.
    package = types.ModuleType("anari_render")
    package.__path__ = [os.path.join(ROOT, "anari_render")]
    sys.modules["anari_render"] = package

from anari_render import svm  # noqa: E402
from anari_render.graph import ir, node_defs  # noqa: E402,F401
from anari_render.svm import evaluator, hashing, ies, noise, sky  # noqa: E402

N = 1000


class Pixels:
    def __init__(self, pixels, srgb=False):
        self.pixels = pixels
        self.srgb = srgb


class Images(dict):
    pass


def graph_with(type_name, output, input_name="strength", **values):
    """A graph with a node linked to an emission, and the input of the emission."""
    graph = ir.ShaderGraph()
    emission = graph.add("emission")
    graph.link(emission.outputs["emission"], graph.output.inputs["surface"])
    n = graph.add(type_name)
    for name, value in values.items():
        n[name] = value
    sock = emission.inputs[input_name]
    graph.link(n.outputs[output], sock)
    return graph, n, sock


def points(n=N, **values):
    rng = np.random.default_rng(1)
    values.setdefault("P", rng.random((n, 3), np.float32))
    return svm.Points(n, **values)


class HashTest(unittest.TestCase):
    """Values of the functions of util/hash.h, computed with Python integers."""

    @staticmethod
    def reference(*k):
        mask = 0xffffffff

        def rot(x, n):
            return ((x << n) | (x >> (32 - n))) & mask

        a = b = c = (0xdeadbeef + (len(k) << 2) + 13) & mask
        a = (a + k[0]) & mask
        b = (b + (k[1] if len(k) > 1 else 0)) & mask
        c = (c + (k[2] if len(k) > 2 else 0)) & mask
        if len(k) == 4:
            for x, y, z, n in ((0, 2, 1, 4), (1, 0, 2, 6), (2, 1, 0, 8), (0, 2, 1, 16),
                               (1, 0, 2, 19), (2, 1, 0, 4)):
                v = [a, b, c]
                v[x] = (v[x] - v[y]) & mask
                v[x] ^= rot(v[y], n)
                v[y] = (v[y] + v[z]) & mask
                a, b, c = v
            a = (a + k[3]) & mask
        for x, y, n in ((2, 1, 14), (0, 2, 11), (1, 0, 25), (2, 1, 16), (0, 2, 4), (1, 0, 14),
                        (2, 1, 24)):
            v = [a, b, c]
            v[x] ^= v[y]
            v[x] = (v[x] - rot(v[y], n)) & mask
            a, b, c = v
        return c

    def test_jenkins(self):
        rng = np.random.default_rng(0)
        for count in range(1, 5):
            keys = rng.integers(0, 1 << 32, (count, 50), dtype=np.uint32)
            result = hashing.HASH_UINT[count](*keys)
            for i in range(50):
                self.assertEqual(int(result[i]), self.reference(*(int(k) for k in keys[:, i])))

    def test_dense_is_the_same(self):
        rng = np.random.default_rng(0)
        p = [rng.random(2000, np.float32) * 10.0 - 5.0 for _ in range(3)]
        dense = noise.perlin(p)
        # Too few points for the table of the cells.
        single = np.concatenate([noise.perlin([c[i:i + 100] for c in p])
                                 for i in range(0, 2000, 100)])
        np.testing.assert_array_equal(dense, single)


class EvaluateTest(unittest.TestCase):
    def test_unlinked(self):
        graph = ir.ShaderGraph()
        emission = graph.add("emission")
        emission["color"] = (0.1, 0.2, 0.3)
        emission["strength"] = 4.0
        color, strength = svm.evaluate(
            graph, [emission.inputs["color"], emission.inputs["strength"]], points())
        self.assertEqual(color.shape, (N, 3))
        self.assertEqual(color.dtype, np.float32)
        np.testing.assert_allclose(color, np.broadcast_to((0.1, 0.2, 0.3), (N, 3)), rtol=1e-6)
        self.assertEqual(strength.shape, (N,))
        self.assertTrue((strength == 4.0).all())

    def test_default_inputs(self):
        generated = np.random.default_rng(0).random((N, 3), np.float32)
        graph, n, sock = graph_with("gradient_texture", "fac")
        self.assertIsNone(n.inputs["vector"].link)
        value, = svm.evaluate(graph, [sock], points(generated=generated))
        np.testing.assert_array_equal(value, generated[:, 0])
        # Without the attribute it is the position in object space.
        matrix = np.array([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
        p = points(object_to_world=matrix)
        value, = svm.evaluate(graph, [sock], p)
        np.testing.assert_allclose(value, np.clip((p.P[:, 0] - 1.0) / 2.0, 0.0, 1.0), atol=1e-6)

    def test_unlinked_inputs_with_flags(self):
        graph = ir.ShaderGraph()
        diffuse = graph.add("diffuse_bsdf")
        normals = np.random.default_rng(0).random((N, 3), np.float32)
        value, = svm.evaluate(graph, [diffuse.inputs["normal"]], points(N=normals))
        np.testing.assert_array_equal(value, normals)

    def test_chunks_and_threads(self):
        graph, n, sock = graph_with("noise_texture", "color", "color", scale=5.0, detail=3.5)
        rng = np.random.default_rng(0)
        count = 3 * evaluator.MIN_CHUNK + 17
        generated = rng.random((count, 3), np.float32)
        everything, = svm.evaluate(graph, [sock], svm.Points(count, generated=generated))
        single, = svm.evaluate(graph, [sock], svm.Points(count, generated=generated), threads=1)
        np.testing.assert_array_equal(everything, single)
        part, = svm.evaluate(graph, [sock], svm.Points(100, generated=generated[-100:]))
        np.testing.assert_array_equal(everything[-100:], part)

    def test_one_point(self):
        for name, output in (("noise_texture", "fac"), ("voronoi_texture", "distance"),
                             ("gabor_texture", "value"), ("wave_texture", "fac"),
                             ("brick_texture", "fac"), ("white_noise_texture", "value")):
            graph, n, sock = graph_with(name, output)
            value, = svm.evaluate(graph, [sock], points(1))
            self.assertEqual(value.shape, (1,))
            self.assertTrue(np.isfinite(value).all(), name)
            # The same value for all points.
            value, = svm.evaluate(graph, [sock], points(N, P=(0.3, 0.2, 0.1)))
            self.assertEqual(value.shape, (N,))
            self.assertTrue((value == value[0]).all(), name)

    def test_no_points(self):
        graph, n, sock = graph_with("noise_texture", "fac")
        value, = svm.evaluate(graph, [sock], points(0))
        self.assertEqual(value.shape, (0,))

    def test_every_node(self):
        """All outputs of all nodes can be evaluated, with and without links."""
        p = points(64, uv=np.zeros((64, 3)))
        with self.assertNoLogs("anari_render", logging.WARNING):
            for name, node_type in ir.NodeType.registry.items():
                for output in node_type.outputs:
                    if output.type in {"closure", "string"}:
                        continue
                    if name.startswith("convert_") and any(
                            s.type in {"closure", "string"} for s in node_type.inputs):
                        continue
                    graph = ir.ShaderGraph()
                    n = graph.add(name)
                    target = graph.add("diffuse_bsdf")
                    graph.link(n.outputs[output.name], target.inputs["color"])
                    texture = graph.add("white_noise_texture")
                    for linked in (False, True):
                        if linked:
                            for sock in n.inputs.values():
                                source = "value" if sock.type in {"float", "int", "boolean"} \
                                    else "color"
                                graph.link(texture.outputs[source], sock)
                        value, = svm.evaluate(graph, [target.inputs["color"]], p)
                        self.assertEqual(value.shape, (64, 3))

    def test_unknown_node(self):
        ir.NodeType("svm_test_unknown", (), (ir.SocketDef("value", "Value", "float"),))
        try:
            graph, n, sock = graph_with("svm_test_unknown", "value")
            with self.assertLogs("anari_render", logging.WARNING):
                value, = svm.evaluate(graph, [sock], points())
            self.assertTrue((value == 0.0).all())
            # Reported once.
            with self.assertNoLogs("anari_render", logging.WARNING):
                svm.evaluate(graph, [sock], points())
        finally:
            del ir.NodeType.registry["svm_test_unknown"]

    def test_bad_values_do_not_raise(self):
        p = points(P=np.full((N, 3), np.nan, np.float32))
        for name, output in (("noise_texture", "fac"), ("voronoi_texture", "distance"),
                             ("gabor_texture", "value"), ("brick_texture", "fac"),
                             ("checker_texture", "fac"), ("image_texture", "alpha")):
            graph, n, sock = graph_with(name, output)
            n.image = "image"
            images = Images(image=Pixels(np.ones((2, 2, 4), np.float32)))
            with self.assertNoLogs("anari_render", logging.WARNING):
                svm.evaluate(graph, [sock], p, images)

    def test_math(self):
        for kind, expected in (("add", 2.5), ("subtract", -1.5), ("divide", 0.25),
                               ("power", 0.25), ("modulo", 0.5), ("less_than", 1.0)):
            graph, n, sock = graph_with("math", "value", math_type=kind, value1=0.5, value2=2.0)
            value, = svm.evaluate(graph, [sock], points(3))
            np.testing.assert_allclose(value, expected, rtol=1e-6)

    def test_links_without_conversion(self):
        graph, n, sock = graph_with("color", "color", value=(1.0, 0.5, 0.25))
        value, = svm.evaluate(graph, [sock], points(2))
        np.testing.assert_allclose(value, 0.2126729 + 0.7151522 * 0.5 + 0.0721750 * 0.25,
                                   rtol=1e-5)

    def test_attributes(self):
        data = np.random.default_rng(0).random((N, 4), np.float32)
        for size in (1, 2, 3, 4):
            p = points(attributes={"a": data[:, :size]})
            graph, n, sock = graph_with("attribute", "color", "color", attribute="a")
            color, = svm.evaluate(graph, [sock], p)
            expected = np.zeros((N, 3), np.float32)
            expected[:, :min(size, 3)] = data[:, :min(size, 3)]
            if size == 1:
                expected[:] = data[:, :1]
            np.testing.assert_array_equal(color, expected)
        graph, n, sock = graph_with("attribute", "fac", attribute="none", missing=(0.3, 0.3, 0.3))
        value, = svm.evaluate(graph, [sock], points())
        np.testing.assert_allclose(value, 0.3, rtol=1e-6)

    def test_transforms_per_point(self):
        matrices = np.zeros((N, 3, 4), np.float32)
        matrices[:, 0, 0] = matrices[:, 1, 1] = matrices[:, 2, 2] = 1.0
        matrices[:, :, 3] = np.random.default_rng(3).random((N, 3), np.float32)
        graph, n, sock = graph_with("texture_coordinate", "object", "color")
        p = points(object_to_world=matrices)
        value, = svm.evaluate(graph, [sock], p)
        np.testing.assert_allclose(value, p.P - matrices[:, :, 3], atol=1e-6)


class ImageTest(unittest.TestCase):
    def sample(self, pixels, uv, srgb=False, **values):
        graph, n, sock = graph_with("image_texture", "color", "color", **values)
        n.image = "image"
        p = svm.Points(len(uv), uv=np.array(uv, np.float32))
        return svm.evaluate(graph, [sock], p, Images(image=Pixels(pixels, srgb)))[0]

    def test_texel_centers(self):
        pixels = np.random.default_rng(0).random((3, 5, 4), np.float32)
        uv = [((x + 0.5) / 5, (y + 0.5) / 3) for y in range(3) for x in range(5)]
        for interpolation in ("linear", "closest"):
            result = self.sample(pixels, uv, interpolation=interpolation)
            np.testing.assert_allclose(result, pixels[:, :, :3].reshape(-1, 3), atol=1e-5)

    def test_srgb_bytes(self):
        pixels = np.full((2, 2, 4), 188, np.uint8)
        result = self.sample(pixels, [(0.5, 0.5)], srgb=True)
        c = 188 / 255
        np.testing.assert_allclose(result, ((c + 0.055) / 1.055) ** 2.4, rtol=1e-4)

    def test_extension(self):
        pixels = np.zeros((1, 4, 4), np.float32)
        pixels[0, :, 0] = (1, 2, 3, 4)
        for extension, expected in (("periodic", 2.0), ("clamp", 4.0), ("black", 0.0),
                                    ("mirror", 3.0)):
            result = self.sample(pixels, [(1.375, 0.5)], interpolation="closest",
                                 extension=extension)
            self.assertEqual(float(result[0, 0]), expected, extension)

    def test_missing(self):
        graph, n, sock = graph_with("image_texture", "color", "color")
        value, = svm.evaluate(graph, [sock], points(3), None)
        np.testing.assert_array_equal(value, [(1.0, 0.0, 1.0)] * 3)

    def test_tiles(self):
        class Tiles(Images):
            def get_tile(self, ref, number):
                if number not in {1001, 1012}:
                    return None
                return Pixels(np.full((1, 1, 4), float(number), np.float32))

        graph, n, sock = graph_with("image_texture", "color", "color",
                                    tiles=np.array((1001, 1012), np.int32))
        n.image = "image"
        p = svm.Points(3, uv=np.array([(0.5, 0.5), (1.5, 1.5), (3.5, 0.5)]))
        value, = svm.evaluate(graph, [sock], p, Tiles())
        np.testing.assert_array_equal(value, [(1001.0,) * 3, (1012.0,) * 3, (1.0, 0.0, 1.0)])


class ClosureTest(unittest.TestCase):
    def setUp(self):
        self.graph = ir.ShaderGraph()
        self.surface = self.graph.output.inputs["surface"]

    def emission(self, color, strength=1.0):
        n = self.graph.add("emission")
        n["color"] = color
        n["strength"] = strength
        return n.outputs["emission"]

    def combine(self, kind, a, b, fac=None):
        n = self.graph.add(kind)
        for name, output in (("closure1", a), ("closure2", b)):
            if output is not None:
                self.graph.link(output, n.inputs[name])
        if fac is not None:
            n["fac"] = fac
        return n.outputs["closure"]

    def test_emission(self):
        a = self.emission((1.0, 0.0, 0.0), 2.0)
        b = self.emission((0.0, 1.0, 0.0), 4.0)
        mixed = self.combine("mix_closure", a, b, 0.25)
        diffuse = self.graph.add("diffuse_bsdf").outputs["BSDF"]
        total = self.combine("add_closure", mixed, diffuse)
        self.graph.link(total, self.surface)
        result = svm.evaluate_emission(self.graph, self.surface, points(3))
        np.testing.assert_allclose(result, [(1.5, 1.0, 0.0)] * 3, rtol=1e-6)

    def test_black(self):
        result = svm.evaluate_emission(self.graph, self.surface, points(3))
        np.testing.assert_array_equal(result, np.zeros((3, 3)))
        self.graph.link(self.combine("mix_closure", None, self.emission((1, 1, 1)), 0.25),
                        self.surface)
        result = svm.evaluate_emission(self.graph, self.surface, points(3))
        np.testing.assert_allclose(result, 0.25)

    def test_background(self):
        n = self.graph.add("background_shader")
        texture = self.graph.add("texture_coordinate")
        self.graph.link(texture.outputs["generated"], n.inputs["color"])
        self.graph.link(n.outputs["background"], self.surface)
        directions = svm.equirectangular_directions(8, 4)
        self.assertEqual(directions.shape, (32, 3))
        result = svm.evaluate_emission(self.graph, self.surface,
                                       svm.Points.background(directions))
        np.testing.assert_array_equal(result, directions)
        # The first row is the lowest one, the center looks along x.
        self.assertLess(directions[0, 2], 0.0)
        self.assertGreater(directions[12:20, 0].max(), 0.8)

    def test_principled(self):
        n = self.graph.add("principled_bsdf")
        n["emission_color"] = (1.0, 0.5, 0.25)
        n["emission_strength"] = 2.0
        n["alpha"] = 0.5
        self.graph.link(n.outputs["BSDF"], self.surface)
        result = svm.evaluate_emission(self.graph, self.surface, points(2))
        np.testing.assert_allclose(result, [(1.0, 0.5, 0.25)] * 2, rtol=1e-6)

    def test_base_color(self):
        p = points(attributes={"a": np.random.default_rng(0).random((N, 4), np.float32)})
        a = self.graph.add("principled_bsdf")
        attribute = self.graph.add("attribute")
        attribute["attribute"] = "a"
        self.graph.link(attribute.outputs["color"], a.inputs["base_color"])
        b = self.graph.add("diffuse_bsdf")
        b["color"] = (0.5, 0.25, 0.75)
        mixed = self.combine("mix_closure", a.outputs["BSDF"], b.outputs["BSDF"], 0.25)
        self.graph.link(mixed, self.surface)
        result = svm.evaluate_base_color(self.graph, self.surface, p)
        expected = p.attributes["a"][:, :3] * 0.75 + np.array((0.5, 0.25, 0.75)) * 0.25
        np.testing.assert_allclose(result, expected, rtol=1e-5)
        # Nothing emits, and the factor is a constant.
        self.assertIsNone(svm.evaluate_base_color(self.graph, self.surface, p, mode="emission"))
        self.assertIsNone(svm.evaluate_base_color(self.graph, self.surface, p, mode="mask"))
        fac = mixed.parent.inputs["fac"]
        self.graph.link(attribute.outputs["fac"], fac)
        mask = svm.evaluate_base_color(self.graph, self.surface, p, mode="mask")
        np.testing.assert_allclose(mask[:, 0], p.attributes["a"][:, :3].mean(axis=1), rtol=1e-5)

    def test_base_color_of_views(self):
        p = points(attributes={"a": np.random.default_rng(0).random((N, 4), np.float32)})
        attribute = self.graph.add("attribute")
        attribute["attribute"] = "a"
        diffuse = self.graph.add("diffuse_bsdf")
        multiply = self.graph.add("vector_math")
        multiply["math_type"] = "scale"
        weight = self.graph.add("layer_weight")
        weight["blend"] = 0.5
        self.graph.link(attribute.outputs["color"], multiply.inputs["vector1"])
        self.graph.link(weight.outputs["facing"], multiply.inputs["scale"])
        self.graph.link(multiply.outputs["vector"], diffuse.inputs["color"])
        self.graph.link(diffuse.outputs["BSDF"], self.surface)
        # The value for a typical direction of view.
        result = svm.evaluate_base_color(self.graph, self.surface, p)
        np.testing.assert_allclose(result, p.attributes["a"][:, :3] / 3.0, rtol=1e-5)
        # It depends on the path.
        self.graph.link(self.graph.add("light_path").outputs["is_camera_ray"],
                        multiply.inputs["scale"])
        self.assertIsNone(svm.evaluate_base_color(self.graph, self.surface, p))


class SkyTest(unittest.TestCase):
    def test_simplified_settings(self):
        elevation, rotation = sky.simplify_settings(2.0, 0.5)
        self.assertAlmostEqual(elevation, math.pi - 2.0)
        self.assertAlmostEqual(rotation, 2.0 * math.pi - (0.5 + math.pi))

    def test_ray_sphere(self):
        f = np.float32
        # Rays from inside (upwards, downwards, sideways), from outside (away from the sphere,
        # past it, towards it, missing it while it is ahead), from the surface and from below.
        rays = np.array((
            (0, 0, 1), (1, 0, -1), (1, 1, 0), (5, 0, -1), (5, 0, 1), (5, 1, 0),
            (5, 0.28, -0.96), (5, 0.6, -0.8), (2, 0, -1), (2, 0, 1), (-3, 0, 1)), f)
        expected = (2, 3, math.sqrt(3), 3, -1, -1, 4.8 - math.sqrt(4.8 ** 2 - 21), -1, 4, 0, 1)
        result = sky._ray_sphere(rays[:, 0], rays[:, 1], rays[:, 2], f(2))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        # Scalars, and an origin which is broadcast.
        self.assertEqual(float(sky._ray_sphere(f(1), f(0), f(1), 2.0)), 1.0)
        np.testing.assert_allclose(
            sky._ray_sphere(f(0), f((0, 1)), f((1, 0)), f(3)), (3, 3), rtol=1e-6)

    def test_ray_sphere_earth(self):
        """At the size of the earth: the points are on the sphere, the ground below the horizon."""
        f = np.float32
        elevation = np.linspace(-math.pi / 2, math.pi / 2, 2001).astype(f)
        dx, dz = np.cos(elevation), np.sin(elevation)
        earth, atmosphere = sky._MS_EARTH_RADIUS, sky._MS_ATMOSPHERE_RADIUS
        for altitude in (0.001, 1.0, 50.0):
            pz = earth + f(altitude)
            for radius in (earth, atmosphere):
                t = sky._ray_sphere(pz, dx, dz, radius).astype(np.float64)
                hit = t >= 0.0
                distance = np.hypot(dx * t, pz + dz * t)
                np.testing.assert_allclose(distance[hit], float(radius), atol=0.05)
                if radius == atmosphere:
                    self.assertTrue(hit.all())
                else:
                    # The ground is below the horizon, which dips with the altitude.
                    dip = math.acos(float(earth) / float(pz))
                    clear = np.abs(elevation + dip) > 1e-3
                    np.testing.assert_array_equal(hit[clear], (elevation < -dip)[clear])

    def test_sky(self):
        graph, n, sock = graph_with("sky_texture", "color", "color", sun_elevation=0.5)
        directions = svm.equirectangular_directions(64, 32)
        with_sun, = svm.evaluate(graph, [sock], svm.Points.background(directions))
        without, = svm.evaluate(graph, [sock],
                                svm.Points.background(directions, hide_sun=True))
        self.assertTrue(np.isfinite(with_sun).all())
        # The sky is blue above.
        self.assertTrue((without[-64:, 2] > without[-64:, 0]).all())
        self.assertTrue((with_sun >= without).all())


class IESTest(unittest.TestCase):
    TEXT = ("IESNA:LM-63-2002\nTILT=NONE\n1 1000 1 3 1 1 2 0 0 0\n1 1 100\n"
            "0 45 90\n0\n1000 500 0\n")

    def test_lookup(self):
        data = ies.load(self.TEXT)
        factor = 0.0706650768394
        h = np.full(3, 1.0, np.float32)
        v = np.radians(np.array((0.0, 45.0, 100.0), np.float32))
        np.testing.assert_allclose(data.lookup(h, v), (1000 * factor, 500 * factor, 0.0),
                                   rtol=1e-4, atol=1e-3)

    def test_invalid(self):
        self.assertIsNone(ies.load(""))
        self.assertIsNone(ies.load("\nTILT=NONE\n1 2 3\n"))


if __name__ == "__main__":
    unittest.main()
