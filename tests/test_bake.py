# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Shading points of baked values, and the cache of what is baked: python tests/test_bake.py"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from anari_render.export import bake  # noqa: E402
from anari_render.sync import data as sd  # noqa: E402


def make_scene(seed=1, num_vertices=40, num_triangles=60):
    random = np.random.default_rng(seed)
    mesh = sd.Mesh(("MESH", 1), "mesh")
    mesh.positions = random.normal(size=(num_vertices, 3)).astype(np.float32)
    mesh.triangles = random.integers(0, num_vertices, (num_triangles, 3)).astype(np.int32)
    mesh.triangle_shaders = np.zeros(num_triangles, dtype=np.int32)
    mesh.corner_normals = sd.normalize(
        random.normal(size=(num_triangles * 3, 3))).astype(np.float32)
    mesh.set_attribute("uv", sd.Attribute("corner", sd.as_float4(
        random.random((num_triangles * 3, 2)).astype(np.float32))))
    mesh.set_attribute("vertex", sd.Attribute("vertex", sd.as_float4(
        random.random((num_vertices, 3)).astype(np.float32))))
    mesh.set_attribute("face", sd.Attribute("face", sd.as_float4(
        random.random((num_triangles, 1)).astype(np.float32))))
    mesh.set_attribute("generated", sd.Attribute("vertex", sd.as_float4(mesh.positions)))
    mesh.default_uv = "uv"
    mesh.default_color = "vertex"
    obj = sd.Object((1,), "object", mesh)
    tfm = np.eye(3, 4)
    tfm[:, :3] = random.normal(size=(3, 3))
    tfm[:, 3] = (1.0, 2.0, 3.0)
    obj.tfms = tfm[None]
    scene = sd.SceneData()
    scene.objects = [obj]
    scene.geometries = {mesh.key: mesh}
    return scene, mesh


class SurfacePointsTest(unittest.TestCase):
    def test_grid(self):
        """The points of a grid are the ones of the triangles repeated for every coordinate."""
        scene, mesh = make_scene()
        triangles = np.array([3, 0, 17, 59, 4], dtype=np.int64)
        u = np.array([0.0, 1.0, 0.0, 0.25, 0.3], dtype=np.float32)
        v = np.array([0.0, 0.0, 1.0, 0.5, 0.1], dtype=np.float32)
        names = {"vertex", "face", "uv", "missing"}
        for normals in (True, False):
            if not normals:
                mesh.corner_normals = None
            grid = bake.surface_points(scene, mesh, triangles, u, v, names, True)
            each = bake.surface_points(scene, mesh, np.repeat(triangles, len(u)),
                                       np.tile(u, len(triangles)), np.tile(v, len(triangles)),
                                       names)
            self.assertEqual(grid.n, len(triangles) * len(u))
            self.assertEqual(each.n, grid.n)
            for name in ("P", "N", "Ng", "I", "generated", "uv"):
                a, b = grid.get(name), each.get(name)
                self.assertEqual(a.shape, b.shape, name)
                self.assertEqual(a.dtype, b.dtype, name)
                self.assertTrue(np.array_equal(a, b), name)
            for name in sorted(names) + [""]:
                a, b = grid.attribute(name), each.attribute(name)
                self.assertEqual(a is None, name == "missing", name)
                if a is not None:
                    self.assertEqual(a.shape, (grid.n, 4), name)
                    self.assertTrue(np.array_equal(a, b), name)

    def test_reference(self):
        """Positions and attributes are the barycentric mix of the corners."""
        scene, mesh = make_scene(2)
        triangles = np.arange(mesh.num_triangles)
        u = np.full(len(triangles), 0.25, dtype=np.float32)
        v = np.full(len(triangles), 0.5, dtype=np.float32)
        points = bake.surface_points(scene, mesh, triangles, u, v, {"uv"})
        corners = mesh.positions[mesh.triangles].astype(np.float64)
        local = corners[:, 0] * 0.25 + corners[:, 1] * 0.25 + corners[:, 2] * 0.5
        expected = sd.transform_points(scene.objects[0].tfm, local)
        self.assertTrue(np.allclose(points.P, expected, atol=1e-6))
        uv = mesh.attribute("uv").data.reshape(-1, 3, 4)
        expected = uv[:, 0] * 0.25 + uv[:, 1] * 0.25 + uv[:, 2] * 0.5
        self.assertTrue(np.allclose(points.attribute("uv"), expected, atol=1e-6))
        # Made when asked for, and only then.
        self.assertIsNone(points.pointiness)
        self.assertIsNone(points.get("pointiness"))


class LazyPointsTest(unittest.TestCase):
    def test_lazy(self):
        from anari_render import svm
        calls = []

        def uv():
            calls.append("uv")
            return np.full((4, 2), 0.5, dtype=np.float32)

        def color():
            calls.append("color")
            return np.ones((4, 4), dtype=np.float32)

        points = svm.Points(4, uv=uv, pointiness=lambda: None,
                            attributes={"Col": color, "missing": lambda: None,
                                        "given": np.zeros((4, 3))})
        self.assertEqual(calls, [])
        chunk = points.subset(1, 3)
        self.assertEqual(len(chunk.vector("uv")), 3)
        self.assertEqual(chunk.vector("uv")[0].shape, (2,))
        self.assertEqual(points.get("uv").shape, (4, 3))
        self.assertEqual(len(points.subset(0, 4).attribute("Col")), 4)
        self.assertIsNone(chunk.attribute("missing"))
        self.assertEqual(len(chunk.attribute("given")), 3)
        self.assertIsNone(points.get("pointiness"))
        self.assertEqual(float(chunk.float("pointiness", 0.25)[0]), 0.25)
        self.assertEqual(calls, ["uv", "color"])


class ExportCacheTest(unittest.TestCase):
    def test_owners(self):
        cache = sd.ExportCache()
        graph, mesh, other = object(), object(), object()
        value = np.zeros(16, dtype=np.float32)
        cache.set("key", (graph, mesh), value)
        self.assertIs(cache.get("key", (graph, mesh)), value)
        # Another object with the same key is another value.
        self.assertIsNone(cache.get("key", (graph, other)))
        self.assertIsNone(cache.get("other", (graph, mesh)))
        cache.prune({id(graph), id(mesh)})
        self.assertIs(cache.get("key", (graph, mesh)), value)
        cache.prune({id(graph)})
        self.assertIsNone(cache.get("key", (graph, mesh)))
        self.assertEqual(cache._bytes, 0)

    def test_size(self):
        cache = sd.ExportCache()
        cache.MAX_MEGABYTES = 1
        owner = object()
        cache.set("small", (owner,), np.zeros(1 << 19, dtype=np.uint8))
        cache.set("large", (owner,), (np.zeros(1 << 20, dtype=np.uint8), 1.0))
        self.assertIsNotNone(cache.get("small", (owner,)))
        self.assertIsNone(cache.get("large", (owner,)))
        # A new value of a key replaces the one before.
        cache.set("small", (owner,), np.zeros(1 << 18, dtype=np.uint8))
        self.assertEqual(cache._bytes, 1 << 18)


if __name__ == "__main__":
    unittest.main()
