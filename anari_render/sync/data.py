# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""The scene as the exporter needs it: what `ccl::Scene` is for the internal renderer.

Only numpy arrays and plain values, no Blender data. Transforms are 3x4 float64 arrays.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

# Ray visibility of objects, lights and the world.
VISIBLE_CAMERA = 1 << 0
VISIBLE_DIFFUSE = 1 << 1
VISIBLE_GLOSSY = 1 << 2
VISIBLE_TRANSMISSION = 1 << 3
VISIBLE_VOLUME_SCATTER = 1 << 4
VISIBLE_SHADOW = 1 << 5
VISIBLE_ALL = (1 << 6) - 1

IDENTITY = np.eye(3, 4)

# Largest number of points which are used at once where the scene is only sampled.
FLT_MAX = 3.402823466e+38


def transform_points(tfm, points):
    return np.asarray(points, dtype=np.float64) @ tfm[:, :3].T + tfm[:, 3]


def transform_directions(tfm, vectors):
    return np.asarray(vectors, dtype=np.float64) @ tfm[:, :3].T


def transform_multiply(a, b):
    result = np.empty((3, 4))
    result[:, :3] = a[:, :3] @ b[:, :3]
    result[:, 3] = a[:, :3] @ b[:, 3] + a[:, 3]
    return result


def transform_inverse(tfm):
    result = np.empty((3, 4))
    try:
        result[:, :3] = np.linalg.inv(tfm[:, :3])
    except np.linalg.LinAlgError:
        result[:, :3] = np.linalg.pinv(tfm[:, :3])
    result[:, 3] = -(result[:, :3] @ tfm[:, 3])
    return result


def transforms_to_mat4(tfms):
    """Column-major 4x4 matrices (n, 16) float32 of transforms (n, 3, 4), as ANARI takes them."""
    result = np.zeros((len(tfms), 4, 4), dtype=np.float32)
    result[:, :, :3] = np.swapaxes(tfms, 1, 2)
    result[:, 3, 3] = 1.0
    return result.reshape(-1, 16)


def transform_to_mat4(tfm):
    """Column-major 4x4 matrix, as ANARI takes it."""
    result = np.zeros((4, 4), dtype=np.float32)
    result[:, :3] = tfm.T
    result[3, 3] = 1.0
    return result.reshape(-1)


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0.0)


class Attribute:
    """Values of an attribute as float4, the way shaders read them.

    `domain` is "vertex", "corner" (of the triangles, 3 per triangle), "face" (per triangle),
    "curve", "key", "point" or "mesh".
    """

    __slots__ = ("domain", "data")

    def __init__(self, domain, data):
        self.domain = domain
        self.data = data


def as_float4(values):
    """float4 from float, float2, float3 or float4 values."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    n, components = values.shape
    result = np.empty((n, 4), dtype=np.float32)
    if components == 1:
        result[:, :3] = values
        result[:, 3] = 1.0
    elif components == 2:
        result[:, :2] = values
        result[:, 2] = 0.0
        result[:, 3] = 1.0
    elif components == 3:
        result[:, :3] = values
        result[:, 3] = 1.0
    else:
        result[:] = values[:, :4]
    return result


class Geometry:
    """Base of the geometry types. `key` identifies it between updates."""

    kind = ""

    def __init__(self, key, name):
        self.key = key
        self.name = name
        # The shaders of the material slots.
        self.used_shaders = []
        # Changes with every update of the data.
        self.version = 0
        # Corners of the bounds in object space, instances share them.
        self._corners = False
        # Attributes by name; functions make the ones which are computed on demand.
        self._attributes = {}

    def set_attribute(self, name, attribute):
        self._attributes[name] = attribute

    def has_attribute(self, name):
        return name in self._attributes

    def attribute(self, name):
        """The attribute (named, or a standard one such as "generated"), None if missing."""
        value = self._attributes.get(name)
        if callable(value):
            value = value()
            self._attributes[name] = value
        return value

    def attribute_names(self):
        return list(self._attributes)

    def shader(self, index):
        if 0 <= index < len(self.used_shaders):
            return self.used_shaders[index]
        return None

    def local_bounds(self):
        """Minimum and maximum corner in object space, None when empty."""
        return None

    def local_corners(self):
        """The eight corners of the bounds in object space (8, 3), None when empty."""
        if self._corners is False:
            bounds = self.local_bounds()
            if bounds is None:
                self._corners = None
            else:
                lo, hi = (np.asarray(x, dtype=np.float64) for x in bounds)
                select = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)], dtype=bool)
                self._corners = np.where(select, hi, lo)
        return self._corners


class Mesh(Geometry):
    kind = "mesh"

    def __init__(self, key, name):
        super().__init__(key, name)
        self.positions = np.zeros((0, 3), dtype=np.float32)
        # Vertex indices of the triangles.
        self.triangles = np.zeros((0, 3), dtype=np.int32)
        # Index into `used_shaders` and whether it is smooth, per triangle.
        self.triangle_shaders = np.zeros(0, dtype=np.int32)
        self.triangle_smooth = np.zeros(0, dtype=bool)
        # Normals of the triangle corners (n * 3, 3), None for a flat shaded mesh.
        self.corner_normals = None
        # Name of the default UV map and color attribute, empty if there is none.
        self.default_uv = ""
        self.default_color = ""
        # Function which returns the tangents (n * 3, 4) of a UV map at the corners, or None.
        self.tangents = None
        # Adaptive subdivision: ("pixel" or "object", dicing rate, maximum level), or None.
        self.adaptive = None
        # The corner normals are split (sharp edges, custom normals), not the vertex normals.
        self.has_split_normals = False
        # The mesh before displacement and what it was displaced with, see export.displace.
        self.original = None
        self.displaced_state = None

    @property
    def num_triangles(self):
        return len(self.triangles)

    def local_bounds(self):
        if len(self.positions) == 0:
            return None
        return self.positions.min(axis=0), self.positions.max(axis=0)

    def corner_values(self, attribute, triangles=None):
        """Values at the corners of the triangles (n * 3, 4); None for a domain without them."""
        if attribute is None:
            return None
        domain = attribute.domain
        data = attribute.data
        if domain == "corner":
            if triangles is None:
                return data
            return data.reshape(-1, 3, 4)[triangles].reshape(-1, 4)
        if domain == "vertex":
            tris = self.triangles if triangles is None else self.triangles[triangles]
            return data[tris.reshape(-1)]
        n = self.num_triangles if triangles is None else len(triangles)
        if domain == "face":
            faces = data if triangles is None else data[triangles]
            return np.repeat(faces, 3, axis=0)
        if domain == "mesh":
            return np.broadcast_to(data[0], (n * 3, 4))
        return None

    def values_at(self, attribute, triangles, u, v):
        """Values at points of triangles; the barycentric coordinates are the ones of Cycles."""
        corners = self.corner_values(attribute, triangles)
        if corners is None:
            return None
        corners = corners.reshape(-1, 3, 4)
        u = u[:, None].astype(np.float32)
        v = v[:, None].astype(np.float32)
        return corners[:, 0] * (1.0 - u - v) + corners[:, 1] * u + corners[:, 2] * v


class Hair(Geometry):
    kind = "hair"

    def __init__(self, key, name):
        super().__init__(key, name)
        self.keys = np.zeros((0, 3), dtype=np.float32)
        self.radii = np.zeros(0, dtype=np.float32)
        # First key and number of keys of every curve.
        self.first_key = np.zeros(0, dtype=np.int32)
        self.num_keys = np.zeros(0, dtype=np.int32)
        self.curve_shaders = np.zeros(0, dtype=np.int32)

    def local_bounds(self):
        if len(self.keys) == 0:
            return None
        radius = float(self.radii.max()) if len(self.radii) else 0.0
        return self.keys.min(axis=0) - radius, self.keys.max(axis=0) + radius


class PointCloud(Geometry):
    kind = "pointcloud"

    def __init__(self, key, name):
        super().__init__(key, name)
        self.points = np.zeros((0, 3), dtype=np.float32)
        self.radii = np.zeros(0, dtype=np.float32)
        self.point_shaders = np.zeros(0, dtype=np.int32)

    def local_bounds(self):
        if len(self.points) == 0:
            return None
        return ((self.points - self.radii[:, None]).min(axis=0),
                (self.points + self.radii[:, None]).max(axis=0))


@dataclass
class VolumeGrid:
    """Grid of a volume, resampled to a dense array of at most 256 voxels per axis."""
    # (z, y, x)
    values: np.ndarray
    max_value: float
    stride: int
    # First voxel, and the transform from voxel index space to object space.
    origin: tuple
    index_to_object: np.ndarray


class Volume(Geometry):
    kind = "volume"

    def __init__(self, key, name):
        super().__init__(key, name)
        self.grid_names = []
        # Function of the name of a grid which returns a VolumeGrid or None.
        self.load_grid = None
        self.bounds = None

    def local_bounds(self):
        return self.bounds


class Light(Geometry):
    kind = "light"

    def __init__(self, key, name):
        super().__init__(key, name)
        # "point", "spot", "sun" or "area".
        self.type = "point"
        self.strength = (0.0, 0.0, 0.0)
        self.normalize = True
        self.is_enabled = True
        self.radius = 0.0
        self.is_sphere = False
        self.spot_angle = 0.0
        self.spot_smooth = 0.0
        self.sun_angle = 0.0
        self.size_u = 1.0
        self.size_v = 1.0
        self.ellipse = False
        self.is_portal = False
        self.max_bounces = 1024
        self.cast_shadow = True

    @property
    def light_shader(self):
        return self.used_shaders[0] if self.used_shaders else None


class Object:
    """A geometry in the scene, once or many times.

    Instances which only differ in their transform and random number are one object. Lights, and
    objects which are hidden from camera or shadow rays, are always one object per instance: the
    exporter decides about each of them.
    """

    __slots__ = ("key", "name", "geometry", "tfms", "visibility", "pass_id", "color", "alpha",
                 "random_ids", "_bounds", "_state")

    def __init__(self, key, name, geometry):
        self.key = key
        self.name = name
        self.geometry = geometry
        # Object to world (n, 3, 4), and the random numbers (n,) as uint32.
        self.tfms = IDENTITY[None]
        self.random_ids = np.zeros(1, dtype=np.uint32)
        self.visibility = VISIBLE_ALL
        self.pass_id = 0
        self.color = (1.0, 1.0, 1.0)
        self.alpha = 1.0
        self._bounds = False
        self._state = None

    @property
    def count(self):
        return len(self.tfms)

    @property
    def tfm(self):
        """Transform of the (first) instance."""
        return self.tfms[0]

    @property
    def random_id(self):
        return int(self.random_ids[0])

    @property
    def bounds(self):
        """World space bounds (min, max) of all instances as float64 arrays, None when empty."""
        if self._bounds is False:
            local = self.geometry.local_corners()
            if local is None:
                self._bounds = None
            else:
                # The box around a transformed box: its center, and the sum of its axes.
                center = (local[0] + local[7]) * 0.5
                half = (local[7] - local[0]) * 0.5
                linear = self.tfms[:, :, :3]
                centers = linear @ center + self.tfms[:, :, 3]
                extents = np.abs(linear) @ half
                self._bounds = ((centers - extents).min(axis=0), (centers + extents).max(axis=0))
        return self._bounds

    def state(self):
        """What the ANARI instances or the light are made from, to find out if it changed."""
        if self._state is None:
            digest = hashlib.blake2b(np.ascontiguousarray(self.tfms).data, digest_size=16)
            digest.update(np.ascontiguousarray(self.random_ids).data)
            self._state = (self.geometry.key, digest.digest(), self.count, self.visibility,
                           self.pass_id, self.color, self.alpha)
        return self._state


@dataclass
class Camera:
    # "perspective", "orthographic" or "panorama".
    type: str = "perspective"
    panorama_type: str = ""
    # Camera to world; the camera looks along +Z, as in Cycles.
    matrix: np.ndarray = field(default_factory=lambda: np.eye(3, 4))
    # Extent of the full image in camera space, at distance 1 for perspective cameras.
    x0: float = -1.0
    y0: float = -1.0
    x1: float = 1.0
    y1: float = 1.0
    full_width: int = 1
    full_height: int = 1
    aperture_radius: float = 0.0
    focus_distance: float = 1.0
    near_clip: float = 0.0
    far_clip: float = FLT_MAX

    def state(self):
        return (self.type, self.panorama_type, self.matrix.tobytes(), self.x0, self.y0, self.x1,
                self.y1, self.aperture_radius, self.focus_distance, self.near_clip, self.far_clip)


@dataclass
class Background:
    shader: object = None
    visibility: int = VISIBLE_ALL
    transparent: bool = False

    def state(self):
        return (id(self.shader), self.visibility, self.transparent)


@dataclass
class Integrator:
    max_bounce: int = 12
    max_diffuse_bounce: int = 4
    max_glossy_bounce: int = 4
    max_transmission_bounce: int = 12
    max_volume_bounce: int = 0
    transparent_max_bounce: int = 8
    sample_clamp_direct: float = 0.0
    sample_clamp_indirect: float = 10.0
    use_light_tree: bool = True
    light_sampling_threshold: float = 0.01
    caustics_reflective: bool = True
    caustics_refractive: bool = True
    filter_glossy: float = 1.0
    ao_bounces: int = 0
    ao_factor: float = 0.0
    ao_distance: float = 0.0


@dataclass
class Film:
    # "box", "gaussian" or "blackmanHarris".
    filter_type: str = "blackmanHarris"
    filter_width: float = 1.5


class ExportCache:
    """What the export computes of the scene alone, kept for the next device.

    The export to another device, or of a geometry whose material was made again, evaluates the
    same shaders at the same points: baked images and vertex colors, the map of the world. An
    entry belongs to the objects it was computed from (a shader graph, a mesh, an array) and is
    gone with them.
    """

    # Megabytes of results which are kept.
    MAX_MEGABYTES = 1024

    def __init__(self):
        self._entries = {}
        self._bytes = 0

    @staticmethod
    def _size(value):
        if isinstance(value, np.ndarray):
            return value.nbytes
        if isinstance(value, (tuple, list)):
            return sum(ExportCache._size(item) for item in value)
        return 0

    def get(self, key, owners):
        """The value which was stored for the key and these very objects, None without one."""
        entry = self._entries.get(key)
        if entry is None or len(entry[0]) != len(owners) or \
                any(a is not b for a, b in zip(entry[0], owners)):
            return None
        return entry[1]

    def set(self, key, owners, value):
        self.discard(key)
        size = self._size(value)
        if self._bytes + size > self.MAX_MEGABYTES << 20:
            return
        self._entries[key] = (tuple(owners), value, size)
        self._bytes += size

    def discard(self, key):
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._bytes -= entry[2]

    def prune(self, alive):
        """Drop the entries of objects which are not among `alive` (a set of `id`s) any more."""
        for key in [key for key, entry in self._entries.items()
                    if any(id(owner) not in alive for owner in entry[0])]:
            self.discard(key)


class SceneData:
    """Everything which is exported. `update_*` sets say what changed since the last export."""

    def __init__(self):
        self.objects = []
        # Geometry by key, in the order they were found.
        self.geometries = {}
        # All shaders in use.
        self.shaders = []
        self.default_surface = None
        self.default_light = None
        self.camera = Camera()
        self.background = Background()
        self.integrator = Integrator()
        self.film = Film()
        # Final render, as opposed to the viewport.
        self.is_final = True
        self.modified_geometry = set()
        self.modified_shaders = set()
        # Results of the export which don't depend on the device.
        self.cache = ExportCache()
        self._objects_token = None

    def objects_token(self):
        """A value which changes with the objects: their geometry, transforms and settings."""
        token = self._objects_token
        if token is None or token[0] is not self.objects:
            # The positions of a mesh are other arrays after it was displaced.
            token = self._objects_token = (self.objects, hash(tuple(
                (obj.state(), obj.geometry.version, id(getattr(obj.geometry, "positions", None)))
                for obj in self.objects)))
        return token[1]
