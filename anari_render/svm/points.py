# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""What the kernel has in ShaderData: the points shaders are evaluated at."""

import threading

import numpy as np

from . import vec

# Types of points: what `sd->object` and `sd->type` are in the kernel.
SURFACE = "surface"
BACKGROUND = "background"
LIGHT = "light"

_FLOATS = ("backfacing", "is_camera", "is_shadow", "is_diffuse", "is_glossy", "is_singular",
           "is_reflection", "is_transmission", "is_volume_scatter", "ray_length", "ray_depth",
           "diffuse_depth", "glossy_depth", "transparent_depth", "transmission_depth",
           "portal_depth", "object_alpha", "object_random", "object_index", "material_index",
           "pointiness", "random_per_island", "wireframe", "seconds", "frame")
_VECTORS = ("P", "N", "Ng", "I", "T", "generated", "uv", "parametric", "object_location",
            "object_color", "dupli_generated", "dupli_uv", "window", "camera_position")
_TRANSFORMS = ("object_to_world", "world_to_object", "world_to_camera", "camera_to_world")


class Points:
    """`n` points, with the data the nodes need.

    Vectors are arrays ``(n, 3)`` or three numbers for all points, floats are arrays ``(n,)`` or a
    number. Transforms are ``(3, 4)`` (or ``(4, 4)``) arrays, ``object_to_world`` and
    ``world_to_object`` also ``(n, 3, 4)`` for points of several objects. Everything is optional:

    ====================  ======================================================================
    P                     world space position (the direction for the background), zero
    N                     shading normal in world space, default (0, 0, 1); turned to the viewer
                          like in the kernel (negated where `backfacing`)
    Ng                    geometric normal, default `N`
    I                     direction to the viewer, default `N`
    T                     tangent, default: from `generated`, or zero
    generated             default: the position in object space
    uv                    texture coordinates of the render UV map, default zero
    parametric            default zero
    object_to_world       default identity; the other direction is computed when one is given
    world_to_camera       default identity; `camera_to_world` is computed
    camera_position       for the background as a camera sees it, default zero
    window                normalized device coordinates, default zero
    object_location       default: from `object_to_world`
    object_color          default zero, object_alpha 0, object_random 0, object_index 0,
                          material_index 0
    attributes            dictionary of name to array, by names of Cycles ("UVMap", "Col",
                          "UVMap.tangent", "UVMap.tangent_sign", "tangent", "tangent_sign" ...).
                          The shape is the type: (n,) or (n, 1) float, (n, 2) UV map, (n, 3)
                          vector, (n, 4) color with alpha; 1 instead of n for the same value for
                          all points. Missing ones use the `missing` inputs of the node.
    pointiness            default 0, random_per_island 0, backfacing 0, wireframe 0
    is_camera ...         ray flags, default 0: is_shadow, is_diffuse, is_glossy, is_singular,
                          is_reflection, is_transmission, is_volume_scatter
    ray_length            default 0, for the background FLT_MAX
    ray_depth ...         default 0 (1 for the background): diffuse_depth, glossy_depth,
                          transparent_depth, transmission_depth, portal_depth
    particle              dictionary: index, age, lifetime, location, size, velocity,
                          angular_velocity
    hair                  dictionary: is_strand, intercept, length, thickness, tangent_normal,
                          random
    point                 dictionary: position, radius, random
    dupli_generated       default zero, dupli_uv zero
    seconds, frame        time of the scene, default 0
    hide_sun              sky textures without the disc of the sun: what the kernel does when it
                          bakes the background while the sun is a light of its own
    kind                  SURFACE, BACKGROUND (no object) or LIGHT
    ====================  ======================================================================

    A float, a vector or an attribute can be given as a function without arguments instead, which
    returns the value or None: it is called when the first node asks for it. Most graphs read
    little of what a surface has, and interpolating it for millions of points takes longer than
    the nodes do.
    """

    def __init__(self, n, kind=SURFACE, attributes=None, particle=None, hair=None, point=None,
                 hide_sun=False, **values):
        self.n = int(n)
        self.kind = kind
        self.attributes = {} if attributes is None else dict(attributes)
        # What is made when it is asked for: name -> function, ("attribute", name) -> function.
        self._lazy = {("attribute", name): self.attributes.pop(name)
                      for name in [name for name, value in self.attributes.items()
                                   if callable(value)]}
        for name in _FLOATS + _VECTORS:
            if callable(values.get(name)):
                self._lazy[name] = values.pop(name)
        self._lock = threading.Lock()
        self.particle = {} if particle is None else dict(particle)
        self.hair = {} if hair is None else dict(hair)
        self.point = {} if point is None else dict(point)
        self.hide_sun = hide_sun
        for name in _FLOATS:
            setattr(self, name, _float(values.pop(name, None), self.n, name))
        for name in _VECTORS:
            setattr(self, name, _vector(values.pop(name, None), self.n, name))
        for name in _TRANSFORMS:
            setattr(self, name, _transform(values.pop(name, None), self.n, name))
        if values:
            raise TypeError("unknown data of points: {:s}".format(", ".join(sorted(values))))
        for a, b in (("object_to_world", "world_to_object"),
                     ("world_to_camera", "camera_to_world")):
            for source, target in ((a, b), (b, a)):
                if getattr(self, target) is None and getattr(self, source) is not None:
                    setattr(self, target, vec.invert_matrix(getattr(self, source)))
        self.attributes = {name: _attribute(value, self.n)
                           for name, value in self.attributes.items()}

    @classmethod
    def background(cls, directions, is_camera=False, hide_sun=False, **values):
        """Points of the world for directions (n, 3), as shader_setup_from_background and
        kernel_background_evaluate set them up."""
        directions = np.asarray(directions, np.float32).reshape(-1, 3)
        defaults = dict(P=directions, N=-directions, ray_length=vec.FLT_MAX, ray_depth=1.0,
                        is_camera=float(is_camera), hide_sun=hide_sun)
        defaults["Ng"] = defaults["I"] = defaults["N"]
        defaults.update(values)
        return cls(directions.shape[0], kind=BACKGROUND, **defaults)

    @property
    def has_object(self):
        return self.kind != BACKGROUND

    def _make(self, key):
        """Call the function of a value which was given as one. The threads of the chunks wait
        for the one which makes it."""
        with self._lock:
            function = self._lazy.get(key)
            if function is None:
                return
            value = function()
            if isinstance(key, tuple):
                if value is not None:
                    self.attributes[key[1]] = _attribute(value, self.n)
            elif key in _FLOATS:
                setattr(self, key, _float(value, self.n, key))
            else:
                setattr(self, key, _vector(value, self.n, key))
            # Last: until then the other threads have to come here.
            del self._lazy[key]

    def get(self, name):
        """A float, vector or transform of the points by its name, None when there is none."""
        if name in self._lazy:
            self._make(name)
        return getattr(self, name)

    def attribute(self, name):
        """The array of an attribute, None when there is none."""
        key = "attribute", name
        if key in self._lazy:
            self._make(key)
        return self.attributes.get(name)

    def subset(self, begin, end):
        return Chunk(self, begin, end)


def equirectangular_directions(width, height, rows=None, sample=(0.5, 0.5)):
    """Directions of the pixels of an equirectangular image, the first row is the bottom one.
    `rows` is a range of rows, `sample` the position in the pixels. (n, 3) float32."""
    rows = range(height) if rows is None else rows
    u = (np.arange(width, dtype=np.float32) + np.float32(sample[0])) / np.float32(width)
    v = (np.arange(rows.start, rows.stop, dtype=np.float32) +
         np.float32(sample[1])) / np.float32(height)
    phi = np.float32(-vec.TWO_PI) * u + np.float32(vec.PI)
    theta = np.float32(-vec.PI) * v + np.float32(vec.PI)
    sin_theta = np.sin(theta)[:, None]
    result = np.empty((v.size, width, 3), np.float32)
    result[:, :, 0] = sin_theta * np.cos(phi)
    result[:, :, 1] = sin_theta * np.sin(phi)
    result[:, :, 2] = np.cos(theta)[:, None]
    return result.reshape(-1, 3)


def _float(value, n, name):
    if value is None:
        return None
    value = np.asarray(value, np.float32).reshape(-1)
    if value.size not in {1, n}:
        raise ValueError("{:s}: {:d} values for {:d} points".format(name, value.size, n))
    return value


def _vector(value, n, name):
    if value is None:
        return None
    value = np.asarray(value, np.float32)
    if value.ndim == 1:
        value = value.reshape(1, -1)
    if value.shape[0] not in {1, n}:
        raise ValueError("{:s}: {:d} values for {:d} points".format(name, value.shape[0], n))
    if value.shape[1] == 2:
        value = np.concatenate((value, np.zeros((value.shape[0], 1), np.float32)), axis=1)
    return value


def _transform(value, n, name):
    if value is None:
        return None
    value = np.asarray(value, np.float32)
    if value.ndim == 1:
        value = value.reshape(-1, 4)
    if value.ndim == 3 and value.shape[0] not in {1, n}:
        raise ValueError("{:s}: {:d} values for {:d} points".format(name, value.shape[0], n))
    return value[..., :3, :4]


def _attribute(value, n):
    value = np.asarray(value)
    if value.dtype == np.uint8:
        value = value.astype(np.float32) * np.float32(1.0 / 255.0)
    value = value.astype(np.float32, copy=False)
    if value.ndim < 2:
        if value.ndim == 1 and value.size in {2, 3, 4} and value.size != n:
            # One vector for all points.
            return value.reshape(1, -1)
        value = value.reshape(-1, 1)
    return value


class Chunk:
    """Some of the points, as floats and vectors of the module vec."""

    def __init__(self, points, begin, end):
        self.points = points
        self.begin = begin
        self.end = end
        self.n = end - begin
        self._cache = {}

    def _part(self, values):
        if values.shape[0] == 1 and self.points.n != 1:
            return values
        return values[self.begin:self.end]

    def _of_vector(self, values):
        part = self._part(values)
        return tuple(part[:, i].copy() for i in range(3))

    def float(self, name, default=0.0):
        """A float of the points."""
        value = self._cache.get(name)
        if value is None:
            values = self.points.get(name)
            value = vec.const(default) if values is None else self._part(values)
            self._cache[name] = value
        return value

    def vector(self, name):
        """A vector of the points, None when there is none."""
        if name in self._cache:
            return self._cache[name]
        values = self.points.get(name)
        value = None if values is None else self._of_vector(values)
        self._cache[name] = value
        return value

    def item(self, dictionary, name, size):
        """Float or vector of one of the dictionaries of the points, zero when there is none."""
        value = getattr(self.points, dictionary).get(name)
        if value is None:
            return vec.ZERO if size == 1 else vec.ZERO3
        value = np.asarray(value, np.float32)
        if size == 1:
            return self._part(value.reshape(-1))
        return self._of_vector(value.reshape(-1, 3))

    def attribute(self, name):
        """Components of an attribute, None when there is none."""
        key = "attribute", name
        if key not in self._cache:
            value = self.points.attribute(name)
            if value is not None:
                value = self._part(value)
                value = tuple(value[:, i].copy() for i in range(value.shape[1]))
            self._cache[key] = value
        return self._cache[key]

    def transform(self, name):
        """Rows of a transform, None for the identity."""
        if name in self._cache:
            return self._cache[name]
        value = getattr(self.points, name)
        if value is not None:
            if value.ndim == 2:
                value = vec.transform_from_array(value)
            else:
                part = self._part(value)
                value = tuple(tuple(part[:, i, j] for j in range(4)) for i in range(3))
        self._cache[name] = value
        return value

    @property
    def P(self):
        return self.vector("P") or vec.ZERO3

    @property
    def N(self):
        return self.vector("N") or (vec.ZERO, vec.ZERO, vec.ONE)

    @property
    def Ng(self):
        return self.vector("Ng") or self.N

    @property
    def I(self):
        return self.vector("I") or self.N

    # Transforms of the object (kernel/geom/object.h). Nothing is done without an object.

    def _object(self, name):
        return self.transform(name) if self.points.has_object else None

    def position_to_object(self, p):
        t = self._object("world_to_object")
        return p if t is None else vec.transform_point(t, p)

    def position_to_world(self, p):
        t = self._object("object_to_world")
        return p if t is None else vec.transform_point(t, p)

    def direction_to_object(self, d):
        t = self._object("world_to_object")
        return d if t is None else vec.transform_direction(t, d)

    def direction_to_world(self, d):
        t = self._object("object_to_world")
        return d if t is None else vec.transform_direction(t, d)

    def normal_to_object(self, n):
        if not self.points.has_object:
            return n
        t = self._object("object_to_world")
        return vec.safe_normalize(
            n if t is None else vec.transform_direction_transposed(t, n))

    def normal_to_world(self, n):
        if not self.points.has_object:
            return n
        t = self._object("world_to_object")
        return vec.normalize(n if t is None else vec.transform_direction_transposed(t, n))
