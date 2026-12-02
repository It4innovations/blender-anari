# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Flattening of shader graphs to the fixed materials of ANARI (port of material.cpp).

``AnariMaterialBuilder`` reduces a graph to the parameters of a ``physicallyBased`` or ``matte``
material, each of which is a constant, an attribute or an image with linear transforms, and
creates the samplers and sets the parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

from .. import log
from . import material_math as mm
from .material_bake import (
    BAKE_BASE_COLOR,
    BAKE_EMISSION,
    BAKE_MASK,
    TYPICAL_VIEW_COSINE,
    VECTOR_TYPES,
    depends_on_fresnel,
    depends_on_view,
    find_input,
    input_float,
    input_link,
    link_bake,
    view_value,
)
from .slots import AttributeSlots

__all__ = (
    "AnariMaterialBuilder", "AnariPrincipled", "AnariValue", "BAKE_BASE_COLOR", "BAKE_EMISSION",
    "BAKE_MASK", "Background", "ImageCache", "Volume", "link_bake",
)

LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722, 0.0)
AVERAGE_WEIGHTS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0)
ALPHA_WEIGHTS = (0.0, 0.0, 0.0, 1.0)

IMAGE_NODES = ("image_texture", "environment_texture")

# Subclasses of TextureNode.
TEXTURE_NODES = frozenset((
    "image_texture", "environment_texture", "sky_texture", "gradient_texture", "noise_texture",
    "gabor_texture", "voronoi_texture", "wave_texture", "magic_texture", "checker_texture",
    "brick_texture", "ies_light",
))


def _float4(x, y=None, z=None, w=None):
    if y is None:
        return np.full(4, x, dtype=np.float32)
    return np.array((x, y, z, w), dtype=np.float32)


def _saturate(x):
    # As in the kernel, 0 for NaN.
    return min(float(x), 1.0) if x > 0.0 else 0.0


def _attribute_slot_name(slot):
    return "attribute{:d}".format(slot)


# --------------------------------------------------------------------
# Image cache.


class _ImageEntry:
    __slots__ = ("array", "sampler", "version", "srgb", "used")

    def __init__(self):
        self.array = None
        self.sampler = None
        self.version = None
        self.srgb = False
        self.used = False

    def release(self):
        if self.sampler is not None:
            self.sampler.release()
            self.sampler = None
        if self.array is not None:
            self.array.release()
            self.array = None


def _rgba(pixels):
    """Pixels with four channels; a single channel is a gray, as in Cycles."""
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    if pixels.shape[2] == 4:
        return pixels
    one = 255 if pixels.dtype == np.uint8 else (65535 if pixels.dtype == np.uint16 else 1)
    result = np.full(pixels.shape[:2] + (4,), one, dtype=pixels.dtype)
    result[:, :, :3] = pixels[:, :, :1] if pixels.shape[2] < 3 else pixels[:, :, :3]
    return result


def _linear_texels(pixels, srgb):
    """Texels of shape (n, channels) as the linear colors a sampler returns for them."""
    texels = _rgba(pixels.reshape(len(pixels), 1, -1))[:, 0, :]
    if texels.dtype == np.uint8:
        texels = texels.astype(np.float32) * np.float32(1.0 / 255.0)
        if srgb:
            texels[:, :3] = mm.srgb_to_linear(texels[:, :3])
        return texels
    if texels.dtype == np.uint16:
        return texels.astype(np.float32) * np.float32(1.0 / 65535.0)
    return np.array(texels, dtype=np.float32)


class ImageCache:
    """ANARI arrays of the images of the image manager.

    The functions take the image texture node, or any object with an ``image``.
    """

    def __init__(self, device, image_manager):
        self.device = device
        self.image_manager = image_manager
        self._entries = {}

    def release(self):
        for entry in self._entries.values():
            entry.release()
        self._entries.clear()

    def _pixels(self, node):
        """The pixels of the image of the node, None for UDIM tiles and images which can't be
        loaded."""
        ref = getattr(node, "image", None)
        if ref is None:
            return None
        values = getattr(node, "values", None)
        tiles = values.get("tiles") if isinstance(values, dict) else None
        if tiles is not None and len(tiles) > 0:
            return None
        try:
            image = self.image_manager.get(ref)
        except Exception:
            log.exception("Image {!r} can't be loaded".format(ref))
            return None
        if image is None or image.pixels is None or image.pixels.size == 0:
            return None
        return image

    def _find_entry(self, node):
        # The array of pixels which did not change is kept, without asking for the pixels: the
        # image manager may have dropped them.
        ref = getattr(node, "image", None)
        entry = self._entries.get(ref) if ref is not None else None
        is_current = getattr(self.image_manager, "is_current", None)
        if entry is not None and entry.array is not None and is_current is not None and \
                is_current(ref, entry.version):
            entry.used = True
            return entry
        image = self._pixels(node)
        if image is None:
            return None
        srgb = bool(image.srgb) and image.pixels.dtype == np.uint8
        entry = self._entries.get(node.image)
        if entry is None:
            entry = self._entries[node.image] = _ImageEntry()
        if entry.array is None or entry.version != image.version or entry.srgb != srgb:
            entry.release()
            entry.array = self._create_array(image.pixels, srgb)
            entry.version = image.version
            entry.srgb = srgb
        entry.used = True
        return entry

    def _create_array(self, pixels, srgb):
        """Convert the pixels of an image to one of the formats supported by all back-ends:
        8-bit RGBA (linear or sRGB) or 32-bit float RGBA."""
        pixels = _rgba(pixels)
        if pixels.dtype == np.uint8:
            data_type = "UFIXED8_RGBA_SRGB" if srgb else "UFIXED8_VEC4"
            return self.device.new_array2d(data_type, np.ascontiguousarray(pixels))
        if pixels.dtype == np.uint16:
            pixels = pixels.astype(np.float32) * np.float32(1.0 / 65535.0)
        return self.device.new_array2d("FLOAT32_VEC4",
                                       np.ascontiguousarray(pixels, dtype=np.float32))

    def get(self, node):
        """The array for the image of the texture node, None if not available."""
        entry = self._find_entry(node)
        return entry.array if entry is not None else None

    def get_sampler(self, node):
        """A sampler which only carries the image, for materials which get their shader graph as
        text: the graph has its own texture coordinates and filtering. The same sampler is
        returned as long as the image does not change, so the device can tell an unchanged image
        from a new one. None if the image is not available."""
        entry = self._find_entry(node)
        if entry is None or entry.array is None:
            return None
        if entry.sampler is None:
            entry.sampler = self.device.new("sampler", "image2D")
            entry.sampler.set_object("image", entry.array)
            entry.sampler.commit()
        return entry.sampler

    def sample_texels(self, node, max_samples):
        """Texels of the image on a regular grid, as the linear colors a sampler returns for
        them: an array of shape (n, 4), None if the image is not available."""
        image = self._pixels(node)
        if image is None:
            return None
        height, width = image.pixels.shape[:2]
        side = max(int(math.sqrt(max_samples)), 1)
        num_x = min(width, side)
        num_y = min(height, side)
        y = ((np.arange(num_y) + 0.5) / num_y * height).astype(np.int64)
        x = ((np.arange(num_x) + 0.5) / num_x * width).astype(np.int64)
        texels = image.pixels[y[:, None], x[None, :]]
        return _linear_texels(texels.reshape((num_x * num_y,) + texels.shape[2:]), image.srgb)

    def lookup_texels(self, node, coordinates):
        """Texels of the image at the given texture coordinates of shape (n, 2), the nearest
        ones and with the extension of the image node: an array of shape (n, 4), None if the
        image is not available."""
        image = self._pixels(node)
        if image is None:
            return None
        height, width = image.pixels.shape[:2]
        extension = _image_extension(node)
        st = np.array(coordinates, dtype=np.float32).reshape(-1, 2)
        st[~np.isfinite(st)] = 0.0
        outside = None
        if extension == "black":
            outside = ((st < 0.0) | (st > 1.0)).any(axis=1)
        elif extension == "mirror":
            st -= 2.0 * np.floor(st * 0.5)
            st = np.where(st > 1.0, 2.0 - st, st)
        elif extension != "clamp":
            st -= np.floor(st)
        size = np.array((width, height), dtype=np.float32)
        with np.errstate(over="ignore"):
            xy = np.clip(st * size, 0.0, size - 1.0).astype(np.int64)
        texels = _linear_texels(image.pixels[xy[:, 1], xy[:, 0]], image.srgb)
        if outside is not None:
            texels[outside] = 0.0
        return texels

    def garbage_collect(self):
        """Release arrays of images which were not used since the last call."""
        for ref in [ref for ref, entry in self._entries.items() if not entry.used]:
            self._entries.pop(ref).release()
        for entry in self._entries.values():
            entry.used = False


def _is_image_texture(node):
    node_type = getattr(node, "type", None)
    return node_type is not None and node_type.name == "image_texture"


def _image_extension(node):
    return node["extension"] if _is_image_texture(node) else "periodic"


# --------------------------------------------------------------------
# Values.


class AnariValue:
    """A value which drives a material parameter: either a constant or a sampler."""

    CONSTANT = "constant"
    IMAGE = "image"
    ATTRIBUTE = "attribute"
    ARRAY = "array"

    _ZERO = np.zeros(4, dtype=np.float32)
    _IDENTITY = np.eye(4, dtype=np.float32)

    def __init__(self, type=CONSTANT):
        self.type = type
        self.constant = self._ZERO.copy()
        # The constant stands in for a node which can't be evaluated (a procedural texture).
        # Nodes which combine two values use the other one alone then.
        self.unknown = False
        # How far the values of such a node spread around the constant, as a standard deviation.
        # A Color Ramp behind it is averaged over that range: the color at the middle of a ramp
        # says little about a ramp of many stops.
        self.unknown_spread = 0.0
        # An image which was made for the export (a baked one), looked up with `attribute`.
        self.array = None
        # Image (the texture node) or attribute input.
        self.image = None
        self.attribute = ""
        # Transform of the attribute (texture coordinates) before the image lookup, (3, 4).
        self.in_transform = mm.transform_identity()
        # Linear transform of the result: `out = out_row @ value + out_offset`, with rows in the
        # order of the RGBA channels.
        self.out_row = self._IDENTITY.copy()
        self.out_offset = self._ZERO.copy()

    @classmethod
    def from_constant(cls, value):
        v = cls()
        v.constant = np.array(value, dtype=np.float32)
        return v

    @classmethod
    def from_float(cls, value):
        return cls.from_constant((value, value, value, 1.0))

    @classmethod
    def from_float3(cls, value):
        return cls.from_constant((value[0], value[1], value[2], 1.0))

    def copy(self):
        v = AnariValue(self.type)
        v.constant = self.constant.copy()
        v.unknown = self.unknown
        v.unknown_spread = self.unknown_spread
        v.array = self.array
        v.image = self.image
        v.attribute = self.attribute
        v.in_transform = self.in_transform.copy()
        v.out_row = self.out_row.copy()
        v.out_offset = self.out_offset.copy()
        return v

    def is_constant(self):
        return self.type == AnariValue.CONSTANT

    def apply_linear(self, scale, offset):
        """Apply `value * scale + offset` per channel."""
        scale = np.asarray(scale, dtype=np.float32)
        offset = np.asarray(offset, dtype=np.float32)
        if self.is_constant():
            self.constant = self.constant * scale + offset
            return
        self.out_row = self.out_row * scale[:, None]
        self.out_offset = self.out_offset * scale + offset

    def apply_scale(self, scale):
        """Scale the color, the alpha is passed through."""
        self.apply_linear(_float4(scale, scale, scale, 1.0), _float4(0.0))

    def apply_dot(self, weights):
        """Replace the value by a weighted sum of its channels, written to all channels."""
        weights = np.asarray(weights, dtype=np.float32)
        if self.is_constant():
            d = np.dot(self.constant, weights)
            self.constant = _float4(d, d, d, 1.0)
            return
        row = weights @ self.out_row
        offset = np.dot(weights, self.out_offset)
        self.out_row = np.stack((row, row, row, np.zeros(4, dtype=np.float32)))
        self.out_offset = _float4(offset, offset, offset, 1.0)

    def transformed(self, values):
        """Values the sampler reads, of shape (n, 4), after the output transform."""
        return values @ self.out_row.T + self.out_offset

    def out_transform_is_identity(self):
        return (np.array_equal(self.out_row, self._IDENTITY) and
                not self.out_offset.any())

    def __repr__(self):
        if self.is_constant():
            return "AnariValue(constant {} {} {} {}{})".format(
                *self.constant.tolist(), ", unknown" if self.unknown else "")
        return "AnariValue({} {}, out {} + {})".format(
            self.type, self.attribute, self.out_row.tolist(), self.out_offset.tolist())


def _constant_field(x, y=None, z=None):
    value = (x, x, x) if y is None else (x, y, z)
    return field(default_factory=lambda: AnariValue.from_float3(value))


@dataclass
class AnariPrincipled:
    """Parameters of the ANARI physicallyBased material."""

    base_color: AnariValue = _constant_field(0.8)
    metallic: AnariValue = _constant_field(0.0)
    roughness: AnariValue = _constant_field(0.5)
    opacity: AnariValue = _constant_field(1.0)
    transmission: AnariValue = _constant_field(0.0)
    specular: AnariValue = _constant_field(1.0)
    specular_color: AnariValue = _constant_field(1.0)
    clearcoat: AnariValue = _constant_field(0.0)
    clearcoat_roughness: AnariValue = _constant_field(0.0)
    sheen_color: AnariValue = _constant_field(0.0)
    sheen_roughness: AnariValue = _constant_field(0.0)
    emissive: AnariValue = _constant_field(0.0)
    normal_map: AnariValue = field(default_factory=AnariValue)
    has_normal_map: bool = False
    ior: float = 1.5
    iridescence: float = 0.0
    iridescence_thickness: float = 0.0
    iridescence_ior: float = 1.3
    has_bsdf: bool = False
    has_emission: bool = False
    # The base color is an approximation: the shader computes it with nodes which were left out
    # (procedural textures, a textured mix factor, two textures combined).
    base_color_lossy: bool = False
    # The same for the emission.
    emissive_lossy: bool = False
    # Only a Lambertian diffuse BSDF, which is exported as a matte material so all back-ends
    # evaluate it exactly instead of approximating it with their physically based model.
    is_diffuse: bool = False
    is_holdout: bool = False

    # The values a Mix Shader blends.
    BLENDED = ("base_color", "metallic", "roughness", "opacity", "transmission", "specular",
               "specular_color", "clearcoat", "clearcoat_roughness", "sheen_color",
               "sheen_roughness", "emissive")

    def copy(self):
        r = AnariPrincipled()
        for f in fields(self):
            value = getattr(self, f.name)
            setattr(r, f.name, value.copy() if isinstance(value, AnariValue) else value)
        return r

    @staticmethod
    def mix(a, b, fac):
        """Linear blend of the constant parameters of two materials, used for mix shaders."""
        if not a.has_bsdf and not a.has_emission:
            return b.copy()
        if not b.has_bsdf and not b.has_emission:
            return a.copy()

        r = (a if fac < 0.5 else b).copy()
        for name in AnariPrincipled.BLENDED:
            setattr(r, name, _mix_values(getattr(a, name), getattr(b, name), fac))
        r.ior = a.ior * (1.0 - fac) + b.ior * fac
        r.has_bsdf = a.has_bsdf or b.has_bsdf
        r.has_emission = a.has_emission or b.has_emission
        # Two textured colors can't be mixed, one of them was used.
        r.emissive_lossy = a.emissive_lossy or b.emissive_lossy
        r.base_color_lossy = (a.base_color_lossy or b.base_color_lossy or
                              (a.has_bsdf and b.has_bsdf and not a.base_color.is_constant() and
                               not b.base_color.is_constant()))
        r.is_diffuse = (a.is_diffuse or not a.has_bsdf) and (b.is_diffuse or not b.has_bsdf)
        return r

    @staticmethod
    def mix_masked(a, b, mask):
        """Blend of two materials of constant parameters by a mask which is a texture or an
        attribute: every parameter which differs is the mask with its own output transform."""
        r = AnariPrincipled()
        for name in AnariPrincipled.BLENDED:
            setattr(r, name, _mask_values(getattr(a, name), getattr(b, name), mask))
        # Not maskable: of the shader which has a BSDF, or the average.
        if a.has_bsdf and b.has_bsdf:
            r.ior = 0.5 * (a.ior + b.ior)
        else:
            r.ior = a.ior if a.has_bsdf else b.ior
        film = a if a.iridescence > 0.0 else b
        r.iridescence = film.iridescence
        r.iridescence_thickness = film.iridescence_thickness
        r.iridescence_ior = film.iridescence_ior
        r.has_bsdf = a.has_bsdf or b.has_bsdf
        r.has_emission = a.has_emission or b.has_emission
        return r


def _mix_values(a, b, fac):
    if a.is_constant() and b.is_constant():
        return AnariValue.from_constant(a.constant * (1.0 - fac) + b.constant * fac)
    if a.is_constant():
        result = b.copy()
        result.apply_linear(_float4(fac), a.constant * (1.0 - fac))
        return result
    if b.is_constant():
        result = a.copy()
        result.apply_linear(_float4(1.0 - fac), b.constant * fac)
        return result
    # Both inputs are textures, ANARI samplers can't be combined: use the dominant one.
    return (a if fac < 0.5 else b).copy()


def _mask_values(a, b, mask):
    if np.array_equal(a.constant, b.constant):
        return AnariValue.from_constant(a.constant)
    # a + (b - a) * mask, with the mask in the first channel.
    result = mask.copy()
    result.out_row = np.zeros((4, 4), dtype=np.float32)
    result.out_row[:, 0] = b.constant - a.constant
    result.out_offset = a.constant.copy()
    return result


# --------------------------------------------------------------------
# Material builder.


@dataclass
class Background:
    """Background: constant radiance or an environment image with a mapping transform."""

    color: tuple = (0.0, 0.0, 0.0)
    strength: float = 1.0
    # The environment texture node.
    image: object = None
    # Transform from world direction to the texture lookup direction, of shape (3, 4).
    mapping: np.ndarray = field(default_factory=mm.transform_identity)
    # The color, strength and image above are the whole world shader. Otherwise they are an
    # approximation, and the shader has to be evaluated to get the environment.
    exact: bool = True


@dataclass
class Volume:
    """Homogeneous parameters of a volume shader, in the terms of the Principled Volume node.
    The density is multiplied by the density grid."""

    valid: bool = False
    color: tuple = (0.5, 0.5, 0.5)
    density: float = 1.0
    anisotropy: float = 0.0
    absorption_color: tuple = (0.0, 0.0, 0.0)
    emission_color: tuple = (1.0, 1.0, 1.0)
    emission_strength: float = 0.0
    density_attribute: str = "density"


def _input_constant(sock, default):
    value = sock.value
    if sock.type in ("float", "int"):
        return AnariValue.from_float(float(value))
    if sock.type == "boolean":
        return AnariValue.from_float(1.0 if value else 0.0)
    if sock.type in VECTOR_TYPES:
        return AnariValue.from_float3(value)
    return default.copy()


def _input_float3(node, name, default):
    sock = find_input(node, name)
    if sock is None or sock.link is not None:
        return tuple(default)
    return tuple(_input_constant(sock, AnariValue.from_float3(default)).constant[:3].tolist())


def _per_channel(function):
    """Apply a function of numbers to the color channels, the alpha is passed through. The
    function gets the colors as an array of shape (n, 3)."""
    def apply(c):
        return np.concatenate((function(c[:, :3]), c[:, 3:]), axis=1)
    return apply


# A function of a color gets the same array.
_per_color = _per_channel


def _table(values, channels):
    """Table of a ramp or curve, of shape (n, 3) or (n,)."""
    table = np.asarray(() if values is None else values, dtype=np.float32)
    return table.reshape(-1, 3) if channels == 3 else table.reshape(-1)


def _is_transparent(p):
    return (p.has_bsdf and p.opacity.is_constant() and p.opacity.constant[0] == 0.0 and
            not p.has_emission)


class AnariMaterialBuilder:
    """Converts Cycles shader graphs into ANARI materials."""

    def __init__(self, device, scene, slots, images):
        self.device = device
        self.scene = scene
        self.shader_slots = slots
        self.images = images
        # Slots of the shader which is evaluated.
        self._slots = AttributeSlots()
        self._shader = None
        self._surface_attribute = None
        # Attributes at the surface points of the shaders, which several values of a shader ask
        # for and which shaders are evaluated for more than once in an update.
        self._surface_cache = {}
        self._light_ray_length = -1.0
        self._view_cosine = -1.0
        self._analysis = False
        # Set while a value is evaluated when something of it had to be left out.
        self._lossy = False
        # Results of `_evaluate_output` for the shader which is evaluated.
        self._memo = {}

    # ----------------------------------------------------------------
    # Settings.

    def set_light_ray_length(self, length):
        """The value of the Ray Length output of the Light Path node while the shader of a light
        is evaluated, negative for none. Lights of ANARI have a fixed falloff: a shader which
        makes its own from the ray length can only be evaluated for one distance."""
        self._light_ray_length = float(length)

    def set_view_cosine(self, cosine):
        """The cosine between the normal and the direction of view for which the Layer Weight
        and Fresnel nodes are evaluated, negative for none (they are left out then). For
        emission which depends on the direction, which is averaged over the hemisphere."""
        self._view_cosine = float(cosine)

    def set_analysis(self, analysis):
        """Evaluate shaders whose images are not loaded yet, before the scene update: only what
        the material is made of is of interest then, not the values of textures."""
        self._analysis = bool(analysis)

    def set_surface_attribute(self, function):
        """Values of an attribute of the export (by the name a sampler reads it with) at some
        points of the meshes which have the shader: `function(shader, attribute)` returns an
        array of shape (n, 4) or None. An image often is an atlas of which one shader only uses
        a part, and a mask may cover next to nothing of a mesh: averages have to be taken over
        the surface, not over the image."""
        self._surface_attribute = function

    def _begin(self, shader):
        self._slots = self.shader_slots.get(shader) if shader is not None else AttributeSlots()
        self._shader = shader
        self._memo.clear()

    def _slot_for(self, name):
        slot = self._slots.slot_for(name)
        if slot < 0:
            log.warning("No free attribute slot for attribute \"{:s}\"".format(name))
        return slot

    # ----------------------------------------------------------------
    # Statistics.

    def _apply_function(self, value, function):
        """Apply a function of the color which is not linear, `function` maps arrays of shape
        (n, 4). A sampler only has a linear output transform: it is set to the one which fits
        the function best for the colors the texture has, which is exact for constants and close
        for the narrow range of colors of most textures."""
        if value.is_constant():
            value.constant = np.array(function(value.constant[None, :])[0], dtype=np.float32)
            return

        # What the sampler reads before its output transform: texels of the image, or colors
        # spread over the unit cube for attributes and for images which are not loaded.
        samples = None
        if value.type == AnariValue.IMAGE:
            samples = self._sample_texels(value)
        if samples is None or len(samples) == 0:
            grid = 6
            i = np.arange(grid * grid * grid)
            samples = np.stack(((i % grid + 0.5) / grid,
                                ((i // grid) % grid + 0.5) / grid,
                                (i // (grid * grid) + 0.5) / grid,
                                np.ones(len(i))), axis=1).astype(np.float32)

        # An alpha which is the same everywhere can't be told from the constant term.
        use_alpha = bool((samples[:, 3] != samples[0, 3]).any())

        # Least squares fit of every output channel over (r, g, b, a, 1): the normal equations,
        # with the four right hand sides.
        target = np.asarray(function(value.transformed(samples)), dtype=np.float64)
        valid = np.isfinite(target).all(axis=1) & np.isfinite(samples).all(axis=1)
        x = np.ones((len(samples), 5), dtype=np.float64)
        x[:, :4] = samples
        if not use_alpha:
            x[:, 3] = 0.0
        x = x[valid]
        m = x.T @ x
        rhs = x.T @ target[valid]
        # A little regularization: images of a single color or of grays leave the fit
        # undetermined, the smallest transform is as good as any other one there.
        m += np.eye(5) * (1e-7 * np.trace(m) + 1e-12)
        try:
            solution = np.linalg.solve(m, rhs)
        except np.linalg.LinAlgError:
            return
        value.out_row = solution[:4].T.astype(np.float32)
        value.out_offset = solution[4].astype(np.float32)

    def _sample_texels(self, value):
        # Before the scene update the images are not loaded.
        if self._analysis:
            return None
        return self.images.sample_texels(value.image, 4096)

    def _surface_values(self, shader, value):
        """What a value is before its output transform at the points of the surface attribute,
        None if not known."""
        # Not for the analysis before the scene update, which only needs to know what a material
        # is made of.
        if (self._surface_attribute is None or shader is None or self._analysis or
                value.type not in (AnariValue.IMAGE, AnariValue.ATTRIBUTE)):
            return None
        key = (shader, value.attribute)
        if key not in self._surface_cache:
            points = self._surface_attribute(shader, value.attribute)
            if points is not None:
                points = np.asarray(points, dtype=np.float32).reshape(-1, 4)
            self._surface_cache[key] = points
        attribute = self._surface_cache[key]
        if attribute is None or len(attribute) == 0:
            return None
        if value.type == AnariValue.ATTRIBUTE:
            return attribute
        coordinates = mm.transform_points(value.in_transform, attribute)[:, :2]
        return self.images.lookup_texels(value.image, coordinates)

    def _averaged(self, value):
        """A texture as the constant of its average, for where a node combines two textures and
        a sampler can only keep one of them. The value itself when the average is not known."""
        if value.is_constant() or value.unknown:
            return value
        average = self.average_value(value)
        return value if average is None else AnariValue.from_constant(average)

    def average_value(self, value, shader=None):
        """The average of a value, an array of 4: the constant, or the mean over the surface of
        the meshes which have the shader (the last one evaluated when none is given). Without
        the attributes of the surface it is the mean over the texels of the image, and not known
        for attributes: None is returned then."""
        statistics = self.value_statistics(value, shader)
        return statistics[0] if statistics is not None else None

    def value_statistics(self, value, shader=None):
        """`(average, variance)`: the average with the variance of the color around it, summed
        over the channels: how much of a pattern the value carries. None if not known."""
        if value.is_constant():
            return value.constant.copy(), 0.0
        with np.errstate(all="ignore"):
            texels = self._surface_values(shader if shader is not None else self._shader, value)
            if (texels is None or len(texels) == 0) and value.type == AnariValue.IMAGE:
                texels = self._sample_texels(value)
            if texels is None or len(texels) == 0:
                return None
            colors = value.transformed(texels).astype(np.float64)
            average = colors.mean(axis=0)
            spread = (colors * colors).mean(axis=0) - average * average
            variance = float(mm.fmax(spread[:3], 0.0).sum())
            return average.astype(np.float32), variance

    # ----------------------------------------------------------------
    # Values of the graph.

    def _evaluate_input(self, sock, default):
        if sock is None:
            return default.copy()
        if sock.link is not None:
            return self._evaluate_output(sock.link, default, 0)
        return _input_constant(sock, default)

    def _evaluate_texture_coordinate(self, vector_input, value):
        value.attribute = _attribute_slot_name(0)

        transform = mm.transform_identity()
        link = vector_input.link if vector_input is not None else None

        depth = 0
        while link is not None and depth < 16:
            depth += 1
            node = link.parent
            name = node.type.name

            if name == "mapping":
                transform = mm.transform_multiply(
                    transform,
                    mm.mapping_transform(node["mapping_type"], node["location"], node["rotation"],
                                         node["scale"]))
                link = input_link(node, "Vector")
                continue
            if name in ("uvmap", "attribute"):
                slot = self._slot_for(node["attribute"])
                value.attribute = _attribute_slot_name(max(slot, 0))
                break
            if name == "texture_coordinate":
                output = link.ui_name
                if output == "Generated":
                    # The coordinates Cycles has for the mesh, normalized to its texture space,
                    # in an attribute slot. The object position is not normalized, and several
                    # devices return the world position for it or don't take it for a 2D image.
                    slot = self._slot_for("generated")
                    value.attribute = (
                        _attribute_slot_name(slot) if slot > 0 else "objectPosition")
                elif output == "Object":
                    value.attribute = "objectPosition"
                elif output == "Normal":
                    value.attribute = "objectNormal"
                break
            if name.startswith("convert_") and node.inputs:
                link = next(iter(node.inputs.values())).link
                continue

            # Unsupported coordinate source, fall back to the default UV map.
            log.trace("unsupported texture coordinate node {:s}".format(name))
            break

        value.in_transform = transform

    def _evaluate_output(self, output, default, depth):
        """The value of an output. Results are kept while a shader is evaluated, node groups
        often use an output many times over."""
        if output is None or depth > 32:
            return default.copy()
        key = (output, depth, default.type, default.constant.tobytes(), default.unknown,
               default.unknown_spread, self._view_cosine, self._light_ray_length, self._analysis)
        known = self._memo.get(key)
        if known is None:
            was_lossy = self._lossy
            self._lossy = False
            with np.errstate(all="ignore"):
                value = self._evaluate_node(output, default, depth)
            known = self._memo[key] = (value.copy(), self._lossy)
            self._lossy = was_lossy
        self._lossy = self._lossy or known[1]
        return known[0].copy()

    def _evaluate_node(self, output, default, depth):
        node = output.parent
        name = node.type.name
        output_name = output.ui_name

        def value_of(sock, default_value):
            if sock is None:
                return default_value.copy()
            if sock.link is not None:
                return self._evaluate_output(sock.link, default_value, depth + 1)
            return _input_constant(sock, default_value)

        def input(ui_name, default_value):
            return value_of(find_input(node, ui_name), default_value)

        # Image textures.
        if name in IMAGE_NODES:
            if node.image is None and not self._analysis:
                return default.copy()
            value = AnariValue(AnariValue.IMAGE)
            value.image = node
            self._evaluate_texture_coordinate(find_input(node, "Vector"), value)
            mapping = mm.texture_mapping(node.values)
            if mapping is not None:
                value.in_transform = mm.transform_multiply(mapping, value.in_transform)
            if output_name == "Alpha":
                value.apply_dot(ALPHA_WEIGHTS)
            return value

        # Attributes.
        if name == "vertex_color":
            layer = node["layer_name"]
            value = AnariValue(AnariValue.ATTRIBUTE)
            # The default color attribute is exported as ANARI vertex color.
            slot = self._slot_for(layer) if layer else -1
            value.attribute = _attribute_slot_name(slot) if slot > 0 else "color"
            if output_name == "Alpha":
                value.apply_dot(ALPHA_WEIGHTS)
            return value
        if name == "attribute":
            slot = self._slot_for(node["attribute"])
            if slot < 0:
                return default.copy()
            value = AnariValue(AnariValue.ATTRIBUTE)
            value.attribute = _attribute_slot_name(slot)
            if output_name == "Fac":
                value.apply_dot(AVERAGE_WEIGHTS)
            elif output_name == "Alpha":
                value.apply_dot(ALPHA_WEIGHTS)
            return value

        # The length of the ray which arrives at a light, for lights with their own falloff.
        if (name == "light_path" and output_name == "Ray Length" and
                self._light_ray_length >= 0.0):
            return AnariValue.from_float(self._light_ray_length)
        if name == "light_falloff":
            # The quadratic output is the plain strength, the others take the falloff back.
            strength = input_float(node, "Strength", 100.0)
            if self._light_ray_length >= 0.0:
                squared = self._light_ray_length * self._light_ray_length
                if output_name == "Linear":
                    strength *= self._light_ray_length
                elif output_name == "Constant":
                    strength *= squared
                smooth = input_float(node, "Smooth", 0.0)
                if smooth > 0.0:
                    strength *= squared / (smooth + squared)
            return AnariValue.from_float(strength)

        # What depends on the direction of view, for one direction: see `set_view_cosine`.
        if self._view_cosine >= 0.0 and name in ("layer_weight", "fresnel"):
            return AnariValue.from_float(view_value(output, self._view_cosine))

        # Constants.
        if name == "color":
            return AnariValue.from_float3(node["value"])
        if name == "value":
            return AnariValue.from_float(node["value"])

        # Conversions.
        if name.startswith("convert_"):
            if not node.inputs:
                return default.copy()
            sock = next(iter(node.inputs.values()))
            value = value_of(sock, default)
            if output.type in ("float", "int"):
                if sock.type == "color":
                    value.apply_dot(LUMINANCE_WEIGHTS)
                elif sock.type in VECTOR_TYPES:
                    value.apply_dot(AVERAGE_WEIGHTS)
            return value
        if name == "rgb_to_bw":
            value = input("Color", default)
            value.apply_dot(LUMINANCE_WEIGHTS)
            return value
        if name == "separate_color":
            value = input("Color", default)
            if node["color_type"] == "rgb":
                channel = {"Red": 0, "Green": 1}.get(output_name, 2)
                weights = np.zeros(4, dtype=np.float32)
                weights[channel] = 1.0
                value.apply_dot(weights)
            else:
                value.apply_dot(LUMINANCE_WEIGHTS)
            return value

        # Linear operations.
        if name == "invert":
            fac = input_float(node, "Fac", 1.0)
            value = input("Color", default)
            scale = 1.0 - 2.0 * fac
            value.apply_linear(_float4(scale, scale, scale, 1.0), _float4(fac, fac, fac, 0.0))
            return value
        if name in ("mix_color", "mix_float", "mix_vector", "mix"):
            return self._evaluate_mix(node, default, input)
        if name == "math":
            return self._evaluate_math(node, default, input)

        # Operations which are not linear, see `_apply_function`. Their other inputs have to be
        # constant.
        if name == "rgb_ramp":
            return self._evaluate_ramp(node, default, input, output_name == "Alpha")
        if name == "rgb_curves":
            return self._evaluate_rgb_curves(node, default, input)
        if name == "float_curve":
            return self._evaluate_float_curve(node, default, input)
        if name == "hsv":
            return self._evaluate_hsv(node, default, input)
        if name == "gamma":
            value = input("Color", default)
            gamma = input_float(node, "Gamma", 1.0)
            if gamma != 1.0:
                self._apply_function(value, _per_color(lambda c: mm.gamma_color(c, gamma)))
            return value
        if name == "brightness_contrast":
            value = input("Color", default)
            bright = input_float(node, "Bright", 0.0)
            contrast = input_float(node, "Contrast", 0.0)
            self._apply_function(
                value, _per_color(lambda c: mm.brightness_contrast(c, bright, contrast)))
            return value
        if name == "clamp":
            value = input("Value", default)
            low = input_float(node, "Min", 0.0)
            high = input_float(node, "Max", 1.0)
            if node["clamp_type"] == "range" and low > high:
                low, high = high, low
            self._apply_function(value, _per_channel(lambda x: mm.clamp(x, low, high)))
            return value
        if name == "map_range":
            return self._evaluate_map_range(node, input("Value", default))

        log.trace("unsupported shader node {:s}, using default value".format(name))
        unknown = default.copy()
        unknown.unknown = True
        # A noise stays close to its middle, other textures and the random numbers of objects
        # and hair use most of their range. Not for what is nearly the same everywhere
        # (pointiness).
        if name == "noise_texture":
            unknown.unknown_spread = 0.13
        elif name in TEXTURE_NODES or name in ("hair_info", "object_info"):
            unknown.unknown_spread = 0.29
        self._lossy = True
        return unknown

    def _evaluate_mix(self, node, default, input):
        name = node.type.name
        legacy = name == "mix"
        # The factor may be computed by other nodes. A textured one can't be used: its average
        # over the surface stands in for it.
        fac_name = "Fac" if legacy else "Factor"
        fac_value = input(fac_name, AnariValue.from_float(0.5))
        fac_link = input_link(node, fac_name)
        if (fac_value.unknown and self._view_cosine < 0.0 and fac_link is not None and
                depends_on_fresnel(fac_link)):
            # A facing or Fresnel factor tints the rim of an object: what it is for a typical
            # direction of view (the mean cosine of a surface seen from all sides). The default
            # of the socket would mix half of the rim color in everywhere.
            fac_value = self._with_typical_view(
                lambda: input(fac_name, AnariValue.from_float(0.5)))
            self._lossy = True
        if not fac_value.is_constant() or fac_value.unknown:
            self._lossy = True
            fac_value = self._averaged(fac_value)
        # Also of nodes which can't be evaluated: behind a Color Ramp that is the color of the
        # ramp, which says more than the default of the socket.
        fac = _saturate(fac_value.constant[0]) if fac_value.is_constant() else 0.5
        a = input("Color1" if legacy else "A", default)
        b = input("Color2" if legacy else "B", default)

        # Mixed with something which can't be evaluated: the other input alone is closer than a
        # mix with a default color.
        if a.unknown != b.unknown:
            return b if a.unknown else a

        blend = "mix"
        if name == "mix_color":
            blend = node["blend_type"]
        elif legacy:
            blend = node["mix_type"]

        if not a.is_constant() and not b.is_constant():
            # Two textures can't be combined: one of them keeps its sampler, the other one is its
            # average. Dropping it instead leaves a multiplied color several times too bright.
            self._lossy = True
            # The one which varies more over the surface is kept: stripes painted on a mesh say
            # more than the grain of the wood they are mixed with. By the old rule where that is
            # not known: the first one, or the one with more weight.
            keep_a = not (blend == "mix" and fac >= 0.5)
            statistics_a = self.value_statistics(a)
            statistics_b = self.value_statistics(b) if statistics_a is not None else None
            if statistics_a is not None and statistics_b is not None:
                # The second one is what the first one is changed by, as much as the factor says.
                weight_a = 1.0 - fac if blend == "mix" else 1.0
                weight_b = fac
                keep_a = (statistics_a[1] * weight_a * weight_a >=
                          statistics_b[1] * weight_b * weight_b)
            if keep_a:
                b = self._averaged(b)
            else:
                a = self._averaged(a)

        if blend == "multiply":
            # mix(a, a * b, fac) = a * (1 - fac + fac * b)
            if b.is_constant():
                a.apply_linear(_float4(1.0 - fac) + b.constant * fac, _float4(0.0))
                return a
            if a.is_constant():
                b.apply_linear(a.constant * fac, a.constant * (1.0 - fac))
                return b
            return a
        if blend == "add":
            if b.is_constant():
                a.apply_linear(_float4(1.0), b.constant * fac)
                return a
            if a.is_constant():
                b.apply_linear(_float4(fac), a.constant)
                return b
            return a
        if blend == "subtract":
            if b.is_constant():
                a.apply_linear(_float4(1.0), -b.constant * fac)
                return a
            if a.is_constant():
                b.apply_linear(_float4(-fac), a.constant)
                return b
            return a
        if blend == "mix":
            return _mix_values(a, b, fac)

        # The other blend modes are not linear.
        if not a.is_constant() and not b.is_constant():
            # Two textures can't be combined, use the base color.
            return a
        if a.is_constant():
            other = a.constant[:3]
            self._apply_function(b, _per_color(lambda c: mm.svm_mix(blend, fac, other, c)))
            return b
        other = b.constant[:3]
        self._apply_function(a, _per_color(lambda c: mm.svm_mix(blend, fac, c, other)))
        return a

    def _evaluate_math(self, node, default, input):
        a = input("Value1", default)
        b = input("Value2", default)
        math_type = node["math_type"]
        use_clamp = bool(node["use_clamp"])
        if a.unknown != b.unknown and input_link(node, "Value2") is not None:
            # An operation with something which can't be evaluated.
            return b if a.unknown else a
        value3 = input_float(node, "Value3", 0.0)
        if a.is_constant() and b.is_constant():
            # Cycles has folded what is constant in the graph. What is left is only constant
            # here: the ray length of a light (`set_light_ray_length`), the direction of view.
            if a.unknown or b.unknown:
                return a
            result = float(mm.svm_math(math_type, a.constant[0], b.constant[0], value3))
            if use_clamp:
                result = _saturate(result)
            a.constant = _float4(result, result, result, a.constant[3])
            return a
        if not a.is_constant() and not b.is_constant():
            # Two textures can't be combined: the second one as its average.
            self._lossy = True
            b = self._averaged(b)
            if not b.is_constant():
                return a
        a_is_constant = a.is_constant()
        v = b if a_is_constant else a
        c = float(a.constant[0] if a_is_constant else b.constant[0])
        is_linear = (math_type in ("multiply", "add", "subtract") or
                     (math_type == "divide" and not a_is_constant and c != 0.0))
        if not is_linear or use_clamp:
            def apply_math(x):
                result = (mm.svm_math(math_type, c, x, value3) if a_is_constant else
                          mm.svm_math(math_type, x, c, value3))
                return mm.saturate(result) if use_clamp else result

            self._apply_function(v, _per_channel(apply_math))
            return v
        if math_type == "multiply":
            v.apply_scale(c)
        elif math_type == "add":
            v.apply_linear(_float4(1.0), _float4(c, c, c, 0.0))
        elif math_type == "subtract":
            if a_is_constant:
                v.apply_linear(_float4(-1.0, -1.0, -1.0, 1.0), _float4(c, c, c, 0.0))
            else:
                v.apply_linear(_float4(1.0), _float4(-c, -c, -c, 0.0))
        else:
            v.apply_scale(1.0 / c)
        return v

    def _evaluate_ramp(self, node, default, input, alpha_output):
        ramp = _table(node["ramp"], 3)
        ramp_alpha = _table(node["ramp_alpha"], 1)
        if len(ramp) < 2 or len(ramp_alpha) != len(ramp):
            return default.copy()
        interpolate = bool(node["interpolate"])
        fac = input("Fac", AnariValue.from_float(0.5))

        def lookup(c):
            alpha = mm.float_ramp_lookup(ramp_alpha, c[:, 0], interpolate, False)
            if alpha_output:
                return np.stack((alpha, alpha, alpha, np.ones_like(alpha)), axis=1)
            color = mm.rgb_ramp_lookup(ramp, c[:, 0], interpolate, False)
            return np.concatenate((color, alpha[:, None]), axis=1)

        if fac.is_constant() and fac.unknown and fac.unknown_spread > 0.0:
            # The factor is a procedural texture: the average of the ramp over the values the
            # texture takes, at evenly spaced quantiles of a bell curve around its middle.
            num_samples = 32
            u = (np.arange(num_samples, dtype=np.float32) + 0.5) / num_samples
            deviation = 0.5513 * np.log(u / (1.0 - u))
            x = mm.saturate(fac.constant[0] + fac.unknown_spread * deviation)
            fac.constant = lookup(x[:, None]).mean(axis=0, dtype=np.float32)
            fac.unknown_spread = 0.0
            return fac
        self._apply_function(fac, lookup)
        return fac

    def _evaluate_rgb_curves(self, node, default, input):
        curves = _table(node["curves"], 3)
        value = input("Color", default)
        fac = input_float(node, "Fac", 1.0)
        min_x = node["min_x"]
        range_x = node["max_x"] - min_x
        if len(curves) < 2 or range_x == 0.0:
            return value
        extrapolate = bool(node["extrapolate"])

        def apply_curves(color):
            t = (color - min_x) / range_x
            mapped = np.stack([mm.float_ramp_lookup(curves[:, i], t[:, i], True, extrapolate)
                               for i in range(3)], axis=1)
            return (1.0 - fac) * color + fac * mapped

        self._apply_function(value, _per_color(apply_curves))
        return value

    def _evaluate_float_curve(self, node, default, input):
        curve = _table(node["curve"], 1)
        value = input("Value", default)
        fac = input_float(node, "Factor", 1.0)
        min_x = node["min_x"]
        range_x = node["max_x"] - min_x
        if len(curve) < 2 or range_x == 0.0:
            return value
        extrapolate = bool(node["extrapolate"])

        def apply_curve(x):
            mapped = mm.float_ramp_lookup(curve, (x - min_x) / range_x, True, extrapolate)
            return (1.0 - fac) * x + fac * mapped

        self._apply_function(value, _per_channel(apply_curve))
        return value

    def _evaluate_hsv(self, node, default, input):
        value = input("Color", default)
        hue = input_float(node, "Hue", 0.5)
        saturation = input_float(node, "Saturation", 1.0)
        brightness = input_float(node, "Value", 1.0)
        fac = input_float(node, "Fac", 1.0)
        if hue == 0.5 and saturation == 1.0:
            # Only the brightness, which is linear.
            value.apply_scale(1.0 + fac * (brightness - 1.0))
            return value

        def apply_hsv(color):
            return mm.hue_saturation(color, hue, saturation, brightness, fac)

        self._apply_function(value, _per_color(apply_hsv))
        return value

    def _evaluate_map_range(self, node, value):
        from_min = input_float(node, "From Min", 0.0)
        from_max = input_float(node, "From Max", 1.0)
        to_min = input_float(node, "To Min", 0.0)
        to_max = input_float(node, "To Max", 1.0)
        steps = input_float(node, "Steps", 4.0)
        range_type = node["range_type"]
        if from_max == from_min:
            return AnariValue.from_float(0.0)
        if range_type == "linear":
            scale = (to_max - to_min) / (from_max - from_min)
            offset = to_min - from_min * scale
            value.apply_linear(_float4(scale, scale, scale, 1.0),
                               _float4(offset, offset, offset, 0.0))
            return value

        def apply_range(x):
            factor = (x - from_min) / (from_max - from_min)
            if range_type == "stepped":
                if steps > 0.0:
                    factor = np.floor(factor * (steps + 1.0)) / steps
                else:
                    factor = np.zeros_like(x)
            else:
                # Smooth step and smoother step.
                factor = mm.saturate(factor)
                if range_type == "smoothstep":
                    factor = factor * factor * (3.0 - 2.0 * factor)
                else:
                    factor = (factor * factor * factor *
                              (factor * (factor * 6.0 - 15.0) + 10.0))
            return to_min + factor * (to_max - to_min)

        self._apply_function(value, _per_channel(apply_range))
        return value

    def _with_typical_view(self, function):
        self._view_cosine = TYPICAL_VIEW_COSINE
        try:
            return function()
        finally:
            self._view_cosine = -1.0

    # ----------------------------------------------------------------
    # Closures.

    def _evaluate_closure(self, output, depth):
        p = AnariPrincipled()
        if output is None or depth > 32:
            return p

        node = output.parent
        name = node.type.name

        def value(ui_name, default):
            return self._evaluate_input(find_input(node, ui_name), default)

        def constant(ui_name, default):
            return input_float(node, ui_name, default)

        def base_color(ui_name, default):
            # The base color, with a note whether something of it was left out.
            was_lossy = self._lossy
            self._lossy = False
            result = self._evaluate_input(find_input(node, ui_name), default)
            p.base_color_lossy = self._lossy
            self._lossy = self._lossy or was_lossy
            return result

        def normal_map(ui_name):
            link = input_link(node, ui_name)
            if link is None:
                return
            normal_node = link.parent
            if normal_node.type.name != "normal_map" or normal_node["space"] != "tangent":
                return
            color = self._evaluate_input(find_input(normal_node, "Color"),
                                         AnariValue.from_float3((0.5, 0.5, 1.0)))
            if color.is_constant():
                return
            # The sampler returns the color of the normal map, with the tangent space normal
            # encoded in [0, 1] as in the image: the devices decode it, like for the normal
            # textures of glTF which the loader of the ANARI SDK passes on unchanged.
            p.normal_map = color
            p.has_normal_map = True

        white = AnariValue.from_float(1.0)

        if name == "principled_bsdf":
            p.has_bsdf = True
            p.base_color = base_color("Base Color", p.base_color)
            p.metallic = value("Metallic", p.metallic)
            p.roughness = value("Roughness", p.roughness)
            p.ior = constant("IOR", 1.5)
            p.opacity = value("Alpha", p.opacity)
            p.transmission = value("Transmission Weight", p.transmission)

            # Cycles specular IOR level 0.5 corresponds to the unmodified Fresnel of the IOR,
            # which is a specular weight of 1 in ANARI.
            p.specular = value("Specular IOR Level", AnariValue.from_float(0.5))
            p.specular.apply_scale(2.0)
            p.specular_color = value("Specular Tint", p.specular_color)

            p.clearcoat = value("Coat Weight", p.clearcoat)
            p.clearcoat_roughness = value("Coat Roughness", AnariValue.from_float(0.03))

            sheen_weight = constant("Sheen Weight", 0.0)
            p.sheen_color = value("Sheen Tint", white)
            p.sheen_color.apply_scale(sheen_weight)
            p.sheen_roughness = value("Sheen Roughness", AnariValue.from_float(0.5))

            emission_strength = constant("Emission Strength", 0.0)
            if emission_strength != 0.0:
                p.emissive = value("Emission Color", white)
                p.emissive.apply_scale(emission_strength)
                p.has_emission = True

            thin_film = constant("Thin Film Thickness", 0.0)
            if thin_film > 0.0:
                p.iridescence = 1.0
                p.iridescence_thickness = thin_film
                p.iridescence_ior = constant("Thin Film IOR", 1.33)

            normal_map("Normal")
            return p

        if name in ("diffuse_bsdf", "translucent_bsdf", "subsurface_scattering", "toon_bsdf"):
            p.has_bsdf = True
            p.is_diffuse = name in ("diffuse_bsdf", "subsurface_scattering")
            p.base_color = base_color("Color", p.base_color)
            p.roughness = AnariValue.from_float(1.0)
            p.specular = AnariValue.from_float(0.0)
            normal_map("Normal")
            return p

        if name in ("glossy_bsdf", "metallic_bsdf"):
            p.has_bsdf = True
            p.base_color = base_color("Base Color" if name == "metallic_bsdf" else "Color",
                                      p.base_color)
            p.metallic = AnariValue.from_float(1.0)
            p.roughness = value("Roughness", p.roughness)
            normal_map("Normal")
            return p

        if name in ("glass_bsdf", "refraction_bsdf"):
            p.has_bsdf = True
            p.base_color = base_color("Color", white)
            p.roughness = value("Roughness", AnariValue.from_float(0.0))
            p.ior = constant("IOR", 1.5)
            p.transmission = AnariValue.from_float(1.0)
            normal_map("Normal")
            return p

        if name == "sheen_bsdf":
            p.has_bsdf = True
            p.base_color = AnariValue.from_float(0.0)
            p.sheen_color = value("Color", white)
            p.sheen_roughness = value("Roughness", AnariValue.from_float(0.5))
            return p

        if name in ("transparent_bsdf", "ray_portal_bsdf"):
            p.has_bsdf = True
            p.opacity = AnariValue.from_float(0.0)
            return p

        if name == "holdout":
            p.is_holdout = True
            p.opacity = AnariValue.from_float(0.0)
            return p

        if name == "emission":
            # The strength may come from other nodes, for lights often from a Light Falloff
            # node. A strength from a texture can't be multiplied with the color.
            was_lossy = self._lossy
            self._lossy = False
            strength_value = value("Strength", AnariValue.from_float(1.0))
            strength = float(strength_value.constant[0]) if strength_value.is_constant() else 1.0
            p.emissive = value("Color", white)
            p.emissive.apply_scale(strength)
            p.emissive_lossy = self._lossy or not strength_value.is_constant()
            self._lossy = self._lossy or was_lossy
            p.base_color = AnariValue.from_float(0.0)
            p.specular = AnariValue.from_float(0.0)
            p.has_emission = True
            return p

        if name == "add_closure":
            a = self._evaluate_closure(input_link(node, "Closure1"), depth + 1)
            b = self._evaluate_closure(input_link(node, "Closure2"), depth + 1)
            # Emission added to a BSDF.
            if a.has_bsdf and not b.has_bsdf and b.has_emission:
                a.emissive = b.emissive
                a.has_emission = True
                return a
            if b.has_bsdf and not a.has_bsdf and a.has_emission:
                b.emissive = a.emissive
                b.has_emission = True
                return b
            return AnariPrincipled.mix(a, b, 0.5)

        if name == "mix_closure":
            return self._evaluate_mix_closure(node, depth)

        # Other closures: approximate with a diffuse material using their color.
        if find_input(node, "Color") is not None:
            p.has_bsdf = True
            p.base_color = value("Color", p.base_color)
            p.specular = AnariValue.from_float(0.0)
            log.trace("approximating closure {:s} with a diffuse material".format(name))
            return p

        log.trace("unsupported closure {:s}".format(name))
        return p

    def _evaluate_mix_closure(self, node, depth):
        fac_input = find_input(node, "Fac")
        fac_link = fac_input.link if fac_input is not None else None
        link_a = input_link(node, "Closure1")
        link_b = input_link(node, "Closure2")
        a = self._evaluate_closure(link_a, depth + 1)
        b = self._evaluate_closure(link_b, depth + 1)

        # One shader for the camera and another one for the rest of the light transport: the
        # material is what the camera sees. Half of each is neither, a glass which is clear for
        # the other rays would nearly vanish.
        if (fac_link is not None and fac_link.parent.type.name == "light_path" and
                fac_link.ui_name == "Is Camera Ray"):
            return b

        linked_fac = AnariValue.from_float(0.5)
        fresnel_fac = False
        if fac_link is not None:
            linked_fac = self._evaluate_input(fac_input, linked_fac)
            fresnel_fac = depends_on_fresnel(fac_link)

        # A diffuse and a glossy shader mixed by a Fresnel or Layer Weight node is how a
        # dielectric was built before the Principled BSDF: mostly diffuse, glossy towards grazing
        # angles. That is the base color of the diffuse one with the specular reflection of the
        # material, not a half metallic blend of the two colors. The factor often passes through
        # math nodes which set the reflectivity.
        if fresnel_fac:
            def is_glossy(p):
                return (p.has_bsdf and p.metallic.is_constant() and
                        p.metallic.constant[0] == 1.0 and p.transmission.is_constant() and
                        p.transmission.constant[0] == 0.0)

            def is_base(p):
                return (p.has_bsdf and p.metallic.is_constant() and
                        p.metallic.constant[0] == 0.0)

            # Not over a transparent shader: that is a reflection on clear glass, which is mixed
            # by what the factor is for a typical direction of view below.
            over_transparent = _is_transparent(a) or _is_transparent(b)
            if not over_transparent and ((is_base(a) and is_glossy(b)) or
                                         (is_base(b) and is_glossy(a))):
                r, glossy = (a, b) if is_glossy(b) else (b, a)
                r.specular = AnariValue.from_float(1.0)
                r.roughness = glossy.roughness
                r.is_diffuse = False
                if not r.has_normal_map and glossy.has_normal_map:
                    r.normal_map = glossy.normal_map
                    r.has_normal_map = True
                return r

        if fresnel_fac and linked_fac.unknown and self._view_cosine < 0.0:
            linked_fac = self._with_typical_view(
                lambda: self._evaluate_input(fac_input, AnariValue.from_float(0.5)))

        if fac_link is not None and not linked_fac.is_constant():
            # Mixing with transparency driven by a texture: alpha mask.
            if _is_transparent(a) and not _is_transparent(b):
                b.opacity = linked_fac
                return b
            if _is_transparent(b) and not _is_transparent(a):
                linked_fac.apply_linear(_float4(-1.0, -1.0, -1.0, 1.0),
                                        _float4(1.0, 1.0, 1.0, 0.0))
                a.opacity = linked_fac
                return a
            # A textured factor between two shaders can't be expressed: mixed by the average of
            # the factor over the surface. A decal which covers little of a mesh leaves the other
            # shader nearly as it is that way, where half of each would be neither of them.
            average = self.average_value(linked_fac)
            average_fac = _saturate(average[0]) if average is not None else 0.5
            r = AnariPrincipled.mix(a, b, average_fac)
            r.base_color_lossy = True
            r.emissive_lossy = True
            return r

        fac = (_saturate(linked_fac.constant[0]) if fac_link is not None else
               input_float(node, "Fac", 0.5))

        # Mixing with an input which has no closure only scales the other one.
        has_a = link_a is not None
        has_b = link_b is not None
        if has_a != has_b:
            r = a if has_a else b
            weight = 1.0 - fac if has_a else fac
            r.emissive.apply_scale(weight)
            if r.has_bsdf:
                r.base_color.apply_scale(weight)
                r.specular.apply_scale(weight)
            r.base_color_lossy = r.base_color_lossy or linked_fac.unknown
            r.emissive_lossy = r.emissive_lossy or linked_fac.unknown
            return r

        if _is_transparent(a) and not _is_transparent(b):
            b.opacity.apply_linear(_float4(fac), _float4(0.0))
            return b
        if _is_transparent(b) and not _is_transparent(a):
            a.opacity.apply_linear(_float4(1.0 - fac), _float4(0.0))
            return a
        r = AnariPrincipled.mix(a, b, fac)
        # A factor from nodes which can't be evaluated is the default of the socket.
        r.base_color_lossy = r.base_color_lossy or linked_fac.unknown
        r.emissive_lossy = r.emissive_lossy or linked_fac.unknown
        return r

    # ----------------------------------------------------------------
    # Shaders.

    def evaluate_mask_mix(self, shader):
        """Whether the surface is a Mix Shader of two shaders of constant parameters with a
        factor which is not constant: the two shaders `(a, b)`, None otherwise. Such a factor can
        be baked as a mask, see `AnariPrincipled.mix_masked`."""
        self._begin(shader)
        if shader is None or shader.graph is None:
            return None
        try:
            return self._evaluate_mask_mix(shader)
        except Exception:
            log.exception("Error in material \"{!s}\"".format(getattr(shader, "name", "")))
            return None

    def _evaluate_mask_mix(self, shader):
        link = input_link(shader.graph.output, "Surface")
        if link is None or link.parent.type.name != "mix_closure":
            return None
        node = link.parent
        fac = find_input(node, "Fac")
        link_a = input_link(node, "Closure1")
        link_b = input_link(node, "Closure2")
        if (fac is None or fac.link is None or link_a is None or link_b is None or
                depends_on_view(fac.link)):
            return None
        factor = self._evaluate_input(fac, AnariValue.from_float(0.5))
        if factor.is_constant() and not factor.unknown:
            # A constant factor mixes the parameters exactly.
            return None

        a = self._evaluate_closure(link_a, 1)
        b = self._evaluate_closure(link_b, 1)

        def is_constant(p):
            return ((p.has_bsdf or p.has_emission) and not p.has_normal_map and
                    all(getattr(p, name).is_constant() for name in AnariPrincipled.BLENDED))

        if not is_constant(a) or not is_constant(b):
            return None
        if not factor.is_constant() and _is_transparent(a) != _is_transparent(b):
            # A cutout by the alpha of an image: the image itself is the better mask.
            return None
        return a, b

    def evaluate_surface(self, shader):
        """Evaluate the surface of the shader into principled parameters."""
        self._begin(shader)
        p = AnariPrincipled()
        if shader is None or shader.graph is None:
            return p

        link = input_link(shader.graph.output, "Surface")
        if link is None:
            # No surface: invisible object (volume only or empty).
            p.has_bsdf = False
            p.opacity = AnariValue.from_float(0.0 if shader.has_volume else 1.0)
            p.base_color = AnariValue.from_float(0.0)
            return p

        try:
            p = self._evaluate_closure(link, 0)
        except Exception:
            log.exception("Error in material \"{!s}\"".format(getattr(shader, "name", "")))
            p = AnariPrincipled()
        if not p.has_bsdf and not p.has_emission and not p.is_holdout:
            # Unknown closure, fall back to the default gray material.
            p = AnariPrincipled()
            p.has_bsdf = True
        return p

    def evaluate_volume(self, shader):
        """Homogeneous parameters of the volume of the shader, see `Volume`."""
        if shader is None or shader.graph is None:
            return Volume()
        try:
            return _evaluate_volume_closure(input_link(shader.graph.output, "Volume"), 0)
        except Exception:
            log.exception("Error in volume \"{!s}\"".format(getattr(shader, "name", "")))
            return Volume()

    def evaluate_background(self, shader):
        """The background of a world shader, see `Background`."""
        # A world has no attributes: no slots are assigned for it.
        self._begin(None)
        if shader is None or shader.graph is None:
            return Background()
        try:
            return self._evaluate_background(shader)
        except Exception:
            log.exception("Error in world \"{!s}\"".format(getattr(shader, "name", "")))
            return Background(exact=False)

    def _evaluate_background(self, shader):
        background = Background()
        surface_link = input_link(shader.graph.output, "Surface")
        link = surface_link

        # Find the background node, looking through mix and add closures.
        depth = 0
        while link is not None and depth < 16:
            depth += 1
            node = link.parent
            if node.type.name == "background_shader":
                break
            if node.type.name in ("mix_closure", "add_closure"):
                link = input_link(node, "Closure2")
                if link is None:
                    link = input_link(node, "Closure1")
                # Only one of the mixed backgrounds is used.
                background.exact = False
                continue
            link = None

        if link is None:
            background.exact = surface_link is None
            return background

        node = link.parent
        background.strength = input_float(node, "Strength", 1.0)

        color = find_input(node, "Color")
        if input_link(node, "Strength") is not None:
            background.exact = False
        if color is not None and color.link is not None:
            # Exact for an environment image connected to the background, nodes between them are
            # passed through or approximated by `_evaluate_output`.
            source = color.link.parent
            if (source.type.name != "environment_texture" or
                    source["projection"] != "equirectangular"):
                background.exact = False

            value = self._evaluate_output(color.link, AnariValue.from_float(0.0), 0)
            if (value.type == AnariValue.IMAGE and
                    value.image.type.name == "environment_texture"):
                background.image = value.image
                background.mapping = value.in_transform
                background.color = tuple(np.diagonal(value.out_row)[:3].tolist())
            elif value.is_constant():
                background.color = tuple(value.constant[:3].tolist())
            else:
                # Procedural background (sky texture, ...): a neutral gray, unless the caller
                # evaluates the shader.
                background.color = (0.05, 0.05, 0.05)
                background.exact = False
        elif color is not None:
            background.color = tuple(float(c) for c in color.value)

        return background

    # ----------------------------------------------------------------
    # ANARI objects.

    def create_sampler(self, value):
        """Create a sampler for a value which is not constant, None if not possible."""
        if value.type == AnariValue.IMAGE:
            image = self.images.get(value.image)
            if image is None:
                return None
            sampler = self.device.new("sampler", "image2D")
            sampler.set_object("image", image)
            wrap = {
                "clamp": "clampToEdge",
                "mirror": "mirrorRepeat",
                "black": "clampToBorder",
            }.get(_image_extension(value.image), "repeat")
            nearest = (_is_image_texture(value.image) and
                       value.image["interpolation"] == "closest")
            sampler.set("wrapMode1", "STRING", wrap)
            sampler.set("wrapMode2", "STRING", wrap)
            sampler.set("filter", "STRING", "nearest" if nearest else "linear")
        elif value.type == AnariValue.ARRAY:
            # A baked image: every triangle has its own cell of texels.
            sampler = self.device.new("sampler", "image2D")
            sampler.set_object("image", value.array)
            sampler.set("wrapMode1", "STRING", "clampToEdge")
            sampler.set("wrapMode2", "STRING", "clampToEdge")
            sampler.set("filter", "STRING", "linear")
        elif value.type == AnariValue.ATTRIBUTE:
            sampler = self.device.new("sampler", "transform")
        else:
            return None

        sampler.set("inAttribute", "STRING", value.attribute)

        # Column-major 4x4 matrices. Transforms are only set when they do something, not all
        # devices support them.
        if (value.type == AnariValue.IMAGE and
                not np.array_equal(value.in_transform, mm.transform_identity())):
            in_transform = np.eye(4, dtype=np.float32)
            in_transform[:3] = value.in_transform
            sampler.set("inTransform", "FLOAT32_MAT4", tuple(in_transform.ravel("F").tolist()))

        if not value.out_transform_is_identity():
            sampler.set("outTransform", "FLOAT32_MAT4", tuple(value.out_row.ravel("F").tolist()))
            sampler.set("outOffset", "FLOAT32_VEC4", tuple(value.out_offset.tolist()))

        sampler.commit()
        return sampler

    def _set_value(self, material, name, value, num_components):
        if log.trace_enabled():
            log.trace("material {:s} {!r}".format(name, value))
        if value.is_constant():
            constant = value.constant.tolist()
            if num_components == 1:
                material.set(name, "FLOAT32", constant[0])
            elif num_components == 3:
                material.set(name, "FLOAT32_VEC3", tuple(constant[:3]))
            else:
                material.set(name, "FLOAT32_VEC4", tuple(constant))
            return

        # Attributes without any transformation can be referenced by name directly.
        if value.type == AnariValue.ATTRIBUTE and value.out_transform_is_identity():
            material.set(name, "STRING", value.attribute)
            return

        sampler = self.create_sampler(value)
        if sampler is not None:
            material.set_object(name, sampler)
            sampler.release()

    def set_material(self, material, subtype, params):
        """Set the parameters of the material (all parameters are unset first)."""
        material.unset_all()

        use_alpha = not params.opacity.is_constant() or bool(params.opacity.constant[0] < 1.0)

        if subtype == "matte":
            self._set_value(material, "color", params.base_color, 3)
            self._set_value(material, "opacity", params.opacity, 1)
            if use_alpha:
                material.set("alphaMode", "STRING", "blend")
            material.commit()
            return

        self._set_value(material, "baseColor", params.base_color, 3)
        self._set_value(material, "metallic", params.metallic, 1)
        self._set_value(material, "roughness", params.roughness, 1)
        self._set_value(material, "opacity", params.opacity, 1)
        if use_alpha:
            material.set("alphaMode", "STRING", "blend")
        material.set("ior", "FLOAT32", params.ior)
        self._set_value(material, "transmission", params.transmission, 1)
        if not params.transmission.is_constant() or params.transmission.constant[0] > 0.0:
            # The transmission of Cycles is refractive: the surface bounds a volume. The default
            # wall thickness of 0 means thin-walled glass without refraction, any other value
            # makes the object solid. Ray tracers only use it as that switch.
            material.set("thickness", "FLOAT32", 1.0)
        self._set_value(material, "specular", params.specular, 1)
        self._set_value(material, "specularColor", params.specular_color, 3)
        self._set_value(material, "clearcoat", params.clearcoat, 1)
        self._set_value(material, "clearcoatRoughness", params.clearcoat_roughness, 1)
        self._set_value(material, "sheenColor", params.sheen_color, 3)
        self._set_value(material, "sheenRoughness", params.sheen_roughness, 1)
        if params.has_emission:
            self._set_value(material, "emissive", params.emissive, 3)
        if params.iridescence > 0.0:
            material.set("iridescence", "FLOAT32", params.iridescence)
            material.set("iridescenceThickness", "FLOAT32", params.iridescence_thickness)
            material.set("iridescenceIor", "FLOAT32", params.iridescence_ior)
        if params.has_normal_map:
            self._set_value(material, "normal", params.normal_map, 3)

        material.commit()


def _evaluate_volume_closure(output, depth):
    """Volume closure of a node, combining mix and add closures by weighting the
    coefficients."""
    volume = Volume()
    if output is None or depth > 16:
        return volume
    node = output.parent
    name = node.type.name

    if name == "principled_volume":
        volume.valid = True
        volume.color = _input_float3(node, "Color", volume.color)
        volume.density = input_float(node, "Density", 1.0)
        volume.anisotropy = input_float(node, "Anisotropy", 0.0)
        volume.absorption_color = _input_float3(node, "Absorption Color", (0.0, 0.0, 0.0))
        volume.emission_color = _input_float3(node, "Emission Color", (1.0, 1.0, 1.0))
        volume.emission_strength = input_float(node, "Emission Strength", 0.0)
        if node["density_attribute"]:
            volume.density_attribute = node["density_attribute"]
        return volume
    if name == "scatter_volume":
        volume.valid = True
        volume.color = _input_float3(node, "Color", volume.color)
        volume.density = input_float(node, "Density", 1.0)
        volume.anisotropy = input_float(node, "Anisotropy", 0.0)
        return volume
    if name == "absorption_volume":
        # Absorption of the complementary color, without scattering.
        volume.valid = True
        volume.absorption_color = _input_float3(node, "Color", volume.color)
        volume.color = (0.0, 0.0, 0.0)
        volume.density = input_float(node, "Density", 1.0)
        return volume
    if name == "emission":
        volume.valid = True
        volume.density = 0.0
        volume.emission_color = _input_float3(node, "Color", (1.0, 1.0, 1.0))
        volume.emission_strength = input_float(node, "Strength", 1.0)
        return volume
    if name in ("mix_closure", "add_closure"):
        mix = name == "mix_closure"
        fac = _saturate(input_float(node, "Fac", 0.5)) if mix else 0.5
        a = _evaluate_volume_closure(input_link(node, "Closure1"), depth + 1)
        b = _evaluate_volume_closure(input_link(node, "Closure2"), depth + 1)
        if not a.valid or not b.valid:
            return a if a.valid else b
        # Weighted coefficients: an add closure sums them, a mix closure interpolates them.
        wa = 1.0 - fac if mix else 1.0
        wb = fac if mix else 1.0

        def weighted(x, y, weight_x, weight_y):
            return tuple(weight_x * i + weight_y * j for i, j in zip(x, y))

        density = wa * a.density + wb * b.density
        volume = Volume(**vars(a))
        if density > 0.0:
            da = wa * a.density / density
            db = wb * b.density / density
            volume.color = weighted(a.color, b.color, da, db)
            volume.absorption_color = weighted(a.absorption_color, b.absorption_color, da, db)
        volume.density = density
        volume.emission_color = weighted(a.emission_color, b.emission_color,
                                         wa * a.emission_strength, wb * b.emission_strength)
        volume.emission_strength = 1.0
        return volume
    return volume
