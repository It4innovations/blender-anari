# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Pixels of images, loaded the way Cycles does.

Files are read with OpenImageIO, everything else (packed, generated, painted, movies) through the
Image data-block. 8-bit images in the sRGB color space keep their encoded pixels, other color
spaces are converted to scene linear. Alpha is associated unless the image says otherwise.
"""

from __future__ import annotations

import os
import tempfile

import bpy
import numpy as np

from .. import log

_SRGB_NAMES = {"sRGB", "sRGB OETF"}
# Megabytes of pixels which are kept between updates, so that the files are not read again when a
# material changes or the scene is sent to another device. ANARI_RENDER_IMAGE_CACHE_MB sets it.
_CACHE_MEGABYTES = 1024
_DATA_NAMES = {"Non-Color", "Raw", "Generic Data", "Utility - Raw"}


def srgb_to_linear(values):
    values = np.asarray(values, dtype=np.float32)
    return np.where(values < 0.04045, np.maximum(values, 0.0) * np.float32(1.0 / 12.92),
                    np.power((np.maximum(values, 0.0) + 0.055) * np.float32(1.0 / 1.055),
                             np.float32(2.4)))


class ImageRef:
    """What identifies the pixels of an image, see `graph.builder`."""

    __slots__ = ("key", "name", "request", "is_data", "animated", "_hash")

    def __init__(self, key, name, request):
        self.key = key
        self.name = name
        self.request = request
        self.is_data = request.is_data
        self.animated = request.animated
        self._hash = hash(key)

    def __eq__(self, other):
        return isinstance(other, ImageRef) and self.key == other.key

    def __hash__(self):
        return self._hash

    def __repr__(self):
        return "ImageRef({:s})".format(self.name)


class ImagePixels:
    __slots__ = ("pixels", "srgb", "version")

    def __init__(self, pixels, srgb, version):
        # (h, w, 4) uint8 or float32, bottom row first.
        self.pixels = pixels
        self.srgb = srgb
        self.version = version

    def linear_rgb(self):
        """Linear float RGB, for environment lights."""
        rgb = self.pixels[..., :3]
        if rgb.dtype == np.uint8:
            rgb = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
        if self.srgb:
            rgb = srgb_to_linear(rgb)
        return np.ascontiguousarray(rgb, dtype=np.float32)


class ColorSpaces:
    """Conversion to the scene linear color space with the OpenColorIO configuration."""

    def __init__(self):
        self._config = None
        self._processors = {}

    def _load(self):
        if self._config is None:
            self._config = False
            path = os.path.join(bpy.utils.resource_path('LOCAL'), "datafiles", "colormanagement",
                                "config.ocio")
            env = os.environ.get("OCIO")
            try:
                import PyOpenColorIO
                self._config = PyOpenColorIO.Config.CreateFromFile(env if env else path)
            except Exception as ex:
                log.warning("OpenColorIO: {:s}".format(str(ex)))
        return self._config

    def scene_linear(self):
        try:
            return bpy.data.colorspace.working_space
        except AttributeError:
            return "Linear Rec.709"

    def is_srgb(self, name):
        """The color space is the sRGB curve on the primaries of the scene linear space."""
        return name in _SRGB_NAMES and self.scene_linear() in {"Linear Rec.709", ""}

    def is_linear(self, name):
        return name == self.scene_linear() or name in {"scene_linear", "Linear"}

    def to_scene_linear(self, pixels, name):
        """Convert float pixels (h, w, 4) in place."""
        processor = self._processors.get(name)
        if processor is None:
            processor = False
            config = self._load()
            if config:
                try:
                    processor = config.getProcessor(
                        name, self.scene_linear()).getDefaultCPUProcessor()
                except Exception as ex:
                    log.warning("color space {:s}: {:s}".format(name, str(ex)))
            self._processors[name] = processor
        if processor:
            processor.applyRGBA(pixels)
        elif name in _SRGB_NAMES:
            pixels[..., :3] = srgb_to_linear(pixels[..., :3])


class ImageManager:
    def __init__(self):
        self.color_spaces = ColorSpaces()
        self._pixels = {}
        # The version of the pixels of an image: it stays when the pixels are dropped and read
        # again, so that the arrays the device has of them are kept.
        self._versions = {}
        self._version = 0
        # The update an image was last asked for in.
        self._last_used = {}
        self._update = 0
        try:
            megabytes = float(os.environ.get("ANARI_RENDER_IMAGE_CACHE_MB", _CACHE_MEGABYTES))
        except ValueError:
            megabytes = _CACHE_MEGABYTES
        self._cache_bytes = int(max(megabytes, 0.0) * (1 << 20))
        # Simplify: the largest size of an image (0 for none) and a factor on the size.
        self._limit = (0, 1.0)

    # References.

    def ref(self, request):
        """`ImageRef` of a `graph.builder.ImageRequest`."""
        image = request.image
        uid = image.session_uid if image is not None else 0
        key = (uid, request.filepath, request.frame, request.builtin, request.colorspace,
               request.alpha_type, request.tiles,
               (request.image_user.multilayer_layer, request.image_user.multilayer_pass,
                request.image_user.multilayer_view)
               if request.image_user is not None and request.builtin else ())
        name = image.name if image is not None else request.filepath
        ref = ImageRef(key, name, request)
        return ref

    def ref_for_node(self, image, image_user, _node):
        """Reference of an image of a node tree, for the MaterialX export."""
        from ..graph import builder
        settings = image.colorspace_settings
        return self.ref(builder.ImageRequest(
            image=image,
            image_user=builder.ImageUser(),
            filepath=bpy.path.abspath(image.filepath, library=image.library)
            if image.source == 'FILE' else "",
            builtin=image.source not in {'FILE', 'TILED'} or bool(image.packed_files) or
            image.is_dirty,
            source=image.source,
            colorspace=settings.name,
            is_data=settings.is_data,
        ))

    # Changes of the data.

    def tag_update(self, image):
        """The pixels of an image data-block changed."""
        uid = image.session_uid
        for table in (self._pixels, self._versions):
            for ref in [ref for ref in table if ref.key[0] == uid]:
                del table[ref]

    def set_limit(self, limit, resolution):
        """Returns whether the images have another size now."""
        if (limit, resolution) == self._limit:
            return False
        self._limit = (limit, resolution)
        self._pixels.clear()
        self._versions.clear()
        return True

    def _scaled(self, pixels):
        limit, factor = self._limit
        height, width = pixels.shape[:2]
        largest = max(width, height)
        if limit and largest > limit:
            factor = min(factor, limit / largest)
        if factor >= 1.0:
            return pixels
        import OpenImageIO as oiio
        new_width, new_height = max(int(width * factor), 1), max(int(height * factor), 1)
        source = oiio.ImageBuf(oiio.ImageSpec(
            width, height, 4, "uint8" if pixels.dtype == np.uint8 else "float"))
        source.set_pixels(oiio.ROI(0, width, 0, height, 0, 1, 0, 4), np.ascontiguousarray(pixels))
        result = oiio.ImageBufAlgo.resize(source, filtername="box",
                                          roi=oiio.ROI(0, new_width, 0, new_height, 0, 1, 0, 4))
        if result.has_error:
            log.warning("image could not be scaled: {:s}".format(result.geterror()))
            return pixels
        return np.ascontiguousarray(result.get_pixels(
            "uint8" if pixels.dtype == np.uint8 else "float")).reshape(new_height, new_width, 4)

    def begin_update(self):
        """A synchronization starts: an update is the synchronization and the export after it.

        The pixels are kept for the next export, up to the size of the cache; beyond it the ones
        which were not asked for the longest go first.
        """
        self._update += 1
        last_used = self._last_used
        total = sum(image.pixels.nbytes for image in self._pixels.values() if image is not None)
        if total > self._cache_bytes:
            for ref in sorted(self._pixels, key=lambda ref: last_used.get(ref, 0)):
                image = self._pixels.pop(ref)
                if image is not None:
                    total -= image.pixels.nbytes
                    if total <= self._cache_bytes:
                        break
        # Versions of what nothing asked for in the last update, and has no pixels.
        for ref in [ref for ref in self._versions
                    if ref not in self._pixels and last_used.get(ref, 0) < self._update - 1]:
            del self._versions[ref]
        for ref in [ref for ref in last_used
                    if ref not in self._pixels and ref not in self._versions]:
            del last_used[ref]

    def end_update(self):
        pass

    # Pixels.

    def is_current(self, ref, version):
        """Whether the pixels of the image still have this version, without reading them."""
        if ref is None or self._versions.get(ref) != version:
            return False
        self._last_used[ref] = self._update
        return True

    def get(self, ref):
        if ref is None:
            return None
        self._last_used[ref] = self._update
        if ref in self._pixels:
            return self._pixels[ref]
        result = None
        try:
            result = self._load(ref)
        except Exception as ex:
            log.warning("image {:s}: {:s}".format(ref.name, str(ex)))
        self._pixels[ref] = result
        return result

    def _load(self, ref):
        request = ref.request
        if request.tiles:
            # UDIM tiles are not available, as in the internal renderer.
            return None
        loaded = None
        if not request.builtin and request.filepath:
            if not os.path.isfile(request.filepath):
                log.warning("image {:s}: {:s} does not exist".format(ref.name, request.filepath))
                return None
            loaded = self._load_file(request.filepath, request)
            if loaded is None and request.image is None:
                return None
        else:
            loaded = self._load_packed(request)
        if loaded is None:
            loaded = self._load_blender(request)
        if loaded is None:
            return None
        pixels, srgb = loaded
        pixels = self._scaled(pixels)
        version = self._versions.get(ref)
        if version is None:
            self._version += 1
            version = self._versions[ref] = self._version
        return ImagePixels(pixels, srgb, version)

    def _load_packed(self, request):
        """Pixels of a packed file, None for images which only Blender can read.

        Through a temporary file: the pixels of the data-block are floats, which takes four times
        the memory of an 8-bit image and loses a little of its precision.
        """
        image = request.image
        if image is None or request.frame or image.is_dirty or image.source != 'FILE' or                 len(image.packed_files) != 1:
            return None
        packed = image.packed_files[0].packed_file
        data = packed.data if packed is not None else None
        if not data:
            return None
        extension = os.path.splitext(image.filepath or image.name)[1]
        handle, path = tempfile.mkstemp(suffix=extension if extension.isascii() else "",
                                        dir=bpy.app.tempdir or None)
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            return self._load_file(path, request)
        except Exception as ex:
            log.trace("packed image {:s}: {:s}".format(image.name, str(ex)))
            return None
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _load_file(self, path, request):
        import OpenImageIO as oiio
        config = oiio.ImageSpec()
        # The alpha is associated here, in the color space of the file, as Cycles does.
        config.attribute("oiio:UnassociatedAlpha", 1)
        source = oiio.ImageInput.open(path, config)
        if source is None:
            oiio.geterror()
            return None
        try:
            spec = source.spec()
            if spec.depth > 1 or spec.width <= 0 or spec.height <= 0:
                return None
            channels = min(spec.nchannels, 4)
            # 8-bit files stay 8-bit, everything else is read as float.
            is_byte = spec.format.basetype == oiio.UINT8 and not spec.channelformats
            unassociated = bool(spec.get_int_attribute("oiio:UnassociatedAlpha", 0))
            file_space = spec.get_string_attribute("oiio:ColorSpace", "")
            pixels = source.read_image(0, 0, 0, channels, "uint8" if is_byte else "float")
            if pixels is None:
                return None
        finally:
            source.close()
        pixels = np.asarray(pixels).reshape(spec.height, spec.width, -1)[::-1]
        has_alpha = channels in {2, 4}
        one = 255 if is_byte else 1.0
        rgba = np.empty((spec.height, spec.width, 4), dtype=np.uint8 if is_byte else np.float32)
        if channels >= 3:
            rgba[..., :3] = pixels[..., :3]
            rgba[..., 3] = pixels[..., 3] if channels == 4 else one
        else:
            rgba[..., :3] = pixels[..., :1]
            rgba[..., 3] = pixels[..., 1] if channels == 2 else one

        name = request.colorspace
        if not name:
            # Guess from the file.
            name = "sRGB" if is_byte or "sRGB" in file_space else self.color_spaces.scene_linear()
        return self._finish(rgba, name, request, has_alpha, unassociated)

    def _finish(self, rgba, name, request, has_alpha, unassociated):
        """Alpha and color space of pixels as they are in the file."""
        is_byte = rgba.dtype == np.uint8
        alpha_type = request.alpha_type
        is_data = request.is_data or name in _DATA_NAMES
        if alpha_type == "ignore":
            rgba[..., 3] = 255 if is_byte else 1.0
            has_alpha = False
        if alpha_type == "unassociated":
            unassociated = True
        elif alpha_type == "associated":
            unassociated = False
        if has_alpha and unassociated and alpha_type != "channel_packed":
            if is_byte:
                alpha = rgba[..., 3:4].astype(np.uint16)
                if (alpha != 255).any():
                    # Truncated like in Cycles.
                    rgba[..., :3] = ((rgba[..., :3] * alpha) // 255).astype(np.uint8)
            else:
                rgba[..., :3] *= rgba[..., 3:4]
        if is_data or self.color_spaces.is_linear(name):
            return rgba, False
        if is_byte and self.color_spaces.is_srgb(name):
            return rgba, True
        if is_byte:
            rgba = rgba.astype(np.float32) * np.float32(1.0 / 255.0)
        self.color_spaces.to_scene_linear(rgba, name)
        return rgba, False

    def _load_blender(self, request):
        """Pixels of the data-block, in the color space of the image."""
        image = request.image
        if image is None:
            return None
        image = image.original if image.is_evaluated and image.original is not None else image
        width, height = image.size
        if width == 0 or height == 0 or image.channels == 0:
            return None
        channels = image.channels
        values = np.empty(width * height * channels, dtype=np.float32)
        image.pixels.foreach_get(values)
        values = values.reshape(height, width, channels)
        rgba = np.ones((height, width, 4), dtype=np.float32)
        if channels >= 3:
            rgba[..., :3] = values[..., :3]
        else:
            rgba[..., :3] = values[..., :1]
        has_alpha = channels in {2, 4}
        if has_alpha:
            rgba[..., 3] = values[..., channels - 1]
        name = request.colorspace or image.colorspace_settings.name
        if image.is_float:
            # Float buffers are scene linear with associated alpha already.
            if request.alpha_type == "ignore":
                rgba[..., 3] = 1.0
            return rgba, False
        rgba = np.clip(rgba * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return self._finish(rgba, name, request, has_alpha, True)
