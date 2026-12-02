# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""ANARI libraries and devices through pynari (port of device.cpp and device_impl.cpp).

Objects of the device are wrapped in ``AnariObject``. Data types are given by their ANARI name
without prefix (``"FLOAT32_VEC3"``).
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

from . import log

# Back-ends which are probed by default. VisGL is not listed: it renders with its own OpenGL
# context which conflicts with the one of Blender.
KNOWN_LIBRARIES = (
    "barney",
    "cycles",
    "mitsuba",
    "moonray",
    "visrtx",
    "helide",
    "ospray",
    "visionaray",
    "visionaray_cuda",
    "rpr",
    "photon",
    "usd",
    # Scene capture of Vela: mirrors the scene into a VSR Scene Archive (`live_capture.vsr` in the
    # working directory) and renders with the back-end named by `ANARI_VSR_LIBRARY`.
    "vsr",
)

_NUMPY_TYPES = {
    "UINT8": np.uint8,
    "UFIXED8": np.uint8,
    "INT32": np.int32,
    "UINT32": np.uint32,
    "INT64": np.int64,
    "UINT64": np.uint64,
    "FLOAT32": np.float32,
    "FIXED16": np.int16,
}

_module = None
_module_error = ""
_lock = threading.RLock()


def _check_module(module):
    if not hasattr(module, "newDevice"):
        # Windows does not replace libraries which are loaded: an extension which is disabled and
        # enabled again, or updated, in one session loses a part of its files. Without its
        # libraries in use the files can be replaced.
        raise ImportError("its files are incomplete. Restart Blender, then disable and enable "
                          "the add-on in the preferences")
    device_class = getattr(module.pynari, "anari::Device", None) if hasattr(
        module, "pynari") else None
    if not hasattr(module, "getDeviceExtensions") or not hasattr(device_class, "newInstanceArray"):
        # Another add-on can bring its own pynari, there is only one in Blender.
        raise ImportError("version without the functions this add-on needs: {:s}".format(
            str(getattr(module, "__file__", "?"))))


def pynari():
    """The pynari module of the extension's wheel, None when it can't be loaded."""
    global _module, _module_error
    if _module is None and not _module_error:
        try:
            import pynari as module
            _check_module(module)
            module.set_exit_on_fatal_error(False)
            module.set_raise_on_error(False)
            module.set_message_queue(4 if log.trace_enabled() else 2)
            _module = module
        except Exception as ex:
            _module_error = str(ex)
            log.error("pynari could not be loaded: {:s}".format(_module_error))
    return _module


def reset():
    """Start over when the add-on is registered: search again, and load pynari if it failed."""
    global _devices_cache, _module_error, _search_generation
    with _lock:
        _devices_cache = None
        _module_error = ""
        _search_generation += 1


def search_generation():
    """Changes whenever the libraries are searched again: sessions try their device again."""
    return _search_generation


def module_error():
    pynari()
    return _module_error


def package_directory():
    """Directory of the ANARI libraries in the wheel."""
    module = pynari()
    path = getattr(module, "__file__", None) if module else None
    return os.path.dirname(path) if path else ""


# ---------------------------------------------------------------------------------------------
# Libraries.

_dll_directories = {}
_devices_cache = None
_search_generation = 0
_search_paths = []
_extra_names = []


def _add_dll_directory(path):
    """Let Windows find the dependencies of the libraries in the directory."""
    if sys.platform != "win32" or path in _dll_directories or not os.path.isdir(path):
        return
    try:
        _dll_directories[path] = os.add_dll_directory(path)
    except OSError as ex:
        log.warning("directory {:s}: {:s}".format(path, str(ex)))
    # Some devices load libraries by their bare name at run time (the MDL SDK of VisRTX), for
    # which Windows only looks into PATH. At its end, so that nothing gets in front of the
    # libraries of Blender, and only in this process.
    paths = os.environ.get("PATH", "").split(os.pathsep)
    if path not in paths:
        os.environ["PATH"] = os.pathsep.join(paths + [path])


def set_library_search(paths, names):
    global _devices_cache, _search_generation
    with _lock:
        paths = [os.path.normpath(path) for path in paths]
        if paths == _search_paths and names == _extra_names:
            return
        _search_paths[:] = paths
        _extra_names[:] = names
        _devices_cache = None
        _search_generation += 1


def _library_file_name(name):
    if sys.platform == "win32":
        return "anari_library_{:s}.dll".format(name)
    if sys.platform == "darwin":
        return "libanari_library_{:s}.dylib".format(name)
    return "libanari_library_{:s}.so".format(name)


def _find_library(name):
    """Full name of the library in the form `anariLoadLibrary` understands, empty if not found.

    Only files which exist are loaded, so that probing for the known back-ends is quick and does
    not print errors.
    """
    directories = list(_search_paths)
    package = package_directory()
    if package:
        directories.append(package)
    env = os.environ.get({"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(
        sys.platform, "LD_LIBRARY_PATH"), "")
    directories.extend(path for path in env.split(os.pathsep) if path)
    file_name = _library_file_name(name)
    for directory in directories:
        if os.path.isfile(os.path.join(directory, file_name)):
            for path in _search_paths:
                _add_dll_directory(path)
            _add_dll_directory(directory)
            return name + "," + os.path.normpath(directory).replace(os.sep, "/") + "/"
    return ""


class DeviceInfo:
    """One device of an ANARI library."""

    __slots__ = ("id", "description", "library", "name", "subtype")

    def __init__(self, name, library, subtype):
        self.id = "ANARI_{:s}_{:s}".format(name, subtype)
        self.description = "ANARI " + name
        if subtype != "default":
            self.description += " ({:s})".format(subtype)
        self.library = library
        self.name = name
        self.subtype = subtype


def available_devices():
    """The devices of all libraries which can be found, as a list of `DeviceInfo`."""
    global _devices_cache
    with _lock:
        if _devices_cache is not None:
            return _devices_cache
        devices = []
        module = pynari()
        if module is not None:
            names = list(KNOWN_LIBRARIES)
            names.extend(name for name in _extra_names if name not in names)
            env = os.environ.get("ANARI_LIBRARY")
            if env and "," not in env and env not in names:
                names.append(env)
            for name in names:
                full_name = _find_library(name)
                if not full_name:
                    continue
                try:
                    subtypes = module.getDeviceSubtypes(full_name)
                except Exception as ex:
                    log.warning("library {:s}: {:s}".format(name, str(ex)))
                    continue
                for subtype in subtypes:
                    # MPI devices need an MPI launcher, they can't be used from within Blender.
                    if subtype != "mpi":
                        devices.append(DeviceInfo(name, full_name, subtype))
            drain_messages()
        _devices_cache = devices
        return devices


def refresh_devices():
    global _devices_cache, _search_generation
    with _lock:
        _devices_cache = None
        _search_generation += 1
    return available_devices()


def find_device(id):
    """The device with this id. Without an id the first device; None if there is none."""
    devices = available_devices()
    for info in devices:
        if info.id == id:
            return info
    if id:
        return None
    return devices[0] if devices else None


_message_counts = {}


def drain_messages(name=""):
    """Log what the devices reported, returns the errors. Repeated messages are logged once."""
    module = pynari()
    errors = []
    if module is None:
        return errors
    for verbosity, _code, text in module.take_messages():
        text = text.strip()
        if verbosity == 1:
            errors.append(text)
        count = _message_counts.get((verbosity, text), 0)
        if len(_message_counts) > 4096:
            _message_counts.clear()
        _message_counts[(verbosity, text)] = count + 1
        if count and not log.trace_enabled():
            continue
        prefix = "{:s}: ".format(name) if name else ""
        if verbosity == 1:
            log.error(prefix + text)
        elif verbosity == 2:
            log.warning(prefix + text)
        else:
            log.trace(prefix + text)
    module.take_errors()
    return errors


# ---------------------------------------------------------------------------------------------
# Objects.

def _scalar_of(type_name):
    """numpy type and number of components of a data type."""
    base, _, suffix = type_name.partition("_")
    dtype = _NUMPY_TYPES.get(base)
    if dtype is None:
        raise ValueError("data type {:s}".format(type_name))
    if suffix.startswith("VEC"):
        return dtype, int(suffix[3:])
    if suffix == "RGBA_SRGB":
        return dtype, 4
    if suffix == "RGB_SRGB":
        return dtype, 3
    if suffix.startswith("MAT"):
        n = int(suffix[3:4])
        return dtype, n * n
    if suffix.startswith("BOX"):
        return dtype, 2 * int(suffix[3:])
    return dtype, 1


class AnariObject:
    """Handle of an ANARI object. `release` can be called more than once."""

    __slots__ = ("device", "handle", "type")

    def __init__(self, device, handle, type):
        self.device = device
        self.handle = handle
        self.type = type

    def set(self, name, data_type, value):
        module = _module
        handle = self.handle
        if data_type == "STRING":
            handle.setParameter(name, module.STRING, str(value))
        elif data_type == "BOOL":
            handle.setParameterRaw(name, module.BOOL, np.array([bool(value)], dtype=np.bool_))
        elif data_type == "DATA_TYPE":
            handle.setParameter(name, module.DATA_TYPE, int(value))
        else:
            dtype, size = _scalar_of(data_type)
            array = np.array(value, dtype=dtype).reshape(-1)
            if array.size != size:
                raise ValueError("{:s}: {:d} values for {:s}".format(name, array.size, data_type))
            handle.setParameterRaw(name, getattr(module, data_type), array)

    def set_object(self, name, obj):
        self.handle.setParameter(name, getattr(_module, obj.type), obj.handle)

    def set_array1d(self, name, data_type, data):
        """Array of numbers from a numpy array, or of objects from a list. Empty: not set."""
        if len(data) == 0:
            return
        if isinstance(data, (list, tuple)) and isinstance(data[0], AnariObject):
            array = _module_array_of_objects(self.device, data_type, data)
        else:
            array = self.device.new_array1d(data_type, data)
        try:
            self.set_object(name, array)
        finally:
            array.release()

    def unset(self, name):
        self.handle.unsetParameter(name)

    def unset_all(self):
        self.handle.unsetAllParameters()

    def commit(self):
        self.handle.commitParameters()

    def get_property(self, name, data_type, wait=True):
        return self.handle.getProperty(name, getattr(_module, data_type), wait)

    def release(self):
        handle = self.handle
        if handle is not None:
            self.handle = None
            try:
                handle.release()
            except Exception as ex:
                log.trace("release: {:s}".format(str(ex)))


def _module_array_of_objects(device, data_type, objects):
    handle = device.handle.newArray1D(getattr(_module, data_type), [obj.handle for obj in objects])
    return AnariObject(device, handle, "ARRAY1D")


class AnariDevice:
    """Device of a library with its capabilities (`AnariDevice` of device_impl.cpp)."""

    _FACTORIES = {
        "camera": "newCamera",
        "geometry": "newGeometry",
        "instance": "newInstance",
        "light": "newLight",
        "material": "newMaterial",
        "renderer": "newRenderer",
        "sampler": "newSampler",
        "spatialField": "newSpatialField",
        "volume": "newVolume",
    }
    _TYPES = {
        "camera": "CAMERA",
        "geometry": "GEOMETRY",
        "instance": "INSTANCE",
        "light": "LIGHT",
        "material": "MATERIAL",
        "renderer": "RENDERER",
        "sampler": "SAMPLER",
        "spatialField": "SPATIAL_FIELD",
        "spatial_field": "SPATIAL_FIELD",
        "volume": "VOLUME",
        "surface": "SURFACE",
        "world": "WORLD",
        "group": "GROUP",
    }

    def __init__(self, info, parameters="", use_graph_materials=True, use_device_denoiser=False):
        module = pynari()
        if module is None:
            raise RuntimeError("pynari could not be loaded: " + _module_error)
        self.info = info
        self.name = info.name
        self.renderer_subtype = "default"
        self.use_graph_materials = use_graph_materials
        self.use_device_denoiser = use_device_denoiser

        log.trace("load library {:s}".format(info.library))
        self._extensions = frozenset(module.getDeviceExtensions(info.library, info.subtype))
        self.handle = module.newDevice(info.library, info.subtype)
        self._subtypes = {}
        self._parameters = {}

        env = os.environ.get("ANARI_RENDER_DEVICE_PARAMETERS")
        if env:
            self._set_parameters(env)
        self._set_parameters(parameters)
        self.handle.commitParameters()

        # Devices with the frame accumulation extension accumulate samples by themselves as long
        # as nothing changes. Others render an independent image with every frame.
        self.accumulates_samples = (
            self.has_extension("ANARI_KHR_FRAME_ACCUMULATION") or
            self.name in {"barney", "visrtx", "cycles", "mitsuba"}
        )
        env = os.environ.get("ANARI_RENDER_DEVICE_ACCUMULATION")
        if env:
            self.accumulates_samples = env != "0"
        self.drain()

    def _set_parameters(self, text):
        """Parameters given as name=value pairs separated by ';'.

        The pseudo parameter "renderer" selects the subtype of the renderer instead, "materials"
        how materials are exported ("auto" sends shader graphs to devices which take them,
        "physicallyBased" always flattens), and "denoise" whether the denoiser of the renderer of
        the device is used.
        """
        module = _module
        for item in text.replace("\n", ";").split(";"):
            name, eq, value = (part.strip() for part in item.partition("="))
            if not eq or not name:
                continue
            if name == "renderer":
                self.renderer_subtype = value
            elif name == "materials":
                self.use_graph_materials = value != "physicallyBased"
            elif name == "denoise":
                self.use_device_denoiser = value in {"true", "1"}
            else:
                # The type of the value is guessed.
                try:
                    if value in {"true", "false"}:
                        self.handle.setParameter(name, module.BOOL, int(value == "true"))
                        continue
                    try:
                        number = int(value, 10)
                    except ValueError:
                        number = None
                    if number is not None:
                        self.handle.setParameter(name, module.INT32, number)
                        continue
                    try:
                        self.handle.setParameter(name, module.FLOAT32, float(value))
                    except ValueError:
                        self.handle.setParameter(name, module.STRING, value)
                except Exception as ex:
                    log.error("device parameter {:s}: {:s}".format(name, str(ex)))

    def drain(self):
        return drain_messages(self.name)

    # Capabilities.

    def has_extension(self, name):
        return name in self._extensions

    def _type(self, type_name):
        return getattr(_module, self._TYPES.get(type_name, type_name.upper()))

    def has_subtype(self, type_name, subtype):
        subtypes = self._subtypes.get(type_name)
        if subtypes is None:
            try:
                subtypes = frozenset(self.handle.getObjectSubtypes(self._type(type_name)))
            except Exception as ex:
                log.error("subtypes of {:s}: {:s}".format(type_name, str(ex)))
                subtypes = frozenset()
            self._subtypes[type_name] = subtypes
        return subtype in subtypes

    def has_parameter(self, type_name, subtype, name, data_type):
        key = (type_name, subtype, name, data_type)
        result = self._parameters.get(key)
        if result is None:
            try:
                result = self.handle.hasParameter(self._type(type_name), subtype, name,
                                                  getattr(_module, data_type))
            except Exception as ex:
                log.error("parameter {:s}: {:s}".format(name, str(ex)))
                result = False
            self._parameters[key] = result
        return result

    # Objects.

    def new(self, type_name, subtype=None):
        if type_name == "surface":
            return AnariObject(self, self.handle.newSurface(), "SURFACE")
        if type_name == "world":
            return AnariObject(self, self.handle.newWorld(), "WORLD")
        factory = getattr(self.handle, self._FACTORIES[type_name])
        return AnariObject(self, factory(subtype), self._TYPES[type_name])

    def new_group(self, surfaces=(), volumes=()):
        # The constructor of pynari takes the surfaces, the parameters are set here.
        group = AnariObject(self, self.handle.newGroup([]), "GROUP")
        if surfaces:
            group.set_array1d("surface", "SURFACE", list(surfaces))
        if volumes:
            group.set_array1d("volume", "VOLUME", list(volumes))
        group.commit()
        return group

    def new_instance_array(self, groups, indices, transforms, parameters, others):
        """Array of transform instances groups[indices[i]], followed by the objects in `others`.

        `parameters` is a list of (name, data type, values of all instances).
        """
        handle = self.handle.newInstanceArray(
            [group.handle for group in groups], np.ascontiguousarray(indices, dtype=np.uint32),
            np.ascontiguousarray(transforms, dtype=np.float32),
            [(name, getattr(_module, data_type), np.ascontiguousarray(values))
             for name, data_type, values in parameters],
            [obj.handle for obj in others])
        return AnariObject(self, handle, "ARRAY1D")

    def new_array1d(self, data_type, data):
        dtype, size = _scalar_of(data_type)
        array = np.ascontiguousarray(data, dtype=dtype)
        handle = self.handle.newArrayRaw(getattr(_module, data_type), [array.size // size], array)
        return AnariObject(self, handle, "ARRAY1D")

    def new_array2d(self, data_type, data):
        dtype, _size = _scalar_of(data_type)
        array = np.ascontiguousarray(data, dtype=dtype)
        handle = self.handle.newArrayRaw(getattr(_module, data_type),
                                         [array.shape[1], array.shape[0]], array)
        return AnariObject(self, handle, "ARRAY2D")

    def new_array3d(self, data_type, data):
        dtype, _size = _scalar_of(data_type)
        array = np.ascontiguousarray(data, dtype=dtype)
        handle = self.handle.newArrayRaw(getattr(_module, data_type),
                                         [array.shape[2], array.shape[1], array.shape[0]], array)
        return AnariObject(self, handle, "ARRAY3D")

    def release(self):
        handle = self.handle
        if handle is not None:
            self.handle = None
            try:
                handle.release()
            except Exception as ex:
                log.error("release of the device: {:s}".format(str(ex)))
            drain_messages(self.name)


_CHANNEL_TYPES = {
    "depth": "FLOAT32",
    "normal": "FLOAT32_VEC3",
    "albedo": "FLOAT32_VEC3",
    "objectId": "UINT32",
    "instanceId": "UINT32",
}


class AnariFrame:
    """Frame of a device, with the channels which are read back."""

    def __init__(self, device):
        self.device = device
        self.object = AnariObject(device, device.handle.newFrame(), "FRAME")
        if device.accumulates_samples:
            # KHR_FRAME_ACCUMULATION: accumulation is off unless enabled on the frame.
            self.object.set("accumulation", "BOOL", True)
        self.size = (0, 0)
        self.channels = None
        self.num_samples = 0
        self.rendering = False
        # Where the time goes, for the trace.
        self.render_times = []

    def setup(self, size, channels, changed, reset):
        """Set size and channels. Committing the frame restarts accumulation in the back-ends."""
        if size != self.size:
            self.object.set("size", "UINT32_VEC2", size)
            self.size = size
            changed = True
        channels = frozenset(channels)
        if channels != self.channels:
            self.object.set("channel.color", "DATA_TYPE", _module.FLOAT32_VEC4)
            for name, data_type in _CHANNEL_TYPES.items():
                if name in channels:
                    self.object.set("channel." + name, "DATA_TYPE", getattr(_module, data_type))
                elif self.channels and name in self.channels:
                    self.object.unset("channel." + name)
            self.channels = channels
            changed = True
        if changed or reset:
            self.object.commit()
            self.num_samples = 0

    def start(self):
        self._start_time = time.perf_counter()
        self.rendering = True
        self.object.handle.renderAsync()

    def ready(self, wait=False):
        if not self.rendering:
            return True
        if self.object.handle.ready(wait):
            self.rendering = False
            self.num_samples += 1
            self.render_times.append(time.perf_counter() - self._start_time)
            return True
        return False

    def render(self):
        self.start()
        self.ready(wait=True)

    def discard(self):
        if self.rendering:
            self.object.handle.discard()
            self.object.handle.ready(True)
            self.rendering = False

    def get(self, name):
        """Pixels of a channel, bottom row first; None when the device does not return them."""
        try:
            pixels = self.object.handle.get("channel." + name)
        except Exception as ex:
            log.error("channel {:s}: {:s}".format(name, str(ex)))
            return None
        if pixels is None:
            return None
        if pixels.shape[0] != self.size[1] or pixels.shape[1] != self.size[0]:
            log.warning("frame channel {:s} has an unexpected size".format(name))
            return None
        if pixels.dtype == np.uint8:
            pixels = pixels.astype(np.float32) / 255.0
        return pixels

    def release(self):
        if self.render_times:
            later = self.render_times[1:]
            log.trace("timing {:s}: first frame {:.3f} s, {:d} later frames {:.1f} ms each".format(
                self.device.name, self.render_times[0], len(later),
                1000.0 * sum(later) / max(len(later), 1)))
        self.object.release()
