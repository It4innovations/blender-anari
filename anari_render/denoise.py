# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""OpenImageDenoise, from the library Blender ships."""

from __future__ import annotations

import ctypes
import os
import sys
import threading

import numpy as np

from . import log

_DEVICE_TYPE_CPU = 1
_FORMAT_FLOAT3 = 3
_QUALITY = {'HIGH': 6, 'BALANCED': 5, 'FAST': 4}

_lock = threading.Lock()
_library = None
_device = None
_failed = False


def _library_paths():
    import bpy
    root = os.path.dirname(bpy.app.binary_path)
    if sys.platform == "win32":
        yield os.path.join(root, "blender.shared", "OpenImageDenoise.dll")
        yield os.path.join(root, "OpenImageDenoise.dll")
    elif sys.platform == "darwin":
        folder = os.path.join(root, "..", "Resources", "lib")
        for name in _names(folder, "libOpenImageDenoise.", "dylib"):
            yield name
    else:
        folder = os.path.join(root, "lib")
        for name in _names(folder, "libOpenImageDenoise.so", ""):
            yield name


def _names(folder, prefix, suffix):
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder), key=len):
            if name.startswith(prefix) and name.endswith(suffix):
                yield os.path.join(folder, name)


def _load():
    global _library, _device, _failed
    if _device is not None or _failed:
        return
    for path in _library_paths():
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            pointer, size, string = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p
            for name, result, arguments in (
                    ("oidnNewDevice", pointer, [ctypes.c_int]),
                    ("oidnCommitDevice", None, [pointer]),
                    ("oidnGetDeviceError", ctypes.c_int, [pointer, ctypes.POINTER(string)]),
                    ("oidnNewFilter", pointer, [pointer, string]),
                    ("oidnReleaseFilter", None, [pointer]),
                    ("oidnSetSharedFilterImage", None,
                     [pointer, string, pointer, ctypes.c_int, size, size, size, size, size]),
                    ("oidnSetFilterBool", None, [pointer, string, ctypes.c_bool]),
                    ("oidnSetFilterInt", None, [pointer, string, ctypes.c_int]),
                    ("oidnCommitFilter", None, [pointer]),
                    ("oidnExecuteFilter", None, [pointer])):
                function = getattr(lib, name)
                function.restype = result
                function.argtypes = arguments
            device = lib.oidnNewDevice(_DEVICE_TYPE_CPU)
            if not device:
                continue
            lib.oidnCommitDevice(device)
            _library, _device = lib, device
            return
        except (OSError, AttributeError) as ex:
            log.warning("OpenImageDenoise: {:s}".format(str(ex)))
    _failed = True
    log.warning("OpenImageDenoise was not found, the render is not denoised")


def _run(images, hdr, clean_aux, quality):
    """One filter: the denoised image (h, w, 3), None if it failed."""
    lib = _library
    first = next(iter(images.values()))
    height, width = first.shape[:2]
    buffers = {name: np.ascontiguousarray(pixels[..., :3], dtype=np.float32)
               for name, pixels in images.items()}
    buffers[b"output"] = np.empty((height, width, 3), dtype=np.float32)
    handle = lib.oidnNewFilter(_device, b"RT")
    try:
        for name, pixels in buffers.items():
            lib.oidnSetSharedFilterImage(handle, name, pixels.ctypes.data, _FORMAT_FLOAT3,
                                         width, height, 0, 0, 0)
        if hdr:
            lib.oidnSetFilterBool(handle, b"hdr", True)
        if clean_aux and len(images) > 1:
            lib.oidnSetFilterBool(handle, b"cleanAux", True)
        lib.oidnSetFilterInt(handle, b"quality", _QUALITY.get(quality, 6))
        lib.oidnCommitFilter(handle)
        lib.oidnExecuteFilter(handle)
    finally:
        lib.oidnReleaseFilter(handle)
    message = ctypes.c_char_p()
    if lib.oidnGetDeviceError(_device, ctypes.byref(message)) != 0:
        text = message.value.decode(errors="replace") if message.value else ""
        log.warning("OpenImageDenoise: " + text)
        return None
    return buffers[b"output"]


def denoise(color, albedo=None, normal=None, quality='HIGH', prefilter='ACCURATE'):
    """Denoised copy of linear color (h, w, 3 or 4), the image itself when it is not possible.

    With the prefilter 'ACCURATE' the guiding passes are denoised first, with 'NONE' they are
    taken as free of noise and with 'FAST' as noisy.
    """
    with _lock:
        _load()
        if _device is None:
            return color
        guides = {}
        if albedo is not None:
            guides[b"albedo"] = np.clip(albedo[..., :3], 0.0, 1.0)
            # The denoiser takes the normal only together with the albedo.
            if normal is not None:
                guides[b"normal"] = normal[..., :3]
        if prefilter == 'ACCURATE':
            for name, pixels in guides.items():
                filtered = _run({name: pixels}, False, False, quality)
                if filtered is not None:
                    guides[name] = filtered
        output = _run({b"color": color[..., :3], **guides}, True, prefilter != 'FAST', quality)
    if output is None:
        return color
    result = color.copy()
    result[..., :3] = output
    return result
