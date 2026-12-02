# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The render engine: final renders, viewport renders, passes and display."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np

from . import denoise, device, log, properties
from .export.scene import AnariScene
from .properties import ENGINE_ID
from .sync.blender import BlenderSync

# Seconds between updates of the image of a final render.
_UPDATE_INTERVAL = 1.0
# Length of a viewport frame which is still interactive, and the smallest resolution.
_INTERACTIVE_SECONDS = 0.1
_MAX_DIVIDER = 8


class Session:
    """Scene data of one render or viewport, with the device, scene and frame it is rendered on.

    The scene data is the one of Blender, whatever the device: with other settings of the device
    it is exported again, not read again.
    """

    def __init__(self, settings, device_id, is_final):
        self.device = None
        self.scene = None
        self.frame = None
        self.key = None
        # Sum of the frames, for devices which don't accumulate samples themselves.
        self.sums = {}
        self.num_summed = 0
        self.sync = BlenderSync(is_final)
        self.open(settings, device_id)

    @staticmethod
    def key_for(settings, device_id):
        """What a device is created from: a session with another key needs another device."""
        return (device_id, settings.device_parameters, settings.material_export,
                settings.use_device_denoiser, device.search_generation())

    def open(self, settings, device_id):
        """Create the device, with an empty scene. The one before is released first: two devices
        don't have to fit into the memory of the GPU."""
        self.close()
        properties.apply_library_search()
        self.key = self.key_for(settings, device_id)
        info = device.find_device(device_id)
        if info is None:
            if device.module_error():
                raise RuntimeError("pynari could not be loaded: " + device.module_error())
            if device_id:
                raise RuntimeError("The device {:s} was not found, set the library search paths in "
                                   "the preferences of the add-on".format(device_id))
            raise RuntimeError("No ANARI device was found")
        self.device = device.AnariDevice(
            info, settings.device_parameters, settings.material_export == 'AUTO',
            settings.use_device_denoiser)
        try:
            self.scene = AnariScene(self.device, self.sync.images)
            self.frame = device.AnariFrame(self.device)
        except Exception:
            self.close()
            raise

    def close(self):
        """Release the device and what is on it. The scene data stays."""
        for obj in (self.frame, self.scene, self.device):
            if obj is None:
                continue
            try:
                if obj is self.frame:
                    obj.discard()
                obj.release()
            except Exception:
                log.exception("release failed")
        self.frame = self.scene = self.device = None
        self.sums = {}
        self.num_summed = 0

    def release(self):
        self.close()

    def channels(self, wanted):
        """The channels of the frame: the wanted ones which the device has."""
        extensions = {"normal": "ANARI_KHR_FRAME_CHANNEL_NORMAL",
                      "albedo": "ANARI_KHR_FRAME_CHANNEL_ALBEDO",
                      "objectId": "ANARI_KHR_FRAME_CHANNEL_OBJECT_ID",
                      "instanceId": "ANARI_KHR_FRAME_CHANNEL_INSTANCE_ID"}
        return {name for name in wanted
                if name not in extensions or self.device.has_extension(extensions[name])}

    def setup_frame(self, window, channels, reset):
        changed = self.scene.update_frame(self.frame.object, window)
        size = (window[4], window[5])
        changed = changed or size != self.frame.size
        self.frame.setup(size, channels, changed, reset)
        if changed or reset:
            self.sums = {}
            self.num_summed = 0

    def accumulate(self):
        """Add the frame to the sum, on devices which don't do it themselves."""
        if self.device.accumulates_samples:
            return
        self.num_summed += 1
        for name in ("color", "normal", "albedo"):
            if name != "color" and name not in self.frame.channels:
                continue
            pixels = self.frame.get(name)
            if pixels is None:
                continue
            if name in self.sums:
                self.sums[name] += pixels
            else:
                self.sums[name] = pixels.astype(np.float64)

    def pixels(self, name):
        """The average of all samples of a channel, None if the device does not have it."""
        if name in self.sums:
            return (self.sums[name] / self.num_summed).astype(np.float32)
        if name != "color" and name not in self.frame.channels:
            return None
        return self.frame.get(name)


def _scene_samples(scene, is_final, view_layer=None):
    settings = getattr(scene, "cycles", None)
    if settings is None:
        samples = 128 if is_final else 32
    else:
        samples = settings.samples if is_final else settings.preview_samples
    if not is_final:
        return samples
    if getattr(settings, "use_sample_subset", False):
        samples = max(min(settings.sample_offset + settings.sample_subset_length, samples) -
                      settings.sample_offset, 1)
    # The view layer can have a number of samples of its own.
    use_layer = getattr(settings, "use_layer_samples", 'USE')
    if view_layer is not None and view_layer.samples and use_layer != 'IGNORE':
        if use_layer == 'USE' or view_layer.samples < samples:
            samples = view_layer.samples
    return samples


def _denoise_settings(settings, is_final):
    """Quality, prefilter and the guiding passes of the denoising settings."""
    prefix = "denoising_" if is_final else "preview_denoising_"
    passes = getattr(settings, prefix + "input_passes",
                     'RGB_ALBEDO_NORMAL' if is_final else 'RGB_ALBEDO')
    channels = {'RGB': (), 'RGB_ALBEDO': ("albedo",)}.get(passes, ("albedo", "normal"))
    return (getattr(settings, prefix + "quality", 'HIGH' if is_final else 'BALANCED'),
            getattr(settings, prefix + "prefilter", 'ACCURATE' if is_final else 'FAST'), channels)


def _exposure(scene):
    settings = getattr(scene, "cycles", None)
    return settings.film_exposure if settings is not None else 1.0


def _render_size(render):
    scale = render.resolution_percentage / 100.0
    return max(int(render.resolution_x * scale), 1), max(int(render.resolution_y * scale), 1)


def _border_rect(render, width, height):
    """The rendered pixels (x0, y0, x1, y1) of a render with a border."""
    x0 = min(max(int(render.border_min_x * width), 0), width - 1)
    y0 = min(max(int(render.border_min_y * height), 0), height - 1)
    x1 = min(max(int(render.border_max_x * width), x0 + 1), width)
    y1 = min(max(int(render.border_max_y * height), y0 + 1), height)
    return x0, y0, x1, y1


def _with_exposure(color, exposure):
    if exposure != 1.0:
        color = color.copy()
        color[..., :3] *= exposure
    return color


class ANARIRenderEngine(bpy.types.RenderEngine):
    bl_idname = ENGINE_ID
    bl_label = "ANARI (pynari)"
    bl_use_eevee_viewport = True
    bl_use_preview = True
    bl_use_exclude_layers = True
    bl_use_spherical_stereo = True
    bl_use_custom_freestyle = True
    # The default is True, which hides the shader editor: the materials are the ones of Blender.
    bl_use_shading_nodes_custom = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.session = None
        self.viewport = None

    def __del__(self):
        session = getattr(self, "session", None)
        viewport = getattr(self, "viewport", None)
        self.viewport = None
        self.session = None
        if viewport is not None:
            viewport.release()
        if session is not None:
            session.release()

    # -----------------------------------------------------------------------------------------
    # Final render.

    def _settings(self, scene):
        settings = scene.anari_render
        device_id = settings.device_id
        if self.is_preview and not device_id:
            # The scene of a material preview has no settings of its own.
            window = bpy.context.window
            if window is not None and window.scene is not None:
                settings = window.scene.anari_render
                device_id = settings.device_id
        return settings, device_id

    def render(self, depsgraph):
        try:
            self._render(depsgraph)
        except Exception as ex:
            log.exception("render failed")
            message = "ANARI: {:s}".format(str(ex))
            # The report reaches scripts, the message the render window.
            self.report({'ERROR'}, message)
            self.error_set(message)
            self._write_empty(depsgraph)
            self._free_session()
        finally:
            # Render > Performance > Persistent Data: Blender keeps the engine, and the engine the
            # device with the scene on it, for the next frame or render.
            if self.is_preview or not depsgraph.scene.render.use_persistent_data:
                self._free_session()

    def _render(self, depsgraph):
        scene = depsgraph.scene
        render = scene.render
        settings, device_id = self._settings(scene)
        width, height = _render_size(render)

        if self.session is None:
            self.update_stats("", "Creating the device")
            self.session = Session(settings, device_id, True)
        elif self.session.device is None or \
                self.session.key != Session.key_for(settings, device_id):
            self.update_stats("", "Creating the device")
            try:
                self.session.open(settings, device_id)
            except Exception:
                self._free_session()
                raise
        session = self.session
        sync = session.sync
        sync.tag_updates(depsgraph)

        views = [""]
        if render.use_multiview:
            views = [view.name for view in render.views
                     if view.use and (render.views_format == 'MULTIVIEW' or
                                      view.name in {"left", "right"})]
        for view in views or [""]:
            if self.test_break():
                break
            if view:
                self.active_view_set(view)
            self.update_stats("", "Synchronizing the scene")
            sync.sync(depsgraph, engine=self, size=(width, height))
            self.update_stats("", "Updating the device")
            session.scene.update(sync.scene)
            self._render_view(depsgraph, session, width, height, view)

    def _write_empty(self, depsgraph):
        """A black image for a render which failed or was canceled before its first sample.

        Blender crashes when it writes a result without passes to an OpenEXR file.
        """
        try:
            render = depsgraph.scene.render
            width, height = _render_size(render)
            if render.use_border and not self.is_preview:
                x0, y0, x1, y1 = _border_rect(render, width, height)
                width, height = x1 - x0, y1 - y0
            self.end_result(self.begin_result(0, 0, width, height,
                                              layer=depsgraph.view_layer.name))
        except Exception:
            log.exception("no empty result")

    def _free_session(self):
        session, self.session = self.session, None
        if session is not None:
            session.release()

    def _render_view(self, depsgraph, session, width, height, view):
        scene = depsgraph.scene
        render = scene.render
        view_layer = depsgraph.view_layer
        x0, y0, x1, y1 = 0, 0, width, height
        if render.use_border and not self.is_preview:
            x0, y0, x1, y1 = _border_rect(render, width, height)
        window = (x0 / width, y0 / height, x1 / width, y1 / height, x1 - x0, y1 - y0)

        settings = getattr(scene, "cycles", None)
        layer_settings = getattr(view_layer, "cycles", None)
        use_denoising = settings is not None and settings.use_denoising and \
            getattr(layer_settings, "use_denoising", True) and not self.is_preview
        store_denoising = getattr(layer_settings, "denoising_store_passes", False)

        wanted = set()
        if view_layer.use_pass_z:
            wanted.add("depth")
        denoise_settings = _denoise_settings(settings, True) if use_denoising else None
        guides = denoise_settings[2] if denoise_settings else ()
        if view_layer.use_pass_normal or store_denoising or "normal" in guides:
            wanted.add("normal")
        if store_denoising or "albedo" in guides:
            wanted.add("albedo")
        if view_layer.use_pass_object_index:
            wanted.add("instanceId")
        if view_layer.use_pass_material_index:
            wanted.add("objectId")
        session.setup_frame(window, session.channels(wanted), True)

        samples = max(_scene_samples(scene, True, view_layer), 1)
        time_limit = getattr(settings, "time_limit", 0.0) if settings is not None else 0.0
        start_time = time.perf_counter()
        last_update = start_time
        rendered = 0
        for sample in range(samples):
            if self.test_break():
                break
            session.frame.start()
            while not session.frame.ready():
                if self.test_break():
                    session.frame.discard()
                    break
                time.sleep(0.002)
            if self.test_break() and rendered:
                break
            session.accumulate()
            rendered += 1
            now = time.perf_counter()
            self.update_progress(rendered / samples)
            self.update_stats("", "Sample {:d}/{:d}".format(rendered, samples))
            if time_limit and now - start_time > time_limit:
                break
            if now - last_update > _UPDATE_INTERVAL and rendered < samples:
                last_update = now
                self._write(session, scene, view_layer, view, (x0, y0, x1, y1), rendered, None,
                            False)
        for message in session.device.drain():
            self.report({'WARNING'}, "ANARI {:s}: {:s}".format(session.device.name, message[:400]))
        if rendered == 0:
            self._write_empty(depsgraph)
            return
        self._write(session, scene, view_layer, view, (x0, y0, x1, y1), rendered,
                    denoise_settings, True)

    def _write(self, session, scene, view_layer, view, rect, samples, denoise_settings, is_last):
        """Write the passes of the frame into the render result."""
        x0, y0, x1, y1 = rect
        color = session.pixels("color")
        if color is None:
            if is_last:
                raise RuntimeError("the device did not return an image")
            return
        exposure = _exposure(scene)
        color = _with_exposure(color, exposure)
        passes = {"Combined": color}
        normal = session.pixels("normal") if is_last else None
        albedo = session.pixels("albedo") if is_last else None
        if denoise_settings is not None:
            quality, prefilter, guides = denoise_settings
            passes["Combined"] = denoise.denoise(
                color, albedo if "albedo" in guides else None,
                normal if "normal" in guides else None, quality, prefilter)
            passes["Noisy Image"] = color
        if is_last:
            if normal is not None:
                passes["Normal"] = normal
                passes["Denoising Normal"] = normal
            if albedo is not None:
                passes["Denoising Albedo"] = albedo
            depth = session.pixels("depth")
            if depth is not None:
                passes["Depth"] = session.scene.depth_to_camera_z(depth)
            for name, channel in (("Object Index", "instanceId"), ("Material Index", "objectId")):
                ids = session.pixels(channel)
                if ids is not None:
                    passes[name] = np.where(ids == 0xffffffff, 0, ids).astype(np.float32)
            passes["Debug Sample Count"] = np.full(color.shape[:2], float(samples),
                                                   dtype=np.float32)

        # The border is the whole result.
        result = self.begin_result(0, 0, x1 - x0, y1 - y0, layer=view_layer.name, view=view)
        try:
            if not result.layers:
                return
            layer = result.layers[0]
            for render_pass in layer.passes:
                pixels = passes.get(render_pass.name)
                if pixels is None:
                    continue
                channels = render_pass.channels
                pixels = pixels.reshape(pixels.shape[0], pixels.shape[1], -1)
                if pixels.shape[2] < channels:
                    full = np.ones(pixels.shape[:2] + (channels,), dtype=np.float32)
                    full[..., :pixels.shape[2]] = pixels
                    pixels = full
                data = np.ascontiguousarray(pixels[..., :channels], dtype=np.float32).reshape(-1)
                render_pass.rect.foreach_set(data)
        finally:
            self.end_result(result, do_merge_results=is_last)

    def update_render_passes(self, scene, layer):
        self.register_pass(scene, layer, "Combined", 4, "RGBA", 'COLOR')
        settings = getattr(layer, "cycles", None)
        if layer.use_pass_z:
            self.register_pass(scene, layer, "Depth", 1, "Z", 'VALUE')
        if layer.use_pass_normal:
            self.register_pass(scene, layer, "Normal", 3, "XYZ", 'VECTOR')
        if layer.use_pass_object_index:
            self.register_pass(scene, layer, "Object Index", 1, "X", 'VALUE')
        if layer.use_pass_material_index:
            self.register_pass(scene, layer, "Material Index", 1, "X", 'VALUE')
        if getattr(settings, "pass_debug_sample_count", False):
            self.register_pass(scene, layer, "Debug Sample Count", 1, "X", 'VALUE')
        # As the passes of Cycles: the image before denoising whenever the layer is denoised.
        cycles = getattr(scene, "cycles", None)
        if getattr(cycles, "use_denoising", False) and getattr(settings, "use_denoising", True):
            self.register_pass(scene, layer, "Noisy Image", 4, "RGBA", 'COLOR')
        if getattr(settings, "denoising_store_passes", False):
            self.register_pass(scene, layer, "Denoising Normal", 3, "XYZ", 'VECTOR')
            self.register_pass(scene, layer, "Denoising Albedo", 3, "RGB", 'COLOR')

    # -----------------------------------------------------------------------------------------
    # Viewport.

    def view_update(self, context, depsgraph):
        if self.viewport is None:
            self.viewport = Viewport()
        try:
            self.viewport.update(self, context, depsgraph)
        except Exception as ex:
            log.exception("viewport update failed")
            self.viewport.fail(str(ex))
        self.tag_redraw()

    def view_draw(self, context, depsgraph):
        if self.viewport is None:
            return
        try:
            self.viewport.draw(self, context, depsgraph)
        except Exception as ex:
            log.exception("viewport render failed")
            self.viewport.fail(str(ex))

    def view_pause(self, context):
        if self.viewport is not None:
            self.viewport.paused = True

    def view_resume(self, context):
        if self.viewport is not None:
            self.viewport.paused = False
        self.tag_redraw()


class Viewport:
    """Progressive render of a 3D viewport.

    Frames are rendered asynchronously by the device: drawing never waits for them, it shows the
    last one and starts the next. While a frame is too slow to be interactive the first one after
    a change has a lower resolution.
    """

    # Last error of any viewport, for tests.
    last_error = ""

    def __init__(self):
        self.session = None
        # `Session.key_for` the settings the session, or the error, is of.
        self.session_key = None
        self.error = ""
        self.paused = False
        self.need_reset = True
        self.camera_state = None
        self.window = None
        self.divider = 1
        # Seconds per megapixel of the last frame.
        self.cost = 0.0
        self.texture = None
        self.texture_rect = (0, 0, 1, 1)
        self.image = None
        self.executor = None
        self.denoising = None
        self.generation = 0
        self.frame_generation = 0

    def release(self):
        session, self.session = self.session, None
        self.texture = None
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None
        if session is not None:
            session.release()

    def fail(self, message):
        self.error = message
        Viewport.last_error = message
        self.release()

    @staticmethod
    def _settings(context, depsgraph):
        from .ui import local_device
        settings = depsgraph.scene.anari_render
        return settings, local_device(context.space_data) or settings.device_id

    def _open(self, context, depsgraph):
        """The session for the settings of the scene, with another device when they changed.

        The engine is not made again for other settings: the scene data of the session stays, and
        only the export to the device is done again.
        """
        settings, device_id = self._settings(context, depsgraph)
        key = Session.key_for(settings, device_id)
        if key == self.session_key:
            # Also after an error: don't try again with every change.
            return
        self.session_key = key
        self.error = ""
        self.cost = 0.0
        try:
            if self.session is None:
                self.session = Session(settings, device_id, False)
            else:
                self.session.open(settings, device_id)
        except Exception as ex:
            # The scene data is kept for the next device.
            log.exception("the device could not be created")
            self.error = str(ex)
            Viewport.last_error = self.error

    def update(self, engine, context, depsgraph):
        if self.session is not None:
            if self.session.frame is not None:
                self.session.frame.discard()
            self.session.sync.tag_updates(depsgraph)
        self._open(context, depsgraph)
        session = self.session
        if session is None or session.device is None:
            return
        session.sync.sync(depsgraph, engine=engine, region=context.region,
                          space=context.space_data, region_data=context.region_data)
        session.scene.update(session.sync.scene)
        self.need_reset = True

    def _border(self, context, scene):
        """The part of the region which is rendered, in [0, 1]."""
        region, space, region_data = context.region, context.space_data, context.region_data
        if region_data.view_perspective == 'CAMERA':
            render = scene.render
            camera = space.camera if space.use_local_camera else scene.camera
            if not render.use_border or camera is None or camera.type != 'CAMERA':
                return 0.0, 0.0, 1.0, 1.0
            # The frame of the camera in the region.
            frame = camera.data.view_frame(scene=scene)
            matrix = region_data.perspective_matrix @ camera.matrix_world.normalized()
            xs, ys = [], []
            for corner in frame:
                point = matrix @ corner.to_4d()
                if point.w <= 0.0:
                    return 0.0, 0.0, 1.0, 1.0
                xs.append(point.x / point.w * 0.5 + 0.5)
                ys.append(point.y / point.w * 0.5 + 0.5)
            left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
            values = (left + (right - left) * render.border_min_x,
                      bottom + (top - bottom) * render.border_min_y,
                      left + (right - left) * render.border_max_x,
                      bottom + (top - bottom) * render.border_max_y)
        elif space.use_render_border:
            values = (space.render_border_min_x, space.render_border_min_y,
                      space.render_border_max_x, space.render_border_max_y)
        else:
            return 0.0, 0.0, 1.0, 1.0
        values = tuple(min(max(value, 0.0), 1.0) for value in values)
        pixel = 2.0 / max(min(region.width, region.height), 1)
        if values[2] - values[0] < pixel or values[3] - values[1] < pixel:
            return 0.0, 0.0, 1.0, 1.0
        return values

    def draw(self, engine, context, depsgraph):
        scene = depsgraph.scene
        region = context.region
        # Settings of the device which changed without an update of the dependency graph.
        if Session.key_for(*self._settings(context, depsgraph)) != self.session_key:
            self.update(engine, context, depsgraph)
        session = self.session
        if session is None or session.device is None:
            if self.error:
                engine.update_stats("ANARI error", self.error[:200])
            return

        # The view.
        session.sync.sync_view(depsgraph, region, context.space_data, context.region_data)
        state = session.sync.scene.camera.state()
        border = self._border(context, scene)
        pixel_size = max(int(engine.get_preview_pixel_size(scene)), 1)
        view = (state, border, region.width, region.height, pixel_size)
        if view != self.camera_state:
            self.camera_state = view
            self.need_reset = True

        if self.need_reset:
            session.frame.discard()
            session.scene.sync_camera(session.sync.scene)
            self.generation += 1
            self.divider = self._start_divider(region, pixel_size)
            self._setup(session, border, region, pixel_size, True, scene)
            self.need_reset = False

        samples = _scene_samples(scene, False)
        finished = False
        if not self.paused:
            frame = session.frame
            if frame.rendering and frame.ready():
                session.accumulate()
                pixels = frame.size[0] * frame.size[1]
                self.cost = frame.render_times[-1] / max(pixels * 1e-6, 1e-6)
                self._fetch(session, scene)
                session.device.drain()
                if self.divider > 1:
                    self.divider = 1
                    self._setup(session, border, region, pixel_size, True, scene)
            finished = self.divider == 1 and samples > 0 and frame.num_samples >= samples
            if not frame.rendering and not finished:
                frame.start()
        self._collect_denoised(scene)
        self._draw_texture(scene, engine)

        count = session.frame.num_samples
        text = "Sample {:d}/{:d}".format(count, samples) if samples else "Sample {:d}".format(count)
        engine.update_stats("ANARI {:s}".format(session.device.name),
                            "Rendering Done" if finished else text)
        if (not finished or self.denoising is not None) and not self.paused:
            engine.tag_redraw()

    def _start_divider(self, region, pixel_size):
        pixels = region.width * region.height / (pixel_size * pixel_size)
        divider = 1
        while divider < _MAX_DIVIDER and \
                self.cost * pixels * 1e-6 / (divider * divider) > _INTERACTIVE_SECONDS:
            divider *= 2
        return divider

    def _setup(self, session, border, region, pixel_size, reset, scene):
        x0 = int(border[0] * region.width)
        y0 = int(border[1] * region.height)
        x1 = max(int(round(border[2] * region.width)), x0 + 1)
        y1 = max(int(round(border[3] * region.height)), y0 + 1)
        step = pixel_size * self.divider
        width = max((x1 - x0) // step, 1)
        height = max((y1 - y0) // step, 1)
        window = (x0 / region.width, y0 / region.height, x1 / region.width, y1 / region.height,
                  width, height)
        self.rect = (x0, y0, x1 - x0, y1 - y0)
        settings = getattr(scene, "cycles", None)
        wanted = set()
        if getattr(settings, "use_preview_denoising", False):
            wanted = set(_denoise_settings(settings, False)[2])
        session.setup_frame(window, session.channels(wanted), reset)

    def _fetch(self, session, scene):
        color = session.pixels("color")
        if color is None:
            return
        color = _with_exposure(color, _exposure(scene))
        settings = getattr(scene, "cycles", None)
        use_denoising = getattr(settings, "use_preview_denoising", False) and self.divider == 1
        if use_denoising and \
                session.frame.num_samples >= getattr(settings, "preview_denoising_start_sample", 1):
            if self.denoising is None:
                if self.executor is None:
                    self.executor = ThreadPoolExecutor(1, "anari_render_denoise")
                quality, prefilter, guides = _denoise_settings(settings, False)
                self.denoising = (self.generation, self.rect, self.executor.submit(
                    denoise.denoise, color, *(session.pixels(name) if name in guides else None
                                              for name in ("albedo", "normal")),
                    quality, prefilter))
            # The noisy image is only shown until the first denoised one is there.
            if self.frame_generation == self.generation:
                return
        self._upload(color, self.rect)

    def _collect_denoised(self, scene):
        if self.denoising is None or not self.denoising[2].done():
            return
        generation, rect, future = self.denoising
        self.denoising = None
        if generation == self.generation and not future.cancelled():
            if future.exception() is None:
                self._upload(future.result(), rect)
                self.frame_generation = generation

    def _upload(self, color, rect):
        import gpu
        height, width = color.shape[:2]
        data = np.ascontiguousarray(color, dtype=np.float32).reshape(-1)
        buffer = gpu.types.Buffer('FLOAT', width * height * 4, data)
        self.texture = gpu.types.GPUTexture((width, height), format='RGBA16F', data=buffer)
        self.texture_rect = rect

    def _draw_texture(self, scene, engine):
        if self.texture is None:
            return
        import gpu
        from gpu_extras.presets import draw_texture_2d
        x, y, width, height = self.texture_rect
        gpu.state.blend_set('ALPHA_PREMULT')
        engine.bind_display_space_shader(scene)
        try:
            draw_texture_2d(self.texture, (x, y), width, height)
        finally:
            engine.unbind_display_space_shader()
            gpu.state.blend_set('NONE')


def register():
    bpy.utils.register_class(ANARIRenderEngine)


def unregister():
    bpy.utils.unregister_class(ANARIRenderEngine)
