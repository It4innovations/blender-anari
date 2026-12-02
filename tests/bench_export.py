# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""
Where the time of loading a scene goes: synchronization, export, first frames, an update without
changes and a change of the device. Usage:

    blender --background --factory-startup --disable-autoexec -noaudio \
        --python tests/bench_export.py -- --blend scene.blend --library barney \
        --library-path <dir with the ANARI libraries> [--library helide ...] [--profile 30]

Every library after the first one is a change of the device in the same session. For every step
a line starting with "BENCH" is printed with the seconds as JSON.
"""

import argparse
import cProfile
import io
import json
import pstats
import sys
import time

import bpy

PACKAGE = "bl_ext.user_default.anari_render"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--blend", default="", help="File to load, default: the startup scene")
    parser.add_argument("--library", action="append", default=[],
                        help="ANARI library, can be given multiple times: the later ones are "
                             "changes of the device")
    parser.add_argument("--library-path", action="append", default=[])
    parser.add_argument("--device-parameters", action="append", default=[],
                        help="Device parameters of the library with the same position")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--profile", type=int, default=0,
                        help="Print this many of the most expensive functions of every step")
    parser.add_argument("--final", action="store_true", help="Synchronize as a final render")
    return parser.parse_args(argv)


class Steps:
    def __init__(self, profile):
        self.profile = profile
        self.results = {}

    def run(self, name, function, *args):
        profiler = cProfile.Profile() if self.profile else None
        start = time.perf_counter()
        if profiler is not None:
            result = profiler.runcall(function, *args)
        else:
            result = function(*args)
        seconds = time.perf_counter() - start
        self.results[name] = round(seconds, 3)
        print("BENCH {:s}: {:.3f} s".format(name, seconds), flush=True)
        if profiler is not None and seconds > 0.05:
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(
                self.profile)
            print(stream.getvalue(), flush=True)
        return result


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_arguments(argv)
    if args.blend:
        bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False, use_scripts=False)

    import addon_utils
    import importlib
    addon_utils.enable("cycles", default_set=True)
    addon_utils.enable(PACKAGE, default_set=True)
    bpy.context.preferences.addons[PACKAGE].preferences.library_search_paths = ";".join(
        args.library_path)
    device = importlib.import_module(PACKAGE + ".device")
    engine = importlib.import_module(PACKAGE + ".engine")
    properties = importlib.import_module(PACKAGE + ".properties")

    scene = bpy.context.scene
    render = scene.render
    aspect = render.resolution_y / max(render.resolution_x, 1)
    size = (args.width, max(int(round(args.width * aspect)), 1))
    window = (0.0, 0.0, 1.0, 1.0, size[0], size[1])
    settings = scene.anari_render
    steps = Steps(args.profile)
    depsgraph = steps.run("depsgraph", bpy.context.evaluated_depsgraph_get)

    session = None
    for number, library in enumerate(args.library or ["helide"]):
        info = next((info for info in properties.available_devices()
                     if info.library.split(",")[0] == library), None)
        if info is None:
            print("ANARI library \"{:s}\" not found".format(library))
            sys.exit(1)
        settings.device_parameters = (args.device_parameters[number]
                                      if number < len(args.device_parameters) else "")
        prefix = "{:d} {:s} ".format(number, library)

        def create(previous):
            # As the viewport does it: another device keeps the scene data of the session.
            if previous is None:
                return engine.Session(settings, info.id, args.final)
            previous.open(settings, info.id)
            return previous

        session = steps.run(prefix + "session", create, session)

        def synchronize():
            session.sync.tag_updates(depsgraph)
            session.sync.sync(depsgraph, size=size)

        def export():
            session.scene.update(session.sync.scene)

        def frame():
            session.setup_frame(window, session.channels(set()), False)
            session.frame.render()

        steps.run(prefix + "sync", synchronize)
        steps.run(prefix + "export", export)
        for index in range(args.frames):
            steps.run(prefix + "frame {:d}".format(index), frame)
        # Nothing changed: what an update costs by itself.
        steps.run(prefix + "sync again", synchronize)
        steps.run(prefix + "export again", export)
        steps.run(prefix + "frame again", frame)

        # One object moved: what the export of a change of the viewport costs.
        def move():
            for obj in session.sync.scene.objects:
                if obj.geometry.kind == "mesh" and obj.count == 1:
                    obj.tfms = obj.tfms.copy()
                    obj.tfms[:, 2, 3] += 0.01
                    obj._state = None
                    obj._bounds = False
                    break
            # As a synchronization: other objects are another list.
            session.sync.scene.objects = list(session.sync.scene.objects)

        move()
        steps.run(prefix + "export moved", export)
        steps.run(prefix + "frame moved", frame)
        session.device.drain()

    steps.run("release", session.release)
    print("RESULT " + json.dumps(steps.results))


if __name__ == "__main__":
    main()
