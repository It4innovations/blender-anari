# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Compare the RDLA of the materials of a .blend file with the one of the internal renderer.

The internal renderer (Blender built with the ANARI device) writes its text with

    CYCLES_ANARI_GRAPH_FORMAT=rdla CYCLES_ANARI_GRAPH_DUMP=<directory> CYCLES_ANARI_TRACE=1

Then:

    blender --background --factory-startup --disable-autoexec scene.blend
        --python tests/blender_test_rdla.py -- <directory of the dump> [--log <its output>]
        [--write <directory for the text of this writer>]

With the log of the internal renderer the notes are compared too. The exit code is 1 when a
material differs in more than the rounding of its numbers.
"""

import argparse
import os
import re
import sys
import time
import traceback
import types

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anari_render.export import graph_rdla  # noqa: E402
from anari_render.export.slots import AttributeSlots  # noqa: E402
from anari_render.graph import builder, ir, simplify  # noqa: E402

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w.\"])")


def same_numbers(a, b, tolerance=2e-5):
    """Whether two texts only differ in the rounding of numbers."""
    if NUMBER.sub("#", a) != NUMBER.sub("#", b):
        return False
    for x, y in zip(NUMBER.findall(a), NUMBER.findall(b)):
        x, y = float(x), float(y)
        if abs(x - y) > tolerance * max(abs(x), abs(y), 1e-2):
            return False
    return True


def read_notes(filepath):
    notes = {}
    if filepath:
        with open(filepath, encoding="utf-8", errors="replace") as file:
            for line in file:
                match = re.search(r"graph (.*?): (.*)", line.rstrip())
                if match and not re.match(r"exported,|flattened|rejected|text,", match[2]):
                    if not match[1].startswith("material "):
                        found = notes.setdefault(match[1], [])
                        if match[2] not in found:
                            found.append(match[2])
    return notes


def object_prefix(name):
    """As the writer makes it of the name of the shader."""
    return "".join(chr(c) if c < 128 and (chr(c).isalnum() or chr(c) in "_-.") else "_"
                   for c in name.encode())


def shader_name(name, text):
    """Names which only differ in case have the same file on Windows: the last one is in it."""
    match = re.search(r'^\w+\("/blender/([^/]*)/', text, re.MULTILINE)
    if match and match[1] != object_prefix(name):
        for material in bpy.data.materials:
            if (material.name.lower() == name.lower() and
                    object_prefix(material.name) == match[1]):
                return material.name
    return name


def build_shader(name, depsgraph, context):
    shader = types.SimpleNamespace(name=name, pass_id=0, displacement_method="bump")
    if name == "default_surface":
        shader.graph = ir.ShaderGraph()
        bsdf = shader.graph.add("principled_bsdf")
        shader.graph.connect(bsdf.outputs["BSDF"], shader.graph.output.inputs["surface"])
    else:
        material = bpy.data.materials.get(name)
        if material is None:
            return None
        material = material.evaluated_get(depsgraph)
        shader.graph = builder.build_graph(material, "surface", context)
        shader.pass_id = material.pass_index
        shader.displacement_method = {
            'DISPLACEMENT': "true", 'BOTH': "both"}.get(material.displacement_method, "bump")
    simplify.simplify(shader.graph)
    return shader


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    parser.add_argument("--log", default="")
    parser.add_argument("--write", default="")
    args = parser.parse_args(argv)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    context = builder.BuildContext(scene=bpy.context.scene, depsgraph=depsgraph,
                                   view_layer=bpy.context.view_layer)
    expected_notes = read_notes(args.log)
    if args.write:
        os.makedirs(args.write, exist_ok=True)

    counts = {"identical": 0, "rounding": 0, "different": 0, "missing": 0, "error": 0}
    notes_equal = notes_different = 0
    seconds = 0.0
    slowest = (0.0, "")
    for filename in sorted(os.listdir(args.dump)):
        name, extension = os.path.splitext(filename)
        if extension != ".rdla":
            continue
        with open(os.path.join(args.dump, filename), encoding="utf-8", newline="") as file:
            expected = file.read().replace("\r\n", "\n")
        name = shader_name(name, expected)
        result = "error"
        try:
            shader = build_shader(name, depsgraph, context)
            if shader is None:
                result = "missing"
                source = None
            else:
                start = time.perf_counter()
                source = graph_rdla.write(shader, AttributeSlots(4))
                elapsed = time.perf_counter() - start
                seconds += elapsed
                slowest = max(slowest, (elapsed, name))
                text = source.text if source else ""
                if text == expected:
                    result = "identical"
                elif same_numbers(text, expected):
                    result = "rounding"
                else:
                    result = "different"
                if args.write:
                    with open(os.path.join(args.write, filename), "w", encoding="utf-8",
                              newline="") as file:
                        file.write(text)
            if source is not None and args.log:
                if source.notes == expected_notes.get(name, []):
                    notes_equal += 1
                else:
                    notes_different += 1
                    print("NOTES", name, "expected", expected_notes.get(name, []), "got",
                          source.notes)
        except Exception:
            traceback.print_exc()
        counts[result] += 1
        if result != "identical":
            print("MATERIAL {:s}: {:s}".format(name, result))
    print("RESULT", counts, "notes: equal {:d}, different {:d}; {:.3f} s, slowest {:.3f} s "
          "({:s})".format(notes_equal, notes_different, seconds, *slowest))
    sys.exit(1 if counts["different"] or counts["missing"] or counts["error"] else 0)


main()
