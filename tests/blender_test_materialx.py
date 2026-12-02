# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""
Test of export/graph_materialx.py, in Blender:

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        --python tests/blender_test_materialx.py -- \
        [--blend scene.blend | --synthetic] [--outdir <dir>] [--all] [--no-mdl]

Builds the shader graphs of all materials of a file (or of materials made for the test: every
shader node with all of its settings, its inputs constant or linked), exports them and checks
every document: it must pass the validation of MaterialX with the standard libraries, and the
MDL generator of MaterialX must generate code for it (unless --no-mdl). A graph which can't be
exported must give a failure and no document. Without arguments a short test runs, with checks of
particular materials. The counts are printed in a line "RESULT {...}". The .blend files are never
saved.
"""

import argparse
import json
import os
import random
import sys
import time
import traceback
import types

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_modules():
    """Import the exporter without running the registration code of the extension."""
    for name in ("anari_render", "anari_render.export"):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(ROOT, *name.split("."))]
        sys.modules[name] = package
    sys.dont_write_bytecode = True
    import importlib
    return types.SimpleNamespace(
        exporter=importlib.import_module("anari_render.export.graph_materialx"),
        builder=importlib.import_module("anari_render.graph.builder"),
        simplify=importlib.import_module("anari_render.graph.simplify"),
        slots=importlib.import_module("anari_render.export.slots"))


# Materials for the test.

# Settings which are combined with each other, other enumerations keep their default.
SETTINGS = {
    "ShaderNodeMath": ("operation", "use_clamp"),
    "ShaderNodeVectorMath": ("operation",),
    "ShaderNodeBooleanMath": ("operation",),
    "ShaderNodeIntegerMath": ("operation",),
    "ShaderNodeMix": ("data_type", "blend_type", "factor_mode", "clamp_result"),
    "ShaderNodeMixRGB": ("blend_type", "use_clamp"),
    "ShaderNodeMapRange": ("data_type", "interpolation_type", "clamp"),
    "ShaderNodeMapping": ("vector_type",),
    "ShaderNodeVectorRotate": ("rotation_type", "invert"),
    "ShaderNodeVectorTransform": ("vector_type", "convert_from", "convert_to"),
    "ShaderNodeClamp": ("clamp_type",),
    "ShaderNodeSeparateColor": ("mode",),
    "ShaderNodeCombineColor": ("mode",),
    "ShaderNodeNormalMap": ("space", "convention"),
    "ShaderNodeBump": ("invert",),
    "ShaderNodeTexGradient": ("gradient_type",),
    "ShaderNodeTexWave": ("wave_type", "bands_direction", "rings_direction", "wave_profile"),
    "ShaderNodeTexWhiteNoise": ("noise_dimensions",),
    "ShaderNodeTexNoise": ("noise_dimensions",),
    "ShaderNodeTexImage": ("extension", "interpolation", "projection"),
    "ShaderNodeTexEnvironment": ("interpolation",),
    "ShaderNodeBsdfMetallic": ("fresnel_type", "distribution"),
    "ShaderNodeBsdfGlossy": ("distribution",),
    "ShaderNodeBsdfSheen": ("distribution",),
    "ShaderNodeUVMap": ("uv_map",),
    "ShaderNodeTangent": ("direction_type",),
}

# Nodes which only make sense in other trees.
SKIP = {
    "ShaderNode", "ShaderNodeCustomGroup", "ShaderNodeTree", "ShaderNodeGroup",
    "ShaderNodeOutputMaterial", "ShaderNodeOutputWorld", "ShaderNodeOutputLight",
    "ShaderNodeOutputLineStyle", "ShaderNodeOutputAOV", "ShaderNodeUVAlongStroke",
    "ShaderNodeLightIterInternalInput", "ShaderNodeLightIterInternalOutput", "ShaderNodeScript",
}


def setting_values(node, name):
    prop = node.bl_rna.properties[name]
    if prop.type == 'ENUM':
        return [item.identifier for item in prop.enum_items]
    if prop.type == 'BOOLEAN':
        return [False, True]
    return ["", "UVMap", "Other UV"]


def combinations(node, names):
    if not names:
        yield {}
        return
    if names[0] not in node.bl_rna.properties:
        # Not in this version of Blender.
        yield from combinations(node, names[1:])
        return
    for value in setting_values(node, names[0]):
        for rest in combinations(node, names[1:]):
            yield {names[0]: value, **rest}


def test_image(colorspace):
    name = "Test " + colorspace
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.new(name, 4, 4, alpha=True)
        image.colorspace_settings.name = colorspace
    return image


def randomize(node, seed):
    for sockets in (node.inputs, node.outputs):
        for sock in sockets:
            # Not the same generator for all sockets: versions of Blender differ in their sockets.
            rng = random.Random(seed + sock.identifier)
            if sock.type == 'VALUE':
                sock.default_value = round(rng.uniform(0.05, 1.5), 3)
            elif sock.type in {'VECTOR', 'RGBA'}:
                for i in range(len(sock.default_value)):
                    sock.default_value[i] = round(rng.uniform(0.05, 1.5), 3)


def link_inputs(tree, node):
    """Link every input to a node whose value the exporter can't compute when it exports: the
    texture coordinates, the position, an image."""
    sources = {}

    def source(type):
        if type not in sources:
            if type == 'VALUE':
                coordinates = tree.nodes.new("ShaderNodeTexCoord")
                separate = tree.nodes.new("ShaderNodeSeparateXYZ")
                tree.links.new(coordinates.outputs["UV"], separate.inputs[0])
                sources[type] = separate.outputs["X"]
            elif type == 'VECTOR':
                sources[type] = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
            else:
                image = tree.nodes.new("ShaderNodeTexImage")
                image.image = test_image("sRGB")
                sources[type] = image.outputs["Color"]
        return sources[type]

    for sock in node.inputs:
        if not sock.enabled or sock.name == "Weight":
            continue
        if sock.type in {'VALUE', 'VECTOR', 'RGBA'}:
            tree.links.new(source(sock.type), sock)
        elif sock.type == 'SHADER':
            type = "ShaderNodeBsdfDiffuse" if 'a' not in sources else "ShaderNodeBsdfPrincipled"
            sources['a'] = True
            tree.links.new(tree.nodes.new(type).outputs[0], sock)


def make_material(name, idname, settings, output_index, linked, use):
    """Material with one node, returns None if the output is not available."""
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    node = tree.nodes.new(idname)
    for key, value in settings.items():
        try:
            setattr(node, key, value)
        except TypeError:
            # Not possible together with the other settings.
            bpy.data.materials.remove(material)
            return None
    randomize(node, idname)
    if hasattr(node, "image"):
        spaces = ("sRGB", "Non-Color", "Linear Rec.709", "Rec.1886")
        node.image = test_image(spaces[sum(name.encode()) % 4])
    output = node.outputs[output_index]
    if not output.enabled or output.type in {'CUSTOM', 'INT', 'ROTATION'}:
        bpy.data.materials.remove(material)
        return None
    if linked:
        link_inputs(tree, node)

    if output.type == 'SHADER':
        surface = output
        if use != "direct":
            other = tree.nodes.new("ShaderNodeBsdfTransparent" if use == "mix" else
                                   "ShaderNodeEmission")
            mix = tree.nodes.new("ShaderNodeMixShader" if use == "mix" else "ShaderNodeAddShader")
            inputs = [sock for sock in mix.inputs if sock.type == 'SHADER']
            tree.links.new(output, inputs[0])
            tree.links.new(other.outputs[0], inputs[1])
            surface = mix.outputs[0]
        tree.links.new(surface, out.inputs["Surface"])
    elif use == "emission":
        # Links of values to the output become an emission.
        tree.links.new(output, out.inputs["Surface"])
    elif use == "bsdf":
        # The Principled BSDF mixed with another BSDF.
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        mix = tree.nodes.new("ShaderNodeMixShader")
        for identifier in ("Base Color", "Roughness", "Coat Weight", "Normal", "Tangent"):
            tree.links.new(output, bsdf.inputs[identifier])
        tree.links.new(output, mix.inputs[0])
        tree.links.new(bsdf.outputs[0], mix.inputs[1])
        tree.links.new(tree.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], out.inputs["Surface"])
    else:
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        inputs = {'VALUE': "Roughness", 'VECTOR': "Normal", 'RGBA': "Base Color"}
        tree.links.new(output, bsdf.inputs[inputs[output.type]])
        tree.links.new(output, bsdf.inputs["Anisotropic"])
        tree.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return material


def make_special_materials():
    """Trees which are more than one node: groups, muted nodes, names, no output, mixes."""
    group = bpy.data.node_groups.new("Group", 'ShaderNodeTree')
    group.interface.new_socket("In", in_out='INPUT', socket_type='NodeSocketColor')
    group.interface.new_socket("Fac", in_out='INPUT', socket_type='NodeSocketFloat')
    group.interface.new_socket("Out", in_out='OUTPUT', socket_type='NodeSocketColor')
    group.interface.new_socket("Unused", in_out='OUTPUT', socket_type='NodeSocketShader')
    group_in = group.nodes.new("NodeGroupInput")
    group_out = group.nodes.new("NodeGroupOutput")
    hsv = group.nodes.new("ShaderNodeHueSaturation")
    image = group.nodes.new("ShaderNodeTexImage")
    image.image = test_image("sRGB")
    mix = group.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    group.links.new(group_in.outputs["In"], hsv.inputs["Color"])
    group.links.new(group_in.outputs["Fac"], hsv.inputs["Hue"])
    group.links.new(hsv.outputs[0], mix.inputs[6])
    group.links.new(image.outputs["Color"], mix.inputs[7])
    group.links.new(image.outputs["Alpha"], mix.inputs[0])
    group.links.new(mix.outputs[2], group_out.inputs["Out"])

    def new(name):
        material = bpy.data.materials.new("special." + name)
        if material.node_tree is None:
            material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        tree.links.new(bsdf.outputs[0], out.inputs[0])
        return material, tree, bsdf, out

    material, tree, bsdf, out = new("plain")
    yield material

    material, tree, bsdf, out = new("groups")
    first = tree.nodes.new("ShaderNodeGroup")
    first.node_tree = group
    second = tree.nodes.new("ShaderNodeGroup")
    second.node_tree = group
    second.inputs["Fac"].default_value = 0.3
    tree.links.new(first.outputs["Out"], second.inputs["In"])
    reroute = tree.nodes.new("NodeReroute")
    tree.links.new(second.outputs["Out"], reroute.inputs[0])
    tree.links.new(reroute.outputs[0], bsdf.inputs["Base Color"])
    yield material

    material, tree, bsdf, out = new("muted")
    mute = tree.nodes.new("ShaderNodeValToRGB")
    mute.mute = True
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coordinates.outputs["UV"], mute.inputs[0])
    tree.links.new(mute.outputs["Color"], bsdf.inputs["Base Color"])
    link = tree.links.new(coordinates.outputs["UV"], bsdf.inputs["Roughness"])
    link.is_muted = True
    yield material

    material, tree, bsdf, out = new("names")
    for i, name in enumerate(("node", "Café 日本", "1st", "a_001", "a.001", "material",
                              "_x", "n" * 62, "")):
        value = tree.nodes.new("ShaderNodeValue")
        value.name = name
        value.outputs[0].default_value = i
        tree.links.new(value.outputs[0], bsdf.inputs[("Roughness", "Metallic", "IOR", "Alpha",
                                                      "Coat Weight", "Sheen Weight", "Anisotropic",
                                                      "Subsurface Weight",
                                                      "Subsurface Scale")[i]])
    yield material

    material, tree, bsdf, out = new("no output")
    tree.nodes.remove(out)
    yield material

    material, tree, bsdf, out = new("no surface")
    tree.nodes.remove(bsdf)
    yield material

    material, tree, bsdf, out = new("thin film")
    bsdf.inputs["Thin Film Thickness"].default_value = 400.0
    bsdf.inputs["Anisotropic"].default_value = 0.5
    bsdf.inputs["Anisotropic Rotation"].default_value = 0.25
    bsdf.inputs["Thin Wall"].default_value = True
    bsdf.inputs["Emission Strength"].default_value = 2.5
    yield material

    material, tree, bsdf, out = new("shared")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.0, 3.0, 1.0)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.5)
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = test_image("sRGB")
    bump = tree.nodes.new("ShaderNodeBump")
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_image = tree.nodes.new("ShaderNodeTexImage")
    normal_image.image = test_image("Non-Color")
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    emission = tree.nodes.new("ShaderNodeEmission")
    add = tree.nodes.new("ShaderNodeAddShader")
    mix = tree.nodes.new("ShaderNodeMixShader")
    links = tree.links
    links.new(coord.outputs["UV"], mapping.inputs["Vector"])
    links.new(mapping.outputs[0], image.inputs[0])
    links.new(mapping.outputs[0], normal_image.inputs[0])
    links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(image.outputs["Color"], bump.inputs["Height"])
    links.new(normal_image.outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs[0], bump.inputs["Normal"])
    links.new(bump.outputs[0], bsdf.inputs["Normal"])
    links.new(image.outputs["Alpha"], mix.inputs[0])
    links.new(image.outputs["Color"], emission.inputs["Color"])
    links.new(bsdf.outputs[0], add.inputs[0])
    links.new(emission.outputs[0], add.inputs[1])
    links.new(transparent.outputs[0], mix.inputs[1])
    links.new(add.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs[0])
    yield material

    # Two Principled BSDFs mixed with a diffuse one and a glass one, half transparent.
    material, tree, bsdf, out = new("layers")
    other = tree.nodes.new("ShaderNodeBsdfPrincipled")
    other.inputs["Metallic"].default_value = 1.0
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    glass = tree.nodes.new("ShaderNodeBsdfGlass")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(coord.outputs["UV"], separate.inputs[0])
    mixes = [tree.nodes.new("ShaderNodeMixShader") for _ in range(3)]
    tree.links.new(separate.outputs["X"], mixes[0].inputs[0])
    tree.links.new(bsdf.outputs[0], mixes[0].inputs[1])
    tree.links.new(other.outputs[0], mixes[0].inputs[2])
    tree.links.new(separate.outputs["Y"], mixes[1].inputs[0])
    tree.links.new(diffuse.outputs[0], mixes[1].inputs[1])
    tree.links.new(glass.outputs[0], mixes[1].inputs[2])
    mixes[2].inputs[0].default_value = 0.4
    tree.links.new(mixes[0].outputs[0], mixes[2].inputs[1])
    tree.links.new(mixes[1].outputs[0], mixes[2].inputs[2])
    bsdf.inputs["Alpha"].default_value = 0.5
    tree.links.new(mixes[2].outputs[0], out.inputs[0])
    yield material

    # Something which can't be expressed: a Principled BSDF added to another BSDF.
    material, tree, bsdf, out = new("added")
    add = tree.nodes.new("ShaderNodeAddShader")
    tree.links.new(bsdf.outputs[0], add.inputs[0])
    tree.links.new(tree.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], add.inputs[1])
    tree.links.new(add.outputs[0], out.inputs[0])
    yield material

    # A procedural texture of Blender, which MaterialX has no counterpart of.
    material, tree, bsdf, out = new("noise")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    tree.links.new(noise.outputs["Color"], bsdf.inputs["Base Color"])
    yield material

    # A color ramp and a curve, which become piecewise linear functions.
    material, tree, bsdf, out = new("ramp")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    separate = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements.new(0.3).color = (1.0, 0.2, 0.1, 1.0)
    curve = tree.nodes.new("ShaderNodeFloatCurve")
    tree.links.new(coord.outputs["UV"], separate.inputs[0])
    tree.links.new(separate.outputs["X"], ramp.inputs[0])
    tree.links.new(separate.outputs["Y"], curve.inputs["Value"])
    tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    tree.links.new(curve.outputs[0], bsdf.inputs["Roughness"])
    yield material

    # The other interpolations of a color ramp: steps, and a curve of many pieces.
    for interpolation in ('CONSTANT', 'B_SPLINE'):
        material, tree, bsdf, out = new("ramp " + interpolation.lower())
        coord = tree.nodes.new("ShaderNodeTexCoord")
        separate = tree.nodes.new("ShaderNodeSeparateXYZ")
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = interpolation
        for position, color in ((0.2, (0.0, 0.5, 1.0, 0.5)), (0.6, (1.0, 0.2, 0.1, 1.0))):
            ramp.color_ramp.elements.new(position).color = color
        tree.links.new(coord.outputs["UV"], separate.inputs[0])
        tree.links.new(separate.outputs["X"], ramp.inputs[0])
        tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        tree.links.new(ramp.outputs["Alpha"], bsdf.inputs["Alpha"])
        yield material


def make_materials():
    """Materials with every node and all of its settings."""
    materials = list(make_special_materials())
    scratch = bpy.data.materials.new("scratch")
    if scratch.node_tree is None:
        scratch.use_nodes = True
    for idname in sorted(dir(bpy.types)):
        if not idname.startswith("ShaderNode") or idname in SKIP:
            continue
        try:
            node = scratch.node_tree.nodes.new(idname)
        except RuntimeError:
            continue
        variants = list(combinations(node, SETTINGS.get(idname, ())))
        for number, settings in enumerate(variants):
            for output_index, output in enumerate(list(node.outputs)):
                uses = ("direct", "mix", "add") if output.type == 'SHADER' else ("direct", "bsdf")
                if number == 0 and output.type != 'SHADER':
                    uses += ("emission",)
                for linked in (False, True):
                    for use in uses:
                        name = ".".join((
                            idname[10:], "-".join(str(value) for value in settings.values()),
                            str(output_index), use, "linked" if linked else "constant"))
                        material = make_material(
                            name, idname, settings, output_index, linked, use)
                        if material is not None:
                            materials.append(material)
    bpy.data.materials.remove(scratch)
    return materials


# Checks of the documents.

class Checker:
    """Validation with the standard libraries, and code generation for MDL."""

    def __init__(self, use_mdl):
        import MaterialX as mx
        self.mx = mx
        self.root = os.path.dirname(mx.__file__)
        self.libraries = mx.createDocument()
        mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.FileSearchPath(self.root),
                         self.libraries)
        self.generator = None
        if use_mdl:
            from MaterialX import PyMaterialXGenMdl, PyMaterialXGenShader
            self.gen_shader = PyMaterialXGenShader
            self.generator = PyMaterialXGenMdl.MdlShaderGenerator.create()

    def validate(self, text):
        """(valid, message) without and with the libraries."""
        mx = self.mx
        document = mx.createDocument()
        mx.readFromXmlString(document, text)
        valid, message = document.validate()
        if not valid:
            return False, message
        document.importLibrary(self.libraries)
        return document.validate()

    def generate(self, text, material_name):
        """MDL code for the material, (ok, message)."""
        if self.generator is None:
            return True, ""
        mx = self.mx
        document = mx.createDocument()
        mx.readFromXmlString(document, text)
        document.importLibrary(self.libraries)
        context = self.gen_shader.GenContext(self.generator)
        context.registerSourceCodeSearchPath(mx.FileSearchPath(self.root))
        try:
            shader = self.generator.generate("material", document.getNode(material_name), context)
            code = shader.getSourceCode("pixel")
        except Exception as ex:
            return False, str(ex)
        return "export material" in code, ""


def build_shader(modules, material, context):
    graph = modules.builder.build_graph(material, "surface", context)
    modules.simplify.simplify(graph)
    return types.SimpleNamespace(name=material.name, graph=graph, displacement_method="bump")


def safe_filename(name):
    return "".join(c if c.isalnum() or c in " ._-()" else "_" for c in name)


def check(modules, checker, material, context, counts, failures, notes, arguments):
    """Export one material and check what comes out. Returns the GraphSource."""
    exporter = modules.exporter
    shader = build_shader(modules, material, context)
    start = time.perf_counter()
    source = exporter.export(shader, slots=modules.slots.AttributeSlots(4))
    counts["seconds"] += time.perf_counter() - start
    counts["materials"] += 1
    written = exporter.write(shader, slots=modules.slots.AttributeSlots(4))
    if bool(written) == bool(source.failure) or (written and written.text != source.text):
        print("ERROR", material.name, "write() and export() do not agree")
        counts["errors"] += 1
    if source.failure:
        counts["failed"] += 1
        if source.text or source.images or not isinstance(source.failure, str):
            print("ERROR", material.name, "a failure with a document")
            counts["errors"] += 1
        failures[source.failure] = failures.get(source.failure, 0) + 1
        if arguments.all:
            print("FAILURE", material.name, source.failure)
        return source

    counts["exported"] += 1
    counts["images"] += len(source.images)
    counts["notes"] += bool(source.notes)
    for note in source.notes:
        notes[note] = notes.get(note, 0) + 1
    if source.format != "materialx" or source.material_name != "material":
        print("ERROR", material.name, "format or material name", source.format,
              source.material_name)
        counts["errors"] += 1
    for image in source.images:
        node_name = image.parameter.split("/")[0]
        if ('<image name="{:s}"'.format(node_name) not in source.text or
                'value="{:s}"'.format(image.parameter) not in source.text or
                getattr(image.node, "image", None) is None):
            print("ERROR", material.name, "image", image.parameter)
            counts["errors"] += 1
    valid, message = checker.validate(source.text)
    if not valid:
        print("INVALID", material.name, " ".join(message.split()))
        counts["invalid"] += 1
    generated, message = checker.generate(source.text, source.material_name)
    if not generated:
        print("NO MDL", material.name, " ".join(message.split())[:300])
        counts["no_mdl"] += 1
    counts["nodes"] = max(counts["nodes"], source.text.count("\n  <"))
    if arguments.outdir:
        path = os.path.join(arguments.outdir, safe_filename(material.name) + ".mtlx")
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(source.text)
    return source


def new_counts():
    return dict.fromkeys((
        "materials", "exported", "failed", "errors", "invalid", "no_mdl", "images", "notes",
        "nodes", "seconds"), 0)


def summary(counts, failures, notes, arguments):
    limit = None if arguments.all else 25
    for failure, count in sorted(failures.items(), key=lambda item: -item[1])[:limit]:
        print("FAILED {:5d} {:s}".format(count, failure))
    for note, count in sorted(notes.items(), key=lambda item: -item[1])[:limit]:
        print("NOTE   {:5d} {:s}".format(count, note))
    counts["ms_per_material"] = round(counts.pop("seconds") * 1000.0 /
                                      max(counts["materials"], 1), 2)
    counts["most_nodes"] = counts.pop("nodes")
    print("RESULT", json.dumps(counts))
    return not (counts["errors"] or counts["invalid"] or counts["no_mdl"])


def run(modules, materials, arguments):
    checker = Checker(not arguments.no_mdl)
    context = modules.builder.BuildContext(
        scene=bpy.context.scene, depsgraph=bpy.context.evaluated_depsgraph_get(),
        view_layer=bpy.context.view_layer)
    counts = new_counts()
    failures = {}
    notes = {}
    for material in materials:
        try:
            check(modules, checker, material, context, counts, failures, notes, arguments)
        except Exception:
            traceback.print_exc()
            print("ERROR", material.name, "exception")
            counts["errors"] += 1
    return summary(counts, failures, notes, arguments)


def self_test(modules, arguments):
    """The special materials, with what is expected of each."""
    checker = Checker(not arguments.no_mdl)
    context = modules.builder.BuildContext(
        scene=bpy.context.scene, depsgraph=bpy.context.evaluated_depsgraph_get(),
        view_layer=bpy.context.view_layer)
    counts = new_counts()
    failures = {}
    notes = {}
    sources = {}
    for material in make_special_materials():
        sources[material.name[len("special."):]] = check(
            modules, checker, material, context, counts, failures, notes, arguments)

    def expect(condition, *message):
        if not condition:
            print("ERROR", *message)
            counts["errors"] += 1

    for name in ("plain", "groups", "muted", "names", "thin film", "shared", "layers", "ramp",
                 "ramp constant", "ramp b_spline"):
        expect(not sources[name].failure, name, "not exported:", sources[name].failure)
    for name in ("no output", "no surface"):
        expect(sources[name].failure == "no surface shader", name, sources[name].failure)
    expect("added to another BSDF" in sources["added"].failure, "added", sources["added"].failure)
    expect("noise_texture" in sources["noise"].failure, "noise", sources["noise"].failure)
    expect(sources["plain"].text.count("<open_pbr_surface") == 1, "plain: one shader")
    # The two image nodes of the groups are the same, simplifying the graph merges them.
    expect(len(sources["groups"].images) == 1, "groups: one image")
    expect(len(sources["shared"].images) == 2, "shared: two images")
    shared = sources["shared"].text
    for part in ("<bump", "<normalmap", "<unpremult", '"emission_color"', '"geometry_opacity"'):
        expect(part in shared, "shared: no", part)
    layers = sources["layers"].text
    expect(layers.count("<open_pbr_surface") == 2 and "<dielectric_bsdf" in layers,
           "layers: the shaders")
    expect("geometry_thin_walled" in sources["thin film"].text and
           "thin_film_thickness" in sources["thin film"].text, "thin film: inputs")
    expect("<remap" in sources["ramp"].text, "ramp: no pieces")
    return summary(counts, failures, notes, arguments)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", default="")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--outdir", default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--no-mdl", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.outdir:
        os.makedirs(arguments.outdir, exist_ok=True)
    if arguments.blend:
        bpy.ops.wm.open_mainfile(filepath=arguments.blend, load_ui=False, use_scripts=False)
    modules = load_modules()
    if arguments.blend or arguments.synthetic:
        if arguments.synthetic:
            materials = make_materials()
        else:
            materials = [m for m in bpy.data.materials if m.node_tree and not m.is_grease_pencil]
        ok = run(modules, materials, arguments)
    else:
        ok = self_test(modules, arguments)
    if not ok:
        sys.exit(1)


try:
    main()
except SystemExit:
    raise
except BaseException:
    traceback.print_exc()
    sys.exit(1)
