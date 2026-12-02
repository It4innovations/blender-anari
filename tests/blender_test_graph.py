# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Test of the conversion of node trees in Blender.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
        --python tests/blender_test_graph.py -- [--demo <directory>] [--dump <directory>]

Builds, simplifies and writes as XML every shader node type Blender has, and all materials, worlds
and lights of the .blend files in a directory. Nothing is saved. With --dump the XML is written to
a directory for every file, to compare it with what the internal renderer writes.
"""

import argparse
import glob
import itertools
import os
import sys
import time
import traceback
import types
import warnings

import bpy

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The subpackages are tested without the extension itself, which registers the engine.
package = types.ModuleType("anari_render")
package.__path__ = [os.path.join(ROOT, "anari_render")]
sys.modules["anari_render"] = package
sys.path.insert(0, ROOT)

from anari_render.export import graph_xml, slots  # noqa: E402
from anari_render.graph import builder, simplify  # noqa: E402

failures = []
counts = {"graphs": 0, "xml": 0, "not exported": 0, "warnings": 0}
reasons = {}


class Shader:
    """What graph_xml needs of sync.shader.Shader."""

    def __init__(self, id, graph):
        self.name = id.name if id is not None else "world"
        self.graph = graph
        self.blender_id = id
        self.displacement_method = "bump"
        cycles = getattr(id, "cycles", None)
        if isinstance(id, bpy.types.Material):
            self.displacement_method = {
                'BUMP': "bump", 'DISPLACEMENT': "true", 'BOTH': "both"}[id.displacement_method]
            self.use_transparent_shadow = id.use_transparent_shadow
            if cycles is not None:
                self.use_bump_map_correction = cycles.use_bump_map_correction
                self.emission_sampling_method = cycles.emission_sampling.lower()
                self.volume_sampling_method = cycles.volume_sampling.lower()
                self.volume_interpolation_method = cycles.volume_interpolation.lower()
                self.volume_step_rate = cycles.volume_step_rate
        elif isinstance(id, bpy.types.World) and cycles is not None:
            self.volume_sampling_method = cycles.volume_sampling.lower()
            self.volume_interpolation_method = cycles.volume_interpolation.lower()
            self.volume_step_rate = cycles.volume_step_size


def fail(name):
    failures.append(name)
    print("FAILED {:s}\n{:s}".format(name, traceback.format_exc()))


def check_links(graph):
    """The links of both sides have to agree, and nothing may be linked to removed nodes."""
    nodes = set(graph.nodes)
    for node in graph.nodes:
        for sock in node.inputs.values():
            if sock.link is not None:
                assert sock in sock.link.links, (node, sock.name)
                assert sock.link.parent in nodes, (node, sock.name)
                assert sock.link.type == sock.type, (node, sock.name)
        for output in node.outputs.values():
            for sock in output.links:
                assert sock.link is output, (node, output.name)
                assert sock.parent in nodes, (node, output.name)
        for name, value in node.values.items():
            type = node.type.input_by_name[name].type
            expected = {"float": float, "int": int, "boolean": bool, "string": str, "enum": str,
                        "color": tuple, "vector": tuple, "point": tuple, "normal": tuple}
            if type in expected:
                assert isinstance(value, expected[type]), (node, name, value)
            if type == "enum":
                assert value in node.type.input_by_name[name].enum, (node, name, value)


def convert(id, kind, label, dump=None, context=None):
    """Build, simplify and export one graph. Returns it, or None if that failed."""
    if context is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        context = builder.BuildContext(
            scene=depsgraph.scene_eval, depsgraph=depsgraph, view_layer=depsgraph.view_layer_eval,
            is_viewport=False)
    counts["graphs"] += 1
    try:
        graph = builder.build_graph(id, kind, context)
        check_links(graph)
        copy, _ = graph.copy()
        # Not simplified, as in the viewport.
        graph_xml.write(Shader(id, copy), slots.AttributeSlots(8), kind == "surface")
        simplify.simplify(graph)
        check_links(graph)
        try:
            source = graph_xml.try_write(Shader(id, graph), slots.AttributeSlots(8),
                                         kind == "surface")
            counts["xml"] += 1
            import xml.etree.ElementTree as ElementTree
            ElementTree.fromstring(source.text)
            if dump is not None:
                name = "{:s}.{:s}.cyclesXml".format(kind, source.graph and Shader(id, graph).name)
                name = "".join("_" if char in '\\/:*?"<>|' else char for char in name)
                with open(os.path.join(dump, name), "w", encoding="utf-8", newline="\n") as file:
                    file.write(source.text)
        except graph_xml.GraphExportError as error:
            counts["not exported"] += 1
            reasons[str(error)] = reasons.get(str(error), 0) + 1
        for message in context.warnings:
            counts["warnings"] += 1
            print("  warning", label, message.encode("ascii", "replace").decode())
        return graph
    except Exception:
        fail(label)
        return None


# Every node type


def link_output(tree, node, socket, target):
    """Link an output to the surface of the output node."""
    tree.links.new(socket, target)


def enum_variants(node):
    """All values of the enums of a node, one property at a time."""
    yield None, None
    for prop in node.bl_rna.properties:
        if prop.type != 'ENUM' or prop.is_readonly or prop.identifier.startswith("bl_"):
            continue
        if prop.identifier in {"warning_propagation", "color_tag", "ui_shortcut"}:
            continue
        for item in prop.enum_items:
            yield prop.identifier, item.identifier


def test_node_types(args):
    names = sorted(name for name in dir(bpy.types)
                   if name.startswith(("ShaderNode", "FunctionNode", "GeometryNode", "Node")))
    tested = 0
    converted = set()
    created = set()
    material = bpy.data.materials.new("Node Test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        material.use_nodes = True
    tree = material.node_tree
    group = bpy.data.node_groups.new("Node Test Group", 'ShaderNodeTree')
    image = bpy.data.images.new("Node Test Image", 8, 8)
    for name in names:
        tree.nodes.clear()
        try:
            node = tree.nodes.new(name)
        except RuntimeError:
            continue
        tested += 1
        created.add(name)
        if args.verbose:
            print(name, flush=True)
        if name == "ShaderNodeGroup":
            node.node_tree = group
        for prop, value in (("image", image), ("object", bpy.data.objects.get("Cube"))):
            if prop in node.bl_rna.properties and value is not None:
                setattr(node, prop, value)
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        for prop, item in enum_variants(node):
            if prop is not None:
                try:
                    setattr(node, prop, item)
                except (TypeError, AttributeError):
                    continue
            # With all outputs mixed together, and all inputs linked to a texture as well.
            for linked in (False, True):
                tree.links.clear()
                for other in list(tree.nodes):
                    if other != node and other != output:
                        tree.nodes.remove(other)
                if not node.outputs:
                    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
                    tree.links.new(diffuse.outputs[0], output.inputs["Surface"])
                for socket in node.outputs:
                    previous = output.inputs["Surface"]
                    source = previous.links[0].from_socket if previous.is_linked else None
                    mix = tree.nodes.new("ShaderNodeMixShader")
                    if source is not None:
                        tree.links.new(source, mix.inputs[1])
                    tree.links.new(socket, mix.inputs[2])
                    tree.links.new(mix.outputs[0], previous)
                if linked:
                    noise = tree.nodes.new("ShaderNodeTexNoise")
                    for socket in node.inputs:
                        if socket.type in {'VALUE', 'INT', 'BOOLEAN', 'VECTOR', 'RGBA'}:
                            tree.links.new(noise.outputs["Color"], socket)
                label = "{:s} {!s}={!s} linked={!s}".format(name, prop, item, linked)
                context = None
                graph = convert(material, "surface", label, None, context)
                if graph is not None and name in builder.NODES:
                    # The plain tree has to work as well.
                    plain = builder.BuildContext()
                    fallback = builder.ir.ShaderGraph()
                    try:
                        builder._TreeConverter(fallback, tree, material, plain).convert()
                        simplify.remove_proxy_nodes(fallback)
                        check_links(fallback)
                        used = simplify.find_dependencies(fallback.output.inputs["surface"])
                        if plain.warnings:
                            raise AssertionError(plain.warnings)
                        if any(node.label for node in used):
                            converted.add(name)
                    except Exception:
                        fail(label + " (plain)")
    missing = sorted(set(builder.NODES) - converted - {"ShaderNodeOutputAOV"})
    # Some nodes exist in 5.2 already, but not for shaders.
    missing = [name for name in missing if name in created]
    if missing:
        failures.append("node types which were not converted: " + ", ".join(missing))
        print("FAILED", failures[-1])
    print("{:d} node types, {:d} of {:d} converters used".format(
        tested, len(converted), len(builder.NODES)))


# Special cases


def test_groups():
    """Nested groups, muted nodes, reroutes: the plain tree gives the same as the inlined one."""
    group = bpy.data.node_groups.new("Inner", 'ShaderNodeTree')
    group.interface.new_socket("Color", in_out='INPUT', socket_type='NodeSocketColor')
    group.interface.new_socket("Fac", in_out='INPUT', socket_type='NodeSocketFloat')
    group.interface.new_socket("Shader", in_out='OUTPUT', socket_type='NodeSocketShader')
    group_in = group.nodes.new("NodeGroupInput")
    group_out = group.nodes.new("NodeGroupOutput")
    gamma = group.nodes.new("ShaderNodeGamma")
    gamma.mute = True
    diffuse = group.nodes.new("ShaderNodeBsdfDiffuse")
    reroute = group.nodes.new("NodeReroute")
    group.links.new(group_in.outputs["Color"], gamma.inputs["Color"])
    group.links.new(gamma.outputs["Color"], reroute.inputs[0])
    group.links.new(reroute.outputs[0], diffuse.inputs["Color"])
    group.links.new(group_in.outputs["Fac"], diffuse.inputs["Roughness"])
    group.links.new(diffuse.outputs["BSDF"], group_out.inputs["Shader"])

    material = bpy.data.materials.new("Groups")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.inputs["Color"].default_value = (0.25, 0.5, 0.75, 1.0)
    checker = tree.nodes.new("ShaderNodeTexChecker")
    tree.links.new(checker.outputs["Fac"], node.inputs["Fac"])
    tree.links.new(node.outputs["Shader"], output.inputs["Surface"])

    for target in ('ALL', 'CYCLES'):
        output.target = target
        graph = convert(material, "surface", "groups " + target)
        try:
            bsdf = graph.output.inputs["surface"].link.parent
            assert bsdf.type.name == "diffuse_bsdf"
            assert bsdf["color"] == (0.25, 0.5, 0.75), bsdf["color"]
            assert bsdf.inputs["roughness"].link.parent.type.name == "checker_texture"
            assert len(graph.nodes) == 5, graph.nodes
        except Exception:
            fail("groups " + target)


def test_without_nodes():
    """World graphs which are not made from a node tree."""
    context = builder.BuildContext(use_scene_world=False, studiolight_path="C:/test.exr")
    graph = convert(bpy.data.worlds[0], "world", "studio light", None, context)
    try:
        assert graph.output.inputs["surface"].link.parent.type.name == "background_shader"
        assert any(node.type.name == "environment_texture" and node.image.filepath
                   for node in graph.nodes)
    except Exception:
        fail("studio light")
    graph = convert(None, "world", "no world")
    try:
        assert graph.output.inputs["surface"].link is None
    except Exception:
        fail("no world")


def test_view_layer_attribute():
    material = bpy.data.materials.new("View Layer")
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = 'VIEW_LAYER'
    attribute.attribute_name = "render.fps"
    tree.links.new(attribute.outputs["Fac"], emission.inputs["Strength"])
    tree.links.new(emission.outputs[0], output.inputs[0])
    graph = convert(material, "surface", "view layer attribute")
    try:
        node = graph.output.inputs["surface"].link.parent
        assert node["strength"] == float(bpy.context.scene.render.fps), node["strength"]
    except Exception:
        fail("view layer attribute")
    test_find_view_layer_attribute()


def test_find_view_layer_attribute():
    """The values are the ones Cycles renders for the attribute (a world of the attribute)."""
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    world = scene.world
    holders = {"layer": view_layer, "scene": scene, "world": world}
    cases = (
        # Custom properties, the view layer first, then the scene, then the world.
        ("p", {}, (0.0, 0.0, 0.0, 0.0)),
        ("p", {"layer": 0.25}, (0.25, 0.25, 0.25, 1.0)),
        ("p", {"layer": 3}, (3.0, 3.0, 3.0, 1.0)),
        ("p", {"layer": True}, (1.0, 1.0, 1.0, 1.0)),
        ("p", {"layer": [0.5]}, (0.5, 0.0, 0.0, 1.0)),
        ("p", {"layer": [0.5, 0.25]}, (0.5, 0.25, 0.0, 1.0)),
        ("p", {"layer": [1, 2, 3, 4]}, (1.0, 2.0, 3.0, 4.0)),
        ("p", {"layer": [], "scene": 0.5}, (0.0, 0.0, 0.0, 1.0)),
        ("p", {"layer": [1.0] * 5, "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"layer": "text", "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"layer": {"a": 1.0}, "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"layer": [True, False], "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"layer": [[1.0, 2.0]], "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"layer": 0.25, "scene": 0.5}, (0.25, 0.25, 0.25, 1.0)),
        ("p", {"scene": 0.5, "world": 0.75}, (0.5, 0.5, 0.5, 1.0)),
        ("p", {"world": [0.1, 0.2, 0.3, 0.4]}, (0.1, 0.2, 0.3, 0.4)),
        ('["p"]', {"scene": [0.5, 0.25]}, (0.5, 0.25, 0.0, 1.0)),
        ('["p"][1]', {"scene": [0.5, 0.25]}, (0.0, 0.0, 0.0, 0.0)),
        # RNA paths. A custom property hides the built-in one, also when it can't be used.
        ("render.fps", {}, (float(scene.render.fps),) * 3 + (1.0,)),
        ("samples", {}, (float(view_layer.samples),) * 3 + (1.0,)),
        ("samples", {"layer": 0.25}, (0.25, 0.25, 0.25, 1.0)),
        ("samples", {"layer": "text", "scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("cursor.location", {}, tuple(scene.cursor.location) + (1.0,)),
        ("cursor.location[1]", {"world": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("cursor.matrix", {}, (0.0, 0.0, 0.0, 0.0)),
        ("tool_settings.mesh_select_mode", {}, (0.0, 0.0, 0.0, 0.0)),
        ("render.engine", {}, (0.0, 0.0, 0.0, 0.0)),
        ("world", {}, (0.0, 0.0, 0.0, 0.0)),
        ("name", {"scene": 0.5}, (0.5, 0.5, 0.5, 1.0)),
        ("render..fps", {}, (0.0, 0.0, 0.0, 0.0)),
        ("", {}, (0.0, 0.0, 0.0, 0.0)),
    )
    for name, values, expected in cases:
        # The custom property of a path in brackets is "p".
        key = "p" if name.startswith("[") else name
        try:
            for holder, value in values.items():
                holders[holder][key] = value
            result = builder.find_view_layer_attribute(scene, view_layer, name)
            assert len(result) == 4, result
            assert all(abs(a - b) < 1e-6 for a, b in zip(result, expected)), (result, expected)
        except Exception:
            fail("find view layer attribute {!r} {!r}".format(name, values))
        finally:
            for holder in holders.values():
                if key in holder.keys():
                    del holder[key]
    # Without a world.
    try:
        scene.world = None
        view_layer["p"] = 0.5
        assert builder.find_view_layer_attribute(scene, None, "p") == (0.0, 0.0, 0.0, 0.0)
        assert builder.find_view_layer_attribute(scene, view_layer, "p") == (0.5, 0.5, 0.5, 1.0)
    except Exception:
        fail("find view layer attribute without a world")
    finally:
        scene.world = world
        del view_layer["p"]


def test_menu_to_shader():
    """Blender 5.2 does not return from inlining this tree."""
    material = bpy.data.materials.new("Menu")
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    group = bpy.data.node_groups.new("Menu Group", 'ShaderNodeTree')
    group.interface.new_socket("Shader", in_out='OUTPUT', socket_type='NodeSocketShader')
    menu = group.nodes.new("FunctionNodeInputMenu")
    reroute = group.nodes.new("NodeReroute")
    group.links.new(menu.outputs[0], reroute.inputs[0])
    group.links.new(reroute.outputs[0], group.nodes.new("NodeGroupOutput").inputs[0])
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    tree.links.new(node.outputs[0], output.inputs[0])
    try:
        graph = convert(material, "surface", "menu to shader")
        assert graph.output.inputs["surface"].link is None
        assert not builder._can_inline(tree)
        # A menu linked to another type than a shader is refused as well.
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        tree.nodes.remove(node)
        assert builder._can_inline(tree)
        tree.links.new(tree.nodes.new("FunctionNodeInputMenu").outputs[0],
                       diffuse.inputs["Roughness"])
        assert not builder._can_inline(tree)
        # A group in itself does not end in an endless loop.
        tree.links.clear()
        nested = bpy.data.node_groups.new("Nested", 'ShaderNodeTree')
        for parent in (tree, tree, nested):
            parent.nodes.new("ShaderNodeGroup").node_tree = nested
        assert builder._can_inline(tree)
    except Exception:
        fail("menu to shader")


def test_image_frames():
    try:
        path = builder._sequence_path(os.path.join("a12", "b7_0001.png"), 42)
        assert path == os.path.join("a12", "b7_0042.png"), path
    except Exception:
        fail("image frames")

    # The settings as the manual describes them.
    frame = builder.image_user_frame
    user = builder.ImageUser
    try:
        assert frame(user(frame_duration=0, frame_start=1, frame_offset=5), 3) == 0
        assert [frame(user(frame_duration=3, frame_start=10), f) for f in range(8, 15)] == \
            [0, 0, 1, 2, 3, 3, 3]
        assert [frame(user(frame_duration=3, frame_start=10, frame_offset=4), f)
                for f in range(9, 14)] == [4, 5, 6, 7, 7]
        assert [frame(user(frame_duration=3, frame_start=10, use_cyclic=True), f)
                for f in range(5, 15)] == [2, 3, 1, 2, 3, 1, 2, 3, 1, 2]
        assert frame(user(frame_duration=4, frame_start=-2, frame_offset=-3), 0) == 0
    except Exception:
        fail("image frames, settings")

    # The frame Blender shows: the one of the image user of the evaluated material, after a
    # change of the frame of the scene.
    scene = bpy.context.scene
    image = bpy.data.images.new("Sequence", 4, 4)
    material = bpy.data.materials.new("Sequence")
    mesh = bpy.data.meshes.new("Sequence")
    object = bpy.data.objects.new("Sequence", mesh)
    previous = scene.frame_current
    try:
        image.source = 'SEQUENCE'
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        image_user = node.image_user
        image_user.use_auto_refresh = True
        mesh.materials.append(material)
        scene.collection.objects.link(object)
        checked = 0
        for duration, start, offset, cyclic in itertools.product(
                (0, 1, 3), (1, -2, 4), (0, 2, -3), (False, True)):
            image_user.frame_duration = duration
            image_user.frame_start = start
            image_user.frame_offset = offset
            image_user.use_cyclic = cyclic
            for current in range(-6, 12):
                scene.frame_set(current)
                depsgraph = bpy.context.evaluated_depsgraph_get()
                evaluated = material.evaluated_get(depsgraph).node_tree.nodes[node.name]
                expected = evaluated.image_user.frame_current
                result = frame(builder._image_user(image_user), current)
                assert result == expected, (duration, start, offset, cyclic, current, result,
                                            expected)
                checked += 1
        # The image user really follows the frame.
        assert expected != 0, expected
        print("image frames: {:d} frames like Blender".format(checked))
    except Exception:
        fail("image frames, Blender")
    finally:
        scene.frame_set(previous)
        bpy.data.objects.remove(object)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(material)
        bpy.data.images.remove(image)


def test_output_node():
    """The output node is the one Blender picks for Cycles, in all kinds of trees."""
    light = bpy.data.lights.new("Outputs", 'POINT')
    if "use_nodes" in light.bl_rna.properties:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            light.use_nodes = True
    trees = (bpy.data.materials.new("Outputs").node_tree,
             bpy.data.node_groups.new("Outputs", 'ShaderNodeTree'),
             bpy.data.worlds.new("Outputs").node_tree)
    if light.node_tree is not None:
        trees += (light.node_tree,)
    types = ("ShaderNodeOutputMaterial", "ShaderNodeOutputWorld", "ShaderNodeOutputLight")
    checked = 0
    for tree in trees:
        label = "output node " + tree.bl_rna.identifier + " " + repr(tree.id_data.name)
        try:
            tree.nodes.clear()
            assert builder._find_output_node(tree) is None
            # Only nodes which are no material, world or light output.
            tree.nodes.new("ShaderNodeOutputAOV")
            tree.nodes.new("NodeGroupOutput")
            tree.nodes.new("ShaderNodeEmission")
            assert builder._find_output_node(tree) is None
            # Targets and the active node of three outputs, of the same type and mixed.
            for node_types in ((types[0],) * 3, types, types[::-1]):
                for targets in itertools.product(('ALL', 'CYCLES', 'EEVEE'), repeat=3):
                    for active in range(4):
                        tree.nodes.clear()
                        nodes = [tree.nodes.new(type) for type in node_types]
                        for node, target in zip(nodes, targets):
                            node.target = target
                        if active < 3:
                            nodes[active].is_active_output = True
                        expected = tree.get_output_node('CYCLES')
                        result = builder._find_output_node(tree)
                        assert result == expected, (node_types, targets, active, result,
                                                    expected)
                        checked += 1
            # A node for Cycles wins over the active one for all renderers.
            tree.nodes.clear()
            first, second = (tree.nodes.new(types[0]) for _ in range(2))
            first.is_active_output = True
            second.target = 'CYCLES'
            assert builder._find_output_node(tree) == second
            second.target = 'EEVEE'
            assert builder._find_output_node(tree) == first
            first.target = 'EEVEE'
            assert builder._find_output_node(tree) is None
        except Exception:
            fail(label)
    print("output node: {:d} trees like Blender".format(checked))


# Files


def test_file(path, dump):
    start = time.time()
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    directory = None
    if dump is not None:
        directory = os.path.join(dump, os.path.splitext(os.path.basename(path))[0])
        os.makedirs(directory, exist_ok=True)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    load_time = time.time() - start
    start = time.time()
    number = 0
    for kind, collection in (("surface", bpy.data.materials), ("world", bpy.data.worlds),
                             ("light", bpy.data.lights)):
        for id in collection:
            if getattr(id, "is_grease_pencil", False):
                continue
            number += 1
            convert(id.evaluated_get(depsgraph), kind, "{:s}: {:s} {:s}".format(
                os.path.basename(path), kind, id.name), directory)
    print("{:s}: {:d} graphs in {:.2f} s, loaded in {:.1f} s".format(
        os.path.basename(path), number, time.time() - start, load_time))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", default="F:/work/anari/external/demo")
    parser.add_argument("--dump")
    parser.add_argument("--skip-nodes", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_nodes:
        test_node_types(args)
        test_groups()
        test_without_nodes()
        test_view_layer_attribute()
        test_menu_to_shader()
        test_image_frames()
        test_output_node()
        print("node types:", counts)
    for path in sorted(glob.glob(os.path.join(args.demo, "**", "*.blend"), recursive=True)):
        try:
            test_file(path, args.dump)
        except Exception:
            fail(path)

    print(bpy.app.version_string, counts, "not exported:", reasons)
    print("failures: {:d}".format(len(failures)))
    for name in failures[:50]:
        print("   ", name.encode("ascii", "replace").decode())
    if failures:
        sys.exit(1)


main()
