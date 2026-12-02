# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Baking of values of a shader at the surface (port of ``anari_link_bake`` of material.cpp).

For flattened materials whose base color is computed by nodes a sampler can't express. What can
be linked: the base color of the closures, their emission (for shaders which only emit), or the
factor of the Mix Shader at the surface output. Nothing which depends on the direction of view
is linked, it can't be baked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import log

BAKE_BASE_COLOR = "base_color"
BAKE_EMISSION = "emission"
BAKE_MASK = "mask"

# The mean cosine between the normal and the direction of view of a surface which is seen from
# all sides.
TYPICAL_VIEW_COSINE = 2.0 / 3.0

VIEW_NODES = ("layer_weight", "fresnel")
VECTOR_TYPES = ("color", "vector", "point", "normal")


def find_input(node, ui_name):
    """The linkable input with the UI name, which is what Cycles looks inputs up by."""
    for sock in node.inputs.values():
        if sock.socket.ui_name == ui_name:
            return sock
    return None


def input_link(node, ui_name):
    sock = find_input(node, ui_name)
    return sock.link if sock is not None else None


def input_float(node, ui_name, default):
    """Number of an input which is not linked, as the first channel of its value."""
    sock = find_input(node, ui_name)
    if sock is None or sock.link is not None:
        return default
    if sock.type in ("float", "int", "boolean"):
        return float(sock.value)
    if sock.type in VECTOR_TYPES:
        return float(sock.value[0])
    return default


def _any_output(output, max_depth, predicate, stop=None):
    """Whether the predicate holds for an output within the given number of links.

    Level by level, where C++ recurses along every path: an output counts when the shortest
    path to it is short enough, which is the same.
    """
    level = [output] if output is not None else []
    visited = set(level)
    depth = 0
    while level and depth <= max_depth:
        following = []
        for out in level:
            if stop is not None and stop(out):
                continue
            if predicate(out):
                return True
            for sock in out.parent.inputs.values():
                if sock.link is not None and sock.link not in visited:
                    visited.add(sock.link)
                    following.append(sock.link)
        level = following
        depth += 1
    return False


def _is_view_output(output):
    return output.parent.type.name in VIEW_NODES


def _is_path_output(output):
    name = output.parent.type.name
    if name in ("light_path", "camera_info"):
        return True
    if name == "geometry":
        return output.ui_name in ("Incoming", "Backfacing")
    if name == "texture_coordinate":
        return output.ui_name in ("Camera", "Window", "Reflection")
    return False


def depends_on_fresnel(output):
    """Whether a value is computed from a Fresnel or Layer Weight node: directly, or through the
    math and mix nodes node groups shape the reflectivity with."""
    return _any_output(output, 16, _is_view_output)


def depends_on_view(output):
    """Whether an output depends on the direction the surface is seen from."""
    return _any_output(output, 64, lambda out: _is_view_output(out) or _is_path_output(out))


def depends_on_path(output):
    """Whether an output depends on the path or the camera: what has no value at all where a
    shader is evaluated for baking. Layer Weight and Fresnel nodes are not counted, see
    `_fix_view`."""
    return _any_output(output, 64, _is_path_output, stop=_is_view_output)


def view_value(output, cosine):
    """The value of an output of a Layer Weight or Fresnel node for one direction of view, as in
    `svm_node_layer_weight` and `svm_node_fresnel` for the front side."""
    node = output.parent

    def fresnel(eta):
        g = eta * eta - 1.0 + cosine * cosine
        if g <= 0.0:
            return 1.0
        g = math.sqrt(g)
        a = (g - cosine) / (g + cosine)
        b = (cosine * (g + cosine) - 1.0) / (cosine * (g - cosine) + 1.0)
        return 0.5 * a * a * (1.0 + b * b)

    if node.type.name == "fresnel":
        return fresnel(max(input_float(node, "IOR", 1.5), 1e-5))
    blend = input_float(node, "Blend", 0.5)
    if output.ui_name == "Fresnel":
        return fresnel(1.0 / max(1.0 - blend, 1e-5))
    facing = cosine
    if blend != 0.5:
        blend = min(max(blend, 0.0), 1.0 - 1e-5)
        blend = 2.0 * blend if blend < 0.5 else 0.5 / (1.0 - blend)
        facing = math.pow(facing, blend)
    return 1.0 - facing


@dataclass
class _BakeColor:
    """Color of a closure as a constant or the output of a node."""
    valid: bool = False
    output: object = None
    constant: tuple = (0.0, 0.0, 0.0)


def _input_color(node, ui_name):
    sock = find_input(node, ui_name)
    if sock is None:
        return _BakeColor()
    if sock.link is not None:
        return _BakeColor(True, sock.link)
    return _BakeColor(True, None, tuple(sock.value))


def _connect_color(graph, color, sock):
    if color.output is not None:
        graph.connect(color.output, sock)
    else:
        sock.value = color.constant


def _closure_color(graph, output, emission, depth):
    """The color of the closures behind an output, mixed like the closures are. Nodes are added
    to the graph for the mixes."""
    if output is None or depth > 16:
        return _BakeColor()
    node = output.parent
    name = node.type.name

    if emission:
        if name == "emission":
            # Color times strength.
            color = _input_color(node, "Color")
            strength = find_input(node, "Strength")
            multiply = graph.add("vector_math")
            multiply["math_type"] = "multiply"
            _connect_color(graph, color, find_input(multiply, "Vector1"))
            if strength.link is not None:
                graph.connect(strength.link, find_input(multiply, "Vector2"))
            else:
                find_input(multiply, "Vector2").value = (float(strength.value),) * 3
            return _BakeColor(True, multiply.output("Vector"))
        if name not in ("mix_closure", "add_closure"):
            # A shader which does not emit.
            return _BakeColor()
    else:
        if name in ("principled_bsdf", "metallic_bsdf"):
            return _input_color(node, "Base Color")
        if name in ("emission", "transparent_bsdf", "ray_portal_bsdf", "holdout"):
            # No color of their own: the one of the shader they are combined with.
            return _BakeColor()

    if name in ("mix_closure", "add_closure"):
        link_a = input_link(node, "Closure1")
        link_b = input_link(node, "Closure2")
        a = _closure_color(graph, link_a, emission, depth + 1)
        b = _closure_color(graph, link_b, emission, depth + 1)
        if not a.valid and not b.valid:
            return _BakeColor()
        if name == "add_closure":
            # The sum of two emissions is not supported, one of them is used.
            return a if a.valid else b
        fac = find_input(node, "Fac")
        if emission:
            # A shader without emission mixes in black: the weight of the other one.
            pass
        elif not a.valid or not b.valid:
            return a if a.valid else b
        elif depends_on_view(fac.link):
            # A Fresnel or facing factor: the dielectric of a diffuse and a glossy shader, whose
            # color is the one of the diffuse shader.
            a_is_glossy = link_a.parent.type.name in ("glossy_bsdf", "metallic_bsdf")
            return b if a_is_glossy else a

        mix = graph.add("mix")
        mix["mix_type"] = "mix"
        mix["use_clamp"] = False
        if fac.link is not None:
            graph.connect(fac.link, find_input(mix, "Fac"))
        else:
            find_input(mix, "Fac").value = float(fac.value)
        _connect_color(graph, a, find_input(mix, "Color1"))
        _connect_color(graph, b, find_input(mix, "Color2"))
        return _BakeColor(True, mix.output("Color"))
    return _input_color(node, "Color")


def _fix_view(output):
    """A shader is evaluated for baking without a direction of view, where Layer Weight and
    Fresnel nodes return what they are at grazing angles: the rim color everywhere. The inputs
    they feed behind the baked output get the value for a typical direction of view instead."""
    visited = set()
    stack = [output.parent]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        for sock in node.inputs.values():
            link = sock.link
            if link is None:
                continue
            if not _is_view_output(link):
                stack.append(link.parent)
                continue
            value = view_value(link, TYPICAL_VIEW_COSINE)
            sock.disconnect()
            if sock.type == "float":
                sock.value = value
            elif sock.type in VECTOR_TYPES:
                sock.value = (value, value, value)


def link_bake(shader, mode):
    """Link the color of the closures to the displacement output of a copy of the graph.

    Returns ``(graph, input)``: the values of the input, evaluated with ``svm.evaluate(graph,
    [input], points, images)`` at any point of a mesh, are the baked color (of shape (n, 3), the
    factor in all channels for BAKE_MASK). Returns None when it can't be linked. The internal
    renderer links the color to the displacement output of the shader itself, and only for
    shaders with bump displacement, where the output does not move the mesh.
    """
    graph = shader.graph
    if graph is None or shader.displacement_method != "bump":
        return None
    surface = find_input(graph.output, "Surface")
    if surface is None or surface.link is None or find_input(graph.output, "Displacement") is None:
        return None
    if mode not in (BAKE_BASE_COLOR, BAKE_EMISSION, BAKE_MASK):
        raise ValueError("Unknown mode of baking {!r}".format(mode))
    try:
        return _link_bake(graph, mode)
    except Exception:
        log.exception("The {:s} of \"{!s}\" can't be baked".format(
            mode, getattr(shader, "name", "")))
        return None


def _link_bake(original, mode):
    graph, _mapping = original.copy()
    surface = find_input(graph.output, "Surface")
    displacement = find_input(graph.output, "Displacement")
    if mode == BAKE_MASK:
        mix = surface.link.parent
        fac = find_input(mix, "Fac") if mix.type.name == "mix_closure" else None
        color = _BakeColor(fac is not None, fac.link if fac is not None else None)
    else:
        color = _closure_color(graph, surface.link, mode == BAKE_EMISSION, 0)
    if not color.valid or color.output is None or depends_on_path(color.output):
        return None
    if depends_on_view(color.output):
        _fix_view(color.output)
    displacement.disconnect()
    graph.connect(color.output, displacement)
    if displacement.link is None:
        return None
    return graph, displacement
