# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Simplification of shader graphs, port of ``ShaderGraph::simplify``.

``simplify(graph)`` does what the internal renderer does before a graph is exported or compiled.
The steps are functions of their own: ``expand``, ``default_inputs``, ``constant_fold``,
``simplify_settings``, ``deduplicate_nodes``, ``optimize_volume_output``, ``clean`` and
``refine_bump_nodes``. ``remove_proxy_nodes`` is already called by the builder.
``bump_from_displacement`` is only done by ``ShaderGraph::finalize``, for graphs which are
evaluated.
"""

from __future__ import annotations

import logging
import math
from collections import deque

import numpy as np

from . import fold_math
from .ir import (DEFAULT_LINK_MASK, LINK_INCOMING, LINK_NORMAL, LINK_POSITION, LINK_TANGENT,
                 LINK_TEXTURE_GENERATED, LINK_TEXTURE_INCOMING, LINK_TEXTURE_NORMAL,
                 LINK_TEXTURE_UV, OSL_INTERNAL, ShaderOutput)

log = logging.getLogger(__name__)

CLOSURE_WEIGHT_CUTOFF = float(np.float32(1e-5))

FLOAT3_TYPES = frozenset(("color", "vector", "point", "normal"))

ZERO3 = (0.0, 0.0, 0.0)
ONE3 = (1.0, 1.0, 1.0)

M_PI_F = float(np.float32(math.pi))
M_2PI_F = float(np.float32(2.0 * math.pi))
M_PI_2_F = float(np.float32(0.5 * math.pi))


def simplify(graph):
    """Simplify the graph in place, only once. Returns the graph."""
    if not graph.simplified:
        expand(graph)
        default_inputs(graph)
        clean(graph)
        refine_bump_nodes(graph)
        graph.simplified = True
    return graph


# Helpers


def _linked(node):
    return any(sock.link is not None for sock in node.inputs.values())


def _first(sockets):
    return next(iter(sockets.values()), None)


def find_dependencies(sock):
    """All nodes the input depends on directly and indirectly, in the order of their id."""
    result = set()
    stack = [sock.link.parent] if sock.link is not None else []
    while stack:
        node = stack.pop()
        if node not in result:
            result.add(node)
            stack.extend(other.link.parent for other in node.inputs.values()
                         if other.link is not None)
    return sorted(result, key=lambda node: node.id)


def equals_value(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def has_default_value(node, socket):
    """The value of the input is the default of its type."""
    return equals_value(node.values[socket.name], socket.default)


def copy_nodes(graph, nodes):
    """Copy a set of nodes, and the links between them.

    The assumption is made that all nodes that inputs are linked to are in the set too. Returns a
    map from the nodes to the copies.
    """
    mapping = {}
    for node in nodes:
        copy = graph.add(node.type.name, node.name)
        copy.values = dict(node.values)
        copy.image = node.image
        copy.label = node.label
        copy.bump = node.bump
        copy.from_auto_conversion = node.from_auto_conversion
        for name, sock in node.outputs.items():
            if name not in copy.outputs:
                # Outputs of raycast nodes which are not part of the type.
                copy.outputs[name] = ShaderOutput(sock.socket, copy)
        mapping[node] = copy
    for node in nodes:
        for name, sock in node.inputs.items():
            if sock.link is not None:
                graph.connect(mapping[sock.link.parent].outputs[sock.link.name],
                              mapping[node].inputs[name])
    return mapping


# Proxy nodes


def remove_proxy_nodes(graph):
    """Remove proxy nodes.

    These only exist temporarily when exporting groups, and we must remove them early so that
    attributes and default links do not see them.
    """
    removed = set()

    for node in graph.nodes:
        if not node.is_a("proxy"):
            continue
        sock_in = _first(node.inputs)
        sock_out = _first(node.outputs)

        # Bypass the proxy node.
        if sock_in.link is not None:
            source = sock_in.link
            sock_in.disconnect()
            graph.relink_output(sock_out, source)
        else:
            for to in list(sock_out.links):
                # Remove any auto-convert nodes too if they lead to sockets with an automatically
                # set default value.
                to_node = to.parent
                if to_node.is_a("autoconvert"):
                    all_links_removed = True
                    for autoin in list(_first(to_node.outputs).links):
                        if autoin.socket.flags & DEFAULT_LINK_MASK:
                            autoin.disconnect()
                        else:
                            all_links_removed = False
                    if all_links_removed:
                        removed.add(to_node)

                to.disconnect()

                # Transfer the default input value to the target socket.
                if to.type != "closure":
                    to.value = sock_in.value
        removed.add(node)

    if removed:
        graph.nodes = [node for node in graph.nodes if node not in removed]


# Expansion


def _expand_clamp(graph, result, clamp_type):
    clamp = graph.add("clamp")
    clamp["clamp_type"] = clamp_type
    graph.relink_output(result, clamp.outputs["result"])
    graph.connect(result, clamp.inputs["value"])
    return clamp


def _expand_map_range(graph, node):
    if not node["clamp"] or not node.outputs["result"].links:
        return
    clamp = _expand_clamp(graph, node.outputs["result"], "range")
    for name, target in (("to_min", "min"), ("to_max", "max")):
        if node.inputs[name].link is not None:
            graph.connect(node.inputs[name].link, clamp.inputs[target])
        else:
            clamp[target] = node[name]


def _expand_math(graph, node):
    if not node["use_clamp"] or not node.outputs["value"].links:
        return
    clamp = _expand_clamp(graph, node.outputs["value"], "minmax")
    clamp["min"] = 0.0
    clamp["max"] = 1.0


def _expand_volume_info(graph, node):
    for name, output in (("color", "color"), ("density", "fac"), ("flame", "fac"),
                         ("temperature", "fac")):
        if node.outputs[name].links:
            attr = graph.add("attribute")
            attr["attribute"] = name
            graph.relink_output(node.outputs[name], attr.outputs[output])


_EXPAND = {
    "map_range": _expand_map_range,
    "math": _expand_math,
    "volume_info": _expand_volume_info,
}


def expand(graph):
    """Call expand on all nodes, to generate additional nodes."""
    # The list grows, newly generated nodes are expanded too.
    for node in graph.nodes:
        function = _EXPAND.get(node.type.name)
        if function is not None:
            function(graph, node)


# Default inputs


def default_inputs(graph, do_osl=False):
    """Link unlinked inputs to the texture coordinates or geometry they stand for."""
    geom = texco = normal_transform = None

    def geometry(name):
        nonlocal geom
        if geom is None:
            geom = graph.add("geometry")
        return geom.outputs[name]

    def texture_coordinate(name):
        nonlocal texco
        if texco is None:
            texco = graph.add("texture_coordinate")
        return texco.outputs[name]

    # The list grows, also the nodes which are added are visited.
    for node in graph.nodes:
        for sock in node.inputs.values():
            flags = sock.socket.flags
            if sock.link is not None or not flags & DEFAULT_LINK_MASK:
                continue
            if flags & OSL_INTERNAL and not do_osl:
                continue
            if flags & LINK_TEXTURE_GENERATED:
                graph.connect(texture_coordinate("generated"), sock)
            if flags & LINK_TEXTURE_NORMAL:
                graph.connect(texture_coordinate("normal"), sock)
            elif flags & LINK_TEXTURE_UV:
                graph.connect(texture_coordinate("UV"), sock)
            elif flags & LINK_TEXTURE_INCOMING:
                incoming = geometry("incoming")
                if normal_transform is None:
                    normal_transform = graph.add("vector_transform")
                    normal_transform["transform_type"] = "normal"
                    normal_transform["convert_from"] = "world"
                    normal_transform["convert_to"] = "object"
                    graph.connect(incoming, normal_transform.inputs["vector"])
                graph.connect(normal_transform.outputs["vector"], sock)
            elif flags & LINK_INCOMING:
                graph.connect(geometry("incoming"), sock)
            elif flags & LINK_NORMAL:
                graph.connect(geometry("normal"), sock)
            elif flags & LINK_POSITION:
                graph.connect(geometry("position"), sock)
            elif flags & LINK_TANGENT:
                graph.connect(geometry("tangent"), sock)


# Constant folding


class ConstantFolder:
    """Folding of one output of a node, port of ``ccl::ConstantFolder``."""

    def __init__(self, graph, node, output):
        self.graph = graph
        self.node = node
        self.output = output

    def all_inputs_constant(self):
        return not _linked(self.node)

    def make_constant(self, value):
        """Set the value of everything linked to the output, and remove the links."""
        if isinstance(value, np.ndarray):
            value = tuple(float(v) for v in value.astype(np.float32))
        elif isinstance(value, (float, np.floating)):
            value = float(np.float32(value))
        elif isinstance(value, np.integer):
            value = int(value)
        for sock in self.output.links:
            sock.value = value
            sock.constant_folded_in = True
        self.output.disconnect()

    def make_constant_clamp(self, value, clamp):
        if clamp:
            value = fold_math.saturate(np.array(value, np.float32))
            value = value if value.ndim else float(value)
        self.make_constant(value)

    def make_zero(self):
        self.make_constant(0.0 if self.output.type == "float" else ZERO3)

    def make_one(self):
        self.make_constant(1.0 if self.output.type == "float" else ONE3)

    def bypass(self, new_output):
        """Link everything which is linked to the output to the new output instead."""
        links = list(self.output.links)
        self.output.disconnect()
        for sock in links:
            self.graph.connect(new_output, sock)

    def discard(self):
        self.output.disconnect()

    def bypass_or_discard(self, sock):
        if sock.link is not None:
            self.bypass(sock.link)
        else:
            self.discard()

    def try_bypass_or_make_constant(self, sock, clamp=False):
        if sock.type != self.output.type:
            return False
        if sock.link is None:
            if sock.type == "float" or sock.type in FLOAT3_TYPES:
                self.make_constant_clamp(sock.value, clamp)
                return True
        elif not clamp:
            self.bypass(sock.link)
            return True
        else:
            # Disconnect other inputs if we can't fully bypass due to clamp.
            for other in self.node.inputs.values():
                if other is not sock:
                    other.disconnect()
        return False

    @staticmethod
    def is_zero(sock):
        return sock.link is None and (sock.value == 0.0 or sock.value == ZERO3)

    @staticmethod
    def is_one(sock):
        return sock.link is None and (sock.value == 1.0 or sock.value == ONE3)

    # Specific nodes

    def fold_mix(self, type, fac_in, color1_in, color2_in, clamp_factor, clamp, is_color=False):
        fac = fac_in.value
        if clamp_factor:
            fac = _saturate(fac)
        fac_is_zero = fac_in.link is None and fac == 0.0
        fac_is_one = fac_in.link is None and fac == 1.0

        # Remove no-op node when factor is 0.0.
        if fac_is_zero:
            # Note that some of the modes will clamp out of bounds values even without use_clamp.
            if type not in {"lighten", "dodge", "burn"}:
                if self.try_bypass_or_make_constant(color1_in, clamp):
                    return

        if type == "mix":
            # Remove useless mix colors nodes.
            if color1_in.link is not None and color2_in.link is not None:
                if color1_in.link is color2_in.link:
                    if not self.try_bypass_or_make_constant(color1_in, clamp) and is_color:
                        # If can't bypass, set the factor to 0 to only use the first color.
                        fac_in.value = 0.0
                    return
            elif color1_in.link is None and color2_in.link is None:
                if color1_in.value == color2_in.value:
                    self.try_bypass_or_make_constant(color1_in, clamp)
                    return
            # Remove no-op mix color node when factor is 1.0.
            if fac_is_one:
                self.try_bypass_or_make_constant(color2_in, clamp)
        elif type == "add":
            # 0 + X (fac 1) == X
            if self.is_zero(color1_in) and fac_is_one:
                self.try_bypass_or_make_constant(color2_in, clamp)
            # X + 0 (fac ?) == X
            elif self.is_zero(color2_in):
                self.try_bypass_or_make_constant(color1_in, clamp)
        elif type == "subtract":
            # X - 0 (fac ?) == X
            if self.is_zero(color2_in):
                self.try_bypass_or_make_constant(color1_in, clamp)
            # X - X (fac 1) == 0
            elif (color1_in.link is not None and color1_in.link is color2_in.link and
                    fac_is_one):
                self.make_zero()
        elif type == "multiply":
            # X * 1 (fac ?) == X, 1 * X (fac 1) == X
            if self.is_one(color1_in) and fac_is_one:
                self.try_bypass_or_make_constant(color2_in, clamp)
            elif self.is_one(color2_in):
                self.try_bypass_or_make_constant(color1_in, clamp)
            # 0 * ? (fac ?) == 0, ? * 0 (fac 1) == 0
            elif self.is_zero(color1_in):
                self.make_zero()
            elif self.is_zero(color2_in) and fac_is_one:
                self.make_zero()
        elif type == "divide":
            # X / 1 (fac ?) == X
            if self.is_one(color2_in):
                self.try_bypass_or_make_constant(color1_in, clamp)
            # 0 / ? (fac ?) == 0
            elif self.is_zero(color1_in):
                self.make_zero()

    def fold_math(self, type):
        value1_in = self.node.inputs["value1"]
        value2_in = self.node.inputs["value2"]

        if type == "add":
            # X + 0 == 0 + X == X
            if self.is_zero(value1_in):
                self.try_bypass_or_make_constant(value2_in)
            elif self.is_zero(value2_in):
                self.try_bypass_or_make_constant(value1_in)
        elif type == "subtract":
            # X - 0 == X
            if self.is_zero(value2_in):
                self.try_bypass_or_make_constant(value1_in)
        elif type == "multiply":
            # X * 1 == 1 * X == X
            if self.is_one(value1_in):
                self.try_bypass_or_make_constant(value2_in)
            elif self.is_one(value2_in):
                self.try_bypass_or_make_constant(value1_in)
            # X * 0 == 0 * X == 0
            elif self.is_zero(value1_in) or self.is_zero(value2_in):
                self.make_zero()
        elif type == "divide":
            # X / 1 == X
            if self.is_one(value2_in):
                self.try_bypass_or_make_constant(value1_in)
            # 0 / X == 0
            elif self.is_zero(value1_in):
                self.make_zero()
        elif type == "power":
            # 1 ^ X == X ^ 0 == 1
            if self.is_one(value1_in) or self.is_zero(value2_in):
                self.make_one()
            # X ^ 1 == X
            elif self.is_one(value2_in):
                self.try_bypass_or_make_constant(value1_in)

    def fold_vector_math(self, type):
        vector1_in = self.node.inputs["vector1"]
        vector2_in = self.node.inputs["vector2"]
        scale_in = self.node.inputs["scale"]

        if type == "add":
            # X + 0 == 0 + X == X
            if self.is_zero(vector1_in):
                self.try_bypass_or_make_constant(vector2_in)
            elif self.is_zero(vector2_in):
                self.try_bypass_or_make_constant(vector1_in)
        elif type == "subtract":
            # X - 0 == X
            if self.is_zero(vector2_in):
                self.try_bypass_or_make_constant(vector1_in)
        elif type == "multiply":
            # X * 0 == 0 * X == 0
            if self.is_zero(vector1_in) or self.is_zero(vector2_in):
                self.make_zero()
            # X * 1 == 1 * X == X
            elif self.is_one(vector1_in):
                self.try_bypass_or_make_constant(vector2_in)
            elif self.is_one(vector2_in):
                self.try_bypass_or_make_constant(vector1_in)
        elif type == "divide":
            # X / 0 == 0 / X == 0
            if self.is_zero(vector1_in) or self.is_zero(vector2_in):
                self.make_zero()
            # X / 1 == X
            elif self.is_one(vector2_in):
                self.try_bypass_or_make_constant(vector1_in)
        elif type in {"dot_product", "cross_product"}:
            # X * 0 == 0 * X == 0
            if self.is_zero(vector1_in) or self.is_zero(vector2_in):
                self.make_zero()
        elif type in {"length", "absolute"}:
            if self.is_zero(vector1_in):
                self.make_zero()
        elif type == "scale":
            # X * 0 == 0 * X == 0
            if self.is_zero(vector1_in) or self.is_zero(scale_in):
                self.make_zero()
            # X * 1 == X
            elif self.is_one(scale_in):
                self.try_bypass_or_make_constant(vector1_in)

    def fold_mapping(self, type):
        vector_in, location_in, rotation_in, scale_in = (
            self.node.inputs[name] for name in ("vector", "location", "rotation", "scale"))

        if self.is_zero(scale_in):
            self.make_zero()
        # Can't constant fold normals since we always need to normalize the output. Check all used
        # values are zero, note location is not used by vector types.
        elif (type != "normal" and (self.is_zero(location_in) or type == "vector") and
                self.is_zero(rotation_in) and self.is_one(scale_in)):
            self.try_bypass_or_make_constant(vector_in)


def _saturate(value):
    if isinstance(value, tuple):
        return tuple(_saturate(v) for v in value)
    return min(max(value, 0.0), 1.0)


def _linear_rgb_to_gray(graph, color):
    return float(np.dot(np.float32(color), np.float32(graph.rgb_to_y)))


def _to_int(value):
    """Conversion of C++, with what x86 gives for values which do not fit."""
    if not math.isfinite(value) or abs(value) >= 2147483648.0:
        return -2147483648
    return int(value)


def _fold_mapping(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(fold_math.mapping(node["mapping_type"], node["vector"],
                                               node["location"], node["rotation"], node["scale"]))
    else:
        folder.fold_mapping(node["mapping_type"])


def _fold_rgb_to_bw(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(_linear_rgb_to_gray(folder.graph, node["color"]))


def _fold_convert(folder, node):
    sock_in = _first(node.inputs)
    from_type, to_type = sock_in.type, folder.output.type
    if folder.all_inputs_constant():
        value = sock_in.value
        if from_type in {"float", "int"}:
            if to_type in FLOAT3_TYPES:
                folder.make_constant((float(value),) * 3)
            elif to_type == "int":
                folder.make_constant(_to_int(value))
            elif to_type == "float":
                folder.make_constant(float(value))
        elif from_type in FLOAT3_TYPES:
            if to_type in {"float", "int"}:
                if from_type == "color":
                    # Color to scalar.
                    value = _linear_rgb_to_gray(folder.graph, value)
                else:
                    # Vector/point/normal to scalar.
                    value = float(np.sum(np.float32(value)) * np.float32(1.0 / 3.0))
                folder.make_constant(_to_int(value) if to_type == "int" else value)
            elif to_type in FLOAT3_TYPES:
                folder.make_constant(value)
    else:
        prev = sock_in.link.parent
        # No-op conversion of A to B to A.
        if prev.type.name == "convert_{:s}_to_{:s}".format(to_type, from_type):
            prev_in = _first(prev.inputs)
            if (from_type in FLOAT3_TYPES and
                    (to_type == "float" or to_type in FLOAT3_TYPES) and
                    prev_in.link is not None):
                folder.bypass(prev_in.link)


def _fold_emission(folder, node):
    if ((node.inputs["color"].link is None and node["color"] == ZERO3) or
            (node.inputs["strength"].link is None and node["strength"] == 0.0)):
        folder.discard()


def _fold_value(folder, node):
    folder.make_constant(node["value"])


def _fold_add_closure(folder, node):
    closure1_in = node.inputs["closure1"]
    closure2_in = node.inputs["closure2"]
    # Remove useless add closures nodes.
    if closure1_in.link is None:
        folder.bypass_or_discard(closure2_in)
    elif closure2_in.link is None:
        folder.bypass_or_discard(closure1_in)


def _fold_mix_closure(folder, node):
    closure1_in = node.inputs["closure1"]
    closure2_in = node.inputs["closure2"]
    # Remove useless mix closures nodes.
    if closure1_in.link is closure2_in.link:
        folder.bypass_or_discard(closure1_in)
    # Remove unused mix closure input when factor is 0.0 or 1.0, check for closure links and make
    # sure factor link is disconnected.
    elif node.inputs["fac"].link is None:
        if node["fac"] <= 0.0:
            folder.bypass_or_discard(closure1_in)
        elif node["fac"] >= 1.0:
            folder.bypass_or_discard(closure2_in)


def _fold_invert(folder, node):
    color_in = node.inputs["color"]
    if node.inputs["fac"].link is None:
        if color_in.link is None:
            # Evaluate fully constant node.
            color = fold_math.float3(node["color"])
            folder.make_constant(
                fold_math.interp(color, fold_math.F(1.0) - color, fold_math.F(node["fac"])))
        elif node["fac"] == 0.0:
            # Remove no-op node.
            folder.bypass(color_in.link)


def _fold_mix(folder, node):
    if folder.all_inputs_constant():
        value = fold_math.mix(node["mix_type"], _saturate(node["fac"]), node["color1"],
                              node["color2"])
        folder.make_constant_clamp(value, node["use_clamp"])
    else:
        folder.fold_mix(node["mix_type"], node.inputs["fac"], node.inputs["color1"],
                        node.inputs["color2"], True, node["use_clamp"])


def _fold_mix_color(folder, node):
    if folder.all_inputs_constant():
        if node["use_clamp"]:
            node["fac"] = _saturate(node["fac"])
        value = fold_math.mix(node["blend_type"], node["fac"], node["a"], node["b"])
        folder.make_constant_clamp(value, node["use_clamp_result"])
    else:
        folder.fold_mix(node["blend_type"], node.inputs["fac"], node.inputs["a"],
                        node.inputs["b"], node["use_clamp"], node["use_clamp_result"], True)


def _fold_mix_constant(folder, node):
    if node["use_clamp"]:
        node["fac"] = _saturate(node["fac"])
    fac = np.array(node["fac"], np.float32)
    a, b = np.array(node["a"], np.float32), np.array(node["b"], np.float32)
    folder.make_constant(a * (fold_math.F(1.0) - fac) + b * fac)


def _fold_mix_float(folder, node):
    if folder.all_inputs_constant():
        _fold_mix_constant(folder, node)
    else:
        folder.fold_mix("mix", node.inputs["fac"], node.inputs["a"], node.inputs["b"],
                        node["use_clamp"], False)


def _fold_mix_vector(folder, node):
    if folder.all_inputs_constant():
        _fold_mix_constant(folder, node)
    else:
        folder.fold_mix("mix", node.inputs["fac"], node.inputs["a"], node.inputs["b"],
                        node["use_clamp"], False, True)


def _fold_mix_vector_non_uniform(folder, node):
    if folder.all_inputs_constant():
        _fold_mix_constant(folder, node)


def _fold_combine_color(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(
            fold_math.combine_color(node["color_type"], (node["r"], node["g"], node["b"])))


def _fold_combine_xyz(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant((node["x"], node["y"], node["z"]))


def _fold_gamma(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(fold_math.gamma_color(node["color"], node["gamma"]))
        return
    color_in = node.inputs["color"]
    gamma_in = node.inputs["gamma"]
    # 1 ^ X == X ^ 0 == 1
    if folder.is_one(color_in) or folder.is_zero(gamma_in):
        folder.make_one()
    # X ^ 1 == X
    elif folder.is_one(gamma_in):
        folder.try_bypass_or_make_constant(color_in, False)


def _fold_brightness_contrast(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(
            fold_math.brightness_contrast(node["color"], node["bright"], node["contrast"]))


def _channel(folder, node):
    return list(node.outputs.values()).index(folder.output)


def _fold_separate_color(folder, node):
    if folder.all_inputs_constant():
        color = fold_math.separate_color(node["color_type"], node["color"])
        folder.make_constant(color[_channel(folder, node)])


def _fold_separate_xyz(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(node["vector"][_channel(folder, node)])


def _fold_get_vector_component(folder, node):
    if folder.all_inputs_constant():
        index = node["index"]
        folder.make_constant(node["vector"][index] if 0 <= index <= 2 else 0.0)


def _fold_blackbody(folder, node):
    if folder.all_inputs_constant():
        rec709 = fold_math.blackbody_color_rec709(node["temperature"])
        rgb = np.array(folder.graph.rec709_to_rgb, np.float32) @ rec709
        folder.make_constant(np.maximum(rgb, np.float32(0.0)))


def _fold_clamp(folder, node):
    if folder.all_inputs_constant():
        value, low, high = node["value"], node["min"], node["max"]
        if node["clamp_type"] == "range" and low > high:
            low, high = high, low
        folder.make_constant(min(max(value, low), high))


def _fold_math(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(fold_math.math(node["math_type"], node["value1"], node["value2"],
                                            node["value3"]))
    else:
        folder.fold_math(node["math_type"])


def _fold_boolean_math(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(
            fold_math.boolean_math(node["math_type"], node["boolean1"], node["boolean2"]))


def _fold_integer_math(folder, node):
    if folder.all_inputs_constant():
        folder.make_constant(fold_math.integer_math(node["math_type"], node["value1"],
                                                    node["value2"], node["value3"]))


def _fold_vector_math(folder, node):
    if folder.all_inputs_constant():
        value, vector = fold_math.vector_math(node["math_type"], node["vector1"], node["vector2"],
                                              node["vector3"], node["scale"])
        folder.make_constant(value if folder.output.name == "value" else vector)
    else:
        folder.fold_vector_math(node["math_type"])


def _fold_bump(folder, node):
    normal_in = node.inputs["normal"]
    if node.inputs["height"].link is None:
        if normal_in.link is None:
            folder.bypass(folder.graph.add("geometry").outputs["normal"])
        else:
            folder.bypass(normal_in.link)


def _fold_curves(folder, node):
    if folder.all_inputs_constant():
        if len(node["curves"]):
            folder.make_constant(
                fold_math.curves(node["curves"], node["value"], node["fac"], node["min_x"],
                                 node["max_x"], node["extrapolate"]))
    # Remove no-op node.
    elif node.inputs["fac"].link is None and node["fac"] == 0.0:
        # Link is not None because otherwise all inputs are constant.
        folder.bypass(node.inputs["value"].link)


def _fold_float_curve(folder, node):
    if folder.all_inputs_constant():
        if len(node["curve"]):
            folder.make_constant(
                fold_math.float_curve(node["curve"], node["value"], node["fac"], node["min_x"],
                                      node["max_x"], node["extrapolate"]))
    elif node.inputs["fac"].link is None and node["fac"] == 0.0:
        folder.bypass(node.inputs["value"].link)


def _fold_rgb_ramp(folder, node):
    ramp, ramp_alpha = node["ramp"], node["ramp_alpha"]
    if not len(ramp) or len(ramp) != len(ramp_alpha):
        return
    if folder.all_inputs_constant():
        fac = node["fac"]
        f = np.float32(_saturate(fac)) * np.float32(len(ramp) - 1)
        use_lerp = node["interpolate"] and f - np.floor(f) > 0.0
        table = ramp if folder.output.name == "color" else ramp_alpha
        folder.make_constant(fold_math.ramp_lookup(table, fac, use_lerp, False))


def _fold_displacement(folder, node):
    if folder.all_inputs_constant():
        if node["height"] - node["midlevel"] == 0.0 or node["scale"] == 0.0:
            folder.make_zero()


def _fold_vector_displacement(folder, node):
    if folder.all_inputs_constant():
        if (node["vector"] == ZERO3 and node["midlevel"] == 0.0) or node["scale"] == 0.0:
            folder.make_zero()


_FOLD = {
    "mapping": _fold_mapping,
    "rgb_to_bw": _fold_rgb_to_bw,
    "emission": _fold_emission,
    "background_shader": _fold_emission,
    "value": _fold_value,
    "color": _fold_value,
    "add_closure": _fold_add_closure,
    "mix_closure": _fold_mix_closure,
    "invert": _fold_invert,
    "mix": _fold_mix,
    "mix_color": _fold_mix_color,
    "mix_float": _fold_mix_float,
    "mix_vector": _fold_mix_vector,
    "mix_vector_non_uniform": _fold_mix_vector_non_uniform,
    "combine_color": _fold_combine_color,
    "combine_xyz": _fold_combine_xyz,
    "gamma": _fold_gamma,
    "brightness_contrast": _fold_brightness_contrast,
    "separate_color": _fold_separate_color,
    "separate_xyz": _fold_separate_xyz,
    "get_vector_component": _fold_get_vector_component,
    "blackbody": _fold_blackbody,
    "clamp": _fold_clamp,
    "math": _fold_math,
    "boolean_math": _fold_boolean_math,
    "integer_math": _fold_integer_math,
    "vector_math": _fold_vector_math,
    "bump": _fold_bump,
    "rgb_curves": _fold_curves,
    "vector_curves": _fold_curves,
    "float_curve": _fold_float_curve,
    "rgb_ramp": _fold_rgb_ramp,
    "displacement": _fold_displacement,
    "vector_displacement": _fold_vector_displacement,
}


class _Traversal:
    """Queue of nodes, a node is added once all the nodes it depends on are done."""

    def __init__(self, graph):
        # Schedule nodes which don't have any dependencies.
        self.queue = deque(node for node in graph.nodes if not _linked(node))
        self.scheduled = set(self.queue)
        self.done = set()

    def __iter__(self):
        while self.queue:
            node = self.queue.popleft()
            self.done.add(node)
            yield node

    def schedule(self, output):
        """Schedule nodes which are depending on the value, when possible."""
        for sock in output.links:
            node = sock.parent
            # A node might not be optimized yet but scheduled already by other dependencies.
            if node not in self.scheduled and all(
                    other.link is None or other.link.parent in self.done
                    for other in node.inputs.values()):
                self.queue.append(node)
                self.scheduled.add(node)


def constant_fold(graph):
    """Try to constant fold some nodes, and pipe the result directly to the connected nodes."""
    displacement_in = graph.output.inputs["displacement"]
    has_displacement = displacement_in.link is not None

    traversal = _Traversal(graph)
    with np.errstate(all="ignore"):
        for node in traversal:
            function = _FOLD.get(node.type.name)
            if function is None and node.is_a("autoconvert"):
                function = _fold_convert
            for output in node.outputs.values():
                if not output.links:
                    continue
                # Do it before disconnect.
                traversal.schedule(output)
                # Optimize current node.
                if function is not None:
                    try:
                        function(ConstantFolder(graph, node, output), node)
                    except (ArithmeticError, KeyError, ValueError, TypeError) as error:
                        # The node stays in the graph.
                        log.warning("Constant folding of %r failed: %r", node, error)

    # Folding might have removed all nodes connected to the displacement output even though there
    # is displacement to be applied, so add in a value node if that happens to ensure there is
    # still a valid graph for displacement.
    if has_displacement and displacement_in.link is None:
        value = graph.add("color")
        value["value"] = graph.output["displacement"]
        graph.connect(value.outputs["color"], displacement_in)


# Settings


def _simplify_sky(node):
    # Patch the sun position so users are able to animate the daylight cycle while keeping the
    # shading code simple.
    elevation = node["sun_elevation"]
    rotation = node["sun_rotation"]
    f32 = np.float32

    # Wrap elevation into [-2PI..2PI] range.
    elevation = math.fmod(elevation, M_2PI_F)
    # Wrap elevation into [-PI..PI] range.
    if abs(elevation) >= M_PI_F:
        elevation -= math.copysign(2.0, elevation) * M_PI_F
    # Wrap elevation into [-PI/2..PI/2] range while keeping the same absolute position.
    if elevation >= M_PI_2_F or elevation <= -M_PI_2_F:
        elevation = math.copysign(M_PI_F, elevation) - elevation
        rotation += M_PI_F
    # Wrap rotation into [-2PI..2PI] range.
    rotation = math.fmod(f32(rotation), M_2PI_F)
    # Wrap rotation into [0..2PI] range.
    if rotation < 0.0:
        rotation = float(f32(rotation + M_2PI_F))
    node["sun_elevation"] = float(f32(elevation))
    node["sun_rotation"] = float(f32(M_2PI_F - rotation))


def _simplify_tangent(node):
    # If the anisotropy is close enough to zero, fall back to the isotropic case.
    if node.inputs["anisotropy"].link is None and abs(node["anisotropy"]) <= 1e-4:
        node.inputs["tangent"].disconnect()


def has_nonzero_weight(node, name):
    """An input of a principled BSDF is linked or has a value which is not close to zero."""
    sock = node.inputs.get(name)
    if sock is None or sock.link is not None:
        return True
    return sock.value >= CLOSURE_WEIGHT_CUTOFF


def is_thin_wall(node):
    return node.inputs["thin_wall"].link is None and bool(node["thin_wall"])


def has_surface_emission(node):
    """PrincipledBsdfNode::has_surface_emission."""
    return ((node.inputs["emission_color"].link is not None or
             max(node["emission_color"]) > CLOSURE_WEIGHT_CUTOFF) and
            (node.inputs["emission_strength"].link is not None or
             node["emission_strength"] > CLOSURE_WEIGHT_CUTOFF))


def has_surface_bssrdf(node):
    """PrincipledBsdfNode::has_surface_bssrdf."""
    # Subsurface in thin-walled mode is approximated via diffuse lobes.
    if is_thin_wall(node):
        return False
    return ((node.inputs["subsurface_weight"].link is not None or
             node["subsurface_weight"] > CLOSURE_WEIGHT_CUTOFF) and
            (node.inputs["subsurface_scale"].link is not None or
             node["subsurface_scale"] != 0.0))


def _simplify_principled(node):
    def disconnect(*names):
        for name in names:
            node.inputs[name].disconnect()

    if not has_surface_emission(node):
        # Emission will be zero, so optimize away any connected emission input.
        disconnect("emission_color", "emission_strength")

    if is_thin_wall(node):
        disconnect("subsurface_radius", "subsurface_scale", "subsurface_ior")
    elif not has_surface_bssrdf(node):
        disconnect("subsurface_weight", "subsurface_radius", "subsurface_scale",
                   "subsurface_ior", "subsurface_anisotropy")

    if not has_nonzero_weight(node, "coat_weight"):
        disconnect("coat_weight", "coat_ior", "coat_roughness", "coat_tint")
    if not has_nonzero_weight(node, "sheen_weight"):
        disconnect("sheen_weight", "sheen_roughness", "sheen_tint")
    if not has_nonzero_weight(node, "anisotropic"):
        disconnect("anisotropic", "anisotropic_rotation", "tangent")
    if not has_nonzero_weight(node, "thin_film_thickness"):
        disconnect("thin_film_thickness", "thin_film_ior")
    if not has_nonzero_weight(node, "transmission_weight"):
        disconnect("transmission_dispersion_scale", "transmission_dispersion_abbe_number")


def _simplify_aov(node):
    # There are no AOV passes: as for a pass which does not exist in the film.
    node.inputs["value"].disconnect()
    node.inputs["color"].disconnect()


_SIMPLIFY_SETTINGS = {
    "sky_texture": _simplify_sky,
    "metallic_bsdf": _simplify_tangent,
    "glossy_bsdf": _simplify_tangent,
    "glass_bsdf": _simplify_tangent,
    "principled_bsdf": _simplify_principled,
    "aov_output": _simplify_aov,
}


def simplify_settings(graph):
    for node in graph.nodes:
        function = _SIMPLIFY_SETTINGS.get(node.type.name)
        if function is not None:
            function(node)


# Deduplication


def _equality_key(node):
    """Nodes with the same key can be merged, see ``ShaderNode::equals``. None for no merging.

    A key instead of a comparison, for graphs with many nodes of a type.
    """
    # Closures could be de-duplicated with some care.
    if node.is_a("bsdf", "volume", "output", "output_aov"):
        return None
    if len(node.outputs) != len(node.type.outputs):
        # Raycast nodes with outputs for attributes.
        return None
    key = [node.type.name, node.bump]
    if node.is_a("image_slot"):
        try:
            hash(node.image)
            key.append(node.image)
        except TypeError:
            # Not comparable, only the same object is the same image.
            key.append(id(node.image))
    for socket in node.type.inputs:
        if socket.linkable:
            # Links are expected to come from the same exact socket.
            link = node.inputs[socket.name].link
            key.append(id(link) if link is not None else None)
            if link is not None:
                continue
        # Unconnected inputs are expected to have the same value.
        value = node.values[socket.name]
        if isinstance(value, np.ndarray):
            value = (value.shape, value.tobytes())
        key.append(value)
    return tuple(key)


def deduplicate_nodes(graph):
    """Merge nodes with same settings.

    Deduplication happens for nodes which have the same exact settings and same exact input links
    configuration (either connected to same output or has the same exact default value). It
    happens in the bottom-top manner, so we know for fact that all traversed nodes are either can
    not be deduplicated at all or were already deduplicated.
    """
    candidates = {}
    traversal = _Traversal(graph)
    for node in traversal:
        # Schedule the nodes which were depending on the current node.
        for output in node.outputs.values():
            traversal.schedule(output)
        # Only need to care about nodes that are actually used.
        if not any(output.links for output in node.outputs.values()):
            continue
        # Try to merge this node with another one.
        key = _equality_key(node)
        if key is None:
            continue
        merge_with = candidates.setdefault(key, node)
        if merge_with is node:
            # Keep node for later merges.
            continue
        for sock in node.inputs.values():
            sock.disconnect()
        for name, output in node.outputs.items():
            graph.relink_output(output, merge_with.outputs[name])


# Volume, cycles and unused nodes


def has_volume_support(node):
    return node.is_a("volume", "emission")


def optimize_volume_output(graph):
    """Check whether the volume output has meaningful nodes, otherwise disconnect the output."""
    volume_in = graph.output.inputs["volume"]
    if volume_in.link is None:
        return
    if not any(has_volume_support(node) for node in find_dependencies(volume_in)):
        # We can remove the entire volume shader.
        volume_in.link.disconnect()


def break_cycles(node, visited, on_stack):
    """Remove the links which close a cycle, all nodes which are reached are visited."""
    # Not recursive: graphs can be deeper than the stack of Python.
    stack = [(node, iter(list(node.inputs.values())))]
    visited.add(node)
    on_stack.add(node)
    while stack:
        current, sockets = stack[-1]
        for sock in sockets:
            if sock.link is None:
                continue
            other = sock.link.parent
            if other in on_stack:
                # Break cycle.
                sock.disconnect()
                log.warning("Shader graph: detected cycle in graph, connection removed.")
            elif other not in visited:
                # Visit dependencies.
                visited.add(other)
                on_stack.add(other)
                stack.append((other, iter(list(other.inputs.values()))))
                break
        else:
            on_stack.discard(current)
            stack.pop()


def clean(graph):
    """Fold constants, merge nodes, break cycles and remove the unused nodes."""
    constant_fold(graph)
    simplify_settings(graph)
    deduplicate_nodes(graph)
    optimize_volume_output(graph)

    # We do two things here: find cycles and break them, and remove unused nodes that don't feed
    # into the output. How cycles are broken is undefined, they are invalid input, the important
    # thing is to not crash.
    visited = set()
    break_cycles(graph.output, visited, set())
    for node in graph.nodes:
        if node.is_a("output_aov"):
            break_cycles(node, visited, set())

    # Disconnect and remove unused nodes.
    for node in graph.nodes:
        if node not in visited:
            for sock in node.inputs.values():
                sock.disconnect()
    graph.nodes = [node for node in graph.nodes if node in visited]


# Bump


def _mark_bump(nodes, bump, bump_node):
    for node in nodes:
        node.bump = bump
        node.bump_filter_width = bump_node["filter_width"]


def refine_bump_nodes(graph):
    """Copy the subgraph of the height of bump nodes, for the samples shifted by dx and dy.

    What is linked to the height is moved to the center sample.
    """
    # The list grows, also the copies are visited.
    for node in graph.nodes:
        if not node.is_a("bump") or node.inputs["height"].link is None:
            continue
        bump_input = node.inputs["height"]

        # Make 2 extra copies of the subgraph defined in the height input.
        nodes_bump = find_dependencies(bump_input)
        nodes_dx = copy_nodes(graph, nodes_bump)
        nodes_dy = copy_nodes(graph, nodes_bump)

        # Mark nodes to indicate they are used for bump computation, so that any texture
        # coordinates are shifted by dx/dy when sampling.
        _mark_bump(nodes_bump, "center", node)
        _mark_bump(nodes_dx.values(), "dx", node)
        _mark_bump(nodes_dy.values(), "dy", node)

        out = bump_input.link
        graph.connect(nodes_dx[out.parent].outputs[out.name], node.inputs["sample_x"])
        graph.connect(nodes_dy[out.parent].outputs[out.name], node.inputs["sample_y"])
        graph.connect(out, node.inputs["sample_center"])

        # The height is just for connectivity purpose, it was moved to the center sample.
        bump_input.disconnect()


def bump_from_displacement(graph, use_object_space=False):
    """Generate bump mapping automatically from displacement, see ShaderGraph::finalize.

    Bump mapping is done using a 3-tap filter, computing the displacement at the center, and two
    other positions shifted by ray differentials. The normal goes to the output node.
    """
    displacement_in = graph.output.inputs["displacement"]
    if displacement_in.link is None:
        return

    nodes = find_dependencies(displacement_in)
    bump = graph.add("bump")
    bump["use_object_space"] = use_object_space
    bump["distance"] = 1.0

    # Copy nodes for 3 bump samples, and convert the displacement vector to height.
    out = displacement_in.link
    copies = {name: copy_nodes(graph, nodes) for name in ("center", "dx", "dy")}
    set_normal = graph.add("set_normal")
    geom = graph.add("geometry")
    graph.connect(geom.outputs["normal"], bump.inputs["normal"])
    for name, sample in (("center", "sample_center"), ("dx", "sample_x"), ("dy", "sample_y")):
        _mark_bump(copies[name].values(), name, bump)
        dot = graph.add("vector_math")
        dot["math_type"] = "dot_product"
        graph.connect(geom.outputs["normal"], dot.inputs["vector2"])
        graph.connect(copies[name][out.parent].outputs[out.name], dot.inputs["vector1"])
        graph.connect(dot.outputs["value"], bump.inputs[sample])

    # Connect the bump out to the set normal in, and that to the output node.
    graph.connect(bump.outputs["normal"], set_normal.inputs["direction"])
    graph.connect(set_normal.outputs["normal"], graph.output.inputs["normal"])
