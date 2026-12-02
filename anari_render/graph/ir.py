# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Shader graph in the form Cycles has it: node types with typed sockets, nodes and links.

The classes mirror ``ccl::NodeType``, ``ccl::ShaderNode``, ``ccl::ShaderInput``,
``ccl::ShaderOutput`` and ``ccl::ShaderGraph``. Everything which exports materials (flattened,
Cycles XML, RDLA) and the evaluator work on this representation, not on Blender nodes.

Values of sockets:

=============  ==========================================================================
type           Python value
=============  ==========================================================================
boolean        bool
int, uint      int
float          float
color, vector, point, normal
               tuple of 3 floats
point2         tuple of 2 floats
string         str
enum           str, the name of the item in the Cycles XML dialect (``"multi_ggx"``)
transform      tuple of 12 floats, 3 rows of 4
closure        None
*_array        numpy array (float32 or int32; colors and points have shape (n, 3) )
=============  ==========================================================================
"""

from __future__ import annotations

# Flags of inputs: what an unlinked input is linked to, as in ccl::SocketType.
LINK_TEXTURE_GENERATED = 1 << 0
LINK_TEXTURE_NORMAL = 1 << 1
LINK_TEXTURE_UV = 1 << 2
LINK_TEXTURE_INCOMING = 1 << 3
LINK_INCOMING = 1 << 4
LINK_NORMAL = 1 << 5
LINK_POSITION = 1 << 6
LINK_TANGENT = 1 << 7
LINK_OSL_INITIALIZER = 1 << 8
DEFAULT_LINK_MASK = (1 << 9) - 1
# Sockets which only exist for the compiler of shaders, they are not part of the XML.
SVM_INTERNAL = 1 << 9
OSL_INTERNAL = 1 << 10
INTERNAL = SVM_INTERNAL | OSL_INTERNAL

IDENTITY_TRANSFORM = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class SocketDef:
    """Definition of a socket of a node type."""

    __slots__ = ("name", "ui_name", "type", "default", "flags", "enum", "linkable")

    def __init__(self, name, ui_name, type, default=None, flags=0, enum=None, linkable=False):
        self.name = name
        self.ui_name = ui_name
        self.type = type
        self.default = default
        self.flags = flags
        # Tuple of the item names, for type "enum".
        self.enum = enum
        # Inputs which can be linked; the other ones are settings of the node.
        self.linkable = linkable

    def __repr__(self):
        return "SocketDef({!r}, {!r}, {!r})".format(self.name, self.ui_name, self.type)


class NodeType:
    """Type of a node, ``name`` is the one of the Cycles XML dialect (``principled_bsdf``)."""

    registry = {}

    def __init__(self, name, inputs=(), outputs=(), bases=()):
        self.name = name
        # All inputs in the order of definition: settings and linkable inputs.
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.input_by_name = {sock.name: sock for sock in self.inputs}
        self.output_by_name = {sock.name: sock for sock in self.outputs}
        # Groups of node types which share behavior: "bsdf", "image_slot", "texture", "math", ...
        self.bases = frozenset(bases)
        # Values the constructor of the node sets, other than the defaults of the sockets.
        self.initial = {}
        NodeType.registry[name] = self


class ShaderInput:
    __slots__ = ("socket", "parent", "link", "constant_folded_in")

    def __init__(self, socket, parent):
        self.socket = socket
        self.parent = parent
        self.link = None
        # An unlinked input whose value came from constant folding.
        self.constant_folded_in = False

    @property
    def name(self):
        return self.socket.name

    @property
    def ui_name(self):
        return self.socket.ui_name

    @property
    def type(self):
        return self.socket.type

    @property
    def value(self):
        return self.parent.values[self.socket.name]

    @value.setter
    def value(self, value):
        self.parent.values[self.socket.name] = value

    def disconnect(self):
        if self.link is not None:
            self.link.links.remove(self)
            self.link = None


class ShaderOutput:
    __slots__ = ("socket", "parent", "links")

    def __init__(self, socket, parent):
        self.socket = socket
        self.parent = parent
        self.links = []

    @property
    def name(self):
        return self.socket.name

    @property
    def ui_name(self):
        return self.socket.ui_name

    @property
    def type(self):
        return self.socket.type

    def disconnect(self):
        for sock in self.links:
            sock.link = None
        self.links.clear()


class ShaderNode:
    """Node of a graph. ``node["roughness"]`` reads and sets socket values by name."""

    def __init__(self, type):
        self.type = type
        self.name = ""
        self.id = -1
        self.values = {sock.name: sock.default for sock in type.inputs}
        self.values.update(type.initial)
        # Linkable inputs and all outputs, by socket name.
        self.inputs = {sock.name: ShaderInput(sock, self) for sock in type.inputs if sock.linkable}
        self.outputs = {sock.name: ShaderOutput(sock, self) for sock in type.outputs}
        # Image texture nodes: sync.images.ImageRef, what identifies the pixels of the image.
        self.image = None
        # Free for builders: the name of the Blender node it was made from, for messages.
        self.label = ""
        # For bump mapping: "center", "dx" or "dy" in a subgraph which is evaluated for a bump
        # node, texture coordinates are shifted by the ray differentials there.
        self.bump = ""
        self.bump_filter_width = 0.0
        # Emission nodes which a color or float linked to a closure was converted with.
        self.from_auto_conversion = False

    def __getitem__(self, name):
        return self.values[name]

    def __setitem__(self, name, value):
        if name not in self.values:
            raise KeyError("{:s} has no socket {:s}".format(self.type.name, name))
        self.values[name] = value

    def is_a(self, *names):
        return self.type.name in names or not self.type.bases.isdisjoint(names)

    def input(self, name):
        """The linkable input by socket name or UI name, None if there is none."""
        sock = self.inputs.get(name)
        if sock is None:
            for sock in self.inputs.values():
                if sock.socket.ui_name == name:
                    return sock
            return None
        return sock

    def output(self, name):
        sock = self.outputs.get(name)
        if sock is None:
            for sock in self.outputs.values():
                if sock.socket.ui_name == name:
                    return sock
            return None
        return sock

    def __repr__(self):
        return "<{:s} {!r}>".format(self.type.name, self.name)


class ShaderGraph:
    def __init__(self):
        self.nodes = []
        self._next_id = 0
        self.simplified = False
        # What the graph is for: "surface", "light" or "world".
        self.kind = "surface"
        # The scene linear color space: luminance of a color, and rows of the matrix from Rec.709.
        self.rgb_to_y = (0.2126729, 0.7151522, 0.0721750)
        self.rec709_to_rgb = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        # Types of the Blender nodes which are used but have no counterpart (OSL scripts).
        self.unsupported = []
        self.output = self.add("output")

    def add(self, type_name, name=""):
        node = ShaderNode(NodeType.registry[type_name])
        node.name = name
        node.id = self._next_id
        self._next_id += 1
        self.nodes.append(node)
        return node

    def connect(self, from_output, to_input):
        """Link two sockets. Like in Cycles, a convert node is inserted between different types.

        Links between closures and other types are refused (an emission is inserted for a color
        or float which goes into a closure, as ShaderGraph::connect does).
        """
        from . import convert
        convert.connect(self, from_output, to_input)

    def link(self, from_output, to_input):
        """Link two sockets as they are, without a conversion."""
        to_input.disconnect()
        to_input.link = from_output
        from_output.links.append(to_input)

    def relink_output(self, old, new):
        """Everything linked to the output ``old`` is linked to ``new`` (or disconnected)."""
        for sock in list(old.links):
            sock.disconnect()
            if new is not None:
                self.connect(new, sock)

    def remove(self, node):
        for sock in node.inputs.values():
            sock.disconnect()
        for sock in node.outputs.values():
            sock.disconnect()
        self.nodes.remove(node)

    def copy(self):
        """Copy of the graph, with a map from the nodes of this one to the copies."""
        graph = ShaderGraph.__new__(ShaderGraph)
        graph.nodes = []
        graph._next_id = self._next_id
        graph.simplified = self.simplified
        graph.kind = self.kind
        graph.unsupported = list(self.unsupported)
        graph.rgb_to_y = self.rgb_to_y
        graph.rec709_to_rgb = self.rec709_to_rgb
        mapping = {}
        for node in self.nodes:
            new = ShaderNode(node.type)
            new.name = node.name
            new.id = node.id
            new.values = dict(node.values)
            new.image = node.image
            new.label = node.label
            new.bump = node.bump
            new.bump_filter_width = node.bump_filter_width
            new.from_auto_conversion = node.from_auto_conversion
            # Raycast nodes have outputs which are not part of the type.
            for name, sock in node.outputs.items():
                if name not in new.outputs:
                    new.outputs[name] = ShaderOutput(sock.socket, new)
            for name, sock in node.inputs.items():
                new.inputs[name].constant_folded_in = sock.constant_folded_in
            mapping[node] = new
            graph.nodes.append(new)
        for node in self.nodes:
            for name, sock in node.inputs.items():
                if sock.link is not None:
                    graph.link(mapping[sock.link.parent].outputs[sock.link.name],
                               mapping[node].inputs[name])
        graph.output = mapping[self.output]
        return graph, mapping

    def reachable(self, *sockets):
        """Set of the nodes the given inputs depend on."""
        result = set()
        stack = [sock.link.parent for sock in sockets if sock is not None and sock.link]
        while stack:
            node = stack.pop()
            if node in result:
                continue
            result.add(node)
            stack.extend(sock.link.parent for sock in node.inputs.values() if sock.link)
        return result
