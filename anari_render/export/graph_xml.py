# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Shader graphs as XML for the Cycles of the device, port of ``graph_xml.cpp``.

``write`` returns None for a graph which can not be exported, the material is flattened then.
``try_write`` is the same but raises ``GraphExportError`` with the reason.
"""

from __future__ import annotations

import numpy as np

from ..graph import ir
from ..graph.simplify import M_2PI_F, equals_value
from .graph_source import FORMAT_CYCLES_XML, GraphImage, GraphSource


class GraphExportError(Exception):
    """The graph has something the format does not have, the message says what."""


def write(shader, slots, is_surface=True):
    """Write the surface graph of the shader as XML.

    The graph has to be simplified by ``graph.simplify.simplify``, in the state before bump from
    displacement is added. For the shader of a surface, attributes are replaced by the generic
    ANARI attributes assigned in ``slots``; light and world shaders are written as they are.
    Returns None when the graph can't be exported.
    """
    try:
        return try_write(shader, slots, is_surface)
    except GraphExportError:
        return None


def try_write(shader, slots, is_surface=True):
    """As ``write``, raises GraphExportError when the graph can't be exported."""
    return _CyclesXmlWriter(shader, slots, is_surface).write()


# The text is built by appending to strings, without an XML library: it is written on every
# material edit in the viewport.

_ESCAPES = {ord("&"): "&amp;", ord("<"): "&lt;", ord(">"): "&gt;", ord('"'): "&quot;"}
# Control characters are not valid in XML.
_ESCAPES.update({code: "_" for code in range(0x20)})

# Sockets of the node type "shader": name, attribute of sync.shader.Shader and default. The device
# never displaces: its mesh is the one of the scene. Bump mapping from the displacement is the
# default. So displacement_method and pass_id are not written. A shader without the attribute has
# the default. (`emission_sampling` of the shader is not the setting, but what results from it.)
_SHADER_SOCKETS = (
    ("emission_sampling_method", "emission_sampling_method", "auto"),
    ("use_transparent_shadow", "use_transparent_shadow", True),
    ("use_bump_map_correction", "use_bump_map_correction", True),
    ("volume_sampling_method", "volume_sampling_method", "multiple_importance"),
    ("volume_interpolation_method", "volume_interpolation_method", "linear"),
    ("volume_step_rate", "volume_step_rate", 1.0),
)

# Names of color spaces for data in common configurations, for images which do not say it.
_DATA_COLORSPACES = frozenset(("data", "Non-Color", "Raw", "Utility - Raw"))


def escape(text):
    return text.translate(_ESCAPES)


def format_float(value):
    return "%.9g" % value


def format_value(type, value):
    """Text of the value of a socket, None for types which have no text form."""
    if type == "boolean":
        return "true" if value else "false"
    if type == "float":
        return format_float(value)
    if type in {"int", "uint", "uint64"}:
        return str(int(value))
    if type in {"color", "vector", "point", "normal"}:
        # Colors and vectors have four components in the XML of the device.
        return " ".join(map(format_float, value)) + " 0"
    if type in {"point2", "transform"}:
        return " ".join(map(format_float, value))
    if type in {"string", "enum"}:
        return value
    if type in {"boolean_array", "int_array"}:
        return " ".join(str(int(item)) for item in value)
    if type in {"float_array", "point2_array"}:
        return " ".join(map(format_float, np.asarray(value, np.float32).ravel().tolist()))
    if type in {"color_array", "vector_array", "point_array", "normal_array"}:
        rows = np.asarray(value, np.float32).reshape(-1, 3).tolist()
        return " ".join("%.9g %.9g %.9g 0" % tuple(row) for row in rows)
    return None


def slot_attribute(slot):
    """Attribute of the device geometry for an ANARI attribute slot."""
    return "vertex.attribute{:d}".format(slot)


def _socket(name, value):
    return '<socket name="{:s}" value="{:s}"/>'.format(escape(name), escape(value))


def _is_data(node):
    """The color space of an image node is one for data."""
    is_data = getattr(node.image, "is_data", None)
    if is_data is not None:
        return bool(is_data)
    return node["colorspace"] in _DATA_COLORSPACES


class _CyclesXmlWriter:
    def __init__(self, shader, slots, is_surface):
        self.shader = shader
        self.slots = slots
        # Shader of a surface: the attributes of the mesh are replaced by the ANARI attributes.
        self.is_surface = is_surface
        self.used = set()
        self.names = {}
        # Attribute name to the name of the node which reads it.
        self.attribute_nodes = {}
        self.images = []
        self.nodes = []
        self.connects = []

    def write(self):
        graph = self.shader.graph
        if graph is None:
            raise GraphExportError("no graph")
        output = graph.output
        # A shader with only a volume is the homogeneous volume of a mesh, which the device
        # renders like the surface shaders.
        if output.inputs["surface"].link is None and output.inputs["volume"].link is None:
            raise GraphExportError("no surface")
        self.collect(output)

        # Names in the order of the graph, so the same graph gives the same text.
        index = 0
        for node in graph.nodes:
            if node is not output and node in self.used and not self.is_replaced(node):
                self.names[node] = "n{:d}".format(index)
                index += 1
        self.names[output] = "output"

        for node in graph.nodes:
            if node not in self.names:
                continue
            if node is not output:
                self.write_node(node)
            self.write_links(node, self.is_surface and not graph.simplified)

        text = "".join((
            '<shader name="', escape(self.shader.name), '">',
            *self.shader_sockets(), *self.nodes, *self.connects, "</shader>"))
        return GraphSource(format=FORMAT_CYCLES_XML, text=text, images=self.images, graph=graph)

    def is_bump_sample(self, sock):
        """Links which are not written.

        The copies made for bump mapping, and a displacement already applied to the vertices of
        the mesh (the device would add bump mapping from it).
        """
        if sock.parent.is_a("output"):
            return sock.name == "displacement" and self.shader.displacement_method == "true"
        return sock.parent.is_a("bump") and sock.name in {"sample_x", "sample_y"}

    def is_replaced(self, node):
        """Nodes which read a named attribute, an attribute node for its ANARI slot is written."""
        return self.is_surface and node.type.name == "uvmap" and not node["from_dupli"]

    def collect(self, output):
        """Find the nodes the output depends on.

        The copies made for bump mapping are left out: the device makes its own when it simplifies
        the graph.
        """
        self.used.add(output)
        stack = [output]
        while stack:
            node = stack.pop()
            if node.is_a("osl"):
                raise GraphExportError("OSL script node")
            if node.type.name == "image_texture" and len(node["tiles"]) > 1:
                raise GraphExportError("tiled image")
            for sock in reversed(node.inputs.values()):
                if (sock.link is not None and not self.is_bump_sample(sock) and
                        sock.link.parent not in self.used):
                    self.used.add(sock.link.parent)
                    stack.append(sock.link.parent)

    def attribute_node(self, attribute):
        name = self.attribute_nodes.get(attribute)
        if name is None:
            name = "a{:d}".format(len(self.attribute_nodes))
            self.nodes.append('<attribute name="{:s}">{:s}</attribute>'.format(
                name, _socket("attribute", attribute)))
            self.attribute_nodes[attribute] = name
        return name

    def slot_source(self, slot, socket):
        return self.attribute_node(slot_attribute(slot)), socket

    def link_source(self, output):
        """Node and socket a link comes from.

        The texture coordinates of the mesh are replaced by the ANARI attributes.
        """
        node = output.parent
        name = output.name
        type_name = node.type.name

        if not self.is_surface:
            pass
        elif type_name == "texture_coordinate" and not node["from_dupli"]:
            if name == "UV":
                return self.slot_source(0, "vector")
            if name == "generated":
                slot = self.slots.slot_for("generated")
                if slot > 0:
                    return self.slot_source(slot, "vector")
                return self.names[node], "object"
        elif type_name == "geometry" and name in {"pointiness", "random_per_island"}:
            # Values which are computed for the mesh, the device does not have them.
            slot = self.slots.slot_for(name)
            if slot > 0:
                return self.slot_source(slot, "fac")
        elif type_name == "hair_info":
            # What is kept as attributes of the curves, the device does not have them.
            attribute = {"intercept": "curve_intercept", "size": "curve_length",
                         "index": "curve_random"}.get(name)
            slot = self.slots.slot_for(attribute) if attribute else -1
            if slot > 0:
                return self.slot_source(slot, "fac")
        elif self.is_replaced(node):
            slot = self.slots.slot_for(node["attribute"])
            return self.slot_source(max(slot, 0), "vector")

        return self.names[node], name

    def append_connect(self, source, to_node, to_socket):
        self.connects.append(
            '<connect from_node="{:s}" from_socket="{:s}" to_node="{:s}" to_socket="{:s}"/>'.format(
                source[0], escape(source[1]), to_node, escape(to_socket)))

    def write_links(self, node, default_links):
        to_node = self.names[node]
        for sock in node.inputs.values():
            to_socket = sock.name
            if sock.link is None:
                # Default texture coordinates, when the graph was not simplified yet. The other
                # defaults don't need attributes, the device sets them.
                if not default_links:
                    pass
                elif sock.socket.flags & ir.LINK_TEXTURE_UV:
                    self.append_connect(self.slot_source(0, "vector"), to_node, to_socket)
                elif sock.socket.flags & ir.LINK_TEXTURE_GENERATED:
                    slot = self.slots.slot_for("generated")
                    if slot > 0:
                        self.append_connect(self.slot_source(slot, "vector"), to_node, to_socket)
                continue
            if self.is_bump_sample(sock):
                continue
            if node.is_a("bump") and to_socket == "sample_center":
                # Undo the bump refinement, see refine_bump_nodes.
                to_socket = "height"
            self.append_connect(self.link_source(sock.link), to_node, to_socket)

    def geometry_attribute(self, name):
        """Name of the device attribute for a geometry attribute, empty to keep the name."""
        # Object, instancer and view layer attributes have a prefix, see
        # builder.attribute_name_add_type.
        if not name or ord(name[0]) < 0x20:
            return ""
        slot = self.slots.slot_for(name)
        return slot_attribute(slot) if slot >= 0 else ""

    def override(self, node):
        """Socket which is written with another value, or not at all when the value is empty."""
        type_name = node.type.name
        if type_name == "sky_texture":
            # Simplifying the graph mirrors the rotation of the sun, and the device simplifies it
            # once more.
            if self.shader.graph.simplified:
                rotation = np.float32(M_2PI_F) - np.float32(node["sun_rotation"])
                return "sun_rotation", format_float(float(rotation))
        elif not self.is_surface:
            # Light and world shaders have no geometry attributes to replace.
            pass
        elif type_name == "attribute":
            value = self.geometry_attribute(node["attribute"])
            if value:
                return "attribute", value
        elif type_name == "vertex_color":
            layer = node["layer_name"]
            # The default color attribute is the ANARI vertex color.
            return "layer_name", (layer and self.geometry_attribute(layer)) or "vertex.color"
        elif type_name in {"normal_map", "tangent"}:
            # Only the tangents of the default UV map are exported.
            return "attribute", ""
        return None, ""

    def write_node(self, node):
        type_name = node.type.name
        out = ['<{:s} name="{:s}">'.format(type_name, self.names[node])]
        override_name, override_value = self.override(node)
        is_image = node.is_a("image_slot")

        for socket in node.type.inputs:
            name = socket.name
            if socket.type == "closure" or socket.flags & ir.INTERNAL:
                continue
            if name == override_name:
                if override_value:
                    out.append(_socket(name, override_value))
                continue
            if is_image and name in {"filename", "colorspace", "alpha_type", "tiles"}:
                # The pixels are sent as loaded by the image manager: already in the color space
                # of the scene and with the alpha associated. These sockets are written below.
                continue
            value = node.values[name]
            if (socket.linkable and node.inputs[name].link is not None) or equals_value(
                    value, socket.default):
                continue
            text = format_value(socket.type, value)
            if text is not None:
                out.append(_socket(name, text))

        if is_image:
            # The device must not associate the alpha again. What the node still decides is
            # whether the kernel divides the color by the alpha when the alpha output is used: not
            # for data and channel packed images.
            alpha_type = node["alpha_type"]
            out.append(_socket(
                "alpha_type",
                alpha_type if alpha_type in {"channel_packed", "ignore"} else "associated"))
            if _is_data(node):
                out.append(_socket("colorspace", "data"))
            if node.image is not None or node["filename"]:
                # A file name which is the name of a material parameter refers to its image.
                parameter = "image.{:d}".format(len(self.images))
                out.append(_socket("filename", parameter))
                self.images.append(GraphImage(parameter, node))

        out.append("</{:s}>".format(type_name))
        self.nodes.append("".join(out))

    def shader_sockets(self):
        for name, attribute, default in _SHADER_SOCKETS:
            value = getattr(self.shader, attribute, default)
            if value is None or value == default:
                continue
            type = ("boolean" if isinstance(default, bool) else
                    "float" if isinstance(default, float) else "string")
            yield _socket(name, format_value(type, value))
