# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Surface shaders as MaterialX documents, for devices which compile MaterialX (VisRTX with MDL).

The simplified shader graph of a material (``shader.graph``) is written as a MaterialX document
with the ``MaterialX`` module of Blender. The closures become nodes of the physically based
library (``open_pbr_surface`` for the Principled BSDF, the BSDFs of pbrlib for the others), the
value nodes nodes of the standard library; see the modules of the package ``materialx``. The
document has one ``surfacematerial``, named in ``material_name``.

An image texture is an ``image`` node whose file input holds the name of the material parameter
of its sampler: the path of that input (``image_1/file``), which is what VisRTX binds samplers
to. Its pixels are the ones the image manager sends, in the scene linear color space already.

A graph with a node which MaterialX can't express gives no document: ``export`` returns a
``GraphSource`` whose ``failure`` says why, ``write`` returns None. The material is flattened then.
"""

from __future__ import annotations

import sys

from .graph_source import FORMAT_MATERIALX, GraphSource
from .materialx.closures import ClosureNodes
from .materialx.nodes import ValueNodes
from .materialx.values import MATERIAL, Builder, ExportError
from .slots import AttributeSlots

# The name of the surfacematerial node.
MATERIAL_NAME = "material"

# A node of the graph takes several frames of the stack; long chains of nodes need a higher limit.
RECURSION_LIMIT = 50000


def write(shader, image_ref=None, slots=None):
    """The document of the surface shader, None when it can't be exported.

    `slots`: the AttributeSlots of the shader, which assign the texture coordinates of MDL to the
    attributes the graph reads (slot 0 is the default UV map); a new table without it.
    `image_ref` is not used: the images are the nodes of the graph, see GraphSource.images.
    """
    source = export(shader, image_ref, slots)
    return None if source.failure else source


def export(shader, image_ref=None, slots=None):
    """As ``write``, but always returns a GraphSource, with `failure` set when there is no
    document."""
    source = GraphSource(FORMAT_MATERIALX)
    try:
        _MaterialXWriter(shader, slots, source).write()
    except ExportError as ex:
        source.failure = str(ex)
    except ImportError as ex:
        source.failure = "the MaterialX module is not available: " + str(ex)
    if source.failure:
        source.text = ""
        source.material_name = ""
        source.images = []
    return source


class _MaterialXWriter(ValueNodes, ClosureNodes):

    def __init__(self, shader, slots, source):
        self.shader = shader
        self.graph = shader.graph
        self.slots = slots if slots is not None else AttributeSlots(4)
        self.source = source
        self.b = None

    def note(self, text):
        if text not in self.source.notes:
            self.source.notes.append(text)

    def write(self):
        import MaterialX as mx

        graph = self.graph
        if graph is None or not hasattr(graph, "output"):
            raise ExportError("no graph")
        if getattr(graph, "kind", "surface") != "surface":
            raise ExportError("only the shaders of surfaces are exported")
        inputs = graph.output.inputs
        surface = inputs["surface"]
        if surface.link is None:
            raise ExportError("no surface shader")
        if inputs["volume"].link is not None:
            self.note("the volume shader is left out")
        if (inputs["displacement"].link is not None and
                getattr(self.shader, "displacement_method", "bump") != "true"):
            self.note("the displacement is left out")

        document = mx.createDocument()
        self.b = Builder(document)
        self.init_values()
        self.init_closures()
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, RECURSION_LIMIT))
        try:
            shader = self.surface_shader(self.closure(surface.link))
        finally:
            sys.setrecursionlimit(limit)
        material = document.addNode("surfacematerial", MATERIAL_NAME, MATERIAL)
        material.addInput("surfaceshader", shader.type).setNodeName(shader.node.getName())
        self.remove_unused(document, material)

        names = {node.getName() for node in document.getNodes()}
        self.source.images = [image for image in self.source.images
                              if image.parameter.split("/")[0] in names]
        self.source.text = mx.writeToXmlString(document)
        self.source.material_name = MATERIAL_NAME
        self.source.graph = graph

    @staticmethod
    def remove_unused(document, material):
        """Remove the nodes the material does not depend on: values which were made but then
        not needed."""
        nodes = {node.getName(): node for node in document.getNodes()}
        used = set()
        stack = [material]
        while stack:
            node = stack.pop()
            if node.getName() in used:
                continue
            used.add(node.getName())
            for sock in node.getInputs():
                name = sock.getNodeName()
                if name and name in nodes:
                    stack.append(nodes[name])
        for name in nodes:
            if name not in used:
                document.removeNode(name)
