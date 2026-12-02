# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Surface shaders as MoonRay scene objects in RDLA (port of graph_rdla.cpp).

The surface shader of a material is written as MoonRay scene objects, one statement per object::

  DwaBaseMaterial("/blender/Name/DwaBaseMaterial3") {
      ["albedo"] = bind(ImageMap("/blender/Name/ImageMap1"), Rgb(1, 1, 1)),
  }

Only classes of MoonRay and moonshine are used, and the bump map of openmoonray-anari
(AnariBumpNormalMap). The closures of the graph become one DwaBaseMaterial: a Mix Shader mixes the
attributes of its two sides, weighted by the lobes they belong to. The value nodes become maps,
often several for one node. What has no counterpart is replaced by the closest thing there is and
reported in the notes of the graph source.
"""

from __future__ import annotations

from .graph_source import FORMAT_RDLA, GraphSource
from .rdla.writer import RdlaWriter


def write(shader, slots):
    """Write the surface graph of the shader as MoonRay scene objects. The graph has to be
    simplified. Attributes request their slots in `slots` (AttributeSlots of the shader). Returns
    the GraphSource, or None when there is no surface shader: the material is flattened then.
    """
    source = GraphSource(FORMAT_RDLA)
    if not RdlaWriter(shader, slots, source).write():
        return None
    return source
