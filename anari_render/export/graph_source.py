# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Text form of shader graphs, for devices which evaluate graphs (port of graph_export.h)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

FORMAT_CYCLES_XML = "cyclesXml"
FORMAT_RDLA = "rdla"
FORMAT_MATERIALX = "materialx"

# Material subtype of the device = name of the format, in the order of preference.
FORMATS = (FORMAT_CYCLES_XML, FORMAT_RDLA, FORMAT_MATERIALX)


@dataclass
class GraphImage:
    """Image of a graph: the text refers to it by the name of the material parameter."""
    parameter: str
    # ir.ShaderNode with `image`, or an object with the same attribute.
    node: object


@dataclass
class GraphSource:
    format: str
    text: str = ""
    material_name: str = ""
    images: list = field(default_factory=list)
    # The graph the text was written from.
    graph: object = None
    # Why the graph could not be exported.
    failure: str = ""
    # What the export approximated or left out, one sentence each.
    notes: list = field(default_factory=list)
    # See 2.6 of doc/anari/TODO.md of blenderphi: emitters sampled by lights of the device.
    sampled_material_name: str = ""
    emission_color: tuple = (0.0, 0.0, 0.0)
    emission_map: str = ""

    @property
    def hash(self):
        return hashlib.blake2b(self.text.encode(), digest_size=8).hexdigest()
