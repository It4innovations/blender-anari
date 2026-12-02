# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import sys

import numpy as np

from ..graph_source import FORMAT_RDLA
from .material import MaterialWriter

# A node of the graph takes several frames of the stack. Python functions do not use the stack of
# the process, long chains of nodes only need a higher limit.
RECURSION_LIMIT = 50000


class RdlaWriter(MaterialWriter):

    def write(self):
        graph = self.shader.graph
        if graph is None:
            return False
        surface = graph.output.inputs.get("surface")
        if surface is None or surface.link is None:
            return False

        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(limit, RECURSION_LIMIT))
        try:
            # Values which are not finite are handled where they matter, as in the C++ code.
            with np.errstate(all="ignore"):
                root = self.root_material(surface.link)
                self.write_emitter(surface.link)
        finally:
            sys.setrecursionlimit(limit)

        source = self.source
        source.format = FORMAT_RDLA
        source.text = "".join(
            obj.expr + " {\n" + obj.body + "}\n" for obj in self.objects)
        source.material_name = root
        source.graph = graph
        return True
