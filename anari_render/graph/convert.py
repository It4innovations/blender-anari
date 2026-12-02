# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Links with automatic conversion, port of ``ShaderGraph::connect``."""

from __future__ import annotations

import logging

from . import ir

log = logging.getLogger(__name__)


def connect(graph, from_output, to_input):
    """Link two sockets, with a convert node in between when their types differ."""
    if to_input.link is not None:
        log.debug("Graph connect: input already connected.")
        return

    if from_output.type == to_input.type:
        # Types match, just connect.
        to_input.link = from_output
        from_output.links.append(to_input)
        return

    # Can't do automatic conversion from closure.
    if from_output.type == "closure":
        log.debug("Shader graph connect: can only connect closure to closure (%s.%s to %s.%s)",
                  from_output.parent.name, from_output.ui_name,
                  to_input.parent.name, to_input.ui_name)
        return

    # Add automatic conversion node in case of type mismatch.
    if to_input.type == "closure":
        node = graph.add("emission")
        node.from_auto_conversion = True
        node["color"] = (1.0, 1.0, 1.0)
        node["strength"] = 1.0
        # Connect float inputs to Strength to save an additional Value->Color conversion.
        convert_in = node.inputs["strength" if from_output.type == "float" else "color"]
    else:
        name = "convert_{:s}_to_{:s}".format(from_output.type, to_input.type)
        if name not in ir.NodeType.registry:
            log.debug("Shader graph connect: no conversion from %s to %s",
                      from_output.type, to_input.type)
            return
        node = graph.add(name)
        convert_in = next(iter(node.inputs.values()))

    connect(graph, from_output, convert_in)
    connect(graph, next(iter(node.outputs.values())), to_input)
