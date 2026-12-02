# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""A material, light or world with its shader graph: what `ccl::Shader` is for Cycles."""

from __future__ import annotations

import numpy as np

from ..graph.ir import LINK_TEXTURE_UV

# The setting of the material, by the names of the Cycles XML dialect.
EMISSION_SAMPLING = {
    'NONE': "none",
    'AUTO': "auto",
    'FRONT': "front",
    'BACK': "back",
    'FRONT_BACK': "front_back",
}


def _estimate_emission(output):
    """Port of output_estimate_emission: the size of the emission, for some kinds of nodes."""
    if output is None:
        return np.zeros(3)
    node = output.parent
    name = node.type.name
    if name in {"emission", "background_shader", "principled_bsdf"}:
        principled = name == "principled_bsdf"
        color = node.input("emission_color" if principled else "color")
        strength = node.input("emission_strength" if principled else "strength")
        estimate = np.ones(3)
        if color.link is None:
            estimate = estimate * np.asarray(color.value, dtype=np.float64)
        if strength.link is not None:
            estimate = estimate * _estimate_emission(strength.link)
        else:
            estimate = estimate * float(strength.value)
        return estimate
    if name in {"light_falloff", "ies_light"}:
        strength = node.input("strength")
        if strength.link is not None:
            return _estimate_emission(strength.link)
        return np.full(3, float(strength.value))
    if name in {"add_closure", "mix_closure"}:
        a = _estimate_emission(node.input("closure1").link)
        b = _estimate_emission(node.input("closure2").link)
        if name == "add_closure":
            return a + b
        fac = node.input("fac")
        if fac.link is not None:
            return a + b
        return (1.0 - float(fac.value)) * a + float(fac.value) * b

    # Other nodes, for which all we can determine is if they have emission or not.
    if output.type == "closure":
        estimate = np.ones(3) if name in {"principled_volume", "volume_emission"} else np.zeros(3)
        for sock in node.inputs.values():
            if sock.type == "closure" and sock.link is not None:
                estimate = estimate + _estimate_emission(sock.link)
        return estimate
    return np.ones(3)


class Shader:
    def __init__(self, name, kind):
        self.name = name
        # "surface", "light" or "world".
        self.kind = kind
        # Evaluated data-block; only valid during the synchronization.
        self.blender_id = None
        self.graph = None
        self.pass_id = 0
        self.displacement_method = "bump"
        self.use_transparent_shadow = True
        self.use_bump_map_correction = True
        self.volume_sampling_method = "multiple_importance"
        self.volume_interpolation_method = "linear"
        self.volume_step_rate = 1.0
        self.emission_sampling_method = "auto"
        self.emission_sampling = "none"
        self.has_surface = True
        self.has_volume = False
        self.has_displacement = False
        self.needs_tangent = False
        # The graph reads the default UV map or the default color attribute.
        self.uses_uv = True
        self.uses_color = True
        self.is_animated = False
        self.warnings = []

    def set_graph(self, graph):
        """The simplified graph."""
        self.graph = graph
        inputs = graph.output.inputs
        self.has_surface = inputs["surface"].link is not None
        self.has_volume = inputs["volume"].link is not None
        self.has_displacement = inputs["displacement"].link is not None
        self.needs_tangent = False
        self.is_animated = False
        for node in graph.nodes:
            if node.type.name == "normal_map" and node["space"] == "tangent":
                self.needs_tangent = True
            elif node.type.name == "tangent":
                self.needs_tangent = True
            if node.image is not None and getattr(node.image, "animated", False):
                self.is_animated = True
        self._find_attributes()
        self._estimate_emission()

    def _find_attributes(self):
        """Whether the default UV map and color attribute are read, like the attribute requests of
        Cycles. In doubt they are."""
        self.uses_uv = self.needs_tangent
        self.uses_color = False
        for node in self.graph.nodes:
            name = node.type.name
            if name in {"uvmap", "tangent", "normal_map", "vector_displacement", "wireframe"}:
                self.uses_uv = True
            elif name == "texture_coordinate":
                # The outputs are only looked at: a graph which reads none is as good as the UV.
                output = node.output("UV")
                self.uses_uv = self.uses_uv or output is None or bool(output.links)
            elif name in {"vertex_color", "attribute"}:
                self.uses_color = True
                self.uses_uv = self.uses_uv or name == "attribute"
            else:
                for sock in node.inputs.values():
                    if sock.socket.flags & LINK_TEXTURE_UV and sock.link is None:
                        self.uses_uv = True

    def _estimate_emission(self):
        link = self.graph.output.inputs["surface"].link
        estimate = _estimate_emission(link)
        if not np.any(estimate):
            self.emission_sampling = "none"
        elif self.emission_sampling_method == "auto":
            # Lower importance of emission nodes from automatic value or color to shader
            # conversion, as these are likely used for previewing.
            scale = 1.0
            if link is not None and link.parent.type.name == "emission" and \
                    link.parent.from_auto_conversion:
                scale = 0.1
            largest = float(np.abs(estimate * scale).max())
            self.emission_sampling = "both" if largest > 0.5 else "none"
        else:
            self.emission_sampling = {"front_back": "both"}.get(
                self.emission_sampling_method, self.emission_sampling_method)

    def attribute_names(self):
        """Names of the mesh attributes the graph reads."""
        names = set()
        if self.graph is not None:
            for node in self.graph.nodes:
                for key in ("attribute", "layer_name"):
                    value = node.values.get(key)
                    if value:
                        names.add(value)
        return names

    def __repr__(self):
        return "<Shader {!r}>".format(self.name)
