# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Trees of closures: the emission of a shader, and the colors which are baked (the functions
bake_* and anari_link_bake of material.cpp).

A tree is a tuple: ("value", input), ("constant", color), ("product", color input, strength
input), ("principled", node), ("mix", factor input, a, b) or ("add", a, b). The branches of a mix
and a sum can be None, which is black.
"""

import numpy as np

from . import vec
from .color import mix_color

MAX_DEPTH = 64

PRINCIPLED_INPUTS = ("alpha", "emission_color", "emission_strength", "coat_weight", "coat_ior",
                     "coat_normal")


def emission_tree(output, depth=0):
    """Tree of the emission and background closures behind an output."""
    if output is None or depth > MAX_DEPTH:
        return None
    node = output.parent
    kind = node.type.name
    if kind in {"emission", "background_shader"}:
        return ("product", node.inputs["color"], node.inputs["strength"])
    if kind == "principled_bsdf":
        strength = node.inputs["emission_strength"]
        color = node.inputs["emission_color"]
        if ((strength.link is None and strength.value == 0.0) or
                (color.link is None and not any(color.value))):
            return None
        return ("principled", node)
    if kind in {"mix_closure", "add_closure"}:
        a = emission_tree(node.inputs["closure1"].link, depth + 1)
        b = emission_tree(node.inputs["closure2"].link, depth + 1)
        if a is None and b is None:
            return None
        if kind == "add_closure":
            return ("add", a, b)
        return ("mix", node.inputs["fac"], a, b)
    return None


def tree_inputs(tree):
    """The inputs the tree reads."""
    result = []
    stack = [tree]
    while stack:
        item = stack.pop()
        if item is None:
            continue
        kind = item[0]
        if kind == "value":
            result.append(item[1])
        elif kind == "product":
            result.extend(item[1:])
        elif kind == "principled":
            result.extend(item[1].inputs[name] for name in PRINCIPLED_INPUTS
                          if name in item[1].inputs)
        elif kind == "mix":
            result.append(item[1])
            stack.extend(item[2:])
        elif kind == "add":
            stack.extend(item[1:])
    return result


def _principled_emission(context, node):
    """Emission of a Principled BSDF, attenuated by its alpha and coat (principled_bsdf_emission).
    The albedo of the coat is the Fresnel reflectance, the kernel has it in lookup tables for all
    roughnesses. The attenuation by the sheen is left out."""
    def value(name):
        return context.input(node, name)

    emission = vec.scale(value("emission_color"), value("emission_strength"))
    weight = vec.saturate(value("alpha"))
    emission = vec.scale(emission, weight)
    coat_weight = np.maximum(value("coat_weight"), 0.0)
    if (coat_weight > 1e-5).any():
        ior = np.maximum(value("coat_ior"), 1.0)
        f = fresnel_dielectric_cos(vec.dot(context.chunk.I, value("coat_normal")), ior)
        emission = vec.scale(emission, vec.saturate(1.0 - coat_weight * f))
    return emission


def fresnel_dielectric_cos(cos_i, eta):
    c = np.abs(cos_i)
    g = eta * eta - 1.0 + c * c
    root = np.sqrt(np.maximum(g, 0.0))
    a = (root - c) / (root + c)
    b = (c * (root + c) - 1.0) / (c * (root - c) + 1.0)
    # Without a refracted component there is total internal reflection.
    return np.where(g > 0.0, 0.5 * a * a * (1.0 + b * b), np.float32(1.0))


def evaluate_tree(context, tree):
    """Color of a tree, None for black."""
    if tree is None:
        return None
    kind = tree[0]
    if kind == "value":
        return _as_color(context.socket(tree[1]))
    if kind == "constant":
        return vec.const3(tree[1])
    if kind == "product":
        return vec.scale(context.socket(tree[1]), context.socket(tree[2]))
    if kind == "principled":
        return _principled_emission(context, tree[1])
    if kind == "add":
        a = evaluate_tree(context, tree[1])
        b = evaluate_tree(context, tree[2])
        if a is None or b is None:
            return b if a is None else a
        return vec.add(a, b)
    factor = vec.saturate(context.socket(tree[1]))
    a = evaluate_tree(context, tree[2])
    b = evaluate_tree(context, tree[3])
    if a is None and b is None:
        return None
    if a is None:
        return vec.scale(b, factor)
    if b is None:
        return vec.scale(a, 1.0 - factor)
    return mix_color("mix", factor, a, b)


def _as_color(value):
    return value if isinstance(value, tuple) else (value, value, value)


# ------------------------------------------------------------------------------------------------
# Baking.

def _bake_color(output, emission, depth=0):
    """Tree of the color of the closures behind an output, mixed like the closures are."""
    if output is None or depth > 16:
        return None
    node = output.parent
    kind = node.type.name
    combines = kind in {"mix_closure", "add_closure"}
    if emission:
        if kind == "emission":
            return ("product", node.inputs["color"], node.inputs["strength"])
        if not combines:
            # A shader which does not emit.
            return None
    else:
        if kind == "principled_bsdf":
            return ("value", node.inputs["base_color"])
        if kind in {"emission", "transparent_bsdf", "ray_portal_bsdf", "holdout"}:
            # No color of their own: the one of the shader they are combined with.
            return None
    if combines:
        in_a = node.inputs["closure1"].link
        in_b = node.inputs["closure2"].link
        a = _bake_color(in_a, emission, depth + 1)
        b = _bake_color(in_b, emission, depth + 1)
        if a is None and b is None:
            return None
        if kind == "add_closure":
            # The sum of two emissions is not supported, one of them is used.
            return b if a is None else a
        if emission:
            # A shader without emission mixes in black: the weight of the other one.
            a = a or ("constant", (0.0, 0.0, 0.0))
            b = b or ("constant", (0.0, 0.0, 0.0))
        elif a is None or b is None:
            return b if a is None else a
        elif depends_on_view(node.inputs["fac"].link):
            # A Fresnel or facing factor: the dielectric of a diffuse and a glossy shader, whose
            # color is the one of the diffuse shader.
            return b if in_a.parent.type.name in {"glossy_bsdf", "metallic_bsdf"} else a
        return ("mix", node.inputs["fac"], a, b)
    color = node.inputs.get("color")
    return None if color is None else ("value", color)


_VIEW_OUTPUTS = {"geometry": {"incoming", "backfacing"},
                 "texture_coordinate": {"camera", "window", "reflection"}}


def _depends(output, types, outputs, ignored=frozenset()):
    """Whether an output depends on nodes of the types, or on one of the named outputs."""
    seen = set()
    stack = [output]
    while stack:
        item = stack.pop()
        if item is None:
            continue
        node = item.parent
        kind = node.type.name
        if kind in ignored:
            continue
        if kind in types or item.name in outputs.get(kind, ()):
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(sock.link for sock in node.inputs.values())
    return False


def depends_on_view(output):
    """Whether an output depends on the direction the surface is seen from."""
    return _depends(output, {"layer_weight", "fresnel", "light_path", "camera_info"},
                    _VIEW_OUTPUTS)


def depends_on_path(output):
    """Whether an output depends on the path or the camera: what has no value at all where a
    shader is evaluated for baking. Layer Weight and Fresnel nodes are not counted, they get a
    typical value."""
    return _depends(output, {"light_path", "camera_info"}, _VIEW_OUTPUTS,
                    {"layer_weight", "fresnel"})


def fixed_view_value(output, cosine=2.0 / 3.0):
    """The value of an output of a Layer Weight or Fresnel node for a typical direction of view
    (the mean cosine of a surface which is seen from all sides), None for other nodes."""
    node = output.parent
    kind = node.type.name
    if kind not in {"layer_weight", "fresnel"}:
        return None

    def constant(name, default):
        sock = node.inputs.get(name)
        return sock.value if sock is not None and sock.link is None else default

    def fresnel(eta):
        g = eta * eta - 1.0 + cosine * cosine
        if g <= 0.0:
            return 1.0
        g = g ** 0.5
        a = (g - cosine) / (g + cosine)
        b = (cosine * (g + cosine) - 1.0) / (cosine * (g - cosine) + 1.0)
        return 0.5 * a * a * (1.0 + b * b)

    if kind == "fresnel":
        return fresnel(max(constant("IOR", 1.5), 1e-5))
    blend = constant("blend", 0.5)
    if output.name == "fresnel":
        return fresnel(1.0 / max(1.0 - blend, 1e-5))
    facing = cosine
    if blend != 0.5:
        blend = min(max(blend, 0.0), 1.0 - 1e-5)
        blend = 2.0 * blend if blend < 0.5 else 0.5 / (1.0 - blend)
        facing = facing ** blend
    return 1.0 - facing


def _tree_outputs(tree):
    return [sock.link for sock in tree_inputs(tree) if sock.link is not None]


def tree_depends_on_view(tree):
    return any(depends_on_view(output) for output in _tree_outputs(tree))


def bake_tree(surface, mode):
    """What anari_link_bake links for a mode "base_color", "emission" or "mask": a tree, or None
    when there is nothing to bake (a constant, no such closure, or it depends on the path)."""
    output = surface.link
    if output is None:
        return None
    if mode == "mask":
        node = output.parent
        if node.type.name != "mix_closure":
            return None
        tree = ("value", node.inputs["fac"])
    else:
        tree = _bake_color(output, mode == "emission")
    if tree is None or (tree[0] == "value" and tree[1].link is None) or tree[0] == "constant":
        return None
    if any(depends_on_path(link) for link in _tree_outputs(tree)):
        return None
    # The output itself is not replaced, only what feeds nodes behind it.
    if (tree[0] == "value" and
            tree[1].link.parent.type.name in {"layer_weight", "fresnel"}):
        return None
    return tree
