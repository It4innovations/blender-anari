# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Evaluation of shader graphs with numpy, where the internal renderer runs the kernel of Cycles:
the world baked to an image, colors of surfaces baked to textures, the emission of lights.

The formulas and hash functions are the ones of the kernel (SVM), in float32.
"""

from . import evaluator
from .color import ColorSpace
from .evaluator import CHUNK, MAX_THREADS
from .points import BACKGROUND, LIGHT, SURFACE, Points, equirectangular_directions

__all__ = ("BACKGROUND", "CHUNK", "ColorSpace", "LIGHT", "MAX_THREADS", "Points", "SURFACE",
           "equirectangular_directions", "evaluate", "evaluate_base_color", "evaluate_emission")


def evaluate(graph, inputs, points, images=None, color_space=None, fix_view=False, threads=None):
    """Values of the given ShaderInputs (linked or not) at the points, a list of arrays.

    Floats are (n,) float32, ints (n,) int32, colors, vectors, points and normals (n, 3) float32.
    Unlinked inputs get their default links (texture coordinates, normal ...) as
    ShaderGraph::default_inputs makes them. Graphs may be simplified or not.

    `images` is an object with ``get(image_ref)``, the pixels of images (see sync.images): None or
    an object with `pixels`, (h, w, 4), uint8 or float32, the bottom row first, with the alpha
    the kernel has (associated, unless the alpha type of the node is another one), and `srgb`. For
    UDIM images also ``get_tile(image_ref, number)`` where it exists.

    With `fix_view` inputs linked to Fresnel and Layer Weight nodes get the value of a typical
    direction of view, as bake_fix_view of material.cpp does. `color_space` is a ColorSpace of the
    scene linear space, the one of the graph when there is none. Errors in nodes are logged, they
    and unknown nodes have zero as result.
    """
    return evaluator.evaluate(graph, inputs, points, images, color_space, fix_view, threads)


def evaluate_emission(graph, surface, points, images=None, color_space=None, threads=None):
    """Sum (n, 3) of the emission and background closures behind the surface input of an output,
    with the weights of mix closures: the radiance of worlds, lights and emissive surfaces. Values
    which are not finite are zero."""
    return evaluator.evaluate_emission(graph, surface, points, images, color_space, threads)


def evaluate_base_color(graph, surface, points, images=None, mode="base_color", color_space=None,
                        threads=None):
    """What anari_link_bake of material.cpp links for baking, (n, 3): the color of the closures
    ("base_color"), the emission ("emission") or the factor of the mix ("mask"). The graph is not
    changed. None when there is nothing to bake: it is constant, the surface has no such closure,
    or it depends on the path or the camera."""
    return evaluator.evaluate_base_color(graph, surface, points, images, mode, color_space,
                                         threads)
