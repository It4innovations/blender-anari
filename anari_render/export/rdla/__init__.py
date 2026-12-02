# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""The writer of graph_rdla.py: a Cycles shader graph as MoonRay scene objects in RDLA.

``float3``: 32-bit arithmetic as the C++ code has it. ``values``: values, operations and maps.
``nodes``, ``math_nodes``, ``textures``, ``sky``: value nodes. ``normals``: bump and normal maps.
``closures``, ``material``: the closures and the material made of them. ``writer``: all together.

MSVC evaluates the arguments of a call from right to left. Where several arguments write objects,
request attribute slots or add notes, the temporaries here are made in this order, so that the
text is the one of the C++ writer.
"""
