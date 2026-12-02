# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Parts of the MaterialX export of shader graphs, see export/graph_materialx.py.

``values``: values of the document (constants and node outputs) and the nodes made of them,
with constant folding. ``nodes``: the value nodes of Cycles. ``closures``: the closures and the
surface shader of the material. ``tables``: ramps and curves as piecewise linear functions.
"""
