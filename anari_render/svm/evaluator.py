# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Evaluation of graphs for chunks of points, on several threads."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..graph import ir
from . import closures, nodes, vec
from .color import ColorSpace

log = logging.getLogger("anari_render")

# Smaller chunks fit better in the caches of the CPU, but the threads wait for each other then: they
# need the interpreter between the operations of numpy. Measured with a noise texture on a million
# points, 8 threads: 4.0 s with chunks of 1 << 15 (as slow as one thread), 2.2 s with 1 << 16 and
# 1.1 s with 1 << 17. Callers with many points pass them in batches of `BATCH`, not in smaller
# ones: fewer points are fewer chunks, for fewer threads.
CHUNK = 1 << 17
MIN_CHUNK = 1 << 16
MAX_THREADS = 8
BATCH = CHUNK * MAX_THREADS

VECTOR_TYPES = frozenset(("color", "vector", "point", "normal", "point2"))
INT_TYPES = frozenset(("int", "uint", "uint64", "boolean"))

_reported = set()


def report_once(key, message):
    if key not in _reported:
        _reported.add(key)
        log.warning(message)


class Program:
    """What is the same for all points: the order of the nodes, tables and images."""

    def __init__(self, graph, images, color_space, fix_view):
        self.graph = graph
        self.images = images
        self.space = color_space or ColorSpace.of_graph(graph)
        self.fix_view = fix_view
        # Nodes in the order of evaluation and the names of their outputs which are used.
        self.order = []
        self.needed = {}
        self.data = {}

    def add(self, *inputs):
        """Add the nodes these inputs depend on."""
        seen = set(self.order)
        stack = []
        for sock in inputs:
            self._use(sock, stack)
        while stack:
            node, ready = stack.pop()
            if ready:
                if node not in seen:
                    seen.add(node)
                    self.order.append(node)
                continue
            if node in seen:
                continue
            stack.append((node, True))
            for sock in node.inputs.values():
                if sock.type != "closure":
                    self._use(sock, stack)

    def _use(self, sock, stack):
        if sock.link is None:
            return
        if self.fix_view and closures.fixed_view_value(sock.link) is not None:
            return
        node = sock.link.parent
        self.needed.setdefault(node, set()).add(sock.link.name)
        stack.append((node, False))

    def prepare(self):
        """Compute what the nodes need once. Errors are reported by the node."""
        for node in self.order:
            function = nodes.PREPARE.get(node.type.name)
            if function is None or node in self.data:
                continue
            try:
                self.data[node] = function(self, node)
            except Exception as ex:
                report_once(("prepare", node.type.name, str(ex)),
                            "{!r} can't be evaluated: {!s}".format(node, ex))


class Context:
    """Evaluation of the nodes for one chunk of points."""

    def __init__(self, program, chunk):
        self.program = program
        self.graph = program.graph
        self.space = program.space
        self.chunk = chunk
        self.n = chunk.n
        self.values = {}
        self._texture_normal = None

    def need(self, node, name):
        return name in self.program.needed.get(node, ())

    def data(self, node):
        return self.program.data.get(node)

    def run(self):
        for node in self.program.order:
            function = nodes.EVALUATE.get(node.type.name)
            result = None
            if function is None:
                report_once(("unknown", node.type.name),
                            "nodes of type {:s} can't be evaluated".format(node.type.name))
            else:
                try:
                    result = function(self, node)
                except Exception as ex:
                    report_once(("error", node.type.name, str(ex)),
                                "{!r} can't be evaluated: {!s}".format(node, ex))
                    log.debug("error in %r", node, exc_info=True)
            self.values[node] = result or {}

    def output(self, output):
        """Value of an output: a float or a vector, as the type of the socket says."""
        value = self.values.get(output.parent, {}).get(output.name)
        if output.type in VECTOR_TYPES:
            if value is None:
                return vec.ZERO3
            return value if isinstance(value, tuple) else (value, value, value)
        if value is None:
            return vec.ZERO
        return value

    def input(self, node, name):
        """Value of an input, by the type of the socket."""
        return self.socket(node.inputs[name]) if name in node.inputs else self._unlinked(
            node.values[name], node.type.input_by_name[name].type)

    def socket(self, sock):
        link = sock.link
        if link is not None:
            if self.program.fix_view:
                fixed = closures.fixed_view_value(link)
                if fixed is not None:
                    value = vec.const(fixed)
                    return (value, value, value) if sock.type in VECTOR_TYPES else value
            return self._convert(self.output(link), link.type, sock.type)
        value = self._default(sock)
        if value is not None:
            return value
        return self._unlinked(sock.value, sock.type)

    def _unlinked(self, value, type):
        if type in VECTOR_TYPES:
            if value is None:
                return vec.ZERO3
            value = tuple(value)
            return vec.const3(value + (0.0,) * (3 - len(value)))
        if type in INT_TYPES:
            return np.array([int(value or 0)], np.int32)
        if type == "float":
            return vec.const(value)
        return vec.ZERO

    def _convert(self, value, from_type, to_type):
        """Links of different types have a convert node, unless they were made without one."""
        if to_type in VECTOR_TYPES:
            if from_type in VECTOR_TYPES:
                return value
            value = value.astype(np.float32, copy=False)
            return (value, value, value)
        if from_type in VECTOR_TYPES:
            value = self.space.to_gray(value) if from_type == "color" else vec.average(value)
        if to_type in INT_TYPES:
            return value if value.dtype == np.int32 else value.astype(np.int32)
        return value.astype(np.float32, copy=False)

    def _default(self, sock):
        """Value of an unlinked input by its flags, as ShaderGraph::default_inputs links it."""
        flags = sock.socket.flags
        if not flags:
            return None
        chunk = self.chunk
        if flags & ir.LINK_TEXTURE_GENERATED:
            return nodes.texture_generated(chunk)
        if flags & ir.LINK_TEXTURE_NORMAL:
            return chunk.normal_to_object(chunk.N)
        if flags & ir.LINK_TEXTURE_UV:
            return chunk.vector("uv") or vec.ZERO3
        if flags & ir.LINK_TEXTURE_INCOMING:
            return chunk.normal_to_object(chunk.I)
        if flags & ir.LINK_INCOMING:
            return chunk.I
        if flags & ir.LINK_NORMAL:
            return chunk.N
        if flags & ir.LINK_POSITION:
            return chunk.P
        if flags & ir.LINK_TANGENT:
            return nodes.primitive_tangent(chunk)
        return None


def _threads(threads, chunks):
    if threads is None:
        threads = min(MAX_THREADS, os.cpu_count() or 1)
    return max(1, min(threads, chunks))


def run_chunks(program, points, function, threads=None):
    """Call `function(context, begin, end)` for all chunks of the points."""
    size = min(max(points.n // MAX_THREADS + 1, MIN_CHUNK), CHUNK)
    ranges = [(i, min(i + size, points.n)) for i in range(0, points.n, size)]

    def run(item):
        # The state for errors belongs to the thread.
        with np.errstate(all="ignore"):
            context = Context(program, points.subset(*item))
            context.run()
            function(context, *item)

    threads = _threads(threads, len(ranges))
    if threads <= 1:
        for item in ranges:
            run(item)
        return
    with ThreadPoolExecutor(threads) as executor:
        for _ in executor.map(run, ranges):
            pass


def make_program(graph, inputs, images, color_space, fix_view=False):
    program = Program(graph, images, color_space, fix_view)
    program.add(*inputs)
    with np.errstate(all="ignore"):
        program.prepare()
    return program


def allocate(type, n):
    if type in VECTOR_TYPES:
        return np.zeros((n, 3), np.float32)
    return np.zeros(n, np.int32 if type in INT_TYPES else np.float32)


def store(target, begin, end, value):
    if isinstance(value, tuple):
        for i in range(3):
            target[begin:end, i] = value[i]
    else:
        target[begin:end] = value


def evaluate(graph, inputs, points, images=None, color_space=None, fix_view=False, threads=None):
    inputs = list(inputs)
    program = make_program(graph, inputs, images, color_space, fix_view)
    results = [allocate(sock.type, points.n) for sock in inputs]

    def finish(context, begin, end):
        for sock, target in zip(inputs, results):
            store(target, begin, end, context.socket(sock))

    run_chunks(program, points, finish, threads)
    return results


def evaluate_emission(graph, surface, points, images=None, color_space=None, threads=None):
    tree = closures.emission_tree(surface.link)
    result = np.zeros((points.n, 3), np.float32)
    if tree is None:
        return result
    program = make_program(graph, closures.tree_inputs(tree), images, color_space)

    def finish(context, begin, end):
        color = closures.evaluate_tree(context, tree)
        if color is not None:
            # As ensure_finite of the kernel.
            for i in range(3):
                result[begin:end, i] = np.where(np.isfinite(color[i]), color[i], np.float32(0.0))

    run_chunks(program, points, finish, threads)
    return result


def evaluate_base_color(graph, surface, points, images=None, mode="base_color", color_space=None,
                        threads=None):
    tree = closures.bake_tree(surface, mode)
    if tree is None:
        return None
    program = make_program(graph, closures.tree_inputs(tree), images, color_space,
                           closures.tree_depends_on_view(tree))
    result = np.zeros((points.n, 3), np.float32)

    def finish(context, begin, end):
        color = closures.evaluate_tree(context, tree)
        for i in range(3):
            result[begin:end, i] = color[i]

    run_chunks(program, points, finish, threads)
    return result
