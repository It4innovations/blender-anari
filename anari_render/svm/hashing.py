# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Hash functions of the kernel (util/hash.h): Jenkins lookup3 and PCG."""

import numpy as np

INCL_SCALE = 1.0 / 4294967296.0  # 1 / float(0xFFFFFFFF)
PCG_SCALE = 1.0 / 2147483648.0  # 1 / float(0x7FFFFFFF)


def float_bits(x):
    """Bits of floats, __float_as_uint."""
    return np.asarray(x, np.float32).view(np.uint32)


def _final(a, b, c):
    """Last step of lookup3, in place. Returns c."""
    t = np.empty_like(c)
    s = np.empty_like(c)
    left = np.left_shift
    right = np.right_shift
    merge = np.bitwise_or
    xor = np.bitwise_xor
    subtract = np.subtract
    for x, y, k in ((c, b, 14), (a, c, 11), (b, a, 25), (c, b, 16), (a, c, 4), (b, a, 14),
                    (c, b, 24)):
        xor(x, y, out=x)
        left(y, k, out=t)
        right(y, 32 - k, out=s)
        merge(t, s, out=t)
        subtract(x, t, out=x)
    return c


def _rot(x, k):
    return (x << k) | (x >> (32 - k))


def _start(count, *arrays):
    """Arrays of the same shape, with the first value of lookup3 added."""
    first = (0xdeadbeef + (count << 2) + 13) & 0xffffffff
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    result = []
    for a in arrays:
        start = np.full(shape, first, np.uint32)
        np.add(start, a, out=start)
        result.append(start)
    return result


def _first(like, count):
    return np.full(like.shape, (0xdeadbeef + (count << 2) + 13) & 0xffffffff, np.uint32)


def hash_uint(kx):
    a, = _start(1, kx)
    return _final(a, _first(a, 1), _first(a, 1))


def hash_uint2(kx, ky):
    a, b = _start(2, kx, ky)
    return _final(a, b, _first(a, 2))


def hash_uint3(kx, ky, kz):
    a, b, c = _start(3, kx, ky, kz)
    return _final(a, b, c)


def hash_uint4(kx, ky, kz, kw):
    a, b, c = _start(4, kx, ky, kz)
    a -= c
    a ^= _rot(c, 4)
    c += b
    b -= a
    b ^= _rot(a, 6)
    a += c
    c -= b
    c ^= _rot(b, 8)
    b += a
    a -= c
    a ^= _rot(c, 16)
    c += b
    b -= a
    b ^= _rot(a, 19)
    a += c
    c -= b
    c ^= _rot(b, 4)
    b += a
    a += kw
    return _final(a, b, c)


HASH_UINT = (None, hash_uint, hash_uint2, hash_uint3, hash_uint4)


def uint_to_float(h):
    r = h.astype(np.float32)
    r *= np.float32(INCL_SCALE)
    return r


def hash_floats(*k):
    """Hash of one to four floats to a float in [0, 1], hash_float*_to_float."""
    return uint_to_float(HASH_UINT[len(k)](*(float_bits(x) for x in k)))


_F1 = np.array([1.0], np.float32)
_F2 = np.array([2.0], np.float32)


def hash_float_to_float3(k):
    return (hash_floats(k), hash_floats(k, _F1), hash_floats(k, _F2))


def hash_float2_to_float3(x, y):
    return (hash_floats(x, y), hash_floats(x, y, _F1), hash_floats(x, y, _F2))


def hash_float3_to_float3(x, y, z):
    return (hash_floats(x, y, z), hash_floats(x, y, z, _F1), hash_floats(x, y, z, _F2))


def hash_float4_to_float3(x, y, z, w):
    return (hash_floats(x, y, z, w), hash_floats(z, x, w, y), hash_floats(w, z, y, x))


def _pcg_start(values):
    shape = np.broadcast_shapes(*(v.shape for v in values))
    result = []
    for v in values:
        r = np.empty(shape, np.int32)
        np.multiply(v, 1664525, out=r)
        r += 1013904223
        result.append(r)
    return result


def _pcg_end(values):
    result = []
    for v in values:
        v &= 0x7fffffff
        f = v.astype(np.float32)
        f *= np.float32(PCG_SCALE)
        result.append(f)
    return result


def hash_int2_to_float2(kx, ky):
    x, y = _pcg_start((kx, ky))
    t = np.empty_like(x)
    multiply = np.multiply
    x += multiply(y, 1664525, out=t)
    y += multiply(x, 1664525, out=t)
    x ^= np.right_shift(x, 16, out=t)
    y ^= np.right_shift(y, 16, out=t)
    x += multiply(y, 1664525, out=t)
    y += multiply(x, 1664525, out=t)
    return _pcg_end((x, y))


def hash_int3_to_float3(kx, ky, kz):
    x, y, z = _pcg_start((kx, ky, kz))
    t = np.empty_like(x)
    multiply = np.multiply
    x += multiply(y, z, out=t)
    y += multiply(z, x, out=t)
    z += multiply(x, y, out=t)
    for v in (x, y, z):
        v ^= np.right_shift(v, 16, out=t)
    x += multiply(y, z, out=t)
    y += multiply(z, x, out=t)
    z += multiply(x, y, out=t)
    return _pcg_end((x, y, z))


def hash_int4_to_float4(kx, ky, kz, kw):
    x, y, z, w = _pcg_start((kx, ky, kz, kw))
    t = np.empty_like(x)
    multiply = np.multiply
    for i in range(2):
        x += multiply(y, w, out=t)
        y += multiply(z, x, out=t)
        z += multiply(x, y, out=t)
        w += multiply(y, z, out=t)
        if i == 0:
            for v in (x, y, z, w):
                v ^= np.right_shift(v, 16, out=t)
    return _pcg_end((x, y, z, w))


def dense_cells(cells, pad_low, pad_high, max_cells):
    """Grid with all integer cells (plus a border) when it has at most `max_cells` cells.

    Returns the base index of every point in the flattened grid, the strides of the dimensions
    and the coordinates of the cells of the grid, or None. Noise textures are evaluated for many
    more points than they have cells: hashes are computed once per cell then.
    """
    lows = []
    sizes = []
    total = 1
    for c in cells:
        low = int(c.min()) - pad_low
        size = int(c.max()) + pad_high + 1 - low
        lows.append(low)
        sizes.append(size)
        total *= size
        if total > max_cells:
            return None
    # Cells at the end of the range of integers wrap around.
    if any(low < -2000000000 or low + size > 2000000000 for low, size in zip(lows, sizes)):
        return None
    strides = []
    stride = 1
    for size in sizes:
        strides.append(stride)
        stride *= size
    index = None
    for c, low, stride in zip(cells, lows, strides):
        part = c - low
        part *= stride
        index = part if index is None else index + part
    grid = np.arange(total, dtype=np.int64)
    coordinates = []
    for low, size, stride in zip(lows, sizes, strides):
        coordinates.append(((grid // stride) % size + low).astype(np.int32))
    return index.astype(np.intp), strides, coordinates
