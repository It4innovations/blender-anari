# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
# SPDX-FileCopyrightText: 2023-2026 Blender Authors
# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: Apache-2.0

"""Cameras of the scene and of the 3D viewport."""

from __future__ import annotations

import numpy as np

from . import data as sd


def _extent(projection, is_perspective):
    """Extent of the image in camera space (at distance 1) from a projection matrix."""
    p = np.array(projection, dtype=np.float64)
    if is_perspective:
        return ((-1.0 + p[0, 2]) / p[0, 0], (-1.0 + p[1, 2]) / p[1, 1],
                (1.0 + p[0, 2]) / p[0, 0], (1.0 + p[1, 2]) / p[1, 1])
    return ((-1.0 - p[0, 3]) / p[0, 0], (-1.0 - p[1, 3]) / p[1, 1],
            (1.0 - p[0, 3]) / p[0, 0], (1.0 - p[1, 3]) / p[1, 1])


def _matrix(camera_to_world):
    """Camera matrix as Cycles has it: without scale, looking along +Z."""
    matrix = np.array(camera_to_world, dtype=np.float64)[:3]
    result = np.empty((3, 4))
    result[:, :3] = sd.normalize(matrix[:, :3].T).T
    result[:, 2] *= -1.0
    result[:, 3] = matrix[:, 3]
    return result


def _set_panorama(result, camera, matrix_world):
    """Port of blender_camera_matrix: an environment camera which points in the direction of the
    positive X axis looks at the center of an environment texture."""
    result.type = "panorama"
    result.panorama_type = getattr(camera, "panorama_type", 'EQUIRECTANGULAR')
    matrix = np.array(matrix_world, dtype=np.float64)[:3]
    if result.panorama_type == 'MIRRORBALL':
        axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    else:
        axes = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    result.matrix = np.empty((3, 4))
    result.matrix[:, :3] = sd.normalize((matrix[:, :3] @ axes).T).T
    result.matrix[:, 3] = matrix[:, 3]


def _focal_distance(camera_object, camera, matrix):
    dof = camera.dof
    if dof.focus_object is None:
        return dof.focus_distance
    target = dof.focus_object.matrix_world
    if dof.focus_subtarget and dof.focus_object.pose:
        bone = dof.focus_object.pose.bones.get(dof.focus_subtarget)
        if bone is not None:
            target = target @ bone.matrix
    position = np.array(target, dtype=np.float64)[:3, 3]
    return abs(float((position - matrix[:, 3]) @ matrix[:, 2]))


def _set_lens(result, camera_object, camera):
    """Depth of field."""
    result.aperture_radius = 0.0
    if not camera.dof.use_dof or result.type == "panorama":
        return
    fstop = max(camera.dof.aperture_fstop, 1e-5)
    if camera.type == 'ORTHO':
        result.aperture_radius = 1.0 / (2.0 * fstop)
    else:
        result.aperture_radius = (camera.lens * 1e-3) / (2.0 * fstop)
    result.focus_distance = max(_focal_distance(camera_object, camera, result.matrix), 1e-5)


def from_object(camera_object, depsgraph, engine, width, height, pixel_aspect):
    """Camera of a final render."""
    result = sd.Camera()
    result.full_width = width
    result.full_height = height
    camera = camera_object.data
    matrix_world = camera_object.matrix_world
    if engine is not None:
        matrix_world = engine.camera_model_matrix(camera_object)
        matrix_world = np.array(matrix_world, dtype=np.float64).reshape(4, 4)
        if abs(matrix_world[3, 3] - 1.0) > 1e-6 or np.abs(matrix_world[3, :3]).max() > 1e-6:
            # Some versions return the columns.
            matrix_world = matrix_world.T
    result.matrix = _matrix(matrix_world)

    if camera.type == 'PANO':
        _set_panorama(result, camera, matrix_world)
        return result

    result.type = "orthographic" if camera.type == 'ORTHO' else "perspective"
    projection = camera_object.calc_matrix_camera(
        depsgraph, x=width, y=height, scale_x=pixel_aspect[0], scale_y=pixel_aspect[1])
    result.x0, result.y0, result.x1, result.y1 = _extent(projection, camera.type != 'ORTHO')
    if engine is not None and camera.type != 'ORTHO':
        shift = engine.camera_shift_x(camera_object) - camera.shift_x
        if shift:
            size = result.x1 - result.x0
            aspect = (width * pixel_aspect[0]) / (height * pixel_aspect[1])
            fit = size if aspect >= 1.0 else result.y1 - result.y0
            result.x0 += shift * fit
            result.x1 += shift * fit
    result.near_clip = camera.clip_start
    result.far_clip = camera.clip_end
    _set_lens(result, camera_object, camera)
    return result


def from_view(region, space, region_data, camera_object):
    """Camera of a 3D viewport. The window matrix has the zoom, offset and shift of the view."""
    result = sd.Camera()
    result.full_width = region.width
    result.full_height = region.height
    result.matrix = _matrix(region_data.view_matrix.inverted())
    in_camera = region_data.view_perspective == 'CAMERA' and camera_object is not None and \
        camera_object.type == 'CAMERA'
    if in_camera and camera_object.data.type == 'PANO':
        _set_panorama(result, camera_object.data, camera_object.matrix_world)
        return result

    is_perspective = region_data.is_perspective
    result.type = "perspective" if is_perspective else "orthographic"
    result.x0, result.y0, result.x1, result.y1 = _extent(region_data.window_matrix, is_perspective)
    if in_camera:
        camera = camera_object.data
        result.near_clip = camera.clip_start
        result.far_clip = camera.clip_end
        _set_lens(result, camera_object, camera)
    elif is_perspective:
        result.near_clip = space.clip_start
        result.far_clip = space.clip_end
    else:
        # The view of an orthographic viewport starts behind its position.
        half = space.clip_end * 0.5
        result.matrix = result.matrix.copy()
        result.matrix[:, 3] -= result.matrix[:, 2] * half
        result.near_clip = 0.0
        result.far_clip = half * 2.0
    return result
