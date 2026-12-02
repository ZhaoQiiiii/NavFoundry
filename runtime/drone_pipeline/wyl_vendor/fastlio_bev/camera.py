"""FAST-LIO paired BEV: camera responsibilities."""

import argparse
import math
import numpy as np

from fastlio_bev.geometry import (
    normalize,
    pose_body_axes,
    rotate_vector_around_axis,
)


def rear45_camera(pose, args):
    _, forward, up = pose_body_axes(pose)
    yaw_offset = float(getattr(args, "rear45_yaw_offset_deg", 0.0))
    if abs(yaw_offset) > 1e-9:
        forward = rotate_vector_around_axis(forward, up, yaw_offset)
        forward = normalize(forward - np.dot(forward, up) * up, forward)

    drone_position = np.asarray(pose["position"], dtype=np.float32)
    camera_back = max(0.0, float(args.rear45_camera_back))
    camera_height = float(args.rear45_camera_height)
    target_forward = max(0.0, float(args.rear45_camera_target_forward))
    camera_position = drone_position - forward * camera_back + up * camera_height
    target = drone_position + forward * target_forward
    camera_forward = normalize(target - camera_position, forward)
    camera_right = normalize(np.cross(camera_forward, up), [0.0, -1.0, 0.0])
    camera_up = normalize(np.cross(camera_right, camera_forward), up)

    pitch = math.radians(float(args.rear45_over_shoulder_pitch_deg))
    if abs(pitch) > 1e-12:
        camera_forward = normalize(
            math.cos(pitch) * camera_forward - math.sin(pitch) * camera_up,
            camera_forward,
        )
        camera_right = normalize(np.cross(camera_forward, up), camera_right)
        camera_up = normalize(np.cross(camera_right, camera_forward), camera_up)
    return camera_position, camera_forward, camera_right, camera_up


def resolve_rear45_camera_collision(chunks, pose, args):
    """Return render arguments with a collision-safe over-shoulder camera.

    ``rear45_camera_collision_radius`` models the camera as a sphere swept from
    the drone position to the nominal camera position.  The first point-cloud
    obstacle intersecting that swept volume shortens both the configured back
    offset and height by the same ratio, keeping the adjusted camera on the
    original drone-to-camera line.  A non-positive radius disables adjustment.
    """
    camera_args = argparse.Namespace(**vars(args))
    radius = max(
        0.0, float(getattr(args, "rear45_camera_collision_radius", 0.0))
    )
    drone_position = np.asarray(pose["position"], dtype=np.float32)
    nominal_position, _, _, _ = rear45_camera(pose, args)
    segment = nominal_position - drone_position
    nominal_distance = float(np.linalg.norm(segment))
    collision = {
        "adjusted": False,
        "collision_points": 0,
        "nominal_distance": nominal_distance,
        "effective_distance": nominal_distance,
        "obstacle_distance": -1.0,
    }
    if radius <= 0.0 or nominal_distance <= 1e-6:
        return camera_args, collision

    direction = segment / nominal_distance
    radius_squared = radius * radius
    bounds_min = np.minimum(drone_position, nominal_position) - radius
    bounds_max = np.maximum(drone_position, nominal_position) + radius
    nearest_entry = math.inf
    nearest_obstacle = math.inf
    collision_points = 0

    for chunk in chunks:
        chunk = np.asarray(chunk)
        if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] < 3:
            continue
        xyz = np.asarray(chunk[:, :3], dtype=np.float32)
        finite = np.all(np.isfinite(xyz), axis=1)
        in_bounds = (
            finite
            & (xyz[:, 0] >= bounds_min[0])
            & (xyz[:, 0] <= bounds_max[0])
            & (xyz[:, 1] >= bounds_min[1])
            & (xyz[:, 1] <= bounds_max[1])
            & (xyz[:, 2] >= bounds_min[2])
            & (xyz[:, 2] <= bounds_max[2])
        )
        if not np.any(in_bounds):
            continue

        relative = xyz[in_bounds] - drone_position.reshape(1, 3)
        along = relative @ direction
        distance_squared = np.einsum("ij,ij->i", relative, relative)
        perpendicular_squared = np.maximum(
            0.0, distance_squared - along * along
        )
        within_radius = perpendicular_squared <= radius_squared
        if not np.any(within_radius):
            continue

        half_chord = np.sqrt(
            np.maximum(0.0, radius_squared - perpendicular_squared)
        )
        entry = along - half_chord
        exit_distance = along + half_chord
        intersects_path = (
            within_radius
            & (along > 0.0)
            & (entry < nominal_distance)
            & (exit_distance > 0.0)
        )
        if not np.any(intersects_path):
            continue

        candidate_entries = entry[intersects_path]
        candidate_along = along[intersects_path]
        collision_points += int(candidate_entries.size)
        local_index = int(np.argmin(candidate_entries))
        if float(candidate_entries[local_index]) < nearest_entry:
            nearest_entry = float(candidate_entries[local_index])
            nearest_obstacle = float(candidate_along[local_index])

    collision["collision_points"] = collision_points
    if not math.isfinite(nearest_entry):
        return camera_args, collision

    safety_epsilon = min(0.01, max(1e-4, 0.01 * radius))
    effective_distance = max(
        0.0, min(nominal_distance, nearest_entry - safety_epsilon)
    )
    if effective_distance >= nominal_distance - 1e-6:
        return camera_args, collision

    scale = effective_distance / nominal_distance
    camera_args.rear45_camera_back = float(args.rear45_camera_back) * scale
    camera_args.rear45_camera_height = float(args.rear45_camera_height) * scale
    collision.update(
        {
            "adjusted": True,
            "effective_distance": effective_distance,
            "obstacle_distance": nearest_obstacle,
        }
    )
    return camera_args, collision


def rear45_intrinsics(args):
    """Return the exact focal length and principal point used for rendering."""
    width = int(args.image_width)
    height = int(args.image_height)
    margin = int(args.image_margin)
    inner_width = max(1, width - 2 * margin)
    fov = math.radians(float(args.rear45_fov_deg))
    focal = 0.5 * inner_width / max(1e-6, math.tan(0.5 * fov))
    center_x = 0.5 * width
    center_y = float(args.rear45_principal_y) * height
    return float(focal), float(center_x), float(center_y)


def camera_distance_valid_mask(relative, max_camera_distance):
    """Return points inside a spherical range centered on the camera."""
    relative = np.asarray(relative, dtype=np.float32)
    max_camera_distance = float(max_camera_distance)
    if max_camera_distance <= 0.0:
        return np.ones(relative.shape[0], dtype=bool)
    distance_squared = np.einsum("ij,ij->i", relative, relative)
    return distance_squared <= max_camera_distance * max_camera_distance


def filter_chunks_by_camera_distance(chunks, pose, args):
    """Filter over-shoulder chunks before render sampling and rasterization."""
    chunks = list(chunks)
    max_camera_distance = float(
        getattr(args, "rear45_max_camera_distance", 0.0)
    )
    if max_camera_distance <= 0.0:
        return chunks, 0
    camera_position, _, _, _ = rear45_camera(pose, args)
    filtered = []
    removed = 0
    for chunk in chunks:
        relative = chunk[:, :3] - camera_position.reshape(1, 3)
        keep = camera_distance_valid_mask(relative, max_camera_distance)
        removed += int(chunk.shape[0] - np.count_nonzero(keep))
        if np.any(keep):
            filtered.append(chunk[keep])
    return filtered, removed


def rear45_project_perspective(points, pose, args):
    camera_position, camera_forward, camera_right, camera_up = rear45_camera(pose, args)
    relative = points[:, :3] - camera_position.reshape(1, 3)
    depth = relative @ camera_forward
    x_camera = relative @ camera_right
    y_camera = relative @ camera_up

    width = int(args.image_width)
    height = int(args.image_height)
    margin = int(args.image_margin)
    focal, center_x, center_y = rear45_intrinsics(args)
    safe_depth = np.maximum(depth, 1e-6)
    pixel_x = center_x + focal * x_camera / safe_depth
    pixel_y = center_y - focal * y_camera / safe_depth
    within_camera_distance = camera_distance_valid_mask(
        relative,
        getattr(args, "rear45_max_camera_distance", 0.0),
    )
    valid = (
        within_camera_distance
        & (depth > float(args.rear45_near_clip))
        & (pixel_x >= margin)
        & (pixel_x < width - margin)
        & (pixel_y >= margin)
        & (pixel_y < height - margin)
    )
    return pixel_x, pixel_y, depth, valid
