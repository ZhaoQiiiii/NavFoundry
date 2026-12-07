"""FAST-LIO paired BEV: global top responsibilities."""

import math
import numpy as np

from fastlio_bev.colors import (
    scalar_values_to_rgb,
)

from fastlio_bev.geometry import (
    pose_body_axes,
)


def global_top_bounds(points, trajectory, pose, args):
    """Fit the complete world-XY map, trajectory, and current pose in one view."""
    xy_chunks = [np.asarray(points[:, :2], dtype=np.float32)]
    if trajectory:
        xy_chunks.append(
            np.asarray([item["position"][:2] for item in trajectory], dtype=np.float32)
        )
    if pose is not None:
        xy_chunks.append(np.asarray(pose["position"][:2], dtype=np.float32).reshape(1, 2))
    xy = np.concatenate(xy_chunks, axis=0)
    x_min = float(np.min(xy[:, 0]))
    x_max = float(np.max(xy[:, 0]))
    y_min = float(np.min(xy[:, 1]))
    y_max = float(np.max(xy[:, 1]))
    span = max(x_max - x_min, y_max - y_min, 1.0)
    padding = max(float(args.global_top_padding), span * 0.03)
    return x_min - padding, x_max + padding, y_min - padding, y_max + padding


def global_top_pixel_transform(bounds, args):
    width = int(args.image_width)
    height = int(args.image_height)
    margin = int(args.image_margin)
    x_min, x_max, y_min, y_max = bounds
    scale_x = (width - 2 * margin) / max(1e-6, x_max - x_min)
    scale_y = (height - 2 * margin) / max(1e-6, y_max - y_min)
    scale = min(scale_x, scale_y)
    used_width = (x_max - x_min) * scale
    used_height = (y_max - y_min) * scale
    x_offset = margin + 0.5 * ((width - 2 * margin) - used_width)
    y_offset = margin + 0.5 * ((height - 2 * margin) - used_height)

    def to_pixel(x_value, y_value):
        pixel_x = (np.asarray(x_value) - x_min) * scale + x_offset
        pixel_y = height - ((np.asarray(y_value) - y_min) * scale + y_offset)
        return pixel_x, pixel_y

    return to_pixel


def paint_opaque_global_points(image, pixel_x, pixel_y, colors, point_size):
    """Rasterize the historical global_top points without rear45 alpha logic."""
    width = int(image.shape[1])
    height = int(image.shape[0])
    size = max(1, int(point_size))
    start = -(size // 2)
    stop = start + size
    base_x = np.asarray(pixel_x, dtype=np.int32)
    base_y = np.asarray(pixel_y, dtype=np.int32)
    for dy in range(start, stop):
        y = base_y + dy
        for dx in range(start, stop):
            x = base_x + dx
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            if np.any(valid):
                image[y[valid], x[valid]] = colors[valid]


def draw_global_top_trajectory(image, trajectory, pose, bounds, args):
    from PIL import ImageDraw  # type: ignore

    if not trajectory and pose is None:
        return
    draw = ImageDraw.Draw(image)
    to_pixel = global_top_pixel_transform(bounds, args)
    line_width = max(1, int(args.global_top_trajectory_width))

    if trajectory:
        path = [
            tuple(
                float(value)
                for value in to_pixel(item["position"][0], item["position"][1])
            )
            for item in trajectory
        ]
        if len(path) >= 2:
            draw.line(path, fill=(255, 210, 56), width=line_width, joint="curve")
        start_x, start_y = path[0]
        start_radius = max(3, line_width + 2)
        draw.ellipse(
            (
                start_x - start_radius,
                start_y - start_radius,
                start_x + start_radius,
                start_y + start_radius,
            ),
            fill=(80, 220, 255),
            outline=(5, 5, 5),
            width=1,
        )

    if pose is None:
        return
    _, forward, _ = pose_body_axes(pose)
    position = np.asarray(pose["position"], dtype=np.float32)
    center_x, center_y = (
        float(value) for value in to_pixel(position[0], position[1])
    )
    heading_position = position + forward * float(args.global_top_heading_length)
    target_x, target_y = (
        float(value)
        for value in to_pixel(heading_position[0], heading_position[1])
    )

    radius = max(4, int(args.drone_marker_radius))
    arrow_width = max(2, line_width + 1)
    draw.line(
        (center_x, center_y, target_x, target_y),
        fill=(255, 68, 68),
        width=arrow_width,
    )
    delta_x = target_x - center_x
    delta_y = target_y - center_y
    arrow_length = math.hypot(delta_x, delta_y)
    if arrow_length > 1e-6:
        unit_x = delta_x / arrow_length
        unit_y = delta_y / arrow_length
        head = max(8.0, radius * 1.2)
        half_width = max(5.0, radius * 0.65)
        left = (
            target_x - unit_x * head - unit_y * half_width,
            target_y - unit_y * head + unit_x * half_width,
        )
        right = (
            target_x - unit_x * head + unit_y * half_width,
            target_y - unit_y * head - unit_x * half_width,
        )
        draw.polygon(((target_x, target_y), left, right), fill=(255, 68, 68))

    draw.ellipse(
        (
            center_x - radius,
            center_y - radius,
            center_x + radius,
            center_y + radius,
        ),
        fill=(255, 255, 255),
        outline=(5, 5, 5),
        width=2,
    )
    inner_radius = max(2, radius // 3)
    draw.ellipse(
        (
            center_x - inner_radius,
            center_y - inner_radius,
            center_x + inner_radius,
            center_y + inner_radius,
        ),
        fill=(255, 68, 68),
    )


def render_global_topdown(points, output_path, trajectory, pose, args):
    """Render the retained legacy global world-XY height view."""
    from PIL import Image  # type: ignore

    if points.shape[0] == 0:
        return (0.0, 1.0, 0.0, 1.0), 0
    width = int(args.image_width)
    height = int(args.image_height)
    bounds = global_top_bounds(points, trajectory, pose, args)
    to_pixel = global_top_pixel_transform(bounds, args)
    pixel_x, pixel_y = to_pixel(points[:, 0], points[:, 1])

    z_values = points[:, 2].astype(np.float32, copy=False)
    z_min = float(np.percentile(z_values, 1.0))
    z_max = float(np.percentile(z_values, 99.0))
    if z_max <= z_min:
        z_max = z_min + 1.0
    colors = scalar_values_to_rgb(z_values, z_min, z_max, "legacy")

    image_array = np.empty((height, width, 3), dtype=np.uint8)
    image_array[:, :] = np.array([10, 12, 16], dtype=np.uint8)
    paint_opaque_global_points(
        image_array,
        pixel_x,
        pixel_y,
        colors,
        args.global_top_point_size,
    )
    image = Image.fromarray(image_array, mode="RGB")
    draw_global_top_trajectory(image, trajectory, pose, bounds, args)
    image.save(output_path)
    return bounds, int(points.shape[0])
