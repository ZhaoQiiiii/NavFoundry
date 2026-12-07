"""FAST-LIO paired BEV: rendering responsibilities."""

from pathlib import Path
import numpy as np

from fastlio_bev.camera import (
    rear45_camera,
    rear45_project_perspective,
)

from fastlio_bev.colors import (
    adjust_over_shoulder_tone,
    apply_depth_fade,
    apply_drone_distance_shading,
    apply_intensity_luminance_detail,
    rear45_color_bounds,
    rear45_color_values,
    scalar_values_to_rgb,
)

from fastlio_bev.raster import (
    alpha_surface_visible_mask,
    paint_rgb_points,
    rear45_paint_order,
)


def save_nearest_depth_artifact(
    points,
    pixel_x,
    pixel_y,
    valid,
    camera_position,
    output_path,
    args,
):
    """Save the nearest positive point range for every occupied image pixel."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points)
    pixel_x = np.asarray(pixel_x, dtype=np.float64).reshape(-1)
    pixel_y = np.asarray(pixel_y, dtype=np.float64).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    relative = points[:, :3].astype(np.float64, copy=False) - np.asarray(
        camera_position, dtype=np.float64
    ).reshape(1, 3)
    ray_distance = np.linalg.norm(relative, axis=1)
    width = int(args.image_width)
    height = int(args.image_height)
    finite = (
        valid
        & np.isfinite(pixel_x)
        & np.isfinite(pixel_y)
        & np.isfinite(ray_distance)
        & (ray_distance > float(args.rear45_near_clip))
    )
    if np.any(finite):
        source_indices = np.flatnonzero(finite)
        raster_x = np.clip(pixel_x[source_indices].astype(np.int64), 0, width - 1)
        raster_y = np.clip(pixel_y[source_indices].astype(np.int64), 0, height - 1)
        flat = raster_y * width + raster_x
        order = np.lexsort((ray_distance[source_indices], flat))
        ordered_indices = source_indices[order]
        ordered_flat = flat[order]
        first = np.ones(ordered_flat.shape[0], dtype=bool)
        first[1:] = ordered_flat[1:] != ordered_flat[:-1]
        selected = ordered_indices[first]
        starts = np.flatnonzero(first)
        ends = np.r_[starts[1:], ordered_flat.size]
        hit_count = (ends - starts).astype(np.int32, copy=False)
        selected_x = np.clip(pixel_x[selected], 0, width - 1).astype(np.int32)
        selected_y = np.clip(pixel_y[selected], 0, height - 1).astype(np.int32)
        selected_distance = ray_distance[selected].astype(np.float32)
    else:
        selected_x = np.empty(0, dtype=np.int32)
        selected_y = np.empty(0, dtype=np.int32)
        selected_distance = np.empty(0, dtype=np.float32)
        hit_count = np.empty(0, dtype=np.int32)

    np.savez_compressed(
        output_path,
        version=np.asarray(1, dtype=np.int32),
        pixel_x=selected_x,
        pixel_y=selected_y,
        ray_distance=selected_distance,
        hit_count=hit_count,
        image_width=np.asarray(width, dtype=np.int32),
        image_height=np.asarray(height, dtype=np.int32),
        near_clip=np.asarray(float(args.rear45_near_clip), dtype=np.float32),
        max_camera_distance=np.asarray(
            float(args.rear45_max_camera_distance), dtype=np.float32
        ),
    )
    return {
        "over_shoulder_depth": str(output_path),
        "nearest_depth_points": int(np.count_nonzero(finite)),
        "nearest_depth_pixels": int(selected_distance.size),
        "nearest_depth_min": (
            float(np.min(selected_distance)) if selected_distance.size else None
        ),
        "nearest_depth_max": (
            float(np.max(selected_distance)) if selected_distance.size else None
        ),
    }


def render_rviz_sim(points, output_path, pose, args, depth_output_path=None):
    from PIL import Image  # type: ignore

    width = int(args.image_width)
    height = int(args.image_height)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    pixel_x, pixel_y, depth, valid = rear45_project_perspective(points, pose, args)
    projection_valid = valid.copy()
    camera_position, _, _, _ = rear45_camera(pose, args)
    depth_stats = {}
    if depth_output_path is not None:
        depth_stats = save_nearest_depth_artifact(
            points,
            pixel_x,
            pixel_y,
            projection_valid,
            camera_position,
            depth_output_path,
            args,
        )
    values, mode = rear45_color_values(points, pose, depth, args)
    valid &= np.isfinite(values)

    if args.rear45_alpha_surface_tolerance > 0.0 and np.any(valid):
        valid = alpha_surface_visible_mask(
            pixel_x,
            pixel_y,
            depth,
            valid,
            width,
            height,
            args.rear45_alpha_surface_tolerance,
            args.rear45_alpha_surface_tolerance_depth_ratio,
            args.rear45_alpha_surface_tolerance_min,
            args.rear45_camera_back,
        )

    visible_indices = np.flatnonzero(valid)
    if visible_indices.size:
        color_min, color_max = rear45_color_bounds(values, mode, valid, args)
        colors = scalar_values_to_rgb(
            values,
            color_min,
            color_max,
            args.rear45_color_map,
            args.rear45_intensity_gamma if mode == "intensity" else 1.0,
            args.rear45_invert_rainbow if mode == "intensity" else False,
        )
        colors = apply_depth_fade(colors, depth, valid, args.rear45_depth_fade)
        colors = apply_drone_distance_shading(
            colors, points, pose, valid, args.rear45_drone_distance_shading
        )
        colors = apply_intensity_luminance_detail(
            colors, points, valid, args.rear45_intensity_luminance_strength
        )
        order = rear45_paint_order(pixel_x, pixel_y, depth, valid, width, height, args)
        paint_rgb_points(
            image,
            pixel_x,
            pixel_y,
            colors,
            order,
            args,
            depth=None if args.point_size <= 1.0 else depth,
        )

    image = adjust_over_shoulder_tone(
        image,
        args.rear45_brightness_adjust,
        args.rear45_contrast_adjust,
    )
    Image.fromarray(image, mode="RGB").save(output_path)

    if visible_indices.size:
        x = np.clip(pixel_x[visible_indices].astype(np.int64), 0, width - 1)
        y = np.clip(pixel_y[visible_indices].astype(np.int64), 0, height - 1)
        _, hit_counts = np.unique(y * width + x, return_counts=True)
    else:
        hit_counts = np.empty(0, dtype=np.int64)
    return {
        "visible_points": int(visible_indices.size),
        "occupied_pixels": int(hit_counts.size),
        "mean_hits": float(np.mean(hit_counts)) if hit_counts.size else 0.0,
        "typical_hits": float(np.percentile(hit_counts, 75.0)) if hit_counts.size else 0.0,
        **depth_stats,
    }
