"""FAST-LIO paired BEV: raster responsibilities."""

import math
import numpy as np


def alpha_surface_tolerance_for_depth(
    point_depth,
    configured_max,
    depth_ratio=0.0,
    configured_min=0.0,
    depth_offset=0.0,
):
    tolerance_max = max(0.0, float(configured_max))
    ratio = max(0.0, float(depth_ratio))
    tolerance_min = min(tolerance_max, max(0.0, float(configured_min)))
    if tolerance_max <= 0.0 or ratio <= 0.0:
        return tolerance_max
    scene_depth = np.maximum(
        0.0,
        np.asarray(point_depth, dtype=np.float32) - max(0.0, float(depth_offset)),
    )
    return np.minimum(tolerance_max, np.maximum(tolerance_min, ratio * scene_depth))


def alpha_surface_visible_mask(
    pixel_x,
    pixel_y,
    depth,
    valid,
    width,
    height,
    configured_max,
    depth_ratio=0.0,
    configured_min=0.0,
    depth_offset=0.0,
):
    valid = np.asarray(valid, dtype=bool)
    if float(configured_max) <= 0.0:
        return valid & np.isfinite(depth)
    indices = np.flatnonzero(valid & np.isfinite(depth))
    if indices.size == 0:
        return np.zeros(valid.shape, dtype=bool)
    x = np.clip(pixel_x[indices].astype(np.int64), 0, width - 1)
    y = np.clip(pixel_y[indices].astype(np.int64), 0, height - 1)
    flat = y * width + x
    point_depth = np.asarray(depth)[indices].astype(np.float32, copy=False)
    nearest = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(nearest, flat, point_depth)
    tolerance = alpha_surface_tolerance_for_depth(
        nearest[flat],
        configured_max,
        depth_ratio=depth_ratio,
        configured_min=configured_min,
        depth_offset=depth_offset,
    )
    keep = point_depth <= nearest[flat] + tolerance
    output = np.zeros(valid.shape, dtype=bool)
    output[indices[keep]] = True
    return output


def rear45_paint_order(pixel_x, pixel_y, depth, valid, width, height, args):
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return indices
    if args.rear45_occlusion == "nearest":
        bin_size = max(1, int(args.rear45_occlusion_pixel_size))
        bins_width = max(1, int(math.ceil(width / float(bin_size))))
        bins_height = max(1, int(math.ceil(height / float(bin_size))))
        bin_x = np.clip(pixel_x[indices].astype(np.int64) // bin_size, 0, bins_width - 1)
        bin_y = np.clip(pixel_y[indices].astype(np.int64) // bin_size, 0, bins_height - 1)
        bin_ids = bin_y * bins_width + bin_x
        local_order = np.lexsort((depth[indices], bin_ids))
        sorted_indices = indices[local_order]
        sorted_bins = bin_ids[local_order]
        first = np.ones(sorted_indices.shape[0], dtype=bool)
        first[1:] = sorted_bins[1:] != sorted_bins[:-1]
        indices = sorted_indices[first]
    return indices[np.argsort(depth[indices], kind="stable")[::-1]]


def normalized_point_opacity(point_opacity, flat_index, max_effective_hits=0.0):
    opacity = np.clip(np.asarray(point_opacity, dtype=np.float32), 0.0, 1.0)
    target_hits = max(0.0, float(max_effective_hits))
    if opacity.size == 0 or target_hits <= 0.0:
        return opacity
    _, inverse, counts = np.unique(
        np.asarray(flat_index, dtype=np.int64),
        return_inverse=True,
        return_counts=True,
    )
    scale = target_hits / counts[inverse].astype(np.float32)
    survival = np.maximum(1.0 - opacity, np.finfo(np.float32).tiny)
    return np.clip(1.0 - np.power(survival, scale), 0.0, 1.0).astype(np.float32)


def source_over_composite_ordered(
    background,
    flat_index,
    point_colors,
    point_opacity,
    alpha_exposure=1.0,
    preserve_brightness=False,
):
    background = np.asarray(background, dtype=np.float32)
    flat_index = np.asarray(flat_index, dtype=np.int64)
    point_colors = np.asarray(point_colors, dtype=np.float32)
    point_opacity = np.clip(np.asarray(point_opacity, dtype=np.float32), 0.0, 1.0)
    if flat_index.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    pixel_order = np.argsort(flat_index, kind="stable")
    sorted_pixels = flat_index[pixel_order]
    sorted_colors = point_colors[pixel_order]
    sorted_opacity = point_opacity[pixel_order]
    group_starts = np.r_[0, np.flatnonzero(sorted_pixels[1:] != sorted_pixels[:-1]) + 1]
    group_ends = np.r_[group_starts[1:], sorted_pixels.size]
    group_counts = group_ends - group_starts
    occupied = sorted_pixels[group_starts]
    accumulated_rgb = np.empty((occupied.size, 3), dtype=np.float32)
    survival = np.empty(occupied.size, dtype=np.float32)

    max_batch_elements = 1_000_000
    for hit_count_value in np.unique(group_counts):
        hit_count = int(hit_count_value)
        groups = np.flatnonzero(group_counts == hit_count)
        groups_per_batch = max(1, max_batch_elements // max(1, hit_count))
        offsets = np.arange(hit_count, dtype=np.int64).reshape(1, -1)
        for batch_start in range(0, groups.size, groups_per_batch):
            group_index = groups[batch_start : batch_start + groups_per_batch]
            point_index = group_starts[group_index].reshape(-1, 1) + offsets
            alpha_group = sorted_opacity[point_index]
            weights = np.empty_like(alpha_group)
            weights[:, -1] = alpha_group[:, -1]
            if hit_count > 1:
                nearer_survival = np.cumprod(
                    1.0 - alpha_group[:, :0:-1], axis=1, dtype=np.float32
                )
                weights[:, :-1] = alpha_group[:, :-1] * nearer_survival[:, ::-1]
            accumulated_rgb[group_index] = np.sum(
                sorted_colors[point_index] * weights.reshape(weights.shape + (1,)),
                axis=1,
                dtype=np.float32,
            )
            survival[group_index] = np.prod(1.0 - alpha_group, axis=1, dtype=np.float32)

    accumulated_opacity = 1.0 - survival
    exposure = max(1.0, float(alpha_exposure))
    if exposure > 1.0:
        exposed_opacity = 1.0 - np.power(survival, exposure)
        scale = np.divide(
            exposed_opacity,
            accumulated_opacity,
            out=np.ones_like(exposed_opacity),
            where=accumulated_opacity > 1e-8,
        )
        accumulated_rgb *= scale.reshape(-1, 1)
        accumulated_opacity = exposed_opacity
    if preserve_brightness:
        output = np.divide(
            accumulated_rgb,
            accumulated_opacity.reshape(-1, 1),
            out=np.zeros_like(accumulated_rgb),
            where=accumulated_opacity.reshape(-1, 1) > 1e-8,
        )
    else:
        output = accumulated_rgb + background[occupied] * (
            1.0 - accumulated_opacity
        ).reshape(-1, 1)
    return occupied, output, accumulated_opacity.astype(np.float32, copy=False)


def paint_rgb_points(img, pixel_x, pixel_y, colors, order, args, depth=None):
    if order.size == 0:
        return
    width, height = img.shape[1], img.shape[0]
    point_size = max(1.0, float(args.point_size))
    half_size = 0.5 * point_size
    radius = max(0, int(math.ceil(half_size + 0.5)) - 1)
    footprint = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            coverage_x = min(1.0, max(0.0, half_size + 0.5 - abs(dx)))
            coverage_y = min(1.0, max(0.0, half_size + 0.5 - abs(dy)))
            coverage = coverage_x * coverage_y
            if coverage > 0.0:
                footprint.append((coverage, dx, dy))
    footprint.sort(key=lambda item: (item[0], item[1] == 0 and item[2] == 0))

    x_order = pixel_x[order].astype(np.int32)
    y_order = pixel_y[order].astype(np.int32)
    colors_order = colors[order].astype(np.float32, copy=False)
    depth_order = None if depth is None else np.asarray(depth)[order].astype(np.float32)
    base_alpha = float(args.rear45_alpha)

    for coverage, dx, dy in footprint:
        x = np.clip(x_order + dx, 0, width - 1)
        y = np.clip(y_order + dy, 0, height - 1)
        flat = y.astype(np.int64) * width + x.astype(np.int64)
        opacity = np.full(flat.shape, np.clip(base_alpha * coverage, 0.0, 1.0), dtype=np.float32)
        point_colors = colors_order

        if depth_order is not None and args.rear45_alpha_surface_tolerance > 0.0:
            nearest = np.full(width * height, np.inf, dtype=np.float32)
            np.minimum.at(nearest, flat, depth_order)
            camera_offset = max(0.0, float(args.rear45_camera_back))
            tolerance = alpha_surface_tolerance_for_depth(
                nearest[flat],
                args.rear45_alpha_surface_tolerance,
                args.rear45_alpha_surface_tolerance_depth_ratio,
                args.rear45_alpha_surface_tolerance_min,
                camera_offset,
            )
            keep = depth_order <= nearest[flat] + tolerance
            flat = flat[keep]
            opacity = opacity[keep]
            point_colors = point_colors[keep]
        if flat.size == 0:
            continue
        if args.rear45_alpha_hit_normalization:
            opacity = normalized_point_opacity(
                opacity, flat, args.rear45_alpha_max_effective_hits
            )
        image_flat = img.reshape(-1, 3)
        occupied, blended, _ = source_over_composite_ordered(
            image_flat.astype(np.float32, copy=False),
            flat,
            point_colors,
            opacity,
            args.rear45_alpha_exposure,
            args.rear45_alpha_preserve_brightness,
        )
        image_flat[occupied] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
