"""FAST-LIO paired BEV: colors responsibilities."""

import math
import numpy as np


def percentile_bounds(values, percentile=0.5, min_span=0.5, padding_ratio=0.03):
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    percentile = float(np.clip(percentile, 0.0, 20.0))
    if percentile > 0.0 and values.size >= 10:
        low = float(np.percentile(values, percentile))
        high = float(np.percentile(values, 100.0 - percentile))
    else:
        low = float(np.min(values))
        high = float(np.max(values))
    if not (math.isfinite(low) and math.isfinite(high)):
        return 0.0, 1.0
    span = max(float(min_span), high - low)
    center = 0.5 * (low + high)
    padding = span * max(0.0, float(padding_ratio))
    return center - 0.5 * span - padding, center + 0.5 * span + padding


def scalar_values_to_rgb(values, color_min, color_max, color_map, gamma=1.0, invert=False):
    normalized = np.clip(
        (np.asarray(values, dtype=np.float32) - float(color_min))
        / max(1e-6, float(color_max) - float(color_min)),
        0.0,
        1.0,
    )
    gamma = max(1e-6, float(gamma))
    if abs(gamma - 1.0) > 1e-6:
        normalized = np.power(normalized, gamma)
    if bool(invert):
        normalized = 1.0 - normalized
    stops = COLORMAP_STOPS[str(color_map)]
    stop_positions = np.linspace(0.0, 1.0, stops.shape[0], dtype=np.float32)
    colors = np.stack(
        [np.interp(normalized, stop_positions, stops[:, channel]) for channel in range(3)],
        axis=1,
    )
    return np.clip(np.rint(colors), 0.0, 255.0).astype(np.uint8)


def rear45_color_values(points, pose, depth, args):
    mode = str(args.rear45_color_mode).strip().lower()
    if mode == "intensity":
        return points[:, 3].astype(np.float32, copy=False), mode
    if mode == "height":
        return points[:, 2].astype(np.float32, copy=False), mode
    relative = points[:, :3] - pose["position"].reshape(1, 3)
    return np.linalg.norm(relative, axis=1).astype(np.float32, copy=False), "absolute_distance"


def rear45_color_bounds(values, mode, valid, args):
    finite_visible = np.asarray(values)[np.asarray(valid, dtype=bool)]
    finite_visible = finite_visible[np.isfinite(finite_visible)]
    if mode == "intensity":
        if not args.rear45_intensity_autocompute_bounds:
            return float(args.rear45_intensity_min), float(args.rear45_intensity_max)
        if args.rear45_intensity_autocompute_scope == "message":
            return 0.0, 1.0
        if finite_visible.size == 0:
            return float(args.rear45_intensity_min), float(args.rear45_intensity_max)
        return float(np.min(finite_visible)), float(np.max(finite_visible))
    return percentile_bounds(
        finite_visible,
        args.fit_percentile,
        args.min_axis_span,
        args.axis_padding_ratio,
    )


def apply_depth_fade(colors, depth, valid, fade):
    fade = float(np.clip(fade, 0.0, 1.0))
    if fade <= 0.0 or not np.any(valid):
        return colors
    visible_depth = np.asarray(depth)[valid]
    visible_depth = visible_depth[np.isfinite(visible_depth)]
    if visible_depth.size < 2:
        return colors
    low = float(np.percentile(visible_depth, 1.0))
    high = float(np.percentile(visible_depth, 99.0))
    if high <= low:
        return colors
    normalized = np.zeros(depth.shape, dtype=np.float32)
    finite = np.isfinite(depth)
    normalized[finite] = np.clip((depth[finite] - low) / (high - low), 0.0, 1.0)
    factor = (1.0 - fade * normalized).reshape(-1, 1)
    return np.clip(colors.astype(np.float32) * factor, 0.0, 255.0).astype(np.uint8)


def apply_drone_distance_shading(colors, points, pose, valid, strength):
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0 or not np.any(valid):
        return colors
    distances = np.linalg.norm(
        points[:, :3] - pose["position"].reshape(1, 3), axis=1
    ).astype(np.float32)
    visible = distances[valid]
    visible = visible[np.isfinite(visible)]
    if visible.size < 2:
        return colors
    near = float(np.percentile(visible, 5.0))
    far = float(np.percentile(visible, 95.0))
    if far <= near:
        return colors
    normalized = np.zeros(distances.shape, dtype=np.float32)
    finite = np.isfinite(distances)
    normalized[finite] = np.clip((distances[finite] - near) / (far - near), 0.0, 1.0)
    factor = 1.0 + strength * (0.15 - 0.35 * normalized)
    return np.clip(colors.astype(np.float32) * factor.reshape(-1, 1), 0.0, 255.0).astype(np.uint8)


def apply_intensity_luminance_detail(colors, points, valid, strength):
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0 or points.shape[1] < 4:
        return colors
    intensity = points[:, 3].astype(np.float32, copy=False)
    usable = np.asarray(valid, dtype=bool) & np.isfinite(intensity)
    if np.count_nonzero(usable) < 16:
        return colors
    low = float(np.percentile(intensity[usable], 5.0))
    high = float(np.percentile(intensity[usable], 95.0))
    if high <= low:
        return colors
    normalized = np.full(intensity.shape, 0.5, dtype=np.float32)
    finite = np.isfinite(intensity)
    normalized[finite] = np.clip((intensity[finite] - low) / (high - low), 0.0, 1.0)
    factor = 1.0 + strength * (2.0 * normalized - 1.0)
    max_channel = np.max(colors, axis=1).astype(np.float32)
    headroom = np.full(max_channel.shape, np.inf, dtype=np.float32)
    nonzero = max_channel > 0.0
    headroom[nonzero] = 255.0 / max_channel[nonzero]
    factor = np.minimum(factor, headroom)
    return np.clip(colors.astype(np.float32) * factor.reshape(-1, 1), 0.0, 255.0).astype(np.uint8)


def adjust_over_shoulder_tone(image, brightness_adjust, contrast_adjust):
    """Adjust rendered point pixels while preserving the black background.

    Both arguments are signed relative increments.  For example, ``0.2``
    produces a factor of ``1.2`` and ``-0.2`` produces a factor of ``0.8``.
    Contrast is measured around the mean luminance of occupied pixels.
    """
    brightness_factor = 1.0 + float(brightness_adjust)
    contrast_factor = 1.0 + float(contrast_adjust)
    if brightness_factor == 1.0 and contrast_factor == 1.0:
        return image

    occupied = np.any(image != 0, axis=2)
    if not np.any(occupied):
        return image

    output = image.copy()
    pixels = output[occupied].astype(np.float32)
    if brightness_factor != 1.0:
        pixels *= brightness_factor
    if contrast_factor != 1.0:
        luminance = pixels @ np.array(
            [0.2126, 0.7152, 0.0722], dtype=np.float32
        )
        pivot = float(np.mean(luminance))
        pixels = pivot + (pixels - pivot) * contrast_factor
    output[occupied] = np.clip(np.rint(pixels), 0.0, 255.0).astype(np.uint8)
    return output


COLORMAP_STOPS = {
    # Historical global_top height palette.  This remains separate from the
    # tuned over-shoulder palette so restoring the paired view cannot change
    # the current RViz-sim perspective rendering.
    "legacy": np.array(
        [
            [70, 180, 240],
            [230, 100, 70],
        ],
        dtype=np.float32,
    ),
    # RViz getRainbowColor() breakpoints for Invert Rainbow=false after the
    # Intensity transformer reverses its normalized scalar.
    "rviz_rainbow": np.array(
        [
            [255, 0, 0],
            [255, 255, 0],
            [0, 255, 0],
            [0, 255, 255],
            [0, 0, 255],
            [255, 0, 255],
        ],
        dtype=np.float32,
    ),
    # Bounded-luminance palette used by the offline rviz_sim PNG workflow.
    "cyan_yellow_orange_red": np.array(
        [
            [90, 205, 225],
            [145, 220, 145],
            [225, 210, 100],
            [235, 160, 85],
            [230, 145, 135],
        ],
        dtype=np.float32,
    ),
}
