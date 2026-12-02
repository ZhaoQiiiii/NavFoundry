"""FAST-LIO paired BEV: cli responsibilities."""

import argparse
import math

from fastlio_bev.colors import (
    COLORMAP_STOPS,
)

from fastlio_bev.geometry import (
    parse_axis_spec,
)


def parse_bool_arg(value):
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "y"):
        return True
    if text in ("0", "false", "no", "off", "n"):
        return False
    raise argparse.ArgumentTypeError("Expected boolean value, got: %s" % value)


def build_arg_parser(add_help=True):
    parser = argparse.ArgumentParser(
        description=(
            "Render paired RViz-style over-shoulder and global_top BEV images "
            "from accumulated scan frames."
        ),
        add_help=add_help,
    )
    parser.add_argument("--mode", choices=("rviz_sim",), default="rviz_sim")
    parser.add_argument("--topic", default="/cloud_registered")
    parser.add_argument("--odom_topic", default="/Odometry")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--point_frame", choices=("world", "body"), default="world")
    parser.add_argument("--interval_seconds", type=float, default=1.0)
    parser.add_argument("--queue_size", type=int, default=10)
    parser.add_argument("--max_pending_renders", type=int, default=0)
    parser.add_argument("--point_stride", type=int, default=1)
    parser.add_argument("--render_stride", type=int, default=1)
    parser.add_argument("--max_render_points", type=int, default=0)
    parser.add_argument("--decay_time_seconds", type=float, default=1000.0)
    parser.add_argument("--max_accumulated_frames", type=int, default=0)
    parser.add_argument("--max_accumulated_points", type=int, default=0)
    parser.add_argument("--history_full_resolution_frames", type=int, default=0)
    parser.add_argument("--history_max_points_per_frame", type=int, default=0)
    parser.add_argument("--render_voxel_size", type=float, default=0.0)
    parser.add_argument("--global_map_voxel_size", type=float, default=0.10)
    parser.add_argument("--max_global_map_points", type=int, default=1500000)
    parser.add_argument("--max_global_render_points", type=int, default=1500000)
    parser.add_argument("--global_map_compact_every_frames", type=int, default=32)
    parser.add_argument("--min_points", type=int, default=200)
    parser.add_argument("--image_width", type=int, default=1920)
    parser.add_argument("--image_height", type=int, default=1080)
    parser.add_argument("--image_margin", type=int, default=12)
    parser.add_argument("--point_size", type=float, default=1.0)
    parser.add_argument("--body_forward_axis", default="x")
    parser.add_argument("--world_up_axis", default="z")
    parser.add_argument("--global_top_padding", type=float, default=8.0)
    parser.add_argument("--global_top_point_size", type=int, default=1)
    parser.add_argument("--global_top_trajectory_width", type=int, default=3)
    parser.add_argument("--global_top_heading_length", type=float, default=5.0)
    parser.add_argument("--trajectory_stride", type=int, default=10)
    parser.add_argument("--drone_marker_radius", type=int, default=10)

    parser.add_argument("--rear45_camera_back", type=float, default=5.0)
    parser.add_argument("--rear45_camera_target_forward", type=float, default=5.0)
    parser.add_argument("--rear45_camera_height", type=float, default=0.0)
    parser.add_argument("--rear45_over_shoulder_pitch_deg", type=float, default=8.0)
    parser.add_argument("--rear45_yaw_offset_deg", type=float, default=0.0)
    parser.add_argument("--rear45_fov_deg", type=float, default=135.0)
    parser.add_argument("--rear45_principal_y", type=float, default=0.46)
    parser.add_argument("--rear45_near_clip", type=float, default=0.1)
    parser.add_argument("--rear45_max_camera_distance", type=float, default=0.0)
    parser.add_argument(
        "--rear45_camera_collision_radius", type=float, default=0.30
    )

    parser.add_argument(
        "--rear45_color_mode",
        choices=("intensity", "height", "absolute_distance"),
        default="intensity",
    )
    parser.add_argument(
        "--rear45_color_map",
        choices=tuple(sorted(COLORMAP_STOPS)),
        default="cyan_yellow_orange_red",
    )
    parser.add_argument("--intensity_field", default="intensity")
    parser.add_argument("--rear45_intensity_min", type=float, default=0.0)
    parser.add_argument("--rear45_intensity_max", type=float, default=150.0)
    parser.add_argument(
        "--rear45_intensity_autocompute_bounds", type=parse_bool_arg, default=True
    )
    parser.add_argument(
        "--rear45_intensity_autocompute_scope",
        choices=("message", "snapshot"),
        default="message",
    )
    parser.add_argument("--rear45_invert_rainbow", type=parse_bool_arg, default=False)
    parser.add_argument("--rear45_intensity_gamma", type=float, default=0.70)
    parser.add_argument(
        "--rear45_intensity_luminance_strength", type=float, default=0.0
    )

    parser.add_argument("--rear45_alpha", type=float, default=0.10)
    parser.add_argument("--rear45_alpha_exposure", type=float, default=1.0)
    parser.add_argument(
        "--rear45_alpha_preserve_brightness", type=parse_bool_arg, default=False
    )
    parser.add_argument("--rear45_alpha_surface_tolerance", type=float, default=0.0)
    parser.add_argument(
        "--rear45_alpha_surface_tolerance_depth_ratio", type=float, default=0.0
    )
    parser.add_argument("--rear45_alpha_surface_tolerance_min", type=float, default=0.0)
    parser.add_argument(
        "--rear45_alpha_hit_normalization", type=parse_bool_arg, default=False
    )
    parser.add_argument("--rear45_alpha_max_effective_hits", type=float, default=0.0)
    parser.add_argument("--rear45_occlusion", choices=("none", "nearest"), default="none")
    parser.add_argument("--rear45_occlusion_pixel_size", type=int, default=1)
    parser.add_argument("--rear45_depth_fade", type=float, default=0.0)
    parser.add_argument("--rear45_drone_distance_shading", type=float, default=0.0)
    parser.add_argument("--rear45_brightness_adjust", type=float, default=0.0)
    parser.add_argument("--rear45_contrast_adjust", type=float, default=0.0)

    parser.add_argument("--fit_percentile", type=float, default=0.5)
    parser.add_argument("--axis_padding_ratio", type=float, default=0.03)
    parser.add_argument("--min_axis_span", type=float, default=0.5)
    parser.add_argument("--use_wall_time", dest="use_header_time", action="store_false")
    parser.add_argument("--save_first", action="store_true")
    parser.add_argument(
        "--no_save_on_shutdown", dest="save_on_shutdown", action="store_false"
    )
    parser.add_argument("--clean_output", action="store_true")
    parser.set_defaults(use_header_time=True, save_on_shutdown=True)
    return parser


def validate_args(args):
    if args.interval_seconds <= 0.0:
        raise ValueError("--interval_seconds must be positive.")
    if args.queue_size <= 0:
        raise ValueError("--queue_size must be positive.")
    for name in (
        "max_pending_renders",
        "max_render_points",
        "max_accumulated_frames",
        "max_accumulated_points",
        "history_full_resolution_frames",
        "history_max_points_per_frame",
        "max_global_map_points",
        "max_global_render_points",
    ):
        if int(getattr(args, name)) < 0:
            raise ValueError("--%s must be non-negative." % name)
    if args.point_stride <= 0 or args.render_stride <= 0:
        raise ValueError("Point and render strides must be positive.")
    if args.decay_time_seconds < 0.0 or args.render_voxel_size < 0.0:
        raise ValueError("Decay time and voxel size must be non-negative.")
    if args.global_map_voxel_size <= 0.0:
        raise ValueError("--global_map_voxel_size must be positive.")
    if args.global_map_compact_every_frames <= 0:
        raise ValueError("--global_map_compact_every_frames must be positive.")
    if args.min_points <= 0 or args.image_width <= 0 or args.image_height <= 0:
        raise ValueError("Image dimensions and --min_points must be positive.")
    if args.image_margin < 0 or 2 * args.image_margin >= min(args.image_width, args.image_height):
        raise ValueError("--image_margin is too large for the requested image size.")
    if args.point_size < 1.0:
        raise ValueError("--point_size must be at least 1 pixel.")
    if args.global_top_padding < 0.0:
        raise ValueError("--global_top_padding must be non-negative.")
    if args.global_top_point_size <= 0:
        raise ValueError("--global_top_point_size must be positive.")
    if args.global_top_trajectory_width <= 0:
        raise ValueError("--global_top_trajectory_width must be positive.")
    if args.global_top_heading_length <= 0.0:
        raise ValueError("--global_top_heading_length must be positive.")
    if args.trajectory_stride <= 0:
        raise ValueError("--trajectory_stride must be positive.")
    if args.drone_marker_radius <= 0:
        raise ValueError("--drone_marker_radius must be positive.")
    if args.rear45_camera_back < 0.0 or args.rear45_camera_target_forward < 0.0:
        raise ValueError("Camera back and target-forward distances must be non-negative.")
    if not -89.0 < args.rear45_over_shoulder_pitch_deg < 89.0:
        raise ValueError("--rear45_over_shoulder_pitch_deg must be in (-89, 89).")
    if not 1.0 <= args.rear45_fov_deg <= 175.0:
        raise ValueError("--rear45_fov_deg must be in [1, 175].")
    if not 0.0 < args.rear45_principal_y < 1.0:
        raise ValueError("--rear45_principal_y must be in (0, 1).")
    if args.rear45_near_clip <= 0.0:
        raise ValueError("--rear45_near_clip must be positive.")
    if args.rear45_max_camera_distance < 0.0:
        raise ValueError("--rear45_max_camera_distance must be non-negative.")
    if args.rear45_camera_collision_radius < 0.0:
        raise ValueError("--rear45_camera_collision_radius must be non-negative.")
    if args.rear45_intensity_max <= args.rear45_intensity_min:
        raise ValueError("--rear45_intensity_max must exceed --rear45_intensity_min.")
    if args.rear45_intensity_gamma <= 0.0:
        raise ValueError("--rear45_intensity_gamma must be positive.")
    if not 0.0 <= args.rear45_intensity_luminance_strength <= 1.0:
        raise ValueError("--rear45_intensity_luminance_strength must be in [0, 1].")
    if not 0.0 <= args.rear45_alpha <= 1.0:
        raise ValueError("--rear45_alpha must be in [0, 1].")
    if args.rear45_alpha_exposure < 1.0:
        raise ValueError("--rear45_alpha_exposure must be at least 1.")
    for name in (
        "rear45_alpha_surface_tolerance",
        "rear45_alpha_surface_tolerance_depth_ratio",
        "rear45_alpha_surface_tolerance_min",
        "rear45_alpha_max_effective_hits",
    ):
        if float(getattr(args, name)) < 0.0:
            raise ValueError("--%s must be non-negative." % name)
    if args.rear45_alpha_surface_tolerance_min > args.rear45_alpha_surface_tolerance:
        raise ValueError("Surface tolerance minimum cannot exceed its maximum.")
    if args.rear45_alpha_hit_normalization and args.rear45_alpha_max_effective_hits <= 0.0:
        raise ValueError("Hit normalization requires --rear45_alpha_max_effective_hits > 0.")
    if args.rear45_occlusion_pixel_size <= 0:
        raise ValueError("--rear45_occlusion_pixel_size must be positive.")
    if not 0.0 <= args.rear45_depth_fade <= 1.0:
        raise ValueError("--rear45_depth_fade must be in [0, 1].")
    if not 0.0 <= args.rear45_drone_distance_shading <= 1.0:
        raise ValueError("--rear45_drone_distance_shading must be in [0, 1].")
    for name in ("rear45_brightness_adjust", "rear45_contrast_adjust"):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < -1.0:
            raise ValueError("--%s must be finite and at least -1." % name)
    parse_axis_spec(args.body_forward_axis)
    parse_axis_spec(args.world_up_axis)
    return args


def parse_args():
    return validate_args(build_arg_parser().parse_args())
