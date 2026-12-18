#pragma once

// Small projection / coverage rules shared by the CPU and CUDA backends.
// Only standard C++ and Eigen belong here: no GL, CUDA or PCL headers.

#include <algorithm>
#include <cmath>

#include "sensor_config.hpp"

namespace sensorsim {
namespace raster {

struct DepthSplat {
    double u = 0.0;
    double v = 0.0;
    double radius_px = 0.0;
};

// Perspective projection of an optical-frame point.  Returns false when the
// point is behind the camera or the projection is not finite.
inline bool depth_project(const Eigen::Vector3d &optical,
                          const DepthCameraConfig &config,
                          DepthSplat &splat) {
    if (!(optical.z() > 0.0)) {
        return false;
    }
    splat.u = config.fx * optical.x() / optical.z() + config.cx;
    splat.v = config.fy * optical.y() / optical.z() + config.cy;
    // Legacy GL clamps gl_PointSize to at least 1 px.
    splat.radius_px =
        std::max(0.5, config.fy * config.point_radius_m / optical.z());
    return std::isfinite(splat.u) && std::isfinite(splat.v) &&
           std::isfinite(splat.radius_px);
}

// CPU convention: the range is a closed [near, far] interval.
inline bool depth_range_ok(double z, const DepthCameraConfig &config) {
    return z >= config.near_m && z <= config.far_m;
}

// Strict circular coverage around a pixel centre.  Exact splat-radius
// boundaries are excluded, matching the legacy GL disc discard and keeping
// background pixels visible; exact pixel-centre hits are always included.
inline bool circle_covers(double du, double dv, double radius_px) {
    return du * du + dv * dv < radius_px * radius_px;
}

struct LidarSplat {
    double depth = 0.0;
    double u = 0.0;          // window x
    double v_bottom = 0.0;   // window y with a bottom-up origin
    double half_px = 0.0;    // half of the square gl_PointSize
};

// Spherical projection and square coverage of one body-frame point.  Points
// outside [sensing_blind, sensing_horizon] are clipped before rasterisation.
inline bool lidar_project(const Eigen::Vector3d &body,
                          const LidarRenderConfig &config, LidarSplat &splat) {
    splat.depth = body.norm();
    if (!std::isfinite(splat.depth) || splat.depth <= 0.0) {
        return false;
    }
    // The legacy shader compares float depth against float config values;
    // compare at float precision so exact blind/horizon values match.
    const float depth_float = static_cast<float>(splat.depth);
    if (depth_float < static_cast<float>(config.sensing_blind) ||
        depth_float > static_cast<float>(config.sensing_horizon)) {
        return false;
    }
    const double azimuth = std::atan2(body.y(), body.x());
    const double elevation =
        std::atan2(body.z(), std::hypot(body.x(), body.y()));
    const double u_ndc = -azimuth / M_PI * 360.0 / config.yaw_fov;
    const double v_ndc = elevation / M_PI * 360.0 / config.vertical_fov;
    splat.u = (u_ndc + 1.0) * 0.5 * config.width;
    splat.v_bottom = (v_ndc + 1.0) * 0.5 * config.height;

    const double polar_rad = config.polar_resolution * M_PI / 180.0;
    const double ratio = config.cover_dis / splat.depth;
    // Legacy asin overflows for depth < cover_dis; clamp so no backend
    // produces a NaN point size.
    const double angle = std::asin(std::min(1.0, ratio));
    splat.half_px = std::ceil(angle / polar_rad);
    return std::isfinite(splat.u) && std::isfinite(splat.v_bottom) &&
           std::isfinite(splat.half_px) && splat.half_px >= 0.0;
}

// GL point-sprite square: fragment centres satisfy [centre, top) half-open
// intervals, matching the observed llvmpipe coverage.
inline bool square_covers(double centre_u, double centre_v,
                          const LidarSplat &splat) {
    return centre_u >= splat.u - splat.half_px &&
           centre_u < splat.u + splat.half_px &&
           centre_v >= splat.v_bottom - splat.half_px &&
           centre_v < splat.v_bottom + splat.half_px;
}

// Legacy pixel-centre reconstruction direction in the LiDAR body frame.
// This deliberately mirrors depth_to_pointcloud, including its v0/height
// constant, so CPU and CUDA output match the old GL point positions.
inline Eigen::Vector3d lidar_reconstruct_direction(int col, int row_topdown,
                                                   const LidarRenderConfig &config) {
    const double polar_rad = config.polar_resolution * M_PI / 180.0;
    const double u0 = config.width * 0.5;
    const double v0 = config.height * 0.5;
    const double theta_u = polar_rad * (col - u0);
    const double theta_v = polar_rad * (row_topdown - v0);
    Eigen::Vector3d direction;
    direction.x() = std::cos(theta_v) * std::cos(theta_u);
    direction.y() = -std::cos(theta_v) * std::sin(theta_u);
    direction.z() = -std::sin(theta_v);
    return direction;
}

}  // namespace raster
}  // namespace sensorsim
