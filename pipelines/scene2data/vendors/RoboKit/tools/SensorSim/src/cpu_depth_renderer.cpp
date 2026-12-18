#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu_backend.hpp"
#include "raster_rules.hpp"

namespace sensorsim {

CpuDepthRenderer::CpuDepthRenderer(const ScenePoints &scene,
                                   const DepthCameraConfig &config)
    : scene_(scene), config_(config) {
    if (config_.width <= 0 || config_.height <= 0) {
        throw std::runtime_error("CPU depth: 图像尺寸必须为正");
    }
    const uint64_t pixels = static_cast<uint64_t>(config_.width) *
                            static_cast<uint64_t>(config_.height);
    if (pixels > kMaxDepthPayloadBytes / sizeof(float) ||
        pixels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::runtime_error("CPU depth: 图像尺寸溢出");
    }
    pixel_count_ = static_cast<size_t>(pixels);
}

std::vector<float> CpuDepthRenderer::render(
    const Eigen::Isometry3d &world_from_optical) const {
    const float infinity = std::numeric_limits<float>::infinity();
    std::vector<float> image(pixel_count_, infinity);

    const Eigen::Isometry3d optical_from_world =
        world_from_optical.inverse();
    for (const ScenePoint &point : scene_) {
        const Eigen::Vector3d optical =
            optical_from_world * Eigen::Vector3d(point.x, point.y, point.z);
        const double z = optical.z();
        if (!raster::depth_range_ok(z, config_)) {
            continue;
        }
        raster::DepthSplat splat;
        if (!raster::depth_project(optical, config_, splat)) {
            continue;
        }
        const int col_min = std::max(
            0, static_cast<int>(std::floor(splat.u - splat.radius_px)));
        const int col_max = std::min(
            config_.width - 1,
            static_cast<int>(std::ceil(splat.u + splat.radius_px)));
        const int row_min = std::max(
            0, static_cast<int>(std::floor(splat.v - splat.radius_px)));
        const int row_max = std::min(
            config_.height - 1,
            static_cast<int>(std::ceil(splat.v + splat.radius_px)));
        if (col_min > col_max || row_min > row_max) {
            continue;
        }
        const float depth = static_cast<float>(z);
        for (int row = row_min; row <= row_max; ++row) {
            const double dv = (static_cast<double>(row) + 0.5) - splat.v;
            const size_t row_offset =
                static_cast<size_t>(row) * static_cast<size_t>(config_.width);
            for (int col = col_min; col <= col_max; ++col) {
                const double du = (static_cast<double>(col) + 0.5) - splat.u;
                if (!raster::circle_covers(du, dv, splat.radius_px)) {
                    continue;
                }
                float &pixel = image[row_offset + static_cast<size_t>(col)];
                if (depth < pixel) {
                    pixel = depth;
                }
            }
        }
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (float &value : image) {
        if (!std::isfinite(value)) {
            value = nan;
        }
    }
    return image;
}

}  // namespace sensorsim
