#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cpu_backend.hpp"
#include "raster_rules.hpp"

namespace sensorsim {

CpuLidarRenderer::CpuLidarRenderer(const ScenePoints &scene,
                                   const LidarRenderConfig &config)
    : scene_(scene), config_(config) {
    if (config_.width <= 0 || config_.height <= 0) {
        throw std::runtime_error("CPU LiDAR: 图像尺寸必须为正");
    }
    const uint64_t pixels = static_cast<uint64_t>(config_.width) *
                            static_cast<uint64_t>(config_.height);
    if (pixels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::runtime_error("CPU LiDAR: 图像尺寸溢出");
    }
    pixel_count_ = static_cast<size_t>(pixels);
}

std::vector<float> CpuLidarRenderer::render(
    const Eigen::Isometry3d &world_from_lidar,
    const LidarPattern &pattern) const {
    if (pattern.width != config_.width || pattern.height != config_.height ||
        pattern.mask.size() != pixel_count_) {
        throw std::runtime_error("CPU LiDAR: pattern 尺寸与配置不一致");
    }

    // Cleared depth buffer reads back as sensing_horizon in the legacy
    // renderer, so every no-hit pixel follows the inf-point rule.
    std::vector<float> depth(pixel_count_,
                             static_cast<float>(config_.sensing_horizon));
    const Eigen::Isometry3d body_from_world = world_from_lidar.inverse();
    for (const ScenePoint &point : scene_) {
        const Eigen::Vector3d body =
            body_from_world *
            Eigen::Vector3d(point.x, point.y, point.z);
        raster::LidarSplat splat;
        if (!raster::lidar_project(body, config_, splat)) {
            continue;
        }
        const int col_min = std::max(
            0, static_cast<int>(std::floor(splat.u - splat.half_px)));
        const int col_max = std::min(
            config_.width - 1,
            static_cast<int>(std::ceil(splat.u + splat.half_px)));
        const int row_min = std::max(
            0, static_cast<int>(std::floor(splat.v_bottom - splat.half_px)));
        const int row_max = std::min(
            config_.height - 1,
            static_cast<int>(std::ceil(splat.v_bottom + splat.half_px)));
        if (col_min > col_max || row_min > row_max) {
            continue;
        }
        const float value = static_cast<float>(splat.depth);
        for (int row = row_min; row <= row_max; ++row) {
            const double centre_v = static_cast<double>(row) + 0.5;
            const size_t row_offset =
                static_cast<size_t>(row) * static_cast<size_t>(config_.width);
            for (int col = col_min; col <= col_max; ++col) {
                const double centre_u = static_cast<double>(col) + 0.5;
                if (!raster::square_covers(centre_u, centre_v, splat)) {
                    continue;
                }
                float &pixel = depth[row_offset + static_cast<size_t>(col)];
                // GL_LESS: equal ranges keep the first input point.
                if (value < pixel) {
                    pixel = value;
                }
            }
        }
    }

    std::vector<float> output;
    for (int row_topdown = 0; row_topdown < config_.height; ++row_topdown) {
        const int row_bottom = config_.height - 1 - row_topdown;
        for (int col = 0; col < config_.width; ++col) {
            const size_t mask_index =
                static_cast<size_t>(row_topdown) * config_.width +
                static_cast<size_t>(col);
            if (pattern.mask[mask_index] == 0) {
                continue;
            }
            const float recovered =
                depth[static_cast<size_t>(row_bottom) * config_.width +
                      static_cast<size_t>(col)];
            const Eigen::Vector3d direction =
                raster::lidar_reconstruct_direction(col, row_topdown, config_);
            float distance = 0.0F;
            const float blind = static_cast<float>(config_.sensing_blind);
            const double horizon_edge =
                static_cast<double>(config_.sensing_horizon) - 0.1;
            if (recovered > blind && recovered < horizon_edge) {
                distance = recovered;
            } else if (config_.inf_point_en && recovered >= horizon_edge) {
                distance = static_cast<float>(2.0 * config_.sensing_horizon);
            } else {
                continue;
            }
            const Eigen::Vector3d world =
                world_from_lidar * (direction * static_cast<double>(distance));
            output.push_back(static_cast<float>(world.x()));
            output.push_back(static_cast<float>(world.y()));
            output.push_back(static_cast<float>(world.z()));
            // Static map intensity is intentionally unused, matching GL.
            output.push_back(0.0F);
        }
    }
    return output;
}

}  // namespace sensorsim
