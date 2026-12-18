#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "render_backend.hpp"

namespace sensorsim {

// Serial CPU reference implementation.  It owns no scene storage; the caller
// keeps the shared scene alive for the backend's lifetime.
class CpuDepthRenderer {
public:
    CpuDepthRenderer(const ScenePoints &scene, const DepthCameraConfig &config);

    std::vector<float> render(
        const Eigen::Isometry3d &world_from_optical) const;

private:
    const ScenePoints &scene_;
    DepthCameraConfig config_;
    size_t pixel_count_ = 0;
};

class CpuLidarRenderer {
public:
    CpuLidarRenderer(const ScenePoints &scene,
                     const LidarRenderConfig &config);

    std::vector<float> render(const Eigen::Isometry3d &world_from_lidar,
                              const LidarPattern &pattern) const;

private:
    const ScenePoints &scene_;
    LidarRenderConfig config_;
    size_t pixel_count_ = 0;
};

std::unique_ptr<RenderBackend> make_cpu_backend(
    std::shared_ptr<const ScenePoints> scene, const BackendOptions &options);

}  // namespace sensorsim
