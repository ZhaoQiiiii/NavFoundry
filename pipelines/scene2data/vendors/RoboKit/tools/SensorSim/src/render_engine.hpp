#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "render_backend.hpp"

namespace sensorsim {

// Injectable backend factories.  Production uses make_cpu_backend /
// make_cuda_backend; tests replace them to exercise the selection state
// machine without a GPU.
struct BackendFactories {
    std::function<std::unique_ptr<RenderBackend>()> cpu;
    std::function<std::unique_ptr<RenderBackend>()> cuda;
};

class RenderEngine {
public:
    RenderEngine(std::shared_ptr<const ScenePoints> scene,
                 const BackendOptions &options, const ComputeConfig &compute);

    RenderEngine(std::shared_ptr<const ScenePoints> scene,
                 const BackendOptions &options, const ComputeConfig &compute,
                 BackendFactories factories);

    std::vector<float> render_depth(
        const Eigen::Isometry3d &world_from_optical);
    std::vector<float> render_lidar(const Eigen::Isometry3d &world_from_lidar,
                                    const LidarPattern &pattern);

    ComputeBackend selected_backend() const { return selected_; }

private:
    void initialize();
    void fallback_to_cpu(const char *stage, const std::string &reason);

    std::shared_ptr<const ScenePoints> scene_;
    BackendOptions options_;
    ComputeConfig compute_;
    BackendFactories factories_;

    std::unique_ptr<RenderBackend> cuda_;
    std::unique_ptr<RenderBackend> cpu_;
    ComputeBackend selected_ = ComputeBackend::Cpu;
};

}  // namespace sensorsim
