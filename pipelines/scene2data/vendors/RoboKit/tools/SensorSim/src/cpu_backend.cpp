#include "cpu_backend.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace sensorsim {
namespace {

class CpuBackend : public RenderBackend {
public:
    CpuBackend(std::shared_ptr<const ScenePoints> scene,
               const BackendOptions &options)
        : scene_(std::move(scene)), options_(options) {
        if (!scene_ || scene_->empty()) {
            throw std::runtime_error("CPU backend: 场景为空");
        }
        if (sensor_uses_depth(options_.sensors.mode)) {
            depth_.reset(new CpuDepthRenderer(*scene_, options_.sensors.depth));
        }
        if (sensor_uses_lidar(options_.sensors.mode)) {
            lidar_.reset(new CpuLidarRenderer(*scene_, options_.lidar));
        }
    }

    std::vector<float> render_depth(
        const Eigen::Isometry3d &world_from_optical) override {
        if (!depth_) {
            throw std::runtime_error("CPU backend: 深度传感器未启用");
        }
        return depth_->render(world_from_optical);
    }

    std::vector<float> render_lidar(
        const Eigen::Isometry3d &world_from_lidar,
        const LidarPattern &pattern) override {
        if (!lidar_) {
            throw std::runtime_error("CPU backend: LiDAR 传感器未启用");
        }
        return lidar_->render(world_from_lidar, pattern);
    }

private:
    std::shared_ptr<const ScenePoints> scene_;
    BackendOptions options_;
    std::unique_ptr<CpuDepthRenderer> depth_;
    std::unique_ptr<CpuLidarRenderer> lidar_;
};

}  // namespace

std::unique_ptr<RenderBackend> make_cpu_backend(
    std::shared_ptr<const ScenePoints> scene, const BackendOptions &options) {
    return std::unique_ptr<RenderBackend>(
        new CpuBackend(std::move(scene), options));
}

}  // namespace sensorsim
