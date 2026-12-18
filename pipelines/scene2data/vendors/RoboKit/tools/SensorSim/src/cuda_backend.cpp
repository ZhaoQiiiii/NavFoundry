// g++ side of the CUDA backend: Eigen/STL ownership, factory and error
// classification.  The nvcc side only sees the POD bridge in cuda_bridge.hpp.

#include "cuda_backend.hpp"

#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda_bridge.hpp"

namespace sensorsim {
namespace {

BackendFailure failure_for(int status) {
    switch (status) {
        case kCudaBridgeResource:
            return BackendFailure::ResourceExhausted;
        case kCudaBridgeUnavailable:
            return BackendFailure::Unavailable;
        default:
            return BackendFailure::FatalExecution;
    }
}

std::string bridge_error(const char *buffer) {
    return buffer[0] != '\0' ? std::string(buffer) : std::string("CUDA 错误");
}

class CudaBackend final : public RenderBackend {
public:
    CudaBackend(std::shared_ptr<const ScenePoints> scene,
                const BackendOptions &options, int device_id)
        : scene_(std::move(scene)), options_(options) {
        device_scene_ = std::make_unique<CudaScene>(*scene_, device_id);
        if (sensor_uses_depth(options_.sensors.mode)) {
            depth_ = std::make_unique<CudaDepthRenderer>(
                *device_scene_, options_.sensors.depth, device_id);
        }
        if (sensor_uses_lidar(options_.sensors.mode)) {
            lidar_ = std::make_unique<CudaLidarRenderer>(
                *device_scene_, options_.lidar, device_id);
        }
    }

    std::vector<float> render_depth(
        const Eigen::Isometry3d &world_from_optical) override {
        if (!depth_) {
            throw std::runtime_error("CUDA backend: 深度传感器未启用");
        }
        return depth_->render(world_from_optical);
    }

    std::vector<float> render_lidar(
        const Eigen::Isometry3d &world_from_lidar,
        const LidarPattern &pattern) override {
        if (!lidar_) {
            throw std::runtime_error("CUDA backend: LiDAR 传感器未启用");
        }
        return lidar_->render(world_from_lidar, pattern);
    }

    int scene_uploads() const {
        return device_scene_ ? device_scene_->uploads() : 0;
    }

private:
    std::shared_ptr<const ScenePoints> scene_;
    BackendOptions options_;
    std::unique_ptr<CudaScene> device_scene_;
    std::unique_ptr<CudaDepthRenderer> depth_;
    std::unique_ptr<CudaLidarRenderer> lidar_;
};

}  // namespace

struct CudaScene::Impl {
    void *state = nullptr;
    size_t point_count = 0;

    ~Impl() {
        if (state != nullptr) {
            sensorsim_cuda_scene_destroy(state);
        }
    }
};

CudaScene::CudaScene(const ScenePoints &scene, int device_id) {
    if (scene.empty()) {
        throw std::runtime_error("CUDA scene: 场景为空");
    }
    auto impl = std::make_unique<Impl>();
    char error[512] = {};
    int status = kCudaBridgeOk;
    impl->state = sensorsim_cuda_scene_create(
        reinterpret_cast<const float *>(scene.data()), scene.size(), device_id,
        &status, error, sizeof(error));
    if (impl->state == nullptr) {
        throw BackendError(failure_for(status), bridge_error(error));
    }
    impl->point_count = scene.size();
    impl_ = std::move(impl);
}

CudaScene::~CudaScene() = default;

const void *CudaScene::handle() const { return impl_->state; }

size_t CudaScene::point_count() const { return impl_->point_count; }

int CudaScene::uploads() const {
    return impl_ ? sensorsim_cuda_scene_uploads(impl_->state) : 0;
}

void probe_cuda_device(int device_id) {
    char error[512] = {};
    const int status = sensorsim_cuda_probe(device_id, error, sizeof(error));
    if (status != kCudaBridgeOk) {
        throw BackendError(failure_for(status), bridge_error(error));
    }
}

std::unique_ptr<RenderBackend> make_cuda_backend(
    std::shared_ptr<const ScenePoints> scene, const BackendOptions &options,
    int device_id) {
    if (!scene || scene->empty()) {
        throw std::runtime_error("CUDA backend: 场景为空");
    }
    probe_cuda_device(device_id);
    try {
        return std::unique_ptr<RenderBackend>(
            new CudaBackend(std::move(scene), options, device_id));
    } catch (const std::bad_alloc &) {
        throw BackendError(BackendFailure::ResourceExhausted,
                           "CUDA backend: 主机内存不足");
    }
}

int cuda_scene_upload_count(const RenderBackend &backend) {
    const auto *cuda = dynamic_cast<const CudaBackend *>(&backend);
    return cuda != nullptr ? cuda->scene_uploads() : 0;
}

}  // namespace sensorsim
