#include "cuda_backend.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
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

void copy_row_major(const Eigen::Matrix<double, 3, 4> &matrix,
                    double *destination) {
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            destination[row * 4 + col] = matrix(row, col);
        }
    }
}

}  // namespace

struct CudaLidarRenderer::Impl {
    void *state = nullptr;
    size_t pixel_count = 0;

    ~Impl() {
        if (state != nullptr) {
            sensorsim_cuda_lidar_destroy(state);
        }
    }
};

CudaLidarRenderer::CudaLidarRenderer(const CudaScene &scene,
                                     const LidarRenderConfig &config,
                                     int device_id) {
    if (config.width <= 0 || config.height <= 0) {
        throw std::runtime_error("CUDA LiDAR: 图像尺寸必须为正");
    }
    auto impl = std::make_unique<Impl>();
    char error[512] = {};
    int status = kCudaBridgeOk;
    impl->state = sensorsim_cuda_lidar_create(
        scene.handle(), scene.point_count(), config.width, config.height,
        config.polar_resolution, config.yaw_fov, config.vertical_fov,
        config.sensing_blind, config.sensing_horizon, config.cover_dis,
        config.inf_point_en ? 1 : 0, device_id, &status, error, sizeof(error));
    if (impl->state == nullptr) {
        throw BackendError(failure_for(status), bridge_error(error));
    }
    impl->pixel_count =
        static_cast<size_t>(config.width) * static_cast<size_t>(config.height);
    impl_ = std::move(impl);
}

CudaLidarRenderer::~CudaLidarRenderer() = default;

double CudaLidarRenderer::last_copy_ms() const {
    return impl_ ? sensorsim_cuda_lidar_last_copy_ms(impl_->state) : 0.0;
}

std::vector<float> CudaLidarRenderer::render(
    const Eigen::Isometry3d &world_from_lidar, const LidarPattern &pattern) {
    if (!impl_) {
        throw std::runtime_error("CUDA LiDAR: renderer 未初始化");
    }
    if (pattern.width <= 0 || pattern.height <= 0 ||
        pattern.mask.size() != impl_->pixel_count) {
        throw std::runtime_error("CUDA LiDAR: pattern 尺寸与配置不一致");
    }

    const Eigen::Isometry3d body_from_world = world_from_lidar.inverse();
    Eigen::Matrix<double, 3, 4> body_view;
    body_view.block<3, 3>(0, 0) = body_from_world.linear();
    body_view.block<3, 1>(0, 3) = body_from_world.translation();
    Eigen::Matrix<double, 3, 4> world_view;
    world_view.block<3, 3>(0, 0) = world_from_lidar.linear();
    world_view.block<3, 1>(0, 3) = world_from_lidar.translation();
    double body_row_major[12];
    double world_row_major[12];
    copy_row_major(body_view, body_row_major);
    copy_row_major(world_view, world_row_major);

    std::vector<float> output(impl_->pixel_count * 4);
    size_t out_floats = 0;
    char error[512] = {};
    const int status = sensorsim_cuda_lidar_render(
        impl_->state, body_row_major, world_row_major, pattern.mask.data(),
        pattern.mask.size(), output.data(), output.size(), &out_floats, error,
        sizeof(error));
    if (status != kCudaBridgeOk) {
        throw BackendError(failure_for(status), bridge_error(error));
    }
    output.resize(out_floats);
    return output;
}

}  // namespace sensorsim
