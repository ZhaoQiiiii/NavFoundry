#include "cuda_backend.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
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

}  // namespace

struct CudaDepthRenderer::Impl {
    void *state = nullptr;
    size_t pixel_count = 0;

    ~Impl() {
        if (state != nullptr) {
            sensorsim_cuda_depth_destroy(state);
        }
    }
};

CudaDepthRenderer::CudaDepthRenderer(const CudaScene &scene,
                                     const DepthCameraConfig &config,
                                     int device_id) {
    if (config.width <= 0 || config.height <= 0) {
        throw std::runtime_error("CUDA depth: 图像尺寸必须为正");
    }
    const uint64_t pixels = static_cast<uint64_t>(config.width) *
                            static_cast<uint64_t>(config.height);
    if (pixels > kMaxDepthPayloadBytes / sizeof(float) ||
        pixels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::runtime_error("CUDA depth: 图像尺寸溢出");
    }

    auto impl = std::make_unique<Impl>();
    char error[512] = {};
    int status = kCudaBridgeOk;
    impl->state = sensorsim_cuda_depth_create(
        scene.handle(), scene.point_count(), config.width, config.height,
        config.fx, config.fy, config.cx, config.cy, config.near_m, config.far_m,
        config.point_radius_m, device_id, &status, error, sizeof(error));
    if (impl->state == nullptr) {
        throw BackendError(failure_for(status), bridge_error(error));
    }
    impl->pixel_count = static_cast<size_t>(pixels);
    impl_ = std::move(impl);
}

CudaDepthRenderer::~CudaDepthRenderer() = default;

double CudaDepthRenderer::last_copy_ms() const {
    return impl_ ? sensorsim_cuda_depth_last_copy_ms(impl_->state) : 0.0;
}

std::vector<float> CudaDepthRenderer::render(
    const Eigen::Isometry3d &world_from_optical) {
    if (!impl_) {
        throw std::runtime_error("CUDA depth: renderer 未初始化");
    }
    const Eigen::Isometry3d optical_from_world = world_from_optical.inverse();
    Eigen::Matrix<double, 3, 4> view;
    view.block<3, 3>(0, 0) = optical_from_world.linear();
    view.block<3, 1>(0, 3) = optical_from_world.translation();
    // Eigen is column-major by default; the kernel expects row-major 3x4.
    double view_row_major[12];
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            view_row_major[row * 4 + col] = view(row, col);
        }
    }

    std::vector<float> depth(impl_->pixel_count);
    char error[512] = {};
    const int status = sensorsim_cuda_depth_render(
        impl_->state, view_row_major, depth.data(), error, sizeof(error));
    if (status != kCudaBridgeOk) {
        throw BackendError(failure_for(status), bridge_error(error));
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (float &value : depth) {
        if (!std::isfinite(value)) {
            value = nan;
        }
    }
    return depth;
}

}  // namespace sensorsim
