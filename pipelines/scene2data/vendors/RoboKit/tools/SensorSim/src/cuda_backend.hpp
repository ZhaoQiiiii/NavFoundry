#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "render_backend.hpp"

namespace sensorsim {

// Shared device scene: uploaded once and referenced by the depth and LiDAR
// renderers of one CUDA backend.
class CudaScene {
public:
    CudaScene(const ScenePoints &scene, int device_id);
    ~CudaScene();

    CudaScene(const CudaScene &) = delete;
    CudaScene &operator=(const CudaScene &) = delete;

    const void *handle() const;
    size_t point_count() const;
    int uploads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// CUDA depth backend.  Every render reuses the device depth buffer.
class CudaDepthRenderer {
public:
    CudaDepthRenderer(const CudaScene &scene, const DepthCameraConfig &config,
                      int device_id);
    ~CudaDepthRenderer();

    CudaDepthRenderer(const CudaDepthRenderer &) = delete;
    CudaDepthRenderer &operator=(const CudaDepthRenderer &) = delete;

    std::vector<float> render(const Eigen::Isometry3d &world_from_optical);
    double last_copy_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// CUDA LiDAR backend.  Patterns come from the CPU generator and are uploaded
// once per request; the output is a host XYZI vector in the CPU order.
class CudaLidarRenderer {
public:
    CudaLidarRenderer(const CudaScene &scene, const LidarRenderConfig &config,
                      int device_id);
    ~CudaLidarRenderer();

    CudaLidarRenderer(const CudaLidarRenderer &) = delete;
    CudaLidarRenderer &operator=(const CudaLidarRenderer &) = delete;

    std::vector<float> render(const Eigen::Isometry3d &world_from_lidar,
                              const LidarPattern &pattern);
    double last_copy_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Exhaustive startup check: device count, device selection, a small
// allocation, a minimal kernel and a synchronisation.  Failures throw
// BackendError (Unavailable or ResourceExhausted).
void probe_cuda_device(int device_id);

std::unique_ptr<RenderBackend> make_cuda_backend(
    std::shared_ptr<const ScenePoints> scene, const BackendOptions &options,
    int device_id);

// Test/diagnostic helper: number of scene uploads for a CUDA backend, or 0
// for any other backend.
int cuda_scene_upload_count(const RenderBackend &backend);

}  // namespace sensorsim
