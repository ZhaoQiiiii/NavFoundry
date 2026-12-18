#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "lidar_pattern.hpp"
#include "sensor_config.hpp"

namespace sensorsim {

struct ScenePoint {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float intensity = 0.0F;
};

using ScenePoints = std::vector<ScenePoint>;

enum class BackendFailure { Unavailable, ResourceExhausted, FatalExecution };

// A classified backend failure.  Map, scene and configuration errors are not
// BackendError: callers must not turn them into a CPU fallback.
class BackendError : public std::runtime_error {
public:
    BackendError(BackendFailure failure, const std::string &reason)
        : std::runtime_error(reason), failure_(failure) {}

    BackendFailure failure() const noexcept { return failure_; }

private:
    BackendFailure failure_;
};

// Initialisation inputs for a backend.  A depth-only process leaves `lidar`
// at its defaults and never parses it.
struct BackendOptions {
    SensorConfig sensors;
    LidarRenderConfig lidar;
};

// Both methods return contiguous, row-major data:
//   render_depth: width*height optical-axis Z values, top-down rows, NaN for
//                 invalid pixels;
//   render_lidar: world-coordinate XYZI (4 floats per point) in top-down row
//                 then ascending-u scan order.
class RenderBackend {
public:
    virtual ~RenderBackend() = default;

    virtual std::vector<float> render_depth(
        const Eigen::Isometry3d &world_from_optical) = 0;
    virtual std::vector<float> render_lidar(
        const Eigen::Isometry3d &world_from_lidar,
        const LidarPattern &pattern) = 0;
};

}  // namespace sensorsim
