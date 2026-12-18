#include "sensor_geometry.hpp"

#include <cmath>
#include <limits>

namespace sensorsim {

Eigen::Isometry3d compose_sensor_pose(const Eigen::Isometry3d &world_from_body,
                                      const Eigen::Isometry3d &body_from_sensor) {
    return world_from_body * body_from_sensor;
}

Eigen::Isometry3d transform_from_extrinsics(const SensorExtrinsics &extrinsics) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.translation() = extrinsics.translation_xyz;
    transform.linear() = extrinsics.rotation_xyzw.normalized().toRotationMatrix();
    return transform;
}

Eigen::Vector2d project_optical_point(const Eigen::Vector3d &point,
                                      const DepthCameraConfig &config) {
    if (!point.allFinite() || !(point.z() > 0.0)) {
        return Eigen::Vector2d(std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::quiet_NaN());
    }
    return Eigen::Vector2d(config.fx * point.x() / point.z() + config.cx,
                           config.fy * point.y() / point.z() + config.cy);
}

}  // namespace sensorsim
