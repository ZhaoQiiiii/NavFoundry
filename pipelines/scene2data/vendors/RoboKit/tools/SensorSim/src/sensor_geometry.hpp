#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sensor_config.hpp"

namespace sensorsim {

// world_from_sensor = world_from_body * body_from_sensor.
Eigen::Isometry3d compose_sensor_pose(const Eigen::Isometry3d &world_from_body,
                                      const Eigen::Isometry3d &body_from_sensor);

// T_body_sensor from the configured translation and xyzw quaternion.
Eigen::Isometry3d transform_from_extrinsics(const SensorExtrinsics &extrinsics);

// Pinhole projection in the optical frame: u=fx*X/Z+cx, v=fy*Y/Z+cy.
// Points at or behind the camera plane return NaN.
Eigen::Vector2d project_optical_point(const Eigen::Vector3d &point,
                                      const DepthCameraConfig &config);

}  // namespace sensorsim
