#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sensor_config.hpp"

namespace sensorsim {

constexpr uint32_t kSensorProtocolVersion = 2;
constexpr char kDepthSensorId[] = "depth_camera";
constexpr char kLidarSensorId[] = "lidar";

struct SensorPose {
    uint64_t seq = 0;
    int64_t stamp_sec = 0;
    int64_t stamp_nsec = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
    std::string world_frame;
    std::string body_frame;
};

struct DepthFrame {
    std::string sensor_id = kDepthSensorId;
    uint32_t version = kSensorProtocolVersion;
    uint64_t frame_seq = 0;
    uint64_t pose_seq = 0;
    int64_t stamp_sec = 0;
    int64_t stamp_nsec = 0;
    std::string frame_id = "depth_optical";
    int width = 0;
    int height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double near_m = 0.0;
    double far_m = 0.0;
    std::vector<float> depth_m;
};

struct SensorCloudFrame {
    std::string sensor_id = kLidarSensorId;
    uint64_t frame_seq = 0;
    uint64_t pose_seq = 0;
    int64_t stamp_sec = 0;
    int64_t stamp_nsec = 0;
    std::string frame_id = "world";
    uint64_t point_count = 0;
    std::vector<float> xyz_i;
};

bool parse_sensor_pose(const std::string &header_json,
                       const std::string &expected_world_frame,
                       const std::string &expected_body_frame,
                       SensorPose &pose, std::string &error);
std::string encode_sensor_pose_header(const SensorPose &pose, std::string &error);

std::string encode_depth_header(const DepthFrame &frame, std::string &error);
bool parse_depth_header(const std::string &header_json, size_t payload_length,
                        DepthFrame &frame, std::string &error);
bool decode_depth_payload(const std::vector<uint8_t> &payload, DepthFrame &frame,
                          std::string &error);

std::string encode_sensor_cloud_header(const SensorCloudFrame &frame,
                                       std::string &error);
bool parse_sensor_cloud_header(const std::string &header_json,
                               size_t payload_length, SensorCloudFrame &frame,
                               std::string &error);

}  // namespace sensorsim
