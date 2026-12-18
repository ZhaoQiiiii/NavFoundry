#pragma once

#include <cstdint>
#include <string>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace sensorsim {

// The depth payload shares the 16 MiB limit of the LDSM framing.
constexpr uint64_t kMaxDepthPayloadBytes = 16ULL * 1024 * 1024;

enum class SensorMode { Lidar, Depth, Both };

enum class ComputeBackend { Auto, Cuda, Cpu };

struct ComputeConfig {
    ComputeBackend backend = ComputeBackend::Auto;
    int device_id = 0;
};

// Scalar LiDAR parameters needed by the CPU/CUDA backends, mirroring the
// legacy marsim Config without any OpenGL/OpenCV types.  width/height and the
// derived coverage fields are computed at load time.
struct LidarRenderConfig {
    LidarRenderConfig();

    int lidar_type = 0;  // 0 undefined, 1 AVIA, 2 GENERAL_360, 3 MID_360
    bool is_360lidar = true;
    double polar_resolution = 0.1;
    double downsample_res = 0.01;
    double yaw_fov = 360.0;
    double vertical_fov = 77.4;
    double sensing_blind = 0.1;
    double sensing_horizon = 10.0;
    int sensing_rate = 10;
    bool inf_point_en = false;
    bool depth_image_en = false;
    bool print_time_consumption = false;
    double cover_dis = 0.0;
    double effect_range = 0.0;
    int width = 0;
    int height = 0;
};

struct SensorExtrinsics {
    // T_body_sensor: maps sensor-frame points into the body frame.
    Eigen::Vector3d translation_xyz = Eigen::Vector3d::Zero();
    Eigen::Quaterniond rotation_xyzw = Eigen::Quaterniond::Identity();
};

struct DepthCameraConfig {
    int width = 160;
    int height = 96;
    double fx = 80.0;
    double fy = 80.0;
    double cx = 79.5;
    double cy = 47.5;
    double near_m = 0.1;
    double far_m = 20.0;
    double point_radius_m = 0.1;
    double rate_hz = 30.0;
    std::string frame_id = "depth_optical";
    SensorExtrinsics extrinsics;
};

struct LidarConfig {
    // Path passed to MarsimConfigFile. For inline lidar.marsim this is the
    // SensorSim YAML itself; otherwise it is the resolved lidar.config file.
    std::string config_path;
    bool marsim_inline = false;
    double rate_hz = 10.0;
    SensorExtrinsics extrinsics;
};

// Resolves the file passed to MarsimRender. A merged SensorSim YAML with a
// lidar.marsim mapping is written to a temporary flat YAML; the file is
// removed when this object is destroyed. Flat legacy files are used as-is.
class MarsimConfigFile {
public:
    explicit MarsimConfigFile(const std::string &config_path);
    ~MarsimConfigFile();
    MarsimConfigFile(const MarsimConfigFile &) = delete;
    MarsimConfigFile &operator=(const MarsimConfigFile &) = delete;

    const std::string &path() const { return path_; }

private:
    std::string path_;
    bool temporary_ = false;
};

struct SensorConfig {
    SensorMode mode = SensorMode::Both;
    std::string world_frame = "world";
    std::string body_frame = "base_link";
    DepthCameraConfig depth;
    LidarConfig lidar;
};

SensorConfig load_sensor_config(const std::string &path);

// Reads the top-level `compute` mapping from a merged or flat YAML.  A
// missing mapping means auto / device 0; a legacy YAML therefore needs no
// `mode` key.
ComputeConfig load_compute_config(const std::string &path);

// Reads LiDAR scalars from `lidar.marsim`, a referenced legacy
// `lidar.config`, or a flat legacy YAML.  depth_image_en=true is rejected:
// the CPU/CUDA backends have no OpenCV window.
LidarRenderConfig load_lidar_render_config(const std::string &path);

ComputeBackend parse_compute_backend(const std::string &value);
const char *compute_backend_name(ComputeBackend backend);
// Non-negative decimal integer that fits int; rejects signs, floats and
// overflow.
int parse_device_id(const std::string &value);

const char *sensor_mode_name(SensorMode mode);
bool sensor_uses_lidar(SensorMode mode);
bool sensor_uses_depth(SensorMode mode);

}  // namespace sensorsim
