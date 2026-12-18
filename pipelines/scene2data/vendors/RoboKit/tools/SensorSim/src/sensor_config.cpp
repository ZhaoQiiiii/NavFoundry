#include "sensor_config.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace sensorsim {
namespace {

[[noreturn]] void fail(const std::string &message) {
    throw std::runtime_error(message);
}

const YAML::Node require_map(const YAML::Node &parent, const char *key) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsMap()) {
        fail(std::string(key) + " 必须是映射");
    }
    return node;
}

std::string require_string(const YAML::Node &parent, const char *key,
                           const std::string &field) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsScalar() || node.as<std::string>().empty()) {
        fail(field + " 必须是非空字符串");
    }
    return node.as<std::string>();
}

double require_number(const YAML::Node &parent, const char *key,
                      const std::string &field) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsScalar()) {
        fail(field + " 必须是数值");
    }
    double value = 0.0;
    try {
        value = node.as<double>();
    } catch (const YAML::Exception &) {
        fail(field + " 必须是数值");
    }
    if (!std::isfinite(value)) {
        fail(field + " 必须是有限数值");
    }
    return value;
}

int require_integer(const YAML::Node &parent, const char *key,
                    const std::string &field) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsScalar()) {
        fail(field + " 必须是整数");
    }
    long long value = 0;
    try {
        value = node.as<long long>();
    } catch (const YAML::Exception &) {
        fail(field + " 必须是整数");
    }
    if (value < 0) {
        fail(field + " 不能为负");
    }
    if (value > 2147483647LL) {
        fail(field + " 过大");
    }
    return static_cast<int>(value);
}

Eigen::Vector3d require_vector3(const YAML::Node &parent, const char *key,
                                const std::string &field) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsSequence() || node.size() != 3) {
        fail(field + " 必须是长度 3 的数组");
    }
    Eigen::Vector3d value;
    for (size_t index = 0; index < 3; ++index) {
        const YAML::Node item = node[index];
        if (!item || !item.IsScalar()) {
            fail(field + " 必须全部是数值");
        }
        double number = 0.0;
        try {
            number = item.as<double>();
        } catch (const YAML::Exception &) {
            fail(field + " 必须全部是数值");
        }
        if (!std::isfinite(number)) {
            fail(field + " 必须全部是有限数值");
        }
        value[static_cast<Eigen::Index>(index)] = number;
    }
    return value;
}

Eigen::Quaterniond require_quaternion(const YAML::Node &parent, const char *key,
                                      const std::string &field) {
    const YAML::Node node = parent[key];
    if (!node || !node.IsSequence() || node.size() != 4) {
        fail(field + " 必须是长度 4 的 xyzw 数组");
    }
    double values[4];
    for (size_t index = 0; index < 4; ++index) {
        const YAML::Node item = node[index];
        if (!item || !item.IsScalar()) {
            fail(field + " 必须全部是数值");
        }
        try {
            values[index] = item.as<double>();
        } catch (const YAML::Exception &) {
            fail(field + " 必须全部是数值");
        }
        if (!std::isfinite(values[index])) {
            fail(field + " 必须全部是有限数值");
        }
    }
    Eigen::Quaterniond quaternion(values[3], values[0], values[1], values[2]);
    if (quaternion.norm() < 1e-9) {
        fail(field + " 四元数不能为零");
    }
    quaternion.normalize();
    return quaternion;
}

std::string resolve_path(const std::string &config_path, const std::string &value) {
    if (value.empty()) {
        fail("lidar.config 不能为空");
    }
    if (value.front() == '/') {
        return value;
    }
    const size_t slash = config_path.find_last_of('/');
    const std::string directory =
        slash == std::string::npos ? std::string(".") : config_path.substr(0, slash);
    return directory + "/" + value;
}

bool is_regular_file(const std::string &path) {
    struct stat info {};
    return ::stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

void load_extrinsics(const YAML::Node &parent, const std::string &section,
                     SensorExtrinsics &extrinsics) {
    const YAML::Node node = require_map(parent, "extrinsics");
    extrinsics.translation_xyz =
        require_vector3(node, "translation_xyz", section + ".extrinsics.translation_xyz");
    extrinsics.rotation_xyzw =
        require_quaternion(node, "rotation_xyzw", section + ".extrinsics.rotation_xyzw");
}

void load_depth(const YAML::Node &root, DepthCameraConfig &depth) {
    const YAML::Node node = require_map(root, "depth");
    depth.width = require_integer(node, "width", "depth.width");
    depth.height = require_integer(node, "height", "depth.height");
    if (depth.width <= 0 || depth.height <= 0) {
        fail("depth.width/height 必须为正");
    }
    const uint64_t width = static_cast<uint64_t>(depth.width);
    const uint64_t height = static_cast<uint64_t>(depth.height);
    if (width > kMaxDepthPayloadBytes / 4 || height > kMaxDepthPayloadBytes / 4) {
        fail("depth 图像尺寸超出 16 MiB 载荷上限");
    }
    if (width * height > kMaxDepthPayloadBytes / 4) {
        fail("depth 图像尺寸超出 16 MiB 载荷上限");
    }

    depth.fx = require_number(node, "fx", "depth.fx");
    depth.fy = require_number(node, "fy", "depth.fy");
    depth.cx = require_number(node, "cx", "depth.cx");
    depth.cy = require_number(node, "cy", "depth.cy");
    depth.near_m = require_number(node, "near_m", "depth.near_m");
    depth.far_m = require_number(node, "far_m", "depth.far_m");
    depth.rate_hz = require_number(node, "rate_hz", "depth.rate_hz");
    depth.point_radius_m =
        require_number(node, "point_radius_m", "depth.point_radius_m");
    depth.frame_id = require_string(node, "frame_id", "depth.frame_id");
    if (!(depth.fx > 0.0) || !(depth.fy > 0.0)) {
        fail("depth.fx/fy 必须大于 0");
    }
    if (!(depth.near_m > 0.0)) {
        fail("depth.near_m 必须大于 0");
    }
    if (!(depth.far_m > depth.near_m)) {
        fail("depth.far_m 必须大于 near_m");
    }
    if (!(depth.rate_hz > 0.0)) {
        fail("depth.rate_hz 必须大于 0");
    }
    if (depth.point_radius_m < 0.0) {
        fail("depth.point_radius_m 不能为负");
    }
    load_extrinsics(node, "depth", depth.extrinsics);
}

void load_lidar(const YAML::Node &root, const std::string &config_path,
                LidarConfig &lidar) {
    const YAML::Node node = require_map(root, "lidar");
    const YAML::Node legacy_config = node["config"];
    const YAML::Node inline_marsim = node["marsim"];
    if (legacy_config && inline_marsim) {
        fail("lidar.config 与 lidar.marsim 不能同时设置");
    }
    if (!legacy_config && !inline_marsim) {
        fail("lidar 需要 config 或 marsim");
    }
    if (inline_marsim) {
        if (!inline_marsim.IsMap()) {
            fail("lidar.marsim 必须是映射");
        }
        (void)require_number(inline_marsim, "sensing_blind",
                             "lidar.marsim.sensing_blind");
        (void)require_number(inline_marsim, "sensing_horizon",
                             "lidar.marsim.sensing_horizon");
        (void)require_integer(inline_marsim, "sensing_rate",
                              "lidar.marsim.sensing_rate");
        (void)require_integer(inline_marsim, "lidar_type",
                              "lidar.marsim.lidar_type");
        lidar.config_path = config_path;
        lidar.marsim_inline = true;
    } else {
        lidar.config_path =
            resolve_path(config_path, require_string(node, "config", "lidar.config"));
        if (!is_regular_file(lidar.config_path)) {
            fail("lidar.config 文件不存在: " + lidar.config_path);
        }
        lidar.marsim_inline = false;
    }
    lidar.rate_hz = require_number(node, "rate_hz", "lidar.rate_hz");
    if (!(lidar.rate_hz > 0.0)) {
        fail("lidar.rate_hz 必须大于 0");
    }
    load_extrinsics(node, "lidar", lidar.extrinsics);
}

}  // namespace

MarsimConfigFile::MarsimConfigFile(const std::string &config_path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(config_path);
    } catch (const YAML::Exception &error) {
        fail("无法读取 marsim 配置 " + config_path + ": " + error.what());
    }
    if (!root.IsMap()) {
        fail("marsim 配置顶层必须是映射: " + config_path);
    }
    const YAML::Node lidar = root["lidar"];
    YAML::Node marsim;
    if (lidar && lidar.IsMap()) {
        marsim = lidar["marsim"];
    }
    if (!marsim.IsDefined() || marsim.IsNull()) {
        path_ = config_path;
        return;
    }
    if (!marsim.IsMap()) {
        fail("lidar.marsim 必须是映射: " + config_path);
    }

    const std::string contents = YAML::Dump(marsim);
    std::string directory = "/tmp";
    if (const char *tmpdir = std::getenv("TMPDIR"); tmpdir && *tmpdir) {
        directory = tmpdir;
    }
    std::string pattern = directory + "/sensorsim-marsim-XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    const int descriptor = ::mkstemp(buffer.data());
    if (descriptor < 0) {
        fail("无法创建 marsim 临时配置: " + std::string(std::strerror(errno)));
    }

    size_t offset = 0;
    while (offset < contents.size()) {
        const ssize_t written = ::write(descriptor, contents.data() + offset,
                                        contents.size() - offset);
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            const std::string message = std::strerror(errno);
            ::close(descriptor);
            ::unlink(buffer.data());
            fail("无法写入 marsim 临时配置: " + message);
        }
        offset += static_cast<size_t>(written);
    }
    if (::close(descriptor) != 0) {
        const std::string message = std::strerror(errno);
        ::unlink(buffer.data());
        fail("无法关闭 marsim 临时配置: " + message);
    }
    path_ = buffer.data();
    temporary_ = true;
}

MarsimConfigFile::~MarsimConfigFile() {
    if (temporary_ && !path_.empty()) {
        ::unlink(path_.c_str());
    }
}

SensorConfig load_sensor_config(const std::string &path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception &error) {
        fail("无法读取传感器配置 " + path + ": " + error.what());
    }
    if (!root.IsMap()) {
        fail("传感器配置顶层必须是映射");
    }

    SensorConfig config;
    const std::string mode = require_string(root, "mode", "mode");
    if (mode == "lidar") {
        config.mode = SensorMode::Lidar;
    } else if (mode == "depth") {
        config.mode = SensorMode::Depth;
    } else if (mode == "both") {
        config.mode = SensorMode::Both;
    } else {
        fail("mode 必须是 lidar/depth/both: " + mode);
    }

    config.world_frame = require_string(root, "world_frame", "world_frame");
    config.body_frame = require_string(root, "body_frame", "body_frame");

    if (sensor_uses_lidar(config.mode)) {
        load_lidar(root, path, config.lidar);
    }
    if (sensor_uses_depth(config.mode)) {
        load_depth(root, config.depth);
    }
    return config;
}

namespace {

YAML::Node load_yaml_map(const std::string &path, const std::string &label) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception &error) {
        fail("无法读取" + label + " " + path + ": " + error.what());
    }
    if (!root.IsMap()) {
        fail(label + "顶层必须是映射: " + path);
    }
    return root;
}

double optional_number(const YAML::Node &node, const char *key,
                       double fallback, const std::string &field) {
    const YAML::Node item = node[key];
    if (!item) {
        return fallback;
    }
    if (!item.IsScalar()) {
        fail(field + " 必须是数值");
    }
    double value = 0.0;
    try {
        value = item.as<double>();
    } catch (const YAML::Exception &) {
        fail(field + " 必须是数值");
    }
    if (!std::isfinite(value)) {
        fail(field + " 必须是有限数值");
    }
    return value;
}

int optional_integer(const YAML::Node &node, const char *key, int fallback,
                     const std::string &field) {
    const YAML::Node item = node[key];
    if (!item) {
        return fallback;
    }
    if (!item.IsScalar()) {
        fail(field + " 必须是整数");
    }
    long long value = 0;
    try {
        value = item.as<long long>();
    } catch (const YAML::Exception &) {
        fail(field + " 必须是整数");
    }
    if (value < 0) {
        fail(field + " 不能为负");
    }
    if (value > 2147483647LL) {
        fail(field + " 过大");
    }
    return static_cast<int>(value);
}

bool optional_boolean(const YAML::Node &node, const char *key, bool fallback,
                      const std::string &field) {
    const YAML::Node item = node[key];
    if (!item) {
        return fallback;
    }
    if (!item.IsScalar()) {
        fail(field + " 必须是布尔值");
    }
    try {
        return item.as<bool>();
    } catch (const YAML::Exception &) {
        fail(field + " 必须是布尔值");
    }
}

void derive_lidar_render_config(LidarRenderConfig &config,
                                const std::string &source) {
    if (!(config.polar_resolution > 0.0) || !(config.polar_resolution < 360.0)) {
        fail(source + ": polar_resolution 必须在 (0, 360) 内");
    }
    if (!(config.downsample_res > 0.0)) {
        fail(source + ": downsample_res 必须大于 0");
    }
    if (!(config.vertical_fov > 0.0) || config.vertical_fov > 180.0) {
        fail(source + ": vertical_fov 必须在 (0, 180] 内");
    }
    if (!(config.yaw_fov > 0.0) || config.yaw_fov > 360.0) {
        fail(source + ": yaw_fov 必须在 (0, 360] 内");
    }
    if (!(config.sensing_blind >= 0.0)) {
        fail(source + ": sensing_blind 不能为负");
    }
    if (!(config.sensing_horizon > config.sensing_blind)) {
        fail(source + ": sensing_horizon 必须大于 sensing_blind");
    }
    if (config.sensing_rate <= 0) {
        fail(source + ": sensing_rate 必须大于 0");
    }
    if (config.lidar_type < 0 || config.lidar_type > 3) {
        fail(source + ": lidar_type 必须是 0/1/2/3");
    }

    const double horizontal_fov = config.is_360lidar ? 360.0 : config.yaw_fov;
    const double width = std::ceil(horizontal_fov / config.polar_resolution);
    const double height = std::ceil(config.vertical_fov / config.polar_resolution);
    if (width < 1.0 || height < 1.0 || width > 2147483647.0 ||
        height > 2147483647.0) {
        fail(source + ": 派生图像尺寸无效");
    }
    config.width = static_cast<int>(width);
    config.height = static_cast<int>(height);
    config.cover_dis = 0.55 * 1.7321 * config.downsample_res;
    const double half_angle =
        0.5 * config.polar_resolution * M_PI / 180.0;
    config.effect_range = config.cover_dis / std::sin(half_angle);
    if (!std::isfinite(config.effect_range) || config.effect_range <= 0.0) {
        fail(source + ": 派生 effect_range 无效");
    }
}

}  // namespace

LidarRenderConfig::LidarRenderConfig() {
    derive_lidar_render_config(*this, "默认 LidarRenderConfig");
}

ComputeConfig load_compute_config(const std::string &path) {
    const YAML::Node root = load_yaml_map(path, "配置");
    ComputeConfig config;
    const YAML::Node compute = root["compute"];
    if (!compute) {
        return config;
    }
    if (!compute.IsMap()) {
        fail("compute 必须是映射: " + path);
    }
    const YAML::Node backend = compute["backend"];
    if (backend) {
        if (!backend.IsScalar()) {
            fail("compute.backend 必须是 auto/cuda/cpu");
        }
        config.backend = parse_compute_backend(backend.as<std::string>());
    }
    const YAML::Node device = compute["device_id"];
    if (device) {
        if (!device.IsScalar()) {
            fail("compute.device_id 必须是非负整数");
        }
        config.device_id = parse_device_id(device.as<std::string>());
    }
    return config;
}

LidarRenderConfig load_lidar_render_config(const std::string &path) {
    YAML::Node node = load_yaml_map(path, "LiDAR 配置");

    const YAML::Node lidar = node["lidar"];
    if (lidar && lidar.IsMap()) {
        const YAML::Node inline_marsim = lidar["marsim"];
        const YAML::Node legacy_config = lidar["config"];
        if (inline_marsim && legacy_config) {
            fail("lidar.config 与 lidar.marsim 不能同时设置");
        }
        if (inline_marsim) {
            if (!inline_marsim.IsMap()) {
                fail("lidar.marsim 必须是映射");
            }
            node = inline_marsim;
        } else if (legacy_config) {
            const std::string resolved =
                resolve_path(path, require_string(lidar, "config", "lidar.config"));
            if (!is_regular_file(resolved)) {
                fail("lidar.config 文件不存在: " + resolved);
            }
            node = load_yaml_map(resolved, "LiDAR 配置");
        } else {
            fail("lidar 需要 config 或 marsim");
        }
    }

    LidarRenderConfig config;
    config.lidar_type =
        optional_integer(node, "lidar_type", config.lidar_type, "lidar_type");
    config.is_360lidar =
        optional_boolean(node, "is_360lidar", config.is_360lidar, "is_360lidar");
    config.polar_resolution = optional_number(
        node, "polar_resolution", config.polar_resolution, "polar_resolution");
    config.downsample_res = optional_number(
        node, "downsample_res", config.downsample_res, "downsample_res");
    config.yaw_fov =
        optional_number(node, "yaw_fov", config.yaw_fov, "yaw_fov");
    config.vertical_fov = optional_number(
        node, "vertical_fov", config.vertical_fov, "vertical_fov");
    config.sensing_blind = optional_number(
        node, "sensing_blind", config.sensing_blind, "sensing_blind");
    config.sensing_horizon = optional_number(
        node, "sensing_horizon", config.sensing_horizon, "sensing_horizon");
    config.sensing_rate = optional_integer(
        node, "sensing_rate", config.sensing_rate, "sensing_rate");
    config.inf_point_en = optional_boolean(
        node, "inf_point_en", config.inf_point_en, "inf_point_en");
    config.depth_image_en = optional_boolean(
        node, "depth_image_en", config.depth_image_en, "depth_image_en");
    config.print_time_consumption = optional_boolean(
        node, "print_time_consumption", config.print_time_consumption,
        "print_time_consumption");
    if (config.depth_image_en) {
        fail("depth_image_en=true 仅支持旧 OpenGL reference；"
             "CPU/CUDA 后端不能启用");
    }

    derive_lidar_render_config(config, path);
    return config;
}

ComputeBackend parse_compute_backend(const std::string &value) {
    if (value == "auto") {
        return ComputeBackend::Auto;
    }
    if (value == "cuda") {
        return ComputeBackend::Cuda;
    }
    if (value == "cpu") {
        return ComputeBackend::Cpu;
    }
    fail("compute.backend 必须是 auto/cuda/cpu: " + value);
}

const char *compute_backend_name(ComputeBackend backend) {
    switch (backend) {
        case ComputeBackend::Auto:
            return "auto";
        case ComputeBackend::Cuda:
            return "cuda";
        case ComputeBackend::Cpu:
            return "cpu";
    }
    return "unknown";
}

int parse_device_id(const std::string &value) {
    if (value.empty()) {
        fail("compute.device_id 必须是非负整数");
    }
    for (char character : value) {
        if (character < '0' || character > '9') {
            fail("compute.device_id 必须是非负整数: " + value);
        }
    }
    errno = 0;
    char *end = nullptr;
    const long long parsed = std::strtoll(value.c_str(), &end, 10);
    if (errno == ERANGE || end == value.c_str() || *end != '\0' ||
        parsed < 0 || parsed > 2147483647LL) {
        fail("compute.device_id 必须是非负 32 位整数: " + value);
    }
    return static_cast<int>(parsed);
}

const char *sensor_mode_name(SensorMode mode) {
    switch (mode) {
        case SensorMode::Lidar:
            return "lidar";
        case SensorMode::Depth:
            return "depth";
        case SensorMode::Both:
            return "both";
    }
    return "unknown";
}

bool sensor_uses_lidar(SensorMode mode) {
    return mode == SensorMode::Lidar || mode == SensorMode::Both;
}

bool sensor_uses_depth(SensorMode mode) {
    return mode == SensorMode::Depth || mode == SensorMode::Both;
}

}  // namespace sensorsim
