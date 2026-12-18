#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "lidar_render_server.hpp"
#include "sensor_config.hpp"

namespace {

using sensorsim::ComputeConfig;
using sensorsim::LidarRenderServer;
using sensorsim::LidarRenderServerOptions;
using sensorsim::SensorConfig;

struct Options {
    LidarRenderServerOptions server;
    std::string backend;
    std::string cuda_device;
};

[[noreturn]] void usage(const char *program) {
    std::cerr << "用法: " << program
              << " --pcd_file PATH --config_file PATH"  // PATH: PCD/PLY
                 " [--host 127.0.0.1] [--pose_port 19082]"
                 " [--cloud_port 19083] [--frame_id world]"
                 " [--backend auto|cuda|cpu] [--cuda-device ID]\n";
    std::exit(2);
}

uint16_t parse_port(const std::string &value, const char *flag) {
    try {
        const int port = std::stoi(value);
        if (port < 1 || port > 65535) {
            throw std::out_of_range("port");
        }
        return static_cast<uint16_t>(port);
    } catch (const std::exception &) {
        std::cerr << flag << " 需要 1-65535 的端口: " << value << "\n";
        std::exit(2);
    }
}

Options parse_args(int argc, char **argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (index + 1 >= argc) {
            usage(argv[0]);
        }
        const std::string value = argv[++index];
        if (flag == "--pcd_file") {
            options.server.pcd_file = value;
        } else if (flag == "--config_file") {
            options.server.config_file = value;
        } else if (flag == "--host") {
            options.server.host = value;
        } else if (flag == "--pose_port") {
            options.server.pose_port = parse_port(value, "--pose_port");
        } else if (flag == "--cloud_port") {
            options.server.cloud_port = parse_port(value, "--cloud_port");
        } else if (flag == "--frame_id") {
            options.server.frame_id = value;
        } else if (flag == "--backend") {
            options.backend = value;
        } else if (flag == "--cuda-device") {
            options.cuda_device = value;
        } else {
            usage(argv[0]);
        }
    }
    if (options.server.pcd_file.empty() || options.server.config_file.empty()) {
        usage(argv[0]);
    }
    return options;
}

// The legacy entrypoint accepts a flat marsim params YAML or a merged
// SensorSim YAML.  A flat file has no mode/extrinsics; synthesise the
// version-1 defaults.
SensorConfig load_legacy_sensor_config(const std::string &path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception &error) {
        throw std::runtime_error("无法读取 legacy 配置 " + path + ": " +
                                 error.what());
    }
    if (!root.IsMap()) {
        throw std::runtime_error("legacy 配置顶层必须是映射: " + path);
    }
    if (root["mode"]) {
        SensorConfig config = sensorsim::load_sensor_config(path);
        if (!sensorsim::sensor_uses_lidar(config.mode)) {
            throw std::runtime_error("legacy 入口需要 LiDAR 模式: " + path);
        }
        return config;
    }
    const sensorsim::LidarRenderConfig lidar =
        sensorsim::load_lidar_render_config(path);
    SensorConfig config;
    config.mode = sensorsim::SensorMode::Lidar;
    config.world_frame = "world";
    config.body_frame = "base_link";
    config.lidar.config_path = path;
    config.lidar.rate_hz = lidar.sensing_rate;
    return config;
}

}  // namespace

int main(int argc, char **argv) {
    const Options options = parse_args(argc, argv);
    try {
        const SensorConfig config =
            load_legacy_sensor_config(options.server.config_file);
        ComputeConfig compute =
            sensorsim::load_compute_config(options.server.config_file);
        if (!options.backend.empty()) {
            compute.backend = sensorsim::parse_compute_backend(options.backend);
        }
        if (!options.cuda_device.empty()) {
            compute.device_id = sensorsim::parse_device_id(options.cuda_device);
        }
        LidarRenderServer server(options.server, config, compute);
        server.initialize();
        return server.run();
    } catch (const std::exception &error) {
        std::cerr << "legacy LiDAR 启动失败: " << error.what() << "\n";
        return 1;
    }
}
