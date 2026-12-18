#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "render_backend.hpp"
#include "render_engine.hpp"
#include "sensor_config.hpp"

namespace sensorsim {

struct SensorSimServerOptions {
    std::string pcd_file;
    std::string config_file;
    std::string host = "127.0.0.1";
    uint16_t pose_port = 19100;
    uint16_t cloud_port = 19101;
    uint16_t depth_port = 19102;
};

// Version 2 SensorSim server.  Production constructs it with the default
// constructors; the fault-injection test supplies BackendFactories.
class SensorSimServer {
public:
    SensorSimServer(SensorSimServerOptions options, SensorConfig config,
                    ComputeConfig compute);
    SensorSimServer(SensorSimServerOptions options, SensorConfig config,
                    ComputeConfig compute, BackendFactories factories);
    ~SensorSimServer();

    SensorSimServer(const SensorSimServer &) = delete;
    SensorSimServer &operator=(const SensorSimServer &) = delete;

    // Loads the scene, backend options and engine.  Throws on map or config
    // errors (not classified as backend failures).
    void initialize();

    int run();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sensorsim
