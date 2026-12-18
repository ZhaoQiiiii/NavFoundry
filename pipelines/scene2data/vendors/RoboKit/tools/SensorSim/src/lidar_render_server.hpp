#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "render_backend.hpp"
#include "render_engine.hpp"
#include "sensor_config.hpp"

namespace sensorsim {

struct LidarRenderServerOptions {
    std::string pcd_file;
    std::string config_file;
    std::string host = "127.0.0.1";
    uint16_t pose_port = 19082;
    uint16_t cloud_port = 19083;
    std::string frame_id = "world";
};

// Legacy version-1 LiDAR server.  Production uses the default constructors;
// the fault test binary can inject backend factories.
class LidarRenderServer {
public:
    LidarRenderServer(LidarRenderServerOptions options, SensorConfig config,
                      ComputeConfig compute);
    LidarRenderServer(LidarRenderServerOptions options, SensorConfig config,
                      ComputeConfig compute, BackendFactories factories);
    ~LidarRenderServer();

    LidarRenderServer(const LidarRenderServer &) = delete;
    LidarRenderServer &operator=(const LidarRenderServer &) = delete;

    void initialize();

    int run();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sensorsim
