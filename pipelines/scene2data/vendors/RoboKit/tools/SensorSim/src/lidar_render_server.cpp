#include "lidar_render_server.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "lidar_pattern.hpp"
#include "protocol.hpp"
#include "render_scene.hpp"
#include "sensor_geometry.hpp"
#include "server_common.hpp"

namespace sensorsim {
namespace {

volatile sig_atomic_t g_signal_stop = 0;

void handle_signal(int) { g_signal_stop = 1; }

Eigen::Isometry3d pose_to_isometry(const lidarsim::PoseMessage &pose) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.translation() = pose.position;
    transform.linear() = pose.orientation.toRotationMatrix();
    return transform;
}

}  // namespace

struct LidarRenderServer::Impl {
    Impl(LidarRenderServerOptions options, SensorConfig config,
         ComputeConfig compute, BackendFactories factories, bool has_factories)
        : options(std::move(options)),
          config(std::move(config)),
          compute(compute),
          factories(std::move(factories)),
          has_factories(has_factories) {}

    void initialize() {
        scene = std::make_shared<const ScenePoints>(
            load_render_scene(options.pcd_file));
        backend_options.sensors = config;
        backend_options.lidar =
            load_lidar_render_config(config.lidar.config_path);
        if (has_factories) {
            engine = std::make_unique<RenderEngine>(scene, backend_options,
                                                    compute, factories);
        } else {
            engine = std::make_unique<RenderEngine>(scene, backend_options,
                                                    compute);
        }
        generator =
            std::make_unique<ScanPatternGenerator>(backend_options.lidar);
        start_seconds = server::monotonic_seconds();
    }

    int run() {
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        std::string error;
        pose_listener =
            server::create_listener(options.host, options.pose_port, error);
        if (pose_listener < 0) {
            std::cerr << "pose listener: " << error << "\n";
            return 1;
        }
        cloud_listener =
            server::create_listener(options.host, options.cloud_port, error);
        if (cloud_listener < 0) {
            std::cerr << "cloud listener: " << error << "\n";
            close(pose_listener);
            return 1;
        }
        std::cout << "pose listening on " << options.host << ":"
                  << options.pose_port << std::endl;
        std::cout << "cloud listening on " << options.host << ":"
                  << options.cloud_port << std::endl;

        std::thread pose_thread(&Impl::pose_loop, this);
        std::thread cloud_thread(&Impl::cloud_loop, this);

        const double sensing_rate = config.lidar.rate_hz;
        const auto start = std::chrono::steady_clock::now();
        auto next_tick = start;
        const auto interval =
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(1.0 / sensing_rate));

        while (!stop.load() && g_signal_stop == 0) {
            next_tick += interval;
            std::this_thread::sleep_until(next_tick);
            const auto now = std::chrono::steady_clock::now();
            if (next_tick < now - interval) {
                next_tick = now + interval;
            }
            if (!cloud_connected.load()) {
                continue;
            }
            lidarsim::PoseMessage pose;
            {
                std::lock_guard<std::mutex> lock(pose_mutex);
                if (!has_pose) {
                    continue;
                }
                pose = latest_pose;
            }
            try {
                const auto pattern_time =
                    std::chrono::duration<double>(now - start).count();
                lidarsim::CloudFrame frame =
                    render_cloud(pose, pattern_time);
                {
                    std::lock_guard<std::mutex> lock(frame_mutex);
                    pending_frame = std::move(frame);
                }
                frame_cv.notify_one();
            } catch (const std::exception &error) {
                fatal_error = true;
                std::cerr << "legacy LiDAR 运行时错误: " << error.what()
                          << "\n";
                stop.store(true);
                break;
            }
        }

        stop.store(true);
        if (pose_listener >= 0) {
            close(pose_listener);
            pose_listener = -1;
        }
        if (cloud_listener >= 0) {
            close(cloud_listener);
            cloud_listener = -1;
        }
        frame_cv.notify_all();
        if (pose_thread.joinable()) {
            pose_thread.join();
        }
        if (cloud_thread.joinable()) {
            cloud_thread.join();
        }
        return fatal_error ? 1 : 0;
    }

    lidarsim::CloudFrame render_cloud(const lidarsim::PoseMessage &pose,
                                      double pattern_time) {
        const Eigen::Isometry3d world_from_lidar = compose_sensor_pose(
            pose_to_isometry(pose),
            transform_from_extrinsics(config.lidar.extrinsics));
        const LidarPattern pattern = generator->generate(pattern_time);
        std::vector<float> xyz_i =
            engine->render_lidar(world_from_lidar, pattern);

        lidarsim::CloudFrame frame;
        frame.frame_seq = ++frame_seq;
        frame.pose_seq = pose.seq;
        frame.stamp_sec = pose.stamp_sec;
        frame.stamp_nsec = pose.stamp_nsec;
        frame.frame_id = options.frame_id;
        frame.xyz_i = std::move(xyz_i);
        return frame;
    }

    void pose_loop() {
        while (!stop.load() && g_signal_stop == 0) {
            const int client = server::accept_client(pose_listener, stop);
            if (client < 0) {
                break;
            }
            std::cout << "pose client connected" << std::endl;
            while (!stop.load() && g_signal_stop == 0) {
                lidarsim::ReceivedMessage message;
                std::string error;
                if (!lidarsim::read_message(client, message, error)) {
                    if (error == "timeout") {
                        continue;
                    }
                    break;
                }
                lidarsim::PoseMessage pose;
                if (!lidarsim::parse_pose(message.header_json, pose, error)) {
                    std::cerr << "pose protocol error: " << error << "\n";
                    break;
                }
                {
                    std::lock_guard<std::mutex> lock(pose_mutex);
                    latest_pose = pose;
                    has_pose = true;
                }
            }
            close(client);
            std::cout << "pose client disconnected" << std::endl;
        }
    }

    void cloud_loop() {
        while (!stop.load() && g_signal_stop == 0) {
            const int client = server::accept_client(cloud_listener, stop);
            if (client < 0) {
                break;
            }
            cloud_connected.store(true);
            std::cout << "cloud client connected" << std::endl;
            while (!stop.load() && g_signal_stop == 0) {
                lidarsim::CloudFrame frame;
                {
                    std::unique_lock<std::mutex> lock(frame_mutex);
                    frame_cv.wait_for(
                        lock, std::chrono::milliseconds(500), [this] {
                            return pending_frame.has_value() || stop.load();
                        });
                    if (!pending_frame.has_value()) {
                        continue;
                    }
                    frame = std::move(*pending_frame);
                    pending_frame.reset();
                }

                std::string error;
                const std::string header =
                    lidarsim::encode_cloud_header(frame, error);
                if (header.empty()) {
                    std::cerr << "cloud header error: " << error << "\n";
                    continue;
                }
                std::vector<uint8_t> payload(frame.xyz_i.size() *
                                             sizeof(float));
                if (!payload.empty()) {
                    std::memcpy(payload.data(), frame.xyz_i.data(),
                                payload.size());
                }
                const std::vector<uint8_t> message =
                    lidarsim::encode_message(header, payload);
                if (message.empty()) {
                    std::cerr << "cloud message too large\n";
                    continue;
                }
                if (!server::send_all(client, message, error)) {
                    std::cerr << "cloud send error: " << error << "\n";
                    break;
                }
            }
            cloud_connected.store(false);
            {
                std::lock_guard<std::mutex> lock(frame_mutex);
                pending_frame.reset();
            }
            close(client);
            std::cout << "cloud client disconnected" << std::endl;
        }
    }

    LidarRenderServerOptions options;
    SensorConfig config;
    ComputeConfig compute;
    BackendFactories factories;
    bool has_factories = false;

    std::shared_ptr<const ScenePoints> scene;
    BackendOptions backend_options;
    std::unique_ptr<RenderEngine> engine;
    std::unique_ptr<ScanPatternGenerator> generator;
    double start_seconds = 0.0;

    std::atomic<bool> stop{false};
    bool fatal_error = false;
    std::atomic<bool> cloud_connected{false};

    int pose_listener = -1;
    int cloud_listener = -1;

    std::mutex pose_mutex;
    lidarsim::PoseMessage latest_pose;
    bool has_pose = false;

    std::mutex frame_mutex;
    std::condition_variable frame_cv;
    std::optional<lidarsim::CloudFrame> pending_frame;
    uint64_t frame_seq = 0;
};

LidarRenderServer::LidarRenderServer(LidarRenderServerOptions options,
                                     SensorConfig config,
                                     ComputeConfig compute)
    : impl_(new Impl(std::move(options), std::move(config), compute, {}, false)) {}

LidarRenderServer::LidarRenderServer(LidarRenderServerOptions options,
                                     SensorConfig config,
                                     ComputeConfig compute,
                                     BackendFactories factories)
    : impl_(new Impl(std::move(options), std::move(config), compute,
                     std::move(factories), true)) {}

LidarRenderServer::~LidarRenderServer() = default;

void LidarRenderServer::initialize() { impl_->initialize(); }

int LidarRenderServer::run() { return impl_->run(); }

}  // namespace sensorsim
