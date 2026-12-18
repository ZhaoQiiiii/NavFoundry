#include "sensor_sim_server.hpp"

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
#include "sensor_protocol.hpp"
#include "sensor_scheduler.hpp"
#include "server_common.hpp"

namespace sensorsim {
namespace {

volatile sig_atomic_t g_signal_stop = 0;

void handle_signal(int) { g_signal_stop = 1; }

Eigen::Isometry3d pose_to_isometry(const SensorPose &pose) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.translation() = pose.position;
    transform.linear() = pose.orientation.toRotationMatrix();
    return transform;
}

}  // namespace

struct SensorSimServer::Impl {
    Impl(SensorSimServerOptions options, SensorConfig config,
         ComputeConfig compute, BackendFactories factories,
         bool has_factories)
        : options(std::move(options)),
          config(std::move(config)),
          compute(compute),
          factories(std::move(factories)),
          has_factories(has_factories) {}

    void initialize() {
        scene = std::make_shared<const ScenePoints>(
            load_render_scene(options.pcd_file));
        backend_options.sensors = config;
        if (sensor_uses_lidar(config.mode)) {
            backend_options.lidar =
                load_lidar_render_config(config.lidar.config_path);
        }
        if (has_factories) {
            engine = std::make_unique<RenderEngine>(scene, backend_options,
                                                    compute, factories);
        } else {
            engine = std::make_unique<RenderEngine>(scene, backend_options,
                                                    compute);
        }
        if (sensor_uses_lidar(config.mode)) {
            generator =
                std::make_unique<ScanPatternGenerator>(backend_options.lidar);
        }
        start_seconds = server::monotonic_seconds();
    }

    void close_listeners() {
        auto close_one = [](int &fd) {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        };
        close_one(pose_listener);
        close_one(cloud_listener);
        close_one(depth_listener);
    }

    int run() {
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        std::string error;
        if (sensor_uses_lidar(config.mode)) {
            cloud_listener =
                server::create_listener(options.host, options.cloud_port, error);
            if (cloud_listener < 0) {
                std::cerr << "cloud listener: " << error << "\n";
                return 1;
            }
        }
        if (sensor_uses_depth(config.mode)) {
            depth_listener =
                server::create_listener(options.host, options.depth_port, error);
            if (depth_listener < 0) {
                std::cerr << "depth listener: " << error << "\n";
                close_listeners();
                return 1;
            }
        }
        pose_listener =
            server::create_listener(options.host, options.pose_port, error);
        if (pose_listener < 0) {
            std::cerr << "pose listener: " << error << "\n";
            close_listeners();
            return 1;
        }

        std::cout << "pose listening on " << options.host << ":"
                  << options.pose_port << std::endl;
        if (cloud_listener >= 0) {
            std::cout << "cloud listening on " << options.host << ":"
                      << options.cloud_port << std::endl;
        }
        if (depth_listener >= 0) {
            std::cout << "depth listening on " << options.host << ":"
                      << options.depth_port << std::endl;
        }

        std::thread pose_thread(&Impl::pose_loop, this);
        std::thread cloud_thread;
        std::thread depth_thread;
        if (cloud_listener >= 0) {
            cloud_thread = std::thread(&Impl::cloud_sender_loop, this);
        }
        if (depth_listener >= 0) {
            depth_thread = std::thread(&Impl::depth_sender_loop, this);
        }

        const double lidar_rate =
            sensor_uses_lidar(config.mode) ? config.lidar.rate_hz : 1.0;
        const double depth_rate =
            sensor_uses_depth(config.mode) ? config.depth.rate_hz : 1.0;
        SensorScheduler scheduler(lidar_rate, depth_rate, start_seconds);

        while (!stop.load() && g_signal_stop == 0) {
            const double now = server::monotonic_seconds();
            SensorPose pose;
            bool has_pose = false;
            {
                std::lock_guard<std::mutex> lock(pose_mutex);
                has_pose = has_pose_;
                if (has_pose) {
                    pose = latest_pose_;
                }
            }
            if (has_pose) {
                try {
                    if (generator && cloud_connected.load() &&
                        scheduler.due(SensorKind::Lidar, now)) {
                        SensorCloudFrame frame;
                        render_lidar(pose, now - start_seconds, frame);
                        cloud_slot.put(std::move(frame));
                        scheduler.mark_rendered(SensorKind::Lidar, now);
                    }
                    if (engine && sensor_uses_depth(config.mode) &&
                        depth_connected.load() &&
                        scheduler.due(SensorKind::Depth, now)) {
                        DepthFrame frame;
                        render_depth(pose, frame);
                        depth_slot.put(std::move(frame));
                        scheduler.mark_rendered(SensorKind::Depth, now);
                    }
                } catch (const std::exception &error) {
                    fatal_error = true;
                    std::cerr << "SensorSim 运行时错误: " << error.what()
                              << "\n";
                    stop.store(true);
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        stop.store(true);
        close_listeners();
        cloud_slot.wake();
        depth_slot.wake();
        if (pose_thread.joinable()) {
            pose_thread.join();
        }
        if (cloud_thread.joinable()) {
            cloud_thread.join();
        }
        if (depth_thread.joinable()) {
            depth_thread.join();
        }
        return fatal_error ? 1 : 0;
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
                if (!message.payload.empty()) {
                    std::cerr << "pose payload must be empty\n";
                    break;
                }
                SensorPose pose;
                if (!parse_sensor_pose(message.header_json, config.world_frame,
                                       config.body_frame, pose, error)) {
                    std::cerr << "pose protocol error: " << error << "\n";
                    break;
                }
                {
                    std::lock_guard<std::mutex> lock(pose_mutex);
                    latest_pose_ = pose;
                    has_pose_ = true;
                }
                // Frames waiting for a slow consumer belong to the previous
                // pose.
                cloud_slot.clear();
                depth_slot.clear();
            }
            close(client);
            std::cout << "pose client disconnected" << std::endl;
        }
    }

    void cloud_sender_loop() {
        while (!stop.load() && g_signal_stop == 0) {
            const int client =
                server::accept_client(cloud_listener, stop);
            if (client < 0) {
                break;
            }
            cloud_connected.store(true);
            cloud_slot.clear();
            std::cout << "cloud client connected" << std::endl;
            while (!stop.load() && g_signal_stop == 0) {
                const std::optional<SensorCloudFrame> frame =
                    cloud_slot.take(stop);
                if (!frame.has_value()) {
                    break;
                }
                std::string error;
                const std::string header =
                    encode_sensor_cloud_header(*frame, error);
                if (header.empty()) {
                    std::cerr << "cloud header error: " << error << "\n";
                    continue;
                }
                std::vector<uint8_t> payload(frame->xyz_i.size() *
                                             sizeof(float));
                if (!payload.empty()) {
                    std::memcpy(payload.data(), frame->xyz_i.data(),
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
            cloud_slot.clear();
            close(client);
            std::cout << "cloud client disconnected" << std::endl;
        }
    }

    void depth_sender_loop() {
        while (!stop.load() && g_signal_stop == 0) {
            const int client =
                server::accept_client(depth_listener, stop);
            if (client < 0) {
                break;
            }
            depth_connected.store(true);
            depth_slot.clear();
            std::cout << "depth client connected" << std::endl;
            while (!stop.load() && g_signal_stop == 0) {
                const std::optional<DepthFrame> frame =
                    depth_slot.take(stop);
                if (!frame.has_value()) {
                    break;
                }
                std::string error;
                const std::string header = encode_depth_header(*frame, error);
                if (header.empty()) {
                    std::cerr << "depth header error: " << error << "\n";
                    continue;
                }
                std::vector<uint8_t> payload(frame->depth_m.size() *
                                             sizeof(float));
                if (!payload.empty()) {
                    std::memcpy(payload.data(), frame->depth_m.data(),
                                payload.size());
                }
                const std::vector<uint8_t> message =
                    lidarsim::encode_message(header, payload);
                if (message.empty()) {
                    std::cerr << "depth message too large\n";
                    continue;
                }
                if (!server::send_all(client, message, error)) {
                    std::cerr << "depth send error: " << error << "\n";
                    break;
                }
            }
            depth_connected.store(false);
            depth_slot.clear();
            close(client);
            std::cout << "depth client disconnected" << std::endl;
        }
    }

    void render_lidar(const SensorPose &pose, double pattern_time,
                      SensorCloudFrame &frame) {
        const Eigen::Isometry3d world_from_body = pose_to_isometry(pose);
        const Eigen::Isometry3d world_from_lidar = compose_sensor_pose(
            world_from_body,
            transform_from_extrinsics(config.lidar.extrinsics));
        // One immutable pattern per request; a backend retry reuses it and
        // does not advance the RNG again.
        const LidarPattern pattern = generator->generate(pattern_time);
        std::vector<float> xyz_i =
            engine->render_lidar(world_from_lidar, pattern);

        frame = SensorCloudFrame();
        frame.frame_seq = ++cloud_frame_seq;
        frame.pose_seq = pose.seq;
        frame.stamp_sec = pose.stamp_sec;
        frame.stamp_nsec = pose.stamp_nsec;
        frame.frame_id = config.world_frame;
        frame.xyz_i = std::move(xyz_i);
    }

    void render_depth(const SensorPose &pose, DepthFrame &frame) {
        const Eigen::Isometry3d world_from_body = pose_to_isometry(pose);
        const Eigen::Isometry3d world_from_optical = compose_sensor_pose(
            world_from_body,
            transform_from_extrinsics(config.depth.extrinsics));
        std::vector<float> depth_m =
            engine->render_depth(world_from_optical);

        frame = DepthFrame();
        frame.frame_seq = ++depth_frame_seq;
        frame.pose_seq = pose.seq;
        frame.stamp_sec = pose.stamp_sec;
        frame.stamp_nsec = pose.stamp_nsec;
        frame.frame_id = config.depth.frame_id;
        frame.width = config.depth.width;
        frame.height = config.depth.height;
        frame.fx = config.depth.fx;
        frame.fy = config.depth.fy;
        frame.cx = config.depth.cx;
        frame.cy = config.depth.cy;
        frame.near_m = config.depth.near_m;
        frame.far_m = config.depth.far_m;
        frame.depth_m = std::move(depth_m);
    }

    SensorSimServerOptions options;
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
    std::atomic<bool> depth_connected{false};

    int pose_listener = -1;
    int cloud_listener = -1;
    int depth_listener = -1;

    std::mutex pose_mutex;
    SensorPose latest_pose_;
    bool has_pose_ = false;

    server::FrameSlot<SensorCloudFrame> cloud_slot;
    server::FrameSlot<DepthFrame> depth_slot;
    uint64_t cloud_frame_seq = 0;
    uint64_t depth_frame_seq = 0;
};

SensorSimServer::SensorSimServer(SensorSimServerOptions options,
                                 SensorConfig config, ComputeConfig compute)
    : impl_(new Impl(std::move(options), std::move(config), compute, {}, false)) {}

SensorSimServer::SensorSimServer(SensorSimServerOptions options,
                                 SensorConfig config, ComputeConfig compute,
                                 BackendFactories factories)
    : impl_(new Impl(std::move(options), std::move(config), compute,
                     std::move(factories), true)) {}

SensorSimServer::~SensorSimServer() = default;

void SensorSimServer::initialize() { impl_->initialize(); }

int SensorSimServer::run() { return impl_->run(); }

}  // namespace sensorsim
