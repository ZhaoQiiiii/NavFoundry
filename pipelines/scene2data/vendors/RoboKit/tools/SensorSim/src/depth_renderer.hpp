#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "sensor_config.hpp"

struct GLFWwindow;

namespace sensorsim {

// Renders a PCD or point-cloud PLY scene through a pinhole camera into an
// off-screen float32 depth attachment. Returned values are optical-axis Z in
// metres, row-major from the top row. Invalid pixels are NaN.
class DepthRenderer {
public:
    DepthRenderer(const std::string &pcd_path, const DepthCameraConfig &config,
                  GLFWwindow *borrowed_context = nullptr);
    ~DepthRenderer();

    DepthRenderer(const DepthRenderer &) = delete;
    DepthRenderer &operator=(const DepthRenderer &) = delete;

    std::vector<float> render(const Eigen::Isometry3d &world_from_optical);

    const DepthCameraConfig &config() const { return config_; }

private:
    void initialize();
    void load_pointcloud(const std::string &pcd_path);
    void create_shader_program();
    void create_framebuffer();
    void destroy_resources();

    GLFWwindow *window_ = nullptr;
    bool owns_window_ = false;
    bool gl_ready_ = false;
    DepthCameraConfig config_;

    std::vector<float> points_;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    unsigned int program_ = 0;
    unsigned int framebuffer_ = 0;
    unsigned int color_texture_ = 0;
    unsigned int depth_renderbuffer_ = 0;
};

}  // namespace sensorsim
