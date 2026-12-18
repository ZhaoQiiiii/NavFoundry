#include "depth_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "scene_cloud.hpp"

namespace sensorsim {
namespace {

GLuint compile_shader(GLenum type, const std::string &source,
                      const std::string &label) {
    const GLuint shader = glCreateShader(type);
    const char *code = source.c_str();
    glShaderSource(shader, 1, &code, nullptr);
    glCompileShader(shader);
    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success != GL_TRUE) {
        GLchar log[4096];
        GLsizei length = 0;
        glGetShaderInfoLog(shader, sizeof(log), &length, log);
        glDeleteShader(shader);
        throw std::runtime_error("深度 shader 编译失败 (" + label + "): " +
                                 std::string(log, static_cast<size_t>(length)));
    }
    return shader;
}

std::string read_text(const std::string &path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("无法读取 shader: " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

struct GlStateGuard {
    GLint draw_framebuffer = 0;
    GLint read_framebuffer = 0;
    GLint viewport[4] = {0, 0, 0, 0};
    GLint program = 0;
    GLint vertex_array = 0;
    GLint depth_func = GL_LESS;
    GLboolean depth_mask = GL_TRUE;
    GLboolean depth_test = GL_FALSE;
    GLboolean blend = GL_FALSE;
    GLboolean cull_face = GL_FALSE;
    GLboolean program_point_size = GL_FALSE;
    GLint pack_alignment = 4;

    GlStateGuard() {
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &draw_framebuffer);
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &read_framebuffer);
        glGetIntegerv(GL_VIEWPORT, viewport);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vertex_array);
        glGetIntegerv(GL_DEPTH_FUNC, &depth_func);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depth_mask);
        glGetIntegerv(GL_PACK_ALIGNMENT, &pack_alignment);
        depth_test = glIsEnabled(GL_DEPTH_TEST);
        blend = glIsEnabled(GL_BLEND);
        cull_face = glIsEnabled(GL_CULL_FACE);
        program_point_size = glIsEnabled(GL_PROGRAM_POINT_SIZE);
    }

    ~GlStateGuard() {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER,
                          static_cast<GLuint>(draw_framebuffer));
        glBindFramebuffer(GL_READ_FRAMEBUFFER,
                          static_cast<GLuint>(read_framebuffer));
        glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vertex_array));
        glDepthFunc(static_cast<GLenum>(depth_func));
        glDepthMask(depth_mask);
        if (depth_test) {
            glEnable(GL_DEPTH_TEST);
        } else {
            glDisable(GL_DEPTH_TEST);
        }
        if (blend) {
            glEnable(GL_BLEND);
        } else {
            glDisable(GL_BLEND);
        }
        if (cull_face) {
            glEnable(GL_CULL_FACE);
        } else {
            glDisable(GL_CULL_FACE);
        }
        if (program_point_size) {
            glEnable(GL_PROGRAM_POINT_SIZE);
        } else {
            glDisable(GL_PROGRAM_POINT_SIZE);
        }
        glPixelStorei(GL_PACK_ALIGNMENT, pack_alignment);
    }
};

}  // namespace

DepthRenderer::DepthRenderer(const std::string &pcd_path,
                             const DepthCameraConfig &config,
                             GLFWwindow *borrowed_context)
    : config_(config) {
    window_ = borrowed_context;
    try {
        initialize();
        load_pointcloud(pcd_path);
        create_shader_program();
        create_framebuffer();
    } catch (...) {
        destroy_resources();
        throw;
    }
}

DepthRenderer::~DepthRenderer() {
    destroy_resources();
}

void DepthRenderer::initialize() {
    if (window_ == nullptr) {
        if (!glfwInit()) {
            throw std::runtime_error("DepthRenderer: glfwInit 失败");
        }
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window_ = glfwCreateWindow(config_.width, config_.height,
                                   "SensorSimDepth", nullptr, nullptr);
        if (window_ == nullptr) {
            glfwTerminate();
            throw std::runtime_error("DepthRenderer: 无法创建 GLFW window");
        }
        glfwMakeContextCurrent(window_);
        owns_window_ = true;
    } else if (glfwGetCurrentContext() != window_) {
        glfwMakeContextCurrent(window_);
    }

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        throw std::runtime_error("DepthRenderer: gladLoadGLLoader 失败");
    }
    gl_ready_ = true;

    GLfloat point_range[2] = {1.0f, 1.0f};
    glGetFloatv(GL_ALIASED_POINT_SIZE_RANGE, point_range);
    if (config_.point_radius_m > 0.0) {
        const double required =
            2.0 * config_.fy * config_.point_radius_m / config_.near_m;
        if (required > static_cast<double>(point_range[1])) {
            std::ostringstream message;
            message << "point_radius_m=" << config_.point_radius_m
                    << " 在 near_m=" << config_.near_m << " 需要点大小 "
                    << required << " px，超过硬件上限 " << point_range[1];
            throw std::runtime_error(message.str());
        }
    }
}

void DepthRenderer::load_pointcloud(const std::string &pcd_path) {
    pcl::PointCloud<pcl::PointXYZI> cloud;
    CloudLoader::load(pcd_path, cloud);
    points_.clear();
    points_.reserve(cloud.points.size() * 3);
    for (const auto &point : cloud.points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z)) {
            continue;
        }
        points_.push_back(point.x);
        points_.push_back(point.y);
        points_.push_back(point.z);
    }
    if (points_.empty()) {
        throw std::runtime_error("DepthRenderer: 场景没有有效点: " + pcd_path);
    }
}

void DepthRenderer::create_shader_program() {
    const std::string directory = SENSOR_SIM_SHADER_DIR;
    const std::string vertex_source = read_text(directory + "/depth.vert");
    const std::string fragment_source = read_text(directory + "/depth.frag");
    const GLuint vertex = compile_shader(GL_VERTEX_SHADER, vertex_source, "depth.vert");
    const GLuint fragment =
        compile_shader(GL_FRAGMENT_SHADER, fragment_source, "depth.frag");
    program_ = glCreateProgram();
    glAttachShader(program_, vertex);
    glAttachShader(program_, fragment);
    glLinkProgram(program_);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint success = GL_FALSE;
    glGetProgramiv(program_, GL_LINK_STATUS, &success);
    if (success != GL_TRUE) {
        GLchar log[4096];
        GLsizei length = 0;
        glGetProgramInfoLog(program_, sizeof(log), &length, log);
        throw std::runtime_error("深度 shader 链接失败: " +
                                 std::string(log, static_cast<size_t>(length)));
    }
}

void DepthRenderer::create_framebuffer() {
    glGenTextures(1, &color_texture_);
    glBindTexture(GL_TEXTURE_2D, color_texture_);
    const size_t pixels = static_cast<size_t>(config_.width) *
                          static_cast<size_t>(config_.height);
    const std::vector<float> nan_pixels(
        pixels, std::numeric_limits<float>::quiet_NaN());
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, config_.width, config_.height, 0,
                 GL_RED, GL_FLOAT, nan_pixels.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenRenderbuffers(1, &depth_renderbuffer_);
    glBindRenderbuffer(GL_RENDERBUFFER, depth_renderbuffer_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, config_.width,
                          config_.height);

    glGenFramebuffers(1, &framebuffer_);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           color_texture_, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                              GL_RENDERBUFFER, depth_renderbuffer_);
    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::ostringstream message;
        message << "DepthRenderer: FBO 不完整 (0x" << std::hex << status << ")";
        throw std::runtime_error(message.str());
    }

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);
    glGenBuffers(1, &vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(points_.size() * sizeof(float)),
                 points_.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0);
}

std::vector<float> DepthRenderer::render(
    const Eigen::Isometry3d &world_from_optical) {
    if (!gl_ready_ || window_ == nullptr) {
        throw std::runtime_error("DepthRenderer: renderer 未初始化");
    }
    if (glfwGetCurrentContext() == nullptr) {
        if (owns_window_) {
            glfwMakeContextCurrent(window_);
        } else {
            throw std::runtime_error(
                "DepthRenderer: 借用的 OpenGL context 不再有效");
        }
    }

    GlStateGuard guard;

    const Eigen::Isometry3d optical_from_world = world_from_optical.inverse();
    Eigen::Matrix3d gl_from_optical = Eigen::Matrix3d::Identity();
    gl_from_optical(1, 1) = -1.0;
    gl_from_optical(2, 2) = -1.0;
    const Eigen::Matrix3d gl_rotation =
        gl_from_optical * optical_from_world.linear();
    const Eigen::Vector3d gl_translation =
        gl_from_optical * optical_from_world.translation();
    Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
    view.block<3, 3>(0, 0) = gl_rotation.cast<float>();
    view.block<3, 1>(0, 3) = gl_translation.cast<float>();

    const float width = static_cast<float>(config_.width);
    const float height = static_cast<float>(config_.height);
    const float near_m = static_cast<float>(config_.near_m);
    const float far_m = static_cast<float>(config_.far_m);
    Eigen::Matrix4f projection = Eigen::Matrix4f::Zero();
    projection(0, 0) = 2.0f * static_cast<float>(config_.fx) / width;
    projection(0, 2) = 1.0f - 2.0f * static_cast<float>(config_.cx) / width;
    projection(1, 1) = 2.0f * static_cast<float>(config_.fy) / height;
    projection(1, 2) = 2.0f * static_cast<float>(config_.cy) / height - 1.0f;
    projection(2, 2) = (far_m + near_m) / (near_m - far_m);
    projection(2, 3) = 2.0f * far_m * near_m / (near_m - far_m);
    projection(3, 2) = -1.0f;

    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer_);
    glViewport(0, 0, config_.width, config_.height);
    const GLfloat nan_value = std::numeric_limits<float>::quiet_NaN();
    glClearBufferfv(GL_COLOR, 0, &nan_value);
    const GLfloat one = 1.0f;
    glClearBufferfv(GL_DEPTH, 0, &one);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_PROGRAM_POINT_SIZE);

    glUseProgram(program_);
    glUniformMatrix4fv(glGetUniformLocation(program_, "view"), 1, GL_FALSE,
                       view.data());
    glUniformMatrix4fv(glGetUniformLocation(program_, "projection"), 1, GL_FALSE,
                       projection.data());
    glUniform1f(glGetUniformLocation(program_, "point_radius_m"),
                static_cast<float>(config_.point_radius_m));
    glUniform1f(glGetUniformLocation(program_, "fy"),
                static_cast<float>(config_.fy));

    glBindVertexArray(vao_);
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(points_.size() / 3));

    const size_t pixel_count = static_cast<size_t>(config_.width) *
                               static_cast<size_t>(config_.height);
    std::vector<float> bottom_up(pixel_count);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, config_.width, config_.height, GL_RED, GL_FLOAT,
                 bottom_up.data());

    std::vector<float> top_down(pixel_count);
    for (int row = 0; row < config_.height; ++row) {
        const size_t source_row = static_cast<size_t>(config_.height - 1 - row);
        std::copy(bottom_up.begin() + source_row * config_.width,
                  bottom_up.begin() + (source_row + 1) * config_.width,
                  top_down.begin() + static_cast<size_t>(row) * config_.width);
    }
    return top_down;
}

void DepthRenderer::destroy_resources() {
    if (gl_ready_) {
        if (glfwGetCurrentContext() == nullptr && owns_window_ && window_) {
            glfwMakeContextCurrent(window_);
        }
        if (glfwGetCurrentContext() != nullptr) {
            if (framebuffer_ != 0) {
                glDeleteFramebuffers(1, &framebuffer_);
                framebuffer_ = 0;
            }
            if (color_texture_ != 0) {
                glDeleteTextures(1, &color_texture_);
                color_texture_ = 0;
            }
            if (depth_renderbuffer_ != 0) {
                glDeleteRenderbuffers(1, &depth_renderbuffer_);
                depth_renderbuffer_ = 0;
            }
            if (program_ != 0) {
                glDeleteProgram(program_);
                program_ = 0;
            }
            if (vbo_ != 0) {
                glDeleteBuffers(1, &vbo_);
                vbo_ = 0;
            }
            if (vao_ != 0) {
                glDeleteVertexArrays(1, &vao_);
                vao_ = 0;
            }
        }
        gl_ready_ = false;
    }
    if (owns_window_ && window_ != nullptr) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
        glfwTerminate();
    }
    window_ = nullptr;
}

}  // namespace sensorsim
