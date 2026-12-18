#include "render_engine.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "cpu_backend.hpp"
#include "cuda_backend.hpp"

namespace sensorsim {
namespace {

BackendFactories production_factories(
    const std::shared_ptr<const ScenePoints> &scene,
    const BackendOptions &options, int device_id) {
    BackendFactories factories;
    factories.cpu = [scene, options]() {
        return make_cpu_backend(scene, options);
    };
    factories.cuda = [scene, options, device_id]() {
        return make_cuda_backend(scene, options, device_id);
    };
    return factories;
}

}  // namespace

RenderEngine::RenderEngine(std::shared_ptr<const ScenePoints> scene,
                           const BackendOptions &options,
                           const ComputeConfig &compute)
    : scene_(std::move(scene)), options_(options), compute_(compute) {
    factories_ = production_factories(scene_, options_, compute_.device_id);
    initialize();
}

RenderEngine::RenderEngine(std::shared_ptr<const ScenePoints> scene,
                           const BackendOptions &options,
                           const ComputeConfig &compute,
                           BackendFactories factories)
    : scene_(std::move(scene)),
      options_(options),
      compute_(compute),
      factories_(std::move(factories)) {
    initialize();
}

void RenderEngine::initialize() {
    if (!scene_ || scene_->empty()) {
        throw std::runtime_error("RenderEngine: 场景为空");
    }
    if (compute_.backend == ComputeBackend::Cpu) {
        cpu_ = factories_.cpu();
        selected_ = ComputeBackend::Cpu;
        std::cerr << "sensorsim backend: requested=cpu selected=cpu device="
                  << compute_.device_id << " stage=startup\n";
        return;
    }
    if (compute_.backend == ComputeBackend::Cuda) {
        cuda_ = factories_.cuda();
        selected_ = ComputeBackend::Cuda;
        std::cerr << "sensorsim backend: requested=cuda selected=cuda device="
                  << compute_.device_id << " stage=startup\n";
        return;
    }

    try {
        cuda_ = factories_.cuda();
        selected_ = ComputeBackend::Cuda;
        std::cerr << "sensorsim backend: requested=auto selected=cuda device="
                  << compute_.device_id << " stage=startup\n";
    } catch (const BackendError &error) {
        if (error.failure() == BackendFailure::Unavailable ||
            error.failure() == BackendFailure::ResourceExhausted) {
            cpu_ = factories_.cpu();
            selected_ = ComputeBackend::Cpu;
            std::cerr << "sensorsim backend: requested=auto selected=cpu device="
                      << compute_.device_id
                      << " stage=startup reason=\"" << error.what() << "\"\n";
        } else {
            throw;
        }
    }
}

void RenderEngine::fallback_to_cpu(const char *stage,
                                   const std::string &reason) {
    // Destroy the CUDA backend first; this releases every device buffer and
    // leaves no half-initialised resource behind.
    cuda_.reset();
    cpu_ = factories_.cpu();
    selected_ = ComputeBackend::Cpu;
    std::cerr << "sensorsim backend: requested=auto selected=cpu device="
              << compute_.device_id << " stage=" << stage << " reason=\""
              << reason << "\"\n";
}

std::vector<float> RenderEngine::render_depth(
    const Eigen::Isometry3d &world_from_optical) {
    if (selected_ == ComputeBackend::Cuda) {
        try {
            return cuda_->render_depth(world_from_optical);
        } catch (const BackendError &error) {
            if (error.failure() != BackendFailure::ResourceExhausted) {
                throw;
            }
            fallback_to_cpu("render", error.what());
        }
    }
    if (!cpu_) {
        throw std::runtime_error("RenderEngine: CPU backend 未初始化");
    }
    return cpu_->render_depth(world_from_optical);
}

std::vector<float> RenderEngine::render_lidar(
    const Eigen::Isometry3d &world_from_lidar, const LidarPattern &pattern) {
    if (selected_ == ComputeBackend::Cuda) {
        try {
            return cuda_->render_lidar(world_from_lidar, pattern);
        } catch (const BackendError &error) {
            if (error.failure() != BackendFailure::ResourceExhausted) {
                throw;
            }
            fallback_to_cpu("render", error.what());
        }
    }
    if (!cpu_) {
        throw std::runtime_error("RenderEngine: CPU backend 未初始化");
    }
    return cpu_->render_lidar(world_from_lidar, pattern);
}

}  // namespace sensorsim
