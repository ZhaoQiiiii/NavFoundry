// nvcc side of the CUDA backend: device probe and the shared scene upload.
// All Eigen/STL state and error classification live in cuda_backend.cpp.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <new>

#include "cuda_bridge.hpp"
#include "cuda_scene_state.hpp"

namespace {

__global__ void probe_kernel(int *flag) {
    if (threadIdx.x == 0) {
        *flag = 1;
    }
}

void write_error(char *error, size_t size, const char *what,
                 cudaError_t status) {
    if (error != nullptr && size > 0) {
        std::snprintf(error, size, "%s: %s", what, cudaGetErrorString(status));
    }
}

int status_for(cudaError_t error, int fallback) {
    if (error == cudaSuccess) {
        return kCudaBridgeOk;
    }
    if (error == cudaErrorMemoryAllocation) {
        return kCudaBridgeResource;
    }
    return fallback;
}

}  // namespace

extern "C" int sensorsim_cuda_probe(int device_id, char *error,
                                    size_t error_size) {
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        write_error(error, error_size, "cudaGetDeviceCount", status);
        return status_for(status, kCudaBridgeUnavailable);
    }
    if (device_id < 0 || device_id >= device_count) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA 设备不存在: %d", device_id);
        }
        return kCudaBridgeUnavailable;
    }
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device_id);
    if (status != cudaSuccess) {
        write_error(error, error_size, "cudaGetDeviceProperties", status);
        return status_for(status, kCudaBridgeUnavailable);
    }
    if (properties.major < 7 ||
        (properties.major == 7 && properties.minor < 5)) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA 设备计算能力低于 7.5: %d.%d",
                          properties.major, properties.minor);
        }
        return kCudaBridgeUnavailable;
    }
    status = cudaSetDevice(device_id);
    if (status != cudaSuccess) {
        write_error(error, error_size, "cudaSetDevice", status);
        return status_for(status, kCudaBridgeUnavailable);
    }

    void *buffer = nullptr;
    status = cudaMalloc(&buffer, 4096);
    if (status != cudaSuccess) {
        write_error(error, error_size, "cudaMalloc probe", status);
        return status_for(status, kCudaBridgeUnavailable);
    }
    int *flag = nullptr;
    status = cudaMalloc(&flag, sizeof(int));
    if (status != cudaSuccess) {
        (void)cudaFree(buffer);
        write_error(error, error_size, "cudaMalloc probe flag", status);
        return status_for(status, kCudaBridgeUnavailable);
    }
    status = cudaMemset(flag, 0, sizeof(int));
    if (status == cudaSuccess) {
        probe_kernel<<<1, 1>>>(flag);
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            status = cudaDeviceSynchronize();
        }
    }
    (void)cudaFree(buffer);
    (void)cudaFree(flag);
    if (status != cudaSuccess) {
        write_error(error, error_size, "probe_kernel", status);
        return status_for(status, kCudaBridgeUnavailable);
    }
    return kCudaBridgeOk;
}

extern "C" void *sensorsim_cuda_scene_create(const float *scene,
                                             size_t point_count,
                                             int device_id, int *status,
                                             char *error, size_t error_size) {
    if (scene == nullptr || point_count == 0) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA scene: 参数无效");
        }
        if (status != nullptr) {
            *status = kCudaBridgeUnavailable;
        }
        return nullptr;
    }
    auto *state = new (std::nothrow) sensorsim::cuda::SceneState();
    if (state == nullptr) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA scene: 主机内存不足");
        }
        if (status != nullptr) {
            *status = kCudaBridgeResource;
        }
        return nullptr;
    }
    state->device = device_id;
    state->point_count = point_count;

    cudaError_t cuda_status = cudaSetDevice(device_id);
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(
            reinterpret_cast<void **>(&state->d_scene),
            point_count * 4 * sizeof(float));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMemcpy(state->d_scene, scene,
                                 point_count * 4 * sizeof(float),
                                 cudaMemcpyHostToDevice);
    }
    if (cuda_status != cudaSuccess) {
        if (state->d_scene != nullptr) {
            (void)cudaFree(state->d_scene);
        }
        const int code = status_for(cuda_status, kCudaBridgeUnavailable);
        write_error(error, error_size, "CUDA scene upload", cuda_status);
        delete state;
        if (status != nullptr) {
            *status = code;
        }
        return nullptr;
    }
    state->uploads = 1;
    if (status != nullptr) {
        *status = kCudaBridgeOk;
    }
    return state;
}

extern "C" void sensorsim_cuda_scene_destroy(void *opaque) {
    auto *state = static_cast<sensorsim::cuda::SceneState *>(opaque);
    if (state == nullptr) {
        return;
    }
    (void)cudaSetDevice(state->device);
    if (state->d_scene != nullptr) {
        (void)cudaFree(state->d_scene);
    }
    delete state;
}

extern "C" int sensorsim_cuda_scene_uploads(const void *opaque) {
    const auto *state =
        static_cast<const sensorsim::cuda::SceneState *>(opaque);
    return state != nullptr ? state->uploads : 0;
}
