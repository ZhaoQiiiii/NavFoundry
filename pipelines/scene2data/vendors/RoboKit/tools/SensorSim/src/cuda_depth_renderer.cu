// nvcc side of the CUDA depth renderer: kernels plus a plain-C state object.
// No Eigen or STL container crosses this boundary (see cuda_bridge.hpp).

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>

#include "cuda_bridge.hpp"
#include "cuda_scene_state.hpp"

namespace {

struct DepthParams {
    int width = 0;
    int height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double near_m = 0.0;
    double far_m = 0.0;
    double point_radius_m = 0.0;
};

// Kernel parameters are copied to device constant memory by the runtime.
// Passing the view matrix by value keeps host stack pointers out of kernels.
struct ViewMatrix {
    double values[12];
};

struct DepthState {
    int device = 0;
    DepthParams params;
    size_t pixel_count = 0;
    const sensorsim::cuda::SceneState *scene = nullptr;
    float *d_depth = nullptr;
    double last_copy_ms = 0.0;
};

__global__ void fill_depth_kernel(float *depth, size_t count) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        depth[index] = __int_as_float(0x7f800000);  // +inf
    }
}

__global__ void project_depth_kernel(const float *scene, int point_count,
                                     ViewMatrix view, DepthParams params,
                                     float *depth) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= point_count) {
        return;
    }
    const float *point = scene + static_cast<size_t>(index) * 4;
    const double x = point[0];
    const double y = point[1];
    const double z = point[2];
    const double ox =
        view.values[0] * x + view.values[1] * y + view.values[2] * z +
        view.values[3];
    const double oy =
        view.values[4] * x + view.values[5] * y + view.values[6] * z +
        view.values[7];
    const double oz =
        view.values[8] * x + view.values[9] * y + view.values[10] * z +
        view.values[11];
    if (!(oz >= params.near_m && oz <= params.far_m)) {
        return;
    }
    const double u = params.fx * ox / oz + params.cx;
    const double v = params.fy * oy / oz + params.cy;
    if (!isfinite(u) || !isfinite(v)) {
        return;
    }
    const double radius =
        fmax(0.5, params.fy * params.point_radius_m / oz);
    const int col_min = max(0, static_cast<int>(floor(u - radius)));
    const int col_max =
        min(params.width - 1, static_cast<int>(ceil(u + radius)));
    const int row_min = max(0, static_cast<int>(floor(v - radius)));
    const int row_max =
        min(params.height - 1, static_cast<int>(ceil(v + radius)));
    if (col_min > col_max || row_min > row_max) {
        return;
    }
    const unsigned int bits = __float_as_uint(static_cast<float>(oz));
    const double radius_squared = radius * radius;
    for (int row = row_min; row <= row_max; ++row) {
        const double dv = (static_cast<double>(row) + 0.5) - v;
        const size_t row_offset =
            static_cast<size_t>(row) * static_cast<size_t>(params.width);
        for (int col = col_min; col <= col_max; ++col) {
            const double du = (static_cast<double>(col) + 0.5) - u;
            if (du * du + dv * dv < radius_squared) {
                atomicMin(reinterpret_cast<unsigned int *>(
                              depth + row_offset + static_cast<size_t>(col)),
                          bits);
            }
        }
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

void free_state(DepthState *state) {
    if (state == nullptr) {
        return;
    }
    (void)cudaSetDevice(state->device);
    if (state->d_depth != nullptr) {
        (void)cudaFree(state->d_depth);
    }
    delete state;
}

}  // namespace

extern "C" void *sensorsim_cuda_depth_create(
    const void *scene_handle, size_t point_count, int width, int height,
    double fx, double fy, double cx, double cy, double near_m, double far_m,
    double point_radius_m, int device_id, int *status, char *error,
    size_t error_size) {
    auto fail = [&](int code, const char *what, cudaError_t cuda_status) {
        write_error(error, error_size, what, cuda_status);
        if (status != nullptr) {
            *status = code;
        }
        return nullptr;
    };
    if (scene_handle == nullptr || point_count == 0 || width <= 0 ||
        height <= 0) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA depth: 参数无效");
        }
        if (status != nullptr) {
            *status = kCudaBridgeUnavailable;
        }
        return nullptr;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    if (pixels > std::numeric_limits<size_t>::max() / sizeof(float)) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA depth: 图像尺寸溢出");
        }
        if (status != nullptr) {
            *status = kCudaBridgeUnavailable;
        }
        return nullptr;
    }

    DepthState *state = new (std::nothrow) DepthState();
    if (state == nullptr) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA depth: 主机内存不足");
        }
        if (status != nullptr) {
            *status = kCudaBridgeResource;
        }
        return nullptr;
    }
    state->device = device_id;
    state->params.width = width;
    state->params.height = height;
    state->params.fx = fx;
    state->params.fy = fy;
    state->params.cx = cx;
    state->params.cy = cy;
    state->params.near_m = near_m;
    state->params.far_m = far_m;
    state->params.point_radius_m = point_radius_m;
    const auto *scene =
        static_cast<const sensorsim::cuda::SceneState *>(scene_handle);
    state->pixel_count = static_cast<size_t>(pixels);
    state->scene = scene;

    cudaError_t cuda_status = cudaSetDevice(device_id);
    if (cuda_status != cudaSuccess) {
        const int code = status_for(cuda_status, kCudaBridgeUnavailable);
        free_state(state);
        return fail(code, "cudaSetDevice", cuda_status);
    }
    cuda_status = cudaMalloc(reinterpret_cast<void **>(&state->d_depth),
                             state->pixel_count * sizeof(float));
    if (cuda_status != cudaSuccess) {
        const int code = status_for(cuda_status, kCudaBridgeUnavailable);
        free_state(state);
        return fail(code, "cudaMalloc depth", cuda_status);
    }
    if (status != nullptr) {
        *status = kCudaBridgeOk;
    }
    return state;
}

extern "C" int sensorsim_cuda_depth_render(void *opaque, const double *view,
                                           float *depth_out, char *error,
                                           size_t error_size) {
    auto *state = static_cast<DepthState *>(opaque);
    if (state == nullptr || view == nullptr || depth_out == nullptr) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA depth: renderer 未初始化");
        }
        return kCudaBridgeFatal;
    }
    const int threads = 256;
    const int fill_blocks = static_cast<int>(
        (state->pixel_count + static_cast<size_t>(threads) - 1) / threads);
    ViewMatrix view_matrix{};
    for (int index = 0; index < 12; ++index) {
        view_matrix.values[index] = view[index];
    }
    fill_depth_kernel<<<fill_blocks, threads>>>(state->d_depth,
                                                state->pixel_count);
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        const int point_count = static_cast<int>(state->scene->point_count);
        const int point_blocks = (point_count + threads - 1) / threads;
        project_depth_kernel<<<point_blocks, threads>>>(
            state->scene->d_scene, point_count, view_matrix, state->params,
            state->d_depth);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    if (status == cudaSuccess) {
        const auto copy_start = std::chrono::steady_clock::now();
        status = cudaMemcpy(depth_out, state->d_depth,
                            state->pixel_count * sizeof(float),
                            cudaMemcpyDeviceToHost);
        state->last_copy_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() -
                                  copy_start)
                                  .count();
    }
    if (status != cudaSuccess) {
        write_error(error, error_size, "CUDA depth render", status);
        return status_for(status, kCudaBridgeFatal);
    }
    return kCudaBridgeOk;
}

extern "C" void sensorsim_cuda_depth_destroy(void *opaque) {
    free_state(static_cast<DepthState *>(opaque));
}

extern "C" double sensorsim_cuda_depth_last_copy_ms(const void *opaque) {
    const auto *state = static_cast<const DepthState *>(opaque);
    return state != nullptr ? state->last_copy_ms : 0.0;
}

