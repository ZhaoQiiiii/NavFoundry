// nvcc side of the CUDA LiDAR renderer: spherical projection, square
// coverage, stable nearest owner and CUB prefix-sum compaction.

#include <cuda_runtime.h>
#include <cub/cub.cuh>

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

struct LidarParams {
    int width = 0;
    int height = 0;
    int inf_point_en = 0;
    double polar_resolution = 0.0;
    double yaw_fov = 360.0;
    double vertical_fov = 0.0;
    double sensing_blind = 0.0;
    double sensing_horizon = 0.0;
    double cover_dis = 0.0;
};

// Kernel parameters are copied to device constant memory by the runtime.
// Passing the view matrices by value keeps host stack pointers out of kernels.
struct ViewMatrix {
    double values[12];
};

struct LidarState {
    int device = 0;
    LidarParams params;
    size_t pixel_count = 0;
    const sensorsim::cuda::SceneState *scene = nullptr;
    unsigned char *d_pattern = nullptr;
    unsigned long long *d_keys = nullptr;
    int *d_flags = nullptr;
    int *d_offsets = nullptr;
    float *d_out = nullptr;
    void *d_temp = nullptr;
    size_t temp_bytes = 0;
    double last_copy_ms = 0.0;
};

__global__ void fill_keys_kernel(unsigned long long *keys, size_t count) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        keys[index] = 0x7f800000ffffffffULL;  // +inf depth, max owner index
    }
}

__global__ void project_lidar_kernel(const float *scene, int point_count,
                                     ViewMatrix view, LidarParams params,
                                     unsigned long long *keys) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= point_count) {
        return;
    }
    const float *point = scene + static_cast<size_t>(index) * 4;
    const double x = point[0];
    const double y = point[1];
    const double z = point[2];
    const double bx =
        view.values[0] * x + view.values[1] * y + view.values[2] * z +
        view.values[3];
    const double by =
        view.values[4] * x + view.values[5] * y + view.values[6] * z +
        view.values[7];
    const double bz =
        view.values[8] * x + view.values[9] * y + view.values[10] * z +
        view.values[11];
    const double depth = sqrt(bx * bx + by * by + bz * bz);
    const float depth_float = static_cast<float>(depth);
    if (!isfinite(depth_float) ||
        depth_float < static_cast<float>(params.sensing_blind) ||
        depth_float > static_cast<float>(params.sensing_horizon)) {
        return;
    }
    const double azimuth = atan2(by, bx);
    const double elevation = atan2(bz, sqrt(bx * bx + by * by));
    const double u_ndc =
        -azimuth / M_PI * 360.0 / params.yaw_fov;
    const double v_ndc =
        elevation / M_PI * 360.0 / params.vertical_fov;
    const double u = (u_ndc + 1.0) * 0.5 * params.width;
    const double v = (v_ndc + 1.0) * 0.5 * params.height;
    if (!isfinite(u) || !isfinite(v)) {
        return;
    }
    const double polar_rad = params.polar_resolution * M_PI / 180.0;
    const double ratio = params.cover_dis / depth;
    const double angle = asin(min(1.0, ratio));
    const double half = ceil(angle / polar_rad);
    const int col_min = max(0, static_cast<int>(floor(u - half)));
    const int col_max =
        min(params.width - 1, static_cast<int>(ceil(u + half)));
    const int row_min = max(0, static_cast<int>(floor(v - half)));
    const int row_max =
        min(params.height - 1, static_cast<int>(ceil(v + half)));
    if (col_min > col_max || row_min > row_max) {
        return;
    }
    const unsigned long long key =
        (static_cast<unsigned long long>(__float_as_uint(depth_float)) << 32) |
        static_cast<unsigned int>(index);
    for (int row = row_min; row <= row_max; ++row) {
        const double dv = (static_cast<double>(row) + 0.5) - v;
        const size_t row_offset =
            static_cast<size_t>(row) * static_cast<size_t>(params.width);
        for (int col = col_min; col <= col_max; ++col) {
            const double du = (static_cast<double>(col) + 0.5) - u;
            if (du >= -half && du < half && dv >= -half && dv < half) {
                atomicMin(keys + row_offset + static_cast<size_t>(col), key);
            }
        }
    }
}

__global__ void mark_flags_kernel(LidarParams params,
                                  const unsigned long long *keys,
                                  const unsigned char *pattern, int *flags) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel_count = params.width * params.height;
    if (index >= pixel_count) {
        return;
    }
    const int col = index % params.width;
    const int row = index / params.width;
    const size_t depth_index =
        static_cast<size_t>(params.height - 1 - row) * params.width + col;
    const unsigned int bits = static_cast<unsigned int>(keys[depth_index] >> 32);
    const float depth = __uint_as_float(bits);
    const double horizon_edge = params.sensing_horizon - 0.1;
    const bool real = depth > static_cast<float>(params.sensing_blind) &&
                      depth < horizon_edge;
    const bool inf = params.inf_point_en != 0 && depth >= horizon_edge;
    flags[index] = (pattern[index] != 0 && (real || inf)) ? 1 : 0;
}

__global__ void write_points_kernel(LidarParams params,
                                    const unsigned long long *keys,
                                    const int *flags, const int *offsets,
                                    ViewMatrix world_view, float *out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel_count = params.width * params.height;
    if (index >= pixel_count || flags[index] == 0) {
        return;
    }
    const int col = index % params.width;
    const int row = index / params.width;
    const size_t depth_index =
        static_cast<size_t>(params.height - 1 - row) * params.width + col;
    const unsigned int bits = static_cast<unsigned int>(keys[depth_index] >> 32);
    const float depth = __uint_as_float(bits);
    const double horizon_edge = params.sensing_horizon - 0.1;
    const double distance =
        depth < horizon_edge ? static_cast<double>(depth)
                             : 2.0 * params.sensing_horizon;

    const double polar_rad = params.polar_resolution * M_PI / 180.0;
    const double theta_u = polar_rad * (col - params.width * 0.5);
    const double theta_v = polar_rad * (row - params.height * 0.5);
    const double dx = cos(theta_v) * cos(theta_u);
    const double dy = -cos(theta_v) * sin(theta_u);
    const double dz = -sin(theta_v);
    const double px = dx * distance;
    const double py = dy * distance;
    const double pz = dz * distance;
    const double wx =
        world_view.values[0] * px + world_view.values[1] * py +
        world_view.values[2] * pz + world_view.values[3];
    const double wy =
        world_view.values[4] * px + world_view.values[5] * py +
        world_view.values[6] * pz + world_view.values[7];
    const double wz =
        world_view.values[8] * px + world_view.values[9] * py +
        world_view.values[10] * pz + world_view.values[11];
    const int offset = offsets[index];
    out[static_cast<size_t>(offset) * 4 + 0] = static_cast<float>(wx);
    out[static_cast<size_t>(offset) * 4 + 1] = static_cast<float>(wy);
    out[static_cast<size_t>(offset) * 4 + 2] = static_cast<float>(wz);
    out[static_cast<size_t>(offset) * 4 + 3] = 0.0F;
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

void free_state(LidarState *state) {
    if (state == nullptr) {
        return;
    }
    (void)cudaSetDevice(state->device);
    if (state->d_pattern != nullptr) {
        (void)cudaFree(state->d_pattern);
    }
    if (state->d_keys != nullptr) {
        (void)cudaFree(state->d_keys);
    }
    if (state->d_flags != nullptr) {
        (void)cudaFree(state->d_flags);
    }
    if (state->d_offsets != nullptr) {
        (void)cudaFree(state->d_offsets);
    }
    if (state->d_out != nullptr) {
        (void)cudaFree(state->d_out);
    }
    if (state->d_temp != nullptr) {
        (void)cudaFree(state->d_temp);
    }
    delete state;
}

}  // namespace

extern "C" void *sensorsim_cuda_lidar_create(
    const void *scene_handle, size_t point_count, int width, int height,
    double polar_resolution, double yaw_fov, double vertical_fov,
    double sensing_blind, double sensing_horizon, double cover_dis,
    int inf_point_en, int device_id, int *status, char *error,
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
            std::snprintf(error, error_size, "CUDA LiDAR: 参数无效");
        }
        if (status != nullptr) {
            *status = kCudaBridgeUnavailable;
        }
        return nullptr;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    if (pixels > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA LiDAR: 图像尺寸过大");
        }
        if (status != nullptr) {
            *status = kCudaBridgeUnavailable;
        }
        return nullptr;
    }

    auto *state = new (std::nothrow) LidarState();
    if (state == nullptr) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA LiDAR: 主机内存不足");
        }
        if (status != nullptr) {
            *status = kCudaBridgeResource;
        }
        return nullptr;
    }
    state->device = device_id;
    state->params.width = width;
    state->params.height = height;
    state->params.inf_point_en = inf_point_en;
    state->params.polar_resolution = polar_resolution;
    state->params.yaw_fov = yaw_fov;
    state->params.vertical_fov = vertical_fov;
    state->params.sensing_blind = sensing_blind;
    state->params.sensing_horizon = sensing_horizon;
    state->params.cover_dis = cover_dis;
    state->pixel_count = static_cast<size_t>(pixels);
    state->scene = static_cast<const sensorsim::cuda::SceneState *>(scene_handle);

    cudaError_t cuda_status = cudaSetDevice(device_id);
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(reinterpret_cast<void **>(&state->d_pattern),
                                 state->pixel_count * sizeof(unsigned char));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(reinterpret_cast<void **>(&state->d_keys),
                                 state->pixel_count * sizeof(unsigned long long));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(
            reinterpret_cast<void **>(&state->d_flags),
            (state->pixel_count + 1) * sizeof(int));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(
            reinterpret_cast<void **>(&state->d_offsets),
            (state->pixel_count + 1) * sizeof(int));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(reinterpret_cast<void **>(&state->d_out),
                                 state->pixel_count * 4 * sizeof(float));
    }
    if (cuda_status == cudaSuccess) {
        const size_t items = state->pixel_count + 1;
        cuda_status = cub::DeviceScan::ExclusiveSum(
            nullptr, state->temp_bytes, state->d_flags, state->d_offsets,
            static_cast<int>(items));
    }
    if (cuda_status == cudaSuccess) {
        cuda_status = cudaMalloc(&state->d_temp, state->temp_bytes);
    }
    if (cuda_status != cudaSuccess) {
        const int code = status_for(cuda_status, kCudaBridgeUnavailable);
        free_state(state);
        return fail(code, "CUDA LiDAR 初始化", cuda_status);
    }
    if (status != nullptr) {
        *status = kCudaBridgeOk;
    }
    return state;
}

extern "C" int sensorsim_cuda_lidar_render(
    void *opaque, const double *body_view, const double *world_view,
    const unsigned char *pattern, size_t pattern_size, float *out,
    size_t out_capacity, size_t *out_floats, char *error,
    size_t error_size) {
    auto *state = static_cast<LidarState *>(opaque);
    if (state == nullptr || body_view == nullptr || world_view == nullptr ||
        pattern == nullptr || pattern_size != state->pixel_count ||
        out == nullptr || out_capacity < state->pixel_count * 4) {
        if (error != nullptr && error_size > 0) {
            std::snprintf(error, error_size, "CUDA LiDAR: 参数无效");
        }
        return kCudaBridgeFatal;
    }
    const int threads = 256;
    const int pixel_count = static_cast<int>(state->pixel_count);
    const int pixel_blocks = (pixel_count + threads - 1) / threads;
    ViewMatrix body_view_matrix{};
    ViewMatrix world_view_matrix{};
    for (int index = 0; index < 12; ++index) {
        body_view_matrix.values[index] = body_view[index];
        world_view_matrix.values[index] = world_view[index];
    }

    cudaError_t status = cudaMemcpy(state->d_pattern, pattern,
                                    state->pixel_count, cudaMemcpyHostToDevice);
    const int key_blocks =
        (pixel_count + threads - 1) / threads;
    if (status == cudaSuccess) {
        fill_keys_kernel<<<key_blocks, threads>>>(state->d_keys,
                                                  state->pixel_count);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        const int point_count = static_cast<int>(state->scene->point_count);
        const int blocks = (point_count + threads - 1) / threads;
        project_lidar_kernel<<<blocks, threads>>>(
            state->scene->d_scene, point_count, body_view_matrix,
            state->params, state->d_keys);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        mark_flags_kernel<<<pixel_blocks, threads>>>(
            state->params, state->d_keys, state->d_pattern, state->d_flags);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        // Sentinel consumed by the exclusive scan for the total count.
        status = cudaMemset(state->d_flags + pixel_count, 0, sizeof(int));
    }
    if (status == cudaSuccess) {
        status = cub::DeviceScan::ExclusiveSum(
            state->d_temp, state->temp_bytes, state->d_flags,
            state->d_offsets, pixel_count + 1);
    }
    if (status == cudaSuccess) {
        write_points_kernel<<<pixel_blocks, threads>>>(
            state->params, state->d_keys, state->d_flags, state->d_offsets,
            world_view_matrix, state->d_out);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    int count = 0;
    if (status == cudaSuccess) {
        status = cudaMemcpy(&count, state->d_offsets + pixel_count,
                            sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (status == cudaSuccess) {
        if (count < 0 || static_cast<size_t>(count) > state->pixel_count) {
            if (error != nullptr && error_size > 0) {
                std::snprintf(error, error_size, "CUDA LiDAR: 输出点数越界");
            }
            return kCudaBridgeFatal;
        }
        const auto copy_start = std::chrono::steady_clock::now();
        status = cudaMemcpy(out, state->d_out,
                            static_cast<size_t>(count) * 4 * sizeof(float),
                            cudaMemcpyDeviceToHost);
        state->last_copy_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() -
                                  copy_start)
                                  .count();
    }
    if (status != cudaSuccess) {
        write_error(error, error_size, "CUDA LiDAR render", status);
        return status_for(status, kCudaBridgeFatal);
    }
    if (out_floats != nullptr) {
        *out_floats = static_cast<size_t>(count) * 4;
    }
    return kCudaBridgeOk;
}

extern "C" void sensorsim_cuda_lidar_destroy(void *opaque) {
    free_state(static_cast<LidarState *>(opaque));
}

extern "C" double sensorsim_cuda_lidar_last_copy_ms(const void *opaque) {
    const auto *state = static_cast<const LidarState *>(opaque);
    return state != nullptr ? state->last_copy_ms : 0.0;
}
