#pragma once

// Plain-C bridge between the g++-compiled backend glue and the nvcc-compiled
// kernels.  Nothing in this header may use Eigen or C++ standard containers:
// nvcc's host compilation can lay out Eigen-bearing structs differently from
// g++ (observed: BackendOptions 424 vs 464 bytes), so the two sides only share
// POD arguments and raw buffers.

#include <cstddef>

extern "C" {

enum CudaBridgeStatus {
    kCudaBridgeOk = 0,
    kCudaBridgeUnavailable = 1,
    kCudaBridgeResource = 2,
    kCudaBridgeFatal = 3,
};

int sensorsim_cuda_probe(int device_id, char *error, size_t error_size);

// Shared device scene: uploaded once and referenced by both depth and LiDAR
// renderers.
void *sensorsim_cuda_scene_create(const float *scene, size_t point_count,
                                  int device_id, int *status, char *error,
                                  size_t error_size);
void sensorsim_cuda_scene_destroy(void *scene);
int sensorsim_cuda_scene_uploads(const void *scene);

void *sensorsim_cuda_depth_create(const void *scene, size_t point_count,
                                  int width, int height, double fx, double fy,
                                  double cx, double cy, double near_m,
                                  double far_m, double point_radius_m,
                                  int device_id, int *status, char *error,
                                  size_t error_size);

int sensorsim_cuda_depth_render(void *state, const double *view,
                                float *depth_out, char *error,
                                size_t error_size);

void sensorsim_cuda_depth_destroy(void *state);
double sensorsim_cuda_depth_last_copy_ms(const void *state);

void *sensorsim_cuda_lidar_create(
    const void *scene, size_t point_count, int width, int height,
    double polar_resolution, double yaw_fov, double vertical_fov,
    double sensing_blind, double sensing_horizon, double cover_dis,
    int inf_point_en, int device_id, int *status, char *error,
    size_t error_size);

// `pattern` is the top-down row-major mask.  Returns the number of XYZI
// floats written to `out` (a multiple of 4) through `out_floats`.
int sensorsim_cuda_lidar_render(void *state, const double *body_view,
                                const double *world_view,
                                const unsigned char *pattern,
                                size_t pattern_size, float *out,
                                size_t out_capacity, size_t *out_floats,
                                char *error, size_t error_size);

void sensorsim_cuda_lidar_destroy(void *state);
double sensorsim_cuda_lidar_last_copy_ms(const void *state);

}  // extern "C"
