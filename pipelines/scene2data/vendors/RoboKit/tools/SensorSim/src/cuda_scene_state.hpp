#pragma once

// Device-scene state shared by the nvcc translation units.  Plain POD so it
// can be defined identically in each .cu file without Eigen/STL coupling.

#include <cstddef>

namespace sensorsim {
namespace cuda {

struct SceneState {
    float *d_scene = nullptr;
    size_t point_count = 0;
    int device = 0;
    int uploads = 0;
};

}  // namespace cuda
}  // namespace sensorsim
