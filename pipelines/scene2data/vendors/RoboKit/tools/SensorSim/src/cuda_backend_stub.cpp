// Built when SENSOR_SIM_ENABLE_CUDA is OFF or no CUDA compiler is available.
// Every entry point fails with BackendError(Unavailable) so auto mode can
// fall back to CPU without a CUDA runtime dependency.

#include "cuda_backend.hpp"

#include <string>

namespace sensorsim {
namespace {
constexpr const char *kNoCuda = "未编译 CUDA 支持";
}

void probe_cuda_device(int /*device_id*/) {
    throw BackendError(BackendFailure::Unavailable, kNoCuda);
}

std::unique_ptr<RenderBackend> make_cuda_backend(
    std::shared_ptr<const ScenePoints> /*scene*/,
    const BackendOptions & /*options*/, int /*device_id*/) {
    throw BackendError(BackendFailure::Unavailable, kNoCuda);
}

int cuda_scene_upload_count(const RenderBackend & /*backend*/) { return 0; }

}  // namespace sensorsim
