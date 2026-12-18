#pragma once

#include <string>

#include "render_backend.hpp"

namespace sensorsim {

// Loads a PCD or point-cloud PLY through CloudLoader, keeps finite XYZ in
// input order and preserves the stored intensity.  Throws std::runtime_error
// for load errors and for scenes without a single finite point; these are map
// errors, never BackendError.
ScenePoints load_render_scene(const std::string &path);

}  // namespace sensorsim
