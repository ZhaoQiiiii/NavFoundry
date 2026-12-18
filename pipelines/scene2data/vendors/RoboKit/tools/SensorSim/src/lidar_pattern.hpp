#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "sensor_config.hpp"

namespace sensorsim {

// Immutable per-request scan pattern.  `mask` is top-down row-major with
// width*height entries; a non-zero entry means the cell sampled the scene.
struct LidarPattern {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> mask;
};

// Reproduces the legacy MarsimRender pattern generation on the CPU.  The
// generator lives for the server's lifetime so the GENERAL_360 RNG advances
// once per request; a pattern is immutable once returned.
class ScanPatternGenerator {
public:
    explicit ScanPatternGenerator(const LidarRenderConfig &config);

    LidarPattern generate(double pattern_time);

private:
    LidarRenderConfig config_;
    std::default_random_engine engine_;
    std::uniform_real_distribution<double> uniform_01_;
};

}  // namespace sensorsim
