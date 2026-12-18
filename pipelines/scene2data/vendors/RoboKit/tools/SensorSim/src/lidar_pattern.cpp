#include "lidar_pattern.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace sensorsim {
namespace {

constexpr int kAvia = 1;
constexpr int kGeneral360 = 2;
constexpr int kMid360 = 3;

// The legacy MID_360 formula uses this truncated constant; keep it verbatim.
constexpr double kLegacyPi = 3.141519265357;

void set_cell_bottom_up(std::vector<uint8_t> &mask, int width, int height,
                        int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }
    mask[static_cast<size_t>(height - 1 - y) * static_cast<size_t>(width) +
         static_cast<size_t>(x)] = 1;
}

void fill_avia(LidarPattern &pattern, const LidarRenderConfig &config,
               double pattern_time) {
    const double w1 = 763.82589;
    const double w2 = -488.41293788;
    const double point_duration = 0.000004167 * 6.0;
    const double t_duration = 1.0 / config.sensing_rate;
    const double t_start = pattern_time;
    const double scale_x = 0.48 * config.width / 2.0;
    const double scale_y = 0.43 * config.height / 2.0;
    const int linestep = static_cast<int>(std::ceil(1.4 / 0.2));

    for (double t = t_start; t < t_start + t_duration; t += point_duration) {
        int x = static_cast<int>(
                    std::round(scale_x * (std::cos(w1 * t) + std::cos(w2 * t)))) +
                static_cast<int>(std::round(0.5 * config.width));
        int y = static_cast<int>(
                    std::round(scale_y * (std::sin(w1 * t) + std::sin(w2 * t)))) +
                static_cast<int>(std::round(0.5 * config.height));
        x = std::min(std::max(x, 0), config.width - 1);
        y = std::min(std::max(y, 0), config.height - 1);
        set_cell_bottom_up(pattern.mask, pattern.width, pattern.height, x, y);
        // The legacy code wrote these without bounds checks; check each one.
        for (int step = 1; step <= 3; ++step) {
            set_cell_bottom_up(pattern.mask, pattern.width, pattern.height, x,
                               y + step * linestep);
        }
        for (int step = 1; step <= 2; ++step) {
            set_cell_bottom_up(pattern.mask, pattern.width, pattern.height, x,
                               y - step * linestep);
        }
    }
}

void fill_general_360(LidarPattern &pattern, const LidarRenderConfig &config,
                      std::uniform_real_distribution<double> &uniform_01,
                      std::default_random_engine &engine) {
    const double step = static_cast<double>(config.height) / 128.0;
    const double random_offset = step * uniform_01(engine);
    for (size_t line = 0; line < 128; ++line) {
        int y = static_cast<int>(
            std::round(static_cast<double>(line) * step + random_offset));
        y = std::min(std::max(y, 0), config.height - 1);
        for (int x = 0; x < config.width; ++x) {
            set_cell_bottom_up(pattern.mask, pattern.width, pattern.height, x, y);
        }
    }
}

void fill_mid_360(LidarPattern &pattern, const LidarRenderConfig &config,
                  double pattern_time) {
    const double point_duration = 1.0 / 200000.0;
    const double t_duration = 1.0 / config.sensing_rate;
    const double t_start = pattern_time;

    for (double t = t_start; t < t_start + t_duration; t += point_duration) {
        const double phase =
            -62050.63 * t +
            3.11 * std::cos(314159.2 * t) * std::sin(628.318 * 2.0 * t);
        double azimuth = std::fmod(-std::round(phase), 360.0);
        if (azimuth < 0.0) {
            azimuth += 360.0;
        }
        int x = static_cast<int>(azimuth / config.polar_resolution);
        int y = static_cast<int>(
                    std::round(25.5 * std::cos(20.0 * kLegacyPi * t) +
                               4.0 * std::cos(2.0 * kLegacyPi / 0.006 * t) *
                                   std::cos(10000.0 * kLegacyPi * t) +
                               22.5) /
                    config.polar_resolution +
                std::round(0.5 * config.height));
        x = std::min(std::max(x, 0), config.width - 1);
        y = std::min(std::max(y, 0), config.height - 1);
        set_cell_bottom_up(pattern.mask, pattern.width, pattern.height, x, y);
    }
}

}  // namespace

ScanPatternGenerator::ScanPatternGenerator(const LidarRenderConfig &config)
    : config_(config),
      engine_(419),
      uniform_01_(0.0, 1.0) {}

LidarPattern ScanPatternGenerator::generate(double pattern_time) {
    LidarPattern pattern;
    pattern.width = config_.width;
    pattern.height = config_.height;
    const size_t cells = static_cast<size_t>(pattern.width) *
                         static_cast<size_t>(pattern.height);
    pattern.mask.assign(cells, 0);

    switch (config_.lidar_type) {
        case kAvia:
            fill_avia(pattern, config_, pattern_time);
            break;
        case kGeneral360:
            fill_general_360(pattern, config_, uniform_01_, engine_);
            break;
        case kMid360:
            fill_mid_360(pattern, config_, pattern_time);
            break;
        default:
            // UNDEFINED (0) keeps every cell active, matching the legacy
            // constructor's setConstant(1) pattern.
            pattern.mask.assign(cells, 1);
            break;
    }
    return pattern;
}

}  // namespace sensorsim
