#include "sensor_scheduler.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace sensorsim {
namespace {

int index_of(SensorKind sensor) {
    return static_cast<int>(sensor);
}

double rate_to_period(double rate_hz, const char *name) {
    if (!std::isfinite(rate_hz) || !(rate_hz > 0.0)) {
        throw std::invalid_argument(std::string(name) + " must be positive");
    }
    return 1.0 / rate_hz;
}

}  // namespace

SensorScheduler::SensorScheduler(double lidar_rate_hz, double depth_rate_hz,
                                 double start_s)
    : next_due_{start_s, start_s},
      period_{rate_to_period(lidar_rate_hz, "lidar rate"),
              rate_to_period(depth_rate_hz, "depth rate")} {
    if (!std::isfinite(start_s)) {
        throw std::invalid_argument("start time must be finite");
    }
}

bool SensorScheduler::due(SensorKind sensor, double now_s) const {
    return now_s + 1e-9 >= next_due_[index_of(sensor)];
}

void SensorScheduler::mark_rendered(SensorKind sensor, double now_s) {
    const int index = index_of(sensor);
    double &next = next_due_[index];
    next += period_[index];
    if (next <= now_s + 1e-9) {
        next = now_s + period_[index];
    }
}

double SensorScheduler::next_due(SensorKind sensor) const {
    return next_due_[index_of(sensor)];
}

}  // namespace sensorsim
