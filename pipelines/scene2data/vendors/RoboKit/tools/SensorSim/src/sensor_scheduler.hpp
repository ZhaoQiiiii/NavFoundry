#pragma once

namespace sensorsim {

enum class SensorKind { Lidar = 0, Depth = 1 };

// Independent per-sensor cadence on an injected monotonic timeline. A late
// render resumes one period after "now" instead of replaying missed frames.
class SensorScheduler {
public:
    SensorScheduler(double lidar_rate_hz, double depth_rate_hz, double start_s);

    bool due(SensorKind sensor, double now_s) const;
    void mark_rendered(SensorKind sensor, double now_s);

    double next_due(SensorKind sensor) const;

private:
    double next_due_[2];
    double period_[2];
};

}  // namespace sensorsim
