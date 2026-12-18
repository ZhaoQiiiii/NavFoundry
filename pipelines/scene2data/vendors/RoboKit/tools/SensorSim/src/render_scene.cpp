#include "render_scene.hpp"

#include <cmath>
#include <stdexcept>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "scene_cloud.hpp"

namespace sensorsim {

ScenePoints load_render_scene(const std::string &path) {
    pcl::PointCloud<pcl::PointXYZI> cloud;
    CloudLoader::load(path, cloud);

    ScenePoints points;
    points.reserve(cloud.points.size());
    for (const auto &point : cloud.points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z)) {
            continue;
        }
        ScenePoint converted;
        converted.x = point.x;
        converted.y = point.y;
        converted.z = point.z;
        converted.intensity = point.intensity;
        points.push_back(converted);
    }
    if (points.empty()) {
        throw std::runtime_error("渲染场景没有有效点: " + path);
    }
    return points;
}

}  // namespace sensorsim
