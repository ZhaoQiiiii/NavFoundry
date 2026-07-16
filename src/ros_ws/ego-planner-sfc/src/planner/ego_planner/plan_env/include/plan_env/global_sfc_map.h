#ifndef GLOBAL_SFC_MAP_H
#define GLOBAL_SFC_MAP_H

#include <Eigen/Eigen>
#include <memory>
#include <string>
#include <vector>

#include <ros/ros.h>
#include <visualization_msgs/Marker.h>

#include "optimizer/gcopter_geo/voxel_map.hpp"

namespace ego_planner
{

// 在线点对点 SFC 生成器：
//   - 常驻一张全局预膨胀占据图 (3dgs_inflated.occ → VoxelMap)
//   - 每次重规划时：A* 折线 → 逐段 FIRI 膨胀 → 走廊多面体 (有序, piece 对齐)
class GlobalSfcMap
{
public:
  using Ptr = std::shared_ptr<GlobalSfcMap>;

  GlobalSfcMap() {}
  ~GlobalSfcMap() {}

  // 加载 3dgs_inflated.occ → VoxelMap (含 surf 表面点, 供 FIRI/A* 使用)
  bool loadOccMap(const std::string &occ_path);

  bool isLoaded() const { return loaded_; }

  // 前端 A*：在全局膨胀图上搜 start→goal 的折线路径 (metric 坐标)
  // 搜索窗口限制在 [start,goal] 包围盒 + margin, 26 邻域, 欧氏启发。
  // 返回 false 表示无路径 / 未加载。
  bool frontendAStar(const Eigen::Vector3d &start,
                     const Eigen::Vector3d &goal,
                     std::vector<Eigen::Vector3d> &path) const;

  // 在线走廊生成：给定一条折线, 逐段 FIRI 膨胀 → hPolys (有序, piece 对齐)
  //   内部：路径抽稀 → 逐段取局部 surf 点 (getSurfInBox) → convexCover → shortCut
  bool generateCorridor(const std::vector<Eigen::Vector3d> &path,
                        std::vector<Eigen::MatrixX4d> &hPolys) const;

  // 可视化走廊 (mesh + edge), 复用 SfcMap::buildPolytopeMarkers
  void publishCorridor(const ros::Publisher &mesh_pub,
                       const ros::Publisher &edge_pub,
                       const std::vector<Eigen::MatrixX4d> &hPolys) const;

  const voxel_map::VoxelMap &getVoxelMap() const { return voxel_map_; }

  // A* / FIRI 参数 (由 planner_manager 从 launch 注入)
  void setParams(double search_margin, double simplify_eps,
                 double corridor_range, double corridor_progress)
  {
    astar_search_margin_ = search_margin;
    path_simplify_eps_ = simplify_eps;
    corridor_range_ = corridor_range;
    corridor_progress_ = corridor_progress;
  }

private:
  // 占据体素外扩一圈找最近自由体素 (start/goal 落在障碍内时的容错)
  bool nudgeToFree(Eigen::Vector3i &id, int max_radius) const;

  // 折线抽稀：line-of-sight 合并近似共线/无遮挡的中间点
  void simplifyPath(const std::vector<Eigen::Vector3d> &in,
                    std::vector<Eigen::Vector3d> &out) const;

  // 两点间体素栅格无遮挡检测 (DDA 采样)
  bool lineOfSight(const Eigen::Vector3d &p0, const Eigen::Vector3d &p1) const;

  voxel_map::VoxelMap voxel_map_;
  Eigen::Vector3d map_lo_, map_hi_; // FIRI 膨胀边界 (occ 场景包围盒)
  bool loaded_{false};

  double astar_search_margin_{2.0};
  double path_simplify_eps_{0.2};
  double corridor_range_{3.0};
  double corridor_progress_{3.0};
};

} // namespace ego_planner

#endif // GLOBAL_SFC_MAP_H
