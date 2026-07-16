#ifndef SFC_MAP_H
#define SFC_MAP_H

#include <Eigen/Eigen>
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

#include <visualization_msgs/Marker.h>
#include <ros/ros.h>

namespace ego_planner
{

// 单个凸多面体：半空间表示 hPoly·[x,y,z,1]^T <= 0
struct SfcPolyhedron
{
  Eigen::MatrixX4d hPoly;     // M×4 半空间矩阵，每行 [a,b,c,d] 表示 a*x+b*y+c*z+d <= 0
  Eigen::Vector3d center;
  Eigen::Vector3d bbox_min;
  Eigen::Vector3d bbox_max;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

class SfcMap
{
public:
  using Ptr = std::shared_ptr<SfcMap>;

  SfcMap() {}
  ~SfcMap() {}

  // 从 scene_sfc.bin 加载
  bool loadFromFile(const std::string &path);

  bool isLoaded() const { return loaded_; }

  // 定位查询点所属多面体 ID（半空间成员查询）
  // 返回 -1 表示不在任何多面体内，此时 getNearestPolyId() 可获取最近的多面体
  int locatePoint(const Eigen::Vector3d &pt) const;

  // 获取最近一次 locatePoint 未命中时的最近多面体 ID
  int getNearestPolyId(const Eigen::Vector3d &pt) const;

  // A* 图搜索走廊（返回多面体 ID 序列）
  std::vector<int> findCorridor(int start_id, int goal_id) const;

  // 提取走廊多面体约束（按走廊顺序）
  std::vector<Eigen::MatrixX4d> getCorridorConstraints(const std::vector<int> &corridor_ids) const;

  // 获取多面体列表
  const std::vector<SfcPolyhedron> &getPolyhedra() const { return polyhedra_; }

  // 获取空间索引信息
  const Eigen::Vector3d &getBboxMin() const { return bbox_min_; }
  const Eigen::Vector3d &getBboxMax() const { return bbox_max_; }

  // ======== 可视化 (GCOPTER 风格: 半透明面片 mesh + 棱边 edge) ========

  // 发布全部多面体 (mesh + edge, latched) — 加载后调用一次
  void publishAllPolyhedra(const ros::Publisher &mesh_pub,
                           const ros::Publisher &edge_pub) const;

  // 发布走廊多面体 (mesh + edge) — 每次规划后调用
  void publishCorridor(const ros::Publisher &mesh_pub,
                       const ros::Publisher &edge_pub,
                       const std::vector<int> &corridor_ids) const;

  // 将一组多面体三角化后填入 mesh(TRIANGLE_LIST) 与 edge(LINE_LIST) marker
  // 移植自 GCOPTER misc/visualizer.hpp: visualizePolytope
  static void buildPolytopeMarkers(const std::vector<Eigen::MatrixX4d> &hPolys,
                                   const std::string &ns,
                                   const Eigen::Vector4d &mesh_rgba,
                                   const Eigen::Vector4d &edge_rgba,
                                   double edge_width,
                                   visualization_msgs::Marker &mesh_marker,
                                   visualization_msgs::Marker &edge_marker);

private:
  // 判定点是否在多面体内
  bool pointInPolyhedron(const Eigen::Vector3d &pt, int poly_id) const;

  // 多面体列表
  std::vector<SfcPolyhedron> polyhedra_;

  // 邻接表
  std::vector<std::vector<int>> adjacency_;

  // 空间索引
  std::vector<std::vector<int>> spatial_cells_; // cell_idx -> poly_ids
  Eigen::Vector3i grid_dims_;
  Eigen::Vector3d grid_origin_;
  double cell_size_;

  // 文件头信息
  Eigen::Vector3d bbox_min_, bbox_max_;
  double occ_resolution_;

  bool loaded_{false};

  static constexpr double kEpsilon = 1e-9;
};

} // namespace ego_planner

#endif // SFC_MAP_H
