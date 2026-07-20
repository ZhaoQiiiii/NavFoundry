#include <plan_env/global_sfc_map.h>
#include <plan_env/sfc_map.h> // 复用 SfcMap::buildPolytopeMarkers

#include <ros/ros.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <queue>
#include <unordered_map>

#include "optimizer/gcopter_geo/firi.hpp"
#include "optimizer/gcopter_geo/geo_utils.hpp"

namespace ego_planner
{

// ============================================================
// loadOccMap — .occ (44B header + uint8 C-order) → VoxelMap
// (逻辑迁移自 tools/sfc_generator/sfc_generate.cpp: loadOccFile)
// ============================================================

bool GlobalSfcMap::loadOccMap(const std::string &occ_path)
{
  std::ifstream f(occ_path, std::ios::binary);
  if (!f.is_open())
  {
    ROS_ERROR("[GlobalSfcMap] Cannot open .occ: %s", occ_path.c_str());
    return false;
  }

  // Header: dims[3]i32 + origin[3]f64 + resolution f64 = 44B (little-endian)
  int32_t dims_raw[3];
  double origin_raw[3];
  double grid_resolution = 0.0;
  f.read(reinterpret_cast<char *>(dims_raw), 12);
  f.read(reinterpret_cast<char *>(origin_raw), 24);
  f.read(reinterpret_cast<char *>(&grid_resolution), 8);

  Eigen::Vector3i dims(dims_raw[0], dims_raw[1], dims_raw[2]);
  Eigen::Vector3d grid_origin(origin_raw[0], origin_raw[1], origin_raw[2]);

  if (f.fail() || dims(0) <= 0 || dims(1) <= 0 || dims(2) <= 0 || grid_resolution <= 0.0)
  {
    ROS_ERROR("[GlobalSfcMap] Invalid .occ header");
    return false;
  }

  const int total_voxels = dims(0) * dims(1) * dims(2);
  std::vector<uint8_t> occ_data(total_voxels);
  f.read(reinterpret_cast<char *>(occ_data.data()), total_voxels);
  if (f.gcount() < total_voxels)
  {
    ROS_ERROR("[GlobalSfcMap] .occ data too short");
    return false;
  }

  // 构建 VoxelMap (带 margin, 与 sfc_generator 一致)
  constexpr int margin_voxels = 2;
  Eigen::Vector3d map_origin = grid_origin - Eigen::Vector3d::Constant(margin_voxels * grid_resolution);
  Eigen::Vector3i map_size = dims + Eigen::Vector3i::Constant(2 * margin_voxels);
  voxel_map_ = voxel_map::VoxelMap(map_size, map_origin, grid_resolution);

  const int ny_nz = dims(1) * dims(2);
  const int nz = dims(2);
  int occupied_count = 0;
  for (int x = 0; x < dims(0); ++x)
    for (int y = 0; y < dims(1); ++y)
      for (int z = 0; z < dims(2); ++z)
        if (occ_data[x * ny_nz + y * nz + z])
        {
          Eigen::Vector3d pos = grid_origin + Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5) * grid_resolution;
          voxel_map_.setOccupied(pos);
          ++occupied_count;
        }

  // dilate(0): 预膨胀图不再增长, 只提取障碍表面 surf (供 FIRI 用)
  voxel_map_.dilate(0);

  // FIRI 膨胀边界 = 场景包围盒
  map_lo_ = grid_origin;
  map_hi_ = grid_origin + dims.cast<double>() * grid_resolution;

  loaded_ = true;
  ROS_INFO("[GlobalSfcMap] Loaded %dx%dx%d voxels, res=%.3f, occupied=%d",
           dims(0), dims(1), dims(2), grid_resolution, occupied_count);
  return true;
}

// ============================================================
// nudgeToFree — start/goal 落障碍内时, 螺旋外扩找最近自由体素
// ============================================================

bool GlobalSfcMap::nudgeToFree(Eigen::Vector3i &id, int max_radius) const
{
  if (!voxel_map_.query(id))
    return true; // 已是自由体素

  for (int r = 1; r <= max_radius; ++r)
  {
    for (int dx = -r; dx <= r; ++dx)
      for (int dy = -r; dy <= r; ++dy)
        for (int dz = -r; dz <= r; ++dz)
        {
          // 只查当前壳层, 避免重复
          if (std::abs(dx) != r && std::abs(dy) != r && std::abs(dz) != r)
            continue;
          Eigen::Vector3i cand = id + Eigen::Vector3i(dx, dy, dz);
          if (!voxel_map_.query(cand))
          {
            id = cand;
            return true;
          }
        }
  }
  return false;
}

// ============================================================
// frontendAStar — 全局膨胀图上的 3D 栅格 A* (26 邻域, 欧氏启发)
// 搜索窗口限制在 [start,goal] 包围盒 + margin, 防止大场景超时。
// ============================================================

bool GlobalSfcMap::frontendAStar(const Eigen::Vector3d &start,
                                 const Eigen::Vector3d &goal,
                                 std::vector<Eigen::Vector3d> &path) const
{
  path.clear();
  if (!loaded_)
    return false;

  const Eigen::Vector3i map_size = voxel_map_.getSize();
  const double scale = voxel_map_.getScale();

  Eigen::Vector3i s_id = voxel_map_.posD2I(start);
  Eigen::Vector3i g_id = voxel_map_.posD2I(goal);

  // Bug7: nudge 前后比对, 记录是否移动
  const Eigen::Vector3i s_id_raw = s_id;
  const Eigen::Vector3i g_id_raw = g_id;

  // start/goal 容错：落障碍内则外扩到最近自由体素
  const int nudge_radius = std::max(2, static_cast<int>(std::ceil(astar_search_margin_ / scale)));
  if (!nudgeToFree(s_id, nudge_radius))
  {
    ROS_WARN("[GlobalSfcMap] A* start stuck in obstacle, no free voxel nearby");
    return false;
  }
  if (!nudgeToFree(g_id, nudge_radius))
  {
    ROS_WARN("[GlobalSfcMap] A* goal stuck in obstacle, no free voxel nearby");
    return false;
  }
  // Bug7: nudge 后的世界坐标, 用于端点回写
  const bool start_nudged = (s_id != s_id_raw);
  const bool goal_nudged  = (g_id != g_id_raw);
  const Eigen::Vector3d start_pt = start_nudged ? voxel_map_.posI2D(s_id) : start;
  const Eigen::Vector3d goal_pt  = goal_nudged  ? voxel_map_.posI2D(g_id) : goal;

  // Bug6: 全图搜索 — 室内场景不大 (148×138×46), 40万节点上限兜底
  Eigen::Vector3i lo = Eigen::Vector3i::Zero();
  Eigen::Vector3i hi = map_size - Eigen::Vector3i::Ones();

  auto inWindow = [&](const Eigen::Vector3i &id) {
    return id(0) >= lo(0) && id(0) <= hi(0) &&
           id(1) >= lo(1) && id(1) <= hi(1) &&
           id(2) >= lo(2) && id(2) <= hi(2);
  };

  // 稀疏哈希键 (窗口内线性索引)
  const Eigen::Vector3i win = hi - lo + Eigen::Vector3i::Ones();
  auto keyOf = [&](const Eigen::Vector3i &id) -> int64_t {
    int64_t ix = id(0) - lo(0), iy = id(1) - lo(1), iz = id(2) - lo(2);
    return ix + iy * static_cast<int64_t>(win(0)) +
           iz * static_cast<int64_t>(win(0)) * static_cast<int64_t>(win(1));
  };

  struct Node
  {
    int64_t key;
    double f;
    bool operator>(const Node &o) const { return f > o.f; }
  };

  std::unordered_map<int64_t, double> g_score;
  std::unordered_map<int64_t, Eigen::Vector3i> parent;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;

  auto heuristic = [&](const Eigen::Vector3i &id) {
    return (id - g_id).cast<double>().norm() * scale;
  };

  const int64_t s_key = keyOf(s_id);
  g_score[s_key] = 0.0;
  parent[s_key] = s_id; // 自指作为根标记
  open.push({s_key, heuristic(s_id)});

  bool found = false;
  Eigen::Vector3i last = s_id;
  int expanded = 0;
  const int kMaxExpand = 400000; // 安全上限, 防病态场景卡死

  while (!open.empty())
  {
    Node cur = open.top();
    open.pop();

    // 从 key 恢复体素坐标
    int64_t k = cur.key;
    Eigen::Vector3i cid(lo(0) + static_cast<int>(k % win(0)),
                        lo(1) + static_cast<int>((k / win(0)) % win(1)),
                        lo(2) + static_cast<int>(k / (static_cast<int64_t>(win(0)) * win(1))));

    const double cur_g = g_score[cur.key];
    if (cur.f - heuristic(cid) > cur_g + 1e-6)
      continue; // 过期节点

    if (cid == g_id)
    {
      found = true;
      last = cid;
      break;
    }
    if (++expanded > kMaxExpand)
    {
      ROS_WARN("[GlobalSfcMap] A* exceeded expand cap (%d)", kMaxExpand);
      break;
    }

    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz)
        {
          if (dx == 0 && dy == 0 && dz == 0)
            continue;
          Eigen::Vector3i nid = cid + Eigen::Vector3i(dx, dy, dz);
          if (!inWindow(nid) || voxel_map_.query(nid))
            continue; // 越界或占据

          const double step_cost = Eigen::Vector3d(dx, dy, dz).norm() * scale;
          const int64_t nkey = keyOf(nid);
          const double tentative = cur_g + step_cost;
          auto it = g_score.find(nkey);
          if (it == g_score.end() || tentative < it->second)
          {
            g_score[nkey] = tentative;
            parent[nkey] = cid;
            open.push({nkey, tentative + heuristic(nid)});
          }
        }
  }

  if (!found)
  {
    ROS_WARN("[GlobalSfcMap] A* no path (expanded %d nodes)", expanded);
    return false;
  }

  // 回溯路径 (体素中心 metric 坐标)
  std::vector<Eigen::Vector3d> rev;
  Eigen::Vector3i node = last;
  while (true)
  {
    rev.push_back(voxel_map_.posI2D(node));
    Eigen::Vector3i par = parent[keyOf(node)];
    if (par == node) // 到根
      break;
    node = par;
  }
  std::reverse(rev.begin(), rev.end());

  // Bug7: 用 start_pt/goal_pt 回写 (nudge 过则为 nudge 后坐标, 否则用原始)
  rev.front() = start_pt;
  rev.back() = goal_pt;
  path = std::move(rev);
  return true;
}

// ============================================================
// lineOfSight — DDA 体素采样, 两点间是否无遮挡
// ============================================================

bool GlobalSfcMap::lineOfSight(const Eigen::Vector3d &p0, const Eigen::Vector3d &p1) const
{
  const double scale = voxel_map_.getScale();
  const double dist = (p1 - p0).norm();
  const int steps = std::max(1, static_cast<int>(std::ceil(dist / (0.5 * scale))));
  for (int k = 1; k < steps; ++k)
  {
    Eigen::Vector3d p = p0 + (p1 - p0) * (static_cast<double>(k) / steps);
    if (voxel_map_.query(p))
      return false;
  }
  return true;
}

// ============================================================
// simplifyPath — line-of-sight 抽稀 (贪心跳点)
// ============================================================

void GlobalSfcMap::simplifyPath(const std::vector<Eigen::Vector3d> &in,
                                std::vector<Eigen::Vector3d> &out) const
{
  out.clear();
  if (in.size() <= 2)
  {
    out = in;
    return;
  }

  out.push_back(in.front());
  size_t anchor = 0;
  for (size_t i = 1; i + 1 < in.size(); ++i)
  {
    // 若 anchor 与 i+1 之间不再无遮挡, 或步长超上限, 则在 i 处打断
    if (!lineOfSight(in[anchor], in[i + 1]) ||
        (in[i + 1] - in[anchor]).norm() > corridor_progress_ * 2.0)
    {
      out.push_back(in[i]);
      anchor = i;
    }
  }
  out.push_back(in.back());
}

// ============================================================
// generateCorridor — 抽稀 → 逐段 FIRI (局部 surf) → shortCut
// (convexCover / shortCut 移植自 GCOPTER sfc_gen.hpp, 去掉 OMPL)
// ============================================================

bool GlobalSfcMap::generateCorridor(const std::vector<Eigen::Vector3d> &path_in,
                                    std::vector<Eigen::MatrixX4d> &hpolys) const
{
  hpolys.clear();
  if (!loaded_ || path_in.size() < 2)
    return false;

  std::vector<Eigen::Vector3d> path;
  simplifyPath(path_in, path);
  if (path.size() < 2)
    return false;

  const double scale = voxel_map_.getScale();
  const int n = static_cast<int>(path.size());

  // 轴对齐初始约束框 bd (方向不变, 每段更新 d 列)
  Eigen::Matrix<double, 6, 4> bd = Eigen::Matrix<double, 6, 4>::Zero();
  bd(0, 0) = 1.0;
  bd(1, 0) = -1.0;
  bd(2, 1) = 1.0;
  bd(3, 1) = -1.0;
  bd(4, 2) = 1.0;
  bd(5, 2) = -1.0;

  Eigen::MatrixX4d hp, gap;
  Eigen::Vector3d a, b = path[0];
  std::vector<Eigen::Vector3d> local_pts; // 段包围盒内的局部 surf 点
  const double eps = 1.0e-6;

  for (int i = 1; i < n;)
  {
    a = b;
    if ((a - path[i]).norm() > corridor_progress_)
      b = (path[i] - a).normalized() * corridor_progress_ + a;
    else
    {
      b = path[i];
      ++i;
    }

    // 段膨胀边界 (夹到场景包围盒)
    bd(0, 3) = -std::min(std::max(a(0), b(0)) + corridor_range_, map_hi_(0));
    bd(1, 3) = +std::max(std::min(a(0), b(0)) - corridor_range_, map_lo_(0));
    bd(2, 3) = -std::min(std::max(a(1), b(1)) + corridor_range_, map_hi_(1));
    bd(3, 3) = +std::max(std::min(a(1), b(1)) - corridor_range_, map_lo_(1));
    bd(4, 3) = -std::min(std::max(a(2), b(2)) + corridor_range_, map_hi_(2));
    bd(5, 3) = +std::max(std::min(a(2), b(2)) - corridor_range_, map_lo_(2));

    // 局部 surf 点：只取段中心邻域 (getSurfInBox), 避免遍历全场
    // 邻域半宽 = (range + 半段长) 换算成体素 + 余量
    Eigen::Vector3d mid = 0.5 * (a + b);
    const double half_extent = corridor_range_ + 0.5 * (a - b).norm() + scale;
    const int half_vox = static_cast<int>(std::ceil(half_extent / scale)) + 1;
    Eigen::Vector3i center = voxel_map_.posD2I(mid);

    local_pts.clear();
    voxel_map_.getSurfInBox(center, half_vox, local_pts);

    // 再用 bd 精确过滤到框内 (与 convexCover 原逻辑一致)
    std::vector<Eigen::Vector3d> valid_pc;
    valid_pc.reserve(local_pts.size());
    for (const Eigen::Vector3d &p : local_pts)
      if ((bd.leftCols<3>() * p + bd.rightCols<1>()).maxCoeff() < 0.0)
        valid_pc.emplace_back(p);

    Eigen::Matrix3Xd pc(3, valid_pc.size());
    for (size_t j = 0; j < valid_pc.size(); ++j)
      pc.col(j) = valid_pc[j];

    if (!firi::firi(bd, pc, a, b, hp)) {
      // Bug2: FIRI 失败不跳过, 用 1 次迭代退化收窄再试, 保持索引连续
      if (!firi::firi(bd, pc, a, b, hp, 1))
        continue; // 退化也失败才真跳过 (极罕见)
    }

    // 与上一段衔接检测：若首点 a 同时"贴"两块的多个面, 插入过渡多面体
    if (!hpolys.empty())
    {
      const Eigen::Vector4d ah(a(0), a(1), a(2), 1.0);
      if (3 <= ((hp * ah).array() > -eps).cast<int>().sum() +
                   ((hpolys.back() * ah).array() > -eps).cast<int>().sum())
      {
        if (firi::firi(bd, pc, a, a, gap, 1))
          hpolys.emplace_back(gap);
      }
    }

    hpolys.emplace_back(hp);
  }

  if (hpolys.empty())
    return false;

  // Bug3: shortCut 暂禁用 — 删多面体会破坏 sfcGradCostP 顺序索引映射。
  // 恢复条件: 移植 gcopter processCorridor 后 (piece↔poly 物理绑定, 删除安全)。
  // shortCut：删冗余多面体 (移植自 sfc_gen.hpp)
  /* {
    std::vector<Eigen::MatrixX4d> htemp = hpolys;
    if (htemp.size() == 1)
      htemp.insert(htemp.begin(), htemp.front());
    hpolys.clear();

    const int M = static_cast<int>(htemp.size());
    bool overlap;
    std::deque<int> idices;
    idices.push_front(M - 1);
    for (int i = M - 1; i >= 0; --i)
    {
      for (int j = 0; j < i; ++j)
      {
        overlap = (j < i - 1) ? geo_utils::overlap(htemp[i], htemp[j], 0.01) : true;
        if (overlap)
        {
          idices.push_front(j);
          i = j + 1;
          break;
        }
      }
    }
    for (int ele : idices)
      hpolys.push_back(htemp[ele]);
  }
  */ // Bug3: shortCut disabled

  return true;
}

// ============================================================
// publishCorridor — 复用 SfcMap 的 GCOPTER 风格 mesh+edge 可视化
// ============================================================

void GlobalSfcMap::publishCorridor(const ros::Publisher &mesh_pub,
                                   const ros::Publisher &edge_pub,
                                   const std::vector<Eigen::MatrixX4d> &hPolys) const
{
  if (hPolys.empty())
    return;

  visualization_msgs::Marker mesh_marker, edge_marker;
  SfcMap::buildPolytopeMarkers(hPolys, "sfc",
                               Eigen::Vector4d(0.0, 1.0, 0.0, 0.15), // 绿色半透明面片
                               Eigen::Vector4d(0.0, 1.0, 0.0, 0.90), // 绿色棱边
                               0.04, mesh_marker, edge_marker);

  mesh_pub.publish(mesh_marker);
  edge_pub.publish(edge_marker);
}

} // namespace ego_planner
