#include <plan_env/sfc_map.h>
#include <ros/ros.h>
#include <fstream>
#include <queue>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace ego_planner
{

// ============================================================
// 文件头常量
// ============================================================
static constexpr uint32_t kSfcFileVersion = 1;

// ============================================================
// 二进制读取工具
// ============================================================

static bool readU32(std::ifstream &ifs, uint32_t &val)
{
  return ifs.read(reinterpret_cast<char *>(&val), sizeof(uint32_t)).good();
}

static bool readF64(std::ifstream &ifs, double &val)
{
  return ifs.read(reinterpret_cast<char *>(&val), sizeof(double)).good();
}

static bool readF64Vec(std::ifstream &ifs, double *buf, size_t n)
{
  return ifs.read(reinterpret_cast<char *>(buf), n * sizeof(double)).good();
}

static bool readU32Vec(std::ifstream &ifs, uint32_t *buf, size_t n)
{
  return ifs.read(reinterpret_cast<char *>(buf), n * sizeof(uint32_t)).good();
}

// ============================================================
// loadFromFile
// ============================================================

bool SfcMap::loadFromFile(const std::string &path)
{
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open())
  {
    ROS_ERROR("[SfcMap] Cannot open file: %s", path.c_str());
    return false;
  }

  // --- header ---
  uint32_t version = 0, num_polyhedra = 0;
  if (!readU32(ifs, version) || !readU32(ifs, num_polyhedra))
  {
    ROS_ERROR("[SfcMap] Failed to read header (version/num_polyhedra)");
    return false;
  }
  if (version != kSfcFileVersion)
  {
    ROS_ERROR("[SfcMap] Version mismatch: file=%u, expected=%u", version, kSfcFileVersion);
    return false;
  }

  double bbox_buf[3];
  if (!readF64Vec(ifs, bbox_buf, 3))
  {
    ROS_ERROR("[SfcMap] Failed to read bbox_min");
    return false;
  }
  bbox_min_ = Eigen::Vector3d(bbox_buf[0], bbox_buf[1], bbox_buf[2]);

  if (!readF64Vec(ifs, bbox_buf, 3))
  {
    ROS_ERROR("[SfcMap] Failed to read bbox_max");
    return false;
  }
  bbox_max_ = Eigen::Vector3d(bbox_buf[0], bbox_buf[1], bbox_buf[2]);

  if (!readF64(ifs, occ_resolution_))
  {
    ROS_ERROR("[SfcMap] Failed to read occ_resolution");
    return false;
  }

  ROS_INFO("[SfcMap] Header: version=%u, num_poly=%u, bbox=[%.2f,%.2f,%.2f]-[%.2f,%.2f,%.2f], occ_res=%.2f",
           version, num_polyhedra,
           bbox_min_.x(), bbox_min_.y(), bbox_min_.z(),
           bbox_max_.x(), bbox_max_.y(), bbox_max_.z(),
           occ_resolution_);

  // --- polyhedra ---
  polyhedra_.clear();
  polyhedra_.reserve(num_polyhedra);

  for (uint32_t i = 0; i < num_polyhedra; ++i)
  {
    uint32_t num_planes = 0;
    if (!readU32(ifs, num_planes))
    {
      ROS_ERROR("[SfcMap] Failed to read num_planes for poly %u", i);
      return false;
    }

    SfcPolyhedron poly;
    poly.hPoly.resize(num_planes, 4);
    // 逐行读取 hPoly
    for (uint32_t r = 0; r < num_planes; ++r)
    {
      double row[4];
      if (!readF64Vec(ifs, row, 4))
      {
        ROS_ERROR("[SfcMap] Failed to read hPoly row %u for poly %u", r, i);
        return false;
      }
      poly.hPoly(r, 0) = row[0];
      poly.hPoly(r, 1) = row[1];
      poly.hPoly(r, 2) = row[2];
      poly.hPoly(r, 3) = row[3];
    }

    double center_buf[3];
    if (!readF64Vec(ifs, center_buf, 3))
    {
      ROS_ERROR("[SfcMap] Failed to read center for poly %u", i);
      return false;
    }
    poly.center = Eigen::Vector3d(center_buf[0], center_buf[1], center_buf[2]);

    double bb_buf[6];
    if (!readF64Vec(ifs, bb_buf, 6))
    {
      ROS_ERROR("[SfcMap] Failed to read bbox for poly %u", i);
      return false;
    }
    poly.bbox_min = Eigen::Vector3d(bb_buf[0], bb_buf[1], bb_buf[2]);
    poly.bbox_max = Eigen::Vector3d(bb_buf[3], bb_buf[4], bb_buf[5]);

    polyhedra_.push_back(poly);
  }

  // --- spatial_index ---
  uint32_t dims_buf[3];
  if (!readU32Vec(ifs, dims_buf, 3))
  {
    ROS_ERROR("[SfcMap] Failed to read grid_dims");
    return false;
  }
  grid_dims_ = Eigen::Vector3i(dims_buf[0], dims_buf[1], dims_buf[2]);

  if (!readF64(ifs, cell_size_))
  {
    ROS_ERROR("[SfcMap] Failed to read cell_size");
    return false;
  }

  double origin_buf[3];
  if (!readF64Vec(ifs, origin_buf, 3))
  {
    ROS_ERROR("[SfcMap] Failed to read grid_origin");
    return false;
  }
  grid_origin_ = Eigen::Vector3d(origin_buf[0], origin_buf[1], origin_buf[2]);

  uint32_t num_cells = grid_dims_.x() * grid_dims_.y() * grid_dims_.z();
  spatial_cells_.clear();
  spatial_cells_.resize(num_cells);

  for (uint32_t c = 0; c < num_cells; ++c)
  {
    uint32_t n_polys = 0;
    if (!readU32(ifs, n_polys))
    {
      ROS_ERROR("[SfcMap] Failed to read cell[%u] count", c);
      return false;
    }

    if (n_polys > 0)
    {
      std::vector<uint32_t> ids(n_polys);
      if (!readU32Vec(ifs, ids.data(), n_polys))
      {
        ROS_ERROR("[SfcMap] Failed to read cell[%u] poly_ids", c);
        return false;
      }
      spatial_cells_[c].assign(ids.begin(), ids.end());
    }
  }

  // --- adjacency ---
  uint32_t num_edges = 0;
  if (!readU32(ifs, num_edges))
  {
    ROS_ERROR("[SfcMap] Failed to read num_edges");
    return false;
  }

  adjacency_.clear();
  adjacency_.resize(num_polyhedra);

  for (uint32_t e = 0; e < num_edges; ++e)
  {
    uint32_t edge[2];
    if (!readU32Vec(ifs, edge, 2))
    {
      ROS_ERROR("[SfcMap] Failed to read edge %u", e);
      return false;
    }
    if (edge[0] < num_polyhedra && edge[1] < num_polyhedra)
    {
      adjacency_[edge[0]].push_back(edge[1]);
      adjacency_[edge[1]].push_back(edge[0]);
    }
  }

  ifs.close();
  loaded_ = true;

  ROS_INFO("[SfcMap] Loaded: %lu polyhedra, %u edges, %u spatial cells",
           polyhedra_.size(), num_edges, num_cells);

  return true;
}

// ============================================================
// locatePoint — 半空间成员查询
// ============================================================

int SfcMap::locatePoint(const Eigen::Vector3d &pt) const
{
  if (!loaded_ || polyhedra_.empty())
    return -1;

  // Step 1: 空间索引定位
  int cx = static_cast<int>((pt.x() - grid_origin_.x()) / cell_size_);
  int cy = static_cast<int>((pt.y() - grid_origin_.y()) / cell_size_);
  int cz = static_cast<int>((pt.z() - grid_origin_.z()) / cell_size_);

  // Step 2: 候选多面体列表
  std::vector<int> candidates;

  if (cx >= 0 && cx < grid_dims_.x() &&
      cy >= 0 && cy < grid_dims_.y() &&
      cz >= 0 && cz < grid_dims_.z())
  {
    int cell_idx = cx + cy * grid_dims_.x() + cz * grid_dims_.x() * grid_dims_.y();
    candidates = spatial_cells_[cell_idx];
  }

  // Step 3: 先检查 cell 内的候选
  for (int poly_id : candidates)
  {
    if (pointInPolyhedron(pt, poly_id))
      return poly_id;
  }

  // Step 4: 如果 cell 内未命中，搜索所有多面体
  // （查询点可能在 cell 边界附近的多面体中）
  for (size_t i = 0; i < polyhedra_.size(); ++i)
  {
    // AABB 快速预筛选
    const auto &poly = polyhedra_[i];
    if (pt.x() < poly.bbox_min.x() - kEpsilon ||
        pt.x() > poly.bbox_max.x() + kEpsilon ||
        pt.y() < poly.bbox_min.y() - kEpsilon ||
        pt.y() > poly.bbox_max.y() + kEpsilon ||
        pt.z() < poly.bbox_min.z() - kEpsilon ||
        pt.z() > poly.bbox_max.z() + kEpsilon)
      continue;

    if (pointInPolyhedron(pt, i))
      return static_cast<int>(i);
  }

  // Step 5: 不在任何多面体内
  return -1;
}

// ============================================================
// getNearestPolyId — 返回 center 最近的（盲区回退）
// ============================================================

int SfcMap::getNearestPolyId(const Eigen::Vector3d &pt) const
{
  if (!loaded_ || polyhedra_.empty())
    return -1;

  int nearest = 0;
  double best_dist2 = std::numeric_limits<double>::max();

  for (size_t i = 0; i < polyhedra_.size(); ++i)
  {
    double d2 = (polyhedra_[i].center - pt).squaredNorm();
    if (d2 < best_dist2)
    {
      best_dist2 = d2;
      nearest = static_cast<int>(i);
    }
  }

  return nearest;
}

// ============================================================
// pointInPolyhedron — 半空间测试
// ============================================================

bool SfcMap::pointInPolyhedron(const Eigen::Vector3d &pt, int poly_id) const
{
  const auto &hPoly = polyhedra_[poly_id].hPoly;
  const double x = pt.x();
  const double y = pt.y();
  const double z = pt.z();

  for (int i = 0; i < hPoly.rows(); ++i)
  {
    double d = hPoly(i, 0) * x + hPoly(i, 1) * y + hPoly(i, 2) * z + hPoly(i, 3);
    if (d > kEpsilon)
      return false;
  }
  return true;
}

// ============================================================
// findCorridor — A* 图搜索
// ============================================================

std::vector<int> SfcMap::findCorridor(int start_id, int goal_id) const
{
  if (!loaded_ || start_id < 0 || goal_id < 0 ||
      start_id >= static_cast<int>(polyhedra_.size()) ||
      goal_id >= static_cast<int>(polyhedra_.size()))
    return {};

  if (start_id == goal_id)
    return {start_id};

  const int N = static_cast<int>(polyhedra_.size());
  const Eigen::Vector3d &goal_center = polyhedra_[goal_id].center;

  // A* 状态
  struct Node
  {
    int id;
    double f_score;
    bool operator>(const Node &o) const { return f_score > o.f_score; }
  };

  std::vector<double> g_score(N, std::numeric_limits<double>::max());
  std::vector<int> came_from(N, -1);
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open_set;

  auto heuristic = [&goal_center](int id, const std::vector<SfcPolyhedron> &polys) -> double
  {
    return (polys[id].center - goal_center).norm();
  };

  g_score[start_id] = 0.0;
  open_set.push({start_id, heuristic(start_id, polyhedra_)});

  while (!open_set.empty())
  {
    Node current = open_set.top();
    open_set.pop();

    if (current.id == goal_id)
    {
      // 重建路径
      std::vector<int> corridor;
      int id = goal_id;
      while (id != -1)
      {
        corridor.push_back(id);
        id = came_from[id];
      }
      std::reverse(corridor.begin(), corridor.end());
      return corridor;
    }

    double current_g = g_score[current.id];
    if (current.f_score - heuristic(current.id, polyhedra_) > current_g + 1e-6)
      continue; // 过期节点，跳过

    for (int neighbor : adjacency_[current.id])
    {
      double edge_cost = (polyhedra_[neighbor].center - polyhedra_[current.id].center).norm();
      double tentative_g = current_g + edge_cost;

      if (tentative_g < g_score[neighbor])
      {
        g_score[neighbor] = tentative_g;
        came_from[neighbor] = current.id;
        open_set.push({neighbor, tentative_g + heuristic(neighbor, polyhedra_)});
      }
    }
  }

  // 无路径
  ROS_WARN("[SfcMap] A* no path from %d to %d", start_id, goal_id);
  return {};
}

// ============================================================
// getCorridorConstraints
// ============================================================

std::vector<Eigen::MatrixX4d> SfcMap::getCorridorConstraints(
    const std::vector<int> &corridor_ids) const
{
  std::vector<Eigen::MatrixX4d> result;
  result.reserve(corridor_ids.size());

  for (int id : corridor_ids)
  {
    if (id >= 0 && id < static_cast<int>(polyhedra_.size()))
      result.push_back(polyhedra_[id].hPoly);
  }

  return result;
}

} // namespace ego_planner
