/*
 * sfc_generate - SFC 全局多面体地图预计算工具
 *
 * 输入: 3dgs_inflated.occ (预膨胀体素占据栅格)
 * 输出: scene_sfc.bin
 *
 * 流程:
 *   1. 加载 .occ → VoxelMap
 *   2. dilate(0) → 提取占据体素表面点 (surf)
 *   3. 自由空间放 3D 种子点网格
 *   4. 每个种子点调用 FIRI 膨胀凸多面体
 *   5. 冗余裁剪 (贪心 + articulation point 检查)
 *   6. 覆盖率验证 (随机采样)
 *   7. 构建邻接图 (AABB 预筛选 + geo_utils::overlap 精确检测)
 *   8. 序列化 scene_sfc.bin
 *
 * 用法: ./sfc_generate --occ 3dgs_inflated.occ --output scene_sfc.bin [--seed-step 2.0]
 */

#include <Eigen/Eigen>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "firi.hpp"
#include "geo_utils.hpp"
#include "voxel_map.hpp"

// ============================================================
// 常量
// ============================================================
static constexpr uint32_t kSfcFileVersion = 1;
static constexpr double kFiriEpsilon = 1.0e-6;
static constexpr int kFiriIterations = 4;
static constexpr double kFiriSearchRadius = 7.0;  // FIRI 搜索附近表面点的半径
static constexpr double kCoverageCheckPoints = 5000;
static constexpr double kCoverageTarget = 0.95;
static constexpr int kNeighborSearchRadius = 3;  // 种子点邻域采样 (体素单位，用于多面体融合)

// ============================================================
// 命令行参数
// ============================================================
struct Args {
  std::string occ_file;
  std::string output_file;
  double seed_step = 2.0;
  bool verbose = true;
};

void printUsage(const char *prog) {
  std::cerr << "Usage: " << prog << " --occ FILE --output FILE [--seed-step 2.0]\n"
            << "Options:\n"
            << "  --occ FILE         Input pre-inflated .occ voxel map\n"
            << "  --output FILE      Output scene_sfc.bin\n"
            << "  --seed-step N      Seed point grid step (m), default 2.0\n"
            << "  --quiet            Suppress progress output\n";
}

bool parseArgs(int argc, char **argv, Args &args) {
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--occ" && i + 1 < argc)
      args.occ_file = argv[++i];
    else if (arg == "--output" && i + 1 < argc)
      args.output_file = argv[++i];
    else if (arg == "--seed-step" && i + 1 < argc)
      args.seed_step = std::stod(argv[++i]);
    else if (arg == "--quiet")
      args.verbose = false;
    else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return false;
    }
  }

  if (args.occ_file.empty() || args.output_file.empty()) {
    std::cerr << "Error: --occ and --output are required\n";
    printUsage(argv[0]);
    return false;
  }
  return true;
}

#define LOG(msg)                                                     \
  do {                                                               \
    if (args.verbose) std::cout << "[sfc_gen] " << msg << std::endl; \
  } while (0)

// ============================================================
// .occ 文件加载 (44B header + uint8_t data, C-order)
// ============================================================
bool loadOccFile(const std::string &path, voxel_map::VoxelMap &voxel_map, Eigen::Vector3d &grid_origin,
                 double &grid_resolution, Eigen::Vector3i &dims) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    std::cerr << "Error: Cannot open " << path << std::endl;
    return false;
  }

  // Header: dims[3]i32 + origin[3]f64 + resolution f64 = 44B (little-endian)
  int32_t dims_raw[3];
  double origin_raw[3];
  f.read(reinterpret_cast<char *>(dims_raw), 12);
  f.read(reinterpret_cast<char *>(origin_raw), 24);
  f.read(reinterpret_cast<char *>(&grid_resolution), 8);

  dims = Eigen::Vector3i(dims_raw[0], dims_raw[1], dims_raw[2]);
  grid_origin = Eigen::Vector3d(origin_raw[0], origin_raw[1], origin_raw[2]);

  if (f.fail() || dims(0) <= 0 || dims(1) <= 0 || dims(2) <= 0) {
    std::cerr << "Error: Invalid .occ header" << std::endl;
    return false;
  }

  int total_voxels = dims(0) * dims(1) * dims(2);
  std::vector<uint8_t> occ_data(total_voxels);
  f.read(reinterpret_cast<char *>(occ_data.data()), total_voxels);

  if (f.gcount() < total_voxels) {
    std::cerr << "Error: .occ data too short" << std::endl;
    return false;
  }

  // 构建 VoxelMap (带 margin)
  constexpr int margin_voxels = 2;
  Eigen::Vector3d map_origin = grid_origin - Eigen::Vector3d::Constant(margin_voxels * grid_resolution);
  Eigen::Vector3i map_size = dims + Eigen::Vector3i::Constant(2 * margin_voxels);

  voxel_map = voxel_map::VoxelMap(map_size, map_origin, grid_resolution);

  int ny_nz = dims(1) * dims(2);
  int nz = dims(2);
  int occupied_count = 0;
  for (int x = 0; x < dims(0); x++) {
    for (int y = 0; y < dims(1); y++) {
      for (int z = 0; z < dims(2); z++) {
        if (occ_data[x * ny_nz + y * nz + z]) {
          Eigen::Vector3d pos = grid_origin + Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5) * grid_resolution;
          voxel_map.setOccupied(pos);
          occupied_count++;
        }
      }
    }
  }

  // dilate(0): 预膨胀地图不扩张，只提取表面
  voxel_map.dilate(0);

  return true;
}

// ============================================================
// 简单空间网格 (加速最近邻查询)
// ============================================================
class SpatialGrid {
 public:
  SpatialGrid(const std::vector<Eigen::Vector3d> &points, double cell_size, const Eigen::Vector3d &origin,
              const Eigen::Vector3i &dims)
      : cell_size_(cell_size), origin_(origin), dims_(dims) {
    cells_.resize(dims_(0) * dims_(1) * dims_(2));
    for (size_t i = 0; i < points.size(); ++i) {
      int idx = pointToCell(points[i]);
      if (idx >= 0 && idx < static_cast<int>(cells_.size())) cells_[idx].push_back(i);
    }
    points_ = &points;
  }

  void queryRadius(const Eigen::Vector3d &center, double radius, std::vector<const Eigen::Vector3d *> &result) const {
    result.clear();
    int r = std::ceil(radius / cell_size_);
    int cx = static_cast<int>((center.x() - origin_.x()) / cell_size_);
    int cy = static_cast<int>((center.y() - origin_.y()) / cell_size_);
    int cz = static_cast<int>((center.z() - origin_.z()) / cell_size_);

    double r2 = radius * radius;

    for (int dx = -r; dx <= r; ++dx) {
      for (int dy = -r; dy <= r; ++dy) {
        for (int dz = -r; dz <= r; ++dz) {
          int ix = cx + dx, iy = cy + dy, iz = cz + dz;
          if (ix < 0 || iy < 0 || iz < 0 || ix >= dims_(0) || iy >= dims_(1) || iz >= dims_(2)) continue;
          int cell_idx = ix + iy * dims_(0) + iz * dims_(0) * dims_(1);
          for (int pi : cells_[cell_idx]) {
            if (((*points_)[pi] - center).squaredNorm() <= r2) result.push_back(&(*points_)[pi]);
          }
        }
      }
    }
  }

 private:
  int pointToCell(const Eigen::Vector3d &p) const {
    int ix = static_cast<int>((p.x() - origin_.x()) / cell_size_);
    int iy = static_cast<int>((p.y() - origin_.y()) / cell_size_);
    int iz = static_cast<int>((p.z() - origin_.z()) / cell_size_);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= dims_(0) || iy >= dims_(1) || iz >= dims_(2)) return -1;
    return ix + iy * dims_(0) + iz * dims_(0) * dims_(1);
  }

  double cell_size_;
  Eigen::Vector3d origin_;
  Eigen::Vector3i dims_;
  std::vector<std::vector<int>> cells_;
  const std::vector<Eigen::Vector3d> *points_;
};

// ============================================================
// 构建场景 bounding box 约束矩阵 (6×4)
// ============================================================
Eigen::MatrixX4d buildBoundingBox(const Eigen::Vector3d &min, const Eigen::Vector3d &max) {
  Eigen::MatrixX4d bd(6, 4);
  // 每行 [a,b,c,d] 表示 a*x+b*y+c*z+d <= 0
  // -x <= -min.x  → [-1, 0, 0,  min.x]
  bd.row(0) << -1, 0, 0, min.x();
  //  x <=  max.x  → [ 1, 0, 0, -max.x]
  bd.row(1) << 1, 0, 0, -max.x();
  // -y <= -min.y  → [0, -1, 0,  min.y]
  bd.row(2) << 0, -1, 0, min.y();
  //  y <=  max.y  → [0,  1, 0, -max.y]
  bd.row(3) << 0, 1, 0, -max.y();
  // -z <= -min.z  → [0, 0, -1,  min.z]
  bd.row(4) << 0, 0, -1, min.z();
  //  z <=  max.z  → [0, 0,  1, -max.z]
  bd.row(5) << 0, 0, 1, -max.z();
  return bd;
}

// ============================================================
// 多面体 AABB 计算
// ============================================================
void computePolyAABB(const Eigen::MatrixX4d &hPoly, Eigen::Vector3d &bb_min, Eigen::Vector3d &bb_max) {
  // 用顶点枚举近似 AABB
  // 多面体顶点由 geo_utils::enumerateVertices 计算，这里用各半空间 AABB 的交集
  bb_min = Eigen::Vector3d(-1e10, -1e10, -1e10);
  bb_max = Eigen::Vector3d(1e10, 1e10, 1e10);

  for (int i = 0; i < hPoly.rows(); ++i) {
    Eigen::Vector3d n = hPoly.row(i).head<3>();
    double d = hPoly(i, 3);
    double n_len = n.norm();
    if (n_len < 1e-12) continue;
    n /= n_len;
    d /= n_len;

    // 半空间 n·x + d <= 0 → n·x <= -d
    // AABB 约束: 对每个轴求最紧约束
    for (int axis = 0; axis < 3; ++axis) {
      if (std::abs(n(axis)) < 1e-9) continue;
      double bound = -d / n(axis);
      if (n(axis) > 0)
        bb_max(axis) = std::min(bb_max(axis), bound);
      else
        bb_min(axis) = std::max(bb_min(axis), bound);
    }
  }
}

// ============================================================
// 点是否在多面体内 (用于覆盖率检查)
// ============================================================
bool pointInPolyhedron(const Eigen::Vector3d &pt, const Eigen::MatrixX4d &hPoly, double eps = 1e-9) {
  for (int i = 0; i < hPoly.rows(); ++i) {
    double d = hPoly(i, 0) * pt.x() + hPoly(i, 1) * pt.y() + hPoly(i, 2) * pt.z() + hPoly(i, 3);
    if (d > eps) return false;
  }
  return true;
}

// ============================================================
// AABB 相交检测
// ============================================================
bool aabbOverlap(const Eigen::Vector3d &a_min, const Eigen::Vector3d &a_max, const Eigen::Vector3d &b_min,
                 const Eigen::Vector3d &b_max) {
  return (a_min.x() < b_max.x() && a_max.x() > b_min.x()) && (a_min.y() < b_max.y() && a_max.y() > b_min.y()) &&
         (a_min.z() < b_max.z() && a_max.z() > b_min.z());
}

// ============================================================
// 冗余裁剪: articulation point 检查
// 移除 poly_id 后，检查其邻居子图是否仍然连通
// ============================================================
bool isArticulationPoint(int poly_id, const std::vector<std::vector<int>> &adjacency,
                         const std::unordered_set<int> &active) {
  std::vector<int> neighbors;
  for (int nb : adjacency[poly_id]) {
    if (active.count(nb) && nb != poly_id) neighbors.push_back(nb);
  }

  if (neighbors.size() <= 1) return false;  // 0-1 个邻居，移除不影响连通性

  // BFS 检查 neighbors 在无 poly_id 时是否仍连通
  std::unordered_set<int> visited;
  std::queue<int> q;
  q.push(neighbors[0]);
  visited.insert(neighbors[0]);

  while (!q.empty()) {
    int cur = q.front();
    q.pop();
    for (int nb : adjacency[cur]) {
      if (nb == poly_id) continue;
      if (!active.count(nb)) continue;
      if (visited.count(nb)) continue;
      visited.insert(nb);
      q.push(nb);
    }
  }

  // 如果所有邻居都被访问了 → 连通 → 不是 articulation point
  return visited.size() < neighbors.size();
}

// ============================================================
// 多面体冗余裁剪
// ============================================================
void pruneRedundant(std::vector<Eigen::MatrixX4d> &hPolys, std::vector<Eigen::Vector3d> &centers,
                    std::vector<Eigen::Vector3d> &bb_mins, std::vector<Eigen::Vector3d> &bb_maxs,
                    std::vector<std::vector<int>> &adjacency) {
  int N = static_cast<int>(hPolys.size());

  // 按体积降序排列 (用 AABB 体积近似)
  std::vector<int> order(N);
  for (int i = 0; i < N; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    Eigen::Vector3d sa = bb_maxs[a] - bb_mins[a];
    Eigen::Vector3d sb = bb_maxs[b] - bb_mins[b];
    return sa.prod() > sb.prod();
  });

  std::unordered_set<int> active;
  for (int i = 0; i < N; ++i) active.insert(i);

  int removed = 0;
  for (int i : order) {
    if (active.size() <= 2) break;  // 至少保留 2 个

    if (isArticulationPoint(i, adjacency, active)) continue;  // 移除会破坏连通性，保留

    active.erase(i);
    removed++;
  }

  if (removed > 0) {
    // 重新索引
    std::vector<Eigen::MatrixX4d> new_hPolys;
    std::vector<Eigen::Vector3d> new_centers, new_bb_mins, new_bb_maxs;
    std::vector<int> old_to_new(N, -1);

    for (int i = 0; i < N; ++i) {
      if (!active.count(i)) continue;
      old_to_new[i] = static_cast<int>(new_hPolys.size());
      new_hPolys.push_back(hPolys[i]);
      new_centers.push_back(centers[i]);
      new_bb_mins.push_back(bb_mins[i]);
      new_bb_maxs.push_back(bb_maxs[i]);
    }

    // 重建邻接表
    std::vector<std::vector<int>> new_adj(new_hPolys.size());
    for (int i = 0; i < N; ++i) {
      if (!active.count(i)) continue;
      int ni = old_to_new[i];
      for (int nb : adjacency[i]) {
        if (!active.count(nb)) continue;
        new_adj[ni].push_back(old_to_new[nb]);
      }
    }

    hPolys = std::move(new_hPolys);
    centers = std::move(new_centers);
    bb_mins = std::move(new_bb_mins);
    bb_maxs = std::move(new_bb_maxs);
    adjacency = std::move(new_adj);
  }
}

// ============================================================
// 二进制序列化 scene_sfc.bin
// ============================================================
bool serializeSfcFile(const std::string &path, const std::vector<Eigen::MatrixX4d> &hPolys,
                      const std::vector<Eigen::Vector3d> &centers, const std::vector<Eigen::Vector3d> &bb_mins,
                      const std::vector<Eigen::Vector3d> &bb_maxs, const std::vector<std::vector<int>> &adjacency,
                      const Eigen::Vector3d &scene_bb_min, const Eigen::Vector3d &scene_bb_max, double occ_resolution,
                      double cell_size, const Eigen::Vector3i &grid_dims, const Eigen::Vector3d &grid_origin,
                      const std::vector<std::vector<int>> &spatial_cells) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) {
    std::cerr << "Error: Cannot write " << path << std::endl;
    return false;
  }

  auto writeU32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char *>(&v), 4); };
  auto writeF64 = [&](double v) { ofs.write(reinterpret_cast<const char *>(&v), 8); };
  auto writeF64Vec = [&](const double *p, size_t n) { ofs.write(reinterpret_cast<const char *>(p), n * 8); };
  auto writeU32Vec = [&](const uint32_t *p, size_t n) { ofs.write(reinterpret_cast<const char *>(p), n * 4); };

  uint32_t num_polyhedra = static_cast<uint32_t>(hPolys.size());

  // --- header ---
  writeU32(kSfcFileVersion);
  writeU32(num_polyhedra);
  writeF64Vec(scene_bb_min.data(), 3);
  writeF64Vec(scene_bb_max.data(), 3);
  writeF64(occ_resolution);

  // --- polyhedra ---
  for (uint32_t i = 0; i < num_polyhedra; ++i) {
    uint32_t np = static_cast<uint32_t>(hPolys[i].rows());
    writeU32(np);
    for (uint32_t r = 0; r < np; ++r) {
      double row[4] = {hPolys[i](r, 0), hPolys[i](r, 1), hPolys[i](r, 2), hPolys[i](r, 3)};
      writeF64Vec(row, 4);
    }
    writeF64Vec(centers[i].data(), 3);
    writeF64Vec(bb_mins[i].data(), 3);
    writeF64Vec(bb_maxs[i].data(), 3);
  }

  // --- spatial_index ---
  uint32_t gd[3] = {static_cast<uint32_t>(grid_dims.x()), static_cast<uint32_t>(grid_dims.y()),
                    static_cast<uint32_t>(grid_dims.z())};
  writeU32Vec(gd, 3);
  writeF64(cell_size);
  writeF64Vec(grid_origin.data(), 3);
  uint32_t nc = static_cast<uint32_t>(spatial_cells.size());
  for (uint32_t c = 0; c < nc; ++c) {
    uint32_t npc = static_cast<uint32_t>(spatial_cells[c].size());
    writeU32(npc);
    if (npc > 0) {
      std::vector<uint32_t> ids(spatial_cells[c].begin(), spatial_cells[c].end());
      writeU32Vec(ids.data(), npc);
    }
  }

  // --- adjacency ---
  uint32_t num_edges = 0;
  for (const auto &neighbors : adjacency) num_edges += static_cast<uint32_t>(neighbors.size());
  num_edges /= 2;
  writeU32(num_edges);

  for (size_t i = 0; i < adjacency.size(); ++i) {
    for (int nb : adjacency[i]) {
      if (static_cast<size_t>(nb) > i)  // 每条边只写一次
      {
        uint32_t edge[2] = {static_cast<uint32_t>(i), static_cast<uint32_t>(nb)};
        writeU32Vec(edge, 2);
      }
    }
  }

  ofs.close();
  return true;
}

int main(int argc, char **argv) {
  Args args;
  if (!parseArgs(argc, argv, args)) return 1;

  LOG("=== SFC Generator ===");
  LOG("Input:  " + args.occ_file);
  LOG("Output: " + args.output_file);
  LOG("Seed step: " + std::to_string(args.seed_step) + "m");

  // ========== Step 1: 加载 .occ → VoxelMap ==========
  voxel_map::VoxelMap voxel_map;
  Eigen::Vector3d grid_origin;
  double grid_resolution;
  Eigen::Vector3i dims;

  if (!loadOccFile(args.occ_file, voxel_map, grid_origin, grid_resolution, dims)) {
    std::cerr << "Failed to load .occ file" << std::endl;
    return 1;
  }
  LOG("Loaded " + std::to_string(dims(0)) + "x" + std::to_string(dims(1)) + "x" + std::to_string(dims(2)) +
      " voxels, res=" + std::to_string(grid_resolution) + "m");

  // ========== Step 2: 提取表面点 → 空间网格 ==========
  std::vector<Eigen::Vector3d> surf_points;
  voxel_map.getSurf(surf_points);
  LOG("Surface points: " + std::to_string(surf_points.size()));

  // 场景 bounding box
  Eigen::Vector3d scene_bb_min = grid_origin;
  Eigen::Vector3d scene_bb_max = grid_origin + dims.cast<double>() * grid_resolution;

  // 构建空间网格用于 FIRI 表面点查询
  Eigen::Vector3i sgrid_dims(std::max(1, static_cast<int>((scene_bb_max.x() - scene_bb_min.x()) / kFiriSearchRadius)),
                             std::max(1, static_cast<int>((scene_bb_max.y() - scene_bb_min.y()) / kFiriSearchRadius)),
                             std::max(1, static_cast<int>((scene_bb_max.z() - scene_bb_min.z()) / kFiriSearchRadius)));
  SpatialGrid sgrid(surf_points, kFiriSearchRadius, scene_bb_min, sgrid_dims);

  // ========== Step 3: 放置种子点 ==========
  const Eigen::MatrixX4d bd = buildBoundingBox(scene_bb_min, scene_bb_max);

  std::vector<Eigen::Vector3d> seeds;
  int rejected = 0;
  for (double x = scene_bb_min.x() + args.seed_step * 0.5; x < scene_bb_max.x(); x += args.seed_step) {
    for (double y = scene_bb_min.y() + args.seed_step * 0.5; y < scene_bb_max.y(); y += args.seed_step) {
      for (double z = scene_bb_min.z() + args.seed_step * 0.5; z < scene_bb_max.z(); z += args.seed_step) {
        Eigen::Vector3d seed(x, y, z);
        // 丢弃占据体素中的种子点
        if (voxel_map.query(seed)) {
          rejected++;
          continue;
        }
        seeds.push_back(seed);
      }
    }
  }
  LOG("Seed points: " + std::to_string(seeds.size()) + " (rejected " + std::to_string(rejected) + " in obstacles)");

  // ========== Step 4: 每种子点 FIRI 膨胀 ==========
  std::vector<Eigen::MatrixX4d> hPolys;
  std::vector<Eigen::Vector3d> centers, bb_mins, bb_maxs;

  for (size_t si = 0; si < seeds.size(); ++si) {
    const Eigen::Vector3d &seed = seeds[si];

    // 查询附近表面点
    std::vector<const Eigen::Vector3d *> nearby_pts;
    sgrid.queryRadius(seed, kFiriSearchRadius, nearby_pts);

    if (nearby_pts.empty()) continue;

    Eigen::Matrix3Xd pc(3, nearby_pts.size());
    for (size_t j = 0; j < nearby_pts.size(); ++j) pc.col(j) = *nearby_pts[j];

    Eigen::Vector3d a = seed;
    Eigen::Vector3d b = seed + Eigen::Vector3d(0.01, 0, 0);  // 微小偏移防除零

    Eigen::MatrixX4d hPoly;
    if (firi::firi(bd, pc, a, b, hPoly, kFiriIterations, kFiriEpsilon)) {
      if (hPoly.rows() < 4) continue;  // 无效多面体（至少需要 4 个面构成四面体）

      hPolys.push_back(hPoly);
      centers.push_back(seed);

      Eigen::Vector3d bb_min, bb_max;
      computePolyAABB(hPoly, bb_min, bb_max);
      bb_mins.push_back(bb_min);
      bb_maxs.push_back(bb_max);
    }

    if (args.verbose && (si + 1) % 50 == 0)
      LOG("FIRI: " + std::to_string(si + 1) + "/" + std::to_string(seeds.size()) + " (" +
          std::to_string(hPolys.size()) + " valid)");
  }
  LOG("Generated " + std::to_string(hPolys.size()) + " polyhedra");

  if (hPolys.empty()) {
    std::cerr << "Error: No valid polyhedra generated" << std::endl;
    return 1;
  }

  // ========== Step 5: 冗余裁剪 ==========
  // 先构建粗邻接图（AABB 预筛选）
  int N = static_cast<int>(hPolys.size());
  std::vector<std::vector<int>> adjacency(N);
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      if (aabbOverlap(bb_mins[i], bb_maxs[i], bb_mins[j], bb_maxs[j])) {
        // narrow-phase (较耗时，这里仅用 AABB 即可满足裁剪需求)
        adjacency[i].push_back(j);
        adjacency[j].push_back(i);
      }
    }
  }

  int before_prune = static_cast<int>(hPolys.size());
  pruneRedundant(hPolys, centers, bb_mins, bb_maxs, adjacency);
  LOG("Pruned: " + std::to_string(before_prune) + " → " + std::to_string(hPolys.size()) + " polyhedra");

  // ========== Step 6: 覆盖率验证 ==========
  {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist_x(scene_bb_min.x(), scene_bb_max.x());
    std::uniform_real_distribution<double> dist_y(scene_bb_min.y(), scene_bb_max.y());
    std::uniform_real_distribution<double> dist_z(scene_bb_min.z(), scene_bb_max.z());

    int covered = 0;
    int free_samples = 0;
    for (int k = 0; k < static_cast<int>(kCoverageCheckPoints); ++k) {
      Eigen::Vector3d pt(dist_x(rng), dist_y(rng), dist_z(rng));
      if (voxel_map.query(pt)) continue;  // 跳过占据空间
      free_samples++;

      for (const auto &hp : hPolys) {
        if (pointInPolyhedron(pt, hp)) {
          covered++;
          break;
        }
      }
    }

    double coverage = free_samples > 0 ? (double)covered / free_samples : 0.0;
    LOG("Coverage: " + std::to_string(covered) + "/" + std::to_string(free_samples) + " = " +
        std::to_string(coverage * 100) + "%");

    if (coverage < kCoverageTarget) {
      std::cerr << "Warning: Coverage " << (coverage * 100) << "% < " << (kCoverageTarget * 100)
                << "% target. Consider reducing --seed-step." << std::endl;
    }
  }

  // ========== Step 7: 精确邻接图 (AABB 预筛选 + geo_utils::overlap) ==========
  N = static_cast<int>(hPolys.size());
  adjacency.assign(N, std::vector<int>());
  int aabb_hits = 0;

  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      if (!aabbOverlap(bb_mins[i], bb_maxs[i], bb_mins[j], bb_maxs[j])) continue;
      aabb_hits++;

      if (geo_utils::overlap(hPolys[i], hPolys[j], 0.01)) {
        adjacency[i].push_back(j);
        adjacency[j].push_back(i);
      }
    }
  }
  LOG("Adjacency: " + std::to_string(aabb_hits) + " AABB hits → edges built");

  // ========== Step 8: 构建空间索引 ==========
  double cell_size = args.seed_step * 1.5;
  Eigen::Vector3i cgrid_dims(std::max(1, (int)std::ceil((scene_bb_max.x() - scene_bb_min.x()) / cell_size)),
                             std::max(1, (int)std::ceil((scene_bb_max.y() - scene_bb_min.y()) / cell_size)),
                             std::max(1, (int)std::ceil((scene_bb_max.z() - scene_bb_min.z()) / cell_size)));
  std::vector<std::vector<int>> spatial_cells(cgrid_dims.x() * cgrid_dims.y() * cgrid_dims.z());

  for (int i = 0; i < N; ++i) {
    int cx_min = std::max(0, (int)((bb_mins[i].x() - scene_bb_min.x()) / cell_size));
    int cy_min = std::max(0, (int)((bb_mins[i].y() - scene_bb_min.y()) / cell_size));
    int cz_min = std::max(0, (int)((bb_mins[i].z() - scene_bb_min.z()) / cell_size));
    int cx_max = std::min(cgrid_dims.x() - 1, (int)((bb_maxs[i].x() - scene_bb_min.x()) / cell_size));
    int cy_max = std::min(cgrid_dims.y() - 1, (int)((bb_maxs[i].y() - scene_bb_min.y()) / cell_size));
    int cz_max = std::min(cgrid_dims.z() - 1, (int)((bb_maxs[i].z() - scene_bb_min.z()) / cell_size));

    for (int cx = cx_min; cx <= cx_max; ++cx)
      for (int cy = cy_min; cy <= cy_max; ++cy)
        for (int cz = cz_min; cz <= cz_max; ++cz)
          spatial_cells[cx + cy * cgrid_dims.x() + cz * cgrid_dims.x() * cgrid_dims.y()].push_back(i);
  }

  int populated_cells = 0;
  for (const auto &cell : spatial_cells)
    if (!cell.empty()) populated_cells++;
  LOG("Spatial index: " + std::to_string(populated_cells) + "/" + std::to_string(spatial_cells.size()) + " cells");

  // ========== Step 9: 序列化 ==========
  if (!serializeSfcFile(args.output_file, hPolys, centers, bb_mins, bb_maxs, adjacency, scene_bb_min, scene_bb_max,
                        grid_resolution, cell_size, cgrid_dims, scene_bb_min, spatial_cells)) {
    std::cerr << "Failed to serialize" << std::endl;
    return 1;
  }

  LOG("Done! Output: " + args.output_file + " (" + std::to_string(hPolys.size()) + " polyhedra)");
  return 0;
}
