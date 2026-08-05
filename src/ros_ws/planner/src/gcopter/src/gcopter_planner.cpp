#include "gcopter_planner.h"

namespace gcopter {

bool GcopterPlanner::loadOccupancyGrid(const std::string &occ_file) {
  std::ifstream f(occ_file, std::ios::binary);
  if (!f.is_open()) {
    ROS_ERROR("Failed to open %s", occ_file.c_str());
    return false;
  }

  int32_t dims_raw[3];
  double origin_raw[3];
  double grid_resolution;
  f.read(reinterpret_cast<char *>(dims_raw), 12);
  f.read(reinterpret_cast<char *>(origin_raw), 24);
  f.read(reinterpret_cast<char *>(&grid_resolution), 8);

  Eigen::Vector3i dims(dims_raw[0], dims_raw[1], dims_raw[2]);
  Eigen::Vector3d grid_origin(origin_raw[0], origin_raw[1], origin_raw[2]);

  if (f.fail() || dims(0) <= 0 || dims(1) <= 0 || dims(2) <= 0) {
    ROS_ERROR("Invalid .occ header in %s", occ_file.c_str());
    return false;
  }

  int total_voxels = dims(0) * dims(1) * dims(2);
  std::vector<uint8_t> occ_data(total_voxels);
  f.read(reinterpret_cast<char *>(occ_data.data()), total_voxels);

  if (f.gcount() < total_voxels) {
    ROS_ERROR("Grid file too short: expected %d bytes, got %ld", total_voxels, f.gcount());
    return false;
  }

  ROS_INFO("Loaded occupancy grid: %dx%dx%d, res=%.2fm, origin=(%.2f,%.2f,%.2f)", dims(0), dims(1), dims(2),
           grid_resolution, grid_origin(0), grid_origin(1), grid_origin(2));

  constexpr int margin_voxels = 2;
  Eigen::Vector3d map_origin = grid_origin - Eigen::Vector3d::Constant(margin_voxels * grid_resolution);
  Eigen::Vector3i map_size = dims + Eigen::Vector3i::Constant(2 * margin_voxels);

  voxel_map_ = voxel_map::VoxelMap(map_size, map_origin, grid_resolution);

  int ny_nz = dims(1) * dims(2);
  int nz = dims(2);
  int occupied_count = 0;
  std::vector<float> vis_data;
  constexpr double vis_max_z = 2.0;

  for (int x = 0; x < dims(0); x++) {
    for (int y = 0; y < dims(1); y++) {
      for (int z = 0; z < dims(2); z++) {
        if (occ_data[x * ny_nz + y * nz + z]) {
          Eigen::Vector3d pos = grid_origin + Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5) * grid_resolution;
          voxel_map_.setOccupied(pos);
          occupied_count++;

          if (pos(2) < vis_max_z) {
            vis_data.push_back(static_cast<float>(pos(0)));
            vis_data.push_back(static_cast<float>(pos(1)));
            vis_data.push_back(static_cast<float>(pos(2)));
          }
        }
      }
    }
  }

  voxel_map_.dilate(std::ceil(config_.inflateRadius / grid_resolution));

  map_initialized_ = true;
  ROS_INFO("VoxelMap ready: %dx%dx%d, origin=(%.2f,%.2f,%.2f), %d occupied voxels", map_size(0), map_size(1),
           map_size(2), map_origin(0), map_origin(1), map_origin(2), occupied_count);

  std::vector<float> vis_data_inf;
  {
    const Eigen::Vector3i ms = voxel_map_.getSize();
    const Eigen::Vector3d morigin = voxel_map_.getOrigin();
    const double mscale = voxel_map_.getScale();
    const std::vector<uint8_t> &vox = voxel_map_.getVoxels();
    const int sy = ms(0);
    const int sz = ms(0) * ms(1);
    for (int z = 0; z < ms(2); z++) {
      const double wz = morigin(2) + (z + 0.5) * mscale;
      if (wz >= vis_max_z) continue;
      for (int y = 0; y < ms(1); y++) {
        for (int x = 0; x < ms(0); x++) {
          if (vox[x + y * sy + z * sz] != voxel_map::Unoccupied) {
            vis_data_inf.push_back(static_cast<float>(morigin(0) + (x + 0.5) * mscale));
            vis_data_inf.push_back(static_cast<float>(morigin(1) + (y + 0.5) * mscale));
            vis_data_inf.push_back(static_cast<float>(wz));
          }
        }
      }
    }
  }

  publishVoxelVis(grid_vis_pub_, vis_data, "/gcopter/voxel_map_vis", vis_max_z);
  publishVoxelVis(grid_inflate_vis_pub_, vis_data_inf, "/gcopter/voxel_map_inflated_vis", vis_max_z);

  return true;
}

void GcopterPlanner::publishVoxelVis(ros::Publisher &pub, const std::vector<float> &vis_data, const char *topic_name,
                                     double vis_max_z) {
  sensor_msgs::PointCloud2 vis_msg;
  vis_msg.header.frame_id = "world";
  vis_msg.header.stamp = ros::Time::now();
  vis_msg.height = 1;
  vis_msg.is_bigendian = false;
  vis_msg.is_dense = true;
  vis_msg.point_step = 12;
  vis_msg.width = vis_data.size() / 3;
  vis_msg.row_step = vis_msg.point_step * vis_msg.width;

  vis_msg.fields.resize(3);
  vis_msg.fields[0].name = "x";
  vis_msg.fields[0].offset = 0;
  vis_msg.fields[0].datatype = sensor_msgs::PointField::FLOAT32;
  vis_msg.fields[0].count = 1;
  vis_msg.fields[1].name = "y";
  vis_msg.fields[1].offset = 4;
  vis_msg.fields[1].datatype = sensor_msgs::PointField::FLOAT32;
  vis_msg.fields[1].count = 1;
  vis_msg.fields[2].name = "z";
  vis_msg.fields[2].offset = 8;
  vis_msg.fields[2].datatype = sensor_msgs::PointField::FLOAT32;
  vis_msg.fields[2].count = 1;

  vis_msg.data.resize(vis_data.size() * sizeof(float));
  std::memcpy(vis_msg.data.data(), vis_data.data(), vis_msg.data.size());
  pub.publish(vis_msg);
  ROS_INFO("Published %zu points to %s (z < %.1fm)", vis_data.size() / 3, topic_name, vis_max_z);
}

bool GcopterPlanner::planOnce(const Eigen::Vector3d &start, const Eigen::Vector3d &goal) {
  // --- A* path search ---
  std::vector<Eigen::Vector3d> route;
  sfc_gen::planPathAStar<voxel_map::VoxelMap>(start, goal, voxel_map_.getOrigin(), voxel_map_.getCorner(), &voxel_map_,
                                              0.0, route);

  if (route.size() < 2) {
    ROS_WARN("A* failed to find a path");
    return false;
  }

  // --- SFC ---
  std::vector<Eigen::Vector3d> surfPts;
  voxel_map_.getSurf(surfPts);

  std::vector<Eigen::MatrixX4d> hPolys;
  sfc_gen::convexCover(route, surfPts, voxel_map_.getOrigin(), voxel_map_.getCorner(), 7.0, 3.0, hPolys);
  sfc_gen::shortCut(hPolys);

  if (hPolys.empty()) {
    ROS_WARN("SFC generation failed");
    return false;
  }

  // --- Setup (no waypoints, SFC active) ---
  Eigen::Matrix3d iniState, finState;
  iniState << start, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
  finState << goal, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

  Eigen::VectorXd magnitudeBounds(3);
  magnitudeBounds(0) = config_.maxVelMag;
  magnitudeBounds(1) = config_.maxBdrMag;
  magnitudeBounds(2) = 120.0;

  Eigen::VectorXd penaltyWeights(3);
  penaltyWeights(0) = config_.chiVec[1];
  penaltyWeights(1) = config_.chiVec[2];
  penaltyWeights(2) = config_.chiVec[4] * 0.1;

  const double weightPos = config_.chiVec[0];

  traj_.clear();
  yaw_traj_.clear();

  Eigen::Matrix3Xd emptyWpt;
  if (!waypt_optimizer_.setup(config_.weightT, iniState, finState, emptyWpt, config_.smoothingEps,
                              config_.integralIntervs, magnitudeBounds, penaltyWeights, hPolys, weightPos)) {
    ROS_WARN("planOnce: setup failed");
    return false;
  }

  if (std::isinf(waypt_optimizer_.optimize(traj_, config_.relCostTol))) {
    ROS_WARN("planOnce: optimization failed");
    traj_.clear();
    return false;
  }

  // --- Yaw: linear interpolation ---
  {
    double yaw_start = current_yaw_;
    double yaw_end = has_target_yaw_ ? target_yaw_ : current_yaw_;
    double dyaw = yaw_end - yaw_start;
    while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
    while (dyaw < -M_PI) dyaw += 2.0 * M_PI;

    double dur = traj_.getTotalDuration();
    minco::MINCO_S3NU yaw_minco;
    Eigen::Matrix3d yawHead = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d yawTail = Eigen::Matrix3d::Zero();
    yawHead(0, 0) = yaw_start;
    yawTail(0, 0) = yaw_end;
    yaw_minco.setConditions(yawHead, yawTail, 2);

    Eigen::Matrix3Xd yaw_pts(3, 1);
    yaw_pts.setZero();
    yaw_pts(0, 0) = yaw_start + dyaw * 0.5;
    Eigen::VectorXd yaw_times(2);
    yaw_times(0) = dur * 0.5;
    yaw_times(1) = dur * 0.5;
    yaw_minco.setParameters(yaw_pts, yaw_times);
    yaw_minco.getTrajectory(yaw_traj_);
  }

  ROS_INFO("planOnce: %d pieces, %.2fs", traj_.getPieceNum(), traj_.getTotalDuration());
  return traj_.getPieceNum() > 0;
}

bool GcopterPlanner::planOnceWaypt(const Eigen::Vector3d &start, const std::vector<Eigen::Vector3d> &waypoints) {
  const int M = static_cast<int>(waypoints.size());
  if (M < 1) {
    ROS_WARN("planOnceWaypt: empty waypoints");
    return false;
  }

  // Build waypoint matrix [3 x M]
  Eigen::Matrix3Xd wptMat(3, M);
  for (int i = 0; i < M; i++) {
    wptMat.col(i) = waypoints[i];
  }

  // Boundary conditions: start and last waypoint with vel=acc=0
  Eigen::Matrix3d iniState, finState;
  iniState << start, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
  finState << waypoints.back(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

  // Kinematic bounds (same as GCOPTER config)
  Eigen::VectorXd magnitudeBounds(3);
  magnitudeBounds(0) = config_.maxVelMag;
  magnitudeBounds(1) = config_.maxBdrMag;
  magnitudeBounds(2) = 120.0;  // jerk bound

  // Penalty weights (vel / acc / jerk)
  Eigen::VectorXd penaltyWeights(3);
  penaltyWeights(0) = config_.chiVec[1];        // vel
  penaltyWeights(1) = config_.chiVec[2];        // acc (omg proxy)
  penaltyWeights(2) = config_.chiVec[4] * 0.1;  // jerk (scaled down)

  // --- SFC: straight-line route through all waypoints ---
  std::vector<Eigen::Vector3d> route;
  route.reserve(M + 1);
  route.push_back(start);
  for (int i = 0; i < M; i++) {
    route.push_back(waypoints[i]);
  }

  std::vector<Eigen::Vector3d> surfPts;
  voxel_map_.getSurf(surfPts);

  std::vector<Eigen::MatrixX4d> hPolys;
  sfc_gen::convexCover(route, surfPts, voxel_map_.getOrigin(), voxel_map_.getCorner(), 7.0, 3.0, hPolys);
  sfc_gen::shortCut(hPolys);

  double weightPos = hPolys.empty() ? 0.0 : config_.chiVec[0] * 0.5;

  traj_.clear();
  yaw_traj_.clear();

  if (!waypt_optimizer_.setup(config_.weightT, iniState, finState, wptMat, config_.smoothingEps,
                              config_.integralIntervs, magnitudeBounds, penaltyWeights, hPolys, weightPos)) {
    ROS_WARN("planOnceWaypt: setup failed");
    return false;
  }

  if (std::isinf(waypt_optimizer_.optimize(traj_, config_.relCostTol))) {
    ROS_WARN("planOnceWaypt: optimization failed");
    traj_.clear();
    return false;
  }

  // Simple yaw: linear interpolation from current to target
  {
    double yaw_start = current_yaw_;
    double yaw_end = has_target_yaw_ ? target_yaw_ : current_yaw_;
    double dyaw = yaw_end - yaw_start;
    while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
    while (dyaw < -M_PI) dyaw += 2.0 * M_PI;

    double dur = traj_.getTotalDuration();
    // Build a 2-piece MINCO yaw trajectory
    minco::MINCO_S3NU yaw_minco;
    Eigen::Matrix3d yawHead = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d yawTail = Eigen::Matrix3d::Zero();
    yawHead(0, 0) = yaw_start;
    yawTail(0, 0) = yaw_end;
    yaw_minco.setConditions(yawHead, yawTail, 2);

    Eigen::Matrix3Xd yaw_pts(3, 1);
    yaw_pts.setZero();
    yaw_pts(0, 0) = yaw_start + dyaw * 0.5;
    Eigen::VectorXd yaw_times(2);
    yaw_times(0) = dur * 0.5;
    yaw_times(1) = dur * 0.5;
    yaw_minco.setParameters(yaw_pts, yaw_times);
    yaw_minco.getTrajectory(yaw_traj_);
  }

  ROS_INFO("planOnceWaypt: %d waypoints, %d pieces, %.2fs, %d iters", M, traj_.getPieceNum(), traj_.getTotalDuration(),
           waypt_optimizer_.iter_num);
  return traj_.getPieceNum() > 0;
}

}  // namespace gcopter
