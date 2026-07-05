#include <geometry_msgs/Point.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <ros/console.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Float64.h>
#include <tf/tf.h>
#include <visualization_msgs/Marker.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gcopter/firi.hpp"
#include "gcopter/flatness.hpp"
#include "gcopter/geo_utils.hpp"
#include "gcopter/gcopter.hpp"
#include "gcopter/sfc_gen.hpp"
#include "gcopter/trajectory.hpp"
#include "gcopter/voxel_map.hpp"

// ============================================================
//  GcopterPlanner — 集成 GCOPTER 全局规划 + FSM + 轨迹执行 + 偏航控制
//
//  与采集管线的接口兼容：
//   订阅: /uav_actions                 ← pub_goal.py
//         /drone_0_visual_slam/odom    ← SO3 simulator
//         /planning/yaw_cmd (Float64)  ← pub_yaw.py
//   发布: /planning/pos_cmd (PositionCommand) → SO3 controller
//         /traj_done      (Bool)   → pub_goal.py
//         /goal_abandoned (Bool)   → pub_goal.py
//         /gcopter/voxel_map_vis  (PointCloud2, latched) → RViz
//
//  占据栅格: 从 .occ 稠密占据栅格加载并发布可视化
//            (.occ 由 voxel_octree.py 从 splat-transform 八叉树生成)
// ============================================================

namespace {

struct Config {
  std::string goalTopic;
  std::string odomTopic;
  double dilateRadius;
  double timeoutRRT;
  double maxVelMag;
  double maxBdrMag;
  double maxTiltAngle;
  double minThrust;
  double maxThrust;
  double vehicleMass;
  double gravAcc;
  double horizDrag;
  double vertDrag;
  double parasDrag;
  double speedEps;
  double weightT;
  double yawAlignWeight;
  std::vector<double> chiVec;
  double smoothingEps;
  int integralIntervs;
  double relCostTol;
  double initX;
  double initY;
  double initZ;

  explicit Config(const ros::NodeHandle &nh_priv) {
    nh_priv.param<std::string>("GoalTopic", goalTopic, "/uav_actions");
    nh_priv.param<std::string>("OdomTopic", odomTopic, "/drone_0_visual_slam/odom");
    // DilateRadius: 采集流程加载的是预膨胀图, 在 collect_sim.launch 中设为 0 (只提表面不再增长);
    // 独立/原始图用法保留默认 0.3。
    nh_priv.param("DilateRadius", dilateRadius, 0.3);
    nh_priv.param("TimeoutRRT", timeoutRRT, 0.02);
    nh_priv.param("MaxVelMag", maxVelMag, 1.0);
    nh_priv.param("MaxBdrMag", maxBdrMag, 2.1);
    nh_priv.param("MaxTiltAngle", maxTiltAngle, 1.05);
    nh_priv.param("MinThrust", minThrust, 2.0);
    nh_priv.param("MaxThrust", maxThrust, 12.0);
    nh_priv.param("VehicleMass", vehicleMass, 0.98);
    nh_priv.param("GravAcc", gravAcc, 9.8);
    nh_priv.param("HorizDrag", horizDrag, 0.0);
    nh_priv.param("VertDrag", vertDrag, 0.0);
    nh_priv.param("ParasDrag", parasDrag, 0.0);
    nh_priv.param("SpeedEps", speedEps, 0.0001);
    nh_priv.param("WeightT", weightT, 20.0);
    nh_priv.param("YawAlignWeight", yawAlignWeight, 10.0);
    nh_priv.param("SmoothingEps", smoothingEps, 1.0e-2);
    nh_priv.param("IntegralIntervs", integralIntervs, 16);
    nh_priv.param("RelCostTol", relCostTol, 1.0e-5);
    nh_priv.param("InitX", initX, 0.0);
    nh_priv.param("InitY", initY, 0.0);
    nh_priv.param("InitZ", initZ, 1.5);
    nh_priv.getParam("ChiVec", chiVec);
    if (chiVec.size() < 5) {
      chiVec = {1.0e+4, 1.0e+4, 1.0e+4, 1.0e+4, 1.0e+5};
    }
  }
};

class GcopterPlanner {
 public:
  enum State { INIT = 0, WAIT_GOAL, PLAN, EXECUTE };

  explicit GcopterPlanner(const Config &cfg)
      : config_(cfg), state_(INIT), map_initialized_(false), has_odom_(false), exec_t_start_(0.0) {}

  void init(ros::NodeHandle &nh) {
    nh_ = nh;

    // 提前创建栅格可视化发布器 (loadOccupancyGrid 内会用到): 原始占据 + 膨胀占据
    grid_vis_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/gcopter/voxel_map_vis", 1, true);
    grid_inflate_vis_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/gcopter/voxel_map_inflated_vis", 1, true);

    // 从 .occ 稠密占据栅格加载 (由 voxel_octree.py 从 splat-transform 八叉树生成)
    // occ_file 采集流程为预膨胀图 3dgs_inflated.occ; 未膨胀原始图的可视化由独立的
    // pub_occ_map.py 节点实时发布 (见 ros_utils)。
    std::string occ_file;
    nh_.param<std::string>("occ_file", occ_file, "");
    if (!occ_file.empty()) {
      if (loadOccupancyGrid(occ_file)) {
        ROS_INFO("Occupancy grid loaded from %s", occ_file.c_str());
      } else {
        ROS_ERROR("Failed to load occupancy grid from %s", occ_file.c_str());
      }
    } else {
      ROS_WARN("occ_file not set. Occupancy grid will not be loaded.");
    }

    // Subscribers
    goal_sub_ =
        nh_.subscribe(config_.goalTopic, 1, &GcopterPlanner::goalCallback, this, ros::TransportHints().tcpNoDelay());
    odom_sub_ =
        nh_.subscribe(config_.odomTopic, 1, &GcopterPlanner::odomCallback, this, ros::TransportHints().tcpNoDelay());
    yaw_cmd_sub_ = nh_.subscribe("/planning/yaw_cmd", 1, &GcopterPlanner::yawCmdCallback, this,
                                 ros::TransportHints().tcpNoDelay());

    // Publishers
    pos_cmd_pub_ = nh_.advertise<quadrotor_msgs::PositionCommand>("/planning/pos_cmd", 50);
    traj_done_pub_ = nh_.advertise<std_msgs::Bool>("/traj_done", 10);
    goal_abandoned_pub_ = nh_.advertise<std_msgs::Bool>("/goal_abandoned", 10);

    // Visualization publishers
    traj_marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/gcopter/trajectory", 10);
    fov_marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/gcopter/fov", 10);
    goal_marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/gcopter/goal_point", 10);

    // Main loop timer (100 Hz)
    exec_timer_ = nh_.createTimer(ros::Duration(0.01), &GcopterPlanner::execTimerCallback, this);

    // Flatness map
    Eigen::VectorXd pm(6);
    pm(0) = config_.vehicleMass;
    pm(1) = config_.gravAcc;
    pm(2) = config_.horizDrag;
    pm(3) = config_.vertDrag;
    pm(4) = config_.parasDrag;
    pm(5) = config_.speedEps;
    flatmap_.reset(pm(0), pm(1), pm(2), pm(3), pm(4), pm(5));

    ROS_INFO("GCOPTERPlanner initialized. Loading occupancy grid...");
  }

 private:
  // ================================================================
  //  Grid I/O
  // ================================================================

  // 加载 .occ 单文件 (44B header + uint8 数据)。
  // .occ 由 voxel_octree.py 从 splat-transform 八叉树 (.voxel.json/.bin) 生成，
  // gcopter 与 targets_generator 共读同一份 .occ 以保证障碍模型一致。
  bool loadOccupancyGrid(const std::string &occ_file) {
    std::ifstream f(occ_file, std::ios::binary);
    if (!f.is_open()) {
      ROS_ERROR("Failed to open %s", occ_file.c_str());
      return false;
    }

    // 1. 读取 header (小端序): dims[3]i32 + origin[3]f64 + resolution f64 = 44B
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

    // 2. 读取占据数据
    int total_voxels = dims(0) * dims(1) * dims(2);
    std::vector<uint8_t> occ_data(total_voxels);
    f.read(reinterpret_cast<char *>(occ_data.data()), total_voxels);

    if (f.gcount() < total_voxels) {
      ROS_ERROR("Grid file too short: expected %d bytes, got %ld", total_voxels, f.gcount());
      return false;
    }

    ROS_INFO("Loaded occupancy grid: %dx%dx%d, res=%.2fm, origin=(%.2f,%.2f,%.2f)", dims(0), dims(1), dims(2),
             grid_resolution, grid_origin(0), grid_origin(1), grid_origin(2));

    // 3. 构建 VoxelMap
    // 直接沿用 .occ 的 origin 与 resolution 建图, 只按整数个体素外扩 margin (不再把 origin
    // 吸附到"整数格"), 从而与 targets_generator 使用严格相同的体素栅格相位 —— 同一世界点在两者
    // 中落入同一体素, 逐格保证障碍模型一致。
    constexpr int margin_voxels = 2;
    Eigen::Vector3d map_origin = grid_origin - Eigen::Vector3d::Constant(margin_voxels * grid_resolution);
    Eigen::Vector3i map_size = dims + Eigen::Vector3i::Constant(2 * margin_voxels);

    voxel_map_ = voxel_map::VoxelMap(map_size, map_origin, grid_resolution);

    // 4. 标记占用体素 + 收集可视化点 (C-order: index = x*ny*nz + y*nz + z)
    int ny_nz = dims(1) * dims(2);
    int nz = dims(2);
    int occupied_count = 0;
    std::vector<float> vis_data;  // x,y,z float32 for PointCloud2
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

    // 5. 膨胀 + 提取障碍表面 (surf, 供 SFC 走廊生成)
    // 采集流程 DilateRadius=0 → dilate 内部只提取表面、不再增长 (地图已是预膨胀图);
    // DilateRadius>0 时正常膨胀并提取表面。两种情况 surf 都会被填充。
    voxel_map_.dilate(std::ceil(config_.dilateRadius / grid_resolution));

    map_initialized_ = true;
    ROS_INFO("VoxelMap ready: %dx%dx%d, origin=(%.2f,%.2f,%.2f), %d occupied voxels", map_size(0), map_size(1),
             map_size(2), map_origin(0), map_origin(1), map_origin(2), occupied_count);

    // 6. 收集膨胀后栅格的可视化点 (占据 + 膨胀层, 即规划实际使用的地图)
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

    // 7. 发布两张可视化地图 (latched): /gcopter/voxel_map_vis + /gcopter/voxel_map_inflated_vis
    // 采集流程 occ_file 即预膨胀图, 两话题数据相同 (均为膨胀图); 未膨胀原始图的可视化
    // 由独立的 pub_occ_map.py 节点实时发布。
    publishVoxelVis(grid_vis_pub_, vis_data, "/gcopter/voxel_map_vis", vis_max_z);
    publishVoxelVis(grid_inflate_vis_pub_, vis_data_inf, "/gcopter/voxel_map_inflated_vis", vis_max_z);

    return true;
  }

  // 将 x,y,z float 序列打包为 PointCloud2 并 latched 发布
  void publishVoxelVis(ros::Publisher &pub, const std::vector<float> &vis_data, const char *topic_name,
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

  // ================================================================
  //  ROS Callbacks
  // ================================================================

  void goalCallback(const geometry_msgs::PoseStamped::ConstPtr &msg) {
    if (!map_initialized_) {
      ROS_WARN_THROTTLE(5.0, "Goal received but voxel map not yet initialized");
      return;
    }

    if (!has_odom_) {
      ROS_WARN_THROTTLE(5.0, "Goal received but odometry not yet available");
      return;
    }

    // Ignore goals received while already executing
    if (state_ == EXECUTE || state_ == PLAN) {
      ROS_WARN_THROTTLE(1.0, "Goal received while busy (state=%d), ignoring", state_);
      return;
    }

    latest_goal_ = Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);

    // Extract target yaw from PoseStamped orientation quaternion
    {
      tf::Quaternion q(msg->pose.orientation.x, msg->pose.orientation.y,
                       msg->pose.orientation.z, msg->pose.orientation.w);
      double roll, pitch;
      tf::Matrix3x3(q).getRPY(roll, pitch, target_yaw_);
      has_target_yaw_ = true;
    }

    // Check goal is in free space
    if (voxel_map_.query(latest_goal_) != voxel_map::Unoccupied) {
      ROS_WARN("Goal (%.2f,%.2f,%.2f) is in occupied space, abandoning", latest_goal_(0), latest_goal_(1),
               latest_goal_(2));
      publishGoalAbandoned();
      return;
    }

    // 清除起飞前的 yaw 预旋转指令，避免到达目标点后 publishHoverAt() 再次旋转
    has_yaw_cmd_ = false;

    ROS_INFO("Goal received: (%.2f, %.2f, %.2f), triggering PLAN", latest_goal_(0), latest_goal_(1), latest_goal_(2));
    publishGoalMarker();
    state_ = PLAN;
  }

  void odomCallback(const nav_msgs::Odometry::ConstPtr &msg) {
    latest_odom_ = *msg;
    has_odom_ = true;

    // Record current yaw from odometry
    tf::Quaternion q_odom(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
                          msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
    double roll, pitch;
    tf::Matrix3x3(q_odom).getRPY(roll, pitch, current_yaw_);
  }

  void yawCmdCallback(const std_msgs::Float64::ConstPtr &msg) {
    target_yaw_ = msg->data;
    has_yaw_cmd_ = true;
    yaw_cmd_stamp_ = ros::Time::now();
    ROS_INFO("Yaw command received: %.2f rad (%.1f deg)", target_yaw_, target_yaw_ * 180.0 / M_PI);
  }

  static double normalizeAngle(double angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  }

  // ================================================================
  //  Main FSM Loop (100 Hz)
  // ================================================================

  void execTimerCallback(const ros::TimerEvent & /*event*/) {
    switch (state_) {
      case INIT:
        if (map_initialized_ && has_odom_) {
          ROS_INFO("Map and odom ready. Switching to WAIT_GOAL.");
          state_ = WAIT_GOAL;
        }
        break;

      case WAIT_GOAL:
        // 尚未执行过任何轨迹时，锁定到初始位置悬停（防止 publishHoverCommand
        // 用当前 odom z 自反馈导致无人机持续下沉）；执行过轨迹后停在实际到达点。
        if (!has_executed_traj_) {
          publishInitialHoverCommand();
        } else {
          publishHoverCommand();
        }
        publishFOVMarker();
        break;

      case PLAN: {
        Eigen::Vector3d start(latest_odom_.pose.pose.position.x, latest_odom_.pose.pose.position.y,
                              latest_odom_.pose.pose.position.z);

        if (voxel_map_.query(start) != voxel_map::Unoccupied) {
          ROS_ERROR("Start position (%.2f,%.2f,%.2f) is occupied!", start(0), start(1), start(2));
          publishGoalAbandoned();
          clearGoalMarker();  // 放弃目标, 清除 RViz 中的目标球体
          state_ = WAIT_GOAL;
          break;
        }

        ROS_INFO("Planning: start=(%.2f,%.2f,%.2f) -> goal=(%.2f,%.2f,%.2f)", start(0), start(1), start(2),
                 latest_goal_(0), latest_goal_(1), latest_goal_(2));

        if (planOnce(start, latest_goal_)) {
          exec_t_start_ = latest_odom_.header.stamp.toSec();
          state_ = EXECUTE;
          has_executed_traj_ = true;
          publishTrajectoryMarker();
          ROS_INFO("Plan SUCCESS. Trajectory duration=%.2fs, %d pieces.", traj_.getTotalDuration(),
                   traj_.getPieceNum());
        } else {
          ROS_ERROR("Planning FAILED.");
          publishGoalAbandoned();
          clearGoalMarker();  // 放弃目标, 清除 RViz 中的目标球体
          state_ = WAIT_GOAL;
        }
        break;
      }

      case EXECUTE: {
        double elapsed = latest_odom_.header.stamp.toSec() - exec_t_start_;
        if (elapsed < 0.0) elapsed = 0.0;

        if (elapsed >= traj_.getTotalDuration()) {
          // Stop at final position
          publishHoverCommand();
          clearTrajectoryMarker();
          clearGoalMarker();  // 到达目标点, 清除 RViz 中的目标球体

          // Publish traj_done once
          std_msgs::Bool done;
          done.data = true;
          traj_done_pub_.publish(done);
          ROS_INFO("Trajectory done (%.2fs). Back to WAIT_GOAL.", elapsed);

          state_ = WAIT_GOAL;
        } else {
          publishTrajectoryCommand(elapsed);
          publishFOVMarker();
        }
        break;
      }
    }
  }

  // ================================================================
  //  Planning
  // ================================================================

  bool planOnce(const Eigen::Vector3d &start, const Eigen::Vector3d &goal) {
    // ---- 1. RRT front-end path ----
    std::vector<Eigen::Vector3d> route;
    sfc_gen::planPath<voxel_map::VoxelMap>(start, goal, voxel_map_.getOrigin(), voxel_map_.getCorner(), &voxel_map_,
                                           config_.timeoutRRT, route);

    if (route.size() < 2) {
      ROS_WARN("RRT failed to find a path");
      return false;
    }

    // ---- 2. Generate safe flight corridor (convex polytopes) ----
    std::vector<Eigen::Vector3d> surfPts;
    voxel_map_.getSurf(surfPts);

    std::vector<Eigen::MatrixX4d> hPolys;
    sfc_gen::convexCover(route, surfPts, voxel_map_.getOrigin(), voxel_map_.getCorner(), 7.0, 3.0, hPolys);
    sfc_gen::shortCut(hPolys);

    if (hPolys.empty()) {
      ROS_WARN("SFC generation failed");
      return false;
    }

    // ---- 3. MINCO trajectory optimization ----
    Eigen::Matrix3d iniState, finState;
    iniState << start, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
    finState << goal, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

    Eigen::VectorXd magnitudeBounds(5);
    magnitudeBounds(0) = config_.maxVelMag;
    magnitudeBounds(1) = config_.maxBdrMag;
    magnitudeBounds(2) = config_.maxTiltAngle;
    magnitudeBounds(3) = config_.minThrust;
    magnitudeBounds(4) = config_.maxThrust;

    Eigen::VectorXd penaltyWeights(5);
    penaltyWeights(0) = config_.chiVec[0];
    penaltyWeights(1) = config_.chiVec[1];
    penaltyWeights(2) = config_.chiVec[2];
    penaltyWeights(3) = config_.chiVec[3];
    penaltyWeights(4) = config_.chiVec[4];

    Eigen::VectorXd physicalParams(6);
    physicalParams(0) = config_.vehicleMass;
    physicalParams(1) = config_.gravAcc;
    physicalParams(2) = config_.horizDrag;
    physicalParams(3) = config_.vertDrag;
    physicalParams(4) = config_.parasDrag;
    physicalParams(5) = config_.speedEps;

    traj_.clear();
    yaw_traj_.clear();

    double yaw_start = current_yaw_;
    double yaw_target = has_target_yaw_ ? target_yaw_ : current_yaw_;

    gcopter::GCOPTER_PolytopeSFC gcopter;
    if (!gcopter.setup(config_.weightT, iniState, finState, hPolys, INFINITY, config_.smoothingEps,
                       config_.integralIntervs, magnitudeBounds, penaltyWeights, physicalParams,
                       yaw_start, yaw_target, config_.yawAlignWeight)) {
      ROS_WARN("GCOPTER setup failed");
      return false;
    }

    if (std::isinf(gcopter.optimize(traj_, yaw_traj_, config_.relCostTol))) {
      ROS_WARN("GCOPTER optimization failed");
      traj_.clear();
      yaw_traj_.clear();
      return false;
    }

    return traj_.getPieceNum() > 0;
  }

  // ================================================================
  //  Command Publishing
  // ================================================================

  void publishTrajectoryCommand(double t) {
    Eigen::Vector3d pos = traj_.getPos(t);
    Eigen::Vector3d vel = traj_.getVel(t);
    Eigen::Vector3d acc = traj_.getAcc(t);
    Eigen::Vector3d jer = traj_.getJer(t);

    double yaw, yaw_dot;
    if (yaw_traj_.getPieceNum() > 0 && t <= yaw_traj_.getTotalDuration()) {
      yaw = yaw_traj_.getPos(t)(0);
      yaw_dot = yaw_traj_.getVel(t)(0);
    } else {
      yaw = (vel.norm() > 0.1) ? std::atan2(vel(1), vel(0)) : last_yaw_;
      yaw_dot = 0.0;
    }

    quadrotor_msgs::PositionCommand cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = "world";
    cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
    cmd.trajectory_id = traj_id_;

    cmd.position.x = pos(0);
    cmd.position.y = pos(1);
    cmd.position.z = pos(2);
    cmd.velocity.x = vel(0);
    cmd.velocity.y = vel(1);
    cmd.velocity.z = vel(2);
    cmd.acceleration.x = acc(0);
    cmd.acceleration.y = acc(1);
    cmd.acceleration.z = acc(2);
    cmd.jerk.x = jer(0);
    cmd.jerk.y = jer(1);
    cmd.jerk.z = jer(2);
    cmd.yaw = yaw;
    cmd.yaw_dot = yaw_dot;

    // SO3 controller feedback gains
    cmd.kx[0] = 5.0;
    cmd.kx[1] = 5.0;
    cmd.kx[2] = 5.0;
    cmd.kv[0] = 3.0;
    cmd.kv[1] = 3.0;
    cmd.kv[2] = 3.0;

    pos_cmd_pub_.publish(cmd);

    last_yaw_ = yaw;
    last_pos_ = pos;
  }

  void publishHoverCommand() {
    if (!has_odom_) return;
    Eigen::Vector3d pos(latest_odom_.pose.pose.position.x, latest_odom_.pose.pose.position.y,
                        latest_odom_.pose.pose.position.z);
    publishHoverAt(pos);
  }

  // 用固定初始位置悬停（启动阶段，无人机尚未飞过任何轨迹）
  void publishInitialHoverCommand() {
    if (!has_odom_) return;
    Eigen::Vector3d pos(config_.initX, config_.initY, config_.initZ);
    publishHoverAt(pos);
  }

  void publishHoverAt(const Eigen::Vector3d &pos) {
    // Yaw: if a yaw command is active, transition toward target yaw
    // Uses ego-planner-v3 style acceleration-limited yaw profile
    double cmd_yaw = last_yaw_;
    double cmd_yaw_dot = 0.0;
    if (has_yaw_cmd_) {
      const double YAW_DOT_MAX = 0.6 * M_PI;      // max yaw rate (rad/s)
      const double YAW_DOT_DOT_MAX = 2.0 * M_PI;  // max yaw acceleration (rad/s²)

      // 以上一帧指令偏航 last_yaw_ 为积分基准（对齐 ego-planner-v3 的 calculate_yaw），
      // 而非实测 odom 偏航——后者会被控制器跟踪滞后反复"拉回"，导致转向被节流变慢。
      double cur_yaw = last_yaw_;
      double d_yaw = normalizeAngle(target_yaw_ - cur_yaw);

      // Compute max yaw delta this tick (acceleration-limited)
      double dt = 0.01;  // 100 Hz timer period
      double d_yaw_max;
      if (std::abs(last_yaw_dot_ + dt * std::copysign(YAW_DOT_DOT_MAX, d_yaw)) <= YAW_DOT_MAX) {
        d_yaw_max = last_yaw_dot_ * dt + 0.5 * std::copysign(YAW_DOT_DOT_MAX, d_yaw) * dt * dt;
      } else {
        double t1 = (std::copysign(YAW_DOT_MAX, d_yaw) - last_yaw_dot_) / std::copysign(YAW_DOT_DOT_MAX, d_yaw);
        d_yaw_max = last_yaw_dot_ * t1 + 0.5 * std::copysign(YAW_DOT_DOT_MAX, d_yaw) * t1 * t1 +
                    std::copysign(YAW_DOT_MAX, d_yaw) * (dt - t1);
      }

      // Clamp
      if (std::abs(d_yaw) > std::abs(d_yaw_max)) d_yaw = d_yaw_max;

      cmd_yaw = cur_yaw + d_yaw;
      cmd_yaw_dot = d_yaw / dt;

      last_yaw_dot_ = cmd_yaw_dot;
    }

    quadrotor_msgs::PositionCommand cmd;
    cmd.header.stamp = ros::Time::now();
    cmd.header.frame_id = "world";
    cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
    cmd.trajectory_id = traj_id_;

    cmd.position.x = pos(0);
    cmd.position.y = pos(1);
    cmd.position.z = pos(2);
    cmd.velocity.x = 0.0;
    cmd.velocity.y = 0.0;
    cmd.velocity.z = 0.0;
    cmd.acceleration.x = 0.0;
    cmd.acceleration.y = 0.0;
    cmd.acceleration.z = 0.0;
    cmd.jerk.x = 0.0;
    cmd.jerk.y = 0.0;
    cmd.jerk.z = 0.0;
    cmd.yaw = cmd_yaw;
    cmd.yaw_dot = cmd_yaw_dot;

    cmd.kx[0] = 5.0;
    cmd.kx[1] = 5.0;
    cmd.kx[2] = 5.0;
    cmd.kv[0] = 3.0;
    cmd.kv[1] = 3.0;
    cmd.kv[2] = 3.0;

    pos_cmd_pub_.publish(cmd);
    last_yaw_ = cmd_yaw;
    last_pos_ = pos;
  }

  void publishGoalAbandoned() {
    std_msgs::Bool msg;
    msg.data = true;
    goal_abandoned_pub_.publish(msg);
  }

  // ================================================================
  //  Visualization
  // ================================================================

  void publishGoalMarker() {
    // 用同一个 ns+id 的球体标记表示当前目标点，新目标自动覆盖上一个（不保留历史）
    visualization_msgs::Marker mk;
    mk.header.frame_id = "world";
    mk.header.stamp = ros::Time::now();
    mk.ns = "gcopter_goal";
    mk.id = 0;
    mk.type = visualization_msgs::Marker::SPHERE;
    mk.action = visualization_msgs::Marker::ADD;
    mk.pose.position.x = latest_goal_(0);
    mk.pose.position.y = latest_goal_(1);
    mk.pose.position.z = latest_goal_(2);
    mk.pose.orientation.w = 1.0;
    mk.scale.x = 0.2;
    mk.scale.y = 0.2;
    mk.scale.z = 0.2;
    mk.color.r = 125.0 / 255.0;
    mk.color.g = 125.0 / 255.0;
    mk.color.b = 125.0 / 255.0;
    mk.color.a = 1.0;
    goal_marker_pub_.publish(mk);
  }

  void clearGoalMarker() {
    // 发同 ns+id 的 DELETE 标记, 清除 RViz 中的目标点球体 (到达或放弃目标后不再显示)
    visualization_msgs::Marker mk;
    mk.header.frame_id = "world";
    mk.header.stamp = ros::Time::now();
    mk.ns = "gcopter_goal";
    mk.id = 0;
    mk.action = visualization_msgs::Marker::DELETE;
    goal_marker_pub_.publish(mk);
  }

  void publishTrajectoryMarker() {
    if (traj_.getPieceNum() == 0) return;

    visualization_msgs::Marker mk;
    mk.header.frame_id = "world";
    mk.header.stamp = ros::Time::now();
    mk.ns = "gcopter_traj";
    mk.id = 0;
    mk.type = visualization_msgs::Marker::LINE_STRIP;
    mk.action = visualization_msgs::Marker::ADD;
    mk.pose.orientation.w = 1.0;
    mk.scale.x = 0.05;  // line width
    mk.color.r = 1.0;
    mk.color.g = 0.0;
    mk.color.b = 0.0;
    mk.color.a = 1.0;

    const double dt = 0.05;  // 20 Hz sample rate for visualization
    const double dur = traj_.getTotalDuration();
    for (double t = 0.0; t <= dur; t += dt) {
      Eigen::Vector3d pt = traj_.getPos(t);
      geometry_msgs::Point p;
      p.x = pt(0);
      p.y = pt(1);
      p.z = pt(2);
      mk.points.push_back(p);
    }
    traj_marker_pub_.publish(mk);
  }

  void clearTrajectoryMarker() {
    visualization_msgs::Marker mk;
    mk.header.frame_id = "world";
    mk.header.stamp = ros::Time::now();
    mk.ns = "gcopter_traj";
    mk.id = 0;
    mk.action = visualization_msgs::Marker::DELETE;
    traj_marker_pub_.publish(mk);
  }

  void publishFOVMarker() {
    if (!has_odom_) return;

    // Depth camera FOV parameters (~79° HFOV × ~64° VFOV)
    const double hfov = 0.69;  // left/right half-angle (rad)
    const double vfov = 0.56;  // top half-angle (rad)
    const double vis_dist = 1.0;

    Eigen::Vector3d pos(latest_odom_.pose.pose.position.x, latest_odom_.pose.pose.position.y,
                        latest_odom_.pose.pose.position.z);
    tf::Quaternion q(latest_odom_.pose.pose.orientation.x, latest_odom_.pose.pose.orientation.y,
                     latest_odom_.pose.pose.orientation.z, latest_odom_.pose.pose.orientation.w);
    double roll, pitch, yaw;
    tf::Matrix3x3(q).getRPY(roll, pitch, yaw);

    // Build FOV edges: 4 corners of the view frustum
    auto ray = [&](double h, double v, double dist) -> geometry_msgs::Point {
      double cx = dist * cos(v) * cos(yaw + h);
      double cy = dist * cos(v) * sin(yaw + h);
      double cz = dist * sin(v);
      geometry_msgs::Point p;
      p.x = pos(0) + cx;
      p.y = pos(1) + cy;
      p.z = pos(2) + cz;
      return p;
    };

    visualization_msgs::Marker mk;
    mk.header.frame_id = "world";
    mk.header.stamp = ros::Time::now();
    mk.ns = "gcopter_fov";
    mk.id = 0;
    mk.type = visualization_msgs::Marker::LINE_LIST;
    mk.action = visualization_msgs::Marker::ADD;
    mk.pose.orientation.w = 1.0;
    mk.scale.x = 0.04;
    mk.color.r = 0.0;
    mk.color.g = 0.0;
    mk.color.b = 0.0;
    mk.color.a = 0.5;

    geometry_msgs::Point origin;
    origin.x = pos(0);
    origin.y = pos(1);
    origin.z = pos(2);

    // Short visual rays (1m)
    geometry_msgs::Point tl = ray(-hfov, vfov, vis_dist);
    geometry_msgs::Point tr = ray(hfov, vfov, vis_dist);
    geometry_msgs::Point bl = ray(-hfov, -vfov, vis_dist);
    geometry_msgs::Point br = ray(hfov, -vfov, vis_dist);

    // near square
    mk.points.push_back(tl);
    mk.points.push_back(tr);
    mk.points.push_back(tr);
    mk.points.push_back(br);
    mk.points.push_back(br);
    mk.points.push_back(bl);
    mk.points.push_back(bl);
    mk.points.push_back(tl);

    // rays from origin to corners
    mk.points.push_back(origin);
    mk.points.push_back(tl);
    mk.points.push_back(origin);
    mk.points.push_back(tr);
    mk.points.push_back(origin);
    mk.points.push_back(bl);
    mk.points.push_back(origin);
    mk.points.push_back(br);

    fov_marker_pub_.publish(mk);
  }

  // ================================================================
  //  Member variables
  // ================================================================

  Config config_;
  ros::NodeHandle nh_;

  // Subscribers
  ros::Subscriber goal_sub_;
  ros::Subscriber odom_sub_;
  ros::Subscriber yaw_cmd_sub_;

  // Publishers
  ros::Publisher pos_cmd_pub_;
  ros::Publisher traj_done_pub_;
  ros::Publisher goal_abandoned_pub_;
  ros::Publisher traj_marker_pub_;
  ros::Publisher fov_marker_pub_;
  ros::Publisher goal_marker_pub_;
  ros::Publisher grid_vis_pub_;
  ros::Publisher grid_inflate_vis_pub_;

  // Timer
  ros::Timer exec_timer_;

  // State
  State state_;
  bool map_initialized_;
  bool has_odom_;
  bool has_executed_traj_{false};  // 是否已执行过至少一段轨迹

  // Data
  voxel_map::VoxelMap voxel_map_;
  nav_msgs::Odometry latest_odom_;
  Eigen::Vector3d latest_goal_{Eigen::Vector3d::Zero()};

  // Trajectory
  Trajectory<5> traj_;
  Trajectory<5> yaw_traj_;
  flatness::FlatnessMap flatmap_;
  double exec_t_start_;
  int traj_id_{0};

  // Yaw / position cache
  double last_yaw_{0.0};
  double last_yaw_dot_{0.0};
  double current_yaw_{0.0};
  double target_yaw_{0.0};
  bool has_yaw_cmd_{false};
  bool has_target_yaw_{false};
  ros::Time yaw_cmd_stamp_{0.0};
  Eigen::Vector3d last_pos_{Eigen::Vector3d::Zero()};
};

}  // anonymous namespace

// ================================================================
//  main
// ================================================================

int main(int argc, char **argv) {
  ros::init(argc, argv, "gcopter_node");
  ros::NodeHandle nh("~");

  Config config(nh);
  GcopterPlanner planner(config);
  planner.init(nh);

  ros::spin();
  return 0;
}
