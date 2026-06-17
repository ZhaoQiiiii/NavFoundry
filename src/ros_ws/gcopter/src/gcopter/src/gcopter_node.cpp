#include "gcopter/trajectory.hpp"
#include "gcopter/sfc_gen.hpp"    // 必须在 gcopter.hpp 之前：提供 geo_utils 声明
#include "gcopter/gcopter.hpp"
#include "gcopter/firi.hpp"
#include "gcopter/flatness.hpp"
#include "gcopter/voxel_map.hpp"

#include <ros/ros.h>
#include <ros/console.h>
#include <geometry_msgs/Point.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Float64.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <tf/tf.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <random>
#include <limits>

// ============================================================
//  GCOPTERPlanner — 集成 GCOPTER 全局规划 + FSM + 轨迹执行 + 偏航控制
//
//  与采集管线的接口兼容：
//   订阅: /uav_actions                 ← pub_goal.py
//         /voxel_map  (PointCloud2)    ← voxel_map_publisher (latched)
//         /drone_0_visual_slam/odom    ← SO3 simulator
//         /planning/yaw_cmd (Float64)  ← pub_yaw.py
//   发布: /planning/pos_cmd (PositionCommand) → SO3 controller
//         /traj_done      (Bool)   → pub_goal.py
//         /goal_abandoned (Bool)   → pub_goal.py
// ============================================================

namespace {

// ---- 参数结构 ----
struct Config
{
    std::string mapTopic;
    std::string goalTopic;
    std::string odomTopic;
    double dilateRadius;
    double voxelWidth;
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
    std::vector<double> chiVec;
    double smoothingEps;
    int integralIntervs;
    double relCostTol;

    explicit Config(const ros::NodeHandle &nh_priv)
    {
        nh_priv.param<std::string>("MapTopic",    mapTopic,    "/voxel_map");
        nh_priv.param<std::string>("GoalTopic",   goalTopic,   "/uav_actions");
        nh_priv.param<std::string>("OdomTopic",   odomTopic,   "/drone_0_visual_slam/odom");
        nh_priv.param("DilateRadius",   dilateRadius,   0.3);
        nh_priv.param("VoxelWidth",     voxelWidth,     0.1);
        nh_priv.param("TimeoutRRT",     timeoutRRT,     0.02);
        nh_priv.param("MaxVelMag",      maxVelMag,      1.0);
        nh_priv.param("MaxBdrMag",      maxBdrMag,      2.1);
        nh_priv.param("MaxTiltAngle",   maxTiltAngle,   1.05);
        nh_priv.param("MinThrust",      minThrust,      2.0);
        nh_priv.param("MaxThrust",      maxThrust,      12.0);
        nh_priv.param("VehicleMass",    vehicleMass,    0.98);
        nh_priv.param("GravAcc",        gravAcc,        9.8);
        nh_priv.param("HorizDrag",      horizDrag,      0.0);
        nh_priv.param("VertDrag",       vertDrag,       0.0);
        nh_priv.param("ParasDrag",      parasDrag,      0.0);
        nh_priv.param("SpeedEps",       speedEps,       0.0001);
        nh_priv.param("WeightT",        weightT,        20.0);
        nh_priv.param("SmoothingEps",   smoothingEps,   1.0e-2);
        nh_priv.param("IntegralIntervs",integralIntervs, 16);
        nh_priv.param("RelCostTol",     relCostTol,     1.0e-5);
        nh_priv.getParam("ChiVec",       chiVec);
        if (chiVec.size() < 5)
        {
            chiVec = {1.0e+4, 1.0e+4, 1.0e+4, 1.0e+4, 1.0e+5};
        }
    }
};

// ---- GCOPTERPlanner ----
class GCOPTERPlanner
{
public:
    enum State
    {
        INIT = 0,
        WAIT_GOAL,
        PLAN,
        EXECUTE
    };

    explicit GCOPTERPlanner(const Config &cfg)
        : config_(cfg)
        , state_(INIT)
        , map_initialized_(false)
        , has_odom_(false)
        , exec_t_start_(0.0)
    {}

    void init(ros::NodeHandle &nh)
    {
        nh_ = nh;

        // --- Subscribers ---
        map_sub_ = nh_.subscribe(config_.mapTopic, 1,
                                 &GCOPTERPlanner::mapCallback, this,
                                 ros::TransportHints().tcpNoDelay());
        goal_sub_ = nh_.subscribe(config_.goalTopic, 1,
                                  &GCOPTERPlanner::goalCallback, this,
                                  ros::TransportHints().tcpNoDelay());
        odom_sub_ = nh_.subscribe(config_.odomTopic, 1,
                                  &GCOPTERPlanner::odomCallback, this,
                                  ros::TransportHints().tcpNoDelay());
        yaw_cmd_sub_ = nh_.subscribe("/planning/yaw_cmd", 1,
                                      &GCOPTERPlanner::yawCmdCallback, this,
                                      ros::TransportHints().tcpNoDelay());

        // --- Publishers ---
        pos_cmd_pub_  = nh_.advertise<quadrotor_msgs::PositionCommand>("/planning/pos_cmd", 50);
        traj_done_pub_ = nh_.advertise<std_msgs::Bool>("/traj_done", 10);
        goal_abandoned_pub_ = nh_.advertise<std_msgs::Bool>("/goal_abandoned", 10);

        // --- Main loop timer (100 Hz) ---
        exec_timer_ = nh_.createTimer(ros::Duration(0.01),
                                      &GCOPTERPlanner::execTimerCallback, this);

        // --- Flatness map ---
        Eigen::VectorXd pm(6);
        pm(0) = config_.vehicleMass;
        pm(1) = config_.gravAcc;
        pm(2) = config_.horizDrag;
        pm(3) = config_.vertDrag;
        pm(4) = config_.parasDrag;
        pm(5) = config_.speedEps;
        flatmap_.reset(pm(0), pm(1), pm(2), pm(3), pm(4), pm(5));

        ROS_INFO("GCOPTERPlanner initialized. Waiting for voxel map...");
    }

private:
    // ================================================================
    //  ROS Callbacks
    // ================================================================

    void mapCallback(const sensor_msgs::PointCloud2::ConstPtr &msg)
    {
        if (map_initialized_) return;

        const size_t total = msg->data.size() / msg->point_step;

        // Locate x/y/z field offsets (in bytes)
        int x_off = -1, y_off = -1, z_off = -1;
        for (const auto &field : msg->fields)
        {
            if (field.name == "x") x_off = field.offset;
            if (field.name == "y") y_off = field.offset;
            if (field.name == "z") z_off = field.offset;
        }
        if (x_off < 0 || y_off < 0 || z_off < 0)
        {
            ROS_ERROR("PointCloud2 missing x/y/z fields");
            return;
        }

        // First pass: collect valid points & bounding box
        std::vector<Eigen::Vector3d> pts;
        pts.reserve(total);
        Eigen::Vector3d lo(std::numeric_limits<double>::max(),
                           std::numeric_limits<double>::max(),
                           std::numeric_limits<double>::max());
        Eigen::Vector3d hi(-std::numeric_limits<double>::max(),
                           -std::numeric_limits<double>::max(),
                           -std::numeric_limits<double>::max());

        for (size_t i = 0; i < total; i++)
        {
            const uint8_t *ptr = &msg->data[i * msg->point_step];
            float x = *reinterpret_cast<const float *>(ptr + x_off);
            float y = *reinterpret_cast<const float *>(ptr + y_off);
            float z = *reinterpret_cast<const float *>(ptr + z_off);
            if (std::isnan(x) || std::isinf(x) ||
                std::isnan(y) || std::isinf(y) ||
                std::isnan(z) || std::isinf(z))
                continue;

            Eigen::Vector3d pt(x, y, z);
            pts.push_back(pt);
            lo = lo.cwiseMin(pt);
            hi = hi.cwiseMax(pt);
        }

        if (pts.empty())
        {
            ROS_ERROR("Voxel map point cloud is empty");
            return;
        }

        // Add margin and snap to voxel grid
        const double margin = config_.voxelWidth * 2.0;
        lo.array() -= margin;
        hi.array() += margin;
        const Eigen::Vector3d origin = (lo.array() / config_.voxelWidth).floor() * config_.voxelWidth;
        const Eigen::Vector3d corner = (hi.array() / config_.voxelWidth).ceil() * config_.voxelWidth;
        const Eigen::Vector3i size = ((corner - origin) / config_.voxelWidth).cast<int>();

        // Construct VoxelMap
        voxel_map_ = voxel_map::VoxelMap(size, origin, config_.voxelWidth);

        // Set occupied voxels
        for (const auto &pt : pts)
            voxel_map_.setOccupied(pt);

        // Dilate
        voxel_map_.dilate(std::ceil(config_.dilateRadius / config_.voxelWidth));

        map_initialized_ = true;
        ROS_INFO("VoxelMap ready: %dx%dx%d, origin=(%.2f,%.2f,%.2f), %zu points",
                 size(0), size(1), size(2),
                 origin(0), origin(1), origin(2), pts.size());
    }

    void goalCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
    {
        if (!map_initialized_)
        {
            ROS_WARN_THROTTLE(5.0, "Goal received but voxel map not yet initialized");
            return;
        }

        // Ignore goals received while already executing
        if (state_ == EXECUTE || state_ == PLAN)
        {
            ROS_WARN_THROTTLE(1.0, "Goal received while busy (state=%d), ignoring", state_);
            return;
        }

        latest_goal_ = Eigen::Vector3d(msg->pose.position.x,
                                       msg->pose.position.y,
                                       msg->pose.position.z);

        // Check goal is in free space
        if (voxel_map_.query(latest_goal_) != voxel_map::Unoccupied)
        {
            ROS_WARN("Goal (%.2f,%.2f,%.2f) is in occupied space, abandoning",
                     latest_goal_(0), latest_goal_(1), latest_goal_(2));
            publishGoalAbandoned();
            return;
        }

        ROS_INFO("Goal received: (%.2f, %.2f, %.2f), triggering PLAN",
                 latest_goal_(0), latest_goal_(1), latest_goal_(2));
        state_ = PLAN;
    }

    void odomCallback(const nav_msgs::Odometry::ConstPtr &msg)
    {
        latest_odom_ = *msg;
        has_odom_ = true;
    }

    void yawCmdCallback(const std_msgs::Float64::ConstPtr &msg)
    {
        target_yaw_ = msg->data;
        has_yaw_cmd_ = true;
        yaw_cmd_stamp_ = ros::Time::now();
        ROS_INFO("Yaw command received: %.2f rad (%.1f deg)",
                 target_yaw_, target_yaw_ * 180.0 / M_PI);
    }

    static double extractYaw(const nav_msgs::Odometry &odom)
    {
        tf::Quaternion q(odom.pose.pose.orientation.x,
                         odom.pose.pose.orientation.y,
                         odom.pose.pose.orientation.z,
                         odom.pose.pose.orientation.w);
        double roll, pitch, yaw;
        tf::Matrix3x3(q).getRPY(roll, pitch, yaw);
        return yaw;
    }

    static double normalizeAngle(double angle)
    {
        while (angle > M_PI)  angle -= 2.0 * M_PI;
        while (angle < -M_PI) angle += 2.0 * M_PI;
        return angle;
    }

    // ================================================================
    //  Main FSM Loop (100 Hz)
    // ================================================================

    void execTimerCallback(const ros::TimerEvent & /*event*/)
    {
        switch (state_)
        {
        case INIT:
            if (map_initialized_ && has_odom_)
            {
                ROS_INFO("Map and odom ready. Switching to WAIT_GOAL.");
                state_ = WAIT_GOAL;
            }
            break;

        case WAIT_GOAL:
            publishHoverCommand();
            break;

        case PLAN:
        {
            Eigen::Vector3d start(latest_odom_.pose.pose.position.x,
                                  latest_odom_.pose.pose.position.y,
                                  latest_odom_.pose.pose.position.z);

            if (voxel_map_.query(start) != voxel_map::Unoccupied)
            {
                ROS_ERROR("Start position (%.2f,%.2f,%.2f) is occupied!",
                          start(0), start(1), start(2));
                publishGoalAbandoned();
                state_ = WAIT_GOAL;
                break;
            }

            ROS_INFO("Planning: start=(%.2f,%.2f,%.2f) -> goal=(%.2f,%.2f,%.2f)",
                     start(0), start(1), start(2),
                     latest_goal_(0), latest_goal_(1), latest_goal_(2));

            if (planOnce(start, latest_goal_))
            {
                exec_t_start_ = latest_odom_.header.stamp.toSec();
                state_ = EXECUTE;
                ROS_INFO("Plan SUCCESS. Trajectory duration=%.2fs, %d pieces.",
                         traj_.getTotalDuration(), traj_.getPieceNum());
            }
            else
            {
                ROS_ERROR("Planning FAILED.");
                publishGoalAbandoned();
                state_ = WAIT_GOAL;
            }
            break;
        }

        case EXECUTE:
        {
            double elapsed = latest_odom_.header.stamp.toSec() - exec_t_start_;
            if (elapsed < 0.0) elapsed = 0.0;

            if (elapsed >= traj_.getTotalDuration())
            {
                // Stop at final position
                publishHoverCommand();

                // Publish traj_done once
                std_msgs::Bool done;
                done.data = true;
                traj_done_pub_.publish(done);
                ROS_INFO("Trajectory done (%.2fs). Back to WAIT_GOAL.", elapsed);

                state_ = WAIT_GOAL;
            }
            else
            {
                publishTrajectoryCommand(elapsed);
            }
            break;
        }
        }
    }

    // ================================================================
    //  Planning
    // ================================================================

    bool planOnce(const Eigen::Vector3d &start, const Eigen::Vector3d &goal)
    {
        // ---- 1. RRT front-end path ----
        std::vector<Eigen::Vector3d> route;
        sfc_gen::planPath<voxel_map::VoxelMap>(
            start, goal,
            voxel_map_.getOrigin(), voxel_map_.getCorner(),
            &voxel_map_, config_.timeoutRRT,
            route);

        if (route.size() < 2)
        {
            ROS_WARN("RRT failed to find a path");
            return false;
        }

        // ---- 2. Generate safe flight corridor (convex polytopes) ----
        std::vector<Eigen::Vector3d> surfPts;
        voxel_map_.getSurf(surfPts);

        std::vector<Eigen::MatrixX4d> hPolys;
        sfc_gen::convexCover(route, surfPts,
                             voxel_map_.getOrigin(), voxel_map_.getCorner(),
                             7.0, 3.0, hPolys);
        sfc_gen::shortCut(hPolys);

        if (hPolys.empty())
        {
            ROS_WARN("SFC generation failed");
            return false;
        }

        // ---- 3. MINCO trajectory optimization ----
        Eigen::Matrix3d iniState, finState;
        iniState << start, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
        finState << goal,   Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();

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

        gcopter::GCOPTER_PolytopeSFC gcopter;
        if (!gcopter.setup(config_.weightT,
                           iniState, finState,
                           hPolys, INFINITY,
                           config_.smoothingEps,
                           config_.integralIntervs,
                           magnitudeBounds,
                           penaltyWeights,
                           physicalParams))
        {
            ROS_WARN("GCOPTER setup failed");
            return false;
        }

        if (std::isinf(gcopter.optimize(traj_, config_.relCostTol)))
        {
            ROS_WARN("GCOPTER optimization failed");
            traj_.clear();
            return false;
        }

        return traj_.getPieceNum() > 0;
    }

    // ================================================================
    //  Command Publishing
    // ================================================================

    void publishTrajectoryCommand(double t)
    {
        Eigen::Vector3d pos = traj_.getPos(t);
        Eigen::Vector3d vel = traj_.getVel(t);
        Eigen::Vector3d acc = traj_.getAcc(t);
        Eigen::Vector3d jer = traj_.getJer(t);

        double yaw = (vel.norm() > 0.1)
                         ? std::atan2(vel(1), vel(0))
                         : last_yaw_;

        quadrotor_msgs::PositionCommand cmd;
        cmd.header.stamp    = ros::Time::now();
        cmd.header.frame_id = "world";
        cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
        cmd.trajectory_id   = traj_id_;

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
        cmd.yaw     = yaw;
        cmd.yaw_dot = 0.0;

        // SO3 controller feedback gains
        cmd.kx[0] = 5.0; cmd.kx[1] = 5.0; cmd.kx[2] = 5.0;
        cmd.kv[0] = 3.0; cmd.kv[1] = 3.0; cmd.kv[2] = 3.0;

        pos_cmd_pub_.publish(cmd);

        last_yaw_ = yaw;
        last_pos_ = pos;
    }

    void publishHoverCommand()
    {
        if (!has_odom_) return;

        Eigen::Vector3d pos(latest_odom_.pose.pose.position.x,
                            latest_odom_.pose.pose.position.y,
                            latest_odom_.pose.pose.position.z);

        // Yaw: if a yaw command is active, transition toward target yaw
        double cmd_yaw = last_yaw_;
        if (has_yaw_cmd_)
        {
            double cur_yaw = extractYaw(latest_odom_);
            double diff = normalizeAngle(target_yaw_ - cur_yaw);
            // Rate-limited transition: max 1.0 rad/s
            const double max_rate = 1.0;
            double step = std::copysign(std::min(std::abs(diff), max_rate * 0.01), diff);
            cmd_yaw = cur_yaw + step;
        }

        quadrotor_msgs::PositionCommand cmd;
        cmd.header.stamp    = ros::Time::now();
        cmd.header.frame_id = "world";
        cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
        cmd.trajectory_id   = traj_id_;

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
        cmd.yaw     = cmd_yaw;
        cmd.yaw_dot = 0.0;

        cmd.kx[0] = 5.0; cmd.kx[1] = 5.0; cmd.kx[2] = 5.0;
        cmd.kv[0] = 3.0; cmd.kv[1] = 3.0; cmd.kv[2] = 3.0;

        pos_cmd_pub_.publish(cmd);
        last_yaw_ = cmd_yaw;
        last_pos_ = pos;
    }

    void publishGoalAbandoned()
    {
        std_msgs::Bool msg;
        msg.data = true;
        goal_abandoned_pub_.publish(msg);
    }

    // ================================================================
    //  Member variables
    // ================================================================

    Config config_;
    ros::NodeHandle nh_;

    // Subscribers
    ros::Subscriber map_sub_;
    ros::Subscriber goal_sub_;
    ros::Subscriber odom_sub_;
    ros::Subscriber yaw_cmd_sub_;

    // Publishers
    ros::Publisher pos_cmd_pub_;
    ros::Publisher traj_done_pub_;
    ros::Publisher goal_abandoned_pub_;

    // Timer
    ros::Timer exec_timer_;

    // State
    State state_;
    bool map_initialized_;
    bool has_odom_;

    // Data
    voxel_map::VoxelMap voxel_map_;
    nav_msgs::Odometry latest_odom_;
    Eigen::Vector3d latest_goal_{Eigen::Vector3d::Zero()};

    // Trajectory
    Trajectory<5> traj_;
    flatness::FlatnessMap flatmap_;
    double exec_t_start_;
    int traj_id_{0};

    // Yaw / position cache
    double last_yaw_{0.0};
    double target_yaw_{0.0};
    bool has_yaw_cmd_{false};
    ros::Time yaw_cmd_stamp_{0.0};
    Eigen::Vector3d last_pos_{Eigen::Vector3d::Zero()};
};

} // anonymous namespace

// ================================================================
//  main
// ================================================================

int main(int argc, char **argv)
{
    ros::init(argc, argv, "gcopter_node");
    ros::NodeHandle nh("~");

    Config config(nh);
    GCOPTERPlanner planner(config);
    planner.init(nh);

    ros::spin();
    return 0;
}
