//
// Created by gwq on 9/21/24.
//

#include <map_interface/map_interface.hpp>
#include <plan_manage/ego_replan_fsm.h>
#include <rc_fsm.h>
#include <ros/ros.h>
#include <visualization_msgs/Marker.h>

#include <geometry_msgs/PoseStamped.h>
#include <quadrotor_msgs/EgoGoalSet.h>
#include <quadrotor_msgs/GoalSet.h>

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

using ego_planner::EGOReplanFSM;
using ego_planner::MapInterface;

ros::Publisher ego_goal_pub_;
ros::Subscriber goal_set_sub_, goal_vla_sub_;

void goalSetCallback(const quadrotor_msgs::GoalSet::ConstPtr &msg);
void uavActionsCallback(const geometry_msgs::PoseStamped::ConstPtr &msg);
void pubLocalGoal(Eigen::Vector3d local_aim_pose, double yaw_aim, bool look_forward);

int main(int argc, char **argv) {
    // Set CPU affinity for thread: ego_planner [core 0]
    int core_id = 0;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == -1) {
        std::cerr << "Failed to set CPU affinity for thread: planner " << std::endl;
    }

    // Node init
    ros::init(argc, argv, "ego_planner_node");
    ros::NodeHandle nh("~");

    // ROS utils
    // goal_set_sub_ = nh.subscribe("/goal_with_id_from_station", 2, &goalSetCallback, ros::TransportHints().tcpNoDelay(true));
    goal_vla_sub_ = nh.subscribe("/uav_actions", 2, &uavActionsCallback, ros::TransportHints().tcpNoDelay(true));
    ego_goal_pub_ = nh.advertise<quadrotor_msgs::EgoGoalSet>("local_goal", 10);

    // EGO FSM
    INFO_MSG_GREEN(">>>>>>>>>>>>>>>>>>>>>>>> EGO FSM INIT >>>>>>>>>>>>>>>>>>>>>>>>");
    EGOReplanFSM ego_planner_fsm_;
    ego_planner_fsm_.init(nh);
    INFO_MSG_GREEN("<<<<<<<<<<<<<<<<<<<<<<<< EGO FSM DONE <<<<<<<<<<<<<<<<<<<<<<<<");

    // Map Interface
    INFO_MSG_GREEN(">>>>>>>>>>>>>>>>>>>>>>>> MAP INTERFACE INIT >>>>>>>>>>>>>>>>>>>>>>>>");
    MapInterface::Ptr map_;
    map_.reset(new MapInterface(nh, ego_planner_fsm_.getMapPtr()));
    INFO_MSG_GREEN("<<<<<<<<<<<<<<<<<<<<<<<< MAP INTERFACE DONE <<<<<<<<<<<<<<<<<<<<<<<<");

    // RCCtrl FSM
    INFO_MSG_GREEN(">>>>>>>>>>>>>>>>>>>>>>>> RC FSM INIT >>>>>>>>>>>>>>>>>>>>>>>>");
    std::shared_ptr<RCCtrlFSM> rc_fsm_;
    rc_fsm_.reset(new RCCtrlFSM(nh, map_));
    INFO_MSG_GREEN("<<<<<<<<<<<<<<<<<<<<<<<< RC FSM DONE <<<<<<<<<<<<<<<<<<<<<<<<");

    ros::spin();
    return 0;
}

void goalSetCallback(const quadrotor_msgs::GoalSet::ConstPtr &msg) {
    INFO_MSG_BLUE("[MAIN]: ===== Received new goal set from station =====");
    pubLocalGoal(Eigen::Vector3d(msg->goal[0].x, msg->goal[0].y, msg->goal[0].z), msg->yaw[0], msg->look_forward);
}

void uavActionsCallback(const geometry_msgs::PoseStamped::ConstPtr &msg) {
    INFO_MSG_BLUE("[MAIN]: ===== Received new goal from VLA =====");

    // Vel toward
    // pubLocalGoal(Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z), 0.0, true);

    // Keep facing
    double roll, pitch, yaw;
    tf2::Quaternion q(msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z, msg->pose.orientation.w);
    tf2::Matrix3x3 m(q);
    m.getRPY(roll, pitch, yaw);
    pubLocalGoal(Eigen::Vector3d(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z), yaw, false);
}

void pubLocalGoal(Eigen::Vector3d pos_aim, double yaw_aim, bool look_forward) {
    // Send to EGO-Planner (FSM)
    quadrotor_msgs::EgoGoalSet ego_goal_msg;
    ego_goal_msg.drone_id = 0;
    ego_goal_msg.goal[0] = pos_aim.x();
    ego_goal_msg.goal[1] = pos_aim.y();
    ego_goal_msg.goal[2] = pos_aim.z();
    ego_goal_msg.yaw = yaw_aim;
    ego_goal_msg.look_forward = look_forward;
    ego_goal_msg.goal_to_follower = false;
    ego_goal_pub_.publish(ego_goal_msg);
}
