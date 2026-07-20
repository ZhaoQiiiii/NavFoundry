#ifndef _REBO_REPLAN_FSM_H_
#define _REBO_REPLAN_FSM_H_

#include <Eigen/Eigen>
#include <algorithm>
#include <geometry_msgs/Twist.h>
#include <iostream>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Empty.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Int32.h>
#include <std_msgs/Int8.h>
#include <vector>
#include <visualization_msgs/Marker.h>

#include <geometry_msgs/PoseStamped.h>
#include <optimizer/poly_traj_optimizer.h>
#include <plan_env/grid_map.h>
#include <plan_manage/planner_manager.h>
#include <plan_manage/traj_server.h>
#include <quadrotor_msgs/EgoGoalSet.h>
#include <quadrotor_msgs/EgoPlannerResult.h>
#include <traj_utils/DataDisp.h>
#include <traj_utils/MINCOTraj.h>
#include <traj_utils/PolyTraj.h>
#include <traj_utils/YawCmd.h>
#include <traj_utils/planning_visualization.h>

#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

using std::vector;

namespace ego_planner {

class EGOReplanFSM {
  public:
    EGOReplanFSM() {}
    ~EGOReplanFSM();

    void init(ros::NodeHandle &nh);
    inline MapManager::Ptr getMapPtr() {
        return planner_manager_->map_;
    };

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  private:
    enum FSM_EXEC_STATE {
        INIT,
        WAIT_TARGET,
        GEN_NEW_TRAJ,
        REPLAN_TRAJ,
        EXEC_TRAJ,
        EMERGENCY_STOP,
        CRASH_RECOVER
    };

    enum TARGET_TYPE { MANUAL_TARGET = 1, EXPLORE_TARGET = 2, PRESET_TARGET = 3, REFENCE_PATH = 4 };

    struct PlanRetStatistic {
        PLAN_RET ret{PLAN_RET::SUCCESS};
        int times{0};
        int keep_failure_times{0};
        ros::Time start_time{ros::Time(0.0)};
        std::queue<std::pair<ros::Time, PLAN_RET>> failure_histroy;
        double succ_calc_time{0.0};

        void setRet(const PLAN_RET r, const double time = -1.0);
        std::string show(bool print = true);
    } plan_ret_stat_;

    struct YAW_CMD {
        double des_yaw;
        bool yaw_reach; // this will work only if the drone state is WAIT_TARGET
        ros::Time cmd_time;
    } yaw_cmd_;

    // planning utils
    EGOPlannerManager::Ptr planner_manager_;
    PlanningVisualization::Ptr visualization_;
    traj_utils::DataDisp data_disp_;
    TrajServer traj_server_;

    // parameters
    int target_type_; // 1 mannual select, 2 hard code
    double no_replan_thresh_ /*, replan_thresh_*/;
    double waypoints_[50][3];
    int waypoint_num_, wpt_id_;
    // double planning_horizen_;
    double emergency_time_;
    bool flag_realworld_experiment_;
    bool enable_fail_safe_;
    bool enable_ground_height_measurement_;
    bool flag_escape_emergency_;
    bool flag_wait_crash_rec_;
    ros::Time crash_rec_start_time_;
    ros::Time last_density_eval_time_{ros::Time(0)};

    bool have_trigger_, have_target_, have_odom_, cur_traj_to_cur_target_, touch_goal_,
        mandatory_stop_;
    bool has_been_modified_;
    FSM_EXEC_STATE exec_state_;

    Eigen::Vector3d start_pt_, start_vel_, start_acc_, start_jerk_; // start state
    Eigen::Vector3d glb_start_pt_, final_goal_; // goal state
    // Eigen::Vector3d local_target_pt_, local_target_vel_; // local target state
    double target_yaw_;

    Eigen::Vector3d odom_pos_, odom_vel_, odom_acc_; // odometry state
    Eigen::Quaterniond odom_q_;
    double odom_yaw_{0.0};
    std::vector<Eigen::Vector3d> wps_;
    quadrotor_msgs::EgoPlannerResult ego_plan_result_;

    // ROS utils
    ros::NodeHandle node_;
    ros::Timer exec_timer_, safety_timer_;
    ros::Subscriber waypoint_sub_, odom_sub_, trigger_sub_, broadcast_ploytraj_sub_, mandatory_stop_sub_,
      yaw_cmd_sub_;
    ros::Publisher data_disp_pub_, broadcast_ploytraj_pub_, ground_height_pub_, state_pub_, ego_state_trigger_pub_,
        goal_adjusted_pub_;
    ros::Publisher ego_plan_state_pub_;
    ros::Publisher traj_done_pub_, goal_abandoned_pub_;

    // state machine functions
    void execFSMCallback(const ros::TimerEvent &e);
    void changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call);
    void printFSMExecState() const;
    void planningReturnsChk();
    void evaluateEnvironmentDensity();

    // safety
    void checkCollision();
    bool callEmergencyStop(Eigen::Vector3d stop_pos);
    bool callCrashRecovery();

    // local planning
    PLAN_RET callReboundReplan(bool flag_use_last_optimal, bool flag_random_init, vector<DensityEvalRayData> *pathes);
    bool planFromGlobalTraj(const int trial_times = 1);
    bool planFromLocalTraj(const int trial_times = 1);
    bool getTrajPVAJ(const string data_source);

    // global trajectory
    void waypointCallback(const geometry_msgs::PoseStampedPtr &msg);
    void aimCallback(const quadrotor_msgs::EgoGoalSetPtr &msg);
    void readGivenWpsAndPlan();
    bool planNextWaypoint(const Eigen::Vector3d next_wp, const double next_yaw = 0.0, const bool look_forward = true);
    bool mondifyInCollisionFinalGoal();

    // input-output
    void mandatoryStopCallback(const std_msgs::Empty &msg);
    void odometryCallback(const nav_msgs::OdometryConstPtr &msg);
    void triggerCallback(const geometry_msgs::PoseStampedPtr &msg);
    void RecvBroadcastMINCOTrajCallback(const traj_utils::MINCOTrajConstPtr &msg);
    void polyTraj2ROSMsg(traj_utils::PolyTraj *poly_msg, traj_utils::MINCOTraj *MINCO_msg);
    void yawCmdCallback(const std_msgs::Float64ConstPtr &msg);

    // utils
    void initEgoPlanResult();
    void updateEgoPlanResult(const Eigen::Vector3d goal, PLAN_RET status);

    // ground height measurement
    bool measureGroundHeight() const;
    bool measureGroundHeight2();
};

} // namespace ego_planner

#endif