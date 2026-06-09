
#include <plan_manage/ego_replan_fsm.h>

namespace ego_planner {

void EGOReplanFSM::init(ros::NodeHandle &nh) {
  current_wp_ = 0;
  exec_state_ = FSM_EXEC_STATE::INIT;
  have_target_ = false;
  have_odom_ = false;

  // FSM param
  nh.param("fsm/flight_type", target_type_, -1);
  nh.param("fsm/thresh_replan", replan_thresh_, -1.0);
  nh.param("fsm/thresh_no_replan", no_replan_thresh_, -1.0);
  nh.param("fsm/planning_horizon", planning_horizen_, -1.0);
  nh.param("fsm/planning_horizen_time", planning_horizen_time_, -1.0);
  nh.param("fsm/emergency_time_", emergency_time_, 1.0);
  nh.param("fsm/safe_pt_max_grid", safe_pt_max_grid_, 5);
  nh.param("fsm/arrive_thresh", arrive_thresh_, 0.3);

  nh.param("fsm/waypoint_num", waypoint_num_, -1);
  for (int i = 0; i < waypoint_num_; i++) {
    nh.param("fsm/waypoint" + to_string(i) + "_x", waypoints_[i][0], -1.0);
    nh.param("fsm/waypoint" + to_string(i) + "_y", waypoints_[i][1], -1.0);
    nh.param("fsm/waypoint" + to_string(i) + "_z", waypoints_[i][2], -1.0);
  }

  // Planning utils
  visualization_.reset(new PlanningVisualization(nh));
  planner_manager_.reset(new EGOPlannerManager);
  planner_manager_->initPlanModules(nh, visualization_);

  // Callbacks
  exec_timer_ = nh.createTimer(ros::Duration(0.01), &EGOReplanFSM::execFSMCallback, this);
  safety_timer_ = nh.createTimer(ros::Duration(0.05), &EGOReplanFSM::checkCollisionCallback, this);

  odom_sub_ = nh.subscribe("/odom_world", 1, &EGOReplanFSM::odometryCallback, this);

  bspline_pub_ = nh.advertise<ego_planner::Bspline>("/planning/bspline", 10);
  data_disp_pub_ = nh.advertise<ego_planner::DataDisp>("/planning/data_display", 100);
  traj_done_pub_ = nh.advertise<std_msgs::Bool>("/traj_done", 1);
  goal_abandoned_pub_ = nh.advertise<std_msgs::Bool>("/goal_abandoned", 1);
  uav_actions_pub_ = nh.advertise<geometry_msgs::PoseStamped>("/goal_adjusted", 1);

  if (target_type_ == TARGET_TYPE::MANUAL_TARGET) {
    waypoint_sub_ = nh.subscribe("/waypoint_generator/waypoints", 1, &EGOReplanFSM::waypointCallback, this);
  }

  else if (target_type_ == TARGET_TYPE::PRESET_TARGET) {
    ros::Duration(1.0).sleep();
    while (ros::ok() && !have_odom_) {
      ros::spinOnce();
    }
    planGlobalTrajbyGivenWps();
  }

  else {
    cout << "Wrong target_type_ value! target_type_=" << target_type_ << endl;
  }
}

//
// Callbacks
//

void EGOReplanFSM::execFSMCallback(const ros::TimerEvent &e) {
  static int fsm_num = 0;
  fsm_num++;
  if (fsm_num == 100) {
    printFSMExecState();
    if (!have_odom_)
      cout << "no odom." << endl;
    if (!trigger_)
      cout << "wait for goal." << endl;
    fsm_num = 0;
  }

  switch (exec_state_) {
  case INIT: {
    if (!have_odom_) {
      return;
    }
    if (!trigger_) {
      return;
    }
    changeFSMExecState(WAIT_TARGET, "FSM");
    break;
  }

  case WAIT_TARGET: {
    if (!have_target_)
      return;
    else {
      changeFSMExecState(GEN_NEW_TRAJ, "FSM");
    }
    break;
  }

  case GEN_NEW_TRAJ: {
    start_pt_ = odom_pos_;
    start_vel_ = odom_vel_;
    start_acc_.setZero();

    // Safety: adjust start / goal if they sit inside inflated obstacles
    auto map = planner_manager_->grid_map_;
    if (map && map->getInflateOccupancy(start_pt_) > 0) {
      Eigen::Vector3d safe_pt;
      if (planner_manager_->getNearbySafePt(start_pt_, safe_pt_max_grid_, safe_pt)) {
        ROS_WARN("[FSM] Start point in obstacle! Adjusted by %.2fm",
                 (safe_pt - start_pt_).norm());
        start_pt_ = safe_pt;
      }
    }
    if (map && map->getInflateOccupancy(end_pt_) > 0) {
      Eigen::Vector3d safe_pt;
      if (planner_manager_->getNearbySafePt(end_pt_, safe_pt_max_grid_, safe_pt)) {
        ROS_WARN("[FSM] Goal in obstacle! Adjusted by %.2fm",
                 (safe_pt - end_pt_).norm());
        end_pt_ = safe_pt;
        // 通知 pub_goal / data_saver 目标已调整
        geometry_msgs::PoseStamped adjusted_goal;
        adjusted_goal.header.stamp = ros::Time::now();
        adjusted_goal.header.frame_id = "world";
        adjusted_goal.pose.position.x = end_pt_(0);
        adjusted_goal.pose.position.y = end_pt_(1);
        adjusted_goal.pose.position.z = end_pt_(2);
        double yaw = atan2(end_pt_(1) - odom_pos_(1), end_pt_(0) - odom_pos_(0));
        adjusted_goal.pose.orientation.z = sin(yaw / 2.0);
        adjusted_goal.pose.orientation.w = cos(yaw / 2.0);
        uav_actions_pub_.publish(adjusted_goal);
      }
    }

    // Already close enough to goal — skip planning, declare done
    if ((start_pt_ - end_pt_).norm() < arrive_thresh_) {
      ROS_INFO("[FSM] Already at goal (%.2fm < %.2fm), skipping planning.",
               (start_pt_ - end_pt_).norm(), arrive_thresh_);
      {
        std_msgs::Bool done_msg;
        done_msg.data = true;
        traj_done_pub_.publish(done_msg);
      }
      have_target_ = false;
      have_new_target_ = false;
      changeFSMExecState(WAIT_TARGET, "FSM");
      break;
    }

    // 4-stage cascade, each stage increases randomness
    bool success = false;
    static int consec_failures = 0;
    constexpr int MAX_CONSEC_FAILURES = 200; // ~2s at 10ms

    // Stage 1: polynomial init (straight line)
    success = callReboundReplan(true, false);

    // Stage 2: polynomial + adaptive random midpoint
    if (!success) {
      // Replace planner_manager's internal random mid-pt with adaptive one
      Eigen::Vector3d mid = planner_manager_->genAdaptiveRandomMidPt(start_pt_, end_pt_);
      std::vector<Eigen::Vector3d> wps = {start_pt_, mid, end_pt_};
      success = callReboundReplanWps(wps);
    }

    // Stage 3: pure random init
    if (!success)
      success = callReboundReplan(false, true);

    // Stage 4: ray-sampled safe path
    if (!success) {
      std::vector<Eigen::Vector3d> ray_path =
          planner_manager_->genRayInitPath(start_pt_, end_pt_);
      success = callReboundReplanWps(ray_path);
    }

    if (success) {
      consec_failures = 0;
      changeFSMExecState(EXEC_TRAJ, "FSM");
      flag_escape_emergency_ = true;
    } else {
      consec_failures++;
      if (consec_failures > MAX_CONSEC_FAILURES) {
        ROS_WARN("[FSM] GEN_NEW_TRAJ failed %d times. Abandoning unreachable goal (%d > %d).",
                 consec_failures, consec_failures, MAX_CONSEC_FAILURES);
        {
          std_msgs::Bool abandon_msg;
          abandon_msg.data = true;
          goal_abandoned_pub_.publish(abandon_msg);
        }
        consec_failures = 0;
        have_target_ = false;
        have_new_target_ = false;
        changeFSMExecState(WAIT_TARGET, "FSM");
      } else {
        changeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }
    }

    break;
  }

  case EXEC_TRAJ: {
    // Determine if need to replan

    ros::Time time_now = ros::Time::now();
    LocalTrajData *info = &planner_manager_->local_data_;
    double t_cur = (time_now - info->start_time_).toSec();
    t_cur = min(info->duration_, t_cur);
    Eigen::Vector3d pos = info->position_traj_.evaluateDeBoorT(t_cur);

    if (t_cur > info->duration_ - 1e-2) {
      {
        std_msgs::Bool done_msg;
        done_msg.data = true;
        traj_done_pub_.publish(done_msg);
      }
      have_target_ = false;
      changeFSMExecState(WAIT_TARGET, "FSM");
      return;
    }

    else if ((end_pt_ - pos).norm() < no_replan_thresh_) {
      // cout << "near end" << endl;
      return;
    }

    else if ((info->start_pos_ - pos).norm() < replan_thresh_) {
      // cout << "near start" << endl;
      return;
    }

    else {
      changeFSMExecState(REPLAN_TRAJ, "FSM");
    }

    break;
  }

  case REPLAN_TRAJ: {
    if (planFromCurrentTraj()) {
      changeFSMExecState(EXEC_TRAJ, "FSM");
    } else {
      changeFSMExecState(REPLAN_TRAJ, "FSM");
    }
    break;
  }

  case EMERGENCY_STOP: {

    // Avoiding repeated calls
    if (flag_escape_emergency_) {
      callEmergencyStop(odom_pos_);
    } else {
      if (odom_vel_.norm() < 0.1)
        changeFSMExecState(GEN_NEW_TRAJ, "FSM");
    }

    flag_escape_emergency_ = false;
    break;
  }
  }

  data_disp_.header.stamp = ros::Time::now();
  data_disp_pub_.publish(data_disp_);
}

void EGOReplanFSM::waypointCallback(const nav_msgs::PathConstPtr &msg) {
  if (msg->poses[0].pose.position.z < -0.1)
    return;

  cout << "Triggered!" << endl;
  trigger_ = true;
  init_pt_ = odom_pos_;

  bool success = false;
  end_pt_ << msg->poses[0].pose.position.x, msg->poses[0].pose.position.y, msg->poses[0].pose.position.z;

  success = planner_manager_->planGlobalTraj(odom_pos_, odom_vel_, Eigen::Vector3d::Zero(), end_pt_,
                                             Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  visualization_->displayGoalPoint(end_pt_, Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, 0);

  if (success) {
    // FSM
    end_vel_.setZero();
    have_target_ = true;
    have_new_target_ = true;

    if (exec_state_ == WAIT_TARGET)
      changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
    else if (exec_state_ == EXEC_TRAJ)
      changeFSMExecState(REPLAN_TRAJ, "TRIG");

    // Display
    constexpr double step_size_t = 0.1;
    int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
    vector<Eigen::Vector3d> gloabl_traj(i_end);
    for (int i = 0; i < i_end; i++) {
      gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
    }

    visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
  }

  else {
    ROS_ERROR("Unable to generate global trajectory!");
  }
}

void EGOReplanFSM::odometryCallback(const nav_msgs::OdometryConstPtr &msg) {
  odom_pos_(0) = msg->pose.pose.position.x;
  odom_pos_(1) = msg->pose.pose.position.y;
  odom_pos_(2) = msg->pose.pose.position.z;

  odom_vel_(0) = msg->twist.twist.linear.x;
  odom_vel_(1) = msg->twist.twist.linear.y;
  odom_vel_(2) = msg->twist.twist.linear.z;

  // odom_acc_ = estimateAcc( msg );

  odom_orient_.w() = msg->pose.pose.orientation.w;
  odom_orient_.x() = msg->pose.pose.orientation.x;
  odom_orient_.y() = msg->pose.pose.orientation.y;
  odom_orient_.z() = msg->pose.pose.orientation.z;

  have_odom_ = true;
}

void EGOReplanFSM::checkCollisionCallback(const ros::TimerEvent &e) {
  LocalTrajData *info = &planner_manager_->local_data_;
  auto map = planner_manager_->grid_map_;

  if (exec_state_ == WAIT_TARGET || info->start_time_.toSec() < 1e-5)
    return;

  // Check trajectory
  constexpr double time_step = 0.01;
  double t_cur = (ros::Time::now() - info->start_time_).toSec();
  double t_2_3 = info->duration_ * 2 / 3;
  
  for (double t = t_cur; t < info->duration_; t += time_step) {

    if (t_cur < t_2_3 && t >= t_2_3) {
      // If t_cur < t_2_3, only the first 2/3 partition of the
      // trajectory is considered valid and will get checked.
      break;
    }

    if (map->getInflateOccupancy(info->position_traj_.evaluateDeBoorT(t))) {

      if (planFromCurrentTraj()) { // Make a chance
        changeFSMExecState(EXEC_TRAJ, "SAFETY");
        return;
      }

      else {
        if (t - t_cur < emergency_time_) { // emergency time = 0.8s 
          ROS_WARN("Suddenly discovered obstacles. emergency stop! time=%f", t - t_cur);
          changeFSMExecState(EMERGENCY_STOP, "SAFETY");
        }

        else {
          // ROS_WARN("current traj in collision, replan.");
          changeFSMExecState(REPLAN_TRAJ, "SAFETY");
        }
        return;
      }

      break;
    }
  }
}

//
// Helper Function
//

bool EGOReplanFSM::callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj) {

  // Main API between FSM and Rebound Replan

  getLocalTarget();

  bool plan_success =
      planner_manager_->reboundReplan(start_pt_, start_vel_, start_acc_, local_target_pt_, local_target_vel_,
                                      (have_new_target_ || flag_use_poly_init), flag_randomPolyTraj);
  have_new_target_ = false;
  

  if (plan_success) {

    // Pub b-spline 
    LocalTrajData *info = &planner_manager_->local_data_;

    ego_planner::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i) {
      geometry_msgs::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();
    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i) {
      bspline.knots.push_back(knots(i));
    }

    bspline_pub_.publish(bspline);

    // Display
    visualization_->displayOptimalList(info->position_traj_.get_control_points(), 0);
  }

  return plan_success;
}

bool EGOReplanFSM::callReboundReplanWps(const std::vector<Eigen::Vector3d> &waypoints) {
  // Like callReboundReplan but uses explicit waypoints (from ray sampling / adaptive mid-pt)
  getLocalTarget();

  bool plan_success = planner_manager_->reboundReplanWps(
      start_pt_, start_vel_, start_acc_, local_target_pt_, local_target_vel_, waypoints);
  have_new_target_ = false;

  if (plan_success) {
    LocalTrajData *info = &planner_manager_->local_data_;

    ego_planner::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i) {
      geometry_msgs::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();
    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i) {
      bspline.knots.push_back(knots(i));
    }

    bspline_pub_.publish(bspline);
    visualization_->displayOptimalList(info->position_traj_.get_control_points(), 0);
  }

  return plan_success;
}

bool EGOReplanFSM::callEmergencyStop(Eigen::Vector3d stop_pos) {

  planner_manager_->EmergencyStop(stop_pos);

  auto info = &planner_manager_->local_data_;

  /* publish traj */
  ego_planner::Bspline bspline;
  bspline.order = 3;
  bspline.start_time = info->start_time_;
  bspline.traj_id = info->traj_id_;

  Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
  bspline.pos_pts.reserve(pos_pts.cols());
  for (int i = 0; i < pos_pts.cols(); ++i) {
    geometry_msgs::Point pt;
    pt.x = pos_pts(0, i);
    pt.y = pos_pts(1, i);
    pt.z = pos_pts(2, i);
    bspline.pos_pts.push_back(pt);
  }

  Eigen::VectorXd knots = info->position_traj_.getKnot();
  bspline.knots.reserve(knots.rows());
  for (int i = 0; i < knots.rows(); ++i) {
    bspline.knots.push_back(knots(i));
  }

  bspline_pub_.publish(bspline);

  return true;
}

bool EGOReplanFSM::planFromCurrentTraj() {

  // Plan new trajectory from current state if trigger replanning

  ros::Time time_now = ros::Time::now();
  LocalTrajData *info = &planner_manager_->local_data_;
  double t_cur = (time_now - info->start_time_).toSec();

  start_pt_ = info->position_traj_.evaluateDeBoorT(t_cur);
  start_vel_ = info->velocity_traj_.evaluateDeBoorT(t_cur);
  start_acc_ = info->acceleration_traj_.evaluateDeBoorT(t_cur);

  bool success = callReboundReplan(false, false);

  if (!success) {
    success = callReboundReplan(true, false);
    // changeFSMExecState(EXEC_TRAJ, "FSM");
    if (!success) {
      success = callReboundReplan(true, true);
      if (!success) {
        return false;
      }
    }
  }

  return true;
}

void EGOReplanFSM::getLocalTarget() {

  // Get local target from global trajectory

  double t;

  double t_step = planning_horizen_ / 20 / planner_manager_->pp_.max_vel_;
  double dist_min = 9999, dist_min_t = 0.0;

  // Get pos of local target 
  for (t = planner_manager_->global_data_.last_progress_time_; t < planner_manager_->global_data_.global_duration_;
       t += t_step) {

    Eigen::Vector3d pos_t = planner_manager_->global_data_.getPosition(t);
    double dist = (pos_t - start_pt_).norm();

    if (t < planner_manager_->global_data_.last_progress_time_ + 1e-5 && dist > planning_horizen_) {
      ROS_ERROR("last_progress_time_ ERROR !");
      ROS_ERROR("last_progress_time_ ERROR !");
      ROS_ERROR("last_progress_time_ ERROR !");
      return;
    }

    if (dist < dist_min) {
      dist_min = dist;
      dist_min_t = t;
    }

    if (dist >= planning_horizen_) {
      local_target_pt_ = pos_t;
      planner_manager_->global_data_.last_progress_time_ = dist_min_t;
      break;
    }
  }

  if (t > planner_manager_->global_data_.global_duration_) {
    local_target_pt_ = end_pt_;
  }

  // Get vel of local target 
  if ((end_pt_ - local_target_pt_).norm() <
      pow(planner_manager_->pp_.max_vel_, 2) / (2 * planner_manager_->pp_.max_acc_)) {
    local_target_vel_ = Eigen::Vector3d::Zero();
  }

  else {
    local_target_vel_ = planner_manager_->global_data_.getVelocity(t);
  }
}

std::pair<int, EGOReplanFSM::FSM_EXEC_STATE> EGOReplanFSM::timesOfConsecutiveStateCalls() {
  return std::pair<int, FSM_EXEC_STATE>(continously_called_times_, exec_state_);
}

void EGOReplanFSM::planGlobalTrajbyGivenWps() {
  std::vector<Eigen::Vector3d> wps(waypoint_num_);
  for (int i = 0; i < waypoint_num_; i++) {
    wps[i](0) = waypoints_[i][0];
    wps[i](1) = waypoints_[i][1];
    wps[i](2) = waypoints_[i][2];
    end_pt_ = wps.back();
  }

  // Get waypoints of global reference trajectory
  bool success = planner_manager_->planGlobalTrajWaypoints(odom_pos_, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                                           wps, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  for (size_t i = 0; i < (size_t)waypoint_num_; i++) {
    visualization_->displayGoalPoint(wps[i], Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, i);
    ros::Duration(0.001).sleep();
  }

  if (success) {
    // FSM
    end_vel_.setZero();
    have_target_ = true;
    have_new_target_ = true;
    changeFSMExecState(GEN_NEW_TRAJ, "TRIG");

    // Display
    constexpr double step_size_t = 0.1;
    int i_end = std::floor(planner_manager_->global_data_.global_duration_ / step_size_t);

    std::vector<Eigen::Vector3d> gloabl_traj(i_end);
    for (int i = 0; i < i_end; i++) {
      gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
    }

    ros::Duration(0.001).sleep();
    visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    ros::Duration(0.001).sleep();
  } else {
    ROS_ERROR("Unable to generate global trajectory!");
  }
}

void EGOReplanFSM::changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call) {
  if (new_state == exec_state_)
    continously_called_times_++;
  else
    continously_called_times_ = 1;

  static string state_str[7] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP"};
  int pre_s = int(exec_state_);
  exec_state_ = new_state;
  cout << "[" + pos_call + "]: from " + state_str[pre_s] + " to " + state_str[int(new_state)] << endl;
}

void EGOReplanFSM::printFSMExecState() {
  static string state_str[7] = {"INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ", "EXEC_TRAJ", "EMERGENCY_STOP"};

  cout << "[FSM]: state: " + state_str[int(exec_state_)] << endl;
}

} // namespace ego_planner
