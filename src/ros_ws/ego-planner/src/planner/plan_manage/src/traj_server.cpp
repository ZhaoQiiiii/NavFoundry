#include "bspline_opt/uniform_bspline.h"
#include "ego_planner/Bspline.h"
#include "nav_msgs/Odometry.h"
#include "quadrotor_msgs/PositionCommand.h"
#include "std_msgs/Empty.h"
#include "std_msgs/Float64.h"
#include "visualization_msgs/Marker.h"
#include <perception_utils/perception_utils.h>
#include <ros/ros.h>
#include <cmath>

ros::Publisher pos_cmd_pub;
ros::Publisher cmd_vis_pub;

quadrotor_msgs::PositionCommand cmd;
double pos_gain[3] = {0, 0, 0};
double vel_gain[3] = {0, 0, 0};

using ego_planner::UniformBspline;
using ego_planner::PerceptionUtils;

bool receive_traj_ = false;
vector<UniformBspline> traj_;
double traj_duration_;
ros::Time start_time_;
int traj_id_;

// yaw control
double last_yaw_, last_yaw_dot_;
double time_forward_;

// Yaw rate/acceleration limits (rad/s, rad/s^2), loaded from ROS params
double yaw_vel_limit_ = M_PI / 4.0;   // 45 deg/s default
double yaw_acc_limit_ = M_PI / 3.0;   // 60 deg/s^2 default

// Direct yaw command (for in-place rotation)
bool has_yaw_cmd_ = false;
double desired_yaw_ = 0.0;

// Odom tracking for hover position (used during in-place rotation)
Eigen::Vector3d hover_pos_(0, 0, 0);
bool has_hover_pos_ = false;

// FOV visualization
shared_ptr<PerceptionUtils> percep_utils_;

void bsplineCallback(ego_planner::BsplineConstPtr msg) {
  // parse pos traj

  Eigen::MatrixXd pos_pts(3, msg->pos_pts.size());

  Eigen::VectorXd knots(msg->knots.size());
  for (size_t i = 0; i < msg->knots.size(); ++i) {
    knots(i) = msg->knots[i];
  }

  for (size_t i = 0; i < msg->pos_pts.size(); ++i) {
    pos_pts(0, i) = msg->pos_pts[i].x;
    pos_pts(1, i) = msg->pos_pts[i].y;
    pos_pts(2, i) = msg->pos_pts[i].z;
  }

  UniformBspline pos_traj(pos_pts, msg->order, 0.1);
  pos_traj.setKnot(knots);

  // parse yaw traj

  // Eigen::MatrixXd yaw_pts(msg->yaw_pts.size(), 1);
  // for (int i = 0; i < msg->yaw_pts.size(); ++i) {
  //   yaw_pts(i, 0) = msg->yaw_pts[i];
  // }

  // UniformBspline yaw_traj(yaw_pts, msg->order, msg->yaw_dt);

  start_time_ = msg->start_time;
  traj_id_ = msg->traj_id;

  traj_.clear();
  traj_.push_back(pos_traj);
  traj_.push_back(traj_[0].getDerivative());
  traj_.push_back(traj_[1].getDerivative());

  traj_duration_ = traj_[0].getTimeSum();

  bool is_first_traj = !receive_traj_;
  receive_traj_ = true;
  if (is_first_traj) {
    has_yaw_cmd_ = false;  // 首次轨迹消费预对准 yaw 指令，replan 不重复消费
  }
}

std::pair<double, double> calculate_yaw(double t_cur, Eigen::Vector3d &pos, ros::Time &time_now,
                                        ros::Time &time_last) {
  constexpr double PI = 3.1415926;
  constexpr double YAW_DOT_MAX_PER_SEC = PI;
  // constexpr double YAW_DOT_DOT_MAX_PER_SEC = PI;
  std::pair<double, double> yaw_yawdot(0, 0);
  double yaw = 0;
  double yawdot = 0;

  Eigen::Vector3d dir = t_cur + time_forward_ <= traj_duration_
                            ? traj_[0].evaluateDeBoorT(t_cur + time_forward_) - pos
                            : traj_[0].evaluateDeBoorT(traj_duration_) - pos;
  double yaw_temp = dir.norm() > 0.1 ? atan2(dir(1), dir(0)) : last_yaw_;
  double max_yaw_change = YAW_DOT_MAX_PER_SEC * (time_now - time_last).toSec();
  if (yaw_temp - last_yaw_ > PI) {
    if (yaw_temp - last_yaw_ - 2 * PI < -max_yaw_change) {
      yaw = last_yaw_ - max_yaw_change;
      if (yaw < -PI)
        yaw += 2 * PI;

      yawdot = -YAW_DOT_MAX_PER_SEC;
    } else {
      yaw = yaw_temp;
      if (yaw - last_yaw_ > PI)
        yawdot = -YAW_DOT_MAX_PER_SEC;
      else
        yawdot = (yaw_temp - last_yaw_) / (time_now - time_last).toSec();
    }
  } else if (yaw_temp - last_yaw_ < -PI) {
    if (yaw_temp - last_yaw_ + 2 * PI > max_yaw_change) {
      yaw = last_yaw_ + max_yaw_change;
      if (yaw > PI)
        yaw -= 2 * PI;

      yawdot = YAW_DOT_MAX_PER_SEC;
    } else {
      yaw = yaw_temp;
      if (yaw - last_yaw_ < -PI)
        yawdot = YAW_DOT_MAX_PER_SEC;
      else
        yawdot = (yaw_temp - last_yaw_) / (time_now - time_last).toSec();
    }
  } else {
    if (yaw_temp - last_yaw_ < -max_yaw_change) {
      yaw = last_yaw_ - max_yaw_change;
      if (yaw < -PI)
        yaw += 2 * PI;

      yawdot = -YAW_DOT_MAX_PER_SEC;
    } else if (yaw_temp - last_yaw_ > max_yaw_change) {
      yaw = last_yaw_ + max_yaw_change;
      if (yaw > PI)
        yaw -= 2 * PI;

      yawdot = YAW_DOT_MAX_PER_SEC;
    } else {
      yaw = yaw_temp;
      if (yaw - last_yaw_ > PI)
        yawdot = -YAW_DOT_MAX_PER_SEC;
      else if (yaw - last_yaw_ < -PI)
        yawdot = YAW_DOT_MAX_PER_SEC;
      else
        yawdot = (yaw_temp - last_yaw_) / (time_now - time_last).toSec();
    }
  }

  if (fabs(yaw - last_yaw_) <= max_yaw_change)
    yaw = 0.5 * last_yaw_ + 0.5 * yaw; // nieve LPF
  yawdot = 0.5 * last_yaw_dot_ + 0.5 * yawdot;
  last_yaw_ = yaw;
  last_yaw_dot_ = yawdot;

  yaw_yawdot.first = yaw;
  yaw_yawdot.second = yawdot;

  return yaw_yawdot;
}

void drawFOV(const std::vector<Eigen::Vector3d> &list1, const std::vector<Eigen::Vector3d> &list2,
             ros::Publisher &pub, double r = 1.0, double g = 0.0, double b = 0.0);

void odomCallback(const nav_msgs::OdometryConstPtr &msg) {
    hover_pos_(0) = msg->pose.pose.position.x;
    hover_pos_(1) = msg->pose.pose.position.y;
    hover_pos_(2) = msg->pose.pose.position.z;
    has_hover_pos_ = true;
}

void yawCmdCallback(const std_msgs::Float64ConstPtr &msg) {
    desired_yaw_ = msg->data;
    has_yaw_cmd_ = true;
    ROS_INFO("[Traj server]: Received yaw cmd: %.2f rad (%.1f deg)", desired_yaw_, desired_yaw_ * 180.0 / M_PI);
}

// Trapezoidal yaw step toward `desired_yaw_`. Returns true once the target
// is within ~0.6 deg AND the current yaw_dot is at rest, so the caller can
// clear `has_yaw_cmd_`. Updates `last_yaw_`/`last_yaw_dot_` in place.
bool stepYawTrapezoid(double dt) {
    constexpr double POS_EPS = 0.01;  // ~0.6 deg
    constexpr double VEL_EPS = 0.02;  // rad/s

    double d_yaw = desired_yaw_ - last_yaw_;
    if (d_yaw > M_PI) d_yaw -= 2 * M_PI;
    if (d_yaw < -M_PI) d_yaw += 2 * M_PI;

    // Distance we'd cover decelerating to rest from current velocity.
    double stop_dist = (last_yaw_dot_ * last_yaw_dot_) / (2.0 * yaw_acc_limit_);
    if (last_yaw_dot_ < 0) stop_dist = -stop_dist;
    double d_remain = d_yaw - stop_dist;

    // Cruise speed that respects both vel cap and "decelerate-to-zero".
    double yaw_dot_target;
    if (std::fabs(d_remain) < 1e-3) {
        yaw_dot_target = 0.0;
    } else if (d_remain > 0) {
        yaw_dot_target = std::min(yaw_vel_limit_, std::sqrt(2.0 * yaw_acc_limit_ * d_remain));
    } else {
        yaw_dot_target = -std::min(yaw_vel_limit_, std::sqrt(2.0 * yaw_acc_limit_ * (-d_remain)));
    }

    // Acceleration-limited ramp toward yaw_dot_target.
    double max_dv = yaw_acc_limit_ * dt;
    double dv = yaw_dot_target - last_yaw_dot_;
    if (dv > max_dv) dv = max_dv;
    if (dv < -max_dv) dv = -max_dv;
    double yaw_dot = last_yaw_dot_ + dv;
    if (yaw_dot > yaw_vel_limit_) yaw_dot = yaw_vel_limit_;
    if (yaw_dot < -yaw_vel_limit_) yaw_dot = -yaw_vel_limit_;

    double yaw = last_yaw_ + yaw_dot * dt;
    if (yaw > M_PI) yaw -= 2 * M_PI;
    if (yaw < -M_PI) yaw += 2 * M_PI;

    last_yaw_ = yaw;
    last_yaw_dot_ = yaw_dot;

    return std::fabs(d_yaw) < POS_EPS && std::fabs(yaw_dot) < VEL_EPS;
}

void cmdCallback(const ros::TimerEvent &e) {
  /* Handle in-place yaw rotation when no trajectory is active */
  if (!receive_traj_) {
    if (!has_yaw_cmd_ || !has_hover_pos_)
      return;

    static ros::Time time_last_yaw;
    static bool time_last_yaw_init = false;
    if (!time_last_yaw_init) {
      time_last_yaw = ros::Time::now();
      time_last_yaw_init = true;
    }
    double dt = (ros::Time::now() - time_last_yaw).toSec();
    if (dt < 1e-4 || dt > 1.0) dt = 0.01;
    time_last_yaw = ros::Time::now();

    if (stepYawTrapezoid(dt)) {
      has_yaw_cmd_ = false;
      ROS_INFO("[Traj server]: Yaw reached target (pre-trajectory).");
    }

    ros::Time time_now = ros::Time::now();
    cmd.header.stamp = time_now;
    cmd.header.frame_id = "world";
    cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
    cmd.trajectory_id = traj_id_;
    cmd.position.x = hover_pos_(0);
    cmd.position.y = hover_pos_(1);
    cmd.position.z = hover_pos_(2);
    cmd.velocity.x = 0; cmd.velocity.y = 0; cmd.velocity.z = 0;
    cmd.acceleration.x = 0; cmd.acceleration.y = 0; cmd.acceleration.z = 0;
    cmd.yaw = last_yaw_;
    cmd.yaw_dot = last_yaw_dot_;
    pos_cmd_pub.publish(cmd);
    return;
  }

  ros::Time time_now = ros::Time::now();
  double t_cur = (time_now - start_time_).toSec();

  Eigen::Vector3d pos(Eigen::Vector3d::Zero()), vel(Eigen::Vector3d::Zero()),
      acc(Eigen::Vector3d::Zero()), pos_f;
  std::pair<double, double> yaw_yawdot(0, 0);

  static ros::Time time_last = ros::Time::now();
  if (t_cur < traj_duration_ && t_cur >= 0.0) {
    pos = traj_[0].evaluateDeBoorT(t_cur);
    vel = traj_[1].evaluateDeBoorT(t_cur);
    acc = traj_[2].evaluateDeBoorT(t_cur);

    /*** calculate yaw ***/
    yaw_yawdot = calculate_yaw(t_cur, pos, time_now, time_last);
    /*** calculate yaw ***/

    double tf = min(traj_duration_, t_cur + 2.0);
    pos_f = traj_[0].evaluateDeBoorT(tf);
  } else if (t_cur >= traj_duration_) {
    /* hover when finish traj_ */
    pos = traj_[0].evaluateDeBoorT(traj_duration_);
    vel.setZero();
    acc.setZero();

    double dt_hover = (time_now - time_last).toSec();
    if (dt_hover < 1e-4) dt_hover = 0.01;

    if (has_yaw_cmd_) {
      if (stepYawTrapezoid(dt_hover)) {
        has_yaw_cmd_ = false;
        ROS_INFO("[Traj server]: Yaw reached target (hover).");
      }
      yaw_yawdot.first = last_yaw_;
      yaw_yawdot.second = last_yaw_dot_;
    } else {
      last_yaw_dot_ = 0.0;
      yaw_yawdot.first = last_yaw_;
      yaw_yawdot.second = 0;
    }

    pos_f = pos;
  } else {
    cout << "[Traj server]: invalid time." << endl;
  }
  time_last = time_now;

  cmd.header.stamp = time_now;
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

  cmd.yaw = yaw_yawdot.first;
  cmd.yaw_dot = yaw_yawdot.second;

  last_yaw_ = cmd.yaw;

  pos_cmd_pub.publish(cmd);

  // FOV visualization
  percep_utils_->setPose(pos, yaw_yawdot.first);
  vector<Eigen::Vector3d> l1, l2;
  percep_utils_->getFOV(l1, l2);
  drawFOV(l1, l2, cmd_vis_pub);
}

void drawFOV(const std::vector<Eigen::Vector3d> &list1, const std::vector<Eigen::Vector3d> &list2,
             ros::Publisher &pub, double r, double g, double b) {
  visualization_msgs::Marker mk;
  mk.header.frame_id = "world";
  mk.header.stamp = ros::Time::now();
  mk.id = 0;
  mk.ns = "current_pose";
  mk.type = visualization_msgs::Marker::LINE_LIST;
  mk.pose.orientation.x = 0.0;
  mk.pose.orientation.y = 0.0;
  mk.pose.orientation.z = 0.0;
  mk.pose.orientation.w = 1.0;
  mk.color.r = r;
  mk.color.g = g;
  mk.color.b = b;
  mk.color.a = 1.0;
  mk.scale.x = 0.04;
  mk.scale.y = 0.04;
  mk.scale.z = 0.04;

  // Clean old marker
  mk.action = visualization_msgs::Marker::DELETE;
  pub.publish(mk);

  if (list1.size() == 0)
    return;

  // Pub new marker
  geometry_msgs::Point pt;
  for (int i = 0; i < int(list1.size()); ++i) {
    pt.x = list1[i](0);
    pt.y = list1[i](1);
    pt.z = list1[i](2);
    mk.points.push_back(pt);

    pt.x = list2[i](0);
    pt.y = list2[i](1);
    pt.z = list2[i](2);
    mk.points.push_back(pt);
  }
  mk.action = visualization_msgs::Marker::ADD;
  pub.publish(mk);
}

int main(int argc, char **argv) {
  ros::init(argc, argv, "traj_server");
  ros::NodeHandle node;
  ros::NodeHandle nh("~");

  ros::Subscriber bspline_sub = node.subscribe("planning/bspline", 10, bsplineCallback);
  ros::Subscriber yaw_cmd_sub = node.subscribe("/planning/yaw_cmd", 10, yawCmdCallback);
  ros::Subscriber odom_sub = node.subscribe("/odom_world", 10, odomCallback);

  pos_cmd_pub = node.advertise<quadrotor_msgs::PositionCommand>("/position_cmd", 50);
  cmd_vis_pub = node.advertise<visualization_msgs::Marker>("planning/position_cmd_vis", 10);

  ros::Timer cmd_timer = node.createTimer(ros::Duration(0.01), cmdCallback);

  /* control parameter */
  cmd.kx[0] = pos_gain[0];
  cmd.kx[1] = pos_gain[1];
  cmd.kx[2] = pos_gain[2];

  cmd.kv[0] = vel_gain[0];
  cmd.kv[1] = vel_gain[1];
  cmd.kv[2] = vel_gain[2];

  nh.param("traj_server/time_forward", time_forward_, -1.0);
  last_yaw_ = 0.0;
  last_yaw_dot_ = 0.0;

  // Gentle in-place rotation limits
  double max_yaw_vel_deg = 45.0;
  double max_yaw_acc_deg = 60.0;
  nh.param("traj_server/max_yaw_vel", max_yaw_vel_deg, max_yaw_vel_deg);
  nh.param("traj_server/max_yaw_acc", max_yaw_acc_deg, max_yaw_acc_deg);
  yaw_vel_limit_ = std::fabs(max_yaw_vel_deg) * M_PI / 180.0;
  yaw_acc_limit_ = std::fabs(max_yaw_acc_deg) * M_PI / 180.0;
  if (yaw_vel_limit_ < 1e-3) yaw_vel_limit_ = M_PI / 4.0;
  if (yaw_acc_limit_ < 1e-3) yaw_acc_limit_ = M_PI / 3.0;

  // Init PerceptionUtils for FOV visualization
  percep_utils_.reset(new PerceptionUtils(node));

  ros::Duration(1.0).sleep();

  ROS_WARN("[Traj server]: ready. (yaw_cmd subscriber active on /planning/yaw_cmd)");

  ros::spin();

  return 0;
}