#include <plan_manage/planner_manager.h>
#include <thread>

namespace ego_planner {

EGOPlannerManager::EGOPlannerManager() {}

EGOPlannerManager::~EGOPlannerManager() { std::cout << "des manager" << std::endl; }

//
// Main API
//

void EGOPlannerManager::initPlanModules(ros::NodeHandle &nh, PlanningVisualization::Ptr vis) {

  nh.param("manager/max_vel", pp_.max_vel_, -1.0);
  nh.param("manager/max_acc", pp_.max_acc_, -1.0);
  nh.param("manager/max_jerk", pp_.max_jerk_, -1.0);
  nh.param("manager/feasibility_tolerance", pp_.feasibility_tolerance_, 0.0);
  nh.param("manager/control_points_distance", pp_.ctrl_pt_dist, -1.0);
  nh.param("manager/planning_horizon", pp_.planning_horizen_, 5.0);

  local_data_.traj_id_ = 0;
  grid_map_.reset(new GridMap);
  grid_map_->initMap(nh);

  bspline_optimizer_rebound_.reset(new BsplineOptimizer);
  bspline_optimizer_rebound_->setParam(nh);
  bspline_optimizer_rebound_->setEnvironment(grid_map_);
  bspline_optimizer_rebound_->a_star_.reset(new AStar);
  bspline_optimizer_rebound_->a_star_->initGridMap(grid_map_, Eigen::Vector3i(100, 100, 100));

  visualization_ = vis;
}

bool EGOPlannerManager::planGlobalTraj(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel,
                                       const Eigen::Vector3d &start_acc, const Eigen::Vector3d &end_pos,
                                       const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc) {
  //
  // Generate global reference trajectory for MANUAL_TARGET
  //

  // Get initial waypoints
  vector<Eigen::Vector3d> points;
  points.push_back(start_pos);
  points.push_back(end_pos);

  // Insert intermediate points if too far
  vector<Eigen::Vector3d> inter_points;
  const double dist_thresh = 4.0;

  for (size_t i = 0; i < points.size() - 1; ++i) {
    inter_points.push_back(points.at(i));
    double dist = (points.at(i + 1) - points.at(i)).norm();

    if (dist > dist_thresh) {
      int id_num = floor(dist / dist_thresh) + 1;

      for (int j = 1; j < id_num; ++j) {
        Eigen::Vector3d inter_pt = points.at(i) * (1.0 - double(j) / id_num) + points.at(i + 1) * double(j) / id_num;
        inter_points.push_back(inter_pt);
      }
    }
  }

  inter_points.push_back(points.back());

  // Write position matrix
  int pt_num = inter_points.size();
  Eigen::MatrixXd pos(3, pt_num);
  for (int i = 0; i < pt_num; ++i)
    pos.col(i) = inter_points[i];

  Eigen::Vector3d zero(0, 0, 0);
  Eigen::VectorXd time(pt_num - 1);
  for (int i = 0; i < pt_num - 1; ++i) {
    time(i) = (pos.col(i + 1) - pos.col(i)).norm() / (pp_.max_vel_);
  }

  time(0) *= 2.0;
  time(time.rows() - 1) *= 2.0;

  PolynomialTraj gl_traj;
  if (pos.cols() >= 3)
    gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, end_vel, start_acc, end_acc, time);
  else if (pos.cols() == 2)
    gl_traj = PolynomialTraj::one_segment_traj_gen(start_pos, start_vel, start_acc, end_pos, end_vel, end_acc, time(0));
  else
    return false;

  auto time_now = ros::Time::now();
  global_data_.setGlobalTraj(gl_traj, time_now);

  return true;
}

bool EGOPlannerManager::planGlobalTrajWaypoints(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel,
                                                const Eigen::Vector3d &start_acc,
                                                const std::vector<Eigen::Vector3d> &waypoints,
                                                const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc) {
  //
  // Generate global reference trajectory for PRESET_TARGET
  //

  // Get initial waypoints
  vector<Eigen::Vector3d> points;
  points.push_back(start_pos);

  for (size_t wp_i = 0; wp_i < waypoints.size(); wp_i++) {
    points.push_back(waypoints[wp_i]);
  }

  double total_len = 0;
  total_len += (start_pos - waypoints[0]).norm();
  for (size_t i = 0; i < waypoints.size() - 1; i++) {
    total_len += (waypoints[i + 1] - waypoints[i]).norm();
  }

  // Insert intermediate points if too far
  vector<Eigen::Vector3d> inter_points;
  double dist_thresh = max(total_len / 8, 4.0);

  for (size_t i = 0; i < points.size() - 1; ++i) {
    inter_points.push_back(points.at(i));
    double dist = (points.at(i + 1) - points.at(i)).norm();

    if (dist > dist_thresh) {
      int id_num = floor(dist / dist_thresh) + 1;

      for (int j = 1; j < id_num; ++j) {
        Eigen::Vector3d inter_pt = points.at(i) * (1.0 - double(j) / id_num) + points.at(i + 1) * double(j) / id_num;
        inter_points.push_back(inter_pt);
      }
    }
  }

  inter_points.push_back(points.back());

  // Write position matrix
  int pt_num = inter_points.size();
  Eigen::MatrixXd pos(3, pt_num);
  for (int i = 0; i < pt_num; ++i) {
    pos.col(i) = inter_points[i];
  }

  Eigen::Vector3d zero(0, 0, 0);
  Eigen::VectorXd time(pt_num - 1);
  for (int i = 0; i < pt_num - 1; ++i) {
    time(i) = (pos.col(i + 1) - pos.col(i)).norm() / (pp_.max_vel_);
  }

  time(0) *= 2.0;
  time(time.rows() - 1) *= 2.0;

  PolynomialTraj gl_traj;
  if (pos.cols() >= 3)
    gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, end_vel, start_acc, end_acc, time);
  else if (pos.cols() == 2)
    gl_traj =
        PolynomialTraj::one_segment_traj_gen(start_pos, start_vel, start_acc, pos.col(1), end_vel, end_acc, time(0));
  else
    return false;

  auto time_now = ros::Time::now();
  global_data_.setGlobalTraj(gl_traj, time_now);

  return true;
}

bool EGOPlannerManager::reboundReplan(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel, Eigen::Vector3d start_acc,
                                      Eigen::Vector3d local_target_pt, Eigen::Vector3d local_target_vel,
                                      bool flag_polyInit, bool flag_randomPolyTraj) {

  static int count = 0;
  std::cout << endl << "[rebo replan]: -------------------------------------" << count++ << std::endl;

  cout.precision(3);
  cout << "start: " << start_pt.transpose() << ", " << start_vel.transpose() << "\ngoal:" << local_target_pt.transpose()
       << ", " << local_target_vel.transpose() << endl;

  if ((start_pt - local_target_pt).norm() < 0.2) {
    cout << "Close to goal" << endl;
    continous_failures_count_++;
    return false;
  }

  //
  // STEP 1: Init
  //

  ros::Time t_start = ros::Time::now();
  ros::Duration t_init, t_opt, t_refine;

  // Preset initial interval time between ctrl points
  double ts = (start_pt - local_target_pt).norm() > 0.1 ? pp_.ctrl_pt_dist / pp_.max_vel_ * 1.2
                                                        : pp_.ctrl_pt_dist / pp_.max_vel_ * 5;

  // Get initial path from start to local target
  vector<Eigen::Vector3d> point_set, start_end_derivatives;
  static bool flag_first_call = true, flag_force_polynomial = false;
  bool flag_regenerate = false;

  do {
    point_set.clear();
    start_end_derivatives.clear();
    flag_regenerate = false;

    // Get initial path from min-snap trajectory.
    if (flag_first_call || flag_polyInit || flag_force_polynomial) {

      // It happens in (get new target) or (replan second or third call)

      flag_first_call = false;
      flag_force_polynomial = false;
      // flag_polyInit = have_new_target_ || flag_use_poly_init

      double dist = (start_pt - local_target_pt).norm();
      double time = pow(pp_.max_vel_, 2) / pp_.max_acc_ > dist
                        ? sqrt(dist / pp_.max_acc_)
                        : (dist - pow(pp_.max_vel_, 2) / pp_.max_acc_) / pp_.max_vel_ + 2 * pp_.max_vel_ / pp_.max_acc_;

      PolynomialTraj gl_traj;

      if (!flag_randomPolyTraj) { // Generate min-snap trajectory directly.
        gl_traj = PolynomialTraj::one_segment_traj_gen(start_pt, start_vel, start_acc, local_target_pt,
                                                       local_target_vel, Eigen::Vector3d::Zero(), time);
      }

      else { // Generate min-snap trajectory randomly.
        Eigen::Vector3d horizen_dir = ((start_pt - local_target_pt).cross(Eigen::Vector3d(0, 0, 1))).normalized();
        Eigen::Vector3d vertical_dir = ((start_pt - local_target_pt).cross(horizen_dir)).normalized();
        Eigen::Vector3d random_inserted_pt =
            (start_pt + local_target_pt) / 2 +
            (((double)rand()) / RAND_MAX - 0.5) * (start_pt - local_target_pt).norm() * horizen_dir * 0.8 *
                (-0.978 / (continous_failures_count_ + 0.989) + 0.989) +
            (((double)rand()) / RAND_MAX - 0.5) * (start_pt - local_target_pt).norm() * vertical_dir * 0.4 *
                (-0.978 / (continous_failures_count_ + 0.989) + 0.989);
        Eigen::MatrixXd pos(3, 3);
        pos.col(0) = start_pt;
        pos.col(1) = random_inserted_pt;
        pos.col(2) = local_target_pt;
        Eigen::VectorXd t(2);
        t(0) = t(1) = time / 2;
        gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, local_target_vel, start_acc, Eigen::Vector3d::Zero(), t);
      }

      // Sample waypoints from min-snap trajectory
      double t;
      bool flag_too_far;
      ts *= 1.5;

      do {
        ts /= 1.5;
        point_set.clear();
        flag_too_far = false;

        Eigen::Vector3d last_pt = gl_traj.evaluate(0);
        for (t = 0; t < time; t += ts) {
          Eigen::Vector3d pt = gl_traj.evaluate(t);
          if ((last_pt - pt).norm() > pp_.ctrl_pt_dist * 1.5) {
            flag_too_far = true;
            break;
          }
          last_pt = pt;
          point_set.push_back(pt);
        }

      } while (flag_too_far || point_set.size() < 7); // To make sure the initial path has enough points.

      t -= ts;
      start_end_derivatives.push_back(gl_traj.evaluateVel(0));
      start_end_derivatives.push_back(local_target_vel);
      start_end_derivatives.push_back(gl_traj.evaluateAcc(0));
      start_end_derivatives.push_back(gl_traj.evaluateAcc(t));
    }

    else { // Get initial path from previous trajectory.

      // It happens in (replan first call)

      double t;
      double t_cur = (ros::Time::now() - local_data_.start_time_).toSec();

      vector<double> pseudo_arc_length;
      vector<Eigen::Vector3d> segment_point;
      pseudo_arc_length.push_back(0.0);
      for (t = t_cur; t < local_data_.duration_ + 1e-3; t += ts) {
        segment_point.push_back(local_data_.position_traj_.evaluateDeBoorT(t));
        if (t > t_cur) {
          pseudo_arc_length.push_back((segment_point.back() - segment_point[segment_point.size() - 2]).norm() +
                                      pseudo_arc_length.back());
        }
      }
      t -= ts;

      double poly_time = (local_data_.position_traj_.evaluateDeBoorT(t) - local_target_pt).norm() / pp_.max_vel_ * 2;
      if (poly_time > ts) {
        PolynomialTraj gl_traj = PolynomialTraj::one_segment_traj_gen(
            local_data_.position_traj_.evaluateDeBoorT(t), local_data_.velocity_traj_.evaluateDeBoorT(t),
            local_data_.acceleration_traj_.evaluateDeBoorT(t), local_target_pt, local_target_vel,
            Eigen::Vector3d::Zero(), poly_time);

        for (t = ts; t < poly_time; t += ts) {
          if (!pseudo_arc_length.empty()) {
            segment_point.push_back(gl_traj.evaluate(t));
            pseudo_arc_length.push_back((segment_point.back() - segment_point[segment_point.size() - 2]).norm() +
                                        pseudo_arc_length.back());
          } else {
            ROS_ERROR("pseudo_arc_length is empty, return!");
            continous_failures_count_++;
            return false;
          }
        }
      }

      double sample_length = 0;
      double cps_dist = pp_.ctrl_pt_dist * 1.5;
      size_t id = 0;

      do {
        cps_dist /= 1.5;
        point_set.clear();
        sample_length = 0;
        id = 0;
        while ((id <= pseudo_arc_length.size() - 2) && sample_length <= pseudo_arc_length.back()) {
          if (sample_length >= pseudo_arc_length[id] && sample_length < pseudo_arc_length[id + 1]) {
            point_set.push_back((sample_length - pseudo_arc_length[id]) /
                                    (pseudo_arc_length[id + 1] - pseudo_arc_length[id]) * segment_point[id + 1] +
                                (pseudo_arc_length[id + 1] - sample_length) /
                                    (pseudo_arc_length[id + 1] - pseudo_arc_length[id]) * segment_point[id]);
            sample_length += cps_dist;
          }

          else {
            id++;
          }
        }
        point_set.push_back(local_target_pt);
      } while (point_set.size() < 7); // If the start point is very close to end point, this will help

      start_end_derivatives.push_back(local_data_.velocity_traj_.evaluateDeBoorT(t_cur));
      start_end_derivatives.push_back(local_target_vel);
      start_end_derivatives.push_back(local_data_.acceleration_traj_.evaluateDeBoorT(t_cur));
      start_end_derivatives.push_back(Eigen::Vector3d::Zero());

      if (point_set.size() > pp_.planning_horizen_ / pp_.ctrl_pt_dist * 3) { // Path is unnormally too long!
        flag_force_polynomial = true;
        flag_regenerate = true;
      }
    }
  } while (flag_regenerate);

  // Transform initial path to b-spline
  Eigen::MatrixXd ctrl_pts;
  UniformBspline::parameterizeToBspline(ts, point_set, start_end_derivatives, ctrl_pts);

  // Generate initial pv pairs for each ctrl points at start 
  vector<vector<Eigen::Vector3d>> a_star_pathes;
  a_star_pathes = bspline_optimizer_rebound_->initControlPoints(ctrl_pts, true);

  t_init = ros::Time::now() - t_start;
  t_start = ros::Time::now();

  static int vis_id = 0;
  visualization_->displayInitPathList(point_set, 0.2, 0);
  visualization_->displayAStarList(a_star_pathes, vis_id);

  //
  // STEP 2: Optimize
  //

  bool flag_step_1_success = bspline_optimizer_rebound_->BsplineOptimizeTrajRebound(ctrl_pts, ts);
  cout << "first_optimize_step_success=" << flag_step_1_success << endl;
  if (!flag_step_1_success) {
    continous_failures_count_++;
    return false;
  }

  t_opt = ros::Time::now() - t_start;
  t_start = ros::Time::now();

  //
  // STEP 3: Refine trajectory if necessary (Reallocate Time)
  //

  UniformBspline pos = UniformBspline(ctrl_pts, 3, ts);
  pos.setPhysicalLimits(pp_.max_vel_, pp_.max_acc_, pp_.feasibility_tolerance_);

  double ratio;
  bool flag_step_2_success = true;
  if (!pos.checkFeasibility(ratio, false)) {
    cout << "Need to reallocate time." << endl;

    Eigen::MatrixXd optimal_control_points;
    flag_step_2_success = refineTrajAlgo(pos, start_end_derivatives, ratio, ts, optimal_control_points);
    if (flag_step_2_success)
      pos = UniformBspline(optimal_control_points, 3, ts);
  }

  if (!flag_step_2_success) {
    printf("\033[34mThis refined trajectory hits obstacles. It doesn't matter if appeares occasionally."
           "But if continously appearing, Increase parameter \"lambda_fitness\".\n\033[0m");
    continous_failures_count_++;
    return false;
  }

  t_refine = ros::Time::now() - t_start;


  //
  // STEP 4: Save planning results
  // 

  updateTrajInfo(pos, ros::Time::now());

  cout << "total time:\033[42m" << (t_init + t_opt + t_refine).toSec()
       << "\033[0m,optimize:" << (t_init + t_opt).toSec() << ", refine:" << t_refine.toSec() << endl;

  continous_failures_count_ = 0;
  return true;
}

bool EGOPlannerManager::reboundReplanWps(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel,
                                          Eigen::Vector3d start_acc, Eigen::Vector3d local_target_pt,
                                          Eigen::Vector3d local_target_vel,
                                          const std::vector<Eigen::Vector3d> &waypoints) {

  static int count = 0;
  std::cout << endl << "[rebo replan wps]: -------------------------------------" << count++ << std::endl;
  cout.precision(3);
  cout << "start: " << start_pt.transpose() << ", " << start_vel.transpose()
       << "\ngoal:" << local_target_pt.transpose() << ", " << local_target_vel.transpose()
       << " wps_size:" << waypoints.size() << endl;

  if ((start_pt - local_target_pt).norm() < 0.2) {
    cout << "Close to goal" << endl;
    continous_failures_count_++;
    return false;
  }

  if (waypoints.size() < 2) {
    ROS_ERROR("reboundReplanWps: need at least 2 waypoints (start + end).");
    continous_failures_count_++;
    return false;
  }

  ros::Time t_start = ros::Time::now();

  // Build min-snap trajectory from provided waypoints
  Eigen::MatrixXd pos(3, waypoints.size());
  for (size_t i = 0; i < waypoints.size(); ++i)
    pos.col(i) = waypoints[i];

  double total_dist = 0;
  for (size_t i = 1; i < waypoints.size(); ++i)
    total_dist += (waypoints[i] - waypoints[i - 1]).norm();
  double total_time = total_dist / pp_.max_vel_ * 1.2;
  if (total_time < 0.5) total_time = 0.5;

  Eigen::VectorXd t_seg(waypoints.size() - 1);
  for (size_t i = 1; i < waypoints.size(); ++i)
    t_seg(i - 1) = total_time * (waypoints[i] - waypoints[i - 1]).norm() / total_dist;

  PolynomialTraj gl_traj;
  if (waypoints.size() >= 3) {
    gl_traj = PolynomialTraj::minSnapTraj(pos, start_vel, local_target_vel,
                                          start_acc, Eigen::Vector3d::Zero(), t_seg);
  } else {
    gl_traj = PolynomialTraj::one_segment_traj_gen(start_pt, start_vel, start_acc,
                                                    local_target_pt, local_target_vel,
                                                    Eigen::Vector3d::Zero(), t_seg(0));
  }

  // Sample waypoints from min-snap trajectory
  double ts = pp_.ctrl_pt_dist / pp_.max_vel_ * 1.2;
  vector<Eigen::Vector3d> point_set;
  vector<Eigen::Vector3d> start_end_derivatives;
  bool flag_too_far;
  double time = t_seg.sum();
  ts *= 1.5;

  do {
    ts /= 1.5;
    point_set.clear();
    flag_too_far = false;
    Eigen::Vector3d last_pt = gl_traj.evaluate(0);
    double t;
    for (t = 0; t < time; t += ts) {
      Eigen::Vector3d pt = gl_traj.evaluate(t);
      if ((last_pt - pt).norm() > pp_.ctrl_pt_dist * 1.5) {
        flag_too_far = true;
        break;
      }
      last_pt = pt;
      point_set.push_back(pt);
    }
  } while (flag_too_far || point_set.size() < 7);

  start_end_derivatives.push_back(gl_traj.evaluateVel(0));
  start_end_derivatives.push_back(local_target_vel);
  start_end_derivatives.push_back(gl_traj.evaluateAcc(0));
  start_end_derivatives.push_back(gl_traj.evaluateAcc(time - ts));

  // Generate B-spline control points from the waypoints
  Eigen::MatrixXd ctrl_pts;
  UniformBspline::parameterizeToBspline(ts, point_set, start_end_derivatives, ctrl_pts);

  // STEP 2: Optimize
  vector<vector<Eigen::Vector3d>> a_star_pathes;
  bool flag_step_1_success =
      bspline_optimizer_rebound_->BsplineOptimizeTrajRebound(ctrl_pts, ts);
  cout << "first_optimize_step_success=" << flag_step_1_success << endl;

  if (!flag_step_1_success) {
    continous_failures_count_++;
    return false;
  }

  UniformBspline pos_traj = UniformBspline(ctrl_pts, 3, ts);

  // STEP 3: Refine
  double ratio;
  bool flag_step_2_success = true;
  Eigen::MatrixXd optimal_control_points;

  if (true) {
    ratio = 1.0;
    flag_step_2_success = refineTrajAlgo(pos_traj, start_end_derivatives, ratio, ts, optimal_control_points);
    if (flag_step_2_success)
      pos_traj = UniformBspline(optimal_control_points, 3, ts);
  }

  if (!flag_step_2_success) {
    printf("\033[34mThis refined trajectory hits obstacles.\n\033[0m");
    continous_failures_count_++;
    return false;
  }

  // STEP 4: Save planning results
  updateTrajInfo(pos_traj, ros::Time::now());
  cout << "total time:\033[42m" << (ros::Time::now() - t_start).toSec()
       << "\033[0m" << endl;

  continous_failures_count_ = 0;
  return true;
}

bool EGOPlannerManager::EmergencyStop(Eigen::Vector3d stop_pos) {
  Eigen::MatrixXd control_points(3, 6);
  for (int i = 0; i < 6; i++) {
    control_points.col(i) = stop_pos;
  }
  updateTrajInfo(UniformBspline(control_points, 3, 1.0), ros::Time::now());
  return true;
}

//
// Helper
//

void EGOPlannerManager::updateTrajInfo(const UniformBspline &position_traj, const ros::Time time_now) {
  local_data_.start_time_ = time_now;
  local_data_.position_traj_ = position_traj;
  local_data_.velocity_traj_ = local_data_.position_traj_.getDerivative();
  local_data_.acceleration_traj_ = local_data_.velocity_traj_.getDerivative();
  local_data_.start_pos_ = local_data_.position_traj_.evaluateDeBoorT(0.0);
  local_data_.duration_ = local_data_.position_traj_.getTimeSum();
  local_data_.traj_id_ += 1;
}

bool EGOPlannerManager::refineTrajAlgo(UniformBspline &traj, vector<Eigen::Vector3d> &start_end_derivative,
                                       double ratio, double &ts, Eigen::MatrixXd &optimal_control_points) {
  double t_inc;

  Eigen::MatrixXd ctrl_pts; // = traj.getControlPoint()

  // std::cout << "ratio: " << ratio << std::endl;
  reparamBspline(traj, start_end_derivative, ratio, ctrl_pts, ts, t_inc);

  traj = UniformBspline(ctrl_pts, 3, ts);

  double t_step = traj.getTimeSum() / (ctrl_pts.cols() - 3);
  bspline_optimizer_rebound_->ref_pts_.clear();
  for (double t = 0; t < traj.getTimeSum() + 1e-4; t += t_step)
    bspline_optimizer_rebound_->ref_pts_.push_back(traj.evaluateDeBoorT(t));

  bool success = bspline_optimizer_rebound_->BsplineOptimizeTrajRefine(ctrl_pts, ts, optimal_control_points);

  return success;
}

void EGOPlannerManager::reparamBspline(UniformBspline &bspline, vector<Eigen::Vector3d> &start_end_derivative,
                                       double ratio, Eigen::MatrixXd &ctrl_pts, double &dt, double &time_inc) {
  double time_origin = bspline.getTimeSum();
  int seg_num = bspline.getControlPoint().cols() - 3;
  // double length = bspline.getLength(0.1);
  // int seg_num = ceil(length / pp_.ctrl_pt_dist);

  bspline.lengthenTime(ratio);
  double duration = bspline.getTimeSum();
  dt = duration / double(seg_num);
  time_inc = duration - time_origin;

  vector<Eigen::Vector3d> point_set;
  for (double time = 0.0; time <= duration + 1e-4; time += dt) {
    point_set.push_back(bspline.evaluateDeBoorT(time));
  }
  UniformBspline::parameterizeToBspline(dt, point_set, start_end_derivative, ctrl_pts);
}

//
// Helper functions
//

bool EGOPlannerManager::getNearbySafePt(const Eigen::Vector3d unsafe_pt, const int max_grid,
                                         Eigen::Vector3d &safe_pt) {
  const double reso = grid_map_->getResolution();
  for (int expand = 1; expand <= max_grid; ++expand) {
    for (int x = -expand; x <= expand; x++)
      for (int y = -expand; y <= expand; y++)
        for (int z = -expand; z <= expand; z++) {
          Eigen::Vector3d test_pt = unsafe_pt + Eigen::Vector3d(x, y, z) * reso;
          if (grid_map_->getInflateOccupancy(test_pt) <= 0) {
            safe_pt = test_pt;
            return true;
          }
        }
  }
  return false;
}

Eigen::Vector3d EGOPlannerManager::genAdaptiveRandomMidPt(const Eigen::Vector3d start_pt,
                                                            const Eigen::Vector3d end_pt) {
  Eigen::Vector3d glb_dir = (end_pt - start_pt).normalized();
  Eigen::Vector3d horiz_dir = ((start_pt - end_pt).cross(Eigen::Vector3d(0, 0, 1))).normalized();
  Eigen::Vector3d vert_dir = ((start_pt - end_pt).cross(horiz_dir)).normalized();
  double path_total_len = (end_pt - start_pt).norm();

  // Adaptive scale: wider search as failures accumulate
  double scale = -0.978 / (continous_failures_count_ + 0.989) + 0.989;

  Eigen::Vector3d random_mid_pt =
      (start_pt + glb_dir * path_total_len / 2.0) +
      (((double)rand()) / RAND_MAX - 0.5) * path_total_len * horiz_dir * 0.8 * scale +
      (((double)rand()) / RAND_MAX - 0.5) * path_total_len * vert_dir * 0.4 * scale;

  return random_mid_pt;
}

std::vector<Eigen::Vector3d> EGOPlannerManager::genRayInitPath(const Eigen::Vector3d start_pt,
                                                                const Eigen::Vector3d end_pt) {
  // Simplified ray sampling: cast rays on a mid-plane ellipse, pick the safest.
  Eigen::Vector3d dir = (end_pt - start_pt).normalized();
  Eigen::Vector3d u_dir = dir.cross(Eigen::Vector3d(0, 0, 1.0)).normalized();
  Eigen::Vector3d v_dir = u_dir.cross(dir).normalized();
  Eigen::Vector3d mid = (start_pt + end_pt) / 2.0;

  struct Ray {
    Eigen::Vector3d wp;
    double score;
  };
  std::vector<Ray> rays;

  const double major_axis = 2.0, minor_axis = 1.0, step = 0.5;
  for (double u = -major_axis; u <= major_axis; u += step)
    for (double v = -minor_axis; v <= minor_axis; v += step) {
      double devi2 = (u / major_axis) * (u / major_axis) + (v / minor_axis) * (v / minor_axis);
      if (devi2 > 1.001) continue;
      Eigen::Vector3d wp = mid + u_dir * u + v_dir * v;
      // Score: count obstacle-free sample points along path (fewer occupied = higher score)
      double score = 0;
      Eigen::Vector3d step_dir = (wp - start_pt).normalized();
      double seg_len1 = (wp - start_pt).norm();
      for (double d = 0; d < seg_len1; d += 0.3) {
        if (grid_map_->getInflateOccupancy(start_pt + step_dir * d) <= 0)
          score += 1.0;
      }
      step_dir = (end_pt - wp).normalized();
      double seg_len2 = (end_pt - wp).norm();
      for (double d = 0; d < seg_len2; d += 0.3) {
        if (grid_map_->getInflateOccupancy(wp + step_dir * d) <= 0)
          score += 1.0;
      }
      rays.push_back({wp, score});
    }

  if (rays.empty()) return {start_pt, end_pt};

  // Pick best ray
  Ray *best = &rays[0];
  for (auto &r : rays)
    if (r.score > best->score) best = &r;

  return {start_pt, best->wp, end_pt};
}

} // namespace ego_planner
