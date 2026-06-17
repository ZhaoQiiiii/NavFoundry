#ifndef _BSPLINE_OPTIMIZER_H_
#define _BSPLINE_OPTIMIZER_H_

#include "bspline_opt/lbfgs.hpp"
#include <Eigen/Eigen>
#include <bspline_opt/uniform_bspline.h>
#include <path_searching/dyn_a_star.h>
#include <plan_env/grid_map.h>
#include <ros/ros.h>

namespace ego_planner {

class ControlPoints {
public:
  double clearance;
  int size;
  Eigen::MatrixXd points;

  // pv pairs for each obstacles
  std::vector<std::vector<Eigen::Vector3d>> base_point; // Collision point (surface point of obstalce)
  std::vector<std::vector<Eigen::Vector3d>> direction; // Direction vector (must be normalized)
  std::vector<bool> flag_temp;

  void resize(const int size_set) {
    size = size_set;

    base_point.clear();
    direction.clear();
    flag_temp.clear();
    // occupancy.clear();

    points.resize(3, size_set);
    base_point.resize(size);
    direction.resize(size);
    flag_temp.resize(size);
    // occupancy.resize(size);
  }
};

class BsplineOptimizer {

// Gradient and elasitc band optimization

// Input: a signed distance field and a sequence of points
// Output: the optimized sequence of points
// The format of points: N x 3 matrix, each row is a point

public:
  BsplineOptimizer() {}
  ~BsplineOptimizer() {}

  // Main API
  void setEnvironment(const GridMap::Ptr &env);
  void setParam(ros::NodeHandle &nh);

  // Helper Function
  void setControlPoints(const Eigen::MatrixXd &points);
  void setBsplineInterval(const double &ts);
  void setCostFunction(const int &cost_function);
  void setTerminateCond(const int &max_num_id, const int &max_time_id);
  void setGuidePath(const vector<Eigen::Vector3d> &guide_pt);
  void setWaypoints(const vector<Eigen::Vector3d> &waypts,
                    const vector<int> &waypt_idx); // N-2 constraints at most

  void optimize();

  Eigen::MatrixXd getControlPoints();

  AStar::Ptr a_star_;
  std::vector<Eigen::Vector3d> ref_pts_;

  std::vector<std::vector<Eigen::Vector3d>> initControlPoints(Eigen::MatrixXd &init_points,
                                                              bool flag_first_init = true);
  bool BsplineOptimizeTrajRebound(Eigen::MatrixXd &optimal_points,
                                  double ts); // must be called after initControlPoints()
  bool BsplineOptimizeTrajRefine(const Eigen::MatrixXd &init_points, const double ts, Eigen::MatrixXd &optimal_points);

  inline int getOrder(void) { return order_; }

private:
  GridMap::Ptr grid_map_;

  enum FORCE_STOP_OPTIMIZE_TYPE { DONT_STOP, STOP_FOR_REBOUND, STOP_FOR_ERROR } force_stop_type_;

  // main input
  // Eigen::MatrixXd control_points_;     // B-spline control points, N x dim
  double bspline_interval_; // B-spline knot span
  Eigen::Vector3d end_pt_;  // end of the trajectory
  // int             dim_;                // dimension of the B-spline
  //
  vector<Eigen::Vector3d> guide_pts_; // geometric guiding path points, N-6
  vector<Eigen::Vector3d> waypoints_; // waypts constraints
  vector<int> waypt_idx_;             // waypts constraints index
                                      //
  int max_num_id_, max_time_id_;      // stopping criteria
  int cost_function_;                 // used to determine objective function
  double start_time_;                 // global time for moving obstacles

  // Optimization Params
  int order_;                    // bspline degree
  double lambda1_;               // jerk smoothness weight
  double lambda2_, new_lambda2_; // distance weight
  double lambda3_;               // feasibility weight
  double lambda4_;               // curve fitting

  int a;
  
  double dist0_;             // safe distance
  double max_vel_, max_acc_; // dynamic limits

  int variable_num_;              // optimization variables
  int iter_num_;                  // iteration of the solver
  Eigen::VectorXd best_variable_; //
  double min_cost_;               //

  ControlPoints cps_;

  // Cost Function 
  /* calculate each part of cost function with control points q as input */

  static double costFunction(const std::vector<double> &x, std::vector<double> &grad, void *func_data);
  void combineCost(const std::vector<double> &x, vector<double> &grad, double &cost);

  // q contains all control points
  void calcSmoothnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient, bool falg_use_jerk = true);
  void calcFeasibilityCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
  void calcDistanceCostRebound(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient, int iter_num,
                               double smoothness_cost);
  void calcFitnessCost(const Eigen::MatrixXd &q, double &cost, Eigen::MatrixXd &gradient);
  bool check_collision_and_rebound();

  static int earlyExit(void *func_data, const double *x, const double *g, const double fx, const double xnorm,
                       const double gnorm, const double step, int n, int k, int ls);
  static double costFunctionRebound(void *func_data, const double *x, double *grad, const int n);
  static double costFunctionRefine(void *func_data, const double *x, double *grad, const int n);

  bool rebound_optimize();
  bool refine_optimize();
  void combineCostRebound(const double *x, double *grad, double &f_combine, const int n);
  void combineCostRefine(const double *x, double *grad, double &f_combine, const int n);

public:
  typedef unique_ptr<BsplineOptimizer> Ptr;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

} // namespace ego_planner
#endif